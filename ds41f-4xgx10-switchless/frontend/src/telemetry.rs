//! One trace per sampled generation. Only fixed labels, timings and counts
//! leave the process. The SDK's bounded batch processor exports off-thread.
use crate::protocol::{Done, DoneReason};
use axum::http::HeaderMap;
use opentelemetry::{
    propagation::TextMapPropagator,
    trace::{Span, SpanKind, Status, TraceContextExt, Tracer, TracerProvider},
    Context, KeyValue,
};
use opentelemetry_otlp::{WithExportConfig, WithHttpConfig};
use opentelemetry_sdk::{
    propagation::TraceContextPropagator,
    trace::{SdkTracer, SdkTracerProvider},
};
use std::{
    collections::HashMap,
    env,
    sync::OnceLock,
    time::{Duration, Instant, SystemTime},
};

static TRACER: OnceLock<SdkTracer> = OnceLock::new();

pub fn enabled() -> bool {
    TRACER.get().is_some()
}

// Require an explicit signal URL. Never fall back to an SDK default, log
// exporter errors containing credentials, or follow redirects with headers.
fn exporter(endpoint: &str) -> Option<opentelemetry_otlp::SpanExporter> {
    let url = reqwest::Url::parse(endpoint).ok()?;
    if url.scheme() != "https" || !url.username().is_empty() || url.password().is_some()
        || url.fragment().is_some() || url.query().is_some() {
        return None;
    }
    let client = reqwest::blocking::Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(3))
        .build().ok()?;
    opentelemetry_otlp::SpanExporter::builder()
        .with_http().with_http_client(client).with_endpoint(url.to_string()).build().ok()
}

/// Called before starting Tokio, since the transport owns a blocking client.
pub fn init() -> Option<SdkTracerProvider> {
    if env::var("OTEL_SDK_DISABLED").is_ok_and(|s| s.eq_ignore_ascii_case("true")) {
        return None;
    }
    let endpoint = env::var("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT").ok()?;
    let Some(exporter) = exporter(&endpoint) else {
        eprintln!("OTel tracing disabled: invalid HTTPS configuration or exporter unavailable");
        return None;
    };
    let provider = SdkTracerProvider::builder().with_batch_exporter(exporter).build();
    TRACER.set(provider.tracer("dsfront")).ok()?;
    eprintln!("OTel request tracing enabled");
    Some(provider)
}

pub(crate) type Trace = Option<Box<Generation>>;

pub(crate) struct Generation {
    tracer: SdkTracer,
    cx: Context,
    received: Instant,
    start: SystemTime,
    last: Option<Instant>,
    max_gap: Duration,
    // Engine frames can carry several tokens. Millisecond bins, last bin is overflow.
    gaps: [u32; 256],
    finished: bool,
}

pub(crate) fn begin(headers: &HeaderMap, route: &'static str, received: Instant) -> Trace {
    begin_with(TRACER.get()?, headers, route, received)
}

fn begin_with(tracer: &SdkTracer, headers: &HeaderMap, route: &'static str, received: Instant) -> Trace {
    // Do not propagate baggage, arbitrary tracestate or other client headers.
    let mut carrier = HashMap::new();
    if let Some(parent) = headers.get("traceparent").and_then(|v| v.to_str().ok()) {
        carrier.insert("traceparent".to_owned(), parent.to_owned());
    }
    let parent = TraceContextPropagator::new().extract(&carrier);
    let start = SystemTime::now() - received.elapsed();
    let span = tracer.span_builder(format!("POST {route}"))
        .with_kind(SpanKind::Server)
        .with_start_time(start)
        .with_attributes([KeyValue::new("http.request.method", "POST"), KeyValue::new("http.route", route)])
        .start_with_context(tracer, &parent);
    if !span.is_recording() {
        return None;
    }
    Some(Box::new(Generation {
        tracer: tracer.clone(), cx: parent.with_span(span), received, start, last: None, max_gap: Duration::ZERO,
        gaps: [0; 256], finished: false,
    }))
}

impl Generation {
    pub fn frame(&mut self, at: Instant) {
        if let Some(prev) = self.last.replace(at) {
            let dt = at.duration_since(prev);
            self.max_gap = self.max_gap.max(dt);
            self.gaps[dt.as_millis().min(255) as usize] += 1;
        }
    }

    fn stage(&self, name: &'static str, from: Instant, to: Instant) {
        let mut span = self.tracer.span_builder(name)
            .with_start_time(self.start + from.duration_since(self.received))
            .start_with_context(&self.tracer, &self.cx);
        span.end_with_timestamp(self.start + to.duration_since(self.received));
    }

    pub fn finish(&mut self, d: &Done, submitted: Instant, first: Option<Instant>, output: usize, stopped: bool) {
        let now = Instant::now();
        let span = self.cx.span();
        span.set_attributes([
            KeyValue::new("engine.request_id", d.req_id as i64),
            KeyValue::new("gen_ai.usage.input_tokens", d.prompt_tokens as i64),
            KeyValue::new("gen_ai.usage.cache_read.input_tokens", d.cached_tokens as i64),
            KeyValue::new("gen_ai.usage.output_tokens", output as i64),
            KeyValue::new("engine.queue_us", d.queue_us as i64),
            KeyValue::new("engine.prefill_us", d.prefill_us as i64),
            KeyValue::new("engine.decode_us", d.decode_us as i64),
        ]);
        if let Some(s) = d.stats {
            span.set_attributes([
                KeyValue::new("scheduler.prefill_wait_us", s.prefill_wait_us as i64),
                KeyValue::new("scheduler.decode_paused_us", s.decode_paused_us as i64),
                KeyValue::new("scheduler.prefill_chunks", s.chunks as i64),
                KeyValue::new("scheduler.tail_pairs", s.tail_pairs as i64),
            ]);
        }
        self.stage("frontend.prepare", self.received, submitted);
        if let Some(first) = first {
            span.set_attribute(KeyValue::new("inference.ttft_us", first.duration_since(self.received).as_micros() as i64));
            self.stage("inference.wait_first_token", submitted, first);
            self.stage("inference.decode", first, now);
        }
        if d.decode_us != 0 && output > 1 {
            span.set_attribute(KeyValue::new("inference.decode_tokens_per_second", (output - 1) as f64 * 1e6 / d.decode_us as f64));
        }
        if self.gaps.iter().any(|&n| n != 0) {
            span.set_attributes([
                KeyValue::new("engine.frame_gap_p95_ms", percentile(&self.gaps, 95)),
                KeyValue::new("engine.frame_gap_p99_ms", percentile(&self.gaps, 99)),
                KeyValue::new("engine.frame_gap_max_us", self.max_gap.as_micros() as i64),
            ]);
        }
        // The frontend cancels generation once a client-specified stop string matches.
        self.end(if d.reason == DoneReason::Cancelled && !stopped { "cancelled" } else { "completed" });
    }

    pub fn end(&mut self, outcome: &'static str) {
        if self.finished { return; }
        self.finished = true;
        let span = self.cx.span();
        span.set_attribute(KeyValue::new("inference.outcome", outcome));
        if matches!(outcome, "error" | "rejected") {
            span.set_status(Status::error(outcome));
        }
        span.end();
    }
}

impl Drop for Generation {
    fn drop(&mut self) {
        self.end("rejected");
    }
}

fn percentile(bins: &[u32; 256], p: u64) -> i64 {
    let rank = (bins.iter().map(|&n| n as u64).sum::<u64>() * p).div_ceil(100);
    let mut sum = 0;
    bins.iter().position(|&n| { sum += n as u64; sum >= rank }).unwrap_or(255) as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::SchedulerStats;
    use opentelemetry_sdk::trace::{SpanData, SpanExporter};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Debug, Default)]
    struct Capture(Arc<Mutex<Vec<SpanData>>>);

    impl SpanExporter for Capture {
        async fn export(&self, batch: Vec<SpanData>) -> opentelemetry_sdk::error::OTelSdkResult {
            self.0.lock().unwrap().extend(batch);
            Ok(())
        }
    }

    #[test]
    fn generation_links_to_caller_and_only_records_metadata() {
        let capture = Capture::default();
        let provider = SdkTracerProvider::builder().with_simple_exporter(capture.clone()).build();
        let tracer = provider.tracer("test");
        let mut headers = HeaderMap::new();
        headers.insert("traceparent", "00-1234567890abcdef1234567890abcdef-0123456789abcdef-01".parse().unwrap());
        headers.insert("authorization", "private-marker".parse().unwrap());
        headers.insert("baggage", "x=private-marker".parse().unwrap());
        let start = Instant::now() - Duration::from_secs(1);
        let mut trace = begin_with(&tracer, &headers, "/v1/messages", start).unwrap();
        let first = start + Duration::from_millis(10);
        trace.frame(first);
        trace.frame(first + Duration::from_millis(30));
        let d = Done {
            req_id: 10, reason: DoneReason::Cancelled, prompt_tokens: 5000, cached_tokens: 100, completion_tokens: 5,
            queue_us: 100, prefill_us: 9400, decode_us: 30000, error: "private-marker".into(),
            stats: Some(SchedulerStats { prefill_wait_us: 500, decode_paused_us: 600, chunks: 2, tail_pairs: 7 }),
        };
        trace.finish(&d, start + Duration::from_micros(500), Some(first), 5, true);
        drop(trace);
        let spans = capture.0.lock().unwrap();
        assert_eq!(spans.len(), 4);
        let root = spans.iter().find(|s| s.span_kind == SpanKind::Server).unwrap();
        assert_eq!(root.parent_span_id.to_string(), "0123456789abcdef");
        assert!(root.attributes.contains(&KeyValue::new("inference.outcome", "completed")));
        assert!(root.attributes.contains(&KeyValue::new("scheduler.tail_pairs", 7i64)));
        assert!(root.attributes.contains(&KeyValue::new("engine.frame_gap_p99_ms", 30i64)));
        assert!(root.attributes.contains(&KeyValue::new("inference.ttft_us", 10000i64)));
        assert!(!format!("{spans:?}").contains("private-marker"));
        for span in spans.iter().filter(|s| s.span_kind == SpanKind::Internal) {
            assert_eq!(span.parent_span_id, root.span_context.span_id());
            assert_eq!(span.span_context.trace_id(), root.span_context.trace_id());
            assert!(span.start_time >= root.start_time && span.end_time <= root.end_time);
        }
    }

    #[test]
    fn cancellation_and_rejection_close_once() {
        let capture = Capture::default();
        let provider = SdkTracerProvider::builder().with_simple_exporter(capture.clone()).build();
        let tracer = provider.tracer("test");
        let begin = || begin_with(&tracer, &HeaderMap::new(), "/v1/chat/completions", Instant::now()).unwrap();
        drop(begin());
        begin().end("cancelled");
        let spans = capture.0.lock().unwrap();
        assert_eq!(spans.len(), 2);
        assert!(matches!(spans[0].status, Status::Error { .. }));
        assert!(spans[1].attributes.contains(&KeyValue::new("inference.outcome", "cancelled")));
    }

    #[test]
    fn no_implicit_destination() {
        assert!(exporter("").is_none());
        assert!(exporter("invalid").is_none());
    }
}
