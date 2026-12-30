//! OpenAI-compatible HTTP server: /v1/models, /v1/chat/completions, /health, /metrics; and
//! the Anthropic Messages API (/v1/messages, /v1/messages/count_tokens) on the same pipeline (anthropic.rs).
//!
//! Requests are rendered with the publisher's chat encoding the way the kit's SGLang does it (tools
//! hosted on a leading system message, effort tiers from chat_template_kwargs or reasoning_effort),
//! matched to a session for prefix reuse, sent to rank 0, and the streamed ids are decoded, checked
//! for stop strings and loops, and parsed into reasoning, content and tool calls.

use crate::encoding::{
    api_tool_name, encode_messages_prompt, ControlMarker, Delta, EncodeOptions, EncodedPrompt, Encoding, StreamParser,
    ThinkingMode, DSML, EOS, THINK_END,
};
use crate::engine::{EngineClient, Event as EngineEvent};
use crate::gate::{Gate, Pass, Refused, RETRY_AFTER_S};
use crate::guard::{LoopGuard, StopMatcher, LINE_WINDOW_TOKENS};
use crate::protocol::{
    DoneReason, Submit, FLAG_IMAGES, FLAG_IMAGES_SPARSE, FLAG_KEEP, FLAG_LOGPROBS, FLAG_SEED, HELLO_CAP_SPARSE_IMAGES,
};
use crate::pyjson::truthy;
use crate::session::{FinishedSession, SessionTable};
use crate::tokenizer::{StreamDecoder, Tokenizer};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_name: String,
    pub api_key: Option<String>,
    /// Default and cap for max_tokens (the kit's DSV41_MAX_NEW_TOKENS).
    pub max_tokens_cap: u32,
    /// Copy drafts (`--prediction`): pass a request's `prediction` text to the engine as token ids (drafts
    /// only: the engine verifies every token, so the reply is the same with or without it). Off: the
    /// field is ignored, as it always was.
    pub prediction: bool,
    /// The most prediction tokens sent (`--prediction-max`); a longer one is cut there.
    pub prediction_max: usize,
    /// Reasoning effort budget when the request names none.
    pub default_effort: i64,
    /// The chat encoding: the weights' own encoding.py (V4.1, or 1017's).
    pub encoding: Encoding,
    pub default_thinking: bool,
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub loop_guard: Option<LoopGuard>,
    pub tokenize_threads: usize,
    /// Write each request, its prompt and its ids here, and at its end the output's ids (debugging and
    /// bench traces; holds conversation text).
    pub dump_dir: Option<std::path::PathBuf>,
    /// How long a request waits while the engine is down (the ring lent, or a restart) before it is
    /// answered 503 with Retry-After.
    pub hold: Duration,
    /// vision: the image encoder's address (host:port); None: image input is refused as before
    pub vision_addr: Option<String>,
    /// vision: the most rows (image tokens) the images of one request may take together
    /// (--max-image-rows); memory on rank 0's box follows rows, not the number of images
    pub max_image_rows: usize,
    /// The largest request body taken, in bytes (--max-body-mb); a larger one is answered 413.
    pub max_body_bytes: usize,
    /// Maximum wall time to receive a request body (--body-timeout-s); exceeded returns 408.
    pub body_timeout: Option<Duration>,
    /// vision: the most rows the image requests being answered may take together
    /// (--max-image-rows-in-flight); a request that does not fit is answered 429 with Retry-After
    pub max_image_rows_in_flight: usize,
    /// Maximum sessions tracked in the frontend prefix-reuse table (--table-sessions).
    pub table_max_sessions: usize,
    /// Maximum aggregate token IDs held across the frontend prefix-reuse table (--table-tokens).
    pub table_max_tokens: usize,
}

/// The default body limit: 64 MiB, which holds a 1M-token prompt several times over. Image and video
/// requests may need more (--max-body-mb); see docs/vision.md for what a large body costs in memory.
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 << 20;
/// Default request body read deadline: 600 s (bounds stalled uploads without hurting large vision uploads).
pub const DEFAULT_BODY_TIMEOUT_S: u64 = 600;

/// Scrapes read completed-request counters together so their deltas cover the same requests.
#[derive(Clone, Copy, Default)]
struct CompletionMetrics {
    prompt_tokens: u64,
    cached_tokens: u64,
    ttft: Duration,
    prefill: Duration,
    /// engine time between receiving the submit and starting it (`Done.queue_us`): waiting for a slot
    queue: Duration,
    /// engine time from the first token to the end (`Done.decode_us`)
    decode: Duration,
    count: u64,
}

/// A request's share of the `context_tokens` gauge: its prompt, plus each token the engine sends,
/// held from the start until DONE or until the request is dropped, whichever comes first.
struct ContextShare {
    gauge: Arc<AtomicU64>,
    held: u64,
}

impl ContextShare {
    fn new(gauge: &Arc<AtomicU64>, prompt: usize) -> ContextShare {
        gauge.fetch_add(prompt as u64, Ordering::Relaxed);
        ContextShare { gauge: gauge.clone(), held: prompt as u64 }
    }

    fn grow(&mut self, n: usize) {
        self.gauge.fetch_add(n as u64, Ordering::Relaxed);
        self.held += n as u64;
    }
}

impl Drop for ContextShare {
    fn drop(&mut self) {
        self.gauge.fetch_sub(self.held, Ordering::Relaxed);
    }
}

pub struct App {
    pub cfg: ServerConfig,
    pub tok: Arc<Tokenizer>,
    pub engine: EngineClient,
    pub gate: Arc<Gate>,
    pub pressure: crate::pressure::PressureMonitor,
    /// vision: the rows held by the image requests in flight (text requests never touch it)
    pub image_rows: Arc<crate::vision::RowsInFlight>,
    /// Anthropic route: the arguments of the tool calls answered, as the model wrote them (anthropic.rs)
    pub tool_memory: crate::anthropic::ToolMemory,
    sessions: Mutex<SessionTable>,
    think_end_id: Option<u32>,
    eos_id: Option<u32>,
    dsml_id: Option<u32>,
    counter: AtomicU64,
    completion_metrics: Mutex<CompletionMetrics>,
    /// prompt plus tokens so far, summed over the requests in flight (see `ContextShare`)
    context_tokens: Arc<AtomicU64>,
}

impl App {
    pub fn new(cfg: ServerConfig, tok: Arc<Tokenizer>, engine: EngineClient) -> Arc<App> {
        let think_end_id = tok.token_id(THINK_END);
        let eos_id = tok.token_id(EOS);
        let dsml_id = tok.token_id(DSML);
        let gate = Gate::new(cfg.hold);
        let image_rows = crate::vision::RowsInFlight::new(cfg.max_image_rows_in_flight);
        let max_sessions = cfg.table_max_sessions.max(1);
        let max_tokens = cfg.table_max_tokens.max(1);
        let pressure_on = std::env::var("DSGB10_MEMORY_GUARD").map(|v| v != "0").unwrap_or(true);
        let (thresholds, bad) = crate::pressure::PressureThresholds::from_env();
        if let Some(e) = bad {
            eprintln!("memory guard: {e}; using the defaults");
        }
        if pressure_on {
            eprintln!("memory guard: {}", thresholds.describe());
        }
        Arc::new(App {
            cfg,
            tok,
            engine,
            gate,
            pressure: crate::pressure::PressureMonitor::with_thresholds(pressure_on, thresholds),
            image_rows,
            tool_memory: crate::anthropic::ToolMemory::new(16384, 64 << 20),
            sessions: Mutex::new(SessionTable::new(max_sessions, max_tokens)),
            think_end_id,
            eos_id,
            dsml_id,
            counter: AtomicU64::new(0),
            completion_metrics: Mutex::default(),
            context_tokens: Arc::default(),
        })
    }

    /// The session table an earlier run saved (session.rs `load`), for the next turns of its
    /// conversations: what happened, for the log.
    pub fn load_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap().load(path, &self.tok, max_age_s) {
            Ok(n) => format!("session table: {n} sessions from {}", path.display()),
            Err(e) if e.is_empty() => format!("session table: none saved at {}", path.display()),
            Err(e) => format!("session table: none taken ({e})"),
        }
    }

    /// The session table for the next start (session.rs `save`): what happened, for the log.
    pub fn save_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap().save(path, max_age_s) {
            Ok(n) => format!("session table: {n} sessions saved to {}", path.display()),
            Err(e) => format!("session table: NOT saved: {e}"),
        }
    }

    pub(crate) fn random_hex(&self, n: usize) -> String {
        // splitmix64 over time and a counter: ids only need to be unique
        let mut x = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64
            ^ self.counter.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E3779B97F4A7C15);
        let mut s = String::new();
        while s.len() < n {
            x = x.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            s.push_str(&format!("{z:016x}"));
        }
        s.truncate(n);
        s
    }
}

pub fn router(app: Arc<App>) -> Router {
    let max_body = app.cfg.max_body_bytes;
    let routes = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/messages", post(crate::anthropic::messages))
        .route("/v1/messages/count_tokens", post(crate::anthropic::count_tokens));
    body_limit(routes, max_body).with_state(app)
}

/// Bodies over `max` bytes are answered 413 before a handler runs.
fn body_limit<S: Clone + Send + Sync + 'static>(routes: Router<S>, max: usize) -> Router<S> {
    routes.layer(axum::extract::DefaultBodyLimit::max(max))
}

/// Read the HTTP request body bounded by `max_body_bytes` (HTTP 413) and `body_timeout` (HTTP 408).
pub(crate) async fn read_body(app: &App, body: axum::body::Body) -> Result<Bytes, ApiError> {
    let max = app.cfg.max_body_bytes;
    let fut = axum::body::to_bytes(body, max);
    let res = match app.cfg.body_timeout {
        Some(limit) => match tokio::time::timeout(limit, fut).await {
            Ok(r) => r,
            Err(_) => {
                return Err(ApiError::new(
                    StatusCode::REQUEST_TIMEOUT,
                    "request_timeout",
                    format!("request body read timed out after {} s", limit.as_secs()),
                ));
            }
        },
        None => fut.await,
    };
    res.map_err(|e| {
        let msg = e.to_string();
        if msg.contains("length limit exceeded") {
            ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "invalid_request_error", format!("request body exceeds {max} bytes"))
        } else {
            ApiError::bad_request(format!("failed to read request body: {msg}"))
        }
    })
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

fn error(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    ApiError::new(status, kind, msg).response()
}

/// The API a request came in through, which its answer and its errors are written in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Flavor {
    OpenAi,
    Anthropic,
}

/// A request's failure: its status, error type and message, and for a refusal that may pass later
/// the Retry-After. The answer, or once a stream has started (a stream that waited at the gate), its
/// error event.
pub(crate) struct ApiError {
    pub(crate) status: StatusCode,
    pub(crate) kind: String,
    pub(crate) message: String,
    pub(crate) retry_after: Option<u64>,
}

impl ApiError {
    pub(crate) fn new(status: StatusCode, kind: &str, message: impl Into<String>) -> Self {
        ApiError { status, kind: kind.to_string(), message: message.into(), retry_after: None }
    }
    pub(crate) fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }
    pub(crate) fn json(&self) -> Value {
        json!({"error": {"message": self.message, "type": self.kind, "param": null, "code": self.status.as_u16()}})
    }
    /// The Anthropic error body: its error types follow the status, as Anthropic's own do.
    pub(crate) fn anthropic_json(&self) -> Value {
        let kind = match self.status.as_u16() {
            400 => "invalid_request_error",
            401 => "authentication_error",
            403 => "permission_error",
            404 => "not_found_error",
            413 => "request_too_large",
            429 => "rate_limit_error",
            503 | 529 => "overloaded_error",
            _ => "api_error",
        };
        json!({"type": "error", "error": {"type": kind, "message": self.message}})
    }
    pub(crate) fn response_as(&self, flavor: Flavor) -> Response {
        let body = match flavor {
            Flavor::OpenAi => self.json(),
            Flavor::Anthropic => self.anthropic_json(),
        };
        let mut resp = (self.status, [("content-type", "application/json")], body.to_string()).into_response();
        if let Some(s) = self.retry_after {
            resp.headers_mut().insert("retry-after", s.into());
        }
        resp
    }
    fn response(&self) -> Response {
        self.response_as(Flavor::OpenAi)
    }
}

/// Refused at the gate: 503, with Retry-After as an answer.
fn refused(r: Refused) -> ApiError {
    let msg = match r {
        Refused::Held(t) => format!("the engine has been down for the {} s this request waited (the ring is lent to a development job, or the engine restarts); try again later", t.as_secs()),
        Refused::Closing => "the server is shutting down".into(),
    };
    ApiError { retry_after: Some(RETRY_AFTER_S), ..ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg) }
}

/// What a request refused for the image rows in flight is told to wait before it tries again: image
/// requests take seconds (about half a second per full-size image to encode, then the prefill).
const IMAGE_RETRY_AFTER_S: u64 = 5;

/// The limit on image work in flight (--max-image-rows-in-flight). The cap on one request's rows
/// (--max-image-rows) bounds one request; several at once multiply it, on a box where running out of
/// memory hangs rank 0. So a request with images takes its share of a budget of rows before anything
/// is done for it (before the encoder, the read of the rows and the engine), and gives it back when
/// it ends: answered, failed or abandoned by its client. What it will take is not known until the
/// encoder has answered, so it first holds the most its images can take (1100 rows each, at most the
/// request cap), and from the encoder's answer on what they do take. A clip's frames are image parts
/// by the time a request gets here (video.rs), so they are counted like any other image; the decoding
/// before that is one clip at a time in the encoder.
///
/// A request that does not fit is refused at once: 429 with Retry-After. It is not queued, because a
/// waiting request is its body held in memory (megabytes of inline images each) for as long as the
/// ones ahead of it take, and that queue would need a bound and a time limit of its own; the clients'
/// SDKs retry a 429 after Retry-After by themselves. A text request has no images and is never
/// counted, delayed or refused here.
#[cfg(test)]
pub(crate) fn hold_image_rows(cfg: &ServerConfig, budget: &Arc<crate::vision::RowsInFlight>, p: &mut Prepared) -> Result<(), Response> {
    hold_image_rows_or(cfg, budget, p).map_err(|e| e.response())
}

/// hold_image_rows, its refusal still to be written in the request's API.
pub(crate) fn hold_image_rows_or(cfg: &ServerConfig, budget: &Arc<crate::vision::RowsInFlight>, p: &mut Prepared) -> Result<(), ApiError> {
    if p.images.is_empty() {
        return Ok(());
    }
    let rows = crate::vision::rows_estimate(p.images.len(), cfg.max_image_rows);
    match budget.reserve(rows) {
        Ok(held) => {
            p.rows_held = Some(held);
            Ok(())
        }
        Err(in_flight) => {
            eprintln!("image rows in flight: {in_flight} of {}; a request with {} images and video frames (up to {rows} rows) is answered 429", budget.max(), p.images.len());
            let msg = format!(
                "too much image work in flight: the image requests being answered hold {in_flight} of {} image tokens (--max-image-rows-in-flight) and this request's {} images and video frames may take up to {rows}; try again in a few seconds",
                budget.max(),
                p.images.len()
            );
            Err(ApiError { retry_after: Some(IMAGE_RETRY_AFTER_S), ..ApiError::new(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", msg) })
        }
    }
}

/// A stream that waits for the engine carries an SSE comment this often, so that a client's idle
/// timeout sees bytes (and so does a long prefill's wait for its first token).
pub(crate) const KEEP_ALIVE: Duration = Duration::from_secs(5);

fn bad_request(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

/// The key in `Authorization: Bearer` (OpenAI clients, and Anthropic ones given an auth token) or in
/// `x-api-key` (Anthropic clients given an API key); either one that matches will do.
pub(crate) fn check_auth(app: &App, headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(key) = &app.cfg.api_key else { return Ok(()) };
    let bearer = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        .map(str::trim);
    let x_api_key = headers.get("x-api-key").and_then(|v| v.to_str().ok()).map(str::trim);
    // constant-time comparison
    let matches = |got: &str| got.len() == key.len() && got.bytes().zip(key.bytes()).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0;
    if [bearer, x_api_key].into_iter().flatten().any(matches) {
        Ok(())
    } else {
        Err(ApiError::new(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key"))
    }
}

async fn health(State(app): State<Arc<App>>) -> Response {
    if app.gate.held() {
        let msg = format!("the ring is lent to a development job: requests wait up to {} s\n", app.gate.hold_limit().as_secs());
        (StatusCode::SERVICE_UNAVAILABLE, msg).into_response()
    } else if app.engine.info().is_some() {
        (StatusCode::OK, "ok\n").into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "engine not connected\n").into_response()
    }
}

/// Prometheus exposition with the TensorFold names consumed by sparkDash.
async fn metrics(State(app): State<Arc<App>>) -> Response {
    let (running, waiting) = app.gate.load();
    let generated = app.engine.generation_tokens();
    let completed = *app.completion_metrics.lock().unwrap();
    let context = app.context_tokens.load(Ordering::Relaxed);
    let (table_sessions, table_tokens) = {
        let t = app.sessions.lock().unwrap();
        (t.len(), t.total_tokens())
    };
    let mut body = format!(
        "# TYPE tensorfold:requests_running gauge\ntensorfold:requests_running {running}\n\
# TYPE tensorfold:requests_waiting gauge\ntensorfold:requests_waiting {waiting}\n\
# TYPE tensorfold:generation_tokens_total counter\ntensorfold:generation_tokens_total {generated}\n\
# TYPE tensorfold:prompt_tokens_total counter\ntensorfold:prompt_tokens_total {}\n\
# TYPE tensorfold:prompt_tokens_cached_total counter\ntensorfold:prompt_tokens_cached_total {}\n\
# TYPE tensorfold:time_to_first_token_seconds summary\ntensorfold:time_to_first_token_seconds_sum {}\n\
tensorfold:time_to_first_token_seconds_count {}\n\
# TYPE tensorfold:request_prefill_seconds summary\ntensorfold:request_prefill_seconds_sum {}\n\
tensorfold:request_prefill_seconds_count {}\n\
# TYPE tensorfold:request_queue_seconds summary\ntensorfold:request_queue_seconds_sum {}\n\
tensorfold:request_queue_seconds_count {}\n\
# TYPE tensorfold:request_decode_seconds summary\ntensorfold:request_decode_seconds_sum {}\n\
tensorfold:request_decode_seconds_count {}\n\
# TYPE tensorfold:context_tokens gauge\ntensorfold:context_tokens {context}\n\
# TYPE tensorfold:session_table_sessions gauge\ntensorfold:session_table_sessions {table_sessions}\n\
# TYPE tensorfold:session_table_tokens gauge\ntensorfold:session_table_tokens {table_tokens}\n",
        completed.prompt_tokens,
        completed.cached_tokens,
        completed.ttft.as_secs_f64(),
        completed.count,
        completed.prefill.as_secs_f64(),
        completed.count,
        completed.queue.as_secs_f64(),
        completed.count,
        completed.decode.as_secs_f64(),
        completed.count,
    );
    // the memory guard: its level (0 normal, 1 warn, 2 protect, 3 drain, 4 critical), MemAvailable now,
    // and the requests it refused, by the level that refused them; read without sampling the guard
    let (level, refused) = app.pressure.current();
    body.push_str(&format!("# TYPE tensorfold:memory_guard_level gauge\ntensorfold:memory_guard_level {}\n", level as u8));
    if let Some((avail_mib, _)) = crate::pressure::read_meminfo_mib() {
        body.push_str(&format!("# TYPE tensorfold:memory_available_mib gauge\ntensorfold:memory_available_mib {avail_mib}\n"));
    }
    body.push_str("# TYPE tensorfold:memory_guard_refused_total counter\n");
    for level in [crate::pressure::PressureLevel::Protect, crate::pressure::PressureLevel::Drain, crate::pressure::PressureLevel::Critical] {
        body.push_str(&format!(
            "tensorfold:memory_guard_refused_total{{level=\"{}\"}} {}\n",
            level.as_str(),
            refused[level as usize]
        ));
    }
    // the context window from the engine's HELLO: absent while it is not connected, so a scraper
    // shows no value rather than a zero denominator
    if let Some(info) = app.engine.info() {
        body.push_str(&format!(
            "# TYPE tensorfold:max_context_tokens gauge\ntensorfold:max_context_tokens {}\n",
            info.max_context
        ));
    }
    (StatusCode::OK, [("content-type", "text/plain; version=0.0.4")], body).into_response()
}

async fn models(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if let Err(e) = check_auth(&app, &headers) {
        return e.response();
    }
    let max_len = app.engine.info().map(|i| i.max_context);
    // OpenAI's list, with the fields of Anthropic's beside them (type, display_name, created_at; has_more,
    // first_id, last_id), so that either kind of client reads it
    let name = &app.cfg.model_name;
    let body = json!({"object": "list", "data": [{
        "id": name, "object": "model", "created": 0, "owned_by": "dsgb10",
        "root": name, "max_model_len": max_len,
        "type": "model", "display_name": name, "created_at": "1970-01-01T00:00:00Z"}],
        "has_more": false, "first_id": name, "last_id": name});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

// ------------------------------------------------------------------ request → prompt

/// What the request asks for, with the prompt rendered.
pub struct Prepared {
    pub prompt: String,
    pub special_spans: Option<Vec<(usize, usize)>>,
    pub mode: ThinkingMode,
    pub tools: bool,
    /// `tool_choice: "none"`: tools stay in the prompt for KV prefix reuse, while any emitted DSML is stripped.
    pub suppress_tools: bool,
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
    pub logprobs: bool,
    pub top_logprobs: u32,
    pub stops: Vec<String>,
    /// besides EOS, unless ignore_eos
    pub stop_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// vision: the image records in prompt order (encoding.py's), one per placeholder; empty for text
    pub images: Vec<Value>,
    /// vision: this request's share of the image rows in flight (`hold_image_rows`), given back when
    /// the request ends, however it ends; None for text
    pub rows_held: Option<crate::vision::RowsHeld>,
    /// copy drafts: the texts of the request's `prediction` (OpenAI's predicted outputs), in order; empty
    /// for none or for a shape this server does not know
    pub prediction: Vec<String>,
}

/// The request's `prediction` as texts: `{"type": "content", "content": "text"}` or `"content": [{"type":
/// "text", "text": "..."}, ...]` (OpenAI's predicted-outputs shape). It only ever drafts, so anything else
/// (another type, wrong value types, empty or oversized text) is no prediction rather than an error.
pub fn prediction_texts(v: Option<&Value>) -> Vec<String> {
    const MAX_BYTES: usize = 4 << 20;
    let Some(p) = v.and_then(Value::as_object) else { return Vec::new() };
    if p.get("type").and_then(Value::as_str) != Some("content") {
        return Vec::new();
    }
    let mut out = Vec::new();
    match p.get("content") {
        Some(Value::String(s)) => out.push(s.clone()),
        Some(Value::Array(a)) => {
            for part in a {
                match (part.get("type").and_then(Value::as_str), part.get("text").and_then(Value::as_str)) {
                    (Some("text"), Some(t)) => out.push(t.to_string()),
                    _ => return Vec::new(),
                }
            }
        }
        _ => {}
    }
    out.retain(|s| !s.is_empty());
    if out.iter().map(String::len).sum::<usize>() > MAX_BYTES {
        out.clear();
    }
    out
}

fn num_f64(v: &Value) -> Option<f64> {
    v.as_number().and_then(|n| n.to_string().parse::<f64>().ok())
}

fn num_i64(v: &Value) -> Option<i64> {
    let s = v.as_number()?.to_string();
    if s.contains(['.', 'e', 'E']) {
        let f: f64 = s.parse().ok()?;
        return (f.fract() == 0.0 && f.abs() < 9e15).then_some(f as i64);
    }
    s.parse().ok()
}

/// API effort names mapped to the publisher's 1-100 prompt hint. Zero selects chat mode; None is the
/// server's default effort (--effort, 75). These hints guide reasoning; they do not impose a
/// reasoning-token limit.
///
/// A name this server already took keeps the value it had, so a client that sends it gets the same
/// prompt as before: low 50, high and xhigh 75, max 100 (the publisher's tiers), and medium the
/// default effort. `none`, `minimal` and `ultra` are the new names.
const EFFORT_LEVELS: &[(&str, Option<i64>)] = &[
    ("none", Some(0)), ("minimal", Some(1)), ("low", Some(50)), ("medium", None),
    ("high", Some(75)), ("xhigh", Some(75)), ("ultra", Some(95)), ("max", Some(100)),
];

fn invalid_effort(v: &Value) -> String {
    format!("invalid reasoning_effort {v}; allowed values: none, minimal, low, medium, high, xhigh, ultra, max, or a number from 1 to 100")
}

/// A request's own `thinking` field, the on/off switch other OpenAI-compatible servers take:
/// `{"type": "enabled"}` or `{"type": "disabled"}` (other keys, such as budget_tokens, are ignored), or
/// a plain boolean. `auto` and `adaptive` leave the choice to the server default. Anything else is an
/// error rather than a switch that is silently ignored.
fn thinking_switch(v: &Value) -> Result<Option<bool>, String> {
    let kind = match v {
        Value::Bool(b) => return Ok(Some(*b)),
        Value::Object(o) => match o.get("type") {
            None | Some(Value::Null) => return Ok(None),
            Some(t) => t,
        },
        other => other,
    };
    match kind.as_str() {
        Some("enabled") => Ok(Some(true)),
        Some("disabled") => Ok(Some(false)),
        Some("auto" | "adaptive") => Ok(None),
        _ => Err(format!("invalid thinking type {kind}; allowed values: enabled, disabled, auto")),
    }
}

/// The effort a request names, wherever it names it (the top-level field or an alias): one of the
/// names above (case and surrounding spaces do not matter, as before), an integer 1-100 as it is, an
/// OpenAI fraction in [0, 1] times 100, or such a number in a string ("40"). Anything else is an error:
/// a typo no longer falls back to the default silently.
pub fn effort_budget(v: Option<&Value>, default: i64) -> Result<i64, String> {
    match v {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) => {
            let t = s.trim().to_ascii_lowercase();
            if let Some((_, budget)) = EFFORT_LEVELS.iter().find(|(name, _)| *name == t) {
                return Ok(budget.unwrap_or(default));
            }
            // a number in a string is read the way it always was, as a float: "40" is 40, "0.5" is 50
            // and "1" is the fraction 1.0, so 100
            match t.parse::<f64>() {
                Ok(f) if f.is_finite() && f != 0.0 => effort_budget(Some(&json!(f)), default).map_err(|_| invalid_effort(v.unwrap())),
                _ => Err(invalid_effort(v.unwrap())),
            }
        }
        Some(n @ Value::Number(_)) => {
            let s = n.as_number().unwrap().to_string();
            let f = num_f64(n).unwrap_or(f64::NAN);
            if !s.contains(['.', 'e', 'E']) && (1.0..=100.0).contains(&f) {
                Ok(f as i64)
            } else if s.contains(['.', 'e', 'E']) && (0.0..=1.0).contains(&f) {
                Ok(((f * 100.0).round() as i64).clamp(1, 100))
            } else if (1.0..=100.0).contains(&f) {
                Ok(f.round() as i64)
            } else {
                Err(invalid_effort(n))
            }
        }
        Some(v) => Err(invalid_effort(v)),
    }
}

/// The tool payload the kit's SGLang renders: the function's name, description, parameters and
/// strict, in that order, and only those the client sent.
fn tool_payload(t: &Value) -> Result<Value, String> {
    let f = t.get("function").and_then(Value::as_object).ok_or("each tool needs a function object")?;
    if !f.get("name").map_or(false, Value::is_string) {
        return Err("each tool function needs a name".into());
    }
    let mut out = Map::new();
    for k in ["name", "description", "parameters", "strict", "namespace"] {
        if let Some(v) = f.get(k) {
            if !v.is_null() {
                out.insert(k.into(), v.clone());
            }
        }
    }
    let mut tool = json!({"type": "function", "function": Value::Object(out)});
    if let Some(ns) = t.get("namespace").filter(|v| !v.is_null()) {
        tool["namespace"] = ns.clone(); // 1017's encoding qualifies the name with it; V4.1's ignores it
    }
    Ok(tool)
}

/// A tool call for the API, as 1017's tool_calls_to_openai_format makes it: a `namespace::name` the
/// model wrote is the bare name, with the namespace beside the function (api_tool_name).
fn tool_call_json(enc: Encoding, index: Option<usize>, id_hex: String, name: &str, args: String) -> Value {
    let (ns, name) = api_tool_name(enc, name);
    let mut call = json!({"id": format!("call_{id_hex}"), "type": "function", "function": {"name": name, "arguments": args}});
    if let Some(i) = index {
        call["index"] = json!(i);
    }
    if let Some(ns) = ns {
        call["namespace"] = json!(ns);
    }
    call
}

/// Messages for the encoder: OpenAI fields only, developer → system, null content → "".
fn convert_messages(msgs: &[Value], vision: bool) -> Result<Vec<Value>, String> {
    let mut out = Vec::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        let o = m.as_object().ok_or(format!("messages[{i}] is not an object"))?;
        let role = o.get("role").and_then(Value::as_str).ok_or(format!("messages[{i}] has no role"))?;
        let role = match role {
            "developer" => "system",
            r @ ("system" | "user" | "assistant" | "tool") => r,
            r => return Err(format!("messages[{i}]: unsupported role {r:?}")),
        };
        let mut n = Map::new();
        n.insert("role".into(), json!(role));
        let content = match o.get("content") {
            None | Some(Value::Null) => json!(""),
            Some(Value::Array(parts)) => {
                for p in parts {
                    match p.get("type").and_then(Value::as_str) {
                        Some("image_url" | "image") if vision => {}
                        Some("input_image" | "video_url" | "input_audio" | "audio_url") if vision => {
                            return Err("audio and video input are not supported; images go in image_url parts".into())
                        }
                        Some("image_url" | "image" | "input_image" | "video_url" | "input_audio" | "audio_url") => {
                            return Err("image, audio and video input are not supported".into())
                        }
                        _ => {}
                    }
                }
                Value::Array(parts.clone())
            }
            Some(c) => c.clone(),
        };
        n.insert("content".into(), content);
        for k in ["name", "tool_calls", "tool_call_id", "reasoning_content"] {
            if let Some(v) = o.get(k) {
                if !v.is_null() {
                    n.insert(k.into(), v.clone());
                }
            }
        }
        if !n.contains_key("reasoning_content") {
            if let Some(Value::String(r)) = o.get("reasoning") {
                n.insert("reasoning_content".into(), json!(r));
            }
        }
        out.push(Value::Object(n));
    }
    Ok(out)
}

pub fn prepare(cfg: &ServerConfig, req: &Value) -> Result<Prepared, String> {
    let r = req.as_object().ok_or("the request body must be a JSON object")?;
    let msgs = r.get("messages").and_then(Value::as_array).ok_or("messages must be a list")?;
    if msgs.is_empty() {
        return Err("messages must not be empty".into());
    }
    if let Some(n) = r.get("n").filter(|v| !v.is_null()) {
        if num_i64(n) != Some(1) {
            return Err("only n = 1 is supported".into());
        }
    }
    let mut messages = convert_messages(msgs, cfg.vision_addr.is_some())?;
    messages.iter_mut().for_each(crate::encoding::neutralize_image_placeholder);

    // tools, hosted on a leading system message. Under `tool_choice: "none"` we keep the tool
    // definitions rendered in the prompt so KV prefix cache stays hot across turns, and strip any
    // emitted DSML tool-call blocks in StreamParser (`suppress_tools: true`).
    let tool_choice_none = r.get("tool_choice").and_then(Value::as_str) == Some("none");
    let tools: Vec<Value> = match r.get("tools") {
        Some(Value::Array(ts)) if !ts.is_empty() => ts.iter().map(tool_payload).collect::<Result<_, _>>()?,
        _ => Vec::new(),
    };
    if !tools.is_empty() {
        if messages[0]["role"] != "system" {
            messages.insert(0, json!({"role": "system", "content": ""}));
        }
        messages[0].as_object_mut().unwrap().insert("tools".into(), Value::Array(tools.clone()));
    }

    // Thinking and effort. A request that sends what it sent before is answered as before:
    //   - on: `chat_template_kwargs.thinking` / `.enable_thinking`, a top-level `reasoning_effort`,
    //     `reasoning.effort` or `reasoning.enabled`; otherwise the server default (--thinking). An
    //     effort inside chat_template_kwargs only says how much: alone it does not switch thinking on.
    //   - how much: the effort in chat_template_kwargs, else the top-level one, else `reasoning`'s.
    // Two things are new. The request's own `thinking` field is a switch too. And every explicit
    // off-switch wins: any of the switches set to off, or any effort field saying `none`, gives chat
    // mode whatever else the request carries, so a request never thinks against an off-switch it sent.
    // Every effort field is validated, also one that another field shadows.
    let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
    let reasoning = r.get("reasoning").and_then(Value::as_object);
    let given = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).cloned();
    let top_effort = given(r.get("reasoning_effort"));
    let template_effort = given(ctk.and_then(|c| c.get("reasoning_effort")));
    let nested_effort = given(reasoning.and_then(|c| c.get("effort")));
    let nested_reasoning_effort = given(reasoning.and_then(|c| c.get("reasoning_effort")));
    let mut effort_off = false;
    for effort in [&top_effort, &template_effort, &nested_effort, &nested_reasoning_effort].into_iter().flatten() {
        effort_off |= effort_budget(Some(effort), cfg.default_effort)? == 0;
    }
    let switch = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).map(|v| truthy(Some(v)));
    let switches = [
        r.get("thinking").filter(|v| !v.is_null()).map(thinking_switch).transpose()?.flatten(),
        switch(ctk.and_then(|c| c.get("thinking"))),
        switch(ctk.and_then(|c| c.get("enable_thinking"))),
        switch(reasoning.and_then(|c| c.get("enabled"))),
    ];
    let off = effort_off || switches.contains(&Some(false));
    let asked = switches.contains(&Some(true)) || top_effort.is_some() || nested_effort.is_some();
    let thinking = !off && (asked || cfg.default_thinking);
    // `reasoning.effort`, when the key is there at all, hides `reasoning.reasoning_effort` (as before)
    let nested = given(reasoning.and_then(|c| c.get("effort").or_else(|| c.get("reasoning_effort"))));
    let effort = effort_budget(template_effort.as_ref().or(top_effort.as_ref()).or(nested.as_ref()), cfg.default_effort)?;
    // The encoder accepts 1-100 even in chat mode, where it omits the effort prefix.
    let budget = json!(if effort == 0 { cfg.default_effort } else { effort });
    let mode = if thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
    let mut o = EncodeOptions::new(mode);
    o.reasoning_effort = Some(&budget);
    o.encoding = cfg.encoding;
    let (encoded, images) = encode_messages_prompt(&messages, &o).map_err(|e| format!("cannot encode messages: {e}"))?;
    let prompt = encoded.text;
    let special_spans = encoded.special_spans;
    if images.len() > crate::vision::MAX_IMAGES {
        return Err(format!("at most {} images per request", crate::vision::MAX_IMAGES));
    }

    // sampling and limits
    let max_tokens = match r.get("max_completion_tokens").filter(|v| !v.is_null()).or(r.get("max_tokens").filter(|v| !v.is_null())) {
        None => cfg.max_tokens_cap,
        Some(v) => match num_i64(v) {
            Some(n) if n >= 1 => (n as u64).min(cfg.max_tokens_cap as u64) as u32,
            _ => return Err("max_tokens must be a positive integer".into()),
        },
    };
    let fnum = |k: &str| r.get(k).filter(|v| !v.is_null()).map(|v| num_f64(v).ok_or(format!("{k} must be a number"))).transpose();
    let mut temperature = fnum("temperature")?.map_or(cfg.default_temperature, |t| t as f32);
    let mut top_p = fnum("top_p")?.map_or(cfg.default_top_p, |t| t as f32);
    if !(0.0..=100.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) {
        return Err("temperature must be >= 0 and top_p in [0, 1]".into());
    }
    if top_p == 0.0 {
        temperature = 0.0;
        top_p = 1.0;
    }
    let top_k = fnum("top_k")?.map_or(0, |k| if k > 0.0 { k as u32 } else { 0 });
    let seed = r.get("seed").filter(|v| !v.is_null()).map(|v| num_i64(v).map(|s| s as u64).ok_or("seed must be an integer")).transpose()?;
    let logprobs = truthy(r.get("logprobs"));
    let top_logprobs = match r.get("top_logprobs").filter(|v| !v.is_null()) {
        None => 0u32,
        Some(v) => match num_i64(v) {
            Some(n) if (0..=20).contains(&n) => {
                if !logprobs {
                    return Err("top_logprobs requires logprobs: true".into());
                }
                n as u32
            }
            _ => return Err("top_logprobs must be an integer in 0..=20".into()),
        },
    };
    let stops = match r.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().map(|s| s.as_str().map(str::to_string).ok_or("stop must be strings")).collect::<Result<_, _>>()?,
        _ => return Err("stop must be a string or a list of strings".into()),
    };
    let stop_ids: Vec<u32> = match r.get("stop_token_ids") {
        Some(Value::Array(a)) => a.iter().filter_map(|v| num_i64(v).map(|x| x as u32)).collect(),
        _ => Vec::new(),
    };
    let ignore_eos = truthy(r.get("ignore_eos"));
    let stream = truthy(r.get("stream"));
    let include_usage = truthy(r.get("stream_options").and_then(|s| s.get("include_usage")));
    Ok(Prepared {
        prompt,
        special_spans,
        mode,
        tools: !tools.is_empty() && !tool_choice_none,
        suppress_tools: tool_choice_none,
        stream,
        include_usage,
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        logprobs,
        top_logprobs,
        stops,
        stop_ids,
        ignore_eos,
        prediction: if cfg.prediction { prediction_texts(r.get("prediction")) } else { Vec::new() },
        images,
        rows_held: None,
    })
}

// ------------------------------------------------------------------ generation

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Finish {
    Stop,
    Length,
    ToolCalls,
}

impl Finish {
    fn as_str(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

pub(crate) struct Usage {
    pub(crate) prompt: usize,
    pub(crate) cached: u32,
    pub(crate) completion: usize,
    pub(crate) reasoning: usize,
}

/// How a generation ended: why, what it took, and the stop string that ended it, if one did.
pub(crate) struct End {
    pub(crate) finish: Finish,
    pub(crate) usage: Usage,
    pub(crate) stop_sequence: Option<String>,
}

impl Usage {
    fn json(&self) -> Value {
        json!({"prompt_tokens": self.prompt, "completion_tokens": self.completion,
               "total_tokens": self.prompt + self.completion,
               "prompt_tokens_details": {"cached_tokens": self.cached},
               "completion_tokens_details": {"reasoning_tokens": self.reasoning}})
    }
}

async fn encode_image_subset(
    addr: &str,
    records: &[Value],
    max_rows: usize,
    expected: Option<(&[u32], &[u64])>,
) -> Result<crate::vision::Encoded, String> {
    // Each URL fetch can take 20 s; allow a full 100-image request to finish encoding.
    let timeout = Duration::from_secs(90 + 20 * records.len().saturating_sub(1) as u64);
    let enc = crate::vision::encode(addr, records, timeout, max_rows).await?;
    if let Some((want_rows, want_hashes)) = expected {
        if enc.rows != want_rows || enc.hashes != want_hashes {
            return Err("image encoding changed during sparse-prefix verification".into());
        }
    }
    Ok(enc)
}

fn build_image_part(
    starts: &[u32],
    rows: &[u32],
    hashes: &[u64],
    skipped: usize,
    suffix_enc: Option<crate::vision::Encoded>,
    base_flags: u32,
) -> (u32, Vec<u8>) {
    if skipped > 0 {
        let (lo, hi) = crate::vision::suffix_mask(skipped, rows.len());
        let row_bytes = suffix_enc.as_ref().map_or(&[][..], |e| e.rows_bytes());
        (
            base_flags | FLAG_IMAGES | FLAG_IMAGES_SPARSE,
            crate::vision::sparse_payload(starts, rows, hashes, lo, hi, row_bytes),
        )
    } else {
        let enc = suffix_enc.expect("full image encode when skipped == 0");
        (base_flags | FLAG_IMAGES, crate::vision::payload(starts, enc))
    }
}

/// Held on `Gen` only until the first `Tokens` frame arrives on a sparse-image submit; dropped
/// immediately once the engine accepts the prefix, or consumed at most once on `DoneReason::NeedImages`.
struct SparseImageFallback {
    app: Arc<App>,
    vision_addr: String,
    records: Vec<Value>,
    starts: Vec<u32>,
    rows: Vec<u32>,
    hashes: Vec<u64>,
    max_image_rows: usize,
    base_flags: u32,
    submit_template: Submit,
}

impl Drop for SparseImageFallback {
    fn drop(&mut self) {
        if self.submit_template.base_session_id != 0 {
            let evicted = self.app.sessions.lock().unwrap().unpin_fork(self.submit_template.base_session_id);
            for s in evicted {
                self.app.engine.release(s);
            }
        }
    }
}

impl SparseImageFallback {
    async fn retry(
        self,
        prompt_ids: &[u32],
        q: usize,
    ) -> Result<(u64, mpsc::UnboundedReceiver<EngineEvent>), String> {
        let first_need = self
            .starts
            .iter()
            .zip(&self.rows)
            .position(|(&st, &r)| (st as usize) + (r as usize) > q)
            .unwrap_or(0);
        let prefix_rows: usize = self.rows[..first_need].iter().map(|&r| r as usize).sum();
        let rem_cap = self.max_image_rows.saturating_sub(prefix_rows);
        let subset = &self.records[first_need..];
        let enc = encode_image_subset(
            &self.vision_addr,
            subset,
            rem_cap,
            Some((&self.rows[first_need..], &self.hashes[first_need..])),
        )
        .await?;
        let enc_ms = enc.ms;
        let (flags, images) = build_image_part(&self.starts, &self.rows, &self.hashes, first_need, Some(enc), self.base_flags);
        let mut submit = self.submit_template.clone();
        submit.flags = flags;
        submit.prefix_hint = q as u32;
        submit.prompt = prompt_ids.to_vec();
        submit.images = Some(images);
        let (req_id, rx) = self.app.engine.submit(submit)?;
        eprintln!(
            "req {req_id} images: sparse fallback at q={q}, encoded {} of {} images in {:.0} ms",
            subset.len(),
            self.records.len(),
            enc_ms
        );
        Ok((req_id, rx))
    }
}

/// One request in flight on the engine: decodes, stops, guards and parses its token stream.
pub(crate) struct Gen {
    pub(crate) telemetry: crate::telemetry::Trace,
    app: Arc<App>,
    /// counts the request in flight at the gate until it ends (or its client goes away)
    _pass: Pass,
    req_id: u64,
    session_id: u64,
    prompt_text: String,
    prompt_controls: Option<Vec<(usize, usize)>>,
    pub(crate) prompt_ids: Vec<u32>,
    /// Vision: the prompt's image spans (empty for a text request) — what the session table matches a
    /// reuse on, and what `finish_session` records.
    spans: Vec<(u32, u32, u64)>,
    img_fps: Vec<Option<[u8; 32]>>,
    img_adaptive: bool,
    img_max_rows: usize,
    sparse_fallback: Option<SparseImageFallback>,
    submitted: bool,
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    stop_ids: Vec<u32>,
    stopper: StopMatcher,
    stop_in_bytes: usize,
    stop_out_bytes: usize,
    pending_markers: Vec<(usize, ControlMarker)>,
    parser: StreamParser,
    dec: StreamDecoder,
    /// every id the engine sent (the session holds these)
    ids: Vec<u32>,
    /// ids that count as output (up to a stop string, a loop or a stop id)
    kept: usize,
    want_logprobs: bool,
    n_top_logprobs: usize,
    token_logprobs: Vec<Value>,
    stream_logprobs: Vec<Value>,
    gen_bytes: Vec<u8>,
    gen_ends: Vec<usize>,
    stopped: Option<Finish>,
    loop_aborted: bool,
    done: bool,
    received_at: Instant,
    t0: Instant,
    first_token: Option<Instant>,
    /// this request in the `context_tokens` gauge until DONE (or until it is dropped)
    context: Option<ContextShare>,
    trace_frame: u64,
    trace_last_vis: Option<Instant>,
}

impl Gen {
    /// Feed engine events until something can be sent. Returns the deltas and, at the end, the
    /// finish reason and usage.
    async fn next(&mut self, out: &mut Vec<Delta>) -> Option<Result<End, String>> {
        loop {
            let ev = match self.rx.recv().await {
                Some(ev) => ev,
                None => {
                    if let Some(t) = &mut self.telemetry { t.end("error"); }
                    return Some(Err("engine stream ended".into()));
                }
            };
            match ev {
                EngineEvent::Tokens(t, received) => {
                    if self.sparse_fallback.is_some() {
                        self.sparse_fallback = None;
                    }
                    self.trace_frame += 1;
                    let out_before = out.len();
                    let in_tok_cnt = t.ids.len();
                    let mut in_raw_bytes = 0usize;
                    let mut in_dec_bytes = 0usize;
                    let first_id = t.ids.first().copied().unwrap_or(0);
                    let arr_now = Instant::now();
                    if !t.ids.is_empty() {
                        self.first_token.get_or_insert(arr_now);
                        if let Some(trace) = &mut self.telemetry { trace.frame(received); }
                    }
                    if let Some(c) = &mut self.context {
                        c.grow(t.ids.len());
                    }
                    for (idx, &id) in t.ids.iter().enumerate() {
                        self.ids.push(id);
                        if self.stopped.is_some() {
                            continue;
                        }
                        self.kept = self.ids.len();
                        let tb = self.app.tok.token_bytes(id);
                        in_raw_bytes += tb.len();
                        self.gen_bytes.extend_from_slice(tb);
                        self.gen_ends.push(self.gen_bytes.len());
                        if self.stop_ids.contains(&id) {
                            // a stop id ends the output; its text is not part of the answer
                            self.flush(out);
                            self.stopped = Some(Finish::Stop);
                            continue;
                        }
                        if self.want_logprobs {
                            let lp = t.logprobs.as_ref().and_then(|v| v.get(idx).copied()).unwrap_or(0.0);
                            let mut top_arr = Vec::new();
                            if self.n_top_logprobs > 0 {
                                if let Some(top) = &t.top {
                                    let base = idx * self.n_top_logprobs;
                                    let end = (base + self.n_top_logprobs).min(top.len());
                                    for &(tid, tlp) in &top[base..end] {
                                        let tbytes = self.app.tok.token_bytes(tid);
                                        top_arr.push(json!({
                                            "token": String::from_utf8_lossy(tbytes),
                                            "logprob": tlp,
                                            "bytes": tbytes,
                                        }));
                                    }
                                }
                            }
                            let entry = json!({
                                "token": String::from_utf8_lossy(tb),
                                "logprob": lp,
                                "bytes": tb,
                                "top_logprobs": top_arr,
                            });
                            self.token_logprobs.push(entry.clone());
                            self.stream_logprobs.push(entry);
                        }
                        let mut text = String::new();
                        self.dec.push(&self.app.tok, id, &mut text);
                        in_dec_bytes += text.len();
                        let marker = if self.app.think_end_id == Some(id) {
                            Some(ControlMarker::ThinkEnd)
                        } else if self.app.eos_id == Some(id) {
                            Some(ControlMarker::Eos)
                        } else if self.app.dsml_id == Some(id) {
                            Some(ControlMarker::Dsml)
                        } else {
                            None
                        };
                        let hit = self.push_stop_text(&text, marker, out);
                        if hit {
                            self.stopped = Some(Finish::Stop);
                            self.app.engine.cancel(self.req_id);
                        } else if let Some(g) = &self.app.cfg.loop_guard {
                            let out_ids = &self.ids[..self.kept];
                            let from = out_ids.len().saturating_sub(LINE_WINDOW_TOKENS);
                            let start = if from == 0 { 0 } else { self.gen_ends[from - 1] };
                            let tail = String::from_utf8_lossy(&self.gen_bytes[start..]);
                            let hit_loop = if self.parser.in_tool_block() {
                                g.check_in_tool(out_ids, &tail)
                            } else {
                                g.check(out_ids, &tail)
                            };
                            if let Some(keep) = hit_loop {
                                eprintln!("req {}: repetition loop after {} tokens; keeping {keep}", self.req_id, out_ids.len());
                                self.loop_aborted = true;
                                self.stopped = Some(Finish::Stop);
                                self.app.engine.cancel(self.req_id);
                            }
                        }
                    }
                    let trace_zero = {
                        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        *ON.get_or_init(|| std::env::var("DSGB10_SSE_ZERO_TRACE").ok().as_deref() == Some("1"))
                    };
                    let emitted_deltas = out.len() - out_before;
                    if trace_zero {
                        let dt_ms = self.trace_last_vis.map(|p| arr_now.duration_since(p).as_secs_f64() * 1e3).unwrap_or(0.0);
                        if emitted_deltas == 0 || dt_ms >= 95.0 {
                            eprintln!(
                                "SSE_ZERO_TRACE req={} frame={} n_tok={} id0={} raw_b={} dec_b={} deltas={} dt_vis_ms={:.2} kept={}",
                                self.req_id, self.trace_frame, in_tok_cnt, first_id, in_raw_bytes, in_dec_bytes,
                                emitted_deltas, dt_ms, self.kept
                            );
                        }
                    }
                    if !out.is_empty() {
                        if emitted_deltas > 0 {
                            self.trace_last_vis = Some(arr_now);
                        }
                        return None;
                    }
                }
                EngineEvent::Done(d) => {
                    if d.reason == DoneReason::NeedImages {
                        if let Some(fb) = self.sparse_fallback.take() {
                            self.submitted = false;
                            match fb.retry(&self.prompt_ids, d.cached_tokens as usize).await {
                                Ok((req_id, rx)) => {
                                    self.req_id = req_id;
                                    self.rx = rx;
                                    self.submitted = true;
                                    continue;
                                }
                                Err(e) => {
                                    self.done = true;
                                    if let Some(t) = &mut self.telemetry { t.end("error"); }
                                    self.context.take();
                                    self.app.sessions.lock().unwrap().unplan(self.session_id);
                                    return Some(Err(e));
                                }
                            }
                        }
                    }
                    self.sparse_fallback = None;
                    self.done = true;
                    // the engine is done with it: its tokens leave the in-flight context now
                    self.context.take();
                    if d.reason == DoneReason::Error || d.reason == DoneReason::NeedImages {
                        if let Some(t) = &mut self.telemetry { t.end("error"); }
                        self.app.sessions.lock().unwrap().abandon(self.session_id);
                        self.app.engine.release(self.session_id);
                        return Some(Err(if d.error.is_empty() { "engine error".into() } else { d.error }));
                    }
                    if self.stopped.is_none() {
                        self.flush(out);
                    }
                    let out_before_finish = out.len();
                    self.parser.finish(out);
                    if self.loop_aborted && self.parser.had_incomplete_tool_call() {
                        if let Some(t) = &mut self.telemetry { t.end("error"); }
                        out.truncate(out_before_finish);
                        self.app.sessions.lock().unwrap().abandon(self.session_id);
                        self.app.engine.release(self.session_id);
                        return Some(Err("repetition loop interrupted an incomplete tool call".into()));
                    }
                    if self.parser.duplicate_params() > 0 {
                        eprintln!(
                            "req {}: {} tool-call parameter(s) repeated a name already used in their invoke; the last value wins",
                            self.req_id,
                            self.parser.duplicate_params()
                        );
                    }
                    let finish = if self.parser.tool_calls_seen() > 0 {
                        Finish::ToolCalls
                    } else if let Some(f) = self.stopped {
                        f
                    } else {
                        match d.reason {
                            DoneReason::Stop | DoneReason::Cancelled => Finish::Stop,
                            _ => Finish::Length,
                        }
                    };
                    let kept = &self.ids[..self.kept];
                    let reasoning = match self.app.think_end_id {
                        Some(te) if self.parser_was_thinking() => kept.iter().position(|&x| x == te).unwrap_or(kept.len()),
                        _ => 0,
                    };
                    let usage = Usage { prompt: self.prompt_ids.len(), cached: d.cached_tokens, completion: self.kept, reasoning };
                    if let Some(t) = &mut self.telemetry {
                        t.finish(&d, self.t0, self.first_token, self.kept, self.stopped.is_some());
                    }
                    self.finish_session();
                    let total = self.t0.elapsed().as_secs_f64();
                    let ttft = self.first_token.map_or(total, |t| (t - self.t0).as_secs_f64());
                    if let Some(first_token) = self.first_token {
                        let mut completed = self.app.completion_metrics.lock().unwrap();
                        let prompt = usage.prompt as u64;
                        completed.prompt_tokens += prompt;
                        completed.cached_tokens += u64::from(usage.cached).min(prompt);
                        completed.ttft += first_token - self.received_at;
                        completed.prefill += Duration::from_micros(d.prefill_us);
                        completed.queue += Duration::from_micros(d.queue_us);
                        completed.decode += Duration::from_micros(d.decode_us);
                        completed.count += 1;
                    }
                    if let Some(dir) = &self.app.cfg.dump_dir {
                        // the output's ids: the first `kept` count as output, the rest came after a stop
                        let rec = json!({"req_id": self.req_id, "ids": self.ids, "kept": self.kept, "finish": finish.as_str(),
                            "usage": usage.json(), "ttft_s": ttft, "total_s": total});
                        if let Err(e) = std::fs::write(dir.join(format!("{:06}.out.json", self.req_id)), rec.to_string()) {
                            eprintln!("dump: {e}");
                        }
                    }
                    eprintln!(
                        "req {} session {}: prompt {} (cached {}), completion {}, {}; ttft {:.3} s, {:.1} tok/s",
                        self.req_id,
                        self.session_id,
                        usage.prompt,
                        usage.cached,
                        usage.completion,
                        finish.as_str(),
                        ttft,
                        if total > ttft { usage.completion as f64 / (total - ttft) } else { 0.0 }
                    );
                    let stop_sequence = if finish == Finish::Stop { self.stopper.matched().map(str::to_string) } else { None };
                    return Some(Ok(End { finish, usage, stop_sequence }));
                }
            }
        }
    }

    /// Forward decoded text (and optional authenticated control marker) through StopMatcher into
    /// StreamParser while preserving exact byte offsets across StopMatcher holdback.
    fn push_stop_text(&mut self, text: &str, marker: Option<ControlMarker>, out: &mut Vec<Delta>) -> bool {
        if let Some(kind) = marker {
            if !text.is_empty() {
                self.pending_markers.push((self.stop_in_bytes, kind));
            }
        }
        self.stop_in_bytes += text.len();
        let (pass, hit) = self.stopper.push(text);
        self.emit_passed(&pass, out);
        if hit {
            self.pending_markers.clear();
        }
        hit
    }

    fn emit_passed(&mut self, pass: &str, out: &mut Vec<Delta>) {
        if pass.is_empty() {
            return;
        }
        let start = self.stop_out_bytes;
        let end = start + pass.len();
        self.stop_out_bytes = end;
        let mut local = Vec::new();
        self.pending_markers.retain(|&(abs_off, kind)| {
            if abs_off < start {
                false
            } else if abs_off < end {
                local.push((abs_off - start, kind));
                false
            } else {
                true
            }
        });
        self.parser.push_marked(pass, &local, out);
    }

    /// Pass on the text still held by the decoder and the stop matcher.
    fn flush(&mut self, out: &mut Vec<Delta>) {
        let mut rest = String::new();
        self.dec.finish(&mut rest);
        let hit = self.push_stop_text(&rest, None, out);
        if !hit {
            let tail = self.stopper.finish();
            self.emit_passed(&tail, out);
        }
    }

    fn finish_session(&mut self) {
        // A concurrent planner must not see the old prefix while we build the new history.
        let mut sessions = self.app.sessions.lock().unwrap();
        let mut finished = FinishedSession::new(
            std::mem::take(&mut self.prompt_text),
            std::mem::take(&mut self.prompt_ids),
            std::mem::take(&mut self.spans),
            &self.ids,
            &self.app.tok,
        );
        finished.controls = self.prompt_controls.take();
        finished.img_fps = std::mem::take(&mut self.img_fps);
        finished.img_adaptive = self.img_adaptive;
        finished.img_max_rows = self.img_max_rows;
        let evicted = sessions.finish_prepared(self.session_id, &mut finished);
        drop(sessions);
        drop(finished);
        for s in evicted {
            self.app.engine.release(s);
        }
    }

    fn parser_was_thinking(&self) -> bool {
        self.prompt_text.ends_with(crate::encoding::THINK_START)
    }
}

impl Drop for Gen {
    fn drop(&mut self) {
        if !self.done {
            if let Some(t) = &mut self.telemetry { t.end("cancelled"); }
            if !self.submitted {
                // Dropped while encoding a `NeedImages` fallback before re-submission.
                self.app.sessions.lock().unwrap().unplan(self.session_id);
                return;
            }
            // The client went away mid-request. A cancelled session keeps what it processed, of
            // which what we received is a prefix: still good for the conversation's next turn.
            self.app.engine.cancel(self.req_id);
            self.finish_session();
        }
    }
}

/// Ensures a planned session and its fork-parent reservation are cleaned up if `start()` is
/// cancelled or fails before `Gen` takes ownership.
struct PlanGuard {
    app: Arc<App>,
    session_id: u64,
    base_session_id: u64,
    active: bool,
}

impl PlanGuard {
    fn disarm(mut self) {
        self.active = false;
        let evicted = self.app.sessions.lock().unwrap().unpin_fork(self.base_session_id);
        for s in evicted {
            self.app.engine.release(s);
        }
    }

    fn disarm_transfer_fork_pin(mut self) {
        self.active = false;
    }
}

impl Drop for PlanGuard {
    fn drop(&mut self) {
        if self.active {
            let evicted = {
                let mut t = self.app.sessions.lock().unwrap();
                t.unplan(self.session_id);
                t.unpin_fork(self.base_session_id)
            };
            for s in evicted {
                self.app.engine.release(s);
            }
        }
    }
}

pub(crate) async fn start(app: &Arc<App>, p: &Prepared, pass: Pass, received_at: Instant) -> Result<Gen, ApiError> {
    let unavailable = |msg: String| ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg);
    let Some(info) = app.engine.info() else {
        return Err(unavailable("engine not connected".into()));
    };
    if !p.images.is_empty() {
        return start_images(app, p, pass, info, received_at).await;
    }
    let (plan, prediction, guard, prompt_controls) = {
        let app2 = app.clone();
        let text = p.prompt.clone();
        let special_spans = p.special_spans.clone();
        let parts = p.prediction.clone();
        tokio::task::spawn_blocking(move || {
            // copy drafts: the prediction's ids, its parts kept apart by an id the engine never drafts
            let mut pred: Vec<u32> = Vec::new();
            for part in &parts {
                if pred.len() >= app2.cfg.prediction_max {
                    break;
                }
                if !pred.is_empty() {
                    pred.push(u32::MAX);
                }
                pred.extend(app2.tok.encode_parallel(part, app2.cfg.tokenize_threads));
            }
            pred.truncate(app2.cfg.prediction_max);
            let (plan, released) = if let Some(spans) = &special_spans {
                // Keep tokenization outside the session lock, including on a cache miss.
                let prefix = app2.sessions.try_lock().ok().and_then(|t| t.template_prefix(&text, spans));
                let ids = app2.tok.encode_continuation(&text, spans, prefix, app2.cfg.tokenize_threads);
                app2.sessions.lock().unwrap().plan_ids(ids)
            } else {
                let mut t = app2.sessions.lock().unwrap();
                t.plan(&text, &app2.tok, app2.cfg.tokenize_threads)
            };
            // The blocking task can outlive its caller, so release evictions here after unlocking.
            for s in released {
                app2.engine.release(s);
            }
            let guard = PlanGuard {
                app: app2,
                session_id: plan.session_id,
                base_session_id: plan.base_session_id,
                active: true,
            };
            (plan, pred, guard, special_spans)
        })
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?
    };
    let ctx = info.max_context as usize;
    if plan.ids.len() >= ctx {
        drop(guard);
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("the prompt is {} tokens; the context window is {ctx}", plan.ids.len()),
        ));
    }
    let max_new = (p.max_tokens as usize).min(ctx - plan.ids.len()) as u32;
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    let (gate_in_flight, gate_waiting) = app.gate.load();
    let burst_hint = if plan.reused == 0 && plan.ids.len() >= 9 && plan.ids.len() <= 127 {
        gate_in_flight.saturating_add(gate_waiting).saturating_sub(1).min(3)
    } else {
        0
    };
    let submit = Submit {
        req_id: 0,
        session_id: plan.session_id,
        base_session_id: plan.base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags: FLAG_KEEP
            | if p.seed.is_some() { FLAG_SEED } else { 0 }
            | if p.logprobs { FLAG_LOGPROBS } else { 0 }
            | if prediction.is_empty() { 0 } else { crate::protocol::FLAG_PREDICTION }
            | (burst_hint << crate::protocol::FLAG_BURST_SHIFT),
        n_top_logprobs: p.top_logprobs,
        prefix_hint: plan.reused as u32,
        stop_ids: stop_ids.clone(),
        prompt: plan.ids.clone(),
        images: None,
        prediction,
    };
    let (req_id, rx) = match app.engine.submit(submit) {
        Ok(x) => {
            guard.disarm();
            x
        }
        Err(e) => {
            drop(guard);
            return Err(unavailable(e));
        }
    };
    // where it starts (counts only); rank 0's "serve: req N restart:" line says what the engine found
    eprintln!("req {req_id} plan: {}", plan.describe(p.prompt.len()));
    Ok(Gen {
        telemetry: None,
        app: app.clone(),
        _pass: pass,
        req_id,
        session_id: plan.session_id,
        prompt_text: p.prompt.clone(),
        prompt_controls,
        context: Some(ContextShare::new(&app.context_tokens, plan.ids.len())),
        prompt_ids: plan.ids,
        spans: Vec::new(),
        img_fps: Vec::new(),
        img_adaptive: false,
        img_max_rows: 0,
        sparse_fallback: None,
        submitted: true,
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        stop_in_bytes: 0,
        stop_out_bytes: 0,
        pending_markers: Vec::new(),
        parser: StreamParser::with_tools_config(p.mode, p.tools, p.suppress_tools, p.stream),
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        want_logprobs: p.logprobs,
        n_top_logprobs: p.top_logprobs as usize,
        token_logprobs: Vec::new(),
        stream_logprobs: Vec::new(),
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        loop_aborted: false,
        done: false,
        received_at,
        t0: Instant::now(),
        first_token: None,
        trace_frame: 0,
        trace_last_vis: None,
    })
}

/// A request with images (docs/vision.md): its images through the encoder, the placeholders expanded
/// into their spans, and then the same prefix reuse a text request gets. The images are part of the
/// prompt's identity: a span of the same size with another image spells the same ids, so a session is
/// reused only when the hashes of the images inside the shared prefix are the same (session.rs,
/// `plan_images`). A reused prefix is already in the engine's state; the spans it does not cover are
/// injected as before.
async fn start_images(app: &Arc<App>, p: &Prepared, pass: Pass, info: crate::protocol::HelloEngine, received_at: Instant) -> Result<Gen, ApiError> {
    let bad = |msg: String| ApiError::new(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
    let map_vision_err = |e: String| {
        if crate::vision::is_request_error(&e) {
            bad(e)
        } else {
            ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", e)
        }
    };
    let Some(addr) = app.cfg.vision_addr.clone() else {
        return Err(bad("image, audio and video input are not supported".into()));
    };
    let max_rows = app.cfg.max_image_rows;
    let img_fps: Vec<Option<[u8; 32]>> = p.images.iter().map(crate::vision::inline_fingerprint).collect();
    let allow_sparse = (info.caps & HELLO_CAP_SPARSE_IMAGES) != 0 && crate::vision::sparse_images_enabled();
    let probe = if allow_sparse {
        let app2 = app.clone();
        let text = p.prompt.clone();
        let fps = img_fps.clone();
        tokio::task::spawn_blocking(move || app2.sessions.lock().unwrap().probe_image_prefix(&text, &app2.tok, &fps, max_rows))
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?
    } else {
        None
    };

    let (rows, hashes, mut suffix_enc, mut skipped, mut adaptive, mut encoder_ms) = if let Some(hit) = probe {
        let k = hit.rows.len();
        let prefix_rows: usize = hit.rows.iter().map(|&r| r as usize).sum();
        if prefix_rows > max_rows {
            return Err(bad(crate::vision::too_many_rows_error(max_rows, prefix_rows)));
        }
        if k == p.images.len() {
            (hit.rows, hit.hashes, None, k, hit.adaptive, 0.0)
        } else {
            let tail = &p.images[k..];
            let rem_cap = max_rows - prefix_rows;
            if rem_cap == 0 {
                return Err(bad(crate::vision::too_many_rows_error(max_rows, prefix_rows + 1)));
            }
            let enc = encode_image_subset(&addr, tail, rem_cap, None).await.map_err(map_vision_err)?;
            let ms = enc.ms;
            let mut all_rows = hit.rows;
            all_rows.extend_from_slice(&enc.rows);
            let mut all_hashes = hit.hashes;
            all_hashes.extend_from_slice(&enc.hashes);
            let ad = hit.adaptive || crate::vision::is_adaptive_hash(&img_fps[k..], &enc.hashes);
            (all_rows, all_hashes, Some(enc), k, ad, ms)
        }
    } else {
        let enc = encode_image_subset(&addr, &p.images, max_rows, None).await.map_err(map_vision_err)?;
        let (r, h, ms) = (enc.rows.clone(), enc.hashes.clone(), enc.ms);
        let ad = crate::vision::is_adaptive_hash(&img_fps, &h);
        (r, h, Some(enc), 0usize, ad, ms)
    };

    let ids = {
        let (app2, ep) = (app.clone(), EncodedPrompt { text: p.prompt.clone(), special_spans: p.special_spans.clone() });
        tokio::task::spawn_blocking(move || app2.tok.encode_prompt(&ep, app2.cfg.tokenize_threads))
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?
    };
    let (ids, starts) = crate::vision::expand(&ids, &rows).map_err(bad)?;
    let (n_images, n_rows) = (rows.len(), rows.iter().sum::<u32>());
    // the encoder has said what the images really take: hold that, not the estimate
    if let Some(held) = &p.rows_held {
        held.shrink_to(n_rows as usize);
    }
    let spans: Vec<(u32, u32, u64)> =
        starts.iter().zip(&rows).zip(&hashes).map(|((&s, &r), &h)| (s, r, h)).collect();
    let (plan, guard) = {
        let app2 = app.clone();
        let text = p.prompt.clone();
        let want = spans.clone();
        tokio::task::spawn_blocking(move || {
            let (plan, released) = {
                let mut t = app2.sessions.lock().unwrap();
                t.plan_images(&text, &app2.tok, &want, &ids)
            };
            for s in released {
                app2.engine.release(s);
            }
            let guard = PlanGuard {
                app: app2,
                session_id: plan.session_id,
                base_session_id: plan.base_session_id,
                active: true,
            };
            (plan, guard)
        })
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?
    };
    let ctx = info.max_context as usize;
    if plan.ids.len() >= ctx {
        drop(guard);
        return Err(bad(format!("the prompt is {} tokens with its images; the context window is {ctx}", plan.ids.len())));
    }
    // If a concurrent update shortened `plan.reused` below an omitted prefix span, encode the
    // uncovered tail before submitting so the engine does not have to ask for it.
    if skipped > 0 {
        let first_uncovered = starts
            .iter()
            .zip(&rows)
            .take(skipped)
            .position(|(&st, &r)| (st as usize) + (r as usize) > plan.reused);
        if let Some(from) = first_uncovered {
            let prefix_rows: usize = rows[..from].iter().map(|&r| r as usize).sum();
            let enc = encode_image_subset(
                &addr,
                &p.images[from..],
                max_rows.saturating_sub(prefix_rows),
                Some((&rows[from..], &hashes[from..])),
            )
            .await
            .map_err(map_vision_err)?;
            encoder_ms += enc.ms;
            adaptive = adaptive || crate::vision::is_adaptive_hash(&img_fps[from..], &enc.hashes);
            suffix_enc = Some(enc);
            skipped = from;
        }
    }
    let max_new = (p.max_tokens as usize).min(ctx - plan.ids.len()) as u32;
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    let base_flags = FLAG_KEEP
        | if p.seed.is_some() { FLAG_SEED } else { 0 }
        | if p.logprobs { FLAG_LOGPROBS } else { 0 };
    let (flags, images_part) = build_image_part(&starts, &rows, &hashes, skipped, suffix_enc, base_flags);
    let submit_template = Submit {
        req_id: 0,
        session_id: plan.session_id,
        base_session_id: plan.base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags,
        n_top_logprobs: p.top_logprobs,
        prefix_hint: plan.reused as u32,
        stop_ids: stop_ids.clone(),
        prompt: Vec::new(),
        images: None,
        prediction: Vec::new(),
    };
    let submit = Submit { prompt: plan.ids.clone(), images: Some(images_part), ..submit_template.clone() };
    let (req_id, rx) = match app.engine.submit(submit) {
        Ok(x) => x,
        Err(e) => {
            drop(guard);
            return Err(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", e));
        }
    };
    let fallback = if skipped > 0 {
        guard.disarm_transfer_fork_pin();
        Some(SparseImageFallback {
            app: app.clone(),
            vision_addr: addr,
            records: p.images.clone(),
            starts,
            rows,
            hashes,
            max_image_rows: max_rows,
            base_flags,
            submit_template,
        })
    } else {
        guard.disarm();
        None
    };
    eprintln!(
        "req {req_id} images: {n_images} ({n_rows} rows, {skipped} skipped), encoder {encoder_ms:.0} ms; prompt {} ids; plan: {}",
        plan.ids.len(),
        plan.describe(p.prompt.len())
    );
    Ok(Gen {
        telemetry: None,
        app: app.clone(),
        _pass: pass,
        req_id,
        session_id: plan.session_id,
        prompt_text: p.prompt.clone(),
        prompt_controls: None,
        context: Some(ContextShare::new(&app.context_tokens, plan.ids.len())),
        prompt_ids: plan.ids,
        spans,
        img_fps,
        img_adaptive: adaptive,
        img_max_rows: max_rows,
        sparse_fallback: fallback,
        submitted: true,
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        stop_in_bytes: 0,
        stop_out_bytes: 0,
        pending_markers: Vec::new(),
        parser: StreamParser::with_tools_config(p.mode, p.tools, p.suppress_tools, p.stream),
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        want_logprobs: p.logprobs,
        n_top_logprobs: p.top_logprobs as usize,
        token_logprobs: Vec::new(),
        stream_logprobs: Vec::new(),
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        loop_aborted: false,
        done: false,
        received_at,
        t0: Instant::now(),
        first_token: None,
        trace_frame: 0,
        trace_last_vis: None,
    })
}

/// A request that may be answered: its prompt, the record --dump-dir keeps of it, and its pass at the
/// gate (none for a stream that waits there: it starts at once and waits inside).
pub(crate) struct Admitted {
    pub(crate) p: Prepared,
    pub(crate) req: Value,
    pub(crate) pass: Option<Pass>,
    pub(crate) received_at: Instant,
}

/// What every generating route does with an OpenAI-shaped request before it answers: video expanded,
/// the prompt rendered, the image budget held, and the gate. `record` is what --dump-dir writes as the
/// request (the client's own body when the route translated it), by default `req` itself.
pub(crate) async fn admit(app: &Arc<App>, mut req: Value, record: Option<Value>, received_at: Instant) -> Result<Admitted, ApiError> {
    let has_media = req.get("messages").and_then(Value::as_array).map_or(false, |ms| {
        ms.iter().any(|m| {
            m.get("content").and_then(Value::as_array).map_or(false, |parts| {
                parts.iter().any(|p| matches!(p.get("type").and_then(Value::as_str), Some("image_url" | "video_url" | "input_image")))
            })
        })
    });
    if let Err((lvl, avail_mib)) = app.pressure.check_admit(has_media) {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "memory_pressure",
            format!("server under unified-memory pressure ({}, {avail_mib} MiB available); retry shortly", lvl.as_str()),
        ));
    }
    if let Err(e) = crate::video::expand(&mut req, app.cfg.vision_addr.as_deref()).await {
        return Err(if e.starts_with("cannot read") { ApiError::bad_request(e) } else { ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", e) });
    }
    let mut p = prepare(&app.cfg, &req).map_err(ApiError::bad_request)?;
    hold_image_rows_or(&app.cfg, &app.image_rows, &mut p)?;
    // The parsed request is only read again by --dump-dir's record.
    let req = if app.cfg.dump_dir.is_some() { record.unwrap_or(req) } else { Value::Null };
    // While the engine is down (the ring lent to a job, or a restart) a request waits at the gate. A
    // stream that has to wait starts at once and carries comments meanwhile, so that its client's
    // timeout sees bytes; refused, it ends with an error event. Anything else waits here, refused with
    // 503 and Retry-After.
    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return Ok(Admitted { p, req, pass: None, received_at });
    }
    let pass = app.gate.enter(&app.engine).await.map_err(refused)?;
    Ok(Admitted { p, req, pass: Some(pass), received_at })
}

/// A non-streamed answer: everything the model said, and how it ended.
pub(crate) async fn collect(gen: &mut Gen) -> Result<(Vec<Delta>, End), ApiError> {
    let mut all = Vec::new();
    let mut out = Vec::new();
    loop {
        let end = gen.next(&mut out).await;
        all.append(&mut out);
        match end {
            None => continue,
            Some(Ok(end)) => return Ok((all, end)),
            Some(Err(e)) => {
                if e.starts_with("numerical_corruption") {
                    return Err(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "numerical_error", e));
                }
                return Err(ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e));
            }
        }
    }
}

async fn chat(State(app): State<Arc<App>>, headers: HeaderMap, body: axum::body::Body) -> Response {
    let received_at = Instant::now();
    if let Err(e) = check_auth(&app, &headers) {
        return e.response();
    }
    let trace = crate::telemetry::begin(&headers, "/v1/chat/completions", received_at);
    let body = match read_body(&app, body).await {
        Ok(b) => b,
        Err(e) => return e.response(),
    };
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    // A request with inline images is megabytes: each copy is freed when its last reader is done,
    // rather than held until the answer ends. The body's bytes are not needed once parsed.
    drop(body);
    let Admitted { p, req, pass, received_at } = match admit(&app, req, None, received_at).await {
        Ok(a) => a,
        Err(e) => return e.response(),
    };
    if p.stream {
        let wire = OpenAiWire { id: format!("chatcmpl-{}", app.random_hex(24)), created: now_secs(), include_usage: p.include_usage, app: app.clone() };
        return stream(app, p, req, pass, received_at, wire, trace);
    }
    let mut gen = match start(&app, &p, pass.expect("a request that is not a stream has passed the gate"), received_at).await {
        Ok(g) => g,
        Err(e) => return e.response(),
    };
    gen.telemetry = trace;
    dump(&app, &req, &p, &gen);
    let id = format!("chatcmpl-{}", app.random_hex(24));
    let created = now_secs();
    let model = app.cfg.model_name.clone();
    // non-streaming
    let (deltas, End { finish, usage, .. }) = match collect(&mut gen).await {
        Ok(x) => x,
        Err(e) => return e.response(),
    };
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    for d in deltas {
        match d {
            Delta::Reasoning(s) => reasoning.push_str(&s),
            Delta::Content(s) => content.push_str(&s),
            Delta::ToolCall(_, name, args) => calls.push(tool_call_json(app.cfg.encoding, None, app.random_hex(24), &name, args)),
            Delta::ToolCallStart(_, _) | Delta::ToolCallArgs(_, _) | Delta::ToolCallEnd(_) => {}
        }
    }
    let mut message = json!({"role": "assistant",
        "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { json!(content) }});
    if p.mode == ThinkingMode::Thinking {
        message["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    let logprobs_val = if p.logprobs { json!({"content": gen.token_logprobs}) } else { Value::Null };
    let body = json!({"id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": message, "logprobs": logprobs_val, "finish_reason": finish.as_str()}],
        "usage": usage.json()});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

/// The request's record, with --dump-dir.
pub(crate) fn dump(app: &App, req: &Value, p: &Prepared, gen: &Gen) {
    if let Some(dir) = &app.cfg.dump_dir {
        let rec = json!({"request": req, "prompt": p.prompt, "ids": gen.prompt_ids, "session": gen.session_id, "req_id": gen.req_id});
        if let Err(e) = std::fs::write(dir.join(format!("{:06}.json", gen.req_id)), rec.to_string()) {
            eprintln!("dump: {e}");
        }
    }
}

/// How a streamed route writes SSE events from the shared `stream` driver.
pub(crate) trait Wire: Send + 'static {
    /// Emitted once the engine has accepted the request and its prompt token count is known.
    fn start(&mut self, prompt_tokens: usize) -> Vec<Event>;
    /// Emitted for each parsed piece of the model's output.
    fn delta(&mut self, d: Delta) -> Vec<Event>;
    /// Emitted with optional per-token logprobs when the client requested `logprobs: true`.
    fn delta_with_logprobs(&mut self, d: Delta, _lp: Option<Vec<Value>>) -> Vec<Event> {
        self.delta(d)
    }
    /// Emitted when generation ends cleanly.
    fn finish(&mut self, end: &End) -> Vec<Event>;
    /// Emitted if the stream fails while waiting at the gate, starting, or mid-generation.
    fn error(&mut self, e: &ApiError) -> Vec<Event>;
    /// What a stream sends when nothing else has been sent for KEEP_ALIVE.
    fn keep_alive(&self) -> KeepAlive {
        KeepAlive::new().interval(KEEP_ALIVE)
    }
}

/// OpenAI's chat.completion.chunk stream, ended by `[DONE]`.
struct OpenAiWire {
    app: Arc<App>,
    id: String,
    created: u64,
    include_usage: bool,
}

impl OpenAiWire {
    fn chunk(&self, delta: Value, logprobs: Value, finish: Option<&str>) -> Event {
        let v = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.app.cfg.model_name,
                       "choices": [{"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish}]});
        Event::default().data(v.to_string())
    }
}

impl Wire for OpenAiWire {
    fn start(&mut self, _prompt_tokens: usize) -> Vec<Event> {
        vec![self.chunk(json!({"role": "assistant", "content": ""}), Value::Null, None)]
    }
    fn delta(&mut self, d: Delta) -> Vec<Event> {
        self.delta_with_logprobs(d, None)
    }
    fn delta_with_logprobs(&mut self, d: Delta, lp: Option<Vec<Value>>) -> Vec<Event> {
        let delta = match d {
            Delta::Reasoning(s) => json!({"reasoning_content": s}),
            Delta::Content(s) => json!({"content": s}),
            Delta::ToolCall(i, name, args) => {
                json!({"tool_calls": [tool_call_json(self.app.cfg.encoding, Some(i), self.app.random_hex(24), &name, args)]})
            }
            Delta::ToolCallStart(i, name) => {
                json!({"tool_calls": [tool_call_json(self.app.cfg.encoding, Some(i), self.app.random_hex(24), &name, String::new())]})
            }
            Delta::ToolCallArgs(i, frag) => {
                json!({"tool_calls": [{"index": i, "function": {"arguments": frag}}]})
            }
            Delta::ToolCallEnd(_) => return Vec::new(),
        };
        let lp_val = match lp {
            Some(v) if !v.is_empty() => json!({"content": v}),
            _ => Value::Null,
        };
        vec![self.chunk(delta, lp_val, None)]
    }
    fn finish(&mut self, end: &End) -> Vec<Event> {
        let mut events = vec![self.chunk(json!({}), Value::Null, Some(end.finish.as_str()))];
        if self.include_usage {
            let v = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created,
                           "model": self.app.cfg.model_name, "choices": [], "usage": end.usage.json()});
            events.push(Event::default().data(v.to_string()));
        }
        events.push(Event::default().data("[DONE]"));
        events
    }
    fn error(&mut self, e: &ApiError) -> Vec<Event> {
        vec![Event::default().data(e.json().to_string()), Event::default().data("[DONE]")]
    }
}

/// Send events in order; false once the client has gone.
async fn send_all(tx: &mpsc::Sender<Event>, events: Vec<Event>) -> bool {
    for e in events {
        if tx.send(e).await.is_err() {
            return false;
        }
    }
    true
}

fn sse_pace_ms(interval_ms: f64, cap_ms: f64) -> f64 {
    interval_ms.clamp(cap_ms.min(6.0), cap_ms)
}

/// A streamed answer, written by `wire`. Without a pass it waits at the gate first: the stream starts
/// at once with a comment saying why, and a refusal (the hold limit, a shutdown) is its error event.
/// Any stream gets the wire's keep-alive after KEEP_ALIVE without an event (waiting at the gate, or
/// for a long prefill).
pub(crate) fn stream<W: Wire>(app: Arc<App>, p: Prepared, req: Value, pass: Option<Pass>, received_at: Instant,
                              mut wire: W, mut trace: crate::telemetry::Trace) -> Response {
    let keep_alive = wire.keep_alive();
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let pass = match pass {
            Some(pass) => pass,
            None => {
                let why = if app.gate.held() { "the ring is lent to a development job" } else { "the engine is not connected" };
                let note = format!("waiting for the engine ({why}), up to {} s", app.gate.hold_limit().as_secs());
                if tx.send(Event::default().comment(note)).await.is_err() {
                    if let Some(t) = &mut trace { t.end("cancelled"); }
                    return;
                }
                tokio::select! {
                    r = app.gate.enter(&app.engine) => match r {
                        Ok(pass) => pass,
                        Err(r) => {
                            send_all(&tx, wire.error(&refused(r))).await;
                            return;
                        }
                    },
                    _ = tx.closed() => {
                        if let Some(t) = &mut trace { t.end("cancelled"); }
                        return;
                    }
                }
            }
        };
        // Dropping start stops waiting for the encoder. It cannot interrupt work already
        // running there or a synchronous engine submit. After submit, Gen owns cancellation.
        let mut gen = tokio::select! {
            biased;
            _ = tx.closed() => {
                if let Some(t) = &mut trace { t.end("cancelled"); }
                return;
            }
            r = start(&app, &p, pass, received_at) => match r {
                Ok(g) => g,
                Err(e) => {
                    send_all(&tx, wire.error(&e)).await;
                    return;
                }
            },
        };
        gen.telemetry = trace;
        dump(&app, &req, &p, &gen);
        if !send_all(&tx, wire.start(gen.prompt_ids.len())).await {
            return;
        }
        let pace_cap_ms: f64 = std::env::var("DSGB10_SSE_PACE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(24)
            .min(40) as f64;
        let max_hold = Duration::from_millis(35);
        let mut pending: std::collections::VecDeque<(Event, tokio::time::Instant)> = std::collections::VecDeque::new();
        let mut last_send: Option<tokio::time::Instant> = None;
        let mut last_step_at: Option<tokio::time::Instant> = None;
        let mut cur_burst: f64 = 0.0;
        let mut step_ema_ms: f64 = 38.0;
        let mut burst_ema: f64 = 2.0;
        let mut next_send: tokio::time::Instant = tokio::time::Instant::now();
        let mut out = Vec::new();
        let mut finished: Option<Result<End, String>> = None;
        let urgent_prefix_on = std::env::var("DSGB10_SSE_URGENT_PREFIX")
            .ok()
            .map(|v| v != "0")
            .unwrap_or(true);
        let mut urgent_remaining: usize = 0;
        let compute_deadline = |front_ts: tokio::time::Instant,
                                queue_len: usize,
                                prev_send: Option<tokio::time::Instant>,
                                s_ema: f64,
                                b_ema: f64| -> tokio::time::Instant {
            let now = tokio::time::Instant::now();
            let hard = front_ts + max_hold;
            let Some(prev) = prev_send else {
                return now;
            };
            let target_ms = if queue_len > 8 {
                2.0
            } else {
                sse_pace_ms(s_ema / b_ema.max(1.0), pace_cap_ms)
            };
            // Bounded 1-event reserve: when only 1 event is queued and steps are slow (>28 ms),
            // allow a modest half-step cushion (still strictly capped by `hard = front_ts + 35 ms`)
            // so singleton steps don't expose raw 40-50 ms GPU gaps.
            let desired = if queue_len == 1 && s_ema > 28.0 {
                prev + Duration::from_secs_f64((target_ms * 1.15).min(pace_cap_ms) / 1e3)
            } else {
                prev + Duration::from_secs_f64(target_ms / 1e3)
            };
            desired.min(hard)
        };
        loop {
            // If stream is finished, flush all pending events immediately without pacing.
            if let Some(end) = finished.take() {
                while let Some((ev, _)) = pending.pop_front() {
                    if tx.send(ev).await.is_err() {
                        return;
                    }
                }
                match end {
                    Ok(end) => {
                        send_all(&tx, wire.finish(&end)).await;
                    }
                    Err(e) => {
                        send_all(&tx, wire.error(&ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e))).await;
                    }
                }
                break;
            }
            if pace_cap_ms <= 0.0 {
                let end = tokio::select! {
                    biased;
                    _ = tx.closed() => return,
                    end = gen.next(&mut out) => end,
                };
                let mut lp_once = if gen.want_logprobs && !gen.stream_logprobs.is_empty() {
                    Some(std::mem::take(&mut gen.stream_logprobs))
                } else {
                    None
                };
                for d in out.drain(..) {
                    let lp = if matches!(d, Delta::Content(_)) { lp_once.take() } else { None };
                    if !send_all(&tx, wire.delta_with_logprobs(d, lp)).await {
                        return;
                    }
                }
                if end.is_some() {
                    finished = end;
                }
                continue;
            }
            // Due-sender priority: if the front event's deadline has already passed (or urgent prefix active), send it before polling gen.
            if !pending.is_empty() && (urgent_remaining > 0 || tokio::time::Instant::now() >= next_send) {
                if let Some((ev, _)) = pending.pop_front() {
                    if tx.send(ev).await.is_err() {
                        return;
                    }
                    let sent_at = tokio::time::Instant::now();
                    last_send = Some(sent_at);
                    urgent_remaining = urgent_remaining.saturating_sub(1);
                    if urgent_remaining > 0 {
                        next_send = sent_at;
                    } else if let Some((_, front_ts)) = pending.front() {
                        next_send = compute_deadline(*front_ts, pending.len(), last_send, step_ema_ms, burst_ema);
                    }
                    continue;
                }
            }
            tokio::select! {
                biased;
                _ = tx.closed() => return, // client disconnected: drop gen to cancel immediately
                _ = tokio::time::sleep_until(next_send), if !pending.is_empty() => {
                    if let Some((ev, _)) = pending.pop_front() {
                        if tx.send(ev).await.is_err() {
                            return;
                        }
                        let sent_at = tokio::time::Instant::now();
                        last_send = Some(sent_at);
                        urgent_remaining = urgent_remaining.saturating_sub(1);
                        if urgent_remaining > 0 {
                            next_send = sent_at;
                        } else if let Some((_, front_ts)) = pending.front() {
                            next_send = compute_deadline(*front_ts, pending.len(), last_send, step_ema_ms, burst_ema);
                        }
                    }
                }
                end = gen.next(&mut out) => {
                    let now = tokio::time::Instant::now();
                    let mut lp_once = if gen.want_logprobs && !gen.stream_logprobs.is_empty() {
                        Some(std::mem::take(&mut gen.stream_logprobs))
                    } else {
                        None
                    };
                    let mut urgent = false;
                    let mut added = 0usize;
                    for d in out.drain(..) {
                        let is_tool_start = matches!(d, Delta::ToolCallStart(_, _));
                        let lp = if matches!(d, Delta::Content(_)) { lp_once.take() } else { None };
                        for ev in wire.delta_with_logprobs(d, lp) {
                            pending.push_back((ev, now));
                            added += 1;
                        }
                        if is_tool_start {
                            urgent = true;
                            if urgent_prefix_on {
                                urgent_remaining = pending.len();
                            }
                        }
                    }
                    if added > 0 {
                        match last_step_at {
                            Some(prev) => {
                                let dt_ms = now.saturating_duration_since(prev).as_secs_f64() * 1e3;
                                if dt_ms > 8.0 {
                                    // New verify step arrived; update paired EMAs (ignore prefill pauses >120 ms).
                                    if dt_ms <= 120.0 {
                                        step_ema_ms = 0.8 * step_ema_ms + 0.2 * dt_ms;
                                        if cur_burst > 0.0 {
                                            burst_ema = 0.8 * burst_ema + 0.2 * cur_burst;
                                        }
                                    }
                                    cur_burst = added as f64;
                                    last_step_at = Some(now);
                                } else {
                                    cur_burst += added as f64;
                                }
                            }
                            None => {
                                last_step_at = Some(now);
                                cur_burst = added as f64;
                            }
                        }
                        if last_send.is_none() || urgent || urgent_remaining > 0 {
                            // FIFO urgent flush: flush all queued events up to and including urgent start.
                            next_send = now;
                        } else if let Some((_, front_ts)) = pending.front() {
                            next_send = compute_deadline(*front_ts, pending.len(), last_send, step_ema_ms, burst_ema);
                        }
                    }
                    if end.is_some() {
                        finished = end;
                    }
                }
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    Sse::new(stream).keep_alive(keep_alive).into_response()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn sse_pacing_respects_caps_below_the_usual_floor() {
        for cap in [0.0, 1.0, 5.0, 6.0, 24.0, 40.0] {
            assert_eq!(sse_pace_ms(2.0, cap), cap.min(6.0));
            assert_eq!(sse_pace_ms(19.0, cap), cap.min(19.0));
            assert_eq!(sse_pace_ms(50.0, cap), cap);
        }
    }

    #[test]
    fn context_share_holds_prompt_and_tokens_until_dropped() {
        let gauge = Arc::new(AtomicU64::new(0));
        let mut a = ContextShare::new(&gauge, 10);
        let b = ContextShare::new(&gauge, 5);
        a.grow(3);
        assert_eq!(gauge.load(Ordering::Relaxed), 18);
        drop(b);
        assert_eq!(gauge.load(Ordering::Relaxed), 13, "a request leaves exactly its own share");
        let mut slot = Some(a);
        slot.take();
        assert_eq!(gauge.load(Ordering::Relaxed), 0, "taking the share at DONE releases it");
    }

    pub(crate) fn cfg() -> ServerConfig {
        ServerConfig {
            model_name: "m".into(),
            api_key: None,
            max_tokens_cap: 32768,
            prediction: true,
            prediction_max: 65536,
            default_effort: 75,
            encoding: Encoding::V41,
            default_thinking: false,
            default_temperature: 1.0,
            default_top_p: 0.95,
            loop_guard: None,
            tokenize_threads: 1,
            dump_dir: None,
            hold: Duration::from_secs(600),
            vision_addr: None,
            max_image_rows: crate::vision::DEFAULT_MAX_IMAGE_ROWS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            body_timeout: Some(Duration::from_secs(DEFAULT_BODY_TIMEOUT_S)),
            max_image_rows_in_flight: crate::vision::DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT,
            table_max_sessions: 256,
            table_max_tokens: 16 << 20,
        }
    }

    #[test]
    fn predictions() {
        let m = json!([{"role": "user", "content": "hi"}]);
        let p = |pred: Value| prepare(&cfg(), &json!({"messages": m, "prediction": pred})).unwrap().prediction;
        assert_eq!(p(json!({"type": "content", "content": "abc"})), vec!["abc".to_string()]);
        assert_eq!(
            p(json!({"type": "content", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": ""}, {"type": "text", "text": "b"}]})),
            vec!["a".to_string(), "b".to_string()]
        );
        // anything else is no prediction, never an error
        for bad in [
            json!(null),
            json!("text"),
            json!(7),
            json!([1, 2]),
            json!({}),
            json!({"type": "content"}),
            json!({"type": "content", "content": 5}),
            json!({"type": "content", "content": ""}),
            json!({"type": "other", "content": "abc"}),
            json!({"content": "abc"}),
            json!({"type": "content", "content": [{"type": "image", "text": "a"}]}),
            json!({"type": "content", "content": [{"type": "text"}]}),
            json!({"type": "content", "content": ["a"]}),
            json!({"type": "content", "content": {"text": "a"}}),
        ] {
            assert!(p(bad.clone()).is_empty(), "{bad}");
        }
        // off (the default): the field is ignored
        let mut c = cfg();
        c.prediction = false;
        let off = prepare(&c, &json!({"messages": m, "prediction": {"type": "content", "content": "abc"}})).unwrap();
        assert!(off.prediction.is_empty());
        assert!(prepare(&cfg(), &json!({"messages": m})).unwrap().prediction.is_empty());
    }

    #[test]
    fn efforts() {
        for &(name, budget) in EFFORT_LEVELS {
            assert_eq!(effort_budget(Some(&json!(name)), 75).unwrap(), budget.unwrap_or(75));
        }
        for (v, want) in [(json!(30), 30), (json!(0.5), 50), (json!(80.0), 80)] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want);
        }
        for v in [json!("banana"), json!("4o"), json!(""), json!("0"), json!("101"), json!(true), json!(0), json!(101), json!(-5), json!(1.5e3)] {
            let e = effort_budget(Some(&v), 75).expect_err(&v.to_string());
            assert!(e.contains(&format!("invalid reasoning_effort {v};")), "the message quotes what was sent: {e}");
        }
    }

    /// What this server answered before the validation, for every input it took: the same budget now.
    #[test]
    fn efforts_keep_their_earlier_values() {
        for (v, want) in [
            (json!("low"), 50),
            (json!("medium"), 75),
            (json!("high"), 75),
            (json!("xhigh"), 75),
            (json!("max"), 100),
            (json!("HIGH"), 75),
            (json!(" Max "), 100),
            (json!(40), 40),
            (json!("40"), 40),
            (json!(1), 1),
            (json!(100), 100),
            (json!(0.5), 50),
            (json!(80.0), 80),
            (json!("0.5"), 50),
            (json!("1"), 100),
            (json!(1.0), 100),
        ] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want, "{v}");
        }
        // medium is the server's default effort (--effort), as before
        assert_eq!(effort_budget(Some(&json!("medium")), 60).unwrap(), 60);
        assert_eq!(effort_budget(None, 60).unwrap(), 60);
        // the new names
        assert_eq!(effort_budget(Some(&json!("none")), 75).unwrap(), 0);
        assert_eq!(effort_budget(Some(&json!("minimal")), 75).unwrap(), 1);
        assert_eq!(effort_budget(Some(&json!("ultra")), 75).unwrap(), 95);
        // through a request, at the top level and through the aliases, in the prompt the model sees
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let cfg = ServerConfig { encoding, ..cfg() };
            for (v, want) in [(json!("low"), 50), (json!("medium"), 75), (json!("xhigh"), 75), (json!(40), 40), (json!("40"), 40), (json!(0.3), 30)] {
                for field in ["top", "template", "reasoning"] {
                    let mut r = request();
                    match field {
                        "top" => r["reasoning_effort"] = v.clone(),
                        "template" => r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": v}),
                        _ => r["reasoning"] = json!({"effort": v}),
                    }
                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("{field} {v}: {e}"));
                    assert_eq!(p.mode, ThinkingMode::Thinking, "{field} {v}");
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {want} ")), "{field} {v}");
                }
            }
        }
    }

    fn request() -> Value {
        json!({"messages": [{"role": "user", "content": "hi"}]})
    }

    /// A server started with --thinking.
    fn cfg_thinking() -> ServerConfig {
        ServerConfig { default_thinking: true, ..cfg() }
    }

    #[test]
    fn thinking_is_off_unless_asked() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            // the server default: a request with no thinking field is answered in chat mode
            let cfg = ServerConfig { encoding, ..cfg() };
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Chat);
            assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"));
            // a request can still ask for it
            let mut r = request();
            r["reasoning_effort"] = json!("high");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["chat_template_kwargs"] = json!({"thinking": true});
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            // --thinking makes it the server-wide default, and a request can still switch it off
            let cfg = ServerConfig { encoding, ..cfg_thinking() };
            assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["reasoning_effort"] = json!("none");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Chat);
        }
    }

    #[test]
    fn default_thinking_and_named_efforts() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let mut cfg = cfg_thinking();
            cfg.encoding = encoding;
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Thinking);
            assert!(p.prompt.contains("Reasoning Effort: 75 "));
            assert!(p.prompt.ends_with("<think>"));
            for &(name, budget) in EFFORT_LEVELS {
                let mut r = request();
                r["reasoning_effort"] = json!(name);
                let p = prepare(&cfg, &r).unwrap();
                if name == "none" {
                    assert_eq!(p.mode, ThinkingMode::Chat);
                    assert!(!p.prompt.contains("Reasoning Effort:"));
                    assert!(!p.prompt.ends_with("<think>"));
                } else {
                    let budget = budget.unwrap_or(cfg.default_effort);
                    assert_eq!(p.mode, ThinkingMode::Thinking);
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")), "{name}");
                }
            }
        }
    }

    #[test]
    fn effort_validation_and_precedence() {
        for bad in [json!("banana"), json!("hihg"), json!(""), json!(true), json!(0), json!(101), json!([]), json!({})] {
            let mut r = request();
            r["reasoning_effort"] = bad;
            r["chat_template_kwargs"] = json!({"thinking": false});
            let error = prepare(&cfg(), &r).err().expect("invalid API effort must fail even with thinking off");
            assert!(error.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"));
        }
        let mut r = request();
        r["reasoning_effort"] = json!("none");
        r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": "max"});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        // an explicit off-switch wins over an effort, as it always did
        r["reasoning_effort"] = json!("minimal");
        r["chat_template_kwargs"] = json!({"thinking": false});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
        r["chat_template_kwargs"] = json!({"reasoning_effort": "banana"});
        assert!(prepare(&cfg(), &r).is_err());
    }

    #[test]
    fn thinking_field_is_honoured() {
        let with = |cfg: &ServerConfig, extra: Value| {
            let mut r = request();
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            prepare(cfg, &r)
        };
        for cfg in [cfg(), cfg_thinking()] {
            // disabled switches thinking off whatever the server default, and whatever else asks for it
            for off in [
                json!({"thinking": {"type": "disabled"}}),
                json!({"thinking": false}),
                json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"}),
                json!({"thinking": {"type": "disabled"}, "chat_template_kwargs": {"thinking": true}}),
                json!({"thinking": {"type": "disabled"}, "reasoning": {"enabled": true, "effort": "max"}}),
                // and so does every other off-switch, against the request's own "enabled"
                json!({"thinking": {"type": "enabled"}, "reasoning_effort": "none"}),
                json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"thinking": false}}),
                json!({"thinking": true, "chat_template_kwargs": {"enable_thinking": false}}),
                json!({"thinking": true, "reasoning": {"enabled": false}}),
            ] {
                let p = with(&cfg, off.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Chat, "{off}");
                assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{off}");
            }
            // enabled switches it on, at the default effort or the one the request names
            for (on, budget) in [
                (json!({"thinking": {"type": "enabled"}}), 75),
                (json!({"thinking": true}), 75),
                (json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}), 75),
                (json!({"thinking": {"type": "enabled"}, "reasoning_effort": "max"}), 100),
                (json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"reasoning_effort": 40}}), 40),
            ] {
                let p = with(&cfg, on.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Thinking, "{on}");
                assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")) && p.prompt.ends_with("<think>"), "{on}");
            }
            // no opinion: the server default
            for auto in [json!({"thinking": {"type": "auto"}}), json!({"thinking": {"type": "adaptive"}}), json!({"thinking": null}), json!({"thinking": {}})] {
                let want = if cfg.default_thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
                assert_eq!(with(&cfg, auto.clone()).unwrap().mode, want, "{auto}");
            }
            // a typo fails loudly instead of being ignored
            for bad in [json!({"thinking": {"type": "banana"}}), json!({"thinking": "sometimes"}), json!({"thinking": 1}), json!({"thinking": {"type": true}})] {
                let e = with(&cfg, bad.clone()).err().unwrap_or_else(|| panic!("{bad} must fail"));
                assert!(e.contains("allowed values: enabled, disabled, auto"), "{e}");
            }
        }
    }

    /// main's rule before this branch (f211791), copied as it was: whether a request thinks and the
    /// effort written into its prompt. It never refused a value, and it did not read `thinking`.
    fn main_rule(cfg: &ServerConfig, req: &Value) -> (bool, i64) {
        fn effort_budget(v: Option<&Value>, default: i64) -> i64 {
            match v {
                Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                    "low" => 50,
                    "high" | "xhigh" => 75,
                    "max" => 100,
                    t => t.parse::<f64>().ok().map_or(default, |f| effort_budget(Some(&json!(f)), default)),
                },
                Some(n @ Value::Number(_)) => {
                    let s = n.as_number().unwrap().to_string();
                    let f = num_f64(n).unwrap_or(f64::NAN);
                    if !s.contains(['.', 'e', 'E']) {
                        let i = f as i64;
                        if (1..=100).contains(&i) {
                            i
                        } else {
                            default
                        }
                    } else if (0.0..=1.0).contains(&f) {
                        ((f * 100.0).round() as i64).clamp(1, 100)
                    } else if (1.0..=100.0).contains(&f) {
                        f.round() as i64
                    } else {
                        default
                    }
                }
                _ => default,
            }
        }
        let r = req.as_object().unwrap();
        let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
        let reasoning = r.get("reasoning").and_then(Value::as_object);
        let top_effort = r.get("reasoning_effort").filter(|v| !v.is_null());
        let thinking = if let Some(v) = ctk.and_then(|c| c.get("thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(v) = ctk.and_then(|c| c.get("enable_thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(e) = top_effort.or_else(|| reasoning.and_then(|x| x.get("effort")).filter(|v| !v.is_null())) {
            e.as_str() != Some("none")
        } else if let Some(v) = reasoning.and_then(|x| x.get("enabled")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else {
            cfg.default_thinking
        };
        let effort_src = ctk
            .and_then(|c| c.get("reasoning_effort"))
            .filter(|v| !v.is_null())
            .or(top_effort)
            .or_else(|| reasoning.and_then(|x| x.get("effort").or_else(|| x.get("reasoning_effort"))).filter(|v| !v.is_null()));
        (thinking, effort_budget(effort_src, cfg.default_effort))
    }

    /// Every combination of the fields that say whether and how much to think, each with the values main
    /// took, under each server default: the answer is main's (same mode, same effort in the prompt),
    /// with the two rules that are new and nothing else:
    ///   1. an explicit off-switch always wins (main let some on-switches win over some off-switches);
    ///   2. the request's own `thinking` field, which main did not read, is a switch.
    /// In particular a request that main answered without thinking is still answered without thinking,
    /// unless it carries `thinking` enabled, and a request without an off-switch and without the
    /// `thinking` field is answered exactly as on main.
    #[test]
    fn thinking_and_effort_as_on_main_for_every_combination() {
        let field = [None, Some(json!({"type": "enabled"})), Some(json!({"type": "disabled"})), Some(json!(true)), Some(json!(false)), Some(json!({"type": "auto"}))];
        let flags = [None, Some(true), Some(false)];
        let template_efforts = [None, Some(json!(40)), Some(json!("none")), Some(json!("high"))];
        let top_efforts = [
            None, Some(Value::Null), Some(json!("none")), Some(json!("low")), Some(json!("medium")), Some(json!("high")), Some(json!("xhigh")),
            Some(json!("max")), Some(json!("HIGH")), Some(json!(" Max ")), Some(json!(40)), Some(json!("40")), Some(json!(0.5)), Some(json!(1)),
            Some(json!(100)), Some(json!(80.0)), Some(json!("1")),
        ];
        let reasonings = [
            None, Some(json!({"enabled": true})), Some(json!({"enabled": false})), Some(json!({"effort": "high"})), Some(json!({"effort": "none"})),
            Some(json!({"reasoning_effort": "low"})), Some(json!({"reasoning_effort": "none"})), Some(json!({"effort": null, "reasoning_effort": 30})),
            Some(json!({"enabled": true, "effort": "max"})), Some(json!({"enabled": false, "effort": "max"})),
        ];
        let is_none = |v: &Value| v.as_str() == Some("none");
        let (mut cases, mut same_as_main, mut off_won, mut field_on, mut main_chat) = (0, 0, 0, 0, 0);
        for (default_thinking, default_effort) in [(false, 75), (true, 75), (false, 60), (true, 60)] {
            let cfg = ServerConfig { default_thinking, default_effort, ..cfg() };
            for f in &field {
                for t in flags {
                    for e in flags {
                        for te in &template_efforts {
                            for top in &top_efforts {
                                for re in &reasonings {
                                    let mut r = request();
                                    let mut ctk = serde_json::Map::new();
                                    if let Some(t) = t {
                                        ctk.insert("thinking".into(), json!(t));
                                    }
                                    if let Some(e) = e {
                                        ctk.insert("enable_thinking".into(), json!(e));
                                    }
                                    if let Some(te) = te {
                                        ctk.insert("reasoning_effort".into(), te.clone());
                                    }
                                    if !ctk.is_empty() {
                                        r["chat_template_kwargs"] = Value::Object(ctk);
                                    }
                                    if let Some(top) = top {
                                        r["reasoning_effort"] = top.clone();
                                    }
                                    if let Some(re) = re {
                                        r["reasoning"] = re.clone();
                                    }
                                    // what main answered: it saw everything but the `thinking` field
                                    let (main_thinks, main_effort) = main_rule(&cfg, &r);
                                    if let Some(f) = f {
                                        r["thinking"] = f.clone();
                                    }
                                    // the request's explicit off-switches, read off the request itself
                                    let off = matches!(f, Some(v) if *v == json!(false) || v["type"] == "disabled")
                                        || t == Some(false)
                                        || e == Some(false)
                                        || te.as_ref().is_some_and(is_none)
                                        || top.as_ref().is_some_and(is_none)
                                        || re.as_ref().is_some_and(|re| re["enabled"] == json!(false) || is_none(&re["effort"]) || is_none(&re["reasoning_effort"]));
                                    let on_by_field = matches!(f, Some(v) if *v == json!(true) || v["type"] == "enabled");
                                    let want = !off && (main_thinks || on_by_field);
                                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("main took {r}; now: {e}"));
                                    assert_eq!(p.mode == ThinkingMode::Thinking, want, "{r} (server default {default_thinking}); main thinking: {main_thinks}");
                                    if want {
                                        assert!(p.prompt.contains(&format!("Reasoning Effort: {main_effort} ")) && p.prompt.ends_with("<think>"), "{r}: main's effort is {main_effort}");
                                    } else {
                                        assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{r}");
                                    }
                                    // the guarantees, spelled out
                                    if !main_thinks && !on_by_field {
                                        assert_eq!(p.mode, ThinkingMode::Chat, "main answered {r} without thinking");
                                        main_chat += 1;
                                    }
                                    if want == main_thinks {
                                        same_as_main += 1;
                                    } else if main_thinks {
                                        assert!(off, "{r}: thinking on main, chat now, with no off-switch in the request");
                                        off_won += 1;
                                    } else {
                                        assert!(on_by_field && !off, "{r}: chat on main, thinking now, without `thinking` enabled");
                                        field_on += 1;
                                    }
                                    if f.is_none() && !off {
                                        assert_eq!(want, main_thinks, "{r}: no off-switch and no `thinking` field");
                                    }
                                    cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 4 * 6 * 3 * 3 * 4 * 17 * 10);
        assert_eq!(cases, same_as_main + off_won + field_on);
        assert!(same_as_main > cases / 2 && off_won > 0 && field_on > 0 && main_chat > 0, "{cases} {same_as_main} {off_won} {field_on} {main_chat}");
    }

    /// The intended differences from main for values, apart from the two rules above: a value that is
    /// not an effort returns 400 wherever it is sent (main fell back to the default silently), and the
    /// new names have their own value (main read `minimal` and `ultra` as unknown: the default, 75).
    #[test]
    fn what_differs_from_main_is_a_400_or_a_new_name() {
        let cfg = cfg();
        for bad in [json!("banana"), json!("hihg"), json!(""), json!("0"), json!("101"), json!(0), json!(101), json!(-5), json!(true), json!([]), json!({})] {
            for place in ["top", "template", "reasoning.effort", "reasoning.reasoning_effort"] {
                // also next to an off-switch, and where another field's effort is the one used
                for extra in [json!({}), json!({"thinking": false}), json!({"thinking": true, "reasoning_effort": "max"})] {
                    let mut r = request();
                    r["chat_template_kwargs"] = extra.clone();
                    match place {
                        "top" => r["reasoning_effort"] = bad.clone(),
                        "template" => r["chat_template_kwargs"]["reasoning_effort"] = bad.clone(),
                        "reasoning.effort" => r["reasoning"] = json!({"effort": bad}),
                        _ => r["reasoning"] = json!({"reasoning_effort": bad}),
                    }
                    if place == "template" && extra.get("reasoning_effort").is_some() {
                        continue;
                    }
                    let _ = main_rule(&cfg, &r); // main answered it
                    let e = prepare(&cfg, &r).err().unwrap_or_else(|| panic!("{r} must be refused"));
                    assert!(e.starts_with("invalid reasoning_effort ") && e.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"), "{e}");
                }
            }
        }
        for (name, now) in [("minimal", 1), ("ultra", 95)] {
            let mut r = request();
            r["reasoning_effort"] = json!(name);
            assert_eq!(main_rule(&cfg, &r), (true, 75));
            let p = prepare(&cfg, &r).unwrap();
            assert!(p.mode == ThinkingMode::Thinking && p.prompt.contains(&format!("Reasoning Effort: {now} ")), "{name}");
        }
        // `none` switches off in any case and with spaces (main: only the exact lower-case word)
        let mut r = request();
        r["reasoning_effort"] = json!(" None ");
        assert_eq!(main_rule(&cfg_thinking(), &r).0, true);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
    }

    #[test]
    fn thinking_aliases_remain_supported() {
        for alias in [
            json!({"chat_template_kwargs": {"thinking": false}}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"chat_template_kwargs": {"thinking": true, "reasoning_effort": "none"}}),
            json!({"reasoning": {"enabled": false}}),
            json!({"reasoning": {"effort": "none"}}),
            json!({"reasoning": {"reasoning_effort": "none"}}),
        ] {
            let mut r = request();
            r.as_object_mut().unwrap().extend(alias.as_object().unwrap().clone());
            assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat, "{r}");
        }
        let mut r = request();
        r["reasoning_effort"] = Value::Null;
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Thinking);
        let cfg = cfg();
        assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Chat);
        r["reasoning"] = json!({"effort": "low"});
        assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
    }

    #[test]
    fn image_count_boundary() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let mut r = json!({"messages": [{"role": "user", "content": "hi"}]});
        r["messages"][0]["content"] = json!(vec![image.clone(); 100]);
        assert_eq!(prepare(&cfg, &r).unwrap().images.len(), 100);
        r["messages"][0]["content"] = json!(vec![image; 101]);
        assert_eq!(prepare(&cfg, &r).err().unwrap(), "at most 100 images per request");
    }

    #[test]
    fn prepare_like_the_kit() {
        let req: Value = serde_json::from_str(
            r#"{"messages": [{"role": "developer", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                "tools": [{"type": "function", "function": {"parameters": {"type": "object"}, "name": "f", "extra": 1}}],
                "chat_template_kwargs": {"thinking": true, "reasoning_effort": "max"}, "max_tokens": 100000, "stop": "x"}"#,
        )
        .unwrap();
        let p = prepare(&cfg(), &req).unwrap();
        assert!(p.prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100"));
        assert!(p.prompt.contains("be brief\n\n## Tools"));
        assert!(p.prompt.contains("{\"name\": \"f\", \"parameters\": {\"type\": \"object\"}}"));
        assert!(p.prompt.ends_with("<｜User｜>hi<｜Assistant｜><think>"));
        assert_eq!((p.max_tokens, p.tools, p.mode), (32768, true, ThinkingMode::Thinking));
        assert_eq!(p.stops, vec!["x".to_string()]);
    }

    fn image_request(n: usize) -> Value {
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        json!({"messages": [{"role": "user", "content": vec![image; n]}]})
    }

    #[test]
    fn image_rows_in_flight_are_limited() {
        use crate::vision::{RowsInFlight, DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT, MAX_IMAGE_ROWS};
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        assert_eq!(cfg.max_image_rows_in_flight, 80_000, "the default: two requests at the default request cap");
        let budget = RowsInFlight::new(DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT);
        // a request with images holds the most they can take: 1100 rows each, at most the request cap
        let mut one = prepare(&cfg, &image_request(1)).unwrap();
        hold_image_rows(&cfg, &budget, &mut one).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), MAX_IMAGE_ROWS);
        let mut a = prepare(&cfg, &image_request(100)).unwrap();
        hold_image_rows(&cfg, &budget, &mut a).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), MAX_IMAGE_ROWS + 40_000);
        drop(one);
        // two full requests fit; the third is refused at once: 429, Retry-After, and it holds nothing
        let mut b = prepare(&cfg, &image_request(40)).unwrap();
        hold_image_rows(&cfg, &budget, &mut b).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), 80_000);
        for n in [1, 40, 100] {
            let mut c = prepare(&cfg, &image_request(n)).unwrap();
            let refusal = hold_image_rows(&cfg, &budget, &mut c).unwrap_err();
            assert_eq!(refusal.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(refusal.headers()["retry-after"], "5");
            assert!(c.rows_held.is_none());
        }
        assert_eq!(budget.in_flight(), 80_000);
        // a text request is never counted or refused, however full the budget is
        let mut text = prepare(&cfg, &json!({"messages": [{"role": "user", "content": "hi"}]})).unwrap();
        assert!(hold_image_rows(&cfg, &budget, &mut text).is_ok() && text.rows_held.is_none());
        assert_eq!(budget.in_flight(), 80_000);
        // once the encoder has answered, a request holds what its images take, and others fit again
        a.rows_held.as_ref().unwrap().shrink_to(38_300);
        assert_eq!(budget.in_flight(), 78_300);
        let mut d = prepare(&cfg, &image_request(1)).unwrap();
        hold_image_rows(&cfg, &budget, &mut d).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), 79_400);
        // a request that ends (answered, failed, or its client gone: the request is dropped) gives its rows back
        drop(a);
        drop(b);
        drop(d);
        assert_eq!(budget.in_flight(), 0);
    }

    #[tokio::test]
    async fn the_refusal_for_rows_in_flight_reads_as_an_api_error() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let budget = crate::vision::RowsInFlight::new(40_000);
        let mut a = prepare(&cfg, &image_request(40)).unwrap();
        hold_image_rows(&cfg, &budget, &mut a).map_err(|_| ()).unwrap();
        let mut b = prepare(&cfg, &image_request(3)).unwrap();
        let refusal = hold_image_rows(&cfg, &budget, &mut b).unwrap_err();
        let body = axum::body::to_bytes(refusal.into_body(), 1 << 20).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], 429);
        assert_eq!(v["error"]["type"], "rate_limit_error");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("hold 40000 of 40000 image tokens (--max-image-rows-in-flight)") && msg.contains("3 images and video frames may take up to 3300"), "{msg}");
    }

    /// POST a body of `len` bytes to a route that takes its body the way the chat route does, behind
    /// the body limit `max`: the HTTP status.
    async fn post_status(max: usize, len: usize) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let routes: Router = body_limit(Router::new().route("/v1/chat/completions", post(|body: Bytes| async move { body.len().to_string() })), max);
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {len}\r\nconnection: close\r\n\r\n");
        s.write_all(head.as_bytes()).await.unwrap();
        let _ = s.write_all(&vec![b' '; len]).await; // the server may answer 413 and close before it is all sent
        let mut reply = Vec::new();
        let _ = s.read_to_end(&mut reply).await;
        server.abort();
        let reply = String::from_utf8_lossy(&reply);
        reply.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or_else(|| panic!("no status in {reply:?}"))
    }

    #[tokio::test]
    async fn body_over_the_limit_is_413() {
        assert_eq!(DEFAULT_MAX_BODY_BYTES, 64 << 20, "the default stays at 64 MiB; --max-body-mb raises it");
        assert_eq!(cfg().max_body_bytes, DEFAULT_MAX_BODY_BYTES);
        // a small limit, so the test moves kilobytes: at the limit passes, one byte over is refused
        assert_eq!(post_status(4096, 4096).await, 200);
        assert_eq!(post_status(4096, 4097).await, 413);
        assert_eq!(post_status(4096, 1 << 20).await, 413);
        // the limit follows the setting
        assert_eq!(post_status(2 << 20, 1 << 20).await, 200);
    }

    #[test]
    fn tool_payload_preserves_nested_function_namespace() {
        let t = json!({
            "type": "function",
            "function": {"name": "search", "namespace": "web", "description": "Find pages"}
        });
        let p = tool_payload(&t).unwrap();
        assert_eq!(p["function"]["namespace"], json!("web"));
        assert_eq!(p["function"]["name"], json!("search"));
    }

    #[tokio::test]
    async fn slow_body_upload_returns_408() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let routes: Router = Router::new().route(
            "/v1/chat/completions",
            post(|body: axum::body::Body| async move {
                match tokio::time::timeout(Duration::from_millis(80), axum::body::to_bytes(body, 4096)).await {
                    Ok(Ok(b)) => (StatusCode::OK, b.len().to_string()).into_response(),
                    Ok(Err(_)) => StatusCode::PAYLOAD_TOO_LARGE.into_response(),
                    Err(_) => ApiError::new(StatusCode::REQUEST_TIMEOUT, "request_timeout", "body timeout").response(),
                }
            }),
        );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        // Announce 1000 bytes, send only 10, then stall.
        s.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-length: 1000\r\nconnection: close\r\n\r\n0123456789")
            .await
            .unwrap();
        let mut reply = Vec::new();
        let _ = s.read_to_end(&mut reply).await;
        server.abort();
        let text = String::from_utf8_lossy(&reply);
        assert!(text.starts_with("HTTP/1.1 408"), "expected 408, got {text:?}");
    }

    #[tokio::test]
    async fn sparse_vision_skips_cached_images_and_recovers_on_need_images() {
        use std::sync::atomic::AtomicUsize;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::{TcpListener, UnixListener};

        // Self-contained byte-level tokenizer with control tokens used by 1214 chat encoding.
        let vocab: std::collections::HashMap<_, _> = crate::tokenizer::bytes_to_unicode()
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id))
            .collect();
        let added = vec![
            json!({"id": 0, "content": "<｜begin▁of▁sentence｜>", "special": true, "normalized": false}),
            json!({"id": 1, "content": "<｜end▁of▁sentence｜>", "special": true, "normalized": false}),
            json!({"id": 2, "content": "<｜User｜>", "special": true, "normalized": false}),
            json!({"id": 3, "content": "<｜Assistant｜>", "special": true, "normalized": false}),
            json!({"id": 4, "content": "<｜System｜>", "special": true, "normalized": false}),
            json!({"id": 5, "content": "<think>", "special": true, "normalized": false}),
            json!({"id": 6, "content": "</think>", "special": true, "normalized": false}),
            json!({"id": crate::vision::IMAGE_TOKEN_ID, "content": crate::encoding::IMAGE_PLACEHOLDER, "special": true, "normalized": false}),
        ];
        let tok = Arc::new(
            Tokenizer::from_json(
                &json!({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": added}).to_string(),
            )
            .unwrap(),
        );

        // Counting fake vision encoder: hashes each inline image using the exact sha256[:8] rule.
        let enc_calls = Arc::new(AtomicUsize::new(0));
        let enc_imgs = Arc::new(AtomicUsize::new(0));
        let enc_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let enc_addr = enc_listener.local_addr().unwrap().to_string();
        let (ec, ei) = (enc_calls.clone(), enc_imgs.clone());
        let enc_task = tokio::spawn(async move {
            while let Ok((mut s, _)) = enc_listener.accept().await {
                let mut n4 = [0u8; 4];
                if s.read_exact(&mut n4).await.is_err() {
                    continue;
                }
                let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                s.read_exact(&mut body).await.unwrap();
                let req: Value = serde_json::from_slice(&body).unwrap();
                let recs = req["images"].as_array().unwrap();
                ec.fetch_add(1, Ordering::SeqCst);
                ei.fetch_add(recs.len(), Ordering::SeqCst);
                let mut imgs_meta = Vec::new();
                let mut total_rows = 0usize;
                for r in recs {
                    let fp = crate::vision::inline_fingerprint(r).unwrap();
                    let h = u64::from_le_bytes(fp[..8].try_into().unwrap());
                    imgs_meta.push(json!({"rows": 4u32, "hash": h}));
                    total_rows += 4;
                }
                let hdr = json!({"ok": true, "images": imgs_meta}).to_string().into_bytes();
                let rows_len = total_rows * crate::vision::IMAGE_DIM * 2;
                s.write_all(&(hdr.len() as u32).to_le_bytes()).await.unwrap();
                s.write_all(&hdr).await.unwrap();
                s.write_all(&(rows_len as u64).to_le_bytes()).await.unwrap();
                s.write_all(&vec![0x11u8; rows_len]).await.unwrap();
            }
        });

        // Controllable mock engine supporting sparse images + forced session eviction.
        let sock = std::env::temp_dir().join(format!("dsfront-sparse-test-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock);
        let ulistener = UnixListener::bind(&sock).unwrap();
        let evict_next = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let submits_seen = Arc::new(Mutex::new(Vec::<(u32, usize)>::new()));
        let (ev_flag, subs_log) = (evict_next.clone(), submits_seen.clone());
        let eng_task = tokio::spawn(async move {
            let (stream, _) = ulistener.accept().await.unwrap();
            let (mut rd, mut wr) = stream.into_split();
            let hello = crate::protocol::Frame::HelloEngine(crate::protocol::HelloEngine {
                version: crate::protocol::VERSION,
                max_context: 4096,
                vocab_size: 200_000,
                eos_id: 1,
                max_sessions: 16,
                name: "test-sparse".into(),
                caps: HELLO_CAP_SPARSE_IMAGES,
            });
            wr.write_all(&hello.encode()).await.unwrap();
            let mut engine_sessions: std::collections::HashMap<u64, Vec<u32>> = std::collections::HashMap::new();
            while let Ok(Some((ty, res, payload))) = crate::protocol::read_frame(&mut rd).await {
                let frame = crate::protocol::Frame::decode_with_reserved(ty, res, &payload, |_| 0).unwrap();
                match frame {
                    crate::protocol::Frame::Hello { .. } => {}
                    crate::protocol::Frame::Release { session_id } => {
                        engine_sessions.remove(&session_id);
                    }
                    crate::protocol::Frame::Submit(s) => {
                        if ev_flag.swap(false, Ordering::SeqCst) {
                            engine_sessions.clear();
                        }
                        subs_log.lock().unwrap().push((s.flags, s.images.as_ref().map_or(0, Vec::len)));
                        let spans = s.image_spans().unwrap();
                        let cached = engine_sessions
                            .get(&s.session_id)
                            .or_else(|| engine_sessions.get(&s.base_session_id))
                            .map_or(0, |h| h.iter().zip(&s.prompt).take_while(|(a, b)| a == b).count())
                            .min(s.prompt.len() - 1);
                        if s.flags & FLAG_IMAGES_SPARSE != 0 {
                            let part = s.images.as_ref().unwrap();
                            let off = 4 + 16 * spans.len();
                            let lo = u64::from_le_bytes(part[off..off + 8].try_into().unwrap());
                            let hi = u64::from_le_bytes(part[off + 8..off + 16].try_into().unwrap());
                            let missing = spans.iter().enumerate().any(|(i, &(st, r, _))| {
                                let present = if i < 64 { (lo >> i) & 1 != 0 } else { (hi >> (i - 64)) & 1 != 0 };
                                (st as usize) + (r as usize) > cached && !present
                            });
                            if missing {
                                let d = crate::protocol::Done {
                                    req_id: s.req_id,
                                    reason: DoneReason::NeedImages,
                                    prompt_tokens: s.prompt.len() as u32,
                                    cached_tokens: cached as u32,
                                    completion_tokens: 0,
                                    queue_us: 0,
                                    prefill_us: 0,
                                    decode_us: 0,
                                    stats: None,
                                    error: String::new(),
                                };
                                wr.write_all(&crate::protocol::Frame::Done(d).encode()).await.unwrap();
                                continue;
                            }
                        }
                        let mut hist = s.prompt.clone();
                        hist.push(b'O' as u32);
                        engine_sessions.insert(s.session_id, hist);
                        let tok_frame = crate::protocol::Frame::Tokens(crate::protocol::Tokens {
                            req_id: s.req_id,
                            ids: vec![b'O' as u32, b'K' as u32, 1],
                            logprobs: None,
                            top: None,
                        });
                        wr.write_all(&tok_frame.encode()).await.unwrap();
                        let done_frame = crate::protocol::Frame::Done(crate::protocol::Done {
                            req_id: s.req_id,
                            reason: DoneReason::Stop,
                            prompt_tokens: s.prompt.len() as u32,
                            cached_tokens: cached as u32,
                            completion_tokens: 3,
                            queue_us: 0,
                            prefill_us: 100,
                            decode_us: 100,
                            stats: None,
                            error: String::new(),
                        });
                        wr.write_all(&done_frame.encode()).await.unwrap();
                    }
                    _ => {}
                }
            }
        });

        let client = EngineClient::start(sock.clone());
        let info = client.wait_connected(Duration::from_secs(3)).await.unwrap();
        assert_eq!(info.caps, HELLO_CAP_SPARSE_IMAGES);
        let mut scfg = cfg();
        scfg.vision_addr = Some(enc_addr);
        scfg.encoding = Encoding::V41_1214;
        let app = Arc::new(App::new(scfg, tok, client));

        let img_a = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,QUFBQQ=="}});
        let img_b = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,QkJCQg=="}});
        let img_c = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,Q0NDQw=="}});
        let long_intro = "describe these screenshots carefully. ".repeat(4);

        let run_turn = |msgs: Value| {
            let app = app.clone();
            async move {
                let req = json!({"model": "test", "messages": msgs, "max_tokens": 8, "temperature": 0});
                let mut p = prepare(&app.cfg, &req).unwrap();
                hold_image_rows_or(&app.cfg, &app.image_rows, &mut p).unwrap_or_else(|e| panic!("{}", e.message));
                let pass = app.gate.enter(&app.engine).await.unwrap();
                let mut gen = start(&app, &p, pass, Instant::now()).await.unwrap_or_else(|e| panic!("{}", e.message));
                let (_deltas, end) = collect(&mut gen).await.unwrap_or_else(|e| panic!("{}", e.message));
                end
            }
        };

        // Turn 1 (cold): 2 images -> encoder called once with 2 images, full FLAG_IMAGES
        let m1 = json!([{"role": "user", "content": [{"type": "text", "text": long_intro}, img_a, img_b]}]);
        let e1 = run_turn(m1.clone()).await;
        assert_eq!((enc_calls.load(Ordering::SeqCst), enc_imgs.load(Ordering::SeqCst)), (1, 2));
        assert_eq!(e1.usage.cached, 0);

        // Turn 2 (warm, same 2 images): ZERO encoder calls, sparse submit with 0 BF16 bytes!
        let m2 = json!([
            {"role": "user", "content": [{"type": "text", "text": long_intro}, img_a, img_b]},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "follow up without new images"}
        ]);
        let e2 = run_turn(m2.clone()).await;
        assert_eq!((enc_calls.load(Ordering::SeqCst), enc_imgs.load(Ordering::SeqCst)), (1, 2), "warm turn must make 0 encoder calls");
        assert!(e2.usage.cached > 0);
        {
            let subs = submits_seen.lock().unwrap();
            assert_eq!(subs[1].0 & FLAG_IMAGES_SPARSE, FLAG_IMAGES_SPARSE);
            assert_eq!(subs[1].1, 4 + 16 * 2 + 16, "0 BF16 bytes over engine socket");
        }

        // Turn 3 (+1 new image): encoder called with ONLY 1 new image!
        let m3 = json!([
            {"role": "user", "content": [{"type": "text", "text": long_intro}, img_a, img_b]},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "follow up without new images"},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": [{"type": "text", "text": "and this one"}, img_c]}
        ]);
        let e3 = run_turn(m3).await;
        assert_eq!((enc_calls.load(Ordering::SeqCst), enc_imgs.load(Ordering::SeqCst)), (2, 3), "only the 1 new image should be encoded");
        assert!(e3.usage.cached > 0);

        // Turn 4 (forced engine eviction): sparse submit hits DoneReason::NeedImages -> seamless fallback encodes all 3 images!
        evict_next.store(true, Ordering::SeqCst);
        let m4 = json!([
            {"role": "user", "content": [{"type": "text", "text": long_intro}, img_a, img_b]},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "follow up without new images"},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": [{"type": "text", "text": "and this one"}, img_c]},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "after engine eviction"}
        ]);
        let e4 = run_turn(m4).await;
        assert_eq!(e4.usage.cached, 0, "evicted session fell back to cold prefill seamlessly");
        assert_eq!((enc_calls.load(Ordering::SeqCst), enc_imgs.load(Ordering::SeqCst)), (3, 6), "fallback encoded all 3 omitted images");

        enc_task.abort();
        eng_task.abort();
        let _ = std::fs::remove_file(&sock);
    }
}
