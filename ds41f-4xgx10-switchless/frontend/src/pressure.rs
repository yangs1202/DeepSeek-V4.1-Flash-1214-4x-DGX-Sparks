//! Zero-fork unified-memory pressure monitor with hysteresis for DGX Spark GB10.
//!
//! Reads `/proc/meminfo` directly (no subprocesses) and tracks a 5-state pressure machine:
//!   Normal   : full admission
//!   Warn     : metrics warning, full admission
//!   Protect  : reject new heavy media/video requests before video::expand
//!   Drain    : reject all new requests with 503 Retry-After while in-flight requests finish
//!   Critical : reject all new requests; supervisor coordinates recovery
//!
//! The thresholds default to values calibrated for 4x GB10 and can be set per box from the environment
//! (`PressureThresholds::from_env`): DSGB10_MEMORY_GUARD_{WARN,PROTECT,DRAIN,CRITICAL,HYSTERESIS}_MIB and
//! DSGB10_MEMORY_GUARD_RECOVER_S. A box whose steady MemAvailable sits near the defaults (rank 0 with the
//! vision side-encoder, a desktop session, other services) can then be given thresholds that fit it.

use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PressureLevel {
    Normal = 0,
    Warn = 1,
    Protect = 2,
    Drain = 3,
    Critical = 4,
}

impl PressureLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            PressureLevel::Normal => "normal",
            PressureLevel::Warn => "warn",
            PressureLevel::Protect => "protect",
            PressureLevel::Drain => "drain",
            PressureLevel::Critical => "critical",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PressureThresholds {
    pub warn_mib: u64,
    pub protect_mib: u64,
    pub drain_mib: u64,
    pub critical_mib: u64,
    pub hysteresis_mib: u64,
    pub recover_hold: Duration,
}

impl Default for PressureThresholds {
    fn default() -> Self {
        // Calibrated for 4x GB10 (steady MemAvailable ~5-8 GiB on 121.7 GiB unified RAM).
        Self {
            warn_mib: 4096,
            protect_mib: 3072,
            drain_mib: 2048,
            critical_mib: 1536,
            hysteresis_mib: 512,
            recover_hold: Duration::from_secs(10),
        }
    }
}

/// The environment variables `PressureThresholds::from_env` reads, with the field each one sets.
pub const ENV_WARN_MIB: &str = "DSGB10_MEMORY_GUARD_WARN_MIB";
pub const ENV_PROTECT_MIB: &str = "DSGB10_MEMORY_GUARD_PROTECT_MIB";
pub const ENV_DRAIN_MIB: &str = "DSGB10_MEMORY_GUARD_DRAIN_MIB";
pub const ENV_CRITICAL_MIB: &str = "DSGB10_MEMORY_GUARD_CRITICAL_MIB";
pub const ENV_HYSTERESIS_MIB: &str = "DSGB10_MEMORY_GUARD_HYSTERESIS_MIB";
pub const ENV_RECOVER_S: &str = "DSGB10_MEMORY_GUARD_RECOVER_S";

/// The longest recover hold accepted from the environment.
const MAX_RECOVER_S: u64 = 600;

impl PressureThresholds {
    /// The defaults, with any of the DSGB10_MEMORY_GUARD_* variables that are set (and not empty)
    /// applied. When a value does not parse, or the levels are not in order (critical < drain <
    /// protect < warn), none of them is applied: the defaults are returned whole with the reason, so
    /// a typo cannot leave a half-configured guard.
    pub fn from_env() -> (Self, Option<String>) {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    /// `from_env` over any lookup (the tests pass a map).
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> (Self, Option<String>) {
        let defaults = Self::default();
        let mut cfg = defaults;
        let mut set = 0usize;
        let fields: [(&str, &mut u64); 5] = [
            (ENV_WARN_MIB, &mut cfg.warn_mib),
            (ENV_PROTECT_MIB, &mut cfg.protect_mib),
            (ENV_DRAIN_MIB, &mut cfg.drain_mib),
            (ENV_CRITICAL_MIB, &mut cfg.critical_mib),
            (ENV_HYSTERESIS_MIB, &mut cfg.hysteresis_mib),
        ];
        for (name, field) in fields {
            match get(name).map(|v| v.trim().to_string()).filter(|v| !v.is_empty()) {
                None => {}
                Some(v) => match v.parse::<u64>() {
                    Ok(n) => {
                        *field = n;
                        set += 1;
                    }
                    Err(_) => return (defaults, Some(format!("{name}={v} is not a whole number of MiB"))),
                },
            }
        }
        if let Some(v) = get(ENV_RECOVER_S).map(|v| v.trim().to_string()).filter(|v| !v.is_empty()) {
            match v.parse::<u64>() {
                Ok(n) if n <= MAX_RECOVER_S => {
                    cfg.recover_hold = Duration::from_secs(n);
                    set += 1;
                }
                _ => return (defaults, Some(format!("{ENV_RECOVER_S}={v} is not a whole number of seconds up to {MAX_RECOVER_S}"))),
            }
        }
        if set == 0 {
            return (defaults, None);
        }
        if !(cfg.critical_mib < cfg.drain_mib && cfg.drain_mib < cfg.protect_mib && cfg.protect_mib < cfg.warn_mib) {
            return (
                defaults,
                Some(format!(
                    "memory guard levels out of order (need critical < drain < protect < warn, got {} < {} < {} < {} MiB)",
                    cfg.critical_mib, cfg.drain_mib, cfg.protect_mib, cfg.warn_mib
                )),
            );
        }
        (cfg, None)
    }

    /// One line for the log: the levels, the hysteresis and the hold.
    pub fn describe(&self) -> String {
        format!(
            "warn < {} MiB, protect < {} MiB, drain < {} MiB, critical < {} MiB, hysteresis {} MiB, recover hold {} s",
            self.warn_mib,
            self.protect_mib,
            self.drain_mib,
            self.critical_mib,
            self.hysteresis_mib,
            self.recover_hold.as_secs()
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PressureSnapshot {
    pub level: PressureLevel,
    pub avail_mib: u64,
    pub total_mib: u64,
}

struct State {
    level: PressureLevel,
    avail_mib: u64,
    total_mib: u64,
    last_sample: Option<Instant>,
    calm_since: Option<Instant>,
    /// Requests refused at each level since start, indexed by `PressureLevel as usize`.
    refused: [u64; 5],
    /// Requests refused since the level last changed, reported when it next changes.
    refused_since_change: u64,
}

pub struct PressureMonitor {
    cfg: PressureThresholds,
    enabled: bool,
    st: Mutex<State>,
}

impl PressureMonitor {
    pub fn new(enabled: bool) -> Self {
        Self::with_thresholds(enabled, PressureThresholds::default())
    }

    pub fn with_thresholds(enabled: bool, cfg: PressureThresholds) -> Self {
        Self {
            cfg,
            enabled,
            st: Mutex::new(State {
                level: PressureLevel::Normal,
                avail_mib: 0,
                total_mib: 0,
                last_sample: None,
                calm_since: None,
                refused: [0; 5],
                refused_since_change: 0,
            }),
        }
    }

    /// Sample `/proc/meminfo` (cached for 250 ms) and update the hysteresis state machine.
    pub fn sample(&self) -> PressureSnapshot {
        let (snap, change) = self.sample_locked(&mut self.st.lock().unwrap());
        log_change(change);
        snap
    }

    /// `sample` under a lock the caller holds; a level change comes back as its log line, for the
    /// caller to write once the lock is released, so no admission waits on stderr.
    fn sample_locked(&self, s: &mut State) -> (PressureSnapshot, Option<String>) {
        let now = Instant::now();
        if let Some(last) = s.last_sample {
            if now.duration_since(last) < Duration::from_millis(250) {
                return (PressureSnapshot { level: s.level, avail_mib: s.avail_mib, total_mib: s.total_mib }, None);
            }
        }
        s.last_sample = Some(now);
        let mut change = None;
        if let Some((avail_mib, total_mib)) = read_meminfo_mib() {
            s.avail_mib = avail_mib;
            s.total_mib = total_mib;
            if self.enabled {
                change = self.update_locked(s, avail_mib, now);
            }
        }
        (PressureSnapshot { level: s.level, avail_mib: s.avail_mib, total_mib: s.total_mib }, change)
    }

    /// Pure state transition helper (also used directly in unit tests). A level change comes back as
    /// its log line.
    fn update_locked(&self, s: &mut State, avail_mib: u64, now: Instant) -> Option<String> {
        let raw = if avail_mib < self.cfg.critical_mib {
            PressureLevel::Critical
        } else if avail_mib < self.cfg.drain_mib {
            PressureLevel::Drain
        } else if avail_mib < self.cfg.protect_mib {
            PressureLevel::Protect
        } else if avail_mib < self.cfg.warn_mib {
            PressureLevel::Warn
        } else {
            PressureLevel::Normal
        };

        if raw > s.level {
            s.calm_since = None;
            return Some(Self::change_level(s, raw, avail_mib));
        }
        if raw < s.level {
            let recover_floor = match s.level {
                PressureLevel::Critical => self.cfg.critical_mib.saturating_add(self.cfg.hysteresis_mib),
                PressureLevel::Drain => self.cfg.drain_mib.saturating_add(self.cfg.hysteresis_mib),
                PressureLevel::Protect => self.cfg.protect_mib.saturating_add(self.cfg.hysteresis_mib),
                PressureLevel::Warn => self.cfg.warn_mib.saturating_add(self.cfg.hysteresis_mib),
                PressureLevel::Normal => 0,
            };
            if avail_mib >= recover_floor {
                let since = *s.calm_since.get_or_insert(now);
                if now.duration_since(since) >= self.cfg.recover_hold {
                    s.calm_since = None;
                    return Some(Self::change_level(s, raw, avail_mib));
                }
            } else {
                s.calm_since = None;
            }
        }
        None
    }

    /// Move to `to`, returning the change's log line with the requests refused at the level being
    /// left: a refusal is not logged one by one, which would flood the log for as long as a drain lasts.
    fn change_level(s: &mut State, to: PressureLevel, avail_mib: u64) -> String {
        let refused = match s.refused_since_change {
            0 => String::new(),
            1 => format!("; 1 request refused at {}", s.level.as_str()),
            n => format!("; {n} requests refused at {}", s.level.as_str()),
        };
        let line = format!("memory guard: {} -> {}, {avail_mib} MiB available{refused}", s.level.as_str(), to.as_str());
        s.level = to;
        s.refused_since_change = 0;
        line
    }

    fn note_refused(s: &mut State, level: PressureLevel) {
        s.refused[level as usize] += 1;
        s.refused_since_change += 1;
    }

    /// The level as the last sample left it and the requests refused at each level since start
    /// (indexed by `PressureLevel as usize`), without sampling: a reader such as /metrics must not
    /// drive the state machine admission runs on.
    pub fn current(&self) -> (PressureLevel, [u64; 5]) {
        let s = self.st.lock().unwrap();
        (s.level, s.refused)
    }

    /// Admission check run BEFORE expensive video/image expansion.
    pub fn check_admit(&self, has_media: bool) -> Result<(), (PressureLevel, u64)> {
        if !self.enabled {
            return Ok(());
        }
        // decided and counted under one lock, so a refusal is counted at the level that refused it
        let (verdict, change) = {
            let mut s = self.st.lock().unwrap();
            let (snap, change) = self.sample_locked(&mut s);
            let refuse = snap.level >= PressureLevel::Drain || (has_media && snap.level >= PressureLevel::Protect);
            if refuse {
                Self::note_refused(&mut s, snap.level);
            }
            (if refuse { Err((snap.level, snap.avail_mib)) } else { Ok(()) }, change)
        };
        log_change(change);
        verdict
    }
}

fn log_change(change: Option<String>) {
    if let Some(line) = change {
        eprintln!("{line}");
    }
}

/// (MemAvailable, MemTotal) in MiB, read now from /proc/meminfo.
pub fn read_meminfo_mib() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut avail_kib = None;
    let mut total_kib = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
        }
        if avail_kib.is_some() && total_kib.is_some() {
            break;
        }
    }
    Some((avail_kib? / 1024, total_kib.unwrap_or(0) / 1024))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let m: std::collections::HashMap<String, String> =
            pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |k: &str| m.get(k).cloned()
    }

    fn same(a: &PressureThresholds, b: &PressureThresholds) -> bool {
        a.warn_mib == b.warn_mib
            && a.protect_mib == b.protect_mib
            && a.drain_mib == b.drain_mib
            && a.critical_mib == b.critical_mib
            && a.hysteresis_mib == b.hysteresis_mib
            && a.recover_hold == b.recover_hold
    }

    #[test]
    fn thresholds_default_when_nothing_is_set() {
        let (cfg, err) = PressureThresholds::from_lookup(lookup(&[]));
        assert!(err.is_none());
        assert!(same(&cfg, &PressureThresholds::default()));
        // Empty values count as unset.
        let (cfg, err) = PressureThresholds::from_lookup(lookup(&[(ENV_WARN_MIB, ""), (ENV_RECOVER_S, " ")]));
        assert!(err.is_none());
        assert!(same(&cfg, &PressureThresholds::default()));
    }

    #[test]
    fn thresholds_apply_from_the_environment() {
        let (cfg, err) = PressureThresholds::from_lookup(lookup(&[
            (ENV_WARN_MIB, "3072"),
            (ENV_PROTECT_MIB, "2048"),
            (ENV_DRAIN_MIB, "1536"),
            (ENV_CRITICAL_MIB, "1024"),
            (ENV_HYSTERESIS_MIB, "256"),
            (ENV_RECOVER_S, "5"),
        ]));
        assert!(err.is_none(), "{err:?}");
        assert_eq!((cfg.warn_mib, cfg.protect_mib, cfg.drain_mib, cfg.critical_mib), (3072, 2048, 1536, 1024));
        assert_eq!(cfg.hysteresis_mib, 256);
        assert_eq!(cfg.recover_hold, Duration::from_secs(5));
        // A partial override keeps the other defaults.
        let (cfg, err) = PressureThresholds::from_lookup(lookup(&[(ENV_PROTECT_MIB, "2560")]));
        assert!(err.is_none(), "{err:?}");
        assert_eq!((cfg.warn_mib, cfg.protect_mib, cfg.drain_mib), (4096, 2560, 2048));
    }

    #[test]
    fn bad_thresholds_fall_back_to_the_defaults_whole() {
        for pairs in [
            vec![(ENV_PROTECT_MIB, "2048"), (ENV_WARN_MIB, "lots")],
            vec![(ENV_PROTECT_MIB, "-1")],
            vec![(ENV_RECOVER_S, "601")],
            // protect at or above warn, drain at or above protect
            vec![(ENV_PROTECT_MIB, "4096")],
            vec![(ENV_DRAIN_MIB, "3072")],
            vec![(ENV_WARN_MIB, "1000")],
        ] {
            let (cfg, err) = PressureThresholds::from_lookup(lookup(&pairs));
            assert!(err.is_some(), "{pairs:?} should be refused");
            assert!(same(&cfg, &PressureThresholds::default()), "{pairs:?} must not be half applied");
        }
    }

    #[test]
    fn lower_protect_threshold_admits_media_the_default_refuses() {
        // 2,900 MiB available is Protect under the defaults (protect < 3,072 MiB), which refuses media;
        // with protect set to 2,048 MiB the same box is in Warn and admits it.
        let (low, err) = PressureThresholds::from_lookup(lookup(&[(ENV_PROTECT_MIB, "2048"), (ENV_DRAIN_MIB, "1536"), (ENV_CRITICAL_MIB, "1024")]));
        assert!(err.is_none(), "{err:?}");
        let t0 = Instant::now();
        let d = PressureMonitor::with_thresholds(true, PressureThresholds::default());
        let l = PressureMonitor::with_thresholds(true, low);
        let mut sd = d.st.lock().unwrap();
        let mut sl = l.st.lock().unwrap();
        d.update_locked(&mut sd, 2900, t0);
        l.update_locked(&mut sl, 2900, t0);
        assert_eq!(sd.level, PressureLevel::Protect);
        assert_eq!(sl.level, PressureLevel::Warn);
    }

    #[test]
    fn pressure_escalates_immediately_and_recovers_with_hysteresis() {
        let cfg = PressureThresholds {
            warn_mib: 4000,
            protect_mib: 3000,
            drain_mib: 2000,
            critical_mib: 1500,
            hysteresis_mib: 500,
            recover_hold: Duration::from_secs(5),
        };
        let m = PressureMonitor::with_thresholds(true, cfg);
        let t0 = Instant::now();
        {
            let mut s = m.st.lock().unwrap();
            m.update_locked(&mut s, 6000, t0);
            assert_eq!(s.level, PressureLevel::Normal);
            // Escalation is immediate
            m.update_locked(&mut s, 1800, t0 + Duration::from_secs(1));
            assert_eq!(s.level, PressureLevel::Drain);
            // Below hysteresis floor (2000+500=2500): stays Drain
            m.update_locked(&mut s, 2300, t0 + Duration::from_secs(10));
            assert_eq!(s.level, PressureLevel::Drain);
            // Above floor, before recover_hold: stays Drain
            m.update_locked(&mut s, 5000, t0 + Duration::from_secs(11));
            assert_eq!(s.level, PressureLevel::Drain);
            // After recover_hold: recovers to Normal
            m.update_locked(&mut s, 5000, t0 + Duration::from_secs(17));
            assert_eq!(s.level, PressureLevel::Normal);
        }
    }

    #[test]
    fn refusals_count_per_level_and_reset_at_each_change() {
        let m = PressureMonitor::with_thresholds(true, PressureThresholds::default());
        let t0 = Instant::now();
        let mut s = m.st.lock().unwrap();
        assert_eq!(m.update_locked(&mut s, 1800, t0).as_deref(), Some("memory guard: normal -> drain, 1800 MiB available"));
        assert_eq!(s.level, PressureLevel::Drain);
        // no change, no line
        assert_eq!(m.update_locked(&mut s, 1700, t0), None);
        PressureMonitor::note_refused(&mut s, PressureLevel::Drain);
        PressureMonitor::note_refused(&mut s, PressureLevel::Drain);
        assert_eq!((s.refused[PressureLevel::Drain as usize], s.refused_since_change), (2, 2));
        // escalating to Critical reports the two and starts a fresh count; the totals keep them
        assert_eq!(
            m.update_locked(&mut s, 1000, t0 + Duration::from_secs(1)).as_deref(),
            Some("memory guard: drain -> critical, 1000 MiB available; 2 requests refused at drain")
        );
        assert_eq!(s.level, PressureLevel::Critical);
        assert_eq!(s.refused_since_change, 0);
        PressureMonitor::note_refused(&mut s, PressureLevel::Critical);
        assert_eq!(s.refused, [0, 0, 0, 2, 1]);
    }
    #[test]
    fn reading_the_current_level_does_not_sample() {
        let m = PressureMonitor::with_thresholds(true, PressureThresholds::default());
        {
            let mut s = m.st.lock().unwrap();
            m.update_locked(&mut s, 1800, Instant::now());
            PressureMonitor::note_refused(&mut s, PressureLevel::Drain);
        }
        // whatever this box's memory, current() reports the stored state and leaves it unsampled
        assert_eq!(m.current(), (PressureLevel::Drain, [0, 0, 0, 1, 0]));
        let s = m.st.lock().unwrap();
        assert!(s.last_sample.is_none());
        assert_eq!(s.level, PressureLevel::Drain);
    }
}
