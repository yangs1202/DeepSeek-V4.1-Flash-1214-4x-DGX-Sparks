//! Session matching for exact prefix reuse (docs/protocol.md, "Sessions and exact prefix reuse").
//!
//! Clients do not name their conversation, so a request is matched by text: the session whose text
//! (prompt plus generated output) shares the longest prefix with the new prompt. The shared part is
//! sent as that session's own token ids, which is what is in the engine's KV state; the rest is
//! tokenised on its own from a cut next to an added token, where tokenisation restarts anyway.
//!
//! The table outlives a stop (`save`, `load`; docs/engine.md, "Kept sessions"): the engine keeps its
//! sessions across a planned stop, and the table is what finds them again. It holds the conversations'
//! text, so its file is ours alone: mode 0600 in a directory of mode 0700, written whole or not at all.

use crate::tokenizer::Tokenizer;
use crate::vision::MAX_IMAGES;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Bytes of shared text below which a match is not worth a session (a BOS and a few tokens).
const MIN_SHARED: usize = 64;
/// A request continues a session in place when the shared text reaches this close to the end of
/// the session's prompt; the encoding may rewrite the tail of the prompt (`<think>` → `</think>`).
const PROMPT_SLACK: usize = 16;
const TEMPLATE_MIN: usize = 64 * 1024;

struct Session {
    text: String,
    ids: Vec<u32>,
    /// ends[i] = byte length of the text of ids[..=i]
    ends: Vec<usize>,
    /// Vision: the image spans in `ids` — (first id, rows, hash of the image's bytes), in prompt
    /// order. A session without images has none, and then the text prefix alone decides its reuse.
    /// Two images of one size spell the same ids, so the ids cannot tell them apart: the hashes are
    /// what makes a shared prefix trustworthy.
    spans: Vec<(u32, u32, u64)>,
    /// In-memory SHA-256 fingerprints of inline image bytes parallel to `spans` (never persisted
    /// into DSFT0002; loaded sessions leave this empty and re-populate on their next warm turn).
    img_fps: Vec<Option<[u8; 32]>>,
    img_adaptive: bool,
    img_max_rows: usize,
    prompt_len: usize,
    busy: bool,
    last_used: u64,
    /// Unix time of its last request: a saved table leaves out what is older than its limit.
    t_used: u64,
}

/// Own the new history, then the replaced buffers until the caller releases the lock.
pub(crate) struct FinishedSession {
    pub(crate) img_fps: Vec<Option<[u8; 32]>>,
    pub(crate) img_adaptive: bool,
    pub(crate) img_max_rows: usize,
    pub(crate) controls: Option<Vec<(usize, usize)>>,
    text: String,
    ids: Vec<u32>,
    ends: Vec<usize>,
    spans: Vec<(u32, u32, u64)>,
    prompt_len: usize,
}

impl FinishedSession {
    pub(crate) fn new(
        mut text: String,
        mut ids: Vec<u32>,
        spans: Vec<(u32, u32, u64)>,
        generated: &[u32],
        tok: &Tokenizer,
    ) -> Self {
        let prompt_len = text.len();
        // Generated text that is not valid UTF-8 cannot come back verbatim; keep the prompt only.
        if let Ok(g) = std::str::from_utf8(&tok.decode_bytes(generated)) {
            text.reserve_exact(g.len());
            ids.reserve_exact(generated.len());
            text.push_str(g);
            ids.extend_from_slice(generated);
        }
        let (ends, at) = ends_of(&ids, &spans, tok);
        debug_assert_eq!(at, text.len());
        Self { img_fps: Vec::new(), img_adaptive: false, img_max_rows: 0, controls: None, text, ids, ends, spans, prompt_len }
    }
}

impl Session {
    /// Longest shared prefix between `text` and `self.text` that lands on both an added-token
    /// boundary in `text` and a token boundary in `self.ends`: `(shared_bytes, cut_bytes, cut_ids)`.
    fn shared_cut(&self, text: &str, tok: &Tokenizer, mut shared: usize) -> (usize, usize, usize) {
        while shared > 0 && !text.is_char_boundary(shared) {
            shared -= 1;
        }
        let cut = tok.added_edges(text, shared).find_map(|p| {
            // All rows of an image end at the same byte. Keep the whole span.
            let k = self.ends.partition_point(|&x| x <= p);
            (p > 0 && k > 0 && self.ends[k - 1] == p).then_some((p, k))
        }).unwrap_or((0, 0));
        (shared, cut.0, cut.1)
    }
}

pub struct ImagePrefixHit {
    pub rows: Vec<u32>,
    pub hashes: Vec<u64>,
    pub adaptive: bool,
}

pub struct Plan {
    pub session_id: u64,
    /// The session a new session may fork from (0 = none).
    pub base_session_id: u64,
    /// Leading ids taken from a session (the rest is tokenised).
    pub reused: usize,
    pub ids: Vec<u32>,
    /// For the log, counts only: the session whose text shares the most with the prompt (0: none
    /// shares any), the bytes it shares, and the ids its history has in common with `ids`.
    pub matched: u64,
    pub shared: usize,
    pub common: usize,
}

impl Plan {
    /// A session that starts from nothing: the first request of a conversation, or one whose text
    /// matched a session but whose images did not.
    fn new(session_id: u64) -> Plan {
        Plan { session_id, base_session_id: 0, reused: 0, ids: Vec::new(), matched: 0, shared: 0, common: 0 }
    }

    /// Where the request starts, for the log (no text, no ids): a continuation of a session, a
    /// fork of one (the engine starts from it if it holds it), or a new session that names none.
    pub fn describe(&self, prompt_bytes: usize) -> String {
        let of = format!("{} of {prompt_bytes} bytes, {} ids in common", self.shared, self.common);
        if self.base_session_id != 0 {
            format!("session {}, a fork of {}: it shares {of}", self.session_id, self.base_session_id)
        } else if self.matched == self.session_id {
            format!("session {} in place: it shares {of}", self.session_id)
        } else if self.matched != 0 {
            format!("session {}, new: the best match, session {}, shares {} bytes (under {MIN_SHARED})", self.session_id, self.matched, self.shared)
        } else {
            format!("session {}, new: no session shares a byte", self.session_id)
        }
    }
}

pub struct SessionTable {
    sessions: HashMap<u64, Session>,
    // Only the last eligible prompt. Never persist template provenance or duplicate its text.
    last_template: Option<(u64, Vec<(usize, usize)>)>,
    /// Refcounted reservations for fork parents that have been planned but not yet submitted.
    fork_pins: HashMap<u64, usize>,
    next_id: u64,
    clock: u64,
    max_sessions: usize,
    max_tokens: usize,
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 64 <= n && a[i..i + 64] == b[i..i + 64] {
        i += 64;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

fn common_id_prefix(a: &[u32], b: &[u32]) -> usize {
    let n = a.len().min(b.len());
    // Avoid loading whole blocks for prompts that only share the opening tokens.
    let mut i = 0;
    while i < n.min(32) {
        if a[i] != b[i] {
            return i;
        }
        i += 1;
    }
    // Skip equal 64-byte blocks, then find the exact mismatch or shorter end.
    while i + 16 <= n && a[i..i + 16] == b[i..i + 16] {
        i += 16;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

const TABLE_MAGIC: &[u8; 8] = b"DSFT0002";

/// The byte end of every id, and the whole length, with each image span charged once, at its FIRST
/// id: `ids` spell `text` with ONE placeholder per span, so every row of a span records the
/// placeholder's END. That keeps `ends` non-decreasing and makes a cut at the placeholder's start
/// resolve to the id before the span. (Recording the start for the first `rows - 1` rows let a cut
/// there resolve INSIDE the span: a follow-up that dropped the image copied part of its ids, with no
/// span covering them.)
fn ends_of(ids: &[u32], spans: &[(u32, u32, u64)], tok: &Tokenizer) -> (Vec<usize>, usize) {
    let mut ends = Vec::with_capacity(ids.len());
    let mut at = 0usize;
    let (mut i, mut k) = (0usize, 0usize);
    while i < ids.len() {
        while let Some(&(start, _, _)) = spans.get(k) {
            if (start as usize) < i {
                k += 1; // a span already behind us
            } else {
                break;
            }
        }
        if let Some(&(start, rows, _)) = spans.get(k) {
            if start as usize == i {
                at += tok.token_bytes(ids[i]).len(); // the placeholder is one text token
                let rows = (rows as usize).min(ids.len() - i);
                for _ in 0..rows {
                    ends.push(at);
                }
                i += rows;
                k += 1;
                continue;
            }
        }
        at += tok.token_bytes(ids[i]).len();
        ends.push(at);
        i += 1;
    }
    (ends, at)
}

/// Do `ids` and `spans` spell `text`? The same check `ends_of` rests on, made explicit: every span
/// stands for exactly one placeholder.
fn spells(ids: &[u32], spans: &[(u32, u32, u64)], tok: &Tokenizer, text: &[u8]) -> bool {
    let (mut at, mut i, mut k) = (0usize, 0usize, 0usize);
    while i < ids.len() {
        if let Some(&(start, rows, _)) = spans.get(k) {
            if i as u32 == start {
                let b = tok.token_bytes(ids[i]);
                if text.get(at..at + b.len()) != Some(b) {
                    return false;
                }
                at += b.len();
                i += rows as usize;
                k += 1;
                continue;
            }
        }
        let b = tok.token_bytes(ids[i]);
        if text.get(at..at + b.len()) != Some(b) {
            return false;
        }
        at += b.len();
        i += 1;
    }
    at == text.len()
}

/// Are the images inside a reused prefix the same images? `have` are the session's spans, `spans` the
/// new request's, `reused` how many ids are taken from the session. Only the session's spans that end
/// inside the prefix matter: the ones past it are not reused.
fn spans_agree(have: &[(u32, u32, u64)], spans: &[(u32, u32, u64)], reused: usize) -> bool {
    have.iter()
        .filter(|&&(start, rows, _)| start as usize + rows as usize <= reused)
        .all(|&(start, rows, hash)| spans.iter().any(|&(s, r, h)| s == start && r == rows && h == hash))
}

/// The bytes of a shared text prefix that are safe to reuse from a session whose images may differ:
/// `n` when every image inside it is this request's image, otherwise the text before the first image
/// that is another one. A client can re-encode an image it already sent (a screenshot recompressed as
/// the history grows); the text and ids before that image are still this prompt's, so the session is
/// reused up to there instead of not at all.
fn agreed_prefix(s: &Session, spans: &[(u32, u32, u64)], n: usize) -> usize {
    let reused = s.ends.partition_point(|&x| x <= n);
    s.spans
        .iter()
        .filter(|&&(start, rows, _)| start as usize + rows as usize <= reused)
        .filter(|&&(start, rows, hash)| !spans.iter().any(|&(s2, r, h)| s2 == start && r == rows && h == hash))
        .map(|&(start, _, _)| if start == 0 { 0 } else { s.ends[start as usize - 1] })
        .min()
        .map_or(n, |before| before.min(n))
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(1469598103934665603u64, |h, &x| (h ^ x as u64).wrapping_mul(1099511628211))
}

/// The directory is ours and nobody else's (made 0700 if it was ours but open to others).
fn private_dir(dir: &Path) -> Result<(), String> {
    let me = std::fs::metadata("/proc/self").map_err(|e| format!("/proc/self: {e}"))?.uid();
    let m = std::fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !m.is_dir() || m.uid() != me {
        return Err(format!("{} is not a directory of ours", dir.display()));
    }
    let abs = std::fs::canonicalize(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if abs.ancestors().any(|a| a.join(".git").exists()) {
        return Err(format!("{} is in a git tree, where no conversation goes", dir.display()));
    }
    if m.mode() & 0o077 != 0 {
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    Ok(())
}

struct Bytes<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.b.len() - self.at < n {
            return Err("cut short".into());
        }
        self.at += n;
        Ok(&self.b[self.at - n..self.at])
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

impl SessionTable {
    /// Holds up to `max_sessions` sessions and `max_tokens` ids in total. Ids start from the clock,
    /// so that a table begun afresh never reuses an earlier one's ids, whose sessions the engine may
    /// still keep.
    pub fn new(max_sessions: usize, max_tokens: usize) -> Self {
        SessionTable {
            sessions: HashMap::new(),
            last_template: None,
            fork_pins: HashMap::new(),
            next_id: (unix_now() << 20).max(1),
            clock: 0,
            max_sessions,
            max_tokens,
        }
    }

    /// The table for the next start: the sessions not in a request and used within `max_age_s`,
    /// written to `path` under a temporary name (mode 0600), synced and renamed into place. The
    /// directory must be ours alone. Returns how many sessions it holds.
    pub fn save(&self, path: &Path, max_age_s: u64) -> Result<usize, String> {
        private_dir(path.parent().unwrap_or(Path::new(".")))?;
        let now = unix_now();
        let (mut body, mut n) = (Vec::new(), 0u64);
        for (&id, s) in &self.sessions {
            if s.busy || now.saturating_sub(s.t_used) > max_age_s {
                continue;
            }
            n += 1;
            for v in [id, s.last_used, s.t_used, s.prompt_len as u64, s.text.len() as u64] {
                body.extend(v.to_le_bytes());
            }
            body.extend(s.text.as_bytes());
            body.extend((s.ids.len() as u64).to_le_bytes());
            for &x in &s.ids {
                body.extend(x.to_le_bytes());
            }
            body.extend((s.spans.len() as u64).to_le_bytes());
            for &(start, rows, hash) in &s.spans {
                body.extend(start.to_le_bytes());
                body.extend(rows.to_le_bytes());
                body.extend(hash.to_le_bytes());
            }
        }
        let mut f = TABLE_MAGIC.to_vec();
        for v in [now, self.next_id, self.clock, n, body.len() as u64, fnv(&body)] {
            f.extend(v.to_le_bytes());
        }
        f.extend(body);
        let tmp = PathBuf::from(format!("{}.new", path.display()));
        let _ = std::fs::remove_file(&tmp);
        let write = || -> std::io::Result<()> {
            let mut o = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
            o.write_all(&f)?;
            o.sync_all()?;
            drop(o);
            std::fs::rename(&tmp, path)?;
            if let Some(d) = path.parent() {
                std::fs::File::open(d)?.sync_all()?;
            }
            Ok(())
        };
        write().map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("{}: {e}", path.display())
        })?;
        Ok(n as usize)
    }

    /// The table an earlier run saved at `path`, when the file is whole, ours alone (mode 0600, in a
    /// directory of ours) and at most `max_age_s` old. The file goes once read: a crash from then on
    /// starts afresh. Sessions not used within `max_age_s`, or whose ids do not spell their text with
    /// this tokenizer, are left out. Err holds the reason ("" when there is no file).
    pub fn load(&mut self, path: &Path, tok: &Tokenizer, max_age_s: u64) -> Result<usize, String> {
        if let Err(e) = std::fs::symlink_metadata(path) {
            return Err(if e.kind() == std::io::ErrorKind::NotFound { String::new() } else { format!("{}: {e}", path.display()) });
        }
        let r = self.load_file(path, tok, max_age_s);
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}.new", path.display()));
        r
    }

    fn load_file(&mut self, path: &Path, tok: &Tokenizer, max_age_s: u64) -> Result<usize, String> {
        private_dir(path.parent().unwrap_or(Path::new(".")))?;
        let me = std::fs::metadata("/proc/self").map_err(|e| e.to_string())?.uid();
        let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let m = file.metadata().map_err(|e| e.to_string())?;
        if !m.is_file() || m.uid() != me || m.mode() & 0o777 != 0o600 {
            return Err(format!("{} is not a file of ours of mode 0600", path.display()));
        }
        let mut f = Vec::new();
        file.read_to_end(&mut f).map_err(|e| e.to_string())?;
        if f.len() < 56 || &f[..8] != TABLE_MAGIC {
            return Err("not a saved table".into());
        }
        let mut h = Bytes { b: &f[8..56], at: 0 };
        let (written, next_id, clock, n, body_len, hash) = (h.u64()?, h.u64()?, h.u64()?, h.u64()?, h.u64()?, h.u64()?);
        let now = unix_now();
        if now.saturating_sub(written) > max_age_s {
            return Err(format!("saved {} s ago", now.saturating_sub(written)));
        }
        let body = &f[56..];
        if body.len() as u64 != body_len || fnv(body) != hash {
            return Err("incomplete or damaged".into());
        }
        let mut r = Bytes { b: body, at: 0 };
        let mut got = HashMap::new();
        for _ in 0..n {
            let (id, last_used, t_used, prompt_len, text_len) = (r.u64()?, r.u64()?, r.u64()?, r.u64()? as usize, r.u64()? as usize);
            let text = r.take(text_len)?;
            let n_ids = r.u64()? as usize;
            let raw = r.take(n_ids.checked_mul(4).ok_or("a bad count")?)?;
            let ids: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let n_spans = r.u64()? as usize;
            let mut spans = Vec::with_capacity(n_spans.min(MAX_IMAGES));
            for _ in 0..n_spans {
                let start = u32::from_le_bytes(r.take(4)?.try_into().unwrap());
                let rows = u32::from_le_bytes(r.take(4)?.try_into().unwrap());
                spans.push((start, rows, r.u64()?));
            }
            let Ok(text) = std::str::from_utf8(text) else { continue };
            let vocab = tok.vocab_size() as u32;
            if id == 0 || now.saturating_sub(t_used) > max_age_s || prompt_len > text.len() || ids.iter().any(|&x| x >= vocab) {
                continue;
            }
            // spans in order, not overlapping, each inside the ids
            let fits = spans.iter().try_fold(0u32, |end, &(start, rows, _)| {
                if start < end || rows < 3 || start as usize + rows as usize > ids.len() {
                    None
                } else {
                    Some(start + rows)
                }
            });
            if fits.is_none() {
                continue;
            }
            let (ends, at) = ends_of(&ids, &spans, tok);
            if at != text.len() || !spells(&ids, &spans, tok, text.as_bytes()) {
                continue; // another tokenizer's ids
            }
            got.insert(
                id,
                Session {
                    text: text.to_string(),
                    ids,
                    ends,
                    spans,
                    img_fps: Vec::new(),
                    img_adaptive: false,
                    img_max_rows: 0,
                    prompt_len,
                    busy: false,
                    last_used,
                    t_used,
                },
            );
        }
        if r.at != body.len() {
            return Err("a bad body".into());
        }
        let k = got.len();
        self.next_id = self.next_id.max(next_id).max(got.keys().max().map_or(0, |m| m + 1));
        self.clock = self.clock.max(clock);
        self.sessions = got;
        self.last_template = None;
        let _ = self.evict(0, 0);
        Ok(k)
    }

    fn new_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Read-only prefix probe before calling the vision encoder: find the longest cached leading
    /// image prefix whose prompt text cut and inline SHA-256 fingerprints match an existing session,
    /// under compatible `--adaptive-tokens` settings. Returns `None` if no leading images can be
    /// safely reused.
    pub fn probe_image_prefix(
        &self,
        text: &str,
        tok: &Tokenizer,
        fps: &[Option<[u8; 32]>],
        max_rows: usize,
    ) -> Option<ImagePrefixHit> {
        if fps.is_empty() || fps[0].is_none() {
            return None;
        }
        let mut best: Option<(u64, usize, bool, u64, usize)> = None;
        for (&id, s) in &self.sessions {
            if s.spans.is_empty() || s.img_fps.len() != s.spans.len() {
                continue;
            }
            if s.img_adaptive && (fps.len() != s.spans.len() || max_rows != s.img_max_rows) {
                continue;
            }
            let shared = common_prefix(text.as_bytes(), s.text.as_bytes());
            let (shared, _cut_bytes, cut_ids) = s.shared_cut(text, tok, shared);
            if shared < MIN_SHARED || cut_ids == 0 {
                continue;
            }
            // Count consecutive leading spans of `s` that end inside `cut_ids` and match `fps`.
            let prefix_spans = s.spans.iter().take_while(|&&(st, r, _)| (st as usize) + (r as usize) <= cut_ids).count();
            if prefix_spans == 0 || prefix_spans > fps.len() {
                continue;
            }
            let mut matched_imgs = 0usize;
            while matched_imgs < prefix_spans {
                match (fps[matched_imgs], s.img_fps[matched_imgs]) {
                    (Some(a), Some(b)) if a == b => matched_imgs += 1,
                    _ => break,
                }
            }
            // Only reuse if EVERY image inside the shared prefix matched; a mismatching earlier
            // image would disqualify the session in `plan_images` anyway.
            if matched_imgs != prefix_spans {
                continue;
            }
            let in_place = !s.busy && shared + PROMPT_SLACK >= s.prompt_len;
            let key = (shared, in_place, s.last_used, id);
            if best.map_or(true, |(bid, bsh, bip, blu, _)| key > (bsh, bip, blu, bid)) {
                best = Some((id, shared, in_place, s.last_used, matched_imgs));
            }
        }
        let (sid, _, _, _, k) = best?;
        let s = &self.sessions[&sid];
        Some(ImagePrefixHit {
            rows: s.spans[..k].iter().map(|&(_, r, _)| r).collect(),
            hashes: s.spans[..k].iter().map(|&(_, _, h)| h).collect(),
            adaptive: s.img_adaptive,
        })
    }

    /// Choose the session and the token ids for a prompt. The chosen session is busy until
    /// `finish`, `abandon` or `unplan`. Returns the plan and the sessions to RELEASE on the engine.
    pub fn plan(&mut self, text: &str, tok: &Tokenizer, threads: usize) -> (Plan, Vec<u64>) {
        self.plan_inner(text, tok, threads, None)
    }

    /// The same for a prompt with images (docs/vision.md): `ids` is the prompt with every placeholder
    /// expanded into its span, and `spans` names those spans — (first id, rows, hash of the image's
    /// bytes). A prefix is reused only when the images inside it are the same images, because the ids
    /// of two images of one size are identical and the text table cannot tell them apart on its own.
    pub fn plan_images(&mut self, text: &str, tok: &Tokenizer, spans: &[(u32, u32, u64)], ids: &[u32]) -> (Plan, Vec<u64>) {
        self.plan_inner(text, tok, 1, Some((spans, ids)))
    }

    fn plan_inner(
        &mut self,
        text: &str,
        tok: &Tokenizer,
        threads: usize,
        images: Option<(&[(u32, u32, u64)], &[u32])>,
    ) -> (Plan, Vec<u64>) {
        self.clock += 1;
        // Deterministic prefix match: longest shared prefix, then eligible idle in-place
        // continuation, then most recently used session, then stable session ID.
        let mut top: Option<(u64, usize, bool, u64)> = None;
        for (&id, s) in &self.sessions {
            let mut n = common_prefix(text.as_bytes(), s.text.as_bytes());
            // a session with another image inside the shared text shares only the text before that
            // image: counted in full it would hide a session with the same text and this request's
            // images, and left out it would cost the whole prefix for one re-encoded image
            if let Some((spans, _)) = images {
                n = agreed_prefix(s, spans, n);
            }
            if n == 0 {
                continue;
            }
            let in_place = !s.busy && n + PROMPT_SLACK >= s.prompt_len;
            let key = (n, in_place, s.last_used, id);
            if top.map_or(true, |(bid, bn, bip, blu)| key > (bn, bip, blu, bid)) {
                top = Some((id, n, in_place, s.last_used));
            }
        }
        let top = top.map(|(id, n, _, _)| (id, n));
        let best = top.filter(|&(_, n)| n >= MIN_SHARED);
        let (mut plan, cut) = match best {
            None => (Plan::new(self.new_id()), 0),
            Some((sid, shared)) => {
                let s = &self.sessions[&sid];
                // The selected prefix already stops before the first mismatched image.
                let (shared, cut_bytes, cut_ids) = s.shared_cut(text, tok, shared);
                let reusable = match images {
                    None => true,
                    Some((spans, ids)) => {
                        cut_ids <= ids.len() && ids[..cut_ids] == s.ids[..cut_ids] && spans_agree(&s.spans, spans, cut_ids)
                    }
                };
                if !reusable {
                    // The text agrees but an image inside it is another image: the state there is
                    // not this prompt's to reuse, so it starts from nothing.
                    (Plan::new(self.new_id()), 0)
                } else {
                    let in_place = !s.busy && shared + PROMPT_SLACK >= s.prompt_len;
                    let ids = s.ids[..cut_ids].to_vec();
                    let (session_id, base_session_id) = if in_place { (sid, 0) } else { (self.new_id(), sid) };
                    (Plan { session_id, base_session_id, reused: cut_ids, ids, matched: 0, shared: 0, common: 0 }, cut_bytes)
                }
            }
        };
        match images {
            None => plan.ids.extend(tok.encode_parallel(&text[cut..], threads)),
            Some((_, ids)) => plan.ids.extend_from_slice(&ids[plan.reused..]),
        }
        if let Some((sid, n)) = top {
            plan.matched = sid;
            plan.shared = n;
            let s = &self.sessions[&sid].ids;
            plan.common = s.iter().zip(&plan.ids).take_while(|(a, b)| a == b).count();
        }
        let clock = self.clock;
        if plan.base_session_id != 0 {
            if let Some(base) = self.sessions.get_mut(&plan.base_session_id) {
                base.last_used = clock;
            }
            *self.fork_pins.entry(plan.base_session_id).or_insert(0) += 1;
        }
        let s = self.sessions.entry(plan.session_id).or_insert_with(|| Session {
            text: String::new(),
            ids: Vec::new(),
            ends: Vec::new(),
            spans: Vec::new(),
            img_fps: Vec::new(),
            img_adaptive: false,
            img_max_rows: 0,
            prompt_len: 0,
            busy: false,
            last_used: clock,
            t_used: 0,
        });
        s.busy = true;
        s.last_used = clock;
        s.t_used = unix_now();
        let released = self.evict(plan.session_id, plan.base_session_id);
        (plan, released)
    }

    /// A 1214 control ends a separate tokenization segment. The bytes AND every control
    /// through the cut must match. Generated IDs are never a source of prompt tokens.
    pub(crate) fn template_prefix(&self, text: &str, spans: &[(usize, usize)]) -> Option<(usize, Vec<u32>)> {
        let (id, previous) = self.last_template.as_ref()?;
        let s = self.sessions.get(id)?;
        if text.len() < TEMPLATE_MIN {
            return None;
        }
        let shared = common_prefix(&s.text.as_bytes()[..s.prompt_len], text.as_bytes());
        let count = previous.iter().zip(spans).take_while(|(a, b)| a == b && a.1 <= shared).count();
        let cut = previous.get(count.checked_sub(1)?)?.1;
        if cut < TEMPLATE_MIN {
            return None;
        }
        // A generated ID with no bytes can share the final control's end.
        let n = s.ends.partition_point(|&end| end < cut);
        (s.ends.get(n) == Some(&cut)).then(|| (count, s.ids[..=n].to_vec()))
    }

    /// Choose the session for already-tokenized prompt IDs (used by `Encoding::V41_1214`, where
    /// template control tokens and literal text of the same spelling have different token IDs).
    /// Matches sessions by longest shared token-ID prefix so control vs. plain tokens never collide.
    pub fn plan_ids(&mut self, ids: Vec<u32>) -> (Plan, Vec<u64>) {
        self.clock += 1;
        let mut top: Option<(u64, usize, usize, bool, u64)> = None;
        for (&id, s) in &self.sessions {
            let common = common_id_prefix(&s.ids, &ids);
            if common == 0 {
                continue;
            }
            let shared_bytes = s.ends.get(common - 1).copied().unwrap_or(0);
            let in_place = !s.busy && shared_bytes + PROMPT_SLACK >= s.prompt_len;
            let key = (common, in_place, s.last_used, id);
            if top.map_or(true, |(bid, bcommon, _, bip, blu)| key > (bcommon, bip, blu, bid)) {
                top = Some((id, common, shared_bytes, in_place, s.last_used));
            }
        }
        let best = top.filter(|&(_, _, shared_bytes, _, _)| shared_bytes >= MIN_SHARED);
        let mut plan = match best {
            None => Plan { session_id: self.new_id(), base_session_id: 0, reused: 0, ids, matched: 0, shared: 0, common: 0 },
            Some((sid, common, _, in_place, _)) => {
                if in_place {
                    Plan { session_id: sid, base_session_id: 0, reused: common, ids, matched: 0, shared: 0, common: 0 }
                } else {
                    Plan { session_id: self.new_id(), base_session_id: sid, reused: common, ids, matched: 0, shared: 0, common: 0 }
                }
            }
        };
        if let Some((sid, common, shared_bytes, _, _)) = top {
            plan.matched = sid;
            plan.shared = shared_bytes;
            plan.common = common;
        }
        let clock = self.clock;
        if plan.base_session_id != 0 {
            if let Some(base) = self.sessions.get_mut(&plan.base_session_id) {
                base.last_used = clock;
            }
            *self.fork_pins.entry(plan.base_session_id).or_insert(0) += 1;
        }
        let s = self.sessions.entry(plan.session_id).or_insert_with(|| Session {
            text: String::new(),
            ids: Vec::new(),
            ends: Vec::new(),
            spans: Vec::new(),
            img_fps: Vec::new(),
            img_adaptive: false,
            img_max_rows: 0,
            prompt_len: 0,
            busy: false,
            last_used: clock,
            t_used: 0,
        });
        s.busy = true;
        s.last_used = clock;
        s.t_used = unix_now();
        let released = self.evict(plan.session_id, plan.base_session_id);
        (plan, released)
    }

    /// Release one fork-parent reservation once the child request has been submitted or abandoned.
    pub fn unpin_fork(&mut self, base_session_id: u64) -> Vec<u64> {
        if base_session_id != 0 {
            if let Some(n) = self.fork_pins.get_mut(&base_session_id) {
                if *n <= 1 {
                    self.fork_pins.remove(&base_session_id);
                } else {
                    *n -= 1;
                }
            }
        }
        self.evict(0, 0)
    }

    /// Record what the session holds after a request: the prompt and the generated ids.
    /// Enforces table limits after storing the new tokens and returns any evicted session ids.
    pub fn finish(&mut self, session_id: u64, prompt_text: &str, prompt_ids: &[u32], generated: &[u32], tok: &Tokenizer) -> Vec<u64> {
        self.finish_images(session_id, prompt_text, prompt_ids, &[], generated, tok)
    }

    /// The same for a prompt with images: `spans` are its image spans in `prompt_ids`.
    pub fn finish_images(
        &mut self,
        session_id: u64,
        prompt_text: &str,
        prompt_ids: &[u32],
        spans: &[(u32, u32, u64)],
        generated: &[u32],
        tok: &Tokenizer,
    ) -> Vec<u64> {
        self.finish_images_meta(
            session_id,
            prompt_text,
            prompt_ids,
            spans,
            &[],
            false,
            0,
            generated,
            tok,
        )
    }

    /// Record a finished image turn together with inline image fingerprints and adaptive flag
    /// for subsequent sparse prefix skipping.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_images_meta(
        &mut self,
        session_id: u64,
        prompt_text: &str,
        prompt_ids: &[u32],
        spans: &[(u32, u32, u64)],
        img_fps: &[Option<[u8; 32]>],
        img_adaptive: bool,
        img_max_rows: usize,
        generated: &[u32],
        tok: &Tokenizer,
    ) -> Vec<u64> {
        if !self.sessions.contains_key(&session_id) {
            return Vec::new();
        }
        let mut finished = FinishedSession::new(prompt_text.to_string(), prompt_ids.to_vec(), spans.to_vec(), generated, tok);
        finished.img_fps = img_fps.to_vec();
        finished.img_adaptive = img_adaptive;
        finished.img_max_rows = img_max_rows;
        self.finish_prepared(session_id, &mut finished)
    }

    /// Swap out the previous buffers so the caller can free them after unlocking.
    pub(crate) fn finish_prepared(&mut self, session_id: u64, finished: &mut FinishedSession) -> Vec<u64> {
        let Some(s) = self.sessions.get_mut(&session_id) else { return Vec::new() };
        std::mem::swap(&mut s.text, &mut finished.text);
        std::mem::swap(&mut s.ids, &mut finished.ids);
        std::mem::swap(&mut s.ends, &mut finished.ends);
        std::mem::swap(&mut s.spans, &mut finished.spans);
        if let Some(controls) = finished.controls.take().filter(|v| {
            v.len() <= 4096 && v.last().is_some_and(|&(_, end)| end >= TEMPLATE_MIN)
        }) {
            self.last_template = Some((session_id, controls));
        } else if self.last_template.as_ref().is_some_and(|(id, _)| *id == session_id) {
            self.last_template = None;
        }
        s.prompt_len = finished.prompt_len;
        std::mem::swap(&mut s.img_fps, &mut finished.img_fps);
        if s.img_fps.len() != s.spans.len() {
            s.img_fps.clear();
        }
        s.img_adaptive = finished.img_adaptive;
        s.img_max_rows = finished.img_max_rows;
        s.busy = false;
        self.evict(session_id, 0)
    }

    /// The request failed: forget the session (the engine's copy is in an unknown state; the
    /// caller releases it).
    pub fn abandon(&mut self, session_id: u64) {
        self.sessions.remove(&session_id);
    }

    /// Roll back a plan before submission. A reused session still holds its previous prefix
    /// on the engine and becomes idle again. Remove empty sessions created by the plan.
    pub fn unplan(&mut self, session_id: u64) {
        if let Some(s) = self.sessions.get_mut(&session_id) {
            if s.ids.is_empty() {
                self.sessions.remove(&session_id);
            } else {
                s.busy = false;
            }
        }
    }

    /// Drop least recently used idle sessions over the limits; returns their ids.
    /// Protects `keep` (the newly planned session), `base` (its fork parent), and any pinned fork parents.
    fn evict(&mut self, keep: u64, base: u64) -> Vec<u64> {
        let mut out = Vec::new();
        loop {
            let total: usize = self.sessions.values().map(|s| s.ids.len()).sum();
            if self.sessions.len() <= self.max_sessions && total <= self.max_tokens {
                return out;
            }
            let victim = self
                .sessions
                .iter()
                .filter(|(&id, s)| id != keep && id != base && !s.busy && !self.fork_pins.contains_key(&id))
                .min_by_key(|(&id, s)| (s.last_used, id))
                .map(|(&id, _)| id);
            match victim {
                Some(id) => {
                    self.sessions.remove(&id);
                    out.push(id);
                }
                None => return out,
            }
        }
    }

    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    pub fn total_tokens(&self) -> usize {
        self.sessions.values().map(|s| s.ids.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKENIZER: &str = "/data/models/DeepSeek-V4.1-Flash-UNCENSORED-FP8/tokenizer.json";

    #[test]
    fn id_prefix_stops_at_the_first_difference_or_shorter_end() {
        let a: Vec<u32> = (0..101).collect();
        for i in 0..=a.len() {
            assert_eq!(common_id_prefix(&a, &a[..i]), i);
            assert_eq!(common_id_prefix(&a[..i], &a), i);
            if i < a.len() {
                let mut b = a.clone();
                b[i] ^= 1 << 16;
                assert_eq!(common_id_prefix(&a, &b), i);
            }
        }
    }

    #[test]
    fn plan_ids_breaks_ties_by_in_place_then_recency_then_id() {
        let mut t = SessionTable::new(8, 1000);
        t.next_id = 100;
        t.clock = 9;
        let ids: Vec<u32> = (0..100).collect();
        for (id, common, busy, last_used) in [(1, 84, false, 9), (2, 85, false, 2), (3, 85, false, 2), (4, 85, false, 1), (5, 85, true, 8)] {
            let mut held = ids.clone();
            held[common] += 1;
            t.sessions.insert(id, Session {
                text: "x".repeat(100), ids: held, ends: (1..=100).collect(), spans: Vec::new(),
                img_fps: Vec::new(), img_adaptive: false, img_max_rows: 0,
                prompt_len: 100, busy, last_used, t_used: 0,
            });
        }
        let (p, _) = t.plan_ids(ids.clone());
        assert_eq!((p.session_id, p.base_session_id, p.matched, p.reused), (3, 0, 3, 85));
        assert_eq!(p.ids, ids);
        // A longer match wins even when the parent is busy and must be forked.
        let parent = t.sessions.get_mut(&5).unwrap();
        parent.ids[85] = ids[85];
        parent.ids[86] += 1;
        let (p, _) = t.plan_ids(ids.clone());
        assert_eq!((p.session_id, p.base_session_id, p.matched, p.reused), (100, 5, 5, 86));
        assert_eq!((p.common, p.shared, p.ids), (86, 86, ids));
    }

    #[test]
    fn evict_protects_fork_base_at_capacity() {
        let mut t = SessionTable::new(3, 1000);
        for id in 1..=3u64 {
            t.sessions.insert(
                id,
                Session {
                    text: format!("session-{id}"),
                    ids: vec![1, 2, 3],
                    ends: vec![1, 2, 3],
                    spans: Vec::new(),
                    img_fps: Vec::new(),
                    img_adaptive: false,
                    img_max_rows: 0,
                    prompt_len: 3,
                    busy: false,
                    last_used: id, // id=1 is the oldest
                    t_used: 0,
                },
            );
        }
        // Forking from the oldest session (id=1) into new session id=4 must evict id=2, never id=1.
        t.sessions.insert(
            4,
            Session {
                text: String::new(),
                ids: Vec::new(),
                ends: Vec::new(),
                spans: Vec::new(),
                img_fps: Vec::new(),
                img_adaptive: false,
                img_max_rows: 0,
                prompt_len: 0,
                busy: true,
                last_used: 4,
                t_used: 0,
            },
        );
        let released = t.evict(4, 1);
        assert_eq!(released, vec![2], "oldest unprotected victim is evicted, fork base is preserved");
        assert!(t.sessions.contains_key(&1), "fork base must remain in table");
        assert!(t.sessions.contains_key(&4), "new session must remain in table");

        // Concurrent fork pin must also protect session 1 during a later unrelated eviction.
        *t.fork_pins.entry(1).or_insert(0) += 1;
        t.sessions.insert(
            5,
            Session {
                text: String::new(),
                ids: Vec::new(),
                ends: Vec::new(),
                spans: Vec::new(),
                img_fps: Vec::new(),
                img_adaptive: false,
                img_max_rows: 0,
                prompt_len: 0,
                busy: true,
                last_used: 5,
                t_used: 0,
            },
        );
        let released2 = t.evict(5, 0);
        assert_eq!(released2, vec![3], "pinned fork parent must not be evicted by concurrent plan");
        assert!(t.sessions.contains_key(&1));
        let released3 = t.unpin_fork(1);
        assert!(released3.is_empty());
    }

    #[test]
    fn a_plan_dropped_before_submit_keeps_the_session_it_continued() {
        let mut t = SessionTable::new(8, 1 << 20);
        t.next_id = 100;
        let held: Vec<u32> = (0..100).collect();
        t.sessions.insert(
            7,
            Session {
                text: "x".repeat(100),
                ids: held.clone(),
                ends: (1..=100).collect(),
                spans: Vec::new(),
                img_fps: Vec::new(),
                img_adaptive: false,
                img_max_rows: 0,
                prompt_len: 90,
                busy: false,
                last_used: 1,
                t_used: 0,
            },
        );
        let next: Vec<u32> = (0..120).collect();
        // the conversation's next turn continues its session in place; its client leaves before SUBMIT
        let (p, _) = t.plan_ids(next.clone());
        assert_eq!((p.session_id, p.base_session_id, p.reused), (7, 0, 100));
        t.unplan(p.session_id);
        assert!(!t.sessions[&7].busy && t.sessions[&7].ids == held, "what the engine holds is still in the table");
        let (again, _) = t.plan_ids(next.clone());
        assert_eq!((again.session_id, again.reused), (7, 100), "the retry reuses it");
        // while it is busy another request forks it: the fork goes, the base stays as it was
        let (fork, _) = t.plan_ids(next);
        assert_eq!(fork.base_session_id, 7);
        t.unplan(fork.session_id);
        assert!(t.unpin_fork(fork.base_session_id).is_empty());
        assert!(!t.sessions.contains_key(&fork.session_id) && t.sessions[&7].busy && t.fork_pins.is_empty());
        // a session the plan made holds nothing
        let (new, _) = t.plan_ids(vec![5000, 5001]);
        t.unplan(new.session_id);
        assert_eq!(t.len(), 1);
    }

    #[test]
    fn reuses_the_models_own_ids() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let sys = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well.";
        let p1 = format!("{sys}<｜User｜>hello<｜Assistant｜></think>");
        let (plan, _) = t.plan(&p1, &tok, 1);
        assert_eq!(plan.ids, tok.encode(&p1));
        // the model spelled "Hi there" in single letters, which BPE would never produce
        let mut gen: Vec<u32> = "Hi there".chars().map(|c| tok.encode(&c.to_string())[0]).collect();
        gen.push(tok.token_id("<｜end▁of▁sentence｜>").unwrap());
        t.finish(plan.session_id, &p1, &plan.ids, &gen, &tok);
        let p2 = format!("{p1}Hi there<｜end▁of▁sentence｜><｜User｜>next<｜Assistant｜></think>");
        let (plan2, _) = t.plan(&p2, &tok, 1);
        assert_eq!(plan2.session_id, plan.session_id);
        let mut want = plan.ids.clone();
        want.extend(&gen);
        want.extend(tok.encode("<｜User｜>next<｜Assistant｜></think>"));
        assert_eq!(plan2.ids, want);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        assert_eq!(tok.decode(&plan2.ids), p2);
        // the same system prompt in another conversation forks instead of taking over the session
        let p3 = format!("{sys}<｜User｜>something else entirely<｜Assistant｜></think>");
        let (plan3, _) = t.plan(&p3, &tok, 1);
        assert_ne!(plan3.session_id, plan.session_id);
        assert_eq!(plan3.base_session_id, plan.session_id);
        assert_eq!(tok.decode(&plan3.ids), p3);
    }

    #[test]
    fn the_plan_says_where_it_starts() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        // pi-like: a long system text that ends with the time, then the tools and the first message
        let body = "You are an expert coding assistant. Read files, run commands and edit code.\n".repeat(40);
        let conv = |time: &str, msg: &str| {
            format!("<｜begin▁of▁sentence｜><｜System｜>{body}Current date and time: Monday, October 12, 2026 at {time}\n\n## Tools\n\nnone<｜User｜>{msg}<｜Assistant｜></think>")
        };
        let a = conv("09:14:08 AM", "fix the build");
        let (pa, _) = t.plan(&a, &tok, 1);
        assert_eq!(pa.describe(a.len()), format!("session {}, new: no session shares a byte", pa.session_id));
        t.finish(pa.session_id, &a, &pa.ids, &tok.encode("Done."), &tok);
        // another conversation, a minute later: a fork of the first, which has every id before the time
        let b = conv("09:15:31 AM", "write the tests");
        let (pb, _) = t.plan(&b, &tok, 1);
        assert_eq!(pb.base_session_id, pa.session_id);
        assert_eq!(pb.ids, tok.encode(&b), "the ids are a cold run's");
        let head = tok.encode(&b[..b.find("09:15").unwrap()]).len();
        assert!(pb.common + 2 >= head && pb.common <= head + 2, "{} ids in common, {head} before the time", pb.common);
        let d = pb.describe(b.len());
        assert!(d.starts_with(&format!("session {}, a fork of {}: it shares ", pb.session_id, pa.session_id)), "{d}");
        assert!(d.ends_with(&format!("of {} bytes, {} ids in common", b.len(), pb.common)), "{d}");
        // the next turn of the first: in place
        let a2 = format!("{a}Done.<｜end▁of▁sentence｜><｜User｜>thanks<｜Assistant｜></think>");
        let (pa2, _) = t.plan(&a2, &tok, 1);
        assert_eq!(pa2.session_id, pa.session_id);
        assert!(pa2.describe(a2.len()).starts_with(&format!("session {} in place: it shares ", pa.session_id)));
        t.finish(pa2.session_id, &a2, &pa2.ids, &tok.encode("Sure."), &tok);
        // a prompt that shares only the BOS and a few bytes: a new session, which names no base
        let c = "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>";
        let (pc, _) = t.plan(c, &tok, 1);
        assert_eq!(pc.base_session_id, 0);
        let n = common_prefix(c.as_bytes(), a.as_bytes());
        assert!(n > 0 && n < MIN_SHARED);
        let d = pc.describe(c.len());
        assert!(d.starts_with(&format!("session {}, new: the best match, session ", pc.session_id)), "{d}");
        assert!(d.ends_with(&format!(", shares {n} bytes (under 64)")), "{d}");
    }

    #[test]
    fn a_saved_table_finds_its_sessions_again() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let dir = std::env::temp_dir().join(format!("dsfront-table-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("front.table");
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well.<｜User｜>hello<｜Assistant｜></think>";
        let (plan, _) = t.plan(p1, &tok, 1);
        let gen = tok.encode("Hi there.");
        t.finish(plan.session_id, p1, &plan.ids, &gen, &tok);
        let (busy, _) = t.plan("<｜begin▁of▁sentence｜><｜System｜>Another conversation, still in its request, which is not saved.", &tok, 1);
        let repo = dir.join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir(repo.join("run")).unwrap();
        let e = t.save(&repo.join("run/front.table"), 3600).unwrap_err();
        assert!(e.contains("git tree"), "{e}");
        assert!(!repo.join("run/front.table").exists() && !repo.join("run/front.table.new").exists());
        std::fs::remove_dir_all(&repo).unwrap();
        assert_eq!(t.save(&path, 3600), Ok(1));
        let m = std::fs::metadata(&path).unwrap();
        assert_eq!(m.mode() & 0o777, 0o600);
        assert_eq!(std::fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);
        let mut u = SessionTable::new(8, 1 << 20);
        assert_eq!(u.load(&path, &tok, 3600), Ok(1));
        assert!(!path.exists(), "the file goes once read");
        assert!(u.next_id > busy.session_id, "ids go on after the saved table's");
        let p2 = format!("{p1}Hi there.<｜User｜>next<｜Assistant｜></think>");
        let (plan2, _) = u.plan(&p2, &tok, 1);
        assert_eq!(plan2.session_id, plan.session_id);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        assert_eq!(tok.decode(&plan2.ids), p2);
        // nothing there, a damaged file, a file open to others: nothing taken, the file gone
        assert_eq!(u.load(&path, &tok, 3600), Err(String::new()));
        t.save(&path, 3600).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        let k = b.len() - 3;
        b[k] ^= 1;
        std::fs::write(&path, &b).unwrap();
        assert_eq!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600), Err("incomplete or damaged".into()));
        assert!(!path.exists());
        t.save(&path, 3600).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600).is_err());
        // a table saved long ago, a session not used within the limit: left out
        t.save(&path, 3600).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        b[8..16].copy_from_slice(&1u64.to_le_bytes());
        std::fs::write(&path, &b).unwrap();
        assert!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600).unwrap_err().starts_with("saved"));
        t.sessions.get_mut(&plan.session_id).unwrap().t_used = 1;
        assert_eq!(t.save(&path, 3600), Ok(0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A prompt with `n` image placeholders, expanded into spans of `rows[k]` ids with `hashes[k]`.
    fn with_images(tok: &Tokenizer, text: &str, rows: &[u32], hashes: &[u64]) -> (Vec<u32>, Vec<(u32, u32, u64)>) {
        let (mut ids, mut spans, mut k) = (Vec::new(), Vec::new(), 0);
        for id in tok.encode(text) {
            if id == crate::vision::IMAGE_TOKEN_ID {
                spans.push((ids.len() as u32, rows[k], hashes[k]));
                ids.extend(std::iter::repeat(id).take(rows[k] as usize));
                k += 1;
            } else {
                ids.push(id);
            }
        }
        assert_eq!(k, rows.len(), "one placeholder per image");
        (ids, spans)
    }

    #[test]
    fn unplan_preserves_a_pinned_image_prefix_at_capacity() {
        // A byte tokenizer with one added token keeps this test independent of model files.
        let vocab: HashMap<_, _> = crate::tokenizer::bytes_to_unicode().into_iter().enumerate()
            .map(|(id, c)| (c.to_string(), id)).collect();
        let placeholder = crate::encoding::IMAGE_PLACEHOLDER;
        let tok = Tokenizer::from_json(&serde_json::json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "added_tokens": [{"id": crate::vision::IMAGE_TOKEN_ID, "content": placeholder, "special": true, "normalized": false}]
        }).to_string()).unwrap();
        let mut t = SessionTable::new(1, 1 << 20);
        let text = format!("{}{placeholder}", "x".repeat(MIN_SHARED));
        let (ids, spans) = with_images(&tok, &text, &[5], &[7]);
        let (first, _) = t.plan_images(&text, &tok, &spans, &ids);
        let base = first.session_id;
        t.finish_images(base, &text, &ids, &spans, &[], &tok);

        let (retry, _) = t.plan_images(&text, &tok, &spans, &ids);
        assert_eq!((retry.session_id, retry.reused), (base, ids.len()));
        let (fork, released) = t.plan_images(&text, &tok, &spans, &ids);
        assert!(released.is_empty());
        assert_eq!(fork.base_session_id, base);
        assert_eq!(t.fork_pins[&base], 1);
        assert!(t.sessions[&fork.session_id].ids.is_empty());

        // The parent becomes idle while the empty child still pins it over capacity.
        t.unplan(retry.session_id);
        assert!(t.unpin_fork(retry.base_session_id).is_empty());
        assert!(!t.sessions[&base].busy);
        assert_eq!(t.sessions[&base].ids, ids);
        assert_eq!(t.sessions[&base].spans, spans);
        t.unplan(fork.session_id);
        assert!(t.unpin_fork(fork.base_session_id).is_empty());
        assert!(!t.sessions.contains_key(&fork.session_id));
        assert!(t.fork_pins.is_empty());

        // A prompt that shares nothing now evicts the unpinned parent during planning.
        let unrelated = format!("{}{placeholder}", "y".repeat(MIN_SHARED));
        let (other_ids, other) = with_images(&tok, &unrelated, &[5], &[8]);
        let (new, released) = t.plan_images(&unrelated, &tok, &other, &other_ids);
        assert_eq!(released, vec![base]);
        t.unplan(new.session_id);
        assert_eq!(t.len(), 0);
    }

    #[test]
    fn probe_image_prefix_handles_reuse_growth_rewind_mismatch_and_adaptive() {
        let vocab: HashMap<_, _> = crate::tokenizer::bytes_to_unicode().into_iter().enumerate()
            .map(|(id, c)| (c.to_string(), id)).collect();
        let ph = crate::encoding::IMAGE_PLACEHOLDER;
        let tok = Tokenizer::from_json(&serde_json::json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "added_tokens": [
                {"id": crate::vision::IMAGE_TOKEN_ID, "content": ph, "special": true, "normalized": false},
                {"id": 1000, "content": "<｜User｜>", "special": true, "normalized": false},
                {"id": 1001, "content": "<｜Assistant｜>", "special": true, "normalized": false}
            ]
        }).to_string()).unwrap();
        let mut t = SessionTable::new(4, 1 << 20);
        let fp0 = crate::vision::sha256(b"img-zero");
        let fp1 = crate::vision::sha256(b"img-one");
        let fp2 = crate::vision::sha256(b"img-two");
        let h0 = u64::from_le_bytes(fp0[..8].try_into().unwrap());
        let h1 = u64::from_le_bytes(fp1[..8].try_into().unwrap());
        let p1 = format!("<｜User｜>{}{ph} then {ph}<｜Assistant｜>ok", "x".repeat(MIN_SHARED));
        let (ids1, spans1) = with_images(&tok, &p1, &[4, 6], &[h0, h1]);
        let (pl1, _) = t.plan_images(&p1, &tok, &spans1, &ids1);
        t.finish_images_meta(pl1.session_id, &p1, &ids1, &spans1, &[Some(fp0), Some(fp1)], false, 40_000, &[], &tok);

        // Turn 2: same 2 images -> both skipped
        let p2 = format!("{p1}<｜User｜>follow up<｜Assistant｜>");
        let hit2 = t.probe_image_prefix(&p2, &tok, &[Some(fp0), Some(fp1)], 40_000).unwrap();
        assert_eq!((hit2.rows, hit2.hashes), (vec![4, 6], vec![h0, h1]));

        // Turn 3: +1 new image -> first 2 skipped, only 3rd needs encoding
        let p3 = format!("{p1}<｜User｜>new {ph}<｜Assistant｜>");
        let hit3 = t.probe_image_prefix(&p3, &tok, &[Some(fp0), Some(fp1), Some(fp2)], 40_000).unwrap();
        assert_eq!((hit3.rows, hit3.hashes), (vec![4, 6], vec![h0, h1]));

        // Rewind dropping image 1 -> only image 0 skipped
        let prewind = format!("<｜User｜>{}{ph}<｜User｜>rewound<｜Assistant｜>", "x".repeat(MIN_SHARED));
        let hit_rw = t.probe_image_prefix(&prewind, &tok, &[Some(fp0)], 40_000).unwrap();
        assert_eq!((hit_rw.rows, hit_rw.hashes), (vec![4], vec![h0]));

        // Changed image 0 or HTTP URL (None) -> no skip
        assert!(t.probe_image_prefix(&p2, &tok, &[Some(fp2), Some(fp1)], 40_000).is_none());
        assert!(t.probe_image_prefix(&p2, &tok, &[None, Some(fp1)], 40_000).is_none());

        // Adaptive mode: same image count skips, growing count forces re-encode
        t.finish_images_meta(pl1.session_id, &p1, &ids1, &spans1, &[Some(fp0), Some(fp1)], true, 40_000, &[], &tok);
        assert!(t.probe_image_prefix(&p2, &tok, &[Some(fp0), Some(fp1)], 40_000).is_some());
        assert!(t.probe_image_prefix(&p3, &tok, &[Some(fp0), Some(fp1), Some(fp2)], 40_000).is_none());
    }

    #[test]
    fn an_image_turn_reuses_its_prefix() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = format!("<｜System｜>You answer about screenshots.<｜User｜>what is this?{}<｜Assistant｜>", crate::encoding::IMAGE_PLACEHOLDER);
        let (ids1, spans1) = with_images(&tok, &p1, &[5], &[7]);
        let (plan, _) = t.plan_images(&p1, &tok, &spans1, &ids1);
        assert_eq!(plan.reused, 0);
        assert_eq!(plan.base_session_id, 0);
        assert_eq!(plan.ids, ids1, "a cold request sends the prompt as it is");
        let gen = tok.encode("A screenshot.");
        t.finish_images(plan.session_id, &p1, &plan.ids, &spans1, &gen, &tok);
        // the next turn: the same image, the same text up to the new question
        let p2 = format!("{p1}A screenshot.<｜User｜>and this?</think>");
        let (ids2, spans2) = with_images(&tok, &p2, &[5], &[7]);
        let (plan2, _) = t.plan_images(&p2, &tok, &spans2, &ids2);
        assert_eq!(plan2.session_id, plan.session_id, "in place, not a new session");
        assert_eq!(plan2.ids, ids2, "the ids are a cold run's");
        let (start, rows, _) = spans1[0];
        let span_end = (start + rows) as usize;
        assert!(plan2.reused >= span_end, "the image is inside the reused prefix: {} of {span_end}", plan2.reused);
        // The reused prefix is the session's own ids: turn 1's prompt AND the ids it generated, which
        // turn 2's prompt repeats. (Compared against the session, not against ids1: a cut may sit past
        // the prompt, in the generated text.)
        let have = &t.sessions[&plan.session_id].ids;
        assert!(plan2.reused <= have.len(), "reused {} of {} ids", plan2.reused, have.len());
        assert_eq!(plan2.ids[..plan2.reused], have[..plan2.reused], "the reused ids are the session's own");
    }

    #[test]
    fn a_session_with_another_image_does_not_hide_this_images_session() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = format!("<｜System｜>You answer about screenshots.<｜User｜>what is this?{}<｜Assistant｜>", crate::encoding::IMAGE_PLACEHOLDER);
        let gen = tok.encode("A screenshot.");
        let (ids, mine) = with_images(&tok, &p1, &[5], &[7]);
        let (first, _) = t.plan_images(&p1, &tok, &mine, &ids);
        t.finish_images(first.session_id, &p1, &first.ids, &mine, &gen, &tok);
        // the same text around another image of the same size, used later
        let (_, other) = with_images(&tok, &p1, &[5], &[8]);
        let (second, _) = t.plan_images(&p1, &tok, &other, &ids);
        assert!(second.reused <= mine[0].0 as usize, "another image: nothing of it is reused: {}", second.reused);
        t.finish_images(second.session_id, &p1, &second.ids, &other, &gen, &tok);
        let p2 = format!("{p1}A screenshot.<｜User｜>and this?</think>");
        let (ids2, spans2) = with_images(&tok, &p2, &[5], &[7]);
        let (plan, _) = t.plan_images(&p2, &tok, &spans2, &ids2);
        assert_eq!(plan.session_id, first.session_id, "the first image's session continues in place");
        assert!(plan.reused >= (mine[0].0 + mine[0].1) as usize, "with its image: {}", plan.reused);
    }

    #[test]
    fn another_image_is_not_this_sessions_prefix() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = format!("<｜System｜>You answer about screenshots.</think>what is this?{}", crate::encoding::IMAGE_PLACEHOLDER);
        let (ids1, spans1) = with_images(&tok, &p1, &[5], &[7]);
        let (plan, _) = t.plan_images(&p1, &tok, &spans1, &ids1);
        t.finish_images(plan.session_id, &p1, &plan.ids, &spans1, &tok.encode("A screenshot."), &tok);
        // the same words, the same span size, a different image: the ids are identical, the KV is not
        let p2 = format!("{p1}A screenshot.</think>and this?");
        let (ids2, spans2) = with_images(&tok, &p2, &[5], &[8]);
        let (same_ids, _) = with_images(&tok, &p2, &[5], &[7]);
        assert_eq!(same_ids, ids2, "two images of one size spell identical ids");
        let (plan2, _) = t.plan_images(&p2, &tok, &spans2, &ids2);
        assert_ne!(plan2.session_id, plan.session_id);
        assert!(plan2.reused <= spans1[0].0 as usize, "nothing is reused from another image on: {}", plan2.reused);
        assert_eq!(plan2.ids, ids2);
    }

    #[test]
    fn image_plan_checks_literal_ids_at_the_last_added_edge() {
        let tok = byte_tokenizer();
        let ph = crate::encoding::IMAGE_PLACEHOLDER;
        let prefix = format!("{}{ph}{}", "a".repeat(80), "한".repeat(150));
        let text = format!("{prefix}{ph}tail");
        let (ids, spans) = with_images(&tok, &text, &[5, 7], &[11, 22]);
        let mut t = SessionTable::new(8, 1 << 20);
        t.next_id = 100;
        let (first, _) = t.plan_images(&text, &tok, &spans, &ids);
        t.finish_images(first.session_id, &text, &ids, &spans, &[], &tok);
        // Same spelling, but the second placeholder is now literal text. The image hash
        // check stops the match at its start, which is itself an added-token edge.
        let before = spans[1].0 as usize;
        let mut literal = ids[..before].to_vec();
        literal.extend(tok.encode_plain(&text[prefix.len()..]));
        let (p, released) = t.plan_images(&text, &tok, &spans[..1], &literal);
        assert!(released.is_empty());
        assert_eq!((p.session_id, p.base_session_id, p.matched), (101, 100, 100));
        assert_eq!((p.shared, p.reused, p.common), (prefix.len(), before, before));
        assert_eq!(p.ids, literal);
    }

    /// A byte tokenizer whose only added token is the image placeholder: independent of model files.
    fn byte_tokenizer() -> Tokenizer {
        let vocab: HashMap<_, _> = crate::tokenizer::bytes_to_unicode().into_iter().enumerate()
            .map(|(id, c)| (c.to_string(), id)).collect();
        Tokenizer::from_json(&serde_json::json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "added_tokens": [{"id": crate::vision::IMAGE_TOKEN_ID, "content": crate::encoding::IMAGE_PLACEHOLDER, "special": true, "normalized": false}]
        }).to_string()).unwrap()
    }

    #[test]
    fn template_prefix_stops_at_the_last_identical_control() {
        use crate::encoding::{EncodedPrompt, IMAGE_PLACEHOLDER as mark};
        let tok = byte_tokenizer();
        let mut table = SessionTable::new(4, 1 << 20);
        let lead = "한글 abc\n".repeat(14_000);
        let text = format!("{lead}{mark}literal{mark}끝{mark}tail");
        let spans: Vec<_> = text.match_indices(mark).map(|(i, _)| (i, i + mark.len())).collect();
        let prompt = EncodedPrompt { text: text.clone(), special_spans: Some(spans.clone()) };
        let ids = tok.encode_prompt(&prompt, 8);
        let id = table.plan_ids(ids.clone()).0.session_id;
        let mut saved = FinishedSession::new(text.clone(), ids.clone(), vec![], &tok.encode(mark), &tok);
        saved.controls = Some(spans.clone());
        table.finish_prepared(id, &mut saved);
        // An identical byte sequence may have been supplied as plain text in the other turn.
        for (next, controls, count) in [
            (text.clone(), vec![spans[0], spans[2]], 1),
            (text.replace("끝", "꽁"), spans.clone(), 2),
            (format!("{text}{mark}"), spans.clone(), 3),
            (text[..spans[1].1].to_string(), spans[..2].to_vec(), 2),
        ] {
            let prefix = table.template_prefix(&next, &controls);
            assert_eq!(prefix.as_ref().unwrap().0, count);
            let actual = tok.encode_continuation(&next, &controls, prefix, 8);
            assert_eq!(actual, tok.encode_prompt(&EncodedPrompt { text: next, special_spans: Some(controls) }, 1));
        }
        assert!(table.template_prefix(&text, &spans[1..]).is_none());
        assert!(table.template_prefix(&text.replacen("abc", "xyz", 1), &spans).is_none());
        table.finish(id, &text, &ids, &[], &tok);
        assert!(table.template_prefix(&text, &spans).is_none());
    }

    #[test]
    fn template_prefix_excludes_empty_generated_ids_and_survives_unrelated_turns() {
        use crate::encoding::{EncodedPrompt, IMAGE_PLACEHOLDER};
        let tok = byte_tokenizer();
        let mut table = SessionTable::new(4, 1 << 20);
        let text = format!("{}{IMAGE_PLACEHOLDER}", "x".repeat(TEMPLATE_MIN));
        let spans = vec![(TEMPLATE_MIN, text.len())];
        let ids = tok.encode_prompt(&EncodedPrompt { text: text.clone(), special_spans: Some(spans.clone()) }, 1);
        let id = table.plan_ids(ids.clone()).0.session_id;
        assert!(tok.token_bytes(256).is_empty());
        let mut saved = FinishedSession::new(text.clone(), ids.clone(), vec![], &[256, 256], &tok);
        saved.controls = Some(spans.clone());
        table.finish_prepared(id, &mut saved);
        let short = tok.encode("other");
        let other = table.plan_ids(short.clone()).0.session_id;
        table.finish(other, "other", &short, &[], &tok);
        assert_eq!(table.template_prefix(&text, &spans), Some((1, ids)));
        table.abandon(id);
        assert!(table.template_prefix(&text, &spans).is_none());
    }

    #[test]
    fn a_fork_before_finish_uses_the_previous_prefix() {
        let tok = byte_tokenizer();
        let mut t = SessionTable::new(8, 1 << 20);
        let text = "a".repeat(256);
        let ids = tok.encode(&text);
        let (first, _) = t.plan_ids(ids.clone());
        let id = first.session_id;
        t.finish(id, &text, &ids, &[], &tok);

        let (next, _) = t.plan_ids(ids.clone());
        assert_eq!(next.session_id, id);
        let (fork, _) = t.plan_ids(ids.clone());
        assert_eq!((fork.base_session_id, fork.reused), (id, ids.len()));
        assert!(t.sessions[&id].busy);
        let mut finished = FinishedSession::new(text.clone(), next.ids, vec![], &tok.encode("한글"), &tok);
        assert!(t.finish_prepared(id, &mut finished).is_empty());
        assert_eq!(finished.ids, ids);
        let s = &t.sessions[&id];
        assert!(!s.busy);
        assert_eq!(s.prompt_len, text.len());
        assert_eq!(s.text, format!("{text}한글"));
        assert_eq!(s.ids, tok.encode(&s.text));
        assert_eq!(s.ends, (1..=s.text.len()).collect::<Vec<_>>());
        t.unplan(fork.session_id);
        t.unpin_fork(id);

        let mut invalid = FinishedSession::new(text.clone(), ids.clone(), vec![], &[0xff], &tok);
        assert_eq!((invalid.text.as_str(), &invalid.ids), (text.as_str(), &ids));
        t.abandon(id);
        assert!(t.finish_prepared(id, &mut invalid).is_empty());
        assert_eq!(t.len(), 0);
    }

    #[test]
    fn a_pending_image_fork_keeps_its_parent_pinned_after_finish() {
        let tok = byte_tokenizer();
        let mut t = SessionTable::new(1, 1 << 20);
        let text = format!("{}{}", "a".repeat(80), crate::encoding::IMAGE_PLACEHOLDER);
        let (ids, spans) = with_images(&tok, &text, &[7], &[11]);
        let (first, _) = t.plan_images(&text, &tok, &spans, &ids);
        let id = first.session_id;
        t.finish_images(id, &text, &ids, &spans, &[], &tok);

        let (retry, _) = t.plan_images(&text, &tok, &spans, &ids);
        assert_eq!(retry.session_id, id);
        let (other, changed) = with_images(&tok, &text, &[7], &[12]);
        let (fork, _) = t.plan_images(&text, &tok, &changed, &other);
        assert_eq!((fork.base_session_id, fork.reused), (id, spans[0].0 as usize));
        assert_eq!(fork.ids, other);
        let mut finished = FinishedSession::new(text.clone(), retry.ids, spans.clone(), &tok.encode("ok"), &tok);
        assert!(t.finish_prepared(id, &mut finished).is_empty());

        // A different request adds pressure after the parent is idle but before fork submission.
        let (unrelated, released) = t.plan_ids(tok.encode(&"b".repeat(80)));
        assert!(released.is_empty());
        assert_eq!(t.sessions[&id].text, format!("{text}ok"));
        assert_eq!(t.sessions[&id].spans, spans);
        t.unplan(unrelated.session_id);
        t.unplan(fork.session_id);
        assert!(t.unpin_fork(id).is_empty());
        assert!(t.fork_pins.is_empty());
        assert_eq!(t.len(), 1);
        let (next, _) = t.plan_images(&text, &tok, &spans, &ids);
        assert_eq!((next.session_id, next.reused), (id, ids.len()));
    }

    /// A client re-encodes an image it already sent (a screenshot recompressed as the history grows):
    /// the text is the same, one image inside it is not. The session is reused up to that image, not
    /// past it and not from nothing.
    #[test]
    fn a_reencoded_image_keeps_the_prefix_before_it() {
        let tok = byte_tokenizer();
        let ph = crate::encoding::IMAGE_PLACEHOLDER;
        let p1 = format!("{}{ph}{}{ph}{}", "a".repeat(80), "b".repeat(40), "c".repeat(40));
        let p2 = format!("{p1}{}{}", "d".repeat(10), "e".repeat(20));
        let plan_once = |rows: &[u32], hashes: &[u64]| {
            let mut t = SessionTable::new(8, 1 << 20);
            let (ids1, spans1) = with_images(&tok, &p1, &[5, 6], &[7, 8]);
            let (first, _) = t.plan_images(&p1, &tok, &spans1, &ids1);
            t.finish_images(first.session_id, &p1, &first.ids, &spans1, &tok.encode(&"d".repeat(10)), &tok);
            let (ids2, spans2) = with_images(&tok, &p2, rows, hashes);
            let (plan, _) = t.plan_images(&p2, &tok, &spans2, &ids2);
            assert_eq!(plan.ids, ids2, "the ids are a cold run's");
            let from = if plan.base_session_id != 0 { plan.base_session_id } else { plan.session_id };
            assert!(plan.reused == 0 || from == first.session_id, "what is reused is the first session's");
            (plan.reused, spans1)
        };
        // the same images: everything up to the new text
        let (reused, spans1) = plan_once(&[5, 6], &[7, 8]);
        assert!(reused >= (spans1[1].0 + spans1[1].1) as usize, "both images reused: {reused}");
        // the second image re-encoded: the first image and the text up to the second
        let (reused, spans1) = plan_once(&[5, 6], &[7, 9]);
        assert_eq!(reused, spans1[1].0 as usize, "up to the second image");
        assert!(reused >= (spans1[0].0 + spans1[0].1) as usize, "the first image is inside it");
        // the first image re-encoded: only the text before it
        let (reused, spans1) = plan_once(&[5, 6], &[6, 8]);
        assert_eq!(reused, spans1[0].0 as usize, "up to the first image");
        // the first image re-encoded at another size: the later image's ids have moved, nothing of it is reused
        let (reused, spans1) = plan_once(&[4, 6], &[6, 8]);
        assert_eq!(reused, spans1[0].0 as usize, "up to the resized image");
        // the second image re-encoded at another size
        let (reused, spans1) = plan_once(&[5, 9], &[7, 9]);
        assert_eq!(reused, spans1[1].0 as usize, "up to the resized second image");
    }

    /// The session with this request's images still wins over one that shares the text with another image.
    #[test]
    fn the_session_with_the_same_images_wins_over_a_longer_text_with_another() {
        let tok = byte_tokenizer();
        let ph = crate::encoding::IMAGE_PLACEHOLDER;
        let p1 = format!("{}{ph}{}", "a".repeat(80), "b".repeat(40));
        let mut t = SessionTable::new(8, 1 << 20);
        let (ids, mine) = with_images(&tok, &p1, &[5], &[7]);
        let (first, _) = t.plan_images(&p1, &tok, &mine, &ids);
        t.finish_images(first.session_id, &p1, &first.ids, &mine, &[], &tok);
        // the same text around another image, with a longer history, used later
        let longer = format!("{p1}{}", "c".repeat(60));
        let (ids_o, other) = with_images(&tok, &longer, &[5], &[8]);
        let (second, _) = t.plan_images(&longer, &tok, &other, &ids_o);
        assert_eq!(second.reused, mine[0].0 as usize, "only the text before the other image");
        t.unpin_fork(second.base_session_id);
        t.finish_images(second.session_id, &longer, &second.ids, &other, &[], &tok);
        // this image again, with the longer text: the first session, image included
        let (ids3, spans3) = with_images(&tok, &longer, &[5], &[7]);
        let (plan, _) = t.plan_images(&longer, &tok, &spans3, &ids3);
        let from = if plan.base_session_id != 0 { plan.base_session_id } else { plan.session_id };
        assert_eq!(from, first.session_id);
        assert!(plan.reused >= (mine[0].0 + mine[0].1) as usize, "with its image: {}", plan.reused);
        assert_eq!(plan.ids, ids3);
    }

    /// The engine's reuse is positional: nothing before the position the plan names is recomputed. A cut
    /// inside an image span would split the placeholder run and reuse half an image's rows, so every cut
    /// must fall at a span boundary.
    #[test]
    fn a_cut_never_lands_inside_an_image_span() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let mut t = SessionTable::new(64, 1 << 20);
        let head = "<｜System｜>You answer about screenshots.<｜User｜>what is this?";
        let hashes = [7u64];
        let p1 = format!("{head}{}", crate::encoding::IMAGE_PLACEHOLDER);
        let (ids1, spans1) = with_images(&tok, &p1, &[5], &hashes);
        let (plan, _) = t.plan_images(&p1, &tok, &spans1, &ids1);
        let gen = tok.encode("A screenshot.");
        t.finish_images(plan.session_id, &p1, &plan.ids, &spans1, &gen, &tok);
        let (start, rows, _) = spans1[0];
        let (s0, s1) = (start as usize, (start + rows) as usize);
        // a follow-up that keeps the head and the placeholder, then a tail cut short at every byte: the
        // cut follows the span's own end, whatever the tail's length
        let tail = "A screenshot.</think>and this?";
        for n in 0..=tail.len() {
            let p2 = format!("{head}{}{}", crate::encoding::IMAGE_PLACEHOLDER, &tail[..n]);
            let (ids2, spans2) = with_images(&tok, &p2, &[5], &hashes);
            let (pl, _) = t.plan_images(&p2, &tok, &spans2, &ids2);
            if pl.session_id != plan.session_id {
                t.abandon(pl.session_id);
            }
            assert!(pl.reused <= s0 || pl.reused >= s1, "a cut at {} splits the span {s0}..{s1} (tail {n} bytes)", pl.reused);
        }
        // a follow-up whose text diverges before the placeholder cannot reach into it either
        let p3 = format!("<｜System｜>You answer about screenshots.<｜User｜>what is that?{}", crate::encoding::IMAGE_PLACEHOLDER);
        let (ids3, spans3) = with_images(&tok, &p3, &[5], &hashes);
        let (pl3, _) = t.plan_images(&p3, &tok, &spans3, &ids3);
        assert!(pl3.reused <= s0, "{} of the span {s0}..{s1}", pl3.reused);
    }

    /// A client can drop an image from its history (compaction, another provider path). The text then
    /// shares everything up to the placeholder's START offset, and the cut there must stop before the
    /// span: reusing `rows - 1` image ids would send image ids that no span covers.
    #[test]
    fn dropping_the_image_does_not_reuse_its_rows() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let head = "<｜System｜>You answer about screenshots.<｜User｜>look:";
        let p1 = format!("{head}{}<｜Assistant｜>", crate::encoding::IMAGE_PLACEHOLDER);
        let (ids1, spans1) = with_images(&tok, &p1, &[5], &[7]);
        let (plan, _) = t.plan_images(&p1, &tok, &spans1, &ids1);
        t.finish_images(plan.session_id, &p1, &plan.ids, &spans1, &tok.encode("Red."), &tok);
        let (start, rows, _) = spans1[0];
        let (s0, s1) = (start as usize, (start + rows) as usize);
        // the follow-up keeps the text up to the placeholder and goes on without it
        let p2 = format!("{head}<｜Assistant｜>Red.");
        let (plan2, _) = t.plan(&p2, &tok, 1);
        assert!(plan2.reused <= s0, "a text follow-up reused {} ids, inside the span {s0}..{s1}", plan2.reused);
        assert_eq!(plan2.ids, tok.encode(&p2), "the ids are a cold run's, with no image ids");
        assert!(
            !plan2.ids.iter().any(|&x| x == crate::vision::IMAGE_TOKEN_ID),
            "no image id is left in the prompt"
        );
    }

    /// The table's format changed (DSFT0002: a session carries its image spans). A file of the previous
    /// format is refused, not misread, and goes once read, so the next start begins clean.
    #[test]
    fn a_table_of_the_previous_format_is_refused() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let dir = std::env::temp_dir().join(format!("dsfront-old-table-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("front.table");
        let t = SessionTable::new(8, 1 << 20);
        assert_eq!(t.save(&path, 3600), Ok(0), "an empty table: the header alone");
        let mut b = std::fs::read(&path).unwrap();
        b[..8].copy_from_slice(b"DSFT0001");
        std::fs::write(&path, &b).unwrap();
        let mut u = SessionTable::new(8, 1 << 20);
        assert_eq!(u.load(&path, &tok, 3600), Err("not a saved table".into()));
        assert!(!path.exists(), "the old table goes once read");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_saved_table_keeps_its_images() {
        let Ok(tok) = Tokenizer::from_file(TOKENIZER) else { return };
        let dir = std::env::temp_dir().join(format!("dsfront-image-table-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("front.table");
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = format!("<｜System｜>You answer about screenshots.</think>what is this?{}", crate::encoding::IMAGE_PLACEHOLDER);
        let (ids1, spans1) = with_images(&tok, &p1, &[5], &[7]);
        let (plan, _) = t.plan_images(&p1, &tok, &spans1, &ids1);
        let gen = tok.encode("A screenshot.");
        t.finish_images(plan.session_id, &p1, &plan.ids, &spans1, &gen, &tok);
        assert_eq!(t.save(&path, 3600), Ok(1));
        let mut u = SessionTable::new(8, 1 << 20);
        assert_eq!(u.load(&path, &tok, 3600), Ok(1), "a session with images loads back");
        let p2 = format!("{p1}A screenshot.</think>and this?");
        let (ids2, spans2) = with_images(&tok, &p2, &[5], &[7]);
        let (plan2, _) = u.plan_images(&p2, &tok, &spans2, &ids2);
        assert_eq!(plan2.session_id, plan.session_id);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        assert_eq!(plan2.ids, ids2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
