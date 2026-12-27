//! Byte-level BPE tokeniser for DeepSeek-V4.1, read from the checkpoint's tokenizer.json.
//!
//! Encoding follows the Hugging Face `tokenizers` pipeline the reference uses:
//! 1. added tokens are cut out of the text first, leftmost-longest, in two passes (tokens with
//!    `normalized: false`, then those with `normalized: true` on what is left; there is no
//!    normaliser, so both passes see the raw text);
//! 2. the rest is pre-tokenised (pretok.rs) into pieces;
//! 3. each piece's bytes go through BPE: repeatedly merge the adjacent pair with the lowest merge
//!    rank, leftmost first.
//! Decoding maps every id back to its bytes (added tokens to their text).

mod pretok;
mod unicode_tables;

pub use pretok::pretokenize;

use serde::Deserialize;
use std::collections::{BinaryHeap, HashMap};
use std::cmp::Reverse;
use std::hash::{BuildHasherDefault, Hasher};

/// A small, fast hasher for integer and short byte keys (FxHash).
#[derive(Default, Clone, Copy)]
pub struct FxHasher {
    hash: u64,
}

const FX_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(buf) ^ ((rest.len() as u64) << 56));
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

impl FxHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.hash = (self.hash.rotate_left(5) ^ w).wrapping_mul(FX_SEED);
    }
}

pub type FxBuild = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = HashMap<K, V, FxBuild>;

/// GPT-2's byte → printable char map, which byte-level vocab strings are written in.
pub fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        out[*b as usize] = char::from_u32(*c).unwrap();
    }
    out
}

#[derive(Deserialize)]
struct JsonAddedToken {
    id: u32,
    content: String,
    special: bool,
    normalized: bool,
}

#[derive(Deserialize)]
struct JsonModel {
    #[serde(rename = "type")]
    kind: String,
    vocab: HashMap<String, u32>,
    merges: Vec<String>,
}

#[derive(Deserialize)]
struct JsonTokenizer {
    added_tokens: Vec<JsonAddedToken>,
    model: JsonModel,
}

/// A byte trie over added-token strings, for leftmost-longest matching.
struct Trie {
    // nodes[i] = (sorted children (byte, node), token id ending here)
    nodes: Vec<(Vec<(u8, u32)>, Option<u32>)>,
    first: [bool; 256],
}

impl Trie {
    fn new() -> Self {
        Trie { nodes: vec![(Vec::new(), None)], first: [false; 256] }
    }
    fn insert(&mut self, s: &[u8], id: u32) {
        self.first[s[0] as usize] = true;
        let mut n = 0usize;
        for &b in s {
            let next = match self.nodes[n].0.binary_search_by_key(&b, |&(k, _)| k) {
                Ok(i) => self.nodes[n].0[i].1 as usize,
                Err(i) => {
                    let new = self.nodes.len();
                    self.nodes.push((Vec::new(), None));
                    self.nodes[n].0.insert(i, (b, new as u32));
                    new
                }
            };
            n = next;
        }
        self.nodes[n].1 = Some(id);
    }
    /// Longest token starting at `pos`: (end, id).
    fn longest_at(&self, b: &[u8], pos: usize) -> Option<(usize, u32)> {
        let mut n = 0usize;
        let mut best = None;
        let mut i = pos;
        while i < b.len() {
            match self.nodes[n].0.binary_search_by_key(&b[i], |&(k, _)| k) {
                Ok(j) => n = self.nodes[n].0[j].1 as usize,
                Err(_) => break,
            }
            i += 1;
            if let Some(id) = self.nodes[n].1 {
                best = Some((i, id));
            }
        }
        best
    }
    /// The same split by byte positions within `b[start..end]`: `gap(a, b)` and `tok(a, b)`.
    fn split_pos(&self, b: &[u8], start: usize, end: usize, gap: &mut impl FnMut(usize, usize), tok: &mut impl FnMut(usize, usize)) {
        let (mut i, mut last) = (start, start);
        while i < end {
            if self.first[b[i] as usize] {
                if let Some((e, _)) = self.longest_at(&b[..end], i) {
                    if i > last {
                        gap(last, i);
                    }
                    tok(i, e);
                    i = e;
                    last = e;
                    continue;
                }
            }
            i += 1;
        }
        if last < end {
            gap(last, end);
        }
    }
    /// Leftmost-longest split of `s`: calls `text` for gaps and `tok` for matches.
    fn split<'a>(&self, s: &'a str, text: &mut impl FnMut(&'a str), tok: &mut impl FnMut(u32)) {
        let b = s.as_bytes();
        let (mut i, mut last) = (0usize, 0usize);
        while i < b.len() {
            if self.first[b[i] as usize] {
                if let Some((end, id)) = self.longest_at(b, i) {
                    if i > last {
                        text(&s[last..i]);
                    }
                    tok(id);
                    i = end;
                    last = end;
                    continue;
                }
            }
            i += 1;
        }
        if last < b.len() {
            text(&s[last..]);
        }
    }
}

pub struct Tokenizer {
    /// merges[(left, right)] = (rank, merged id)
    merges: FxHashMap<u64, (u32, u32)>,
    /// id of the single-byte token for every byte
    byte_ids: [u32; 256],
    /// bytes of every id
    id_bytes: Vec<Box<[u8]>>,
    added_raw: Trie,
    added_norm: Trie,
    max_added_len: usize,
    special: Vec<bool>,
    token_ids: HashMap<String, u32>,
}

/// Per-thread memo of piece → ids.
pub struct Cache {
    map: FxHashMap<Box<[u8]>, Box<[u32]>>,
    limit: usize,
}

impl Default for Cache {
    fn default() -> Self {
        Cache { map: FxHashMap::default(), limit: CACHE_MAX }
    }
}

const CACHE_MAX: usize = 200_000;
const CACHE_MAX_PIECE: usize = 64;
const CHUNK: usize = 1 << 16;
const MAX_SPAN_WORKERS: usize = 15;
const SPAN_CACHE_MAX: usize = 2048;
static SPAN_WORKERS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(MAX_SPAN_WORKERS);

fn prompt_cuts(len: usize, spans: &[(usize, usize)], threads: usize) -> Vec<(usize, usize)> {
    if threads <= 1 || len < 2 * CHUNK || spans.len() < 2 {
        return Vec::new();
    }
    let budget = SPAN_WORKERS.available_permits().div_ceil(2).max(1);
    let target = len.div_ceil(threads.min(budget + 1)).max(CHUNK);
    let mut cuts = Vec::new();
    let mut next = target;
    let mut cursor = 0;
    for (index, &(start, end)) in spans.iter().enumerate() {
        if start - cursor >= 2 * CHUNK {
            return Vec::new();
        }
        if start >= next && len - start >= CHUNK / 2 {
            cuts.push((index, start));
            next = start + target;
        }
        cursor = end;
    }
    if len - cursor >= 2 * CHUNK {
        return Vec::new();
    }
    cuts
}

#[inline]
fn pair_key(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

impl Tokenizer {
    pub fn from_file(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let j: JsonTokenizer = serde_json::from_str(text).map_err(|e| format!("tokenizer.json: {e}"))?;
        if j.model.kind != "BPE" {
            return Err(format!("unsupported model type {}", j.model.kind));
        }
        let b2u = bytes_to_unicode();
        let mut u2b: HashMap<char, u8> = HashMap::new();
        for (b, c) in b2u.iter().enumerate() {
            u2b.insert(*c, b as u8);
        }
        let max_id = j
            .model
            .vocab
            .values()
            .copied()
            .chain(j.added_tokens.iter().map(|t| t.id))
            .max()
            .unwrap_or(0) as usize;
        let mut id_bytes: Vec<Box<[u8]>> = vec![Box::new([]); max_id + 1];
        let mut token_ids = HashMap::new();
        for (s, &id) in &j.model.vocab {
            // Vocab strings are byte-level encoded; special strings stored in the vocab (ids 0-2)
            // are not, and are overwritten below by their added-token text.
            let bytes: Option<Vec<u8>> = s.chars().map(|c| u2b.get(&c).copied()).collect();
            id_bytes[id as usize] = bytes.unwrap_or_else(|| s.as_bytes().to_vec()).into_boxed_slice();
            token_ids.insert(s.clone(), id);
        }
        let mut special = vec![false; max_id + 1];
        let mut added_raw = Trie::new();
        let mut added_norm = Trie::new();
        for t in &j.added_tokens {
            id_bytes[t.id as usize] = t.content.as_bytes().to_vec().into_boxed_slice();
            special[t.id as usize] = t.special;
            token_ids.insert(t.content.clone(), t.id);
            if t.normalized {
                added_norm.insert(t.content.as_bytes(), t.id);
            } else {
                added_raw.insert(t.content.as_bytes(), t.id);
            }
        }
        let mut byte_ids = [0u32; 256];
        for b in 0..256 {
            let s = b2u[b].to_string();
            byte_ids[b] = *j.model.vocab.get(&s).ok_or_else(|| format!("byte {b} has no token"))?;
        }
        let mut merges = FxHashMap::default();
        merges.reserve(j.model.merges.len());
        for (rank, m) in j.model.merges.iter().enumerate() {
            let (a, b) = m.split_once(' ').ok_or_else(|| format!("bad merge {m:?}"))?;
            let ia = *j.model.vocab.get(a).ok_or_else(|| format!("merge part {a:?} not in vocab"))?;
            let ib = *j.model.vocab.get(b).ok_or_else(|| format!("merge part {b:?} not in vocab"))?;
            let ab = format!("{a}{b}");
            let iab = *j.model.vocab.get(&ab).ok_or_else(|| format!("merge result {ab:?} not in vocab"))?;
            merges.entry(pair_key(ia, ib)).or_insert((rank as u32, iab));
        }
        let max_added_len = j.added_tokens.iter().map(|t| t.content.len()).max().unwrap_or(0);
        Ok(Tokenizer { merges, byte_ids, id_bytes, added_raw, added_norm, max_added_len, special, token_ids })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_bytes.len()
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.token_ids.get(s).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_bytes.get(id as usize).map(|b| &b[..]).unwrap_or(&[])
    }

    /// Encode `text`, cutting out added tokens (special or not) wherever they occur.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut cache = Cache::default();
        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        self.encode_with(text, &mut cache, &mut out);
        out
    }

    /// Encode with a caller-owned cache, appending to `out`.
    pub fn encode_with(&self, text: &str, cache: &mut Cache, out: &mut Vec<u32>) {
        // Two passes over added tokens, then pre-tokenise and BPE what is left.
        let out_cell = std::cell::RefCell::new(out);
        let mut plain = |seg: &str| {
            let mut emit = |t: &str| {
                pretokenize(t, &mut |piece| self.bpe_piece(piece.as_bytes(), cache, &mut out_cell.borrow_mut()));
            };
            self.added_norm.split(seg, &mut emit, &mut |id| out_cell.borrow_mut().push(id));
        };
        self.added_raw.split(text, &mut plain, &mut |id| out_cell.borrow_mut().push(id));
    }

    /// Encode `text` as ordinary BPE text without recognizing any added/special tokens.
    /// Equivalent to 1214 `encoding.py`'s `_literal_tokenizer` (added_tokens = []).
    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        let mut cache = Cache::default();
        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        self.encode_plain_with(text, &mut cache, &mut out);
        out
    }

    /// Encode plain text (no added tokens) with a caller-owned cache, appending to `out`.
    pub fn encode_plain_with(&self, text: &str, cache: &mut Cache, out: &mut Vec<u32>) {
        pretokenize(text, &mut |piece| self.bpe_piece(piece.as_bytes(), cache, out));
    }

    /// Encode an `EncodedPrompt`. For `V41`/`V41_1017` (`special_spans == None`), tokenizes flat
    /// `text` with all added tokens. For `V41_1214` (`special_spans == Some(spans)`), preserves
    /// only template-marked control spans as special IDs and encodes everything else as plain BPE.
    pub fn encode_prompt(&self, prompt: &crate::encoding::EncodedPrompt, threads: usize) -> Vec<u32> {
        let Some(spans) = &prompt.special_spans else {
            return self.encode_parallel(&prompt.text, threads);
        };
        self.encode_controlled(&prompt.text, spans, threads)
    }

    pub(crate) fn encode_continuation(
        &self, text: &str, spans: &[(usize, usize)], prefix: Option<(usize, Vec<u32>)>, threads: usize,
    ) -> Vec<u32> {
        let Some((count, mut ids)) = prefix else { return self.encode_controlled(text, spans, threads) };
        let cut = spans[count - 1].1;
        let tail: Vec<_> = spans[count..].iter().map(|&(a, b)| (a - cut, b - cut)).collect();
        ids.extend(self.encode_controlled(&text[cut..], &tail, threads));
        ids
    }

    fn encode_controlled(&self, text: &str, spans: &[(usize, usize)], threads: usize) -> Vec<u32> {
        let cuts = prompt_cuts(text.len(), spans, threads);
        if cuts.is_empty() {
            return self.encode_spans(text, spans, 0, threads, CACHE_MAX);
        }
        let Ok(_workers) = SPAN_WORKERS.try_acquire_many(cuts.len() as u32) else {
            return self.encode_spans(text, spans, 0, 1, SPAN_CACHE_MAX);
        };
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(cuts.len());
            let mut first = 0;
            let mut start = 0;
            for (last, end) in cuts {
                let group = &spans[first..last];
                handles.push(scope.spawn(move || self.encode_spans(&text[..end], group, start, 1, SPAN_CACHE_MAX)));
                first = last;
                start = end;
            }
            let tail = self.encode_spans(text, &spans[first..], start, 1, SPAN_CACHE_MAX);
            let mut parts: Vec<_> = handles.into_iter().map(|handle| handle.join().unwrap()).collect();
            parts.push(tail);
            parts.concat()
        })
    }

    fn encode_spans(&self, text: &str, spans: &[(usize, usize)], mut cursor: usize, threads: usize, limit: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity((text.len() - cursor) / 3 + 16);
        let mut cache = Cache { limit, ..Cache::default() };
        for &(start, end) in spans {
            if start > cursor {
                let slice = &text[cursor..start];
                if slice.len() >= 2 * CHUNK && threads > 1 {
                    out.extend(self.encode_plain_parallel(slice, threads));
                } else {
                    self.encode_plain_with(slice, &mut cache, &mut out);
                }
            }
            let tok = &text[start..end];
            if let Some(id) = self.token_id(tok) {
                out.push(id);
            } else {
                self.encode_plain_with(tok, &mut cache, &mut out);
            }
            cursor = end;
        }
        if cursor < text.len() {
            let slice = &text[cursor..];
            if slice.len() >= 2 * CHUNK && threads > 1 {
                out.extend(self.encode_plain_parallel(slice, threads));
            } else {
                self.encode_plain_with(slice, &mut cache, &mut out);
            }
        }
        out
    }

    /// Encode a long plain-text slice (no added tokens) on several threads.
    pub fn encode_plain_parallel(&self, text: &str, threads: usize) -> Vec<u32> {
        if text.len() < 2 * CHUNK || threads <= 1 {
            return self.encode_plain(text);
        }
        let target = (text.len() / threads).max(CHUNK);
        let b = text.as_bytes();
        let mut cuts = vec![0usize];
        let mut pos = target;
        while pos < b.len() {
            let mut i = pos;
            let mut found = None;
            while i + 1 < b.len() {
                if b[i] == b'\n' {
                    let nb = b[i + 1];
                    let ws = matches!(nb, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) || nb >= 0x80;
                    if !ws {
                        found = Some(i + 1);
                        break;
                    }
                }
                i += 1;
            }
            match found {
                Some(c) => {
                    cuts.push(c);
                    pos = c + target;
                }
                None => break,
            }
        }
        cuts.push(b.len());
        let mut parts: Vec<Vec<u32>> = vec![Vec::new(); cuts.len() - 1];
        std::thread::scope(|sc| {
            for (k, part) in parts.iter_mut().enumerate() {
                let seg = &text[cuts[k]..cuts[k + 1]];
                sc.spawn(move || {
                    let mut cache = Cache::default();
                    self.encode_plain_with(seg, &mut cache, part);
                });
            }
        });
        parts.concat()
    }

    /// Encode a long text on several threads. Cuts only where a piece boundary is certain:
    /// after a newline that is followed by a non-whitespace char.
    pub fn encode_parallel(&self, text: &str, threads: usize) -> Vec<u32> {
        const CHUNK: usize = 1 << 16;
        if text.len() < 2 * CHUNK || threads <= 1 {
            return self.encode(text);
        }
        let target = (text.len() / threads).max(CHUNK);
        let b = text.as_bytes();
        let mut cuts = vec![0usize];
        let mut pos = target;
        while pos < b.len() {
            // find '\n' followed by a byte that starts a non-whitespace char
            let mut i = pos;
            let mut found = None;
            while i + 1 < b.len() {
                if b[i] == b'\n' {
                    let nb = b[i + 1];
                    let ws = matches!(nb, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) || nb >= 0x80;
                    if !ws && self.cut_is_safe(text, i + 1, 64) {
                        found = Some(i + 1);
                        break;
                    }
                }
                i += 1;
            }
            match found {
                Some(c) => {
                    cuts.push(c);
                    pos = c + target;
                }
                None => break,
            }
        }
        cuts.push(b.len());
        let mut parts: Vec<Vec<u32>> = vec![Vec::new(); cuts.len() - 1];
        std::thread::scope(|sc| {
            for (k, part) in parts.iter_mut().enumerate() {
                let seg = &text[cuts[k]..cuts[k + 1]];
                sc.spawn(move || {
                    let mut cache = Cache::default();
                    self.encode_with(seg, &mut cache, part);
                });
            }
        });
        parts.concat()
    }

    /// A cut is safe if no added token spans it.
    fn cut_is_safe(&self, text: &str, cut: usize, lookback: usize) -> bool {
        // Added tokens are at most a few dozen bytes; check whether one starting shortly before the
        // cut would cross it.
        let b = text.as_bytes();
        let lo = cut.saturating_sub(lookback);
        for start in lo..cut {
            for trie in [&self.added_raw, &self.added_norm] {
                if trie.first[b[start] as usize] {
                    if let Some((end, _)) = trie.longest_at(b, start) {
                        if end > cut {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    fn bpe_piece(&self, piece: &[u8], cache: &mut Cache, out: &mut Vec<u32>) {
        if piece.len() == 1 {
            out.push(self.byte_ids[piece[0] as usize]);
            return;
        }
        if piece.len() <= CACHE_MAX_PIECE {
            if let Some(ids) = cache.map.get(piece) {
                out.extend_from_slice(ids);
                return;
            }
        }
        let start = out.len();
        if piece.len() <= 48 {
            self.bpe_small(piece, out);
        } else if piece.len() >= 256 && piece.iter().all(|&b| b == piece[0]) {
            self.bpe_repeated(self.byte_ids[piece[0] as usize], piece.len(), out);
        } else {
            self.bpe_large(piece, out);
        }
        if piece.len() <= CACHE_MAX_PIECE {
            if cache.map.len() >= cache.limit {
                if cache.limit < CACHE_MAX {
                    return;
                }
                cache.map.clear();
            }
            cache.map.insert(piece.into(), out[start..].into());
        }
    }

    /// Quadratic BPE for short pieces: merge the lowest-ranked pair, leftmost first, until none is left.
    fn bpe_small(&self, piece: &[u8], out: &mut Vec<u32>) {
        let mut sym: [u32; 48] = [0; 48];
        let mut n = piece.len();
        for (i, &b) in piece.iter().enumerate() {
            sym[i] = self.byte_ids[b as usize];
        }
        loop {
            let mut best = u32::MAX;
            let mut best_i = 0;
            let mut best_id = 0;
            for i in 0..n - 1 {
                if let Some(&(rank, id)) = self.merges.get(&pair_key(sym[i], sym[i + 1])) {
                    if rank < best {
                        best = rank;
                        best_i = i;
                        best_id = id;
                    }
                }
            }
            if best == u32::MAX {
                break;
            }
            sym[best_i] = best_id;
            sym.copy_within(best_i + 2..n, best_i + 1);
            n -= 1;
            if n == 1 {
                break;
            }
        }
        out.extend_from_slice(&sym[..n]);
    }

    // Keep the ordinary byte-to-id conversion and heap loop together, and both
    // large-piece paths out of the hot small-piece and cache code.
    #[inline(never)]
    fn bpe_large(&self, piece: &[u8], out: &mut Vec<u32>) {
        let id = piece.iter().map(|&b| self.byte_ids[b as usize]).collect();
        self.bpe_heap(id, out);
    }

    /// Batch leftmost pairs of equal rank in a uniform run. Each odd round leaves
    /// one unpaired symbol in front of the suffix from earlier rounds.
    #[inline(never)]
    fn bpe_repeated(&self, mut id: u32, mut n: usize, out: &mut Vec<u32>) {
        let mut tail = Vec::new();
        while n >= 2 {
            let Some(&(rank, merged)) = self.merges.get(&pair_key(id, id)) else {
                if tail.is_empty() {
                    out.resize(out.len() + n, id);
                    return;
                }
                break;
            };
            // A suffix pair or a newly formed pair can preempt the next (id, id).
            // Resume the heap before this round if its merges may interleave.
            let earlier = |a, b| self.merges.get(&pair_key(a, b)).is_some_and(|&(r, _)| r <= rank);
            if earlier(merged, id) || earlier(merged, merged)
                || tail.first().is_some_and(|&t| earlier(id, t))
                || tail.windows(2).any(|w| earlier(w[0], w[1]))
            {
                break;
            }
            if n % 2 != 0 {
                tail.insert(0, id);
            }
            n /= 2;
            id = merged;
        }
        let mut ids = vec![id; n];
        ids.extend(tail);
        self.bpe_heap(ids, out);
    }

    /// Heap-based BPE for long pieces, as `tokenizers`' Word::merge_all: min (rank, position) first.
    #[inline(always)]
    fn bpe_heap(&self, mut id: Vec<u32>, out: &mut Vec<u32>) {
        let n = id.len();
        let mut prev: Vec<isize> = (0..n as isize).map(|i| i - 1).collect();
        let mut next: Vec<isize> = (0..n as isize).map(|i| if i + 1 < n as isize { i + 1 } else { -1 }).collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32)>> = BinaryHeap::new();
        for i in 0..n - 1 {
            if let Some(&(rank, nid)) = self.merges.get(&pair_key(id[i], id[i + 1])) {
                heap.push(Reverse((rank, i, nid)));
            }
        }
        while let Some(Reverse((rank, i, nid))) = heap.pop() {
            if !alive[i] || next[i] < 0 {
                continue;
            }
            let j = next[i] as usize;
            match self.merges.get(&pair_key(id[i], id[j])) {
                Some(&(r, m)) if r == rank && m == nid => {}
                _ => continue,
            }
            id[i] = nid;
            alive[j] = false;
            next[i] = next[j];
            if next[j] >= 0 {
                prev[next[j] as usize] = i as isize;
            }
            if prev[i] >= 0 {
                let p = prev[i] as usize;
                if let Some(&(r, m)) = self.merges.get(&pair_key(id[p], id[i])) {
                    heap.push(Reverse((r, p, m)));
                }
            }
            if next[i] >= 0 {
                let q = next[i] as usize;
                if let Some(&(r, m)) = self.merges.get(&pair_key(id[i], id[q])) {
                    heap.push(Reverse((r, i, m)));
                }
            }
        }
        let mut i = 0isize;
        while i >= 0 {
            out.push(id[i as usize]);
            i = next[i as usize];
        }
    }

    /// Byte spans of the added tokens that encoding finds in `text`, in order. Tokenisation restarts
    /// at each edge of one, so a text can be cut there and its parts encoded separately.
    pub fn added_spans(&self, text: &str) -> Vec<(usize, usize)> {
        let b = text.as_bytes();
        let spans = std::cell::RefCell::new(Vec::new());
        let mut gap = |a: usize, e: usize| self.added_norm.split_pos(b, a, e, &mut |_, _| {}, &mut |x, y| spans.borrow_mut().push((x, y)));
        self.added_raw.split_pos(b, 0, b.len(), &mut gap, &mut |x, y| spans.borrow_mut().push((x, y)));
        spans.into_inner()
    }

    /// Added-token edges at or before `shared`, latest first. Usually the last turn marker
    /// suffices. Only split where neither pass can cross, and defer the earlier part until needed.
    pub(crate) fn added_edges<'a>(&'a self, text: &'a str, shared: usize) -> impl Iterator<Item = usize> + 'a {
        // Skip a long plain tail, including starts at shared itself in the search.
        let last = text.as_bytes()[..(shared + 1).min(text.len())].iter()
            .rposition(|&b| self.added_raw.first[b as usize] || self.added_norm.first[b as usize]).unwrap_or(0);
        // Stay on the ordinary full scan for short prefixes. Bound retries on overlapping tokens.
        let near = text.floor_char_boundary(last.saturating_sub(256));
        let start = text[..near].char_indices().rev().take(64)
            .map(|(i, _)| i).find(|&i| self.cut_is_safe(text, i, self.max_added_len)).unwrap_or(0);
        // A normalized token starting at last can be interrupted by a raw token whose
        // own longest match extends another token length beyond it.
        let end = text.ceil_char_boundary((last + 2 * self.max_added_len).min(text.len()));
        [start..end, 0..start].into_iter().filter(|r| !r.is_empty()).flat_map(move |r| {
            let offset = r.start;
            self.added_spans(&text[r]).into_iter().rev().flat_map(move |(a, e)| [offset + e, offset + a])
        }).filter(move |&p| p <= shared)
    }

    /// Bytes of a token sequence (added tokens as their text).
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut v = Vec::new();
        for &id in ids {
            v.extend_from_slice(self.token_bytes(id));
        }
        v
    }

    /// Text of a token sequence; invalid UTF-8 is replaced, as the reference decoder does.
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }
}

#[cfg(test)]
mod prompt_tests {
    use super::*;
    use crate::encoding::{EncodedPrompt, USER_SP};

    // The contention test makes assertions about the process-wide worker count.
    static WORKER_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn prompt_cuts_respect_thread_and_plain_slice_limits() {
        let _guard = WORKER_TEST.lock().unwrap();
        let spans: Vec<_> = (0..16).map(|index| (index * CHUNK, index * CHUNK + 1)).collect();
        for threads in [0, 1, 2, 3, 8, 32, usize::MAX] {
            let cuts = prompt_cuts(16 * CHUNK, &spans, threads);
            assert_eq!(cuts.is_empty(), threads <= 1);
            assert!(cuts.len() < threads.max(1));
            assert!(cuts.len() <= MAX_SPAN_WORKERS);
            for (index, offset) in cuts {
                assert_eq!(offset, spans[index].0);
            }
        }
        assert!(prompt_cuts(2 * CHUNK - 1, &spans[..2], 8).is_empty());
        assert_eq!(prompt_cuts(2 * CHUNK, &spans[..2], 8), [(1, CHUNK)]);
        assert!(prompt_cuts(4 * CHUNK, &spans[2..4], 8).is_empty());
        assert!(prompt_cuts(5 * CHUNK, &[spans[0], spans[1], spans[4]], 8).is_empty());
        assert!(prompt_cuts(3 * CHUNK + 1, &spans[..2], 8).is_empty());
    }

    fn prompt_tokenizer() -> Tokenizer {
        let mut vocab: HashMap<_, _> = bytes_to_unicode().into_iter().enumerate()
            .map(|(id, ch)| (ch.to_string(), id)).collect();
        vocab.insert("ab".to_owned(), 256);
        Tokenizer::from_json(&serde_json::json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": ["a b"]},
            "added_tokens": [{"id": 257, "content": USER_SP, "special": true, "normalized": false}]
        }).to_string()).unwrap()
    }

    #[test]
    fn continuation_matches_full_bpe_across_parallel_control_spans() {
        let _guard = WORKER_TEST.lock().unwrap();
        let tok = prompt_tokenizer();
        let mut text = String::new();
        let mut spans = Vec::new();
        for _ in 0..8 {
            text.push_str(&"ab ab\n".repeat(12_000));
            text.push_str(USER_SP); // literal
            let start = text.len();
            text.push_str(USER_SP);
            spans.push((start, text.len()));
        }
        let cut = spans[1].1;
        let prefix = tok.encode_prompt(&EncodedPrompt {
            text: text[..cut].to_string(), special_spans: Some(spans[..2].to_vec()),
        }, 1);
        let actual = tok.encode_continuation(&text, &spans, Some((2, prefix)), 8);
        let prompt = EncodedPrompt { text, special_spans: Some(spans) };
        assert_eq!(actual, tok.encode_prompt(&prompt, 1));
        assert_eq!(actual, tok.encode_prompt(&prompt, 8));
    }

    #[test]
    fn reverse_edges_match_both_added_token_passes_at_every_cut() {
        let vocab: HashMap<_, _> = bytes_to_unicode().into_iter().enumerate()
            .map(|(id, ch)| (ch.to_string(), id)).collect();
        let long = format!("<{}>", "a".repeat(96));
        let tok = Tokenizer::from_json(&serde_json::json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "added_tokens": [
                {"id": 256, "content": "<x>", "special": true, "normalized": false},
                {"id": 257, "content": "<x>한", "special": true, "normalized": false},
                {"id": 258, "content": "한<x>", "special": false, "normalized": true},
                {"id": 259, "content": "한글", "special": false, "normalized": true},
                {"id": 260, "content": long, "special": true, "normalized": false},
                {"id": 261, "content": "한<", "special": false, "normalized": true}
            ]
        }).to_string()).unwrap();
        // At the start of the last 한, the raw token after it must suppress the normalized
        // 한< match even though its closing > lies beyond one token length of lookahead.
        let text = format!("한<x>한글{long}{}한글<x>한{}<x> 한{long}", "🌏".repeat(60), "z".repeat(300));
        let spans = tok.added_spans(&text);
        for shared in text.char_indices().map(|(i, _)| i).chain([text.len()]) {
            let expected: Vec<_> = spans.iter().rev().flat_map(|&(a, e)| [e, a]).filter(|&p| p <= shared).collect();
            assert_eq!(tok.added_edges(&text, shared).collect::<Vec<_>>(), expected, "shared={shared}");
        }
        // The unknown marker puts the first split inside the normalized token 한글.
        let text = format!("한글{}<unknown>", "z".repeat(256));
        assert_eq!(tok.added_edges(&text, text.len()).collect::<Vec<_>>(), ["한글".len(), 0]);
    }

    #[test]
    fn parallel_prompt_preserves_marked_and_literal_tokens_under_contention() {
        let _guard = WORKER_TEST.lock().unwrap();
        let tok = prompt_tokenizer();
        let mut text = String::from("prefix 한글");
        let mut spans = Vec::new();
        let plain = format!("ab {USER_SP} 🌏\r\n").repeat(100);
        for turn in 0..96 {
            for token in [USER_SP, "<unknown>"] {
                let start = text.len();
                text.push_str(token);
                spans.push((start, text.len()));
            }
            text.push_str(&turn.to_string());
            text.push_str(&plain);
        }
        assert!(!prompt_cuts(text.len(), &spans, 8).is_empty());
        let prompt = EncodedPrompt { text, special_spans: Some(spans) };
        let expected = tok.encode_prompt(&prompt, 1);
        assert_eq!(expected.iter().filter(|&&id| id == 257).count(), 96);
        assert_eq!(expected.iter().filter(|&&id| id == 256).count(), 9600);
        for threads in [2, 3, 8, usize::MAX] {
            assert_eq!(tok.encode_prompt(&prompt, threads), expected);
        }
        let spans = prompt.special_spans.as_ref().unwrap();
        let held = SPAN_WORKERS.try_acquire_many((MAX_SPAN_WORKERS - 2) as u32).unwrap();
        assert_eq!(prompt_cuts(prompt.text.len(), spans, 8).len(), 1);
        assert_eq!(tok.encode_prompt(&prompt, 8), expected);
        assert_eq!(SPAN_WORKERS.available_permits(), 2);
        let last = SPAN_WORKERS.try_acquire_many(2).unwrap();
        let gate = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    gate.wait();
                    assert_eq!(tok.encode_prompt(&prompt, 8), expected);
                });
            }
        });
        assert_eq!(SPAN_WORKERS.available_permits(), 0);
        drop(last);
        drop(held);
        assert_eq!(SPAN_WORKERS.available_permits(), MAX_SPAN_WORKERS);
        assert_eq!(tok.encode_prompt(&prompt, 8), expected);
    }

    #[test]
    fn span_cache_stops_growing_without_changing_ids() {
        let tok = prompt_tokenizer();
        let mut cache = Cache { limit: SPAN_CACHE_MAX, ..Cache::default() };
        let mut actual = Vec::new();
        let mut reference = Vec::new();
        for index in 0..=SPAN_CACHE_MAX {
            let piece = format!("ab{index}");
            tok.bpe_piece(piece.as_bytes(), &mut cache, &mut actual);
            tok.bpe_small(piece.as_bytes(), &mut reference);
        }
        assert_eq!(cache.map.len(), SPAN_CACHE_MAX);
        assert_eq!(actual, reference);
    }
}

/// Incremental decoder: feed ids, get text as soon as the bytes form complete UTF-8 characters.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &Tokenizer, id: u32, out: &mut String) {
        self.pending.extend_from_slice(tok.token_bytes(id));
        self.drain(out, false);
    }

    /// Flush whatever is left (an incomplete character becomes U+FFFD).
    pub fn finish(&mut self, out: &mut String) {
        self.drain(out, true);
    }

    fn drain(&mut self, out: &mut String, all: bool) {
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..good]).unwrap());
                    match e.error_len() {
                        Some(bad) => {
                            // A byte sequence that can never become valid: replace it and go on.
                            out.push('\u{FFFD}');
                            self.pending.drain(..good + bad);
                        }
                        None => {
                            // Incomplete character at the end: wait for more bytes.
                            self.pending.drain(..good);
                            if all && !self.pending.is_empty() {
                                out.push('\u{FFFD}');
                                self.pending.clear();
                            }
                            return;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_pieces_match_heap() {
        let mut vocab: HashMap<_, _> = bytes_to_unicode().into_iter().enumerate()
            .map(|(id, c)| (c.to_string(), id)).collect();
        for n in 2..=8 {
            vocab.insert("a".repeat(n), 256 + n);
        }
        for merges in [
            &[][..],
            &["a a", "aa aa", "aaaa aaaa", "aa a", "aaaa aaa"],
            // Earlier-ranked pairs at the run boundary, inside the tail, or created mid-round.
            &["a a", "aa a", "aa aa"],
            &["a a", "aa aa", "aa a", "aaaa aaa", "aaaa aaaa"],
            &["aa a", "a a", "aa aa"],
            &["aa aa", "aaaa a", "a a"],
        ] {
            let tok = Tokenizer::from_json(&serde_json::json!({
                "model": {"type": "BPE", "vocab": vocab, "merges": merges},
                "added_tokens": []
            }).to_string()).unwrap();
            for n in (47..=129).chain(255..=271).chain([4095, 4096, 4097]) {
                let mut expected = vec![0];
                tok.bpe_heap(vec![b'a' as u32; n], &mut expected);
                let mut actual = vec![0];
                tok.bpe_piece(&vec![b'a'; n], &mut Cache::default(), &mut actual);
                assert_eq!(actual, expected, "n={n}, merges={merges:?}");
            }
        }
    }
}
