"""dsgx10 vision encoder: DeepSeek-V4.1 1017's ViT + aligner as a small side process.

It turns images into the LLM's embedding rows for an image span, using the checkpoint's own
reference code (inference/vision.py, inference/image_processor.py, mounted read-only), so the
preprocessing, the 2D RoPE, the 3x3 aligner and the span layout are the publisher's:

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

Every row of the span is returned (bf16, 5120 wide): the delimiters are the learned image_start /
image_newline / image_end vectors, the IMAGE slots the aligner rows in reading order. The engine puts
them in place of the token embeddings at the span's positions (prefill only).

Protocol (TCP, 127.0.0.1 only): request  = u32 len, JSON {"images": [record, ...], "max_rows": N}
                                reply    = u32 len, JSON {"ok", "error", "images": [{rows, hash, ...}]},
                                           u64 len, the rows of every image, bf16, in order.
A record is what encoding.py's image blocks give: {"url": data-URL | http(s) URL} or {"data": b64}.
"max_rows" (optional) lowers --max-rows for one request: the cap on the rows of all its images together.
Over it the reply is {"ok": false, "code": "too_many_rows", "error"} and encoding stops at that image.
"""

import argparse
import gc
import hashlib
import io
import json
import os
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image, ImageOps

from jpeg_recovery import recover_truncated_jpeg

Image.MAX_IMAGE_PIXELS = 40_000_000  # PIL refuses images over twice this (decompression bombs)

p = argparse.ArgumentParser()
p.add_argument("--model", default="/model")
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, default=18950)
p.add_argument("--max-images", type=int, default=100)
# The rows (image tokens) of all the images of one request together. Memory follows rows, not the number
# of images: each row is 10 KiB here, again in the front-end and again in the engine. dsfront sends its
# own cap (--max-image-rows, the same default) with each request; the lower of the two applies.
p.add_argument("--max-rows", type=int, default=40000)
p.add_argument("--max-bytes", type=int, default=32 << 20)  # per fetched image
p.add_argument("--max-video-bytes", type=int, default=128 << 20)
p.add_argument("--video-timeout-s", type=float, default=60)
p.add_argument("--idle-unload-s", type=float, default=0)   # 0: keep the weights resident
p.add_argument("--cache-mb", type=int, default=1024)      # span rows kept per image hash; 0: off
p.add_argument(
    "--adaptive-tokens",
    action="store_true",
    default=os.environ.get("VISION_ADAPTIVE_TOKENS", "0") == "1",
    help="lower per-image vision_max_n_token to fit the request's max_rows cap",
)
a = p.parse_args()

sys.path.insert(0, os.path.join(a.model, "inference"))
import image_processor as ip  # noqa: E402  (the checkpoint's own code)
import vision as _vision  # noqa: E402
from vision import Aligner, ViT  # noqa: E402

# The reference calls scaled_dot_product_attention on 3D strided views ([heads, n, d] after a
# transpose), which only the MATH backend takes (42 ms per layer at 3.8k patches on GB10). The same
# function on a contiguous 4D view runs the flash kernel (0.65 ms); outputs agree to bf16 rounding.
import torch.nn.functional as _F  # noqa: E402


class _FShim:
    def __getattr__(self, n):
        return getattr(_F, n)

    @staticmethod
    def scaled_dot_product_attention(q, k, v, *a, **kw):
        if q.dim() == 3:
            return _F.scaled_dot_product_attention(q.unsqueeze(0).contiguous(), k.unsqueeze(0).contiguous(),
                                                   v.unsqueeze(0).contiguous(), *a, **kw)[0]
        return _F.scaled_dot_product_attention(q, k, v, *a, **kw)


if os.environ.get("VISION_SDPA_REF", "0") != "1":
    _vision.F = _FShim()

cfg = json.load(open(os.path.join(a.model, "inference", "config.json")))
args = SimpleNamespace(**cfg)
assert args.vision_n_layers > 0

_model = None
_lock = threading.Lock()
_video_lock = threading.Lock()
_last = time.time()

# Span rows by image content: the ViT is the expensive part (~0.3-1.2 s per image) and the prompt
# cache never covers it, so an image encoded once is served from here when it comes back - a
# transcript re-sent every turn would otherwise re-encode the same figures again and again. Keyed
# on the same sha256 the reply carries as "hash", ordered by use, evicted oldest-first.
_cache = OrderedDict()
_cache_bytes = 0
_MIN_IMAGE_TOKENS = 4  # 1x1 aligner grid: 1 * (1 + 1) + 2


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def _drop_page_cache(path):
    """Advise the kernel to drop read-once safetensors shard pages from unified-memory page cache."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            fadvise(fd, 0, 0, dontneed)
        finally:
            os.close(fd)
    except OSError:
        pass


def _open_shard(safe_open_fn, shard_path):
    """Open a safetensors shard with `backend="pread"` when supported to avoid file-backed mmap.

    On GB10 64 KiB-page hosts running newer PyTorch/CUDA forward-compat, copying directly from
    read-only file-backed mmap pages into CUDA can stall seconds per multi-MiB tensor.
    `safetensors >= 0.8` `backend="pread"` reads tensors into anonymous CPU memory with zero
    mmap VMAs; older safetensors without `backend=` fall back to mmap + `.clone()`.
    """
    try:
        return safe_open_fn(shard_path, framework="pt", device="cpu", backend="pread"), False
    except TypeError as e:
        if "backend" not in str(e):
            raise
        return safe_open_fn(shard_path, framework="pt", device="cpu"), True


def load():
    """ViT, aligner and the three delimiter vectors, bf16 on the GPU (the reference's dtypes).

    Streams tensors one-by-one into pre-allocated GPU parameters when the model exposes
    `state_dict()`, avoiding a duplicate ~1 GiB CPU dict on unified-memory GB10 hosts, and
    advises the kernel to drop read-once safetensors shard pages afterward.
    """
    global _model
    if _model is not None:
        return _model
    from safetensors import safe_open

    t0 = time.time()
    with open(os.path.join(a.model, "model.safetensors.index.json")) as idxf:
        idx = json.load(idxf)["weight_map"]
    want = [k for k in idx if k.startswith(("vision.", "aligner.", "image_"))]
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")  # as generate.py: the RoPE tables (get_vision_cos_sin) are made on it
    vit, aligner = ViT(args), Aligner(args)
    delim_keys = ("image_start", "image_newline", "image_end")
    stream_copy = hasattr(vit, "state_dict") and hasattr(aligner, "state_dict")
    targets = None
    if stream_copy:
        targets = {f"vision.{k}": v for k, v in vit.state_dict().items()}
        targets.update({f"aligner.{k}": v for k, v in aligner.state_dict().items()})
        expected = set(targets) | set(delim_keys)
        found = set(want)
        missing = sorted(expected - found)
        unexpected = sorted(found - expected)
        if missing or unexpected:
            raise RuntimeError(f"vision checkpoint keys mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    sd = {} if not stream_copy else None
    delim = {}
    loaded = 0
    for f in sorted({idx[k] for k in want}):
        shard_path = os.path.join(a.model, f)
        shard_ctx, needs_clone = _open_shard(safe_open, shard_path)
        with shard_ctx as h:
            shard_keys = [k for k in want if idx[k] == f]
            if hasattr(h, "offset_keys"):
                wanted = set(shard_keys)
                ordered = [k for k in h.offset_keys() if k in wanted]
                if len(ordered) == len(shard_keys):
                    shard_keys = ordered
            for k in shard_keys:
                with torch.device("cpu"):
                    t = h.get_tensor(k)
                    if needs_clone and hasattr(t, "clone"):
                        t = t.clone()
                if stream_copy:
                    if k in targets:
                        dst = targets[k]
                        if tuple(t.shape) != tuple(dst.shape):
                            raise RuntimeError(f"vision tensor {k} shape mismatch: {tuple(t.shape)} vs {tuple(dst.shape)}")
                        with torch.no_grad():
                            dst.copy_(t, non_blocking=False)
                    else:
                        delim[k] = t.to("cuda", torch.bfloat16)
                    del t
                else:
                    sd[k] = t
                loaded += 1
        _drop_page_cache(shard_path)
    if not stream_copy:
        vit.load_state_dict({k[len("vision."):]: v for k, v in sd.items() if k.startswith("vision.")}, strict=True)
        aligner.load_state_dict({k[len("aligner."):]: v for k, v in sd.items() if k.startswith("aligner.")}, strict=True)
        delim = {k: sd[k].to("cuda", torch.bfloat16) for k in delim_keys}
        del sd
    vit.eval(), aligner.eval()
    _model = (vit, aligner, delim)
    log(f"loaded {loaded} tensors in {time.time() - t0:.1f} s; cuda allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    return _model


class MediaError(ValueError):
    """A request's image or video cannot be taken; the message is ours and goes to the client as it is."""


def _public(host, kind="image"):
    """Only public addresses are fetched (no loopback, private, link-local or reserved: no SSRF into the
    cluster); VISION_ALLOW_PRIVATE=1 lifts it for tests. `kind` names the input in the message."""
    import ipaddress

    if os.environ.get("VISION_ALLOW_PRIVATE", "0") == "1":
        return
    for fam, _, _, _, sa in socket.getaddrinfo(host, None):
        ip = ipaddress.ip_address(sa[0])
        if not ip.is_global or ip.is_multicast:
            raise MediaError("%s URL host %s is not a public address" % (kind, host))


def fetch(record, max_bytes=None, kind="image"):
    """Image (or, for kind "video", clip) bytes from a record (image_processor.load_image_bytes, with a
    size cap for URLs). The messages name the input by `kind`."""
    limit = a.max_bytes if max_bytes is None else max_bytes
    url = record.get("url")
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        from urllib.parse import urlsplit
        from urllib.request import HTTPRedirectHandler, Request, build_opener

        class Redir(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, hdrs, newurl):
                _public(urlsplit(newurl).hostname or "", kind)
                return super().redirect_request(req, fp, code, msg, hdrs, newurl)

        _public(urlsplit(url).hostname or "", kind)
        with build_opener(Redir).open(Request(url, headers={"User-Agent": "dsgx10-vision/1"}), timeout=20) as r:
            b = r.read(limit + 1)
        if len(b) > limit:
            raise MediaError("%s larger than %d bytes" % (kind, limit))
        return b
    if isinstance(url, str) and url and not url.startswith("data:"):
        raise MediaError("%s url must be a data: URL or http(s)" % kind)  # no local paths over the API
    src = record.get("source")
    if isinstance(src, dict) and src.get("url") and not src.get("data"):
        return fetch({"url": src["url"]}, limit, kind)
    raw = ip.load_image_bytes(record)
    if len(raw) > limit:
        raise MediaError("%s larger than %d bytes" % (kind, limit))
    return raw


def fetch_video(record):
    """A clip's bytes. Our own refusals (MediaError) go to the client as they are; anything a library
    raises while fetching or unpacking (urllib's "<urlopen error [Errno -2] ...>", base64's "Incorrect
    padding", a socket timeout) is logged and replaced by plain words."""
    from urllib.error import HTTPError

    try:
        return fetch(record, a.max_video_bytes, "video")
    except MediaError:
        raise
    except HTTPError as e:
        raise MediaError("could not fetch the video: the server answered HTTP %d" % e.code) from e
    except Exception as e:  # noqa: BLE001
        log("video fetch failed:", repr(e))
        url = record.get("url") or (record.get("source") or {}).get("url") if isinstance(record, dict) else None
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            raise MediaError("could not fetch the video from its URL") from e
        raise MediaError("the video data is not valid base64") from e


def decode_videos(req):
    videos = req.get("videos")
    budget = req.get("frame_budget", a.max_images)
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise MediaError("invalid video frame budget")
    budget = min(budget, a.max_images)
    if not isinstance(videos, list) or not 1 <= len(videos) <= budget:
        raise MediaError("not enough frame budget for the videos")
    results = []
    with _video_lock:
        for record in videos:
            count = record.get("max_frames", 32)
            if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= a.max_images:
                raise MediaError("max_frames must be an integer between 1 and %d" % a.max_images)
            count = min(count, budget // len(videos))
            raw = fetch_video(record)
            with tempfile.TemporaryDirectory(prefix="vision-video-") as tmp:
                clip = Path(tmp) / "clip"
                clip.write_bytes(raw)
                try:
                    result = subprocess.run(
                        [sys.executable, str(Path(__file__).with_name("video_frames.py")), str(clip), "--max-frames", str(count)],
                        capture_output=True, timeout=a.video_timeout_s, check=False,
                    )
                except subprocess.TimeoutExpired as e:
                    raise MediaError("video decoding timed out") from e
            # The decoder answers in plain words (video_frames.VideoError). Whatever else comes out of the
            # subprocess (a crash, no JSON, a library's error text on stderr) is logged here and the
            # client is told the clip is not a readable video.
            if result.stderr.strip():
                log("video decoder stderr:", result.stderr[-400:].decode(errors="replace").strip())
            try:
                decoded = json.loads(result.stdout)
            except (ValueError, UnicodeError):
                decoded = None
            if not isinstance(decoded, dict) or result.returncode or not decoded.get("ok"):
                said = decoded.get("error") if isinstance(decoded, dict) else None
                if not isinstance(said, str) or not said or result.returncode not in (0, 1):
                    log("video decoder failed: exit %s, %d B of output" % (result.returncode, len(result.stdout)))
                    said = "not a readable video"
                raise MediaError(said)
            if not isinstance(decoded.get("duration"), (int, float)) or not isinstance(decoded.get("frames"), list):
                raise MediaError("not a readable video")
            results.append({"duration": decoded["duration"], "frames": decoded["frames"]})
            log(f"video {len(raw)} B, {decoded['duration']:.3f} s -> {len(decoded['frames'])} timestamped frames")
    return results


def _normalize_exif(raw: bytes) -> bytes:
    """Apply EXIF orientation (tag 274 != 1) before ip.load_image plans the vision grid.
    Images without a non-identity EXIF orientation pass through unchanged (zero copy).
    """
    try:
        with Image.open(io.BytesIO(raw)) as img:
            orient = img.getexif().get(274)
            if orient in (None, 1):
                return raw
            oriented = ImageOps.exif_transpose(img)
            if oriented.mode != "RGB":
                oriented = oriented.convert("RGB")
            buf = io.BytesIO()
            oriented.save(buf, format="PNG", compress_level=1)
            return buf.getvalue()
    except Exception:
        return raw


@torch.inference_mode()
def measure(raw: bytes, max_n_token=None):
    """One image read and cut into ViT patches, and the layout of its span (the reference's load_image
    and image_token_types): CPU work. `types.numel()` is the rows the image will take, known here,
    before the ViT has run on it."""
    raw = _normalize_exif(raw)
    proc_args = args
    if max_n_token is not None and max_n_token < getattr(args, "vision_max_n_token", max_n_token + 1):
        proc_args = SimpleNamespace(**{**vars(args), "vision_max_n_token": max_n_token})
    with torch.device("cuda"):  # the same default device as `encode`, as before the two were split
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = ip.load_image({"data": raw}, proc_args)
        types = ip.image_token_types(n_llm_h, n_llm_w)
    return patches, types, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


@torch.inference_mode()
def encode(patches, types, grid):
    """A measured image's span rows [n, 5120] bf16 and its grid (the reference's encode_image +
    merge_image_embeddings, for one span)."""
    vit, aligner, delim = load()
    with torch.device("cuda"):  # set_default_device is per thread; the RoPE tables are made here
        return _encode(patches, types, grid, vit, aligner, delim)


def _encode(patches, types, grid, vit, aligner, delim):
    n_vit_h, n_vit_w, n_llm_h, n_llm_w = grid
    feats = aligner(vit(patches.to("cuda"), n_vit_h, n_vit_w), n_vit_h, n_vit_w)  # [n_llm_h * n_llm_w, 5120]
    assert feats.shape[0] == n_llm_h * n_llm_w, (feats.shape, n_llm_h, n_llm_w)
    t = types.to("cuda")
    span = torch.empty((t.numel(), feats.shape[1]), dtype=torch.bfloat16, device="cuda")
    span[t == ip.IMAGE_START] = delim["image_start"]
    span[t == ip.IMAGE_END] = delim["image_end"]
    span[t == ip.IMAGE_NEW_LINE] = delim["image_newline"]
    span[t == ip.IMAGE] = feats.to(torch.bfloat16)
    return span, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


class TooManyRows(ValueError):
    """The images of one request take more rows than the cap (the reply's code: too_many_rows)."""


def _is_encoder_error(exc: Exception) -> bool:
    """Server/GPU runtime failures (CUDA OOM, AcceleratorError, etc.) that are not the client's fault."""
    accel_err = getattr(torch, "AcceleratorError", None)
    if isinstance(accel_err, type) and issubclass(accel_err, BaseException) and isinstance(exc, accel_err):
        return True
    cuda_oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if isinstance(cuda_oom, type) and issubclass(cuda_oom, BaseException) and isinstance(exc, cuda_oom):
        return True
    msg = str(exc).lower()
    return (
        "cuda error" in msg
        or "cuda out of memory" in msg
        or "cudaerrormemoryallocation" in msg
        or ("out of memory" in msg and any(k in msg for k in ("cuda", "gpu", "nccl", "cublas", "cudnn")))
    )


def row_limit(req):
    """The cap on a request's rows in total: --max-rows, or the request's own max_rows when lower."""
    limit = a.max_rows
    asked = req.get("max_rows")
    if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0:
        limit = min(limit, asked)
    return limit


def _mem_avail_mib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 999999


def adaptive_token_cap(limit, count):
    """Per-image token cap under --adaptive-tokens, ensuring at least a 1x1 aligner grid fits."""
    cap = min(args.vision_max_n_token, limit // count)
    if cap < _MIN_IMAGE_TOKENS:
        raise TooManyRows(
            "at most %d image tokens per request; %d images need at least %d (%d per image)"
            % (limit, count, count * _MIN_IMAGE_TOKENS, _MIN_IMAGE_TOKENS)
        )
    return cap


def _image_hash_u64(digest: bytes, grid) -> int:
    """Content hash returned to the engine. Under --adaptive-tokens, bind it to the produced grid so
    same-grid requests still share KV prefix cache while resized grids never collide."""
    if not a.adaptive_tokens:
        return int.from_bytes(digest[:8], "little")
    return int.from_bytes(hashlib.sha256(digest + struct.pack("<4I", *grid)).digest()[:8], "little")


def measure_with_recovery(raw: bytes, max_n_token=None):
    """Keep the original bytes as the cache key and retry only the failed image."""
    try:
        return measure(raw, max_n_token=max_n_token) if max_n_token is not None else measure(raw)
    except OSError as exc:
        if not str(exc).startswith("image file is truncated"):
            raise
        if os.getenv("VISION_RECOVER_TRUNCATED_JPEG", "1") != "1":
            raise
        png = recover_truncated_jpeg(raw)
        if png is None:
            raise
        return measure(png, max_n_token=max_n_token) if max_n_token is not None else measure(png)


def handle(req):
    recs = req.get("images") or []
    if not recs or len(recs) > a.max_images:
        raise ValueError("between 1 and %d images per request" % a.max_images)
    limit, total = row_limit(req), 0
    adaptive_cap = adaptive_token_cap(limit, len(recs)) if a.adaptive_tokens else None
    cap_tag = f", cap={adaptive_cap}" if adaptive_cap is not None and adaptive_cap < getattr(args, "vision_max_n_token", adaptive_cap + 1) else ""
    global _cache_bytes
    out, blobs = [], []
    encoded = False
    with _lock:
        try:
            for k, r in enumerate(recs, 1):
                raw = fetch(r)
                digest = hashlib.sha256(raw).digest()
                key = (digest, adaptive_cap) if adaptive_cap is not None else digest
                hit = _cache.get(key)
                if hit is not None:  # the rows of an image already sent: no ViT, no rows copied again
                    total += hit["rows"]
                    if total > limit:
                        raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                          % (limit, k, len(recs), total))
                    _cache.move_to_end(key)
                    blobs.append(hit["blob"])
                    out.append({"rows": hit["rows"], "hash": hit["hash"], "grid": hit["grid"], "ms": 0.0,
                                "bytes": len(raw), "cached": True})
                    log(f"image {len(raw)} B -> {hit['grid'][2]}x{hit['grid'][3]} tokens ({hit['rows']} rows{cap_tag}) cached "
                        f"[{len(_cache)} images, {_cache_bytes / 2**20:.0f} MiB]")
                    continue
                t0 = time.time()
                patches, types, grid = measure_with_recovery(raw, max_n_token=adaptive_cap)
                total += types.numel()
                if total > limit:  # stop here, before the ViT runs on this image: it and the rest are never encoded
                    raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                      % (limit, k, len(recs), total))
                encoded = True
                span, g = encode(patches, types, grid)
                assert span.shape[0] == types.numel(), (span.shape, types.numel())
                torch.cuda.synchronize()
                ms = 1e3 * (time.time() - t0)
                rows = span.shape[0]
                blob = span.view(torch.int16).cpu().numpy().tobytes()
                del patches, types, span
                hash_u64 = _image_hash_u64(digest, g)
                blobs.append(blob)
                out.append({"rows": rows, "hash": hash_u64, "grid": g, "ms": round(ms, 1),
                            "bytes": len(raw)})
                log(f"image {len(raw)} B -> {g[2]}x{g[3]} tokens ({rows} rows{cap_tag}) in {ms:.0f} ms")
                if a.cache_mb > 0 and key not in _cache and len(blob) <= (a.cache_mb << 20):
                    if _mem_avail_mib() < 4096:
                        _cache.clear()
                        _cache_bytes = 0
                    else:
                        _cache[key] = {"rows": rows, "hash": hash_u64, "grid": g,
                                       "blob": blob}
                        _cache_bytes += len(blob)
                        while _cache_bytes > (a.cache_mb << 20) and _cache:
                            _, evicted = _cache.popitem(last=False)
                            _cache_bytes -= len(evicted["blob"])
        finally:
            if encoded:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    return out, b"".join(blobs)


def recv_exact(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(min(1 << 20, n - len(b)))
        if not c:
            raise ConnectionError("closed")
        b += c
    return bytes(b)


class H(socketserver.BaseRequestHandler):
    def handle(self):
        global _last
        s = self.request
        while True:
            try:
                (n,) = struct.unpack("<I", recv_exact(s, 4))
            except ConnectionError:
                return
            if n > (256 << 20):
                return
            try:
                req = json.loads(recv_exact(s, n))
                if req == {"ping": True}:
                    # Lightweight readiness check: never takes _lock or resets idle-unload clock.
                    pong = b'{"ok":true}'
                    s.sendall(struct.pack("<I", len(pong)) + pong + struct.pack("<Q", 0))
                    continue
                if "videos" in req:
                    try:
                        hdr, data = {"ok": True, "videos": decode_videos(req)}, b""
                    except MediaError:
                        raise
                    except Exception as e:  # noqa: BLE001  (not one of our refusals: its text stays in the log)
                        log("video error:", repr(e))
                        raise MediaError("the video could not be processed") from e
                else:
                    imgs, data = handle(req)
                    hdr = {"ok": True, "images": imgs}
            except Exception as e:  # noqa: BLE001  (client errors -> 400; CUDA/GPU runtime errors -> 503)
                log("error:", repr(e))
                hdr, data = {"ok": False, "error": str(e)[:500]}, b""
                if isinstance(e, TooManyRows):
                    hdr["code"] = "too_many_rows"
                elif _is_encoder_error(e):
                    hdr["code"] = "encoder_error"
            _last = time.time()
            j = json.dumps(hdr).encode()
            s.sendall(struct.pack("<I", len(j)) + j + struct.pack("<Q", len(data)) + data)


def warm():
    """One small image through measure and encode before the first request is served, so that it does
    not pay for what only happens once in a process: the weights read and put on the GPU (`load`), the
    CUDA context, the libraries' first calls. Nothing of it is kept: not in the cache, not on the GPU.
    64 x 64 is scaled up to the smallest grid an image gets (vision_min_pixels), the one of any small
    picture. A failure is logged and the encoder serves anyway: a request would fail the same way and
    say so to its client."""
    t0 = time.time()
    try:
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (127, 127, 127)).save(buf, "PNG")
        with _lock:
            try:
                patches, types, grid = measure(buf.getvalue())
                span, g = encode(patches, types, grid)
                rows = len(span.view(torch.int16).cpu().numpy().tobytes()) // (2 * span.shape[1])
                del patches, types, span
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        log(f"warm-up: {g[2]}x{g[3]} tokens ({rows} rows) in {time.time() - t0:.1f} s")
    except Exception as e:  # noqa: BLE001
        log("warm-up failed (the first image will say why):", repr(e))


class S(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64  # connections made during the warm-up wait here; past it they retry seconds apart


def unloader():
    global _model, _cache_bytes
    while a.idle_unload_s > 0:
        time.sleep(30)
        with _lock:
            if _model is not None and time.time() - _last > a.idle_unload_s:
                _model = None
                _cache.clear()
                _cache_bytes = 0
                gc.collect()
                torch.cuda.empty_cache()
                log("idle: weights unloaded")


if __name__ == "__main__":
    if os.environ.get("VISION_PRELOAD", "0") == "1":
        load()
    # The port listens before the warm-up and is served after it: a connection made meanwhile waits in the
    # listen queue and is answered when the warm-up has ended (a front-end that kept running through an
    # encoder restart gets its rows late, not a refusal).
    srv = S((a.host, a.port), H)
    if os.environ.get("VISION_WARMUP", "1") != "0":
        warm()
    _last = time.time()
    threading.Thread(target=unloader, daemon=True).start()
    log(f"listening on {a.host}:{a.port}; image cache {a.cache_mb} MiB" if a.cache_mb > 0
        else f"listening on {a.host}:{a.port}; image cache off")
    srv.serve_forever()
