"""Offline unit tests for 4x vision_encoder.py hardening ported from 2x:
- safetensors backend="pread" + ascending offset_keys() + fallback .clone()
- streaming GPU parameter copy (no duplicate CPU dict) + posix_fadvise(DONTNEED)
- --adaptive-tokens per-image cap + grid-bound content hash
- lightweight {"ping": True} readiness frame (no lock / no idle clock reset)
"""
import importlib.util
import json
import os
import socket
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
ENCODER = os.path.join(HERE, "vision_encoder.py")


class FakeTensor:
    def __init__(self, shape, name="", device="cpu"):
        self.shape = tuple(shape)
        self.name = name
        self.device = device
        self.copied_from = []
        self.cloned = False

    def clone(self):
        t = FakeTensor(self.shape, self.name, self.device)
        t.cloned = True
        return t

    def copy_(self, src, non_blocking=False):
        self.copied_from.append((src.name, src.cloned, non_blocking))
        return self

    def to(self, *args):
        return FakeTensor(self.shape, self.name, "cuda")


def load_mod(extra_argv=()):
    tmp = tempfile.TemporaryDirectory()
    os.makedirs(os.path.join(tmp.name, "inference"))
    with open(os.path.join(tmp.name, "inference", "config.json"), "w") as f:
        json.dump({"vision_n_layers": 1, "vision_max_n_token": 1000}, f)
    with open(os.path.join(tmp.name, "model.safetensors.index.json"), "w") as f:
        json.dump({
            "weight_map": {
                "vision.w": "s1.safetensors",
                "aligner.w": "s1.safetensors",
                "image_start": "s1.safetensors",
                "image_newline": "s1.safetensors",
                "image_end": "s1.safetensors",
            }
        }, f)

    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"
    torch.int16 = "i16"
    torch.inference_mode = lambda: (lambda fn: fn)
    devices = []

    class _Dev:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            devices.append(self.d)
            return self

        def __exit__(self, *a):
            return False

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    torch.device = _Dev
    torch.no_grad = _NoGrad
    torch.set_default_dtype = lambda *a: None
    torch.set_default_device = lambda *a: None
    torch.cuda = types.SimpleNamespace(
        memory_allocated=lambda: 0,
        is_available=lambda: True,
        empty_cache=lambda: None,
        synchronize=lambda: None,
    )
    torch.nn = types.ModuleType("torch.nn")
    torch.nn.functional = types.ModuleType("torch.nn.functional")
    torch.nn.functional.scaled_dot_product_attention = None

    vision = types.ModuleType("vision")
    vision.F = None

    class _Mod:
        def __init__(self, args):
            self._sd = {"w": FakeTensor((4, 4), "dst", "cuda")}

        def state_dict(self):
            return self._sd

        def eval(self):
            pass

    vision.ViT = _Mod
    vision.Aligner = _Mod
    ip = types.ModuleType("image_processor")
    ip.IMAGE_START, ip.IMAGE, ip.IMAGE_NEW_LINE, ip.IMAGE_END = 1, 2, 3, 4

    spec = importlib.util.spec_from_file_location("ve_hardening", ENCODER)
    mod = importlib.util.module_from_spec(spec)
    argv = ["vision_encoder.py", "--model", tmp.name, *extra_argv]
    with patch.dict(sys.modules, {
        "torch": torch,
        "torch.nn": torch.nn,
        "torch.nn.functional": torch.nn.functional,
        "vision": vision,
        "image_processor": ip,
    }), patch.object(sys, "argv", argv), patch.object(sys, "path", [HERE] + sys.path):
        spec.loader.exec_module(mod)
    return mod, tmp, devices


class VisionHardeningTests(unittest.TestCase):
    def test_streaming_load_uses_pread_offset_keys_and_fadvise(self):
        mod, tmp, devices = load_mod()
        self.addCleanup(tmp.cleanup)
        order = []
        opened = []
        dropped = []

        class FakeHandle:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def offset_keys(self):
                return ["image_end", "aligner.w", "vision.w", "image_start", "image_newline"]

            def get_tensor(self, k):
                order.append(k)
                return FakeTensor((4, 4), k, "cpu")

        def fake_safe_open(path, framework=None, device=None, backend=None):
            opened.append((path, backend))
            return FakeHandle()

        st = types.ModuleType("safetensors")
        st.safe_open = fake_safe_open
        with patch.dict(sys.modules, {"safetensors": st}), \
             patch.object(mod, "_drop_page_cache", side_effect=dropped.append):
            vit, aligner, delim = mod.load()

        self.assertEqual(opened[0][1], "pread")
        self.assertEqual(order, ["image_end", "aligner.w", "vision.w", "image_start", "image_newline"])
        self.assertEqual(len(dropped), 1)
        self.assertEqual(vit.state_dict()["w"].copied_from, [("vision.w", False, False)])
        self.assertEqual(aligner.state_dict()["w"].copied_from, [("aligner.w", False, False)])
        self.assertEqual(set(delim.keys()), {"image_start", "image_newline", "image_end"})
        self.assertIn("cpu", devices)

    def test_fallback_without_pread_clones_tensors(self):
        mod, tmp, _ = load_mod()
        self.addCleanup(tmp.cleanup)

        class FakeHandle:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def get_tensor(self, k):
                return FakeTensor((4, 4), k, "cpu")

        def old_safe_open(path, framework=None, device=None):
            return FakeHandle()

        st = types.ModuleType("safetensors")
        st.safe_open = old_safe_open
        with patch.dict(sys.modules, {"safetensors": st}), patch.object(mod, "_drop_page_cache"):
            vit, _, _ = mod.load()
        self.assertEqual(vit.state_dict()["w"].copied_from, [("vision.w", True, False)])

    def test_adaptive_tokens_cap_and_grid_bound_hash(self):
        mod, tmp, _ = load_mod(["--adaptive-tokens"])
        self.addCleanup(tmp.cleanup)
        self.assertEqual(mod.adaptive_token_cap(4000, 10), 400)
        self.assertEqual(mod.adaptive_token_cap(40000, 2), 1000)
        with self.assertRaises(mod.TooManyRows):
            mod.adaptive_token_cap(10, 4)
        digest = b"\x01" * 32
        h1 = mod._image_hash_u64(digest, (30, 30, 10, 10))
        h2 = mod._image_hash_u64(digest, (18, 18, 6, 6))
        self.assertNotEqual(h1, h2)

    def test_ping_frame_does_not_take_lock(self):
        mod, tmp, _ = load_mod()
        self.addCleanup(tmp.cleanup)
        c1, c2 = socket.socketpair()
        self.addCleanup(c1.close)
        self.addCleanup(c2.close)
        payload = b'{"ping":true}'
        c1.sendall(struct.pack("<I", len(payload)) + payload)
        c1.shutdown(socket.SHUT_WR)
        with mod._lock:
            h = mod.H.__new__(mod.H)
            h.request = c2
            h.handle()
        raw = c1.recv(4096)
        (n,) = struct.unpack("<I", raw[:4])
        hdr = json.loads(raw[4:4 + n])
        self.assertEqual(hdr, {"ok": True})

    def test_cuda_oom_tagged_as_encoder_error(self):
        mod, tmp, _ = load_mod()
        self.addCleanup(tmp.cleanup)
        c1, c2 = socket.socketpair()
        self.addCleanup(c1.close)
        self.addCleanup(c2.close)
        payload = json.dumps({"images": [{"data": "AAAA"}]}).encode()
        c1.sendall(struct.pack("<I", len(payload)) + payload)
        c1.shutdown(socket.SHUT_WR)
        oom = RuntimeError("CUDA error: out of memory\nSearch for `cudaErrorMemoryAllocation'")
        with patch.object(mod, "handle", side_effect=oom):
            h = mod.H.__new__(mod.H)
            h.request = c2
            h.handle()
        raw = c1.recv(4096)
        (n,) = struct.unpack("<I", raw[:4])
        hdr = json.loads(raw[4:4 + n])
        self.assertEqual(hdr["ok"], False)
        self.assertEqual(hdr.get("code"), "encoder_error")
        self.assertIn("CUDA error: out of memory", hdr["error"])

    def test_non_cuda_error_keeps_default_client_classification(self):
        mod, tmp, _ = load_mod()
        self.addCleanup(tmp.cleanup)
        c1, c2 = socket.socketpair()
        self.addCleanup(c1.close)
        self.addCleanup(c2.close)
        payload = json.dumps({"images": [{"data": "AAAA"}]}).encode()
        c1.sendall(struct.pack("<I", len(payload)) + payload)
        c1.shutdown(socket.SHUT_WR)
        with patch.object(mod, "handle", side_effect=OSError("cannot identify image file")):
            h = mod.H.__new__(mod.H)
            h.request = c2
            h.handle()
        raw = c1.recv(4096)
        (n,) = struct.unpack("<I", raw[:4])
        hdr = json.loads(raw[4:4 + n])
        self.assertEqual(hdr, {"ok": False, "error": "cannot identify image file"})


if __name__ == "__main__":
    unittest.main()
