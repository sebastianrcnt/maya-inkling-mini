"""tests/ik2_train/ik2t.py - ctypes over build*/libik2_train_capi.so, the weight formats the engine holds (packed and
decoded here independently of the CUDA side), and the VRAM guard every GPU test goes through.

The GPU is shared with a serving engine: a test refuses to start with less than IK2T_MIN_FREE_MIB (500) free, and
the tests keep their own buffers to a few tens of MiB (the CUDA context itself takes ~256 MiB).
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
U64 = ctypes.c_ulonglong
F32 = ctypes.c_float
I32 = ctypes.c_int

T_F32, T_F16, T_BF16, T_Q8_0, T_NVFP4, T_Q8P = 0, 1, 30, 8, 40, 1008


# the GPU the tests run on, by UUID (IK2_GPU; never an index - the PCIe order is not fixed, and another card may be in
# the box): CUDA sees only it, so the library's device 0 is that card
# the model-level tests compare with float64 at FP32 tolerances under IK2_TRAIN_GEMM=simt (the reference kernel);
# the tensor-core kernel (the default) rounds a little more (about 5e-6 a GEMM): tolerances x 10 there
TOL_X = 1.0 if os.environ.get("IK2_TRAIN_GEMM", "tc") == "simt" else 10.0
GPU = os.environ.get("IK2_GPU") or os.environ.get("TEST_GPU_UUID") or "GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46"   # (gpu-test.sh: the test card)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", GPU)


def gpu_free_mib() -> int:
    out = subprocess.run(["nvidia-smi", "-i", GPU, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip().splitlines()[0])


def my_vram_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    for line in out.strip().splitlines():
        pid, mib = [x.strip() for x in line.split(",")]
        if int(pid) == os.getpid():
            return int(mib)
    return 0


def guard():
    need = int(os.environ.get("IK2T_MIN_FREE_MIB", "500"))
    free = gpu_free_mib()
    if free < need:
        raise SystemExit(f"ik2t: only {free} MiB of VRAM free (< {need}): not running")


class Lib:
    def __init__(self, path=None):
        if path is None:
            for b in ("build-train", "build"):
                p = ROOT / b / "libik2_train_capi.so"
                if p.exists():
                    path = p
                    break
        self.L = ctypes.CDLL(str(path))
        self.L.ik2t_malloc.restype = U64
        self.L.ik2t_head.restype = F32
        self.L.ik2t_qvalue_host.restype = F32
        self.L.ik2t_model_new.restype = ctypes.c_void_p
        self.L.ik2t_trainer_new.restype = ctypes.c_void_p
        for n in ("ik2t_trainer_params", "ik2t_trainer_grads", "ik2t_trainer_n", "ik2t_trainer_final_hidden"):
            getattr(self.L, n).restype = U64
            getattr(self.L, n).argtypes = [ctypes.c_void_p]
        self.L.ik2t_trainer_off.restype = ctypes.c_long
        self.L.ik2t_trainer_off.argtypes = [ctypes.c_void_p, I32, I32, I32]
        self.L.ik2t_trainer_run.restype = F32
        self.L.ik2t_trainer_run.argtypes = [ctypes.c_void_p, U64, ctypes.c_void_p, ctypes.c_void_p, I32]
        self.L.ik2t_trainer_step.argtypes = [ctypes.c_void_p] + [F32] * 6
        self.L.ik2t_trainer_zero_grad.argtypes = [ctypes.c_void_p]
        self.L.ik2t_trainer_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.L.ik2t_model_mat.argtypes = [ctypes.c_void_p, I32, ctypes.c_char_p, I32, U64, U64, I32, I32]
        self.L.ik2t_model_vec.argtypes = [ctypes.c_void_p, I32, ctypes.c_char_p, U64]
        self.L.ik2t_model_layer.argtypes = [ctypes.c_void_p, I32, I32, I32, I32, U64, U64, ctypes.c_void_p,
                                            ctypes.c_void_p, ctypes.c_void_p]
        self.L.ik2t_trainer_new.argtypes = [ctypes.c_void_p, I32, F32] + [I32] * 9
        self.L.ik2t_model_new.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self.bufs = []
        self.bytes = 0

    def __getattr__(self, n):
        return getattr(self.L, "ik2t_" + n)

    # ---- device memory
    def alloc(self, nbytes) -> int:
        p = self.L.ik2t_malloc(U64(int(nbytes)))
        self.bufs.append(p)
        self.bytes += int(nbytes)
        return p

    def put(self, a: np.ndarray) -> int:
        a = np.ascontiguousarray(a)
        p = self.alloc(a.nbytes)
        self.L.ik2t_h2d(U64(p), a.ctypes.data_as(ctypes.c_void_p), U64(a.nbytes))
        return p

    def set(self, p: int, a: np.ndarray):
        a = np.ascontiguousarray(a)
        self.L.ik2t_h2d(U64(p), a.ctypes.data_as(ctypes.c_void_p), U64(a.nbytes))

    def get(self, p: int, shape, dtype=np.float32) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        self.L.ik2t_d2h(out.ctypes.data_as(ctypes.c_void_p), U64(p), U64(out.nbytes))
        return out

    def zeros(self, shape, dtype=np.float32) -> int:
        return self.alloc(int(np.prod(shape)) * np.dtype(dtype).itemsize)

    def free_all(self):
        self.L.ik2t_sync()
        for p in self.bufs:
            self.L.ik2t_free(U64(p))
        self.bufs, self.bytes = [], 0


# ---- the weight formats (numpy, independent of the CUDA decoders)
KV_NVFP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float64)


def ue4m3(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.int64)
    e, m = (b >> 3) & 15, b & 7
    norm = np.ldexp(1.0 + m / 8.0, (e - 8).astype(np.int64))
    sub = m * 2.0 ** -10
    v = np.where(e == 0, sub, norm)
    return np.where(b == 0x7F, 0.0, v)


def pack_q8_0(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """w [N][K] -> (GGUF Q8_0 blocks [N][K / 32 * 34] uint8, the values they decode to (float64))"""
    N, K = w.shape
    b = w.reshape(N, K // 32, 32)
    d = (np.abs(b).max(-1) / 127.0).astype(np.float16)
    df = d.astype(np.float64)
    q = np.where(df[..., None] > 0, np.round(b / np.where(df > 0, df, 1)[..., None]), 0).clip(-127, 127).astype(np.int8)
    raw = np.empty((N, K // 32, 34), dtype=np.uint8)
    raw[..., :2] = d.view(np.uint8).reshape(N, K // 32, 2)
    raw[..., 2:] = q.view(np.uint8)
    return raw.reshape(N, -1), (df[..., None] * q).reshape(N, K)


def pack_q8p(w: np.ndarray):
    """the engine's planar Q8_0: (int8 values [N][K], FP16 scales [N][K / 32], decoded)"""
    N, K = w.shape
    raw, dec = pack_q8_0(w)
    r = raw.reshape(N, K // 32, 34)
    d = r[..., :2].copy().view(np.float16).reshape(N, K // 32)
    q = r[..., 2:].copy().view(np.int8).reshape(N, K)
    return q, d, dec


def rand_nvfp4(rng, N: int, K: int, scale_lo=0x30, scale_hi=0x40) -> tuple[np.ndarray, np.ndarray]:
    """random NVFP4 blocks [N][K / 64 * 36] and their values: each 16 values a ue4m3 scale (bytes in [lo, hi))"""
    nb = K // 64
    raw = np.zeros((N, nb, 36), dtype=np.uint8)
    sc = rng.integers(scale_lo, scale_hi, size=(N, nb, 4)).astype(np.uint8)
    codes = rng.integers(0, 16, size=(N, nb, 4, 16)).astype(np.uint8)
    raw[..., :4] = sc
    for sb in range(4):
        lo, hi = codes[:, :, sb, :8], codes[:, :, sb, 8:]
        raw[..., 4 + sb * 8:4 + sb * 8 + 8] = lo | (hi << 4)
    val = KV_NVFP4[codes] * ue4m3(sc)[..., None]
    return raw.reshape(N, -1), val.reshape(N, K)


def pack_f16(w):
    h = w.astype(np.float16)
    return h, h.astype(np.float64)


def pack_bf16(w):
    u = np.ascontiguousarray(w.astype(np.float32)).view(np.uint32)
    b = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return b, (b.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


class DevMat:
    """a matrix on the device in one of the formats: .type .p .d .N .K, and .val (its float64 values)"""

    def __init__(self, lib: Lib, rng, N: int, K: int, fmt: str, std=1.0, nv_scale=(0x10, 0x20)):
        self.N, self.K, self.d = N, K, 0
        w = rng.standard_normal((N, K)) * std
        if fmt == "f32":
            self.type, a = T_F32, w.astype(np.float32)
            self.val = a.astype(np.float64)
        elif fmt == "f16":
            self.type, (a, self.val) = T_F16, pack_f16(w)
        elif fmt == "bf16":
            self.type, (a, self.val) = T_BF16, pack_bf16(w)
        elif fmt == "q8_0":
            self.type, (a, self.val) = T_Q8_0, pack_q8_0(w)
        elif fmt == "q8p":
            self.type = T_Q8P
            a, d, self.val = pack_q8p(w)
            self.d = lib.put(d)
        elif fmt == "nvfp4":
            self.type = T_NVFP4
            # (std is not used: the values follow from the ue4m3 bytes in [nv_scale) and the codes)
            a, self.val = rand_nvfp4(rng, N, K, *nv_scale)
        else:
            raise ValueError(fmt)
        self.host = a
        self.p = lib.put(a)
