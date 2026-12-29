"""libcuda through ctypes for the card kernels' tests: buffers, a module, launches of one by-value struct."""
import ctypes as C
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "zig/kernels/cuda/dsv41_card/mix.cu"
L = C.CDLL("libcuda.so.1")
U = C.c_uint64


def ck(e, what=""):
    if e:
        raise RuntimeError(f"CUDA error {e} in {what}")


def init():
    ck(L.cuInit(0))
    d, c = C.c_int(), C.c_void_p()
    ck(L.cuDeviceGet(C.byref(d), 0))
    ck(L.cuDevicePrimaryCtxRetain(C.byref(c), d))
    ck(L.cuCtxSetCurrent(c))


init()


class Buf:
    def __init__(s, n, fill=None):
        s.n = int(n)
        p = U()
        ck(L.cuMemAlloc_v2(C.byref(p), C.c_size_t(max(s.n, 16))), "alloc")
        s.p = p.value
        if fill is not None:
            ck(L.cuMemsetD8_v2(U(s.p), C.c_ubyte(fill), C.c_size_t(s.n)))

    @staticmethod
    def of(a):
        a = np.ascontiguousarray(a)
        b = Buf(a.nbytes)
        ck(L.cuMemcpyHtoD_v2(U(b.p), a.ctypes.data_as(C.c_void_p), C.c_size_t(a.nbytes)), "up")
        return b

    def get(s, shape, dtype):
        o = np.empty(shape, dtype)
        assert o.nbytes <= s.n
        ck(L.cuCtxSynchronize(), "sync")
        ck(L.cuMemcpyDtoH_v2(o.ctypes.data_as(C.c_void_p), U(s.p), C.c_size_t(o.nbytes)), "down")
        return o

    def __del__(s):
        L.cuMemFree_v2(U(s.p))


def stream():
    h = C.c_void_p()
    ck(L.cuStreamCreate(C.byref(h), 0), "stream")
    return h


def after(first, then):
    """What `then` is given from now on waits for what `first` was given so far."""
    e = C.c_void_p()
    ck(L.cuEventCreate(C.byref(e), 0), "event")
    ck(L.cuEventRecord(e, first), "record")
    ck(L.cuStreamWaitEvent(then, e, 0), "wait")
    ck(L.cuEventDestroy_v2(e), "event")


P4, P2 = U * 4, U * 2


class Hc(C.Structure):
    _fields_ = [("x", U), ("xo", U), ("g", P4), ("post", U), ("comb", U), ("fn", U), ("scale", U), ("base", U), ("pre_in", U),
                ("pre_out", U), ("nw", U), ("out", U), ("rot_s", P4), ("rot_o", P4), ("tap", U), ("part", U), ("cnt", U),
                ("tap_ld", C.c_int64), ("eps", C.c_float), ("hc_eps", C.c_float), ("rows", C.c_int32), ("np", C.c_int32),
                ("iters", C.c_int32), ("pad0", C.c_int32)]


class Norm(C.Structure):
    _fields_ = [("x", U), ("w", U), ("out", U), ("rot_s", P2), ("rot_o", P2), ("xs", C.c_int64), ("os", C.c_int64),
                ("eps", C.c_float), ("rows", C.c_int32), ("d", C.c_int32), ("pad0", C.c_int32)]


class Embed(C.Structure):
    _fields_ = [("emb", U), ("ids", U), ("h", U), ("pre", U), ("rows", C.c_int32), ("pad0", C.c_int32)]


class Collapse(C.Structure):
    _fields_ = [("h", U), ("pre", U), ("out", U), ("ld", C.c_int64), ("rows", C.c_int32), ("pad0", C.c_int32)]


class Engram(C.Structure):
    _fields_ = [("h", U), ("kv", U), ("qk", U), ("out", U), ("g", P4), ("post", U), ("comb", U), ("eps", C.c_float),
                ("rows", C.c_int32), ("np", C.c_int32), ("pad0", C.c_int32)]


class Module:
    def __init__(s, src=SRC, arch="89", work=None, edits=()):
        """mix.cu built for sm_<arch> (`edits`: (old, new) text replaced first, each found once: a broken variant)."""
        import hashlib
        text = Path(src).read_text()
        for old, new in edits:
            assert text.count(old) == 1, (old, text.count(old))
            text = text.replace(old, new)
        inc = Path(src).parent
        key = hashlib.sha1((text + (inc / "mix_abi.h").read_text() + arch).encode()).hexdigest()[:16]
        work = Path(work or "/tmp")
        out = work / f"mix_{arch}_{key}.cubin"
        if not out.exists():
            f = work / f"mix_{arch}_{key}.cu"
            f.write_text(text)
            subprocess.run(["nvcc", "-std=c++20", "-O3", "--fmad=false", "--ftz=false", f"-I{inc}", f"-arch=sm_{arch}", "-cubin",
                            "-o", str(out), str(f)], check=True)
        s.h = C.c_void_p()
        s.img = out.read_bytes()
        ck(L.cuModuleLoadData(C.byref(s.h), s.img), "load")
        s.f = {}

    def run(s, name, grid, args, stream=None):
        if name not in s.f:
            f = C.c_void_p()
            ck(L.cuModuleGetFunction(C.byref(f), s.h, f"tf_ds_card_{name}".encode()), name)
            s.f[name] = f
        a = (C.c_void_p * 1)(C.cast(C.byref(args), C.c_void_p))
        ck(L.cuLaunchKernel(s.f[name], grid, 1, 1, 256, 1, 1, 0, stream, a, None), name)


def weights(root):
    root = Path(root)
    idx = {k: (d, s, o, n) for k, d, s, o, n in json.loads((root / "rank0.json").read_text())}
    f = np.memmap(root / "rank0.bin", np.uint8, "r")

    def get(key):
        k = key if key in idx else next(k for k in idx if k.split("|")[0] == key)
        d, s, o, n = idx[k]
        return np.frombuffer(f[o:o + n].tobytes(), {"bfloat16": np.uint16, "float32": np.float32, "float16": np.float16}[d]).reshape(s)
    return get
