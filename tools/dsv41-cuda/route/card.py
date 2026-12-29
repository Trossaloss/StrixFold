"""Shared by the route tests: a small libcuda runtime, route.h's structs and launches, the real weights, a result log.
Paths: ROUTE_OUT (build.sh's output directory) and ROUTE_WEIGHTS (rank0.bin / rank0.json) from the environment."""
import ctypes as C
import json
import os
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent.parent / "dsv41-hip" / "tri"))
import refs  # noqa: E402  (the project's float64 references)

PORT = HERE.parents[4] / "out/egpu-port-20261229"  # beside this worktree
OUT = Path(os.environ.get("ROUTE_OUT", PORT / "work/route"))
WEIGHTS = Path(os.environ.get("ROUTE_WEIGHTS", PORT / "weights"))
D, NE, KC = 5120, 384, 20
ROWS = (1, 2, 3, 4, 6, 8, 16)
U32 = 2.0 ** -24

_l = C.CDLL("libcuda.so.1")


def ok(e, what=""):
    if e:
        raise RuntimeError(f"CUDA error {e} in {what}")


ok(_l.cuInit(0))
_dev, _ctx = C.c_int(), C.c_void_p()
ok(_l.cuDeviceGet(C.byref(_dev), 0))
ok(_l.cuDevicePrimaryCtxSetFlags_v2(_dev, 4), "flags")  # blocking sync: leave the CPU alone
ok(_l.cuDevicePrimaryCtxRetain(C.byref(_ctx), _dev))
ok(_l.cuCtxSetCurrent(_ctx))


def sync():
    ok(_l.cuCtxSynchronize(), "sync")


class Buf:
    def __init__(self, n, fill=None):
        self.nbytes = int(max(n, 16))
        p = C.c_uint64()
        ok(_l.cuMemAlloc_v2(C.byref(p), C.c_size_t(self.nbytes)), "alloc")
        self.ptr = p.value
        if fill is not None:
            ok(_l.cuMemsetD8_v2(C.c_uint64(self.ptr), C.c_ubyte(fill), C.c_size_t(self.nbytes)))

    @staticmethod
    def of(a):
        a = np.ascontiguousarray(a)
        b = Buf(a.nbytes)
        ok(_l.cuMemcpyHtoD_v2(C.c_uint64(b.ptr), a.ctypes.data_as(C.c_void_p), C.c_size_t(a.nbytes)), "up")
        return b

    def get(self, shape, dtype):
        o = np.empty(shape, dtype)
        sync()
        ok(_l.cuMemcpyDtoH_v2(o.ctypes.data_as(C.c_void_p), C.c_uint64(self.ptr), C.c_size_t(o.nbytes)), "down")
        return o

    def __del__(self):
        try:
            sync()
            _l.cuMemFree_v2(C.c_uint64(self.ptr))
        except Exception:
            pass


class Sparse:
    """An address range of `size` bytes with 2 MiB of memory at each of the offsets, nothing elsewhere."""
    P = 1 << 21

    def __init__(self, size, offsets):
        class Loc(C.Structure):
            _fields_ = [("type", C.c_int), ("id", C.c_int)]

        class Prop(C.Structure):
            _fields_ = [("type", C.c_int), ("handles", C.c_int), ("loc", Loc), ("win32", C.c_void_p), ("flags", C.c_uint64)]

        class Access(C.Structure):
            _fields_ = [("loc", Loc), ("flags", C.c_int)]
        self.size, self.at, dev = size, [], Loc(1, _dev.value)
        p = C.c_uint64()
        ok(_l.cuMemAddressReserve(C.byref(p), C.c_size_t(size), C.c_size_t(0), C.c_uint64(0), C.c_uint64(0)), "reserve")
        self.ptr = p.value
        for o in offsets:
            h = C.c_uint64()
            ok(_l.cuMemCreate(C.byref(h), C.c_size_t(self.P), C.byref(Prop(1, 0, dev, None, 0)), C.c_uint64(0)), "create")
            ok(_l.cuMemMap(C.c_uint64(self.ptr + o), C.c_size_t(self.P), C.c_size_t(0), h, C.c_uint64(0)), "map")
            ok(_l.cuMemRelease(h), "release")
            ok(_l.cuMemSetAccess(C.c_uint64(self.ptr + o), C.c_size_t(self.P), C.byref(Access(dev, 3)), C.c_size_t(1)), "access")
            self.at.append(o)

    def put(self, o, a):
        ok(_l.cuMemcpyHtoD_v2(C.c_uint64(self.ptr + o), a.ctypes.data_as(C.c_void_p), C.c_size_t(a.nbytes)), "up")

    def get(self, o, n):
        a = np.empty(n, np.uint8)
        sync()
        ok(_l.cuMemcpyDtoH_v2(a.ctypes.data_as(C.c_void_p), C.c_uint64(self.ptr + o), C.c_size_t(n)), "down")
        return a

    def __del__(self):
        sync()
        for o in self.at:
            _l.cuMemUnmap(C.c_uint64(self.ptr + o), C.c_size_t(self.P))
        _l.cuMemAddressFree(C.c_uint64(self.ptr), C.c_size_t(self.size))


class Lib:
    def __init__(self, name="route"):
        self.img = C.create_string_buffer((OUT / f"{name}.fatbin").read_bytes())
        self.m, self.f = C.c_void_p(), {}
        ok(_l.cuModuleLoadData(C.byref(self.m), self.img), "load")

    def fn(self, name):
        if name not in self.f:
            f = C.c_void_p()
            ok(_l.cuModuleGetFunction(C.byref(f), self.m, name.encode()), name)
            self.f[name] = f
        return self.f[name]

    def run(self, name, grid, block, *args):
        """args: one ctypes Structure, or the parameter list's ctypes values."""
        gx, gy = grid if isinstance(grid, tuple) else (grid, 1)
        ps = (C.c_void_p * len(args))(*[C.cast(C.pointer(a), C.c_void_p) for a in args])
        ok(_l.cuLaunchKernel(self.fn(name), gx, gy, 1, block, 1, 1, 0, None, ps, None), name)


def struct(name, *fields):
    ty = {"u": C.c_uint64, "l": C.c_int64, "i": C.c_int32, "f": C.c_float}
    return type(name, (C.Structure,), {"_fields_": [(n, ty[t]) for t, ns in fields for n in ns.split()]})


GateRoute = struct("GateRoute", ("u", "x w bias pick wts scratch"), ("l", "xs"), ("f", "scale"),
                   ("i", "shared_id rows topk slots pad0"))
GateParts = struct("GateParts", ("u", "x w s"), ("l", "xs"), ("i", "rows pad0"))
GateLogits = struct("GateLogits", ("u", "x w lg"), ("l", "xs"), ("i", "rows pad0"))
RouteParts = struct("RouteParts", ("u", "s bias pick wts"), ("f", "scale"), ("i", "shared_id ne topk slots kc"))
Swiglu = struct("Swiglu", ("u", "g u suh h"), ("l", "ld ldh"), ("i", "rows width"), ("f", "limit"), ("i", "pad0"))
MoeAdd = struct("MoeAdd", ("u", "r0 s0 r1 s1 out"), ("l", "n"), ("i", "flags pad0"))
Argmax = struct("Argmax", ("u", "logits out scratch"), ("l", "ld"), ("i", "n rows"))
Topk = struct("Topk", ("u", "logits out scratch"), ("l", "ld stride"), ("i", "n rows want first"))


def weights(rank=0):
    """key prefix -> array (bf16 as its uint16 bits), read lazily."""
    idx = {r[0]: r for r in json.load(open(WEIGHTS / f"rank{rank}.json"))}
    m = np.memmap(WEIGHTS / f"rank{rank}.bin", mode="r")

    def get(key):
        r = idx[key]
        dt = {"bfloat16": np.uint16}.get(r[1]) or np.dtype(r[1])
        return np.frombuffer(m[r[3]:r[3] + r[4]], dt).reshape(r[2])
    return get


def bf_bits(x):
    return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).view(np.uint16)


def bf_val(b):
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def gamma(m):
    return m * U32 / (1 - m * U32)


FAILS = []


def report(ok_, what, **kw):
    print(f"[{'PASS' if ok_ else 'FAIL'}] {what}" + (": " + ", ".join(
        f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in kw.items()) if kw else ""), flush=True)
    if not ok_:
        FAILS.append(what)


def finish():
    print(f"failures: {len(FAILS)} {FAILS}")
    sys.exit(bool(FAILS))
