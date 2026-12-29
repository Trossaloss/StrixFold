"""libcuda by ctypes: buffers, kernels of a fatbin or cubin, launches timed by events. No torch."""
import ctypes as C

import numpy as np

_l = C.CDLL("libcuda.so.1")
U, V = C.c_uint64, C.c_void_p


def ck(e, what=""):
    if e:
        raise RuntimeError(f"CUDA error {e}: {what}")


ck(_l.cuInit(0))
_dev, _ctx = C.c_int(), V()
ck(_l.cuDeviceGet(C.byref(_dev), 0))
ck(_l.cuDevicePrimaryCtxRetain(C.byref(_ctx), _dev))
ck(_l.cuCtxSetCurrent(_ctx))


def sync():
    ck(_l.cuCtxSynchronize(), "sync")


class Buf:
    def __init__(s, n):
        p = U()
        s.n = int(max(n, 16))
        ck(_l.cuMemAlloc_v2(C.byref(p), C.c_size_t(s.n)), f"alloc {n}")
        s.p = p.value

    @staticmethod
    def of(a):
        a = np.ascontiguousarray(a)
        b = Buf(a.nbytes)
        b.up(a)
        return b

    def up(s, a, at=0):
        a = np.ascontiguousarray(a)
        assert at + a.nbytes <= s.n
        ck(_l.cuMemcpyHtoD_v2(U(s.p + at), V(a.ctypes.data), C.c_size_t(a.nbytes)), "up")

    def down(s, shape, dtype, at=0):
        o = np.empty(shape, dtype)
        assert at + o.nbytes <= s.n
        sync()
        ck(_l.cuMemcpyDtoH_v2(V(o.ctypes.data), U(s.p + at), C.c_size_t(o.nbytes)), "down")
        return o

    def fill(s, v):
        ck(_l.cuMemsetD8_v2(U(s.p), C.c_ubyte(v), C.c_size_t(s.n)))

    def __del__(s):
        try:
            sync()
            _l.cuMemFree_v2(U(s.p))
        except Exception:
            pass


class Module:
    def __init__(s, path):
        img = open(path, "rb").read()
        s.img = C.create_string_buffer(img, len(img))
        s.h = V()
        ck(_l.cuModuleLoadData(C.byref(s.h), s.img), path)

    def fn(s, name):
        f = V()
        ck(_l.cuModuleGetFunction(C.byref(f), s.h, name.encode()), name)
        return f


def launch(f, grid, block, args, shared=0):
    """args: ctypes values (a Structure is a by-value struct)."""
    a = (V * len(args))(*[C.cast(C.pointer(x), V) for x in args])
    ck(_l.cuLaunchKernel(f, *[C.c_uint(int(x)) for x in grid], C.c_uint(block), C.c_uint(1), C.c_uint(1), C.c_uint(shared), V(None), a, V(None)), "launch")


class Timer:
    def __init__(s):
        s.e = [V(), V()]
        for e in s.e:
            ck(_l.cuEventCreate(C.byref(e), 0))

    def run(s, body):
        """GPU microseconds from before body's first launch to after its last."""
        ck(_l.cuEventRecord(s.e[0], V(None)))
        body()
        ck(_l.cuEventRecord(s.e[1], V(None)))
        ck(_l.cuEventSynchronize(s.e[1]))
        ms = C.c_float()
        ck(_l.cuEventElapsedTime(C.byref(ms), s.e[0], s.e[1]))
        return ms.value * 1000
