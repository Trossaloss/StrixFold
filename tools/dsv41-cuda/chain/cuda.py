"""libcuda through ctypes: buffers, modules, launches, one stream, events; and C structs read from the kernels' headers."""
import ctypes as C, re
import numpy as np

_l = C.CDLL("libcuda.so.1")
VP, U64, SZ = C.c_void_p, C.c_uint64, C.c_size_t
_l.cuMemFree_v2.argtypes = [U64]


def ck(e, w=""):
    if e:
        s = C.c_char_p()
        _l.cuGetErrorName(e, C.byref(s))
        raise RuntimeError(f"CUDA {s.value} ({e}) in {w}")


ck(_l.cuInit(0))
_dev, _ctx = C.c_int(), VP()
ck(_l.cuDeviceGet(C.byref(_dev), 0))
ck(_l.cuDevicePrimaryCtxRetain(C.byref(_ctx), _dev))
ck(_l.cuCtxSetCurrent(_ctx))


def attr(a):
    v = C.c_int()
    ck(_l.cuDeviceGetAttribute(C.byref(v), a, _dev))
    return v.value


SMS = attr(16)
STREAM = VP()
ck(_l.cuStreamCreate(C.byref(STREAM), 0))
sync = lambda: ck(_l.cuCtxSynchronize(), "sync")
total = 0


class Buf:
    def __init__(s, n, data=None):
        global total
        s.n = int(max(n, 16))
        p = U64()
        ck(_l.cuMemAlloc_v2(C.byref(p), SZ(s.n)), "alloc")
        s.p = p.value
        total += s.n
        if data is not None:
            s.up(data)
        else:
            s.fill(0)

    def up(s, a, at=0):
        a = np.ascontiguousarray(a)
        assert at + a.nbytes <= s.n, (at, a.nbytes, s.n)
        ck(_l.cuMemcpyHtoD_v2(U64(s.p + at), a.ctypes.data_as(VP), SZ(a.nbytes)), "up")

    def down(s, shape, dt, at=0):
        o = np.empty(shape, dt)
        assert at + o.nbytes <= s.n, (at, o.nbytes, s.n)
        ck(_l.cuMemcpyDtoH_v2(o.ctypes.data_as(VP), U64(s.p + at), SZ(o.nbytes)), "down")
        return o

    def fill(s, b):
        ck(_l.cuMemsetD8_v2(U64(s.p), C.c_ubyte(b), SZ(s.n)), "fill")

    def free(s):
        global total
        if s.p:
            ck(_l.cuMemFree_v2(s.p), "free")
            total -= s.n
            s.p = 0


def of(a):
    a = np.ascontiguousarray(a)
    return Buf(a.nbytes, a)


class Host:
    """Pinned host memory the card sees at the same address."""
    def __init__(s, n):
        p = VP()
        ck(_l.cuMemHostAlloc(C.byref(p), SZ(n), 2), "host")
        s.p = p.value
        s.a = np.ctypeslib.as_array(C.cast(p, C.POINTER(C.c_uint8)), (n,))
        s.a[:] = 0


class Module:
    def __init__(s, path):
        s.path, s.f, s.h = str(path), {}, VP()
        ck(_l.cuModuleLoad(C.byref(s.h), s.path.encode()), s.path)

    def fn(s, name):
        if name not in s.f:
            f = VP()
            ck(_l.cuModuleGetFunction(C.byref(f), s.h, name.encode()), f"{s.path}: {name}")
            s.f[name] = f
        return s.f[name]

    def has(s, name):
        return _l.cuModuleGetFunction(C.byref(VP()), s.h, name.encode()) == 0


launches = 0


def launch(f, grid, block, args, shared=0, name=""):
    """args: ctypes values, structs, ints (64-bit addresses) or floats."""
    global launches
    launches += 1
    v = [U64(a) if isinstance(a, int) else C.c_float(a) if isinstance(a, float) else a for a in args]
    pp = (VP * len(v))(*[C.cast(C.pointer(a), VP) for a in v])
    g = tuple(grid) + (1,) * (3 - len(grid))
    b = tuple(block) + (1,) * (3 - len(block)) if isinstance(block, tuple) else (block, 1, 1)
    if shared:
        ck(_l.cuFuncSetAttribute(f, 8, C.c_int(shared)), "shared " + name)
    ck(_l.cuLaunchKernel(f, *map(C.c_uint, g), *map(C.c_uint, b), C.c_uint(shared), STREAM, pp, None), f"launch {name} {g} {b}")


class Event:
    def __init__(s):
        s.h = VP()
        ck(_l.cuEventCreate(C.byref(s.h), 0))

    def record(s):
        ck(_l.cuEventRecord(s.h, STREAM))

    def us_since(s, a):
        v = C.c_float()
        ck(_l.cuEventElapsedTime_v2(C.byref(v), a.h, s.h) if hasattr(_l, "cuEventElapsedTime_v2") else _l.cuEventElapsedTime(C.byref(v), a.h, s.h), "elapsed")
        return v.value * 1e3


CT = {"uint64_t": U64, "int64_t": C.c_int64, "int32_t": C.c_int32, "uint32_t": C.c_uint32, "float": C.c_float,
      "uint16_t": C.c_uint16, "int16_t": C.c_int16, "uint8_t": C.c_uint8, "int8_t": C.c_int8, "double": C.c_double, "int": C.c_int}


def structs(*headers):
    """{name: ctypes.Structure} of every `typedef struct { .. } name;` in the headers (the layout follows the header)."""
    out, defs = {}, {}
    for h in headers:
        t = re.sub(r"/\*.*?\*/|//[^\n]*", "", open(h).read(), flags=re.S)
        defs.update({k: int(v) for k, v in re.findall(r"#define\s+(\w+)\s+(\d+)\s*$", t, re.M)})
        for body, name in re.findall(r"typedef struct\s*\{([^{}]*)\}\s*(\w+);", t):
            fs = []
            for d in filter(None, (x.strip() for x in body.split(";"))):
                ty, rest = d.split(None, 1)
                base = CT.get(ty) or out[ty]
                for v in rest.split(","):
                    m = re.match(r"\s*(\w+)\s*(?:\[(\w+)\])?$", v)
                    n = m.group(2)
                    fs.append((m.group(1), base * (int(n) if n.isdigit() else defs[n]) if n else base))
            out[name] = type(name, (C.Structure,), {"_fields_": fs})
    return out
