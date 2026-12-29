"""attn.cu on the local NVIDIA card through libcuda (no torch): buffers, modules, launches by argument struct, the
kernels' structs and launch shapes read from attn.h, and gate 1's CUDA builds of the served Triton kernels."""
import ctypes as ct
import os
import re
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
KERNELS = REPO / "zig/kernels/cuda/dsv41_card"
W = Path(os.environ.get("TF_W", REPO.parents[1]))
WORK = Path(os.environ.get("ATTN_WORK", W / "out/egpu-port-20261229/work/attn"))
TRITON = W / "out/egpu-20261225/gate1/tri"

_l = ct.CDLL("libcuda.so.1")
U = ct.c_uint64


def check(e, what=""):
    if e:
        raise RuntimeError(f"CUDA error {e}: {what}")


check(_l.cuInit(0))
_dev, _ctx = ct.c_int(), ct.c_void_p()
check(_l.cuDeviceGet(ct.byref(_dev), 0))
check(_l.cuDevicePrimaryCtxRetain(ct.byref(_ctx), _dev))
check(_l.cuCtxSetCurrent(_ctx))


def sync():
    check(_l.cuCtxSynchronize(), "sync")


class Buf:
    def __init__(s, n, fill=0xFD):  # poisoned: 0xFDFD is a huge negative bf16, 0xFDFDFDFD a huge fp32, an index out of any range
        s.n = int(max(n, 16))
        p = U()
        check(_l.cuMemAlloc_v2(ct.byref(p), ct.c_size_t(s.n)), f"alloc {s.n}")
        s.p = p.value
        if fill is not None:
            s.fill(fill)

    @staticmethod
    def of(a):
        a = np.ascontiguousarray(a)
        b = Buf(a.nbytes, None)
        return b.up(a)

    def fill(s, v):
        check(_l.cuMemsetD8_v2(U(s.p), ct.c_ubyte(v), ct.c_size_t(s.n)))

    def up(s, a, at=0):
        a = np.ascontiguousarray(a)
        assert at + a.nbytes <= s.n
        check(_l.cuMemcpyHtoD_v2(U(s.p + at), a.ctypes.data_as(ct.c_void_p), ct.c_size_t(a.nbytes)), "up")
        return s

    def np(s, shape, dtype, at=0):
        o = np.empty(shape, dtype)
        sync()
        check(_l.cuMemcpyDtoH_v2(o.ctypes.data_as(ct.c_void_p), U(s.p + at), ct.c_size_t(o.nbytes)), "down")
        return o

    def __del__(s):
        try:
            _l.cuCtxSynchronize()
            _l.cuMemFree_v2(U(s.p))
        except Exception:
            pass


class Module:
    def __init__(s, path):
        img = Path(path).read_bytes()
        s.i = ct.create_string_buffer(img, len(img))
        s.h = ct.c_void_p()
        check(_l.cuModuleLoadData(ct.byref(s.h), s.i), str(path))

    def fn(s, name):
        f = ct.c_void_p()
        check(_l.cuModuleGetFunction(ct.byref(f), s.h, name.encode()), name)
        return f


def launch(f, grid, threads, params, shared=0):
    ps = (ct.c_void_p * len(params))(*[ct.cast(ct.pointer(x), ct.c_void_p) for x in params])
    if shared:
        check(_l.cuFuncSetAttribute(f, 8, ct.c_int(shared)))
    check(_l.cuLaunchKernel(f, *[ct.c_uint(int(x)) for x in grid], ct.c_uint(threads), ct.c_uint(1), ct.c_uint(1),
                            ct.c_uint(shared), None, ps, None), "launch")


# ---- attn.h: structs and launch shapes, from the header itself -------------------------------------------------------------
def _structs():
    t = {"uint64_t": ct.c_uint64, "int32_t": ct.c_int32, "float": ct.c_float}
    src = re.sub(r"/\*.*?\*/", "", (KERNELS / "attn.h").read_text(), flags=re.S)
    out = {}
    for body, name in re.findall(r"typedef struct \{([^{}]*)\} (tf_ds_card_\w+_args);", src):
        f = [(n.strip(), t[ty]) for ty, ns in re.findall(r"(uint64_t|int32_t|float) ([^;]+);", body) for n in ns.split(",")]
        out[name[len("tf_ds_card_"):-len("_args")]] = type(name, (ct.Structure,), {"_fields_": f})
    return out


ARGS = _structs()


def _shapes():
    """The header's inline functions, compiled for the host."""
    so = WORK / f"shapes.{os.getpid()}.so"
    WORK.mkdir(parents=True, exist_ok=True)
    fns = re.findall(r"TF_DS_CARD_FN ([\w]+) (tf_ds_card_\w+)\(([^)]*)\)", (KERNELS / "attn.h").read_text())
    c = '#include "attn.h"\n' + "".join(
        f"{r} x_{n}({a}) {{ return {n}({', '.join(p.split()[-1] for p in a.split(','))}); }}\n" for r, n, a in fns)
    subprocess.run(["gcc", "-shared", "-fPIC", "-I", str(KERNELS), "-xc", "-", "-o", str(so)], input=c.encode(), check=True)
    lib = ct.CDLL(str(so))
    so.unlink()

    class G(ct.Structure):
        _fields_ = [(k, ct.c_uint32) for k in ("x", "y", "z", "threads")]

    r = {}
    for ret, n, _ in fns:
        f = getattr(lib, "x_" + n)
        f.restype = {"tf_ds_card_grid": G, "int32_t": ct.c_int32, "uint64_t": ct.c_uint64}[ret]
        r[n[len("tf_ds_card_"):]] = f
    return r


SHAPE = _shapes()


class Card:
    """attn.cu's kernels from a cubin."""

    def __init__(s, cubin):
        s.m = Module(cubin)
        s.f = {}

    def run(s, name, grid, **kw):
        if name not in s.f:
            s.f[name] = s.m.fn("tf_ds_card_" + name)
        a = ARGS["attn" if name.startswith("attn_") else name]()
        for k, v in kw.items():
            setattr(a, k, v.p if isinstance(v, Buf) else v)
        launch(s.f[name], (grid.x, grid.y, grid.z), grid.threads, [a])


class Triton:
    """Gate 1's CUDA cubins of tri_kernels.py (W/out/egpu-20261225/gate1/tri.py), H = 64."""

    def __init__(s, arch=89):
        s.k = {}
        for line in (TRITON / "manifest.txt").read_text().splitlines():
            ar, nm, sym, warps, shared, *args = line.split()
            if int(ar) == arch:
                s.k[nm] = (sym, int(warps) * 32, int(shared), [x.split(":") for x in args])
        s.arch, s.f = arch, {}

    def run(s, nm, grid, **kw):
        sym, threads, shared, args = s.k[nm]
        if nm not in s.f:
            m = Module(TRITON / str(s.arch) / f"{nm}.cubin")
            s.f[nm] = (m, m.fn(sym))
        ps = [U(kw[n].p if isinstance(kw[n], Buf) else kw[n]) if t[0] == "*" else ct.c_int32(kw[n]) if t == "i32" else
              ct.c_float(kw[n]) for n, t in args]
        launch(s.f[nm][1], grid, threads, ps + [U(0), U(0)], shared)


def build(name="attn", edit=None, arch=(86, 89)):
    """attn.cu compiled to WORK/<name><arch>.cubin; edit: [(old, new)] applied to a copy of the source (test variants)."""
    src = KERNELS
    if edit:
        src = WORK / f"src-{name}"
        src.mkdir(parents=True, exist_ok=True)
        for f in ("attn.h", "attn.cuh", "attn.cu"):
            t = (KERNELS / f).read_text()
            for old, new in edit:
                if f == "attn.cu":
                    assert t.count(old) == 1, f"{name}: {old!r} occurs {t.count(old)} times"
                    t = t.replace(old, new)
            (src / f).write_text(t)
    ps = [subprocess.Popen(["nvcc", "-O3", "--fmad=false", "--ftz=false", "-std=c++20", "-cubin", "-gencode",
                            f"arch=compute_{a},code=sm_{a}", str(src / "attn.cu"), "-o", str(WORK / f"{name}{a}.cubin")]) for a in arch]
    assert all(p.wait() == 0 for p in ps), name
