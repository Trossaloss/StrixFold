#!/usr/bin/env python3
"""The served kernels attn.cu's fused stores replace, for bench.cpp's comparison: _rmsnorm, _rope_heads (one head) and
_fp4_store of tri_kernels.py compiled for CUDA at their recorded constants, into WORK/chain/<arch>/ with a manifest."""
import json
import sys

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import card as C

sys.path.insert(0, str(C.REPO / "tools/dsv41-hip/tri"))
import tri_kernels as T  # noqa: E402

BF, FP, I64, U8 = "*bf16", "*fp32", "*i64", "*u8"
JOBS = {
    "rmsnorm512": ("_rmsnorm", dict(X=BF, xs="i32", W=BF, OUT=BF, os_="i32", eps="fp32"), dict(D=512, BLOCK=512)),
    "rmsnorm128": ("_rmsnorm", dict(X=BF, xs="i32", W=BF, OUT=BF, os_="i32", eps="fp32"), dict(D=128, BLOCK=128)),
    "rope512": ("_rope_heads", dict(X=BF, COS=FP, SIN=FP, POS=I64), dict(H=1, HD=512, RD=64, INV=False, HB=1)),
    "rope128": ("_rope_heads", dict(X=BF, COS=FP, SIN=FP, POS=I64), dict(H=1, HD=128, RD=64, INV=False, HB=1)),
    "store512": ("_fp4_store", dict(X=BF, xs="i32", CODES=U8, SCALES=U8, ROWS=I64), dict(D=512, BLOCK=16, E4M3=True)),
    "store128": ("_fp4_store", dict(X=BF, xs="i32", CODES=U8, SCALES=U8, ROWS=I64), dict(D=128, BLOCK=32, E4M3=False)),
}
lines = []
for arch in (86, 89):
    d = C.WORK / "chain" / str(arch)
    d.mkdir(parents=True, exist_ok=True)
    for name, (fn, sig, cons) in JOBS.items():
        f = getattr(T, fn)
        cons = dict(cons, PDL=False)
        full = {n: "constexpr" if n in cons else sig[n] for n in f.arg_names}
        at = {(i,): [["tt.divisibility", 16]] for i, n in enumerate(f.arg_names) if full[n][0] == "*"}
        k = triton.compile(ASTSource(f, full, constexprs=cons, attrs=at), target=GPUTarget("cuda", arch, 80), options={"num_warps": 4})
        (d / f"{name}.cubin").write_bytes(k.asm["cubin"])
        lines.append(f"{arch} {name} {k.metadata.name} {k.metadata.num_warps} {k.metadata.shared} "
                     + " ".join(f"{n}:{full[n]}" for n in f.arg_names if n not in cons))
(C.WORK / "chain" / "manifest.txt").write_text("\n".join(lines) + "\n")
print(len(lines), "cubins")
