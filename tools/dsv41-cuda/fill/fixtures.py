#!/usr/bin/env python3
"""fixtures.py KERNELS [--arch 86|89] [--no-broken]: sums whose right answer is known, and builds that are wrong on purpose.

  linears: rows with one to three nonzero inputs, so every column sum is exact to an ulp or two, large and of both signs; svh +-1, fp32
     out. The bound is the epilogue's own rounding, thousands of times below what losing the sums' part under bf16's last bit does.
     The fixture proves that of itself: the same outputs computed from bf16 sums must break the bound.
  index weights: dots that are exact in fp32 in any order, many on or one step beside a bf16 midpoint: compared bit for bit.
  broken builds (build.sh OUT/break<n>): each must fail, in the check that is about its defect."""
import argparse, contextlib, io, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fill as F                                                                                     # noqa: E402
from fill import H, W, X, RF, bf, b16, Buf, D, C, I64, F32                                           # noqa: E402

# build: (layer, a check that must be among the failures)
BROKEN = {1: (5, "attn partial dots = HIP's order"), 2: (0, "attn partial dots = HIP's order"), 3: (5, "attn comb"), 4: (5, "attn.wq_a"), 5: (5, "attn.wo_b, rank 0's half"), 6: (5, "cut "),
          7: (5, "attention"), 8: (5, "attention"), 9: (2, "pairs compressed"), 10: (5, "cut "), 11: (5, "window rows"), 12: (2, "latents stored"), 13: (2, "index weights"), 14: (2, "index scores"),
          15: (2, "selection"), 16: (1, "Engram gate"), 17: (2, "rotated for idx wk"), 18: (2, "index query"), 19: (1, "rotated for engram.wkv")}


def linears(st, k):
    g, ok = np.random.default_rng(3), True
    for l, name, K2 in ((5, "attn.wo_a.slice.3", 10), (0, "attn.wo_a.slice.3", 12), (2, "attn.indexer.wk", 16)):
        tr, _, _, K, N, b = st.linear(l, name)
        assert 2 * b == K2
        M, w = 1000, X.decode(tr, b).astype(np.float64)
        x = np.zeros((M, K), np.float16)
        for r in range(M):
            at = g.choice(K, 1 + r % 3, False)
            x[r, at] = g.choice([-1, 1], at.size) * (1 + g.integers(0, 1024, at.size) / 1024) * 2. ** g.integers(-3, 3, at.size)
        sv = g.choice([-1., 1.], N).astype(np.float16)
        B = [Buf(a.nbytes, a) for a in (W.strips(tr), sv, x)] + [Buf(M * N * 4)]
        a, n = F.SS["tf_ds_exl3_gargs"](), C.c_int(0)
        k.sh.s_gemm_add(C.byref(a), C.byref(n), M, K, K, N, K2, B[0].p, B[1].p, B[2].p, K, B[3].p, N, F32)
        B[3].poison()
        H.launch(k.fn("fill_gemm", f"tf_ds_card_fill_gemm_k{K2}"), (n.value,), 256, (a,), 0, name); H.sync()
        got, y = B[3].down((M, N), np.float32), x.astype(np.float64) @ w
        size = np.repeat((np.abs(x.astype(np.float64)) @ np.abs(w)).reshape(M, -1, 128).sum(-1), 128, -1) / np.sqrt(128)
        e, bound = X.fwht(y) * sv, X.gamma(12) * size
        good = got.shape == e.shape and np.isfinite(got).all() and (np.abs(got - e) <= bound).all()
        lost = X.fwht(RF.bf16(y)) * sv
        proof = float((np.abs(lost - e) > bound).mean())
        small = int((np.abs(e) < 2. ** -9 * size).sum())
        ok &= good and proof > .9 and small > 0
        print(("PASS" if good and proof > .9 and small else "FAIL") + f" sparse sums, K2 {K2}: max error {float((np.abs(got - e) / bound).max()):.3f} of the bound; without the sums' low part {100 * proof:.1f} % of the outputs would break it; "
              f"{small} of {e.size} outputs cancel below 2^-9 of their terms")
        Buf.drop()
    return ok


def index_weights(k):
    g, M = np.random.default_rng(4), 1024
    at = np.sort(g.choice(D, 12, False))
    w, x = np.zeros((32, D), np.float16), np.zeros((M, D))
    w[:, at[0]] = g.choice([-1, 1], 32)
    w[:, at[1]] = 2. ** -8                                    # half a bf16 step of [1, 2)
    w[:, at[2:]] = g.choice([0, 0, -1, 1], (32, 10)) * 2. ** -g.integers(9, 15, (32, 10))
    x[:, at[0]] = 1 + g.integers(0, 128, M) / 128
    x[:, at[1:]] = g.choice([-1, 0, 1], (M, 11))
    e = x @ w.astype(np.float64).T
    assert (e == e.astype(np.float32)).all()
    want = b16(RF.bf16(e) * 0.015625)
    B = [Buf(M * D * 2, b16(x)), Buf(w.nbytes, w), Buf(M * 64)]
    B[2].poison()
    H.launch(k.fn("index", "tf_ds_card_index_wts"), (M, 4), 256, (B[0].p, I64(D), B[1].p, B[2].p, 0.015625), 0, "wts"); H.sync()
    got = B[2].down((M, 32), np.uint16)
    d = np.abs(np.abs(e - RF.bf16(e)) - X.ulp_bf16(e) / 2)
    ok = np.array_equal(got, want)
    print(("PASS" if ok else "FAIL") + f" exact index weights: {(got != want).sum()} of {want.size} differ in a bit; {(d == 0).sum()} ties, {((d > 0) & (d <= 2. ** -13)).sum()} within 2^-13 of one")
    Buf.drop()
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kernels"); ap.add_argument("--arch", default="89"); ap.add_argument("--no-broken", action="store_true"); ap.add_argument("--only", default="")
    o = ap.parse_args()
    st, k = W.Store(), F.Kernels(o.kernels, o.arch)
    ok = linears(st, k) & index_weights(k)
    for n, (l, what) in ({} if o.no_broken else BROKEN).items():
        if o.only and str(n) not in o.only.split(","): continue
        with contextlib.redirect_stdout(io.StringIO()):
            _, m, _, bad = F.check(st, l, F.Kernels(o.kernels, "89", n), 261746, False, [(768, 640, 640)])
        caught = any(b.startswith(what) for b in bad)
        ok &= caught
        print(("PASS" if caught else "FAIL") + f" broken build {n}, layer {l}: {len(bad)} of {m} checks fail" + (f", among them '{what}'" if caught else f", but not '{what}': {bad[:4]}"), flush=True)
    sys.exit(not ok)
