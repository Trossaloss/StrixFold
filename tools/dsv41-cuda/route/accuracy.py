"""The router's three sums against float64 on the 40 real gates, over many rows: the HIP order (gate_parts), ExLlamaV3's
chain of fused adds (candidates.cu) and gate_logits (its layout, eight products pairwise). accuracy.py [BATCHES]: BATCHES x
1024 rows a gate and a kind of row (default 1, about a minute; 4 gave the numbers in the report)."""
import ctypes as C
import sys

import numpy as np

import card as K
import t_route as T
from card import Buf, D, KC, NE, U32

N = 1024
rng = np.random.default_rng(5)


def rows(l, norm):
    yield "normal", rng.standard_normal((N, D)) * norm
    yield "student t2", rng.standard_t(2, (N, D)) * norm
    x = rng.standard_normal((N, D)) * norm
    x[:, np.random.default_rng(l).choice(D, 4, replace=False)] *= 200
    yield "4 channels x200", x


def chain(ex, x, w):
    o = Buf(N * NE * 4)
    ex.run("_Z24routing_gemv_rows_kernelIfLi4ELb1EEvPKtPK6__halfPT_iii", (NE, N // 4), 128, C.c_uint64(x.ptr), C.c_uint64(w.ptr),
           C.c_uint64(o.ptr), C.c_int(D), C.c_int(NE), C.c_int(N))
    return o


def main(batches):
    lib, ex, st = K.Lib(), K.Lib("candidates"), {}
    for l in range(40):
        w, b, _ = T.layer(l)
        norm = K.bf_val(T.W(f"layers.{l}.ffn_norm.weight|None"))
        wb, bb, w64 = Buf.of(w), Buf.of(b), w.astype(np.float64).T
        for name, xv in (r for _ in range(batches) for r in rows(l, norm)):
            x = K.bf_bits(xv)
            v, xb = K.bf_val(x), Buf.of(x)
            ref, mag = v @ w64, np.abs(v) @ np.abs(w64)
            best = K.refs.gate(ref, b, T.TOPK, T.SCALE)[0]
            s = T.gate_parts(lib, xb, wb, N)
            hip = np.zeros((N, NE), np.float32)
            for c in s.get((N, KC, NE), np.float32).transpose(1, 0, 2):
                hip += c
            for m, lg, src, kc, depth in (("HIP order", hip, s, KC, 27), ("chain", None, chain(ex, xb, wb), 0, 48),
                                          ("gate_logits", None, T.gate_logits(lib, xb, wb, N), 0, 15)):
                lg = src.get((N, NE), np.float32) if lg is None else lg
                res = T.route_parts(lib, src, bb, N, kc=kc)
                e, q = np.abs(lg - ref) / (U32 * mag), st.setdefault((name, m), [0, 0, 0, 0, 0.0, []])
                bad, same = T.check(*res, ref, b, K.gamma(depth) * mag)[:2]
                q[0] += N
                q[1] += N - same
                q[2] += int((res[0][:, :T.TOPK] != best).any(1).sum())
                q[3] += bad
                q[4] = max(q[4], float(e.max()))
                q[5].append(float((e ** 2).mean()))
    for (name, m), q in st.items():
        print(f"{name:16s} {m:12s} rows {q[0]}: another set than float64 {q[1]}, another order {q[2]}, outside the rounding bound {q[3]}; "
              f"logits' error max {q[4]:.3f}, rms {np.mean(q[5]) ** 0.5:.4f} u32 of sum |x w|")
        K.report(q[3] == 0, f"{name}, {m}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    K.finish()
