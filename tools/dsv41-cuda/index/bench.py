"""Microseconds of the index launches at a round's sizes. bench.py [ours|tri|all]; run it inside the timing lock (and gate1/mps.sh)."""
import ctypes as C
import sys

from common import *

SMS = C.c_int()
cu.ck(cu._l.cuDeviceGetAttribute(C.byref(SMS), 16, cu._dev))
SMS = SMS.value
T = cu.Timer()
REP = 16


def med(body, n=15):
    """The median (and quartiles) of a launch's time: REP in a row, back to back."""
    for _ in range(3):
        body()
    x = sorted(T.run(lambda: [body() for _ in range(REP)]) / REP for _ in range(n))
    return x[n // 2], x[n // 4], x[3 * n // 4]


ROWS = ((1, 1), (2, 1), (3, 1), (4, 1), (3, 3), (6, 3), (8, 1), (16, 3))
CTX = {"8K": 7800, "76K": 76011, "278K": 278003, "1M": 1040000}


def setup(d, rows, ctx, ratio, streams):
    bucket = 1024
    while bucket < ctx:
        bucket *= 2
    n = min(bucket, 1048527) // ratio
    v = ctx // ratio
    st = [i * streams // rows for i in range(rows)]
    vis = [min(n, [v, v * 2 // 3, v // 3][s] + i) for i, s in enumerate(st)]
    base = [[0, 524288 + 7, POOL // 2 + 9][s] for s in st]
    return Round(d, rows, n, vis, base)


def ours(d):
    k = Kernels()
    print(f"SMs {SMS}; us a launch, median [quartiles]; round = 3 ratio-2 layers, the source, 4 on its pool (or full scans to 16K)")
    for name, ctx in CTX.items():
        for rows, streams in ROWS:
            a, b = setup(d, rows, ctx, 2, streams), setup(d, rows, ctx, 1, streams)
            pool = b.n > 16384
            sa, sb = k.score_launch(a.score_args(bmax=False), sms=SMS), k.score_launch(b.score_args(bmax=pool), sms=SMS)
            sc = k.score_launch(b.score_args(1, cand=True)) if pool else sb
            go = lambda x: cu.launch(*x)

            def round_():
                for _ in range(3):
                    go(sa)
                    a.select(k)
                go(sb)
                b.select(k, pool=pool)
                for _ in range(4):
                    go(sc)
                    b.select(k, cand=pool)

            go(sa), a.select(k), go(sb), b.select(k, pool=pool)
            c = Round(d, rows, b.n, b.vis, b.base) if pool else b     # the pool's scores in a buffer of their own
            c.b["pool"] = b.b["pool"]
            sc = k.score_launch(c.score_args(1, cand=True)) if pool else sb
            go(sc)
            r = [med(lambda: go(sa)), med(lambda: a.select(k)), med(lambda: go(sb)), med(lambda: b.select(k, pool=pool)), med(lambda: go(sc)), med(lambda: c.select(k, cand=pool))]
            f = lambda x: f"{x[0]:6.1f} [{x[1]:.1f} {x[2]:.1f}]"
            print(f"{name:>4} rows {rows:2} streams {streams}: score/2 {f(r[0])} top {f(r[1])} | source {f(r[2])} top+pool {f(r[3])} | pool {f(r[4])} top {f(r[5])}"
                  f" | round {f(med(round_, 7))}", flush=True)


if __name__ == "__main__":
    ours(Data("normal", 1))
