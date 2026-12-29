"""The router: gate_parts, route_parts and gate_route on the real gates (synthetic rows: N(0, 1) through each layer's own
ffn_norm weight; no recorded activations exist here) and on logit regimes from -100 to 30, against refs.gate (float64) by
the band rule of numerics.json router.noaux_tc as tools/dsv41-hip/tri/t_route.py applies it; the gfx1151 sum order in
numpy; row invariance; repeats; exact ties; broken builds."""
import ctypes as C
import sys

import numpy as np
import card as K
from card import Buf, D, KC, NE, ROWS, U32, report

rng = np.random.default_rng(20261229)
W = K.weights()
SCALE, TOPK, SHARED = 1.5, 6, 384
XS = D


def gate_parts(lib, x, w, rows):
    s = Buf(rows * KC * NE * 4, 0xff)
    lib.run("tf_ds_card_gate_parts", (24, 10), 128, K.GateParts(x=x.ptr, w=w.ptr, s=s.ptr, xs=XS, rows=rows))
    return s


def out(pick, wts, rows, slots):
    return pick.get((rows, slots), np.int32), wts.get((rows, slots), np.float32)


def route_parts(lib, s, bias, rows, slots=7, ne=NE, kc=KC):
    p, w = Buf(rows * slots * 4, 0xff), Buf(rows * slots * 4, 0xff)
    lib.run("tf_ds_card_route_parts", rows, 256, K.RouteParts(s=s.ptr, bias=bias.ptr, pick=p.ptr, wts=w.ptr, scale=SCALE,
            shared_id=SHARED, ne=ne, topk=TOPK, slots=slots, kc=kc))
    return out(p, w, rows, slots)


def scratch(rows):
    return Buf(64 + rows * KC * NE * 4, 0)


def gate_route(lib, x, w, bias, rows, slots=7, scr=None, off=0):
    p, t = Buf(rows * slots * 4, 0xff), Buf(rows * slots * 4, 0xff)
    scr = scr or scratch(rows)
    lib.run("tf_ds_card_gate_route", (24, 10), 128, K.GateRoute(x=x.ptr + off, w=w.ptr, bias=bias.ptr, pick=p.ptr, wts=t.ptr,
            scratch=scr.ptr, xs=XS, scale=SCALE, shared_id=SHARED, rows=rows, topk=TOPK, slots=slots))
    return out(p, t, rows, slots)


def hip_sums(x, w):
    """_rowmm_parts' chunk sums in the order of its gfx1151 code (LLVM IR of triton 3.8.0): fp32, products exact."""
    r = []
    for xr in K.bf_val(x).astype(np.float32):
        v = (w.astype(np.float32) * xr).reshape(NE, KC, 32, 8)
        for _ in range(3):
            v = v[..., 0::2] + v[..., 1::2]
        v = v[..., 0]                                          # [NE, KC, 32 lanes]
        for m in (8, 4, 2, 1, 16):
            v = v + v[..., np.arange(32) ^ m]
        r.append(v[..., 0].T)
    return np.stack(r)


def check(picks, wts, lg, bias, dlg):
    """Unexplained rows, rows whose set equals float64's, the weights' error over their bound (t_route.route_check)."""
    ref, _, _, margin = K.refs.gate(lg, bias, TOPK, SCALE)
    sc = np.sqrt(np.log1p(np.exp(-np.abs(lg))) + np.maximum(lg, 0))
    dsc = dlg * np.exp(-np.logaddexp(0.0, -lg)) / (2 * np.maximum(sc, 1e-300)) + 4 * U32 * sc
    sel = sc + bias.astype(np.float64)
    band = 2 * (dsc + U32 * np.abs(sel))
    kth = ref[:, TOPK - 1:TOPK]
    c, bc = np.take_along_axis(sel, kth, 1), np.take_along_axis(band, kth, 1)
    must = sel > c + band + bc
    free = (np.abs(sel - c) <= band + bc) & ~must
    bad = same = 0
    for r in range(len(lg)):
        g = np.zeros(NE, bool)
        g[picks[r, :TOPK]] = True
        same += set(picks[r, :TOPK]) == set(ref[r])
        p = picks[r, :TOPK]                                    # best first wherever the two scores' intervals are apart
        ordered = all(sel[r, i] + band[r, i] + band[r, j] >= sel[r, j] for n, i in enumerate(p) for j in p[n + 1:])
        bad += not (ordered and g.sum() == TOPK and np.all(g[must[r]]) and np.all((must | free)[r][g]))
    gp = picks[:, :TOPK]
    s, ds = np.take_along_axis(sc, gp, 1), np.take_along_axis(dsc, gp, 1)
    t = s.sum(1, keepdims=True)
    ref_w = s / (t + 1e-20) * SCALE
    bound = SCALE * (ds.sum(1, keepdims=True) / t + ds.sum(1, keepdims=True) * s / t ** 2) + 4 * U32 * ref_w
    ratio = float((np.abs(wts[:, :TOPK] - ref_w) / bound).max())
    shared = bool(np.all(picks[:, TOPK:] == SHARED) and np.all(wts[:, TOPK:] == 1.0))
    return bad, same, ratio, shared, float(margin.min())


def layer(l):
    w = W(f"layers.{l}.ffn.gate.weight|torch.float16")
    b = W(f"layers.{l}.ffn.gate.bias|torch.float32")
    n = K.bf_val(W(f"layers.{l}.ffn_norm.weight|None"))
    return w, b, K.bf_bits(rng.standard_normal((16, D)) * n)


def real_gates(lib):
    err = ratio = 0.0
    bad = same = rows = hip = eq = 0
    ok_shared = True
    margin = np.inf
    for l in range(40):
        w, b, x = layer(l)
        xb, wb, bb = Buf.of(x), Buf.of(w), Buf.of(b)
        s = gate_parts(lib, xb, wb, 16)
        got = s.get((16, KC, NE), np.float32)
        xs, ws = K.bf_val(x).reshape(16, KC, 256), w.astype(np.float64).reshape(NE, KC, 256)
        ref = np.einsum("rtk,ntk->rtn", xs, ws, optimize=True)
        mag = np.einsum("rtk,ntk->rtn", np.abs(xs), np.abs(ws), optimize=True)
        err = max(err, float((np.abs(got - ref) / (K.gamma(256) * mag)).max()))
        hip += int((got.view(np.uint32) != hip_sums(x, w).view(np.uint32)).sum())
        p, t = route_parts(lib, s, bb, 16)
        lg, dlg = ref.sum(1), K.gamma(KC + 256) * mag.sum(1)
        n = check(p, t, lg, b, dlg)
        bad, same, ratio, ok_shared, margin = bad + n[0], same + n[1], max(ratio, n[2]), ok_shared and n[3], min(margin, n[4])
        # the weights against the logits the kernel itself summed (the score's own bound, 4 u32)
        lf = got.astype(np.float64).sum(1)
        n = check(p, t, lf, b, K.gamma(KC) * np.abs(got.astype(np.float64)).sum(1))
        bad, ratio = bad + n[0], max(ratio, n[2])
        fp, ft = gate_route(lib, xb, wb, bb, 16)
        eq += int((fp != p).sum() + (ft.view(np.uint32) != t.view(np.uint32)).sum())
        rows += 16
    report(err <= 1, "gate_parts, 40 real gates x 16 rows, chunk sums over gamma(256) sum|x w|", max=err)
    report(hip == 0, "gate_parts = gfx1151's order of the same sums (numpy), bits", differing=hip)
    report(bad == 0 and ratio <= 1 and ok_shared, "route_parts on them, band rule", rows=rows, same_set_as_fp64=same,
           unexplained=bad, weight_err_over_bound=ratio, least_margin=margin)
    report(eq == 0, "gate_route = gate_parts + route_parts, picks and weight bits", differing=eq)


def invariance(lib):
    w, b, x = layer(7)
    xb, wb, bb = Buf.of(x), Buf.of(w), Buf.of(b)
    full = gate_parts(lib, xb, wb, 16).get((16, KC, NE), np.uint32)
    ref = gate_route(lib, xb, wb, bb, 16)
    diff = 0
    scr = scratch(16)
    for rows in ROWS:
        for at in {0, 16 - rows, (16 - rows) // 2}:
            p, t = gate_route(lib, xb, wb, bb, rows, scr=scr, off=at * D * 2)
            diff += int((p != ref[0][at:at + rows]).sum() + (t.view(np.uint32) != ref[1][at:at + rows].view(np.uint32)).sum())
            y = Buf.of(x[at:at + rows])
            diff += int((gate_parts(lib, y, wb, rows).get((rows, KC, NE), np.uint32) != full[at:at + rows]).sum())
    report(diff == 0, f"row invariance, rows {ROWS} at three places", differing=diff)
    rep = 0
    for _ in range(20):
        p, t = gate_route(lib, xb, wb, bb, 16, scr=scr)
        rep += int((p != ref[0]).sum() + (t.view(np.uint32) != ref[1].view(np.uint32)).sum())
    report(rep == 0 and not scr.get(16, np.uint32).any(), "20 repeats on one scratch, its counters zero after", differing=rep)
    p, t = gate_route(lib, xb, wb, bb, 16, slots=6)
    report(np.array_equal(p, ref[0][:, :6]) and np.array_equal(t, ref[1][:, :6]), "slots 6 = the first six columns of slots 7")


def regimes(lib):
    draws = {"normal(0,1.5)": lambda n: rng.standard_normal(n) * 1.5, "U(-40,-17)": lambda n: rng.uniform(-40, -17, n),
             "U(-100,30)": lambda n: rng.uniform(-100, 30, n), "normal(-12,4)": lambda n: rng.standard_normal(n) * 4 - 12}
    for name, draw in draws.items():
        for bn, bias in (("bias N(0,.1)", rng.standard_normal(NE) * 0.1), ("layer 7's bias", W("layers.7.ffn.gate.bias|torch.float32"))):
            bias = np.asarray(bias, np.float32)
            s = (draw((256, 1, NE)) / KC + rng.standard_normal((256, KC, NE)) * 0.35).astype(np.float32)
            p, t = route_parts(lib, Buf.of(s), Buf.of(bias), 256)
            s = s.astype(np.float64)
            n = check(p, t, s.sum(1), bias, K.gamma(KC) * np.abs(s).sum(1))
            report(n[0] == 0 and n[2] <= 1 and n[3], f"route_parts logits {name}, {bn}, 256 rows", same_set=n[1], unexplained=n[0],
                   weight_err_over_bound=n[2])


def general(lib):
    """route_parts' two code paths (384 experts: a warp; else the block) and kc 0, the same logits, the same bits."""
    s = (rng.standard_normal((64, KC, NE)) * 0.4).astype(np.float32)
    bias = np.asarray(W("layers.7.ffn.gate.bias|torch.float32"), np.float32)
    lg = np.zeros((64, NE), np.float32)
    for c in s.transpose(1, 0, 2):
        lg += c
    pad = np.full((64, KC, 400), 0, np.float32)
    pad[:, :, :NE] = s
    b4 = np.concatenate([bias, np.full(16, -100, np.float32)])
    a = route_parts(lib, Buf.of(s), Buf.of(bias), 64)
    b = route_parts(lib, Buf.of(lg), Buf.of(bias), 64, kc=0)
    c = route_parts(lib, Buf.of(pad), Buf.of(b4), 64, ne=400)
    report(all(np.array_equal(a[i], v[i]) for v in (b, c) for i in range(2)), "route_parts: kc 0, and the path for other expert counts, the same bits")


def gate_logits(lib, x, w, rows, off=0):
    o = Buf(rows * NE * 4, 0xff)
    lib.run("tf_ds_card_gate_logits", (NE, (rows + 3) // 4), 128, K.GateLogits(x=x.ptr + off, w=w.ptr, lg=o.ptr, xs=XS, rows=rows))
    return o


def logits(lib):
    """gate_logits + route_parts (kc 0) on the 40 real gates; its longest chain of roundings is 15 (the HIP order's 27)."""
    e, bad, same, diff, ratio = [0.0, 0.0], 0, 0, 0, 0.0
    for l in range(40):
        w, b, x = layer(l)
        xb, wb, bb = Buf.of(x), Buf.of(w), Buf.of(b)
        ref, mag = K.bf_val(x) @ w.astype(np.float64).T, np.abs(K.bf_val(x)) @ np.abs(w.astype(np.float64)).T
        o = gate_logits(lib, xb, wb, 16)
        full = o.get((16, NE), np.float32)
        s = gate_parts(lib, xb, wb, 16).get((16, KC, NE), np.float32)
        lg = np.zeros((16, NE), np.float32)
        for c in s.transpose(1, 0, 2):
            lg += c
        e = [max(v, float((np.abs(g - ref) / (U32 * mag)).max())) for v, g in zip(e, (lg, full))]
        n = check(*route_parts(lib, o, bb, 16, kc=0), ref, b, K.gamma(15) * mag)   # 3 for eight products, 4 a thread, 5 + 3 adds
        bad, same, ratio = bad + n[0] + (not n[3]), same + n[1], max(ratio, n[2])
        if l % 8:
            continue
        for rows in ROWS:
            for at in {0, 16 - rows}:
                diff += int((gate_logits(lib, xb, wb, rows, at * D * 2).get((rows, NE), np.uint32) != full[at:at + rows].view(np.uint32)).sum())
        diff += sum(int((gate_logits(lib, xb, wb, 16).get((16, NE), np.float32) != full).sum()) for _ in range(20))
    report(e[1] <= 15 and bad == 0 and ratio <= 1, "gate_logits + route_parts, 40 real gates x 16 rows", worst_u32_of_sum_abs=e[1],
           gate_parts_worst=e[0], unexplained=bad, same_set_as_fp64=same, weight_err_over_bound=ratio)
    report(diff == 0, f"gate_logits: rows {ROWS} at two places, 20 repeats", differing=diff)


def small_terms(lib):
    """An expert ahead only by 32 tiny terms beside a large one (a chain of single adds drops them: the first gate_logits did)."""
    x, w = np.zeros((1, D)), np.zeros((NE, D), np.float16)
    x[0, 0], w[0, 0], w[1] = 64, 1, 1
    for o in (1024, 2048, 3072, 4096):
        x[0, o:o + 8] = 2.0 ** -18
    xb, wb, bb = Buf.of(K.bf_bits(x)), Buf.of(w), Buf.of(np.zeros(NE, np.float32))
    p = [route_parts(lib, gate_logits(lib, xb, wb, 1), bb, 1, kc=0)[0], route_parts(lib, gate_parts(lib, xb, wb, 1), bb, 1)[0]]
    report(all(list(q[0, :2]) == [1, 0] for q in p), "32 tiny terms beside a large one decide the first pick", picks=[list(map(int, q[0, :2])) for q in p])


def oracle(lib):
    """check() itself: the kernel's picks reversed with their weights must be refused."""
    w, b, x = layer(11)
    ref, mag = K.bf_val(x) @ w.astype(np.float64).T, np.abs(K.bf_val(x)) @ np.abs(w.astype(np.float64)).T
    p, t = route_parts(lib, gate_logits(lib, Buf.of(x), Buf.of(w), 16), Buf.of(b), 16, kc=0)
    q, u = p.copy(), t.copy()
    q[:, :TOPK], u[:, :TOPK] = p[:, TOPK - 1::-1], t[:, TOPK - 1::-1]
    good, rev = (check(*v, ref, b, K.gamma(15) * mag)[0] for v in ((p, t), (q, u)))
    report(good == 0 and rev == 16, "the check refuses reversed picks", refused=rev)


def ties(lib):
    """Experts in equal pairs and one group of eight: each pick the lowest id of its value left. Exact, both kernels."""
    bad = [0, 0]
    for trial in range(8):
        w, b, x = layer(3 + trial)
        w, b = w.copy(), b.copy()
        perm = rng.permutation(NE)
        w[perm[192:]] = w[perm[:192]]
        b[perm[192:]] = b[perm[:192]]
        w[perm[:8]], b[perm[:8]] = w[perm[0]], b.max() + 10   # eight equal ones above all others
        xb, wb, bb = Buf.of(x), Buf.of(w), Buf.of(b)
        s = gate_parts(lib, xb, wb, 16)
        lg = np.zeros((16, NE), np.float32)
        for c in s.get((16, KC, NE), np.float32).transpose(1, 0, 2):
            lg += c
        same = [np.flatnonzero((lg[r] == lg[r, perm[0]]) & (b == b[perm[0]]))[:TOPK] for r in range(16)]
        for i, (p, _) in enumerate((gate_route(lib, xb, wb, bb, 16), route_parts(lib, s, bb, 16))):
            bad[i] += sum(not np.array_equal(p[r, :TOPK], same[r]) for r in range(16))
    report(bad == [0, 0], "exact ties go to the lowest ids, best first (gate_route, route_parts)", rows=8 * 16, wrong=bad)


def hip_distance(lib):
    """Picks and weights against the same routing with aux.hip's score (CUDA emulation, two guesses at its contraction)."""
    for name in ("hip_score", "hip_score_fused"):
        for fast in (False, True):
            lb = K.Lib(name)
            picks = wts = rows = order = 0
            worst = 0
            for l in range(40):
                w, b, x = layer(l)
                bb = Buf.of(b)
                s = gate_parts(lib, Buf.of(x), Buf.of(w), 16)
                p, t = route_parts(lib, gate_logits(lib, Buf.of(x), Buf.of(w), 16), bb, 16, kc=0) if fast else route_parts(lib, s, bb, 16)
                lg = np.zeros((16, NE), np.float32)
                for c in s.get((16, KC, NE), np.float32).transpose(1, 0, 2):
                    lg += c
                o = Buf(lg.nbytes)
                src = Buf.of(lg)
                lb.run("hip_score", lg.size // 256, 256, C.c_uint64(src.ptr), C.c_uint64(o.ptr), C.c_int(lg.size))
                sc = o.get(lg.shape, np.float32)
                sel = sc + b
                for r in range(16):
                    q = np.lexsort((np.arange(NE), -sel[r]))[:TOPK]
                    tot = np.float32(0)
                    for e in q:
                        tot = np.float32(tot + sc[r, e])
                    v = np.float32(np.float32(sc[r, q] / np.float32(tot + np.float32(1e-20))) * np.float32(SCALE))
                    rows += 1
                    picks += set(q) != set(p[r, :TOPK])
                    order += not np.array_equal(q, p[r, :TOPK])
                    if np.array_equal(q, p[r, :TOPK]):
                        d = np.abs(v.view(np.int32) - t[r, :TOPK].view(np.int32))
                        wts += int((d != 0).sum())
                        worst = max(worst, int(d.max()))
            print(f"[INFO] {'gate_logits' if fast else 'gate_parts'} against HIP's sums and {name}: {rows} rows, sets differing {picks}, order differing {order}, weights differing {wts} of {rows * TOPK}, by at most {worst} ulp")


if __name__ == "__main__":
    lib = K.Lib(sys.argv[1] if len(sys.argv) > 1 else "route")
    real_gates(lib)
    invariance(lib)
    regimes(lib)
    ties(lib)
    general(lib)
    logits(lib)
    small_terms(lib)
    oracle(lib)
    hip_distance(lib)
    print("-- broken builds: each must fail")
    n = len(K.FAILS)
    real_gates(K.Lib("broken_order"))
    ties(K.Lib("broken_ties"))
    logits(K.Lib("broken_gemv"))
    caught = K.FAILS[n:]
    del K.FAILS[n:]
    report(any("gfx1151" in c for c in caught) and any("ties" in c for c in caught) and any("gate_logits" in c for c in caught), "the three broken builds were caught")
    K.finish()
