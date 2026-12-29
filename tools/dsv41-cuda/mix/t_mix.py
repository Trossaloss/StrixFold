"""The card's residual-state kernels (mix.cu) on real weights: error against float64 with t_hc.py's and t_basic.py's own bounds
(tools/dsv41-hip/tri), a row's bits whatever the launch, 20 repeats, hc_site against hc_row + hc_coef, the distance from the
served HIP arithmetic (hipemu.c), and broken variants that must fail.
usage: t_mix.py WEIGHTS_DIR WORK_DIR [test ...]"""
import ctypes as C
import subprocess
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

import card as K
from card import Buf

sys.path.insert(0, str(K.ROOT / "tools/dsv41-hip/tri"))
import refs as R  # noqa: E402

W, WORK = K.weights(sys.argv[1]), sys.argv[2]
D, NB, KB, WIDE, EPS, HC_EPS, ITERS = 5120, 40, 512, 20480, 1e-20, 1e-6, 20
ROWS = (1, 2, 3, 4, 6, 8, 16)
HP = Path(WORK) / "hipemu.so"
subprocess.run(["gcc", "-O2", "-mfma", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(HP), str(Path(__file__).with_name("hipemu.c")), "-lm"], check=True)
EMU = C.CDLL(str(HP))
FAILS = []


def say(ok, name, **kw):
    print("PASS" if ok else "FAIL", name, " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()), flush=True)
    if not ok:
        FAILS.append(name)
    return ok


def up(b):
    return np.asarray(b, np.uint16).view(ml_dtypes.bfloat16).astype(np.float64)


def bits(x):
    return np.asarray(x, np.float64).astype(np.float32).astype(ml_dtypes.bfloat16).view(np.uint16)


def gamma(m, u=2.0 ** -24):
    return m * u / (1 - m * u)


def ulp_bf16(a):
    a = np.abs(a)
    e = np.floor(np.log2(np.where(a > 0, a, 1.0)))
    return np.where(a > 0, np.ldexp(1.0, (np.maximum(e, -126) - 7).astype(np.int64)), 2.0 ** -133)


def rounded(got, exact, bound, ulp=ulp_bf16, near=R.bf16):
    """common.py cmp_rounded: (largest error / allowed, share not the nearest value)."""
    allow = bound + 0.5 * ulp(np.abs(exact) + bound) * (1 + 2.0 ** -6)
    e = np.abs(got - exact) / allow
    return float(np.max(np.where(np.isfinite(e), e, np.inf))), float(np.mean(got != near(exact)))


def within(got, ref, bound):
    e = np.abs(got.astype(np.float64) - ref) / np.maximum(bound, 1e-300)
    return float(np.max(np.where(np.isfinite(e), e, np.inf)))


class Site:
    """One site's weights: layer l's attention (0) or FFN (1)."""
    def __init__(s, l, ffn):
        p = f"layers.{l}.hc_{'ffn' if ffn else 'attn'}_"
        s.fn, s.scale, s.base = W(p + "fn"), W(p + "scale"), W(p + "base")
        s.nw = W(f"layers.{l}.{'ffn' if ffn else 'attn'}_norm.weight")
        s.b = [Buf.of(v) for v in (s.fn, s.scale, s.base, s.nw)]


SUH = [np.float16(np.sign(np.random.default_rng(i).standard_normal(D)) * (1 + .1 * i)) for i in range(4)]
SUH[0], SUH[1] = W("layers.3.attn.wq_a|None|None|suh"), W("layers.3.attn.wkv|None|None|suh")
SUH_B = [Buf.of(v) for v in SUH]


class State:
    """The inputs of a site, on the host: x, g [np, R, D], post, comb, pre_in."""
    def __init__(s, x, g, post, comb, pre):
        s.x, s.g, s.post, s.comb, s.pre = x, g, post, comb, pre
        s.R = x.shape[0]

    def rows(s, idx):
        return State(s.x[idx], s.g[:, idx], s.post[idx], s.comb[idx], s.pre[idx])


def launch(mod, st, site, how="site", rot=0, tap=False, inplace=False, poison=0xff):
    """One entry by hc_site ("site") or hc_row + hc_coef ("split"); every output, plus the counters."""
    r, n = st.R, st.g.shape[0]
    x = Buf.of(st.x)
    b = dict(xo=x if inplace else Buf(r * WIDE * 2, poison), post=Buf.of(st.post), comb=Buf.of(st.comb), pre_out=Buf(r * 16, poison),
             out=Buf(r * D * 2, poison), part=Buf(r * NB * 128, poison), cnt=Buf(128, 0), tap=Buf(r * 3 * D * 2, poison))
    g = [Buf.of(st.g[i]) for i in range(n)]
    ro = [Buf(r * D * 2, poison) for _ in range(rot)]
    pre = Buf.of(st.pre)
    a = K.Hc(x=x.p, xo=b["xo"].p, g=K.P4(*[v.p for v in g]), post=b["post"].p, comb=b["comb"].p, fn=site.b[0].p, scale=site.b[1].p,
             base=site.b[2].p, pre_in=pre.p, pre_out=b["pre_out"].p, nw=site.b[3].p, out=b["out"].p, part=b["part"].p,
             cnt=b["cnt"].p, tap=b["tap"].p + D * 2 if tap else 0, tap_ld=3 * D, eps=EPS, hc_eps=HC_EPS, rows=r, np=n, iters=ITERS,
             rot_s=K.P4(*[SUH_B[j].p for j in range(rot)]), rot_o=K.P4(*[v.p for v in ro]))
    mix = (r + 7) // 8 * 40
    if how == "site":
        mod.run("hc_site", mix + 5 * r, a)
    else:
        mod.run("hc_row", 5 * r, a)
        a.x = b["xo"].p if n else x.p
        mod.run("hc_coef", mix, a)
    o = dict(pre=b["pre_out"].get((r, 4), np.float32), post=b["post"].get((r, 4), np.float32), comb=b["comb"].get((r, 4, 4), np.float32),
             out=b["out"].get((r, D), np.uint16), part=b["part"].get((r, NB, 32), np.float32)[:, :, :25])
    o["xo"] = b["xo"].get((r, 4, D), np.uint16) if n else st.x
    for j in range(rot):
        o[f"rot{j}"] = ro[j].get((r, D), np.uint16)
    if tap:
        t = b["tap"].get((r, 3, D), np.uint16)
        o["tap"] = t[:, 1]
        assert (t[:, ::2] == poison * 257).all()
    assert (b["cnt"].get((32,), np.int32) == 0).all(), "a counter is not zero"
    return o


def same(a, b):
    return [k for k in a if a[k].tobytes() != b[k].tobytes()]


def walk(mod, rng, rows, sites, n, hard=False):
    """The states a round meets: the streams start as real token embeddings and pass `sites` with random partials of
    the embeddings' own size (hard: a few columns a thousand times larger, as massive activations are)."""
    e = W("embed.weight")[rng.integers(0, 129280, rows)]
    x = np.repeat(e[:, None], 4, 1)
    st = State(x, np.zeros((0, rows, D), np.float32), np.zeros((rows, 4), np.float32), np.zeros((rows, 4, 4), np.float32),
               np.tile(np.float32([1, 0, 0, 0]), (rows, 1)))
    rms = np.sqrt((up(x) ** 2).mean((1, 2)))[:, None]
    for s in sites:
        assert np.isfinite(up(st.x)).all() and np.isfinite(st.comb).all()
        yield s, st
        o = launch(mod, st, s)
        size = rms * np.exp(rng.standard_normal((rows, 1)) * .5)
        g = rng.standard_normal((n, rows, D)) * size / np.sqrt(n)
        if hard:
            g[:, :, rng.integers(0, D, 3)] *= 1000
        st = State(o["xo"], g.astype(np.float32), o["post"], o["comb"], o["pre"])


def post_sum(g):
    """The partials' fp32 sum in mix_abi.h's order."""
    return (g[0] + g[1]) + (g[2] + g[3]) if len(g) == 4 else sum(g[1:], g[0])


def check(o, st, site, worst):
    """t_hc.py's four checks of one entry; `worst` collects error / bound of each."""
    def put(k, v, frac=0.0):
        w = worst.setdefault(k, [0.0, 0.0])
        w[0], w[1] = max(w[0], v), max(w[1], frac)
    if len(st.g):
        y, xs = R.bf16(post_sum(st.g).astype(np.float64)), up(st.x)
        t1 = st.post.astype(np.float64)[:, :, None] * y[:, None]
        t2 = st.comb.astype(np.float64)[:, :, :, None] * xs[:, :, None]
        put("streams", *rounded(up(o["xo"]), t1 + t2.sum(1), gamma(5) * (np.abs(t1) + np.abs(t2).sum(1))))
    xf, fb = up(o["xo"]).reshape(-1, NB, KB), site.fn.astype(np.float64).reshape(24, NB, KB)
    put("dots", within(o["part"][:, :, :24], np.einsum("rbk,mbk->rbm", xf, fb), gamma(KB) * np.einsum("rbk,mbk->rbm", np.abs(xf), np.abs(fb))))
    ss = (xf * xf).sum(-1)
    put("sumsq", within(o["part"][:, :, 24], ss, gamma(KB) * ss))
    # sinkhorn_ref
    p = o["part"].astype(np.float64)
    rs = 1 / np.sqrt(p[:, :, 24].sum(1) / WIDE + EPS)
    mix = p[:, :, :24].sum(1) * rs[:, None]
    ref = R.hc_split_sinkhorn(mix, site.scale, site.base, 4, ITERS, HC_EPS)
    dmix = gamma(NB) * np.abs(p[:, :, :24]).sum(1) * rs[:, None] + gamma(NB + 8) * np.abs(mix)
    dev, prng = [0, 0, 0], np.random.default_rng(7)
    for t in range(16):
        sg = prng.choice([-1.0, 1.0], size=mix.shape) if t > 1 else 1.0 - 2 * t
        dev = [np.maximum(d, np.abs(a - b)) for d, a, b in zip(dev, R.hc_split_sinkhorn(mix + sg * dmix, site.scale, site.base, 4, ITERS, HC_EPS), ref)]
    for k, r, d, c in zip(("pre", "post", "comb"), ref, dev, (32, 32, 32 * ITERS)):
        put(k, within(o[k], r, 2 * d + gamma(c) * np.abs(r)))
    # collapse_norm_ref
    terms = st.pre.astype(np.float64)[:, :, None] * up(o["xo"])
    cx = terms.sum(1)
    cc = R.bf16(cx)
    ri = 1 / np.sqrt(np.mean(cc * cc, -1, keepdims=True) + EPS)
    ws = up(site.nw)
    exact = ws * cc * ri
    dc = gamma(4) * np.abs(terms).sum(1) + ulp_bf16(np.abs(cx) + gamma(4) * np.abs(terms).sum(1))
    put("out", *rounded(up(o["out"]), exact, np.abs(ws) * ri * dc + gamma(D + 8) * np.abs(exact)))
    check_rot(o, up(o["out"]), SUH, put)
    if "tap" in o:
        m = up(o["xo"])
        put("tap", *rounded(up(o["tap"]), m.mean(1), gamma(4) * np.abs(m).mean(1)))


def check_rot(o, y, suh, put):
    for j in range(4):
        if f"rot{j}" in o:
            v = (y * suh[j].astype(np.float64)).reshape(len(y), -1, 128)
            ex = (v @ R.H128.T / np.sqrt(128)).reshape(len(y), -1)
            bd = np.repeat(gamma(10) * np.abs(v).sum(-1) / np.sqrt(128), 128, -1)
            u16 = lambda a: np.maximum(ulp_bf16(a) / 8, 2.0 ** -24)  # noqa: E731  fp16: 3 more bits
            put(f"rot{j}", *rounded(o[f"rot{j}"].view(np.float16).astype(np.float64), ex, bd, u16, R.f16))


def ok_of(worst):
    # shares not nearest: t_hc.py allows 1 %; the norm's row is bf16 twice, so its collapse's rounding is in `out`'s
    return all(v[0] <= 1.0 for v in worst.values()) and worst.get("streams", [0, 0])[1] <= .01


def sites_all():
    return [Site(l, f) for l in range(40) for f in (0, 1)]


def t_accuracy(mod, sites=None, rows=ROWS, name="accuracy"):
    sites = sites or [Site(l, f) for l in (0, 1, 7, 22, 39) for f in (0, 1)]
    good = True
    for r in rows:
        w = {}
        for n in (1, 2, 3, 4):
            for hard in (False, True):
                for s, st in walk(mod, np.random.default_rng(100 * r + n), r, sites[:4] if r > 4 else sites, n, hard):
                    check(launch(mod, st, s, rot=4, tap=True), st, s, w)
        good &= say(ok_of(w), f"{name} rows={r} (error / bound, share not nearest)", **{k: f"{v[0]:.3f}/{v[1]:.1e}" for k, v in w.items()})
    return good


def t_same(mod):
    """hc_site = hc_row + hc_coef, in place too, and hc_post = their streams; a row alone, among others, 20 times."""
    s, st = list(walk(mod, np.random.default_rng(5), 16, [Site(3, 0), Site(3, 1), Site(4, 0)], 4))[-1]
    good = True
    for n in (0, 1, 2, 3, 4):
        full = State(st.x, st.g[:n], st.post, st.comb, st.pre)
        alone = [launch(mod, full.rows([i]), s, rot=2, tap=True) for i in range(16)]
        for r in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16):
            idx = np.random.default_rng(r).permutation(16)[:r]
            a = launch(mod, full.rows(idx), s, rot=2, tap=True)
            bad = [(k, int(i)) for j, i in enumerate(idx) for k in a if a[k][j].tobytes() != alone[i][k][0].tobytes()]
            b = launch(mod, full.rows(idx), s, how="split", rot=2, tap=True, inplace=n > 0, poison=0x11)
            good &= say(not bad and not same(a, b), f"rows alone = in {r} rows, site = row + coef in place, np={n}", bad=bad[:4], split=same(a, b))
    for r in ROWS:
        a = launch(mod, st.rows(list(range(r))), s, rot=4)
        rep = [same(a, launch(mod, st.rows(list(range(r))), s, rot=4)) for _ in range(20)]
        good &= say(not any(rep), f"20 repeats rows={r}", bad=[v for v in rep if v][:3])
    for r in ROWS:
        q = st.rows(list(range(r)))
        x, g = Buf.of(q.x), [Buf.of(v) for v in q.g]
        po, co = Buf.of(q.post), Buf.of(q.comb)
        mod.run("hc_post", 5 * r, K.Hc(x=x.p, xo=x.p, g=K.P4(*[v.p for v in g]), post=po.p, comb=co.p, rows=r, np=4))
        good &= say(x.get((r, 4, D), np.uint16).tobytes() == launch(mod, q, s)["xo"].tobytes(), f"hc_post in place = hc_site's streams rows={r}")
    return good


def t_hip(mod):
    """The distance from the served HIP arithmetic, both ranks' halves (np 2), one site at a time over all 80."""
    rng = np.random.default_rng(9)
    tot = {}
    F, H = C.POINTER(C.c_float), C.POINTER(C.c_uint16)
    f, h = (lambda a: a.ctypes.data_as(F)), (lambda a: a.ctypes.data_as(H))

    def emu(st, s, i, ds, de):
        po, co, pr = st.post[i].copy(), st.comb[i].copy(), np.zeros(4, np.float32)
        xo, out, part = np.zeros((4, D), np.uint16), np.zeros(D, np.uint16), np.zeros((NB, 32), np.float32)
        x = np.ascontiguousarray(st.x[i])
        g = [np.ascontiguousarray(v[i]) for v in st.g]
        nul = C.cast(None, F)
        EMU.hip_site(h(x), h(xo), f(g[0]) if g else nul, f(g[1]) if g else nul, f(po), f(co), f(s.fn), f(s.scale), f(s.base), f(st.pre[i]), f(pr),
                     h(s.nw), h(out), f(part), C.c_float(EPS), C.c_float(HC_EPS), ITERS, ds, de)
        return dict(xo=xo, out=out, part=part[:, :25], pre=pr, post=po, comb=co)
    for s, st in walk(mod, rng, 3, sites_all(), 2):
        o = launch(mod, st, s)
        for i in range(3):
            for ds, de in ((0, 0), (1, 1), (-1, -1), (1, -1)):
                e = emu(st, s, i, ds, de)
                for k in e:
                    a, b = o[k][i], e[k]
                    t = tot.setdefault((k, (ds, de)), [0, 0, 0.0])
                    t[0] += int((a.view(np.uint16 if a.dtype == np.uint16 else np.uint32) != b.view(np.uint16 if b.dtype == np.uint16 else np.uint32)).sum())
                    t[1] += a.size
                    if a.dtype != np.uint16:
                        t[2] = max(t[2], float(np.max(np.abs(a.astype(np.float64) - b) / np.maximum(np.abs(b), 1e-30))))
    good = True
    for (k, d), (bad, n, rel) in tot.items():
        must = k in ("xo", "part")
        good &= say(not (must and bad), f"HIP arithmetic, sqrt {d[0]:+d} ulp exp {d[1]:+d} ulp: {k}", differ=bad, of=n, largest_rel=rel)
    return good


def t_small(mod):
    """rmsnorm, embed_init, tap, collapse, engram_gate: float64, each row's bits alone, in place."""
    rng = np.random.default_rng(3)
    good = True

    def rows_same(f, r):
        a = f(np.arange(r))
        return all(a[k][i].tobytes() == f(np.array([i]))[k][0].tobytes() for i in range(r) for k in a) and all(not same(a, f(np.arange(r))) for _ in range(20))
    for d, key in ((1280, "layers.3.attn.q_norm.weight"), (512, "layers.3.attn.kv_norm.weight"), (5120, "norm.weight"), (128, None), (1152, None)):
        w = W(key) if key else bits(1 + .3 * rng.standard_normal(d))
        x = bits(rng.standard_normal((16, d)) * np.exp(3 * rng.standard_normal((16, 1))))
        suh = [SUH[0][:d].copy(), SUH[1][:d].copy()]

        def norm(idx, xs=d + 64):
            r = len(idx)
            pad = np.zeros((r, xs), np.uint16)
            pad[:, :d] = x[idx]
            b, wb, o, sb, ro = Buf.of(pad), Buf.of(w), Buf(r * (d + 32) * 2, 0xff), [Buf.of(v) for v in suh], [Buf(r * d * 2, 0xff) for _ in range(2)]
            mod.run("rmsnorm", r, K.Norm(x=b.p, w=wb.p, out=o.p, rot_s=K.P2(*[v.p for v in sb]), rot_o=K.P2(*[v.p for v in ro]), xs=xs, os=d + 32, eps=EPS, rows=r, d=d))
            y = o.get((r, d + 32), np.uint16)
            assert (y[:, d:] == 0xffff).all()
            return dict(out=y[:, :d], rot0=ro[0].get((r, d), np.uint16), rot1=ro[1].get((r, d), np.uint16))
        worst, put = {}, None
        def put(k, v, frac=0.0): worst[k] = (max(v, worst.get(k, (0, 0))[0]), max(frac, worst.get(k, (0, 0))[1]))  # noqa: E301,E704
        for r in ROWS:
            o = norm(np.arange(r))
            xs = up(x[:r])
            ex = up(w) * xs / np.sqrt((xs * xs).mean(-1, keepdims=True) + EPS)
            put("out", *rounded(up(o["out"]), ex, gamma(d + 8) * np.abs(ex)))
            check_rot(o, up(o["out"]), suh, put)
        good &= say(all(v[0] <= 1 and v[1] <= .01 for v in worst.values()) and rows_same(norm, 16), f"rmsnorm + 2 rotations d={d}, rows alone, repeats", **{k: f"{v[0]:.3f}/{v[1]:.1e}" for k, v in worst.items()})
    emb = Buf.of(W("embed.weight")[:4096])
    ids = rng.integers(0, 4096, 16)
    for r in ROWS:
        i, h, p = Buf.of(ids[:r].astype(np.int64)), Buf(r * WIDE * 2, 0xff), Buf(r * 16, 0xff)
        mod.run("embed_init", 5 * r, K.Embed(emb=emb.p, ids=i.p, h=h.p, pre=p.p, rows=r))
        want = np.repeat(W("embed.weight")[ids[:r]][:, None], 4, 1)
        good &= say(np.array_equal(h.get((r, 4, D), np.uint16), want) and (p.get((r, 4), np.float32) == [1, 0, 0, 0]).all(), f"embed_init rows={r}")
    x = bits(rng.standard_normal((16, 4, D)))
    pre = (rng.random((16, 4)) + 1e-6).astype(np.float32)

    def coll(name):
        def f(idx):
            r = len(idx)
            b, p, o = Buf.of(x[idx]), Buf.of(pre[idx]), Buf(r * 2 * D * 2, 0xff)
            mod.run(name, 5 * r, K.Collapse(h=b.p, pre=p.p, out=o.p, ld=2 * D, rows=r))
            y = o.get((r, 2, D), np.uint16)
            assert (y[:, 1] == 0xffff).all()
            return dict(out=y[:, 0])
        return f
    for name, p in (("tap", np.full((16, 4), .25)), ("collapse", pre.astype(np.float64))):
        t = p[:, :, None] * up(x)
        e, q = rounded(up(coll(name)(np.arange(16))["out"]), t.sum(1), gamma(4) * np.abs(t).sum(1))
        good &= say(e <= 1 and q <= .01 and rows_same(coll(name), 16), f"{name}, rows alone, repeats", err=e, not_nearest=q)
    for l in (1, 14):
        qk = (W(f"layers.{l}.engram.q_weight") * W(f"layers.{l}.engram.k_weight"))
        kv = bits(rng.standard_normal((16, 5 * D)) * .7)
        s, st = list(walk(mod, rng, 16, [Site(0, 0), Site(0, 1), Site(1, 0)], 2))[-1]
        def gate(idx, post=True, inplace=True):  # noqa: E306
            q = st.rows(idx)
            r = len(idx)
            xo = launch(mod, q, s)["xo"]
            h = Buf.of(q.x if post else xo)
            o = h if inplace else Buf(r * WIDE * 2, 0xff)
            g, po, co, k, w = [Buf.of(v) for v in q.g], Buf.of(q.post), Buf.of(q.comb), Buf.of(kv[idx]), Buf.of(qk)
            mod.run("engram_gate", r, K.Engram(h=h.p, kv=k.p, qk=w.p, out=o.p, g=K.P4(*[v.p for v in g]), post=po.p, comb=co.p, eps=EPS, rows=r, np=2 if post else 0))
            return dict(out=o.get((r, 4, D), np.uint16), xo=xo)
        e = q = 0
        for r in ROWS:
            a = gate(np.arange(r))
            good &= not same(a, gate(np.arange(r), False, False))
            hs, kvs = up(a["xo"]), up(kv[:r])
            key, val = kvs[:, :4 * D].reshape(r, 4, D), kvs[:, 4 * D:]
            rstd = 1 / np.sqrt((hs * hs).mean(-1) + EPS) / np.sqrt((key * key).mean(-1) + EPS)
            prod = hs * qk.astype(np.float64) * key
            dot = prod.sum(-1) * rstd / np.sqrt(D)
            G = lambda d: 1 / (1 + np.exp(-np.copysign(np.sqrt(np.maximum(np.abs(d), 1e-6)), d)))  # noqa: E731
            dd = gamma(D + 2) * np.abs(prod).sum(-1) * rstd / np.sqrt(D) + gamma(16) * np.abs(dot)
            dg = np.maximum(np.abs(G(dot + dd) - G(dot)), np.abs(G(dot - dd) - G(dot))) + gamma(16) * G(dot)
            t = G(dot)[..., None] * val[:, None]
            v = rounded(up(a["out"]), hs + t, np.abs(val[:, None]) * dg[..., None] + gamma(2) * (np.abs(hs) + np.abs(t)))
            e, q = max(e, v[0]), max(q, v[1])
        good &= say(good and e <= 1 and q <= .01 and rows_same(gate, 16), f"engram_gate layer {l}, the post inside = before, in place, rows alone, repeats", err=e, not_nearest=q)
    return good


def t_order(mod):
    """np 2, 3, 4 = np 1 with the partials summed beforehand in fp32, in mix_abi.h's order (the pair's for np 2 and 4)."""
    good = True
    for np_ in (2, 3, 4):
        bad, other = [], 0
        for s, st in walk(mod, np.random.default_rng(40 + np_), 3, sites_all()[::7], np_):
            g = [v.astype(np.float32) for v in st.g]
            if not g:   # (the walk's first site: nothing pending)
                continue
            y = post_sum(g)
            bad += same(launch(mod, st, s), launch(mod, State(st.x, y[None], st.post, st.comb, st.pre), s))
            if np_ == 4:
                other += int((y != ((g[0] + g[1]) + g[2]) + g[3]).sum())
        good &= say(not bad and (np_ < 4 or other > 0), f"the order of {np_} partials", bad=bad[:4], fp32_sums_another_order_changes=other)
    return good


BROKEN = {   # what a broken kernel looks like, and the test that must see it
    "the ranks' order (np 4 left to right)": (("if (np == 4) s = add4(s, add4(q.g[2], q.g[3]));", "if (np == 4) s = add4(add4(s, q.g[2]), q.g[3]);"), t_order),
    "comb transposed": (("k.c[j] = gp<const float>(comb)[row * 16 + j * 4 + s];", "k.c[j] = gp<const float>(comb)[row * 16 + s * 4 + j];"), t_accuracy),
    "one Sinkhorn round fewer": (("for (int it = 1; it < a.iters; ++it)", "for (int it = 2; it < a.iters; ++it)"), t_accuracy),
    "a tile of the dots lost": (("d[j][k] = fmaf(", "d[j][k] = k == 3 && i > 1 ? 0.f : fmaf("), t_same),
    "a row's norm before its last chunk": (("last_of(a, ROW_CNT + row, NQ, last)) return;", "last_of(a, ROW_CNT + row, NQ - 1, last)) return;"), t_same),
}


def t_arch(mod):
    """The sm_86 build run on this card: the sm_89 build's bits."""
    m86, bad = K.Module(work=WORK, arch="86"), []
    for r in ROWS:
        for s, st in walk(mod, np.random.default_rng(r), r, sites_all()[::7], 4):
            bad += same(launch(mod, st, s, rot=4, tap=True), launch(m86, st, s, rot=4, tap=True))
    return say(not bad, "sm_86 build = sm_89 build", bad=bad[:4])


def t_broken(_mod):
    global FAILS
    good = True
    for name, (edit, test) in BROKEN.items():
        keep, FAILS = FAILS, []
        m = K.Module(work=WORK, edits=[edit])
        try:
            res = test(m, [Site(0, 0), Site(0, 1), Site(1, 0)], (3,), "  broken") if test is t_accuracy else test(m)
        except AssertionError as e:   # (launch() found a counter not zero)
            res = print("  broken:", e)
        FAILS = keep
        K.ck(K.L.cuCtxSynchronize())
        good &= say(not res, f"broken variant seen: {name}")
    return good


if __name__ == "__main__":
    m = K.Module(work=WORK)
    want = sys.argv[3:]
    for t in (t_accuracy, t_same, t_small, t_hip, t_order, t_arch, t_broken):
        if not want or t.__name__ in want:
            t(m)
    print("failures:", len(FAILS), FAILS[:10])
    sys.exit(bool(FAILS))
