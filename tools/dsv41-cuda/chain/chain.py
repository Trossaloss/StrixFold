"""Runs one layer's card side on the real weights, step by step, against the float64 reference (ref.py).

  chain.py check  [--layers 0,2,3,20,24,30] [--rows 1,2,3,4] [--use mix,dense,attn,index,route | none] [--arch 86] [--break STEP] [--head]
  chain.py time   [--rows 1,2,3,4] ...                                   (run it under gate1/mps.sh 37 inside the timing lock)

check: every step's reference is computed from the inputs the card itself had (so one step's error cannot hide or cause the
next one's), every output is compared, and the first step past its bound is named. Then: rows 0..R-1 of the widest run must
have the bits of the narrower runs, and three repeats the same bits. A second, free-running float64 chain from the same
inputs says how far the whole layer drifts.

Inputs (no production activation was captured): layer 0 starts from real embedding rows of arbitrary token ids, with the window
its own weights make from the 128 embeddings before; that part is a true decode of those ids. Other layers: streams = embedding
rows plus noise with the output scales (svh) of the layer's wo_b and w2, equal rms; pre / post / comb from the layer's real mixing
weights on them; window, latents and index keys through the layer's (its source's) real projections, norms, RoPE and FP8 / FP4.
Routed partials: noise with w2's output scales at a third of the streams' rms."""
import argparse, json, sys, time
import numpy as np
import cuda as H
import ref as X
import steps as S
import weights as W
from ref import R as RF, bf
from weights import D, HD, RATIO

P0 = 261745                                      # positions P0 .. P0 + R - 1 (odd: row 0 closes a stored pair, rows 1 and 2 are a pair)
b16 = lambda x: np.ascontiguousarray(RF.bf16(x).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def to64(a):
    return bf(a) if a.dtype == np.uint16 else a.astype(np.float64)


class Case:
    """The inputs of layer l for 4 rows: device arrays by buffer name, and the host's view of the pools."""

    def __init__(s, st, l, tabs, seed=1):
        s.l, s.ratio = l, RATIO[l]
        g = np.random.default_rng([seed, l])
        s.lin = lambda n, k=l: X.Linear(st, k, n)
        s.cos, s.sin = (t for t in tabs[s.ratio != 0])
        pos = np.arange(P0, P0 + 4)
        M, r = 4, s.ratio
        svh = {n: st.linear(l, n)[2].astype(np.float64) for n in ("attn.wo_b", "ffn.shared_experts.w2")}
        noise = lambda n, k: (lambda y: y / np.sqrt((y * y).mean(-1, keepdims=True)))(X.fwht(g.standard_normal((n, D))) * svh[k])
        emb = lambda n: bf(st.embed(g.integers(0, 100000, n)))
        unit = lambda x: x / np.sqrt((x * x).mean(-1, keepdims=True))

        def hidden(n):
            e = emb(n)
            return e if l == 0 else unit(e) + noise(n, "attn.wo_b") + noise(n, "ffn.shared_experts.w2")
        attn_x = lambda n: X.rmsnorm(hidden(n), st.plain(l, "attn_norm.weight")).value
        a = s.a = {}
        if l == 0:
            h = np.repeat(emb(M)[:, None], 4, 1)
            pre = np.tile([1.0, 0, 0, 0], (M, 1))
            post, comb = np.zeros((M, 4)), np.zeros((M, 4, 4))
        else:
            h = np.stack([hidden(M) for _ in range(4)], 1) * (1 + .3 * g.random((M, 4, 1)))
            h = RF.bf16(h)
            pre, post, comb = (o.value for o in X.coef(h, *(st.plain(l, f"hc_ffn_{q}") for q in ("fn", "scale", "base"))))
        G = np.stack([noise(M, "ffn.shared_experts.w2") * .3, np.zeros((M, D))])
        G[1] = noise(M, "ffn.shared_experts.w2") * .2
        a.update(h=b16(h), pre=pre.astype(np.float32), post=post.astype(np.float32), comb=comb.astype(np.float32))
        s.G = G.astype(np.float32)
        # the window: the 144 positions before the round, by their ring slots
        wp = np.arange(P0 - S.RING, P0)
        wkv, kn = s.lin("attn.wkv"), st.plain(l, "attn.kv_norm.weight")
        s.ring0 = X.kv_row(wkv(wkv.rot(attn_x(S.RING)).value, "bf16").value, kn, s.cos[wp], s.sin[wp]).value[np.argsort(wp % S.RING)]
        a["ring"] = b16(s.ring0)
        a["pos"], a["slot"] = pos, pos % S.RING
        a["big"] = np.full(M, 1 << 40)
        s.vis = (pos + 1) // 2 if r == 2 else pos + 1
        a["vis"] = s.vis
        s.n = S.CTX // 2 if r == 2 else S.CTX
        if r == 2:
            gr = pos // 2
            a["gpos"], a["ctarget"] = gr * 2, np.where(pos % 2 == 1, gr, S.CTX // 2 - 1)
            a["rslot"] = pos % S.RAW
            a["gi"] = np.stack([(gr * 2) % S.RAW, (gr * 2 + 1) % S.RAW], 1)
        else:
            a["gpos"], a["ctarget"] = pos, pos
        if r:
            src = W.kv_source(l)
            cw = s.lin("attn.compressor.wkv", src)
            base = X.rmsnorm(RF.bf16(cw(cw.rot(attn_x(4096)).value, "bf16").value), st.plain(src, "attn.compressor.norm.weight")).value
            rows = RF.bf16(X.rope(base, s.cos[:4096], s.sin[:4096]).value)
            _, codes, sc, _ = X.fp4_row(rows, 16, True)
            s.tile = g.integers(0, 4096, s.n)
            a["comp"], a["comp_s"] = codes[s.tile], sc[s.tile]
            s.raw = [np.zeros((S.RAW, 512), np.float32) for _ in range(2)]
            if r == 2 and l in W.KV_SRC:
                x = attn_x(S.RAW)
                gw = s.lin("attn.compressor.wgate")
                s.raw = [cw(cw.rot(x).value).value.astype(np.float32), gw(gw.rot(x).value).value.astype(np.float32)]
                a["raw_kv"], a["raw_sc"] = s.raw
        if r and l not in W.IDX_SRC:                             # the ids the last index layer chose: any visible ones
            a["top"] = np.stack([np.sort(g.choice(int(v), 512, False)) for v in s.vis]).astype(np.int64)
        if l in W.IDX_SRC:
            ik = s.lin("attn.indexer.wk", src)
            b = ik(ik.rot(base).value, "bf16").value[s.tile]
            kn = st.plain(src, "attn.indexer.k_norm.weight")
            codes, scs = [], []
            s.keys = np.empty((s.n, 128), np.float32)
            gp = np.arange(s.n) * (2 if r == 2 else 1)
            for i in range(0, s.n, 32768):
                q = b[i:i + 32768]
                q = X.rmsnorm(q + .5 * np.sqrt((q * q).mean()) * g.standard_normal(q.shape), kn).value
                p = gp[i:i + 32768]
                v, c, e, _ = X.fp4_row(X.rope(q, s.cos[p], s.sin[p]).value, 32, False)
                s.keys[i:i + 32768] = v
                codes.append(c)
                scs.append(e)
            a["ikeys"], a["ikeys_s"] = np.concatenate(codes), np.concatenate(scs)
            if l > 20:
                last = (s.vis - 1) // 8
                a["cblk"] = np.stack([np.sort(np.append(g.choice(int(v) - 1, 2047, False), v)) for v in last]).astype(np.int32)

    def load(s, t, R):
        for k, v in s.a.items():
            t.b[k].up(v if k in ("ring", "comp", "comp_s", "ikeys", "ikeys_s", "raw_kv", "raw_sc") else v[:R])
        t.b["G"].up(s.G[:, :R])


SHAPES = dict(moe=((D,), "bf16"), h1=((4, D), "bf16"), h2=((4, D), "bf16"), pre_a=((4,), "f32"), pre_f=((4,), "f32"), post=((4,), "f32"), comb=((4, 4), "f32"), xA=((D,), "bf16"),
              xF=((D,), "bf16"), qa=((1280,), "bf16"), ykv=((512,), "bf16"), cgate=((512,), "f32"), qr=((1280,), "bf16"), xq=((1280,), "f16"), xiq=((1280,), "f16"),
              q=((32768,), "bf16"), iq=((4096,), "bf16"), iq4=((4096,), "bf16"), iw=((32,), "bf16"), lat=((512,), "bf16"), ikp=((128,), "bf16"), top=((512,), "i64"),
              cblk=((2048,), "i32"), o=((32768,), "bf16"), xb=((8192,), "f16"), u=((8192,), "bf16"), at=((D,), "f32"), pick=((7,), "i32"), wts=((7,), "f32"),
              g=((2304,), "f32"), uu=((2304,), "f32"), xd=((2304,), "f16"), xN=((D,), "bf16"), xh_head=((D,), "f16"), logits=((129280,), "f32"), tok=((), "u32"))
NP = dict(bf16=np.uint16, f16=np.float16, f32=np.float32, i64=np.int64, i32=np.int32, u32=np.uint32)


def read(t, k, R, ratio, pos=range(P0, P0 + S.MAXR)):
    """a step output by name, the first axis the rows"""
    if k == "ckv":
        return t.b[k].down((R, 512), np.uint16 if ratio == 1 else np.float32)
    if k in ("xa", "xs"):
        n = t.b[k].n // (S.MAXR * D * 2)
        return t.b[k].down((n, R, D), np.float16).transpose(1, 0, 2)
    if k == "xo":                                              # [slice, row, 4096] -> [row, 32768]
        return t.b[k].down((8, R, 4096), np.float16).transpose(1, 0, 2).reshape(R, 32768)
    if k == "s":
        return t.b["G"].down((R, D), np.float32, R * D * 4)
    if k == "ringrows":
        return np.stack([t.b["ring"].down((512,), np.uint16, int(p % S.RING) * 1024) for p in pos[:R]])
    sh, f = SHAPES[k]
    return t.b[k].down((R, *sh), NP[f])


def compare(got, o, frac=0.01):
    """a stored output against Out: finite, inside the bound, and (rounded formats) at most `frac` not the nearest value"""
    g, e = to64(got).reshape(o.exact.shape), o.exact
    if not np.isfinite(g).all():
        return dict(ok=False, why="not finite")
    err = np.abs(g - e)
    half = {"bf16": X.ulp_bf16, "f16": X.ulp_f16}.get(o.fmt)
    allow = o.bound + (0 if half is None else half(np.abs(e) + o.bound) * .5 * (1 + 2 ** -6))
    ratio = float((err / np.maximum(allow, 1e-300)).max())
    off = float((g != o.value).mean()) if o.fmt != "f32" else None
    m = dict(max_of_bound=ratio, nrmse=float(np.linalg.norm(err) / max(np.linalg.norm(e), 1e-300)), off=off)
    m["ok"] = ratio <= 1 and (off is None or frac is None or off <= max(frac, 4 / err.size))
    return m


# A step's reference: S holds the inputs (float64 views of what the card had, or of the free-running chain's values).
# Returns {output: Out, or a function of the card's raw output giving a verdict; "value:" + output: what the free chain goes on with}
class Refs:
    def __init__(s, st, c, R):
        s.st, s.c, s.R, s.l = st, c, R, c.l
        s.pos = np.asarray(c.a["pos"][:R])
        s.cs, s.sn = c.cos[s.pos], c.sin[s.pos]
        s.L = {}

    def lin(s, n):
        if n not in s.L:
            s.L[n] = s.c.lin(n)
        return s.L[n]

    def p(s, n):
        return s.st.plain(s.l, n)

    def site_out(s, I, site, xo, parts, pre_in, names, lins, xname, xhname):
        """The posted streams are re-read from the card before the rest of the site is judged."""
        h = I["h"] if site == "attn" else I["h1"]
        p = X.post(h, parts, I["post"], I["comb"]) if parts else None
        hh = I.get("after:" + xo, p.value if p else h)
        c = X.coef(hh, *(s.p(f"hc_{site}_{q}") for q in ("fn", "scale", "base")))
        x = X.collapse_norm(hh, I[pre_in], s.p(f"{site}_norm.weight"))
        xx = I.get("after:" + xname, x.value)
        rots = [s.lin(n).rot(xx) for n in lins]
        out = {xo: p} if p else {}
        out.update(zip(names, c))
        out[xname] = x
        out[xhname] = X.Out(*(np.stack([getattr(r, f) for r in rots], 1) for f in ("exact", "value", "bound")), "f16")
        return out

    def dense_names(s):
        return [n for n in ("attn.wq_a", "attn.wkv", "attn.compressor.wkv", "attn.compressor.wgate") if n in W.linears(s.l)]

    def moe_add(s, I):
        return dict(moe=X.moe_sum([I["G0"], I["s"]]))

    def mix_attn(s, I):
        parts = [I["G0"], I["s"]] if s.l else []
        o = s.site_out(I, "attn", "h1", parts, "pre", ("pre_a", "post", "comb"), s.dense_names(), "xA", "xa")
        if not s.l:
            o["value:h1"] = I["h"]
        return o

    def dense_in(s, I):
        o = {}
        for i, (n, b) in enumerate(zip(s.dense_names(), ("qa", "ykv", "ckv", "cgate"))):
            o[b] = s.lin(n)(I["xa"][:, i], "f32" if b == "cgate" or (b == "ckv" and s.c.ratio == 2) else "bf16")
        return o

    def q_kv(s, I):
        qr = X.rmsnorm(I["qa"], s.p("attn.q_norm.weight"))
        v = I.get("after:qr", qr.value)
        o = dict(qr=qr, xq=s.lin("attn.wq_b").rot(v), ringrows=X.kv_row(I["ykv"], s.p("attn.kv_norm.weight"), s.cs, s.sn))
        if s.l in W.IDX_SRC:
            o["xiq"] = s.lin("attn.indexer.wq_b").rot(v)
        return o

    def wq_b(s, I):
        e, b = s.lin("attn.wq_b").mul(I["xq"])
        v = RF.bf16(e)
        near = np.abs(np.abs(e - v) - X.ulp_bf16(e) / 2) <= b
        r = X.rope(v.reshape(s.R, 64, 512), s.cs[:, None], s.sn[:, None], np.where(near, X.ulp_bf16(e), 0).reshape(s.R, 64, 512))
        ex, bd = r.exact.reshape(s.R, -1).copy(), r.bound.reshape(s.R, -1).copy()
        plain = np.tile(np.arange(512) < 448, 64)
        ex[:, plain], bd[:, plain] = e[:, plain], b[:, plain]
        o = dict(q=X.out(ex, bd, "bf16"))
        if s.l in W.IDX_SRC:
            o["iq"] = s.lin("attn.indexer.wq_b")(I["xiq"], "bf16")
        return o

    def stored(s, x, d):
        """FP4 rows as stored: (verdict on the raw bytes, the reference's {pool row: value}). A pool row two rows of the round
        write (the open group's scratch row) is skipped: its content is whichever came last."""
        gp, tg = s.c.a["gpos"][:s.R], s.c.a["ctarget"]
        r = X.rope(x, s.c.cos[gp], s.c.sin[gp])
        bl = 16 if d == 512 else 32
        q = X.fp4_out(r, bl, d == 512)
        v, once = q.value, s.once()
        return (lambda raw: compare(s.unstore(raw, d), X.Out(v[once], v[once], q.bound[once], "step"), 0.001)), {int(tg[i]): v[i] for i in once}

    def once(s):
        tg = s.c.a["ctarget"]
        return [i for i in range(s.R) if (tg == tg[i]).sum() == 1 and tg[i] != getattr(s.c, "scratch", None)]

    def unstore(s, raw, d):
        q = raw[s.once()]
        return RF.fp4_unpack(q[:, :d // 2], q[:, d // 2:], 16 if d == 512 else 32, d == 512)

    def compress(s, I):
        kv, sc, a = I["ckv"], I.get("cgate"), s.c.a
        if s.c.ratio == 2:
            raw = [q.astype(np.float64).copy() for q in s.c.raw]
            raw[0][a["rslot"][:s.R]], raw[1][a["rslot"][:s.R]] = kv, sc
            gi = a["gi"][:s.R]
            c = X.compress2(raw[0][gi], raw[1][gi])
            near = np.abs(np.abs(c.exact - c.value) - X.ulp_bf16(c.exact) / 2) <= c.bound
            lat = X.rmsnorm(c.value, s.p("attn.compressor.norm.weight"), np.where(near, X.ulp_bf16(c.exact), 0))
        else:
            lat = X.rmsnorm(kv, s.p("attn.compressor.norm.weight"))
        j, rows = s.stored(I.get("after:lat", lat.value), 512)
        return dict(lat=lat, comp=j, comp_rows=rows)

    def index_key(s, I):
        w = s.lin("attn.indexer.wk")
        ikp = w(w.rot(I["lat"]).value, "bf16")
        ik = X.rmsnorm(I.get("after:ikp", ikp.value), s.p("attn.indexer.k_norm.weight"))
        j, rows = s.stored(I.get("after:ik", ik.value), 128)
        return dict(ikp=ikp, ik=ik, ikeys=j, ikey_rows=rows)

    def index_query(s, I):
        return dict(iq4=X.rope_qd(I["iq"].reshape(s.R, 32, 128), s.cs, s.sn), iw=X.idx_weights(I["xA"], s.p("attn.indexer.weights_proj.weight")))

    def index_top(s, I):
        keys = s.c.keys
        old = {t: keys[t].copy() for t in I.get("ikey_rows", {})}
        for t, v in I.get("ikey_rows", {}).items():
            keys[t] = v
        res, tops, blks, exact = [], [], [], []
        for r in range(s.R):
            vis = int(s.c.vis[r])
            if s.l > 20:
                bl = s.c.a["cblk"][r].astype(np.int64)
                ids = (bl[:, None] * 8 + np.arange(8)).ravel()
                ids = ids[ids < vis]
            else:
                ids = np.arange(vis)
            sc, b = X.scores(I["iq4"].reshape(s.R, 32, 128)[r], I["iw"][r], keys[ids].astype(np.float64))
            sf = sc.astype(np.float32).astype(np.float64)
            tops.append(ids[X.top_exact(sf, 512)])
            res.append((ids, sf, b))
            if s.l == 20:
                m, e = X.block_max(sf, b, vis)
                blks.append(X.top_exact(m, 2048))
                res[-1] += (m, e)
        for t, v in old.items():
            keys[t] = v

        def judge(got):
            ok, same = True, 0
            for r in range(s.R):
                ids, sf, b = res[r][:3]
                at = np.searchsorted(ids, got[r])
                if (got[r] < 0).any() or not np.array_equal(ids[np.minimum(at, ids.size - 1)], got[r]):
                    return dict(ok=False, why=f"row {r}: an id that is not a visible key")
                a, e = X.top_allowed(sf, b, 512, at)
                ok, same = ok and a, same + e
            return dict(ok=ok, why=f"{same} of {s.R} rows equal the float64 choice, the others within the scores' fp32 bound" if ok else "a key outside the bound was taken or left")

        def judge_pool(got):
            ok, same = True, 0
            for r in range(s.R):
                a, e = X.top_allowed(res[r][3], res[r][4], 2048, got[r].astype(np.int64))
                ok, same = ok and a, same + e
            return dict(ok=ok, why=f"{same} of {s.R} rows' 2,048 blocks equal the float64 choice")
        o = {"top": judge, "value:top": np.stack(tops)}
        if s.l == 20:
            o.update({"cblk": judge_pool, "value:cblk": np.stack(blks)})
        return o

    def attn(s, I):
        ring = s.c.ring0.copy()
        keys = []
        for r in range(s.R):
            ring[s.pos[r] % S.RING] = I["ringrows"][r]
        for r in range(s.R):
            k = [ring[np.arange(s.pos[r] - 127, s.pos[r] + 1) % S.RING]]          # every row's own window ends at its position
            if s.c.ratio:
                ids = I["top"][r].astype(np.int64)
                v = RF.fp4_unpack(s.c.a["comp"][ids], s.c.a["comp_s"][ids], 16, True)
                for j, t in enumerate(ids):
                    if int(t) in I.get("comp_rows", {}):
                        v[j] = I["comp_rows"][int(t)]
                k.append(v)
            keys.append(np.concatenate(k))
        o = X.attention(I["q"].reshape(s.R, 64, 512), keys, s.p("attn.attn_sink").astype(np.float64), s.cs, s.sn)
        v = I.get("after:o", o.value.reshape(s.R, -1)).reshape(s.R, 8, 4096)
        x = [s.lin(f"attn.wo_a.slice.{i}").rot(v[:, i]) for i in range(8)]
        xo = X.Out(*(np.concatenate([getattr(a, f) for a in x], 1) for f in ("exact", "value", "bound")), "f16")
        return dict(o=X.Out(o.exact.reshape(s.R, -1), o.value.reshape(s.R, -1), o.bound.reshape(s.R, -1), "bf16"), xo=xo)

    def wo_a(s, I):
        y = [s.lin(f"attn.wo_a.slice.{i}")(I["xo"][:, i * 4096:i * 4096 + 4096], "bf16") for i in range(8)]
        u = X.Out(*(np.concatenate([getattr(a, f) for a in y], 1) for f in ("exact", "value", "bound")), "bf16")
        return dict(u=u, xb=s.lin("attn.wo_b").rot(I.get("after:u", u.value)))

    def wo_b(s, I):
        return dict(at=s.lin("attn.wo_b")(I["xb"]))

    def wo_pair(s, I):
        o = s.wo_a(I)
        return {**o, "at": s.lin("attn.wo_b")(I.get("after:xb", o["xb"].value))}

    def mix_ffn(s, I):
        return s.site_out(I, "ffn", "h2", [I["at"]], "pre_a", ("pre_f", "post", "comb"), ["ffn.shared_experts.w1", "ffn.shared_experts.w3"], "xF", "xs")

    def router(s, I):
        lg, sc, dsc, sel, band, picks, wt, margin = X.route(I["xF"], s.p("ffn.gate.weight"), s.p("ffn.gate.bias"))

        def jp(got):
            for r in range(s.R):
                p = got[r, :6].astype(int)
                c = sel[r, picks[r, 5]]
                bc = band[r, picks[r, 5]]
                ok = len(set(p)) == 6 and p.min() >= 0 and p.max() < 384 and got[r, 6] == 384 and np.all(sel[r, p] >= c - band[r, p] - bc) \
                    and set(np.flatnonzero(sel[r] > c + band[r] + bc)) <= set(p)
                d = np.diff(sel[r, p])
                if not ok or np.any(d > band[r, p[1:]] + band[r, p[:-1]]):
                    return dict(ok=False, why=f"row {r}: picks {got[r]}, reference {picks[r]}")
            return dict(ok=True, why=f"{sum(np.array_equal(got[r, :6], picks[r]) for r in range(s.R))} of {s.R} rows equal in ids and order, least margin {margin.min():.2e}")

        def wref(pk):
            q = np.take_along_axis(sc, pk[:, :6].astype(int), 1)
            t, dq = q.sum(1, keepdims=True), np.take_along_axis(dsc, pk[:, :6].astype(int), 1)
            e = q / (t + 1e-20) * 1.5
            b = 1.5 * (dq / t + dq.sum(1, keepdims=True) * q / t ** 2) + 8 * X.U * e
            one = np.ones((s.R, 1))
            return X.out(np.concatenate([e, one], 1), np.concatenate([b, 0 * one], 1), "f32")
        return {"pick": jp, "value:pick": np.concatenate([picks, np.full((s.R, 1), 384)], 1), "wts": wref(I.get("after:pick", picks))}

    def shared_in(s, I):
        return {b: s.lin(f"ffn.shared_experts.{n}")(I["xs"][:, i]) for i, (n, b) in enumerate((("w1", "g"), ("w3", "uu")))}

    def act(s, I):
        a = X.swiglu(I["g"], I["uu"])
        o = s.lin("ffn.shared_experts.w2").rot(a)
        return dict(xd=X.Out(o.exact, o.value, o.bound * 1.5, "f16"))

    def shared_out(s, I):
        return dict(s=s.lin("ffn.shared_experts.w2")(I["xd"]))


ORDER = dict(moe_add=("moe",), mix_attn=("h1", "pre_a", "post", "comb", "xA", "xa"), dense_in=("qa", "ykv", "ckv", "cgate"), q_kv=("qr", "xq", "xiq", "ringrows"), wq_b=("q", "iq"),
             compress=("lat", "comp"), index_key=("ikp", "ikeys"), index_query=("iq4", "iw"), index_top=("top", "cblk"), attn=("o", "xo"), wo_a=("u", "xb"), wo_b=("at",), wo_pair=("u", "xb", "at"),
             mix_ffn=("h2", "pre_f", "post", "comb", "xF", "xs"), router=("pick", "wts"), shared_in=("g", "uu"), act=("xd",), shared_out=("s",), publish=())


def run_card(k, w, tabs, c, R, brk=None):
    """One layer at R rows on the card. Returns the steps object and {step: {output: raw array}}."""
    t = run_card.state
    for n in ("part", "cnt", "ctl", "counters", "gl", "sel", "err"):
        t.b[n].fill(0)
    c.load(t, R)
    s, raw = S.Steps(k, w, t, tabs, R), {}
    for n in (["moe_add"] if c.l and s.card("route") else []) + s.names():
        k.step = n
        if brk == n:
            spoil(t, n, c)
        getattr(s, n)()
        H.sync()
        if brk == "select" and n == "index_top":               # a wrong selection: one chosen key of row 0 left for a neighbour
            v = t.b["top"].down((512,), np.int64)
            free = np.setdiff1d(np.arange(v[200] + 1, v[200] + 4000), v)[:1]
            t.b["top"].up(np.sort(np.concatenate([np.delete(v, 200), free])))
        if n == "publish":
            raw[n] = {}
            a = t.host.a
            same = a[4096:4096 + R * D * 2].tobytes() == t.b["xF"].down((R * D * 2,), np.uint8).tobytes() and \
                a[4096 + (1 << 17):4096 + (1 << 17) + R * 28].tobytes() == t.b["pick"].down((R * 28,), np.uint8).tobytes() and \
                a[4096 + (1 << 17) + R * 28:4096 + (1 << 17) + R * 56].tobytes() == t.b["wts"].down((R * 28,), np.uint8).tobytes()
            raw[n]["host"] = np.array([same])
            continue
        raw[n] = {}
        for o in ORDER[n]:
            if o in ("comp", "ikeys"):
                d, bl = (512, 16) if o == "comp" else (128, 32)
                tg = c.a["ctarget"][:R]
                raw[n][o] = np.stack([np.concatenate([t.b[o].down((d // 2,), np.uint8, int(x) * (d // 2)), t.b[o + "_s"].down((d // bl,), np.uint8, int(x) * (d // bl))])
                                      if (c.a["ctarget"] == x).sum() == 1 else np.zeros(d // 2 + d // bl, np.uint8) for x in tg])
            elif (o == "ckv" and c.l not in W.KV_SRC) or (o == "cgate" and not (c.l in W.KV_SRC and c.ratio == 2)) or (o in ("xiq", "iq") and c.l not in W.IDX_SRC) or \
                    (o == "cblk" and c.l != 20) or (o == "h1" and c.l == 0):
                continue
            else:
                raw[n][o] = read(t, o, R, c.ratio, c.a["pos"])
                if o == "xa":
                    raw[n][o] = raw[n][o][:, :len(s.dense_names())]
    if t.b["err"].down((1,), np.uint32)[0]:
        raise SystemExit("index_score: the err flag is set (q is no fp4_qd output)")
    return s, raw


def spoil(t, step, c):
    """A deliberately broken step: one input element, moved where only this step reads it, before its launches."""
    b, n = dict(mix_attn=("comb", 4), dense_in=("xa", 2), q_kv=("ykv", 2), wq_b=("xq", 2), compress=("ckv", 4), index_key=("lat", 2), index_query=("iq", 64), index_top=("iq4", 512), moe_add=("G", 4),
                attn=("q", 64), wo_a=("xo", 2), wo_b=("xb", 2), wo_pair=("xo", 2), mix_ffn=("at", 4), router=("xF", 512), shared_in=("xs", 2), act=("g", 4), shared_out=("xd", 2))[step]
    v = t.b[b].down((n,), np.uint8)
    v[1::2] ^= 0x80 if step == "index_top" else 0x04 if n < 32 else 0x82                       # an exponent bit of the first value(s); a sign and exponent of many
    t.b[b].up(v)


def judge(st, c, R, raw):
    """Every output of a run against the reference on the card's own inputs: [(step, output, verdict)]. What a run does not
    hold (a capture lacks some) is the reference's own value for the steps after it."""
    F, I, res = Refs(st, c, R), start(c, R), []
    for n, outs in raw.items():
        if n == "publish":
            res.append((n, "host", dict(ok=bool(outs["host"][0]), why="x, picks and weights in host memory byte for byte")))
            continue
        I.update({"after:" + o: to64(v) for o, v in outs.items() if o not in ("comp", "ikeys", "top", "cblk")})
        E = getattr(F, n)(I)
        for o in ORDER[n]:
            if o in outs:
                res.append((n, o, E[o](outs[o]) if callable(E[o]) else compare(outs[o], E[o], None if o == "o" else 0.001 if E[o].fmt == "step" else 0.01)))
        for o, v in outs.items():
            I.pop("after:" + o, None)
            if o in ("comp", "ikeys"):                         # later steps read the rows the card stored
                g, tg = F.unstore(v, 512 if o == "comp" else 128), c.a["ctarget"]
                I[o[:-1] + "_rows" if o == "ikeys" else "comp_rows"] = {int(tg[i]): g[j] for j, i in enumerate(F.once())}
            else:
                I[o] = v if o in ("top", "cblk", "pick") else to64(v)
        for o, v in E.items():
            o = o.removeprefix("value:")
            if o not in outs and not callable(v):
                I[o] = v.value if isinstance(v, X.Out) else v
    return res


def start(c, R):
    I = {n: to64(c.a[n][:R]) for n in ("h", "pre", "post", "comb")}
    I["G0"], I["s"] = (c.G[i, :R].astype(np.float64) for i in (0, 1))
    if "top" in c.a:
        I["top"] = c.a["top"][:R]
    return I


def free_run(st, c, R):
    """The float64 chain alone from the same inputs: each step's correctly rounded output feeds the next."""
    F, I = Refs(st, c, R), start(c, R)
    s = S.Steps.__new__(S.Steps)
    s.l, s.src, s.k = c.l, c.l in W.KV_SRC, S.Kernels.__new__(S.Kernels)
    s.k.pair = False
    for n in S.Steps.names(s)[:-1]:
        E = getattr(F, n)(I)
        for o, v in E.items():
            if isinstance(v, X.Out):
                I[o] = v.value
            elif o.startswith("value:"):
                I[o[6:]] = v
            elif o.endswith("_rows"):
                I[o] = v
    return I


def verdict_line(m):
    if "why" in m:
        return m["why"]
    big = m["max_of_bound"] > 1e9
    return f"{'an error where none is allowed' if big else 'max error %.2f of the bound' % m['max_of_bound']}, nrmse {m['nrmse']:.1e}" + ("" if m["off"] is None else f", {100 * m['off']:.3f} % not the nearest value")



def head(st, k, dev, a):
    """The head on the last streams: collapse with the last pre, final norm, both vocabulary halves, the token."""
    w, t, R = S.LayerDev(st, None), run_card.state, max(a.rows)
    g = np.random.default_rng(5)
    # streams whose head answers are not noise: a mix of a few rows of embeddings
    h = RF.bf16(bf(st.embed(g.integers(0, 100000, 4 * R))).reshape(R, 4, D) * (1 + g.random((R, 4, 1))))
    pre = g.random((R, 4)).astype(np.float32)
    lin, res, first = X.Linear(st, None, "head"), [], None
    raws = []
    for n in list(a.rows):
        for b in ("counters", "sel"):
            t.b[b].fill(0)
        t.b["h"].up(b16(h[:n]))
        t.b["pre"].up(pre[:n])
        s = S.Steps(k, w, t, dev, n)
        for f in ("head_norm", "head_lin", "head_pick"):
            k.step = f
            getattr(s, f)()
            H.sync()
        raws.append({o: read(t, o, n, 0) for o in ("xN", "xh_head", "logits", "tok")})
    q = raws[a.rows.index(R)]
    x = X.collapse_norm(h, pre, st.norm())
    lg = lin(q["xh_head"].astype(np.float64))
    res = [("head_norm", "xN", compare(q["xN"], x)), ("head_norm", "xh", compare(q["xh_head"], lin.rot(bf(q["xN"])))), ("head_lin", "logits", compare(q["logits"], lg)),
           ("head_pick", "tok", dict(ok=bool(np.array_equal(q["tok"], q["logits"].argmax(1))), why=f"tokens {q['tok'].tolist()}, float64 argmax {lg.exact.argmax(1).tolist()}"))]
    same = all(r[o].tobytes() == q[o][:n].tobytes() for n, r in zip(a.rows, raws) for o in r)
    print(f"\nhead, {R} rows: " + ("inside its bounds" if all(m["ok"] for *_, m in res) else "PAST A BOUND") + f"; rows' bits {'the same in every run' if same else 'DIFFER between runs'}")
    for n, o, m in res:
        print(f"  {'ok  ' if m['ok'] else 'FAIL'} {n:12s} {o:9s} {verdict_line(m)}")
    w.free()
    return int(not same or not all(m["ok"] for *_, m in res))


def engram(st, k, dev, a, l):
    """The Engram projection alone: unit noise rows in, no gate and no lookup."""
    w, t, R = S.LayerDev(st, l, engram=True), run_card.state, max(a.rows)
    x = RF.bf16(np.random.default_rng(l).standard_normal((R, 6144)))
    raws = []
    for n in a.rows:
        t.b["counters"].fill(0)
        t.b["eg"].up(b16(x[:n]))
        s = S.Steps(k, w, t, dev, n)
        for f in ("engram_rot", "engram_lin"):
            k.step = f
            getattr(s, f)()
        H.sync()
        raws.append((t.b["xeg"].down((n, 6144), np.float16), t.b["yeg"].down((n, 25600), np.float32)))
    w.free()
    q, lin = raws[a.rows.index(R)], X.Linear(st, l, "engram.wkv")
    m = [compare(q[0], lin.rot(x)), compare(q[1], lin(q[0].astype(np.float64)))]
    same = all(u.tobytes() == v[:n].tobytes() for n, r in zip(a.rows, raws) for u, v in zip(r, q))
    print(f"\nengram.wkv of layer {l} ({lin.bits} bits), {R} rows: rotation {'ok' if m[0]['ok'] else 'FAIL'} {verdict_line(m[0])}; linear {'ok' if m[1]['ok'] else 'FAIL'} {verdict_line(m[1])}; "
          f"rows' bits {'the same in every run' if same else 'DIFFER between runs'}")
    return int(not (same and m[0]["ok"] and m[1]["ok"]))


def check(a):
    st = W.Store()
    k = S.Kernels(a.use, a.arch, a.pair)
    tabs, dev = {c: X.rope_tables(S.CTX, c) for c in (False, True)}, S.Tables(X)
    run_card.state = S.State()
    print(f"sm_{k.arch} code; card kernels: " + (", ".join(f"{n} {k.info[n]['commit']} ({k.info[n]['state']})" for n in k.use) or "none")
          + "; stand-ins for: " + (", ".join(n for n in S.FAMILIES if n not in k.use) or "no whole family"), flush=True)
    bad, summary, top = 0, {}, max(a.rows)
    for l in a.layers:
        t0 = time.time()
        c, w = Case(st, l, tabs), S.LayerDev(st, l)
        runs = {R: run_card(k, w, dev, c, R, a.brk)[1] for R in a.rows}
        res = judge(st, c, top, runs[top])
        first = next(((n, o, m) for n, o, m in res if not m["ok"]), None)
        kind = "window only" if RATIO[l] == 0 else f"ratio {RATIO[l]}" + (", kv source" if l in W.KV_SRC else "") + (", index" if l in W.IDX_SRC else "")
        print(f"\nlayer {l} ({kind}), {top} rows: " + (f"every step inside its bound ({len(res)} outputs)" if not first else f"FIRST STEP PAST ITS BOUND: {first[0]} ({first[1]}): {verdict_line(first[2])}"))
        for n, o, m in res:
            if a.verbose or not m["ok"]:
                print(f"  {'ok  ' if m['ok'] else 'FAIL'} {n:12s} {o:9s} {verdict_line(m)}")
            if "nrmse" in m:
                q = summary.setdefault((n, o), [0, 0, 0])
                q[:] = max(q[0], m["max_of_bound"]), max(q[1], m["nrmse"]), max(q[2], m["off"] or 0)
        # (the row that opens a group of two reads whatever the group's second raw slot holds; what it makes goes to the scratch row)
        shut = lambda o, R: np.arange(R)[c.a["ctarget"][:R] != S.CTX // 2 - 1] if c.ratio == 2 and o in ("lat", "ikp") else np.arange(R)
        diff = [f"{R} rows {n}.{o}" for R in a.rows for n in runs[R] for o in runs[R][n]
                if o != "host" and runs[R][n][o][shut(o, R)].tobytes() != runs[top][n][o][shut(o, R)].tobytes()]
        reps = 0
        for _ in range(a.repeats):
            r2 = run_card(k, w, dev, c, top, a.brk)[1]
            reps += all(r2[n][o].tobytes() == runs[top][n][o].tobytes() for n in r2 for o in r2[n])
        bad += (first is not None) + bool(diff) + (reps != a.repeats)
        f, last = free_run(st, c, top), runs[top]
        nr = lambda g, e: float(np.linalg.norm(to64(g) - e) / np.linalg.norm(e))
        print(f"  bits: the {top}-row run against runs of {a.rows} rows: {'every row the same' if not diff else 'DIFFER: ' + ', '.join(diff[:6])}; {reps} of {a.repeats} repeats identical")
        print(f"  whole layer against the free-running float64 chain: attention out {nr(last.get('wo_b', last.get('wo_pair'))['at'], f['at']):.1e}, ffn input {nr(last['mix_ffn']['xF'], f['xF']):.1e}, "
              f"shared out {nr(last['shared_out']['s'], f['s']):.1e}, {sum(len(set(x[:6]) & set(y[:6])) for x, y in zip(last['router']['pick'].astype(int).tolist(), f['pick'].astype(int).tolist()))} of {6 * top} routed experts the same"
              + (f", index ids {np.mean([len(np.intersect1d(x, y)) for x, y in zip(last['index_top']['top'], f['top'])]):.1f} of 512 the same" if "index_top" in last else "")
              + f"  [{time.time() - t0:.0f} s]", flush=True)
        w.free()
    if a.head:
        bad += head(st, k, dev, a)
        bad += sum(engram(st, k, dev, a, l) for l in W.ENGRAM)
    if not a.brk:
        print("\nworst over the layers (step, output: max error / bound, nrmse, share not the nearest value)")
        for (n, o), q in summary.items():
            print(f"  {n:12s} {o:9s} {q[0]:6.3f}  {q[1]:.1e}  {100 * q[2]:.3f} %")
        print("\nwhat ran in each step")
        for n, v in k.log.items():
            print(f"  {n:12s} " + "; ".join(v))
    print(f"card memory in use by this run {H.total / 1e9:.2f} GB")
    print("RESULT:", "FAIL" if bad else "PASS")
    return bad


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    ints = lambda s: [int(x) for x in s.split(",")]
    p.add_argument("mode", choices=("check", "time"))
    p.add_argument("--layers", type=ints, default=[0, 2, 3, 20, 24, 30])
    p.add_argument("--rows", type=ints, default=[1, 2, 3, 4])
    p.add_argument("--use", type=lambda s: [] if s == "none" else s.split(","))
    p.add_argument("--arch", type=int)
    p.add_argument("--no-pair", dest="pair", action="store_false", help="wo_a and wo_b as two launches")
    p.add_argument("--break", dest="brk")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--reps", type=int, default=9)
    p.add_argument("--head", action="store_true")
    p.add_argument("--verbose", "-v", action="store_true")
    a = p.parse_args()
    if a.mode == "time":
        import timing
        sys.exit(timing.main(a))
    sys.exit(1 if check(a) else 0)
