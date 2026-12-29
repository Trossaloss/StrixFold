#!/usr/bin/env python3
"""attn.cu against float64 (tools/dsv41-hip/tri/refs.py and t_attn.py's error bound), a row's bits at every row count
and among other rows, 20 repeats, the caches' bytes, positions and pool rows at the end of a 2,097,152-position pool, and
broken variants that must fail. Usage: test.py [86|89] [test names]. Real norms, sinks and rotations when
W/out/egpu-port-20261229/weights has them."""
import json
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

import card as C
from card import SHAPE, Buf

sys.path.insert(0, str(C.REPO / "tools/dsv41-hip/tri"))
import refs as R  # noqa: E402

ROWS = (1, 2, 3, 4, 6, 8, 16)
N = 16  # the rows every test prepares; smaller launches take the first of them
POOL = 2097152
HD, H = 512, 64
SCALE = float(np.float32(512 ** -0.5))
EPS = 1e-20
rng = np.random.default_rng(20261229)
fails, count = [], 0


def rec(what, ok, **kw):
    global count
    count += 1
    if not ok:
        fails.append(what)
    print(f"[{'PASS' if ok else 'FAIL'}] {what} " + " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()), flush=True)


def bits(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).view(np.uint16)


def val(b):
    return np.asarray(b, np.uint16).view(ml_dtypes.bfloat16).astype(np.float64)


def rand(shape, s=1.0):
    return bits(rng.standard_normal(shape) * s)


def ulp(a, p, emin):
    a = np.abs(a)
    e = np.floor(np.log2(np.where(a > 0, a, 1.0)))
    return np.where(a > 0, np.ldexp(1.0, (np.maximum(e, emin) - p).astype(int)), 2.0 ** (emin - p))


def ulp_bf16(a):
    return ulp(a, 7, -126)


def grade(got, exact, bound=None, u=ulp_bf16, frac=1e-2, rnd=R.bf16, max_ulp=1):
    """common.py's cmp_rounded: within max_ulp + half an output ulp of the exact value, or within a bound plus half an ulp; at most `frac` not nearest."""
    err = np.abs(got - exact)
    m = dict(nl2=float(np.linalg.norm(err) / np.linalg.norm(exact)), not_nearest=float(np.mean(got != rnd(exact))))
    if bound is None:
        m["max_ulp"] = float((err / u(exact)).max())
        ok = m["max_ulp"] <= max_ulp + 0.5
    else:
        m["err_over_allowed"] = float((err / (bound + 0.5 * u(np.abs(exact) + bound) * (1 + 2.0 ** -6))).max())
        ok = m["err_over_allowed"] <= 1
    return bool(ok and np.isfinite(got).all() and m["not_nearest"] <= frac), m


def ulp_f16(a):
    return ulp(a, 10, -14)


def rot_exact(v):
    """The rotation of v's 128-value blocks, and the bound of its fp32 butterflies (8 additions deep, one product)."""
    b = v.reshape(*v.shape[:-1], -1, 128)
    a = np.broadcast_to(np.abs(b).sum(-1, keepdims=True), b.shape) * gamma(9) / np.sqrt(128)
    return (b @ R.H128.T / np.sqrt(128)).reshape(v.shape), a.reshape(v.shape)


def gamma(m, u=2.0 ** -24):
    return m * u / (1 - m * u)


# ---- real tensors -----------------------------------------------------------------------------------------------------------
WD = C.W / "out/egpu-port-20261229/weights"


def real(key):
    """A tensor of rank 0 by key prefix, or None."""
    j = WD / "rank0.json"
    if not j.exists():
        return None
    for k, dt, shape, off, *_ in json.loads(j.read_text()):
        if k.startswith(key + "|"):
            t = {"bfloat16": np.uint16, "float16": np.float16, "float32": np.float32}[dt]
            return np.fromfile(WD / "rank0.bin", t, int(np.prod(shape)), offset=off).reshape(shape)
    return None


def tables(pos, theta):
    """cos, sin fp32 [POOL, 32] with only the rows used filled in."""
    out = []
    for f in (np.cos, np.sin):
        b = Buf(POOL * 32 * 4)
        for p in sorted(set(int(x) for x in np.ravel(pos))):
            b.up(row(f, p, theta), p * 128)
        out.append(b)
    return out


def row(f, p, theta):
    return f(p / theta ** (np.arange(0, 64, 2) / 64)).astype(np.float32)


def rows_of(f, pos, theta):
    return np.stack([row(f, int(p), theta) for p in pos]).astype(np.float64)


# ---- the sparse attention -----------------------------------------------------------------------------------------------------
class Attn:
    """N rows of one layer kind: rows of several streams, one window still filling, the pool's last rows picked."""

    def __init__(s, picks, theta=10000.0):
        s.picks = picks
        s.ring_size, s.streams = 144, 4
        s.q = rand((N, H, HD), 0.35)
        sk = real("layers.2.attn.attn_sink" if picks else "layers.0.attn.attn_sink")
        s.sink = sk if sk is not None else rng.standard_normal(H).astype(np.float32) * 2
        s.pos = rng.integers(200, POOL - 200, N)
        s.pos[0], s.pos[1], s.pos[2] = POOL - 1, 37, POOL - 2
        s.ring = rand((s.ring_size * s.streams, HD))
        s.rbase = rng.integers(0, s.streams, N) * s.ring_size
        s.rbase[0] = (s.streams - 1) * s.ring_size
        s.cbase = np.where(np.arange(N) % 3 == 0, POOL // 2, rng.integers(0, 1000, N))
        s.b = dict(q=Buf.of(s.q), sink=Buf.of(s.sink), pos=Buf.of(s.pos), wsrc=Buf.of(s.ring), rbase=Buf.of(s.rbase), cbase=Buf.of(s.cbase))
        s.keys = []
        ws = val(s.ring)
        for r in range(N):
            wp = np.arange(s.pos[r] - 127, s.pos[r] + 1)
            s.keys.append([ws[wp[wp >= 0] % s.ring_size + s.rbase[r]]])
        if picks:
            # 1500 pool rows: the last ones, some low ones, the rest anywhere; the pool itself is poison
            at = np.unique(np.concatenate([np.arange(POOL - 700, POOL), np.arange(2000, 2300), rng.integers(4000, POOL - 1000, 500)]))
            mag = np.exp(rng.uniform(-1, 1, (len(at), 1)) - 6 * (rng.random((len(at), 1)) < 0.05))
            deq, codes, sc = R.fp4_quant_rows(val(rand((len(at), HD))) * 0.35 * mag, 16, True)
            deq = R.bf16(deq)
            packed = R.fp4_pack(codes)
            s.b["comp"], s.b["csc"] = Buf(POOL * 256), Buf(POOL * 32)
            for i, a in enumerate(at):
                s.b["comp"].up(packed[i], int(a) * 256)
                s.b["csc"].up(sc[i], int(a) * 32)
            s.idx = np.full((N, picks), -1, np.int64)
            for r in range(N):
                ok = np.nonzero(at >= s.cbase[r])[0]
                sel = np.sort(rng.choice(ok, picks))
                if r == 0:
                    sel[-1] = len(at) - 1  # the pool's very last row
                keep = rng.random(picks) > 0.1
                s.idx[r, keep] = at[sel[keep]] - s.cbase[r]
                s.keys[r].append(deq[sel[keep]])
            s.b["idx"] = Buf.of(s.idx)
        s.keys = [np.concatenate(k) for k in s.keys]
        s.suh = np.sign(rng.standard_normal(H * HD)).astype(np.float16)
        for g in range(8):
            x = real_suh(f"layers.0.attn.wo_a.slice.{g}")
            if x is not None:
                s.suh[g * 4096:(g + 1) * 4096] = x
        s.b["suh"] = Buf.of(s.suh)
        s.b["cos"], s.b["sin"] = tables(s.pos, theta)
        s.theta = theta
        s.ref()

    def ref(s):
        """t_attn.py's attn_ref: the exact output and the bound on the fp32 / bf16-p arithmetic."""
        qs = val(s.q)
        s.exact, s.bound = np.zeros((N, H, HD)), np.zeros((N, H, HD))
        sink = s.sink.astype(np.float64)
        for r in range(N):
            K = s.keys[r]
            sc = qs[r] @ K.T * SCALE
            ds = SCALE * gamma(HD) * (np.abs(qs[r]) @ np.abs(K).T) + gamma(2) * np.abs(sc)
            m = np.maximum(sc.max(1), sink)
            p = np.exp(sc - m[:, None])
            l = p.sum(1) + np.exp(sink - m)
            s.exact[r] = (p @ K) / l[:, None]
            s.bound[r] = (2.0 ** -8 + 4 * ds.max(1)[:, None] + gamma(K.shape[0] + 8)) * ((p @ np.abs(K)) / l[:, None])

    def buf(s, name, order, heads):
        a = {"q": s.q[:, :heads], "pos": s.pos, "rbase": s.rbase, "cbase": s.cbase, "idx": getattr(s, "idx", None)}[name]
        return Buf.of(a[order])

    def run(s, k, rows, order=None, splits=None, rot=False, heads=H):
        """(out, xh) of a launch of `rows` rows (the prepared rows `order`)."""
        order = np.arange(rows) if order is None else np.asarray(order)
        b = dict(s.b)
        for n in ("q", "pos", "rbase", "cbase") + (("idx",) if s.picks else ()):
            b[n] = s.buf(n, order, heads)
        g = SHAPE["attn_part_grid"](rows, heads, s.picks)
        if splits:
            g.z = splits
        S = g.z
        pm, pl = (Buf(SHAPE["attn_pm_bytes"](rows, heads, S)) for _ in range(2))
        po, out, xh = Buf(SHAPE["attn_po_bytes"](rows, heads, S)), Buf(rows * heads * HD * 2), Buf(rows * heads * HD * 2)
        kw = dict(comp=b["comp"], csc=b["csc"], idx=b["idx"], cbase=b["cbase"], n_idx=s.picks) if s.picks else {}
        k.run("attn_part", g, q=b["q"], wsrc=b["wsrc"], pos=b["pos"], pm=pm, pl=pl, po=po, rbase=b["rbase"], ring_size=s.ring_size,
              rows=rows, heads=heads, win=128, splits=S, flags=17 | (6 if s.picks else 0), scale=SCALE, **kw)
        k.run("attn_merge", SHAPE["attn_merge_grid"](rows, heads), pm=pm, pl=pl, po=po, sink=b["sink"], out=out, cos=b["cos"], sin=b["sin"],
              pos=b["pos"], suh=b["suh"], xh=xh, rows=rows, heads=heads, splits=S, gh=8, flags=int(rot))
        return out.np((rows, heads, HD), np.uint16), xh.np((heads // 8, rows, 8, HD), np.uint16) if rot else None

    def triton(s, t, rows):
        """The served Triton kernels' CUDA build on the same rows (8 splits), merged without the rotation's RoPE undone."""
        pm, pl = (Buf(rows * H * 8 * 4) for _ in range(2))
        po, out, xh = Buf(rows * H * 8 * 2048), Buf(rows * H * HD * 2), Buf(rows * H * HD * 2)
        b, p = s.b, s.b["ring" if "ring" in s.b else "wsrc"]
        kw = dict(COMP=b["comp"], CSC=b["csc"], IDX=b["idx"]) if s.picks else dict(COMP=p, CSC=p, IDX=b["pos"])
        t.run("attnc" if s.picks else "attnw", (rows, 4, 8), Q=b["q"], WSRC=b["wsrc"], WLO=Buf(8, 0), POS=b["pos"], PM=pm, PL=pl, PO=po,
              SINK=b["sink"], OUT=out, scale=SCALE, ring_size=s.ring_size, n_idx=s.picks, RBASE=b["rbase"], CBASE=b["cbase"], **kw)
        t.run("merge", (rows, 64, 1), PM=pm, PL=pl, PO=po, SINK=b["sink"], OUT=out, COS=b["cos"], SIN=b["sin"], POS=b["pos"],
              SUH=b["suh"], XH=xh, rows=rows)
        return out.np((rows, H, HD), np.uint16), xh.np((8, rows, 8, HD), np.uint16)


def real_suh(p):
    j = WD / "rank0.json"
    if not j.exists():
        return None
    for k, dt, shape, off, *_ in json.loads(j.read_text()):
        if k.startswith(p + "|") and k.endswith("|suh"):
            return np.fromfile(WD / "rank0.bin", np.float16, shape[0], offset=off)
    return None


def attn_ok(d, got, rows):
    ok, m = grade(val(got), d.exact[:rows], d.bound[:rows], frac=1.0)
    return ok and m["nl2"] <= 4e-3, m


def dist(a, b):
    a, b = val(a), val(b)
    return dict(differ=float(np.mean(a != b)), nl2=float(np.linalg.norm(a - b) / np.linalg.norm(b)))


def t_attn(k, arch):
    try:
        tri = C.Triton(arch)
    except FileNotFoundError:
        tri = None
    for picks in (0, 512, 500, 40):
        d = Attn(picks)
        tag = f"attn picks={picks}"
        full, xfull = d.run(k, N, rot=True)
        plain, _ = d.run(k, N)
        ok, m = attn_ok(d, plain, N)
        rec(f"{tag} rows={N} vs float64", ok, **m)
        # merge: the inverse RoPE and wo_a's rotation of the plain merge's row
        ex = val(plain)
        c, s = (rows_of(f, d.pos, d.theta)[:, None, :] for f in (np.cos, np.sin))
        ex[..., -64:] = R.rope_pairs(ex[..., -64:], c, s, True)
        ok, m = grade(val(full), ex, bound=np.abs(ex) * 0 + 2.0 ** -21 * np.abs(val(plain)).max(-1, keepdims=True))
        rec(f"{tag} merge's RoPE", ok and np.array_equal(full[..., :-64], plain[..., :-64]), **m)
        w, bd = rot_exact(val(full) * d.suh.reshape(H, HD))
        w, bd = (z.reshape(N, 8, 8, HD).transpose(1, 0, 2, 3) for z in (w, bd))
        ok, m = grade(xfull.view(np.float16).astype(np.float64), w, bd, u=ulp_f16, rnd=R.f16)
        rec(f"{tag} wo_a rotation", ok, **m)
        same = True
        for n in ROWS:
            o, x = d.run(k, n, rot=True)
            same &= np.array_equal(o, full[:n]) and np.array_equal(x, xfull[:, :n])
            # the same rows among others, in another order
            order = rng.permutation(N)[:n]
            o, x = d.run(k, n, order, rot=True)
            same &= np.array_equal(o, full[order]) and np.array_equal(x, xfull[:, order])
        rec(f"{tag} a row's bits at rows {ROWS} and in other launches", bool(same))
        if picks in (0, 512):
            rec(f"{tag} 20 repeats", all(np.array_equal(d.run(k, 4, rot=True)[1], xfull[:, :4]) for _ in range(20)))
            half, _ = d.run(k, 3, rot=True, heads=32)
            rec(f"{tag} heads=32 is the first half of 64", np.array_equal(half, full[:3, :32]))
            e8, _ = d.run(k, N, splits=8)
            print(f"       {tag}: against 8 splits (aux_attn.hip's partition) {dist(plain, e8)}; 8 splits vs float64 {attn_ok(d, e8, N)[1]}")
            if tri:
                o, x = d.triton(tri, N)
                back = val(o)[..., :-64]
                print(f"       {tag}: against the served Triton kernels on CUDA {dist(full, o)}; Triton vs float64 nl2 "
                      f"{np.linalg.norm(back - d.exact[..., :-64]) / np.linalg.norm(d.exact[..., :-64]):.3g}")


BROKEN = {
    "oldest window key dropped": [("win_ok = wp >= 0;", "win_ok = wp >= 0 && !(split == 0 && key == 0);")],
    "alpha not applied": [("            if (it > 0) {", "            if (it > 99) {")],
    "pool row in 16 bits of thousands": [("const int64_t at = row[i] + cb;", "const int64_t at = (row[i] + cb) & 0xFFFFF;")],
    "last pick chunk skipped": [("(n_idx + CH - 1) / CH;", "(n_idx + CH - 1) / CH - 1;")],
}


def t_attn_broken(k, arch):
    ds = Attn(0), Attn(512)
    for i, (what, edit) in enumerate(BROKEN.items()):
        d = ds[i > 0]
        C.build(f"broken{i}-", edit, (arch,))
        o, _ = d.run(C.Card(C.WORK / f"broken{i}-{arch}.cubin"), N)
        ok, m = attn_ok(d, o, N)
        rec(f"attn control must fail: {what}", not ok, **m)


# ---- norms ------------------------------------------------------------------------------------------------------------------------
def norm_exact(x, w):
    return w * x / np.sqrt(np.mean(x * x, -1, keepdims=True) + EPS)


def f32(x):
    return np.asarray(x, np.float64).astype(np.float32).astype(np.float64)


def rope_f32(x, c, s):
    """rope_pair's own roundings: re = fma(e, c, -(o s)), im = fma(e, s, o c)."""
    o = x.copy()
    e, d = x[..., -64::2], x[..., -63::2]
    o[..., -64::2], o[..., -63::2] = R.bf16(f32(e * c - f32(d * s))), R.bf16(f32(e * s + f32(d * c)))
    return o


def wt(key, n, scale):
    v = real(key)
    return v if v is not None else rand((n,), scale)


def t_q_kv_norm(k, arch):
    C.build("noquant-", [("x[j] = __fmul_rn(e4m3_rt(fminf(fmaxf(__fdiv_rn(x[j], s), -448.0f), 448.0f)), s);", "x[j] = x[j];")], (arch,))
    noq = C.Card(C.WORK / f"noquant-{arch}.cubin")
    x, y = rand((N, 1280)), rand((N, 512), 3.0) 
    y[1] = bits(val(y[1]) * 1e-7)
    y[2] = 0
    w, wk = wt("layers.2.attn.q_norm.weight", 1280, 0.3), wt("layers.2.attn.kv_norm.weight", 512, 0.4)
    su = [np.sign(rng.standard_normal(1280)).astype(np.float16) for _ in range(2)]
    for i, p in enumerate(("layers.2.attn.wq_b", "layers.2.attn.indexer.wq_b")):
        v = real_suh(p)
        su[i] = v if v is not None else su[i]
    pos = rng.integers(0, POOL, N)
    pos[0] = POOL - 1
    slots = rng.permutation(576)[:N]
    slots[3], slots[0] = -1, 575
    ring0 = rand((576, 512))
    cos, sin = tables(pos, 10000.0)
    wb, wkb, sb = Buf.of(w), Buf.of(wk), [Buf.of(v) for v in su]

    def run(kk, order, nrot=2):
        n = len(order)
        o, h0, h1, ko, ring = Buf(n * 2560), Buf(n * 2560), Buf(n * 2560), Buf(n * 1024), Buf.of(ring0)
        kk.run("q_kv_norm", SHAPE["q_kv_norm_grid"](n), x=Buf.of(x[order]), w=wb, out=o, s0=sb[0], h0=h0, s1=sb[1] if nrot == 2 else 0,
               h1=h1 if nrot == 2 else 0, y=Buf.of(y[order]), wk=wkb, cos=cos, sin=sin, pos=Buf.of(pos[order]), kout=ko, ring=ring,
               slots=Buf.of(slots[order]), xs=1280, rows=n, eps=EPS)
        return [o.np((n, 1280), np.uint16), h0.np((n, 1280), np.uint16), h1.np((n, 1280), np.uint16), ko.np((n, 512), np.uint16), ring.np((576, 512), np.uint16)]

    full = run(k, np.arange(N))
    ok, m = grade(val(full[0]), norm_exact(val(x), val(w)))
    rec("q_kv_norm q's norm vs float64", ok, **m)
    for i in range(2):
        ok, m = grade(full[1 + i].view(np.float16).astype(np.float64), *rot_exact(val(full[0]) * su[i]), u=ulp_f16, rnd=R.f16)
        rec(f"q_kv_norm rotation {i}", ok, **m)
    pre = val(run(noq, np.arange(N))[3])
    nz = np.arange(N) != 2
    n = R.bf16(norm_exact(val(y), val(wk)))
    e = n.copy()
    e[..., -64:] = R.rope_pairs(n[..., -64:], rows_of(np.cos, pos, 10000.0), rows_of(np.sin, pos, 10000.0))
    ok, m = grade(pre[nz], e[nz], max_ulp=2)
    rec("q_kv_norm window KV before FP8 vs float64", ok, **m)
    rec("q_kv_norm FP8 step exact", np.array_equal(full[3], bits(R.fp8_qd_blocks(pre, 32))), differ=int((full[3] != bits(R.fp8_qd_blocks(pre, 32))).sum()))
    want = ring0.copy()
    for r in range(N):
        if slots[r] >= 0:
            want[slots[r]] = full[3][r]
    rec("q_kv_norm ring bytes (only the rows named)", np.array_equal(full[4], want))
    same = True
    for c in ROWS:
        for order in (np.arange(c), rng.permutation(N)[:c]):
            g = run(k, order)
            same &= all(np.array_equal(g[i], full[i][order]) for i in range(4))
    rec(f"q_kv_norm a row's bits at rows {ROWS} and in other launches", bool(same))
    g = run(k, np.arange(4), 1)
    rec("q_kv_norm one rotation (no index layer)", all(np.array_equal(g[i], full[i][:4]) for i in (0, 1, 3)) and (g[2] == 0xFDFD).all())
    rec("q_kv_norm 20 repeats", all(all(np.array_equal(a, b) for a, b in zip(run(k, np.arange(N)), full)) for _ in range(20)))
    try:
        t = C.Triton(arch)
    except FileNotFoundError:
        return
    b = [Buf(N * 2560) for _ in range(3)] + [Buf(N * 1024), Buf.of(ring0)]
    t.run("qkvi", (N, 4, 1), X=Buf.of(x), xs=1280, W=wb, OUT=b[0], os_=1280, eps=EPS, S0=sb[0], H0=b[1], S1=sb[1], H1=b[2], Y=Buf.of(y), WK=wkb,
          COS=cos, SIN=sin, POS=Buf.of(pos), KOUT=b[3], RING=b[4], SLOT_OF=Buf.of(slots), ring_size=144)
    g = [b[0].np((N, 1280), np.uint16), b[1].np((N, 1280), np.uint16), b[2].np((N, 1280), np.uint16), b[3].np((N, 512), np.uint16), b[4].np((576, 512), np.uint16)]
    print("       q_kv_norm: values that differ from the served Triton kernel on CUDA (q norm, h0, h1, KV, ring):", [int((a != c).sum()) for a, c in zip(g, full)])


# ---- the compressor's stores ----------------------------------------------------------------------------------------------------
def t_kv_store(k, arch):
    for name, d, ratio, theta in (("ratio 1", 512, 1, 160000.0), ("ratio 2", 512, 2, 160000.0), ("index key", 128, 1, 160000.0)):
        blk, e4 = (16, True) if d == 512 else (32, False)
        w = wt("layers.2.attn.compressor.norm.weight" if d == 512 else "layers.2.attn.indexer.k_norm.weight", d, 0.4)
        # rows of two streams: consecutive positions, each stream its raw ring (64 rows) and pool extent
        stream = np.arange(N) % 2
        base = np.array([0, POOL // 2])[stream]
        p = np.array([1001, POOL // ratio - 9 if ratio == 1 else POOL - 17])[stream] + np.arange(N) // 2
        if ratio == 2:
            gpos, rslot = p // 2 * 2, stream * 64 + p % 64
            gi = np.stack([stream * 64 + (p // 2 * 2) % 64, stream * 64 + (p // 2 * 2 + 1) % 64], 1)
            done = p % 2 == 1
            target = np.where(done, base // 2 + p // 2 - np.where(stream == 1, POOL // 2, 0) + 0, 0)
            target = np.where(stream == 1, POOL - 40 + np.arange(N), 5000 + np.arange(N))
            kv, gate = rng.standard_normal((2, N, d)).astype(np.float32) * np.float32(3)
            rk0, rs0 = rng.standard_normal((2, 128, d)).astype(np.float32) * np.float32(3)
            gate[5] *= 30  # one-sided softmaxes
        else:
            gpos, target = p, np.where(stream == 1, POOL - 1 - np.arange(N), 5000 + np.arange(N))
            kv = rand((N, d), 3.0)
            kv[4] = bits(val(kv[4]) * 1e-9)
            kv[7, :blk] = 0
        cos, sin = tables(gpos, theta)
        wb = Buf.of(w)
        codes, scales = Buf(POOL * (d // 2)), Buf(POOL * (d // blk))

        def run(order, kk=k, watch=True):
            n = len(order)
            lat = Buf(n * d * 2)
            kw, rk, rs = {}, None, None
            if ratio == 2:
                rk, rs = Buf.of(rk0), Buf.of(rs0)
                kw = dict(gate=Buf.of(gate[order]), raw_kv=rk, raw_score=rs, rslot=Buf.of(rslot[order]), gi=Buf.of(gi[order]))
            codes.fill(0xEE)
            scales.fill(0xEE)
            kk.run("kv_store", SHAPE["kv_store_grid"](n, d), kv=Buf.of(kv[order]), w=wb, lat=lat, cos=cos, sin=sin, gpos=Buf.of(gpos[order]), codes=codes,
                   scales=scales, target=Buf.of(target[order]), rows=n, d=d, flags=2 if ratio == 2 else 0, eps=EPS, **kw)
            c = np.stack([codes.np((d // 2,), np.uint8, int(t) * (d // 2)) for t in target[order]])
            s = np.stack([scales.np((d // blk,), np.uint8, int(t) * (d // blk)) for t in target[order]])
            return lat.np((n, d), np.uint16), c, s, rk and rk.np((128, d), np.float32), rs and rs.np((128, d), np.float32)

        lat, c, s, rk, rs = full = run(np.arange(N))
        # nothing else in the pool written: count the bytes that are not the fill
        host = codes.np((POOL, d // 2), np.uint8)
        touched = np.nonzero((host != 0xEE).any(1))[0]
        rec(f"kv_store {name}: only the target rows of the pool written", np.array_equal(np.sort(target), touched), last=int(touched[-1]))
        if ratio == 2:
            wk, ws = rk0.copy(), rs0.copy()
            wk[rslot], ws[rslot] = kv, gate
            rec(f"kv_store {name}: raw rings' bytes", np.array_equal(rk, wk) and np.array_equal(rs, ws))
            a, b = wk[gi].astype(np.float64), ws[gi].astype(np.float64)
            pr = np.exp(b - b.max(1, keepdims=True))
            pr /= pr.sum(1, keepdims=True)
            src_ex, src_bound = (a * pr).sum(1), gamma(16) * np.abs(a * pr).sum(1)
            # tf_ds_compress2_kernel (dsv41_torch.cu) on the gathered rows: the bytes the norm must start from
            comp = compress2(a.astype(np.float32), b.astype(np.float32), d)
            ok, m = grade(val(comp), src_ex, src_bound)
            rec(f"kv_store {name}: compress2 (dsv41_torch.cu) vs float64", ok, **m)
            x = val(comp)
        else:
            x = val(kv)
        ok, m = grade(val(lat), norm_exact(x, val(w)))
        rec(f"kv_store {name}: normed row vs float64", ok, **m)
        c64, s64 = rows_of(np.cos, gpos, theta), rows_of(np.sin, gpos, theta)
        roped = rope_f32(val(lat), c64, s64)
        ex = val(lat)
        ex[..., -64:] = R.rope_pairs(ex[..., -64:], c64, s64)
        rec(f"kv_store {name}: RoPE's roundings vs float64", bool((roped != R.bf16(ex)).mean() < 1e-2), not_nearest=float((roped != R.bf16(ex)).mean()))
        _, cw, sw = R.fp4_quant_rows(roped, blk, e4)
        rec(f"kv_store {name}: the pool's bytes", np.array_equal(c, R.fp4_pack(cw)) and np.array_equal(s, sw), codes=int((c != R.fp4_pack(cw)).sum()), scales=int((s != sw).sum()))
        same = True
        for n in ROWS:  # a window's rows come in position order: the first n, and one row alone with its group stored before
            g = run(np.arange(n))
            mask = np.ones(n, bool) if ratio == 1 else np.array([(gi[r] == rslot[:n, None]).any(0).sum() == (gi[r] == rslot[:, None]).any(0).sum() for r in range(n)])
            same &= all(np.array_equal(g[i][mask], full[i][:n][mask]) for i in range(3))
        rec(f"kv_store {name}: a row's bits at rows {ROWS}", bool(same))
        if ratio == 2:
            r = 3  # position p odd or even; its partner row's projections already in the ring, as an earlier round left them
            r = next(i for i in range(N) if p[i] % 2 == 1 and i >= 2)
            q = next(i for i in range(N) if stream[i] == stream[r] and p[i] == p[r] - 1)
            rk0, rs0 = rk0.copy(), rs0.copy()
            rk0[rslot[q]], rs0[rslot[q]] = kv[q], gate[q]
            g = run(np.array([r]))
            rec(f"kv_store {name}: a pair split over two rounds, the same bytes", all(np.array_equal(g[i][0], full[i][r]) for i in range(3)))
        rec(f"kv_store {name}: 20 repeats", all(all(np.array_equal(a, b) for a, b in zip(run(np.arange(4))[:3], run(np.arange(4))[:3])) for _ in range(10)))


_torch = None


def compress2(kv, sc, d):
    global _torch
    import subprocess
    if _torch is None:
        o = C.WORK / "dsv41_torch89.cubin"
        subprocess.run(["nvcc", "-O3", "--fmad=false", "--ftz=false", "-std=c++20", "-cubin", "-gencode", "arch=compute_86,code=sm_86",
                        str(C.REPO / "zig/kernels/cuda/dsv41_torch.cu"), "-o", str(o)], check=True)
        _torch = C.Module(o)
    n = len(kv)
    out = Buf(n * d * 2)
    kb, sb = Buf.of(kv), Buf.of(sc)
    C.launch(_torch.fn("tf_ds_compress2_kernel"), ((n * d + 255) // 256, 1, 1), 256, [C.U(kb.p), C.U(sb.p), C.U(out.p), C.ct.c_int(n), C.ct.c_int(d)])
    return out.np((n, d), np.uint16)


def t_rope(k, arch):
    x = rand((N, 32, 128), 2.0)
    x[1, 3, 32:64] = 0
    x[2] = bits(val(x[2]) * 1e-12)
    pos = rng.integers(0, POOL, N)
    pos[0] = POOL - 1
    cos, sin = tables(pos, 160000.0)
    c, s = rows_of(np.cos, pos, 160000.0)[:, None, :], rows_of(np.sin, pos, 160000.0)[:, None, :]

    def qd(order):
        out = Buf(len(order) * 8192)
        k.run("rope_qd", SHAPE["rope_qd_grid"](len(order)), x=Buf.of(x[order]), out=out, cos=cos, sin=sin, pos=Buf.of(pos[order]), rows=len(order))
        return out.np((len(order), 32, 128), np.uint16)

    full = qd(np.arange(N))
    roped = rope_f32(val(x), c, s)
    ex = val(x)
    ex[..., -64:] = R.rope_pairs(ex[..., -64:], c, s)
    deq, _, _ = R.fp4_quant_rows(roped.reshape(-1, 128), 32, False)
    rec("rope_qd vs the reference's FP4 of the roped rows (exact)", np.array_equal(val(full).reshape(-1, 128), R.bf16(deq)),
        rope_not_nearest=float((roped != R.bf16(ex)).mean()))
    rec(f"rope_qd a row's bits at rows {ROWS}", all(np.array_equal(qd(o), full[o]) for n in ROWS for o in (np.arange(n), rng.permutation(N)[:n])))
    rec("rope_qd 20 repeats", all(np.array_equal(qd(np.arange(N)), full) for _ in range(20)))
    for h, hd, inv in ((64, 512, 0), (32, 512, 1), (1, 128, 0), (32, 128, 0)):
        x2 = rand((N, h, hd), 2.0)
        b = Buf.of(x2)
        k.run("rope_heads", SHAPE["rope_heads_grid"](N, h, 64), x=b, cos=cos, sin=sin, pos=Buf.of(pos), rows=N, h=h, hd=hd, rd=64, flags=inv)
        g, v = val(b.np((N, h, hd), np.uint16)), val(x2)
        e = v.copy()
        e[..., -64:] = R.rope_pairs(v[..., -64:], c, s, bool(inv))
        bd = np.zeros_like(v)
        bd[..., -64:] = np.repeat(np.sqrt((v[..., -64:].reshape(N, h, 32, 2) ** 2).sum(-1)), 2, -1) * 8 * 2.0 ** -24
        ok, m = grade(g, e, bd)
        rec(f"rope_heads h={h} hd={hd} inverse={inv} vs float64", ok and np.array_equal(g[..., :-64], v[..., :-64]), **m)


if __name__ == "__main__":
    a = sys.argv[1:]
    arch = int(a.pop(0)) if a and a[0].isdigit() else 89
    tests = {n: f for n, f in globals().items() if n.startswith("t_")}
    C.build(f"t{'-'.join(a)}-", None, (arch,))
    k = C.Card(C.WORK / f"t{'-'.join(a)}-{arch}.cubin")
    for n in a or tests:
        tests[n](k, arch)
    print(f"sm_{arch}: {count} checks, {len(fails)} failed {fails}")
    sys.exit(bool(fails))
