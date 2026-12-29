"""One layer's card side on the GPU, step by step: buffers, and each step's launches in two forms, the card kernels
(egpu-cuda-<name> snapshots, args and grids from their headers) and the stand-ins (gate 1's Triton cubins, the repository's
dsv41_ops / dsv41_torch, standin.cu). Both forms read and write the same buffers, so any step can be either."""
import ctypes as C, json
import numpy as np
import cuda as H
import weights as W
from build import GATE1, OUT
from weights import D, HD, HEADS, RATIO

I, L_, F = C.c_int32, C.c_int64, C.c_float
BF16, F16, F32 = 1, 0, 2
EPS, HC_EPS, SCALE = 1e-20, 1e-6, 0.04419417382415922
FAMILIES = ("mix", "dense", "attn", "index", "route")
CTX, RING, RAW, MAXR = 262144, 144, 64, 4


class Kernels:
    """use: the families whose card kernels run; the rest are stand-ins."""

    def __init__(s, use=None, arch=None, pair=True):
        arch = arch or min(89, H.attr(75) * 10 + H.attr(76))
        s.arch = 89 if arch >= 89 else 86
        s.info = json.loads((OUT / "built.json").read_text())
        s.m = {n: H.Module(OUT / f"{n}.{s.arch}.cubin") for n in ("standin", "dsv41_ops", "dsv41_torch")}
        have = [n for n in FAMILIES if (OUT / f"{n}.{s.arch}.cubin").exists()]
        s.use = [n for n in FAMILIES if n in (have if use is None else use)]
        for n in s.use:
            s.m[n] = H.Module(OUT / f"{n}.{s.arch}.cubin")
        base = OUT / "src"
        card = "zig/kernels/cuda/dsv41_card"
        s.S = H.structs(base / "dense/zig/kernels/hip/dsv41/abi.h", base / f"dense/{card}/dense.h", base / f"mix/{card}/mix_abi.h", base / f"attn/{card}/attn.h",
                        base / f"route/{card}/route.h", base / f"index/{card}/index_abi.h")
        s.shim = C.CDLL(str(OUT / "shim.so"))
        s.tri = {}
        for d in (GATE1 / "tri", OUT / "tri"):
            for line in (d / "manifest.txt").read_text().splitlines():
                a, nm, sym, nw, sh, *args = line.split()
                if int(a) == s.arch:
                    s.tri[nm] = [d / a / f"{nm}.cubin", sym, int(nw) * 32, int(sh), [x.split(":")[1] for x in args]]
        s.log = {}                                            # step -> the kernels it launched
        s.step = None
        s.pair = pair and "dense" in s.use and s.m["dense"].has("tf_ds_card_glinear_pair_k10")     # wo_a and wo_b in one launch

    def note(s, what):
        s.log.setdefault(s.step, [])
        if what not in s.log[s.step]:
            s.log[s.step].append(what)

    def T(s, nm, grid, *v):
        k = s.tri[nm]
        if not hasattr(k[0], "fn"):
            k[0] = H.Module(k[0])
        assert len(v) == len(k[4]), (nm, len(v), len(k[4]))
        a = [C.c_uint64(int(x)) if t[0] == "*" else I(int(x)) if t == "i32" else F(x) for x, t in zip(v, k[4])]
        H.launch(k[0].fn(k[1]), grid, k[2], a + [C.c_uint64(0)] * 2, k[3], nm)
        s.note(f"stand-in tri:{nm}")

    def run(s, mod, name, grid, block, *args, shared=0):
        H.launch(s.m[mod].fn(name), grid, block, args, shared, name)
        s.note(f"{name} [{mod} {s.info[mod]['commit']}{'+' if s.info[mod]['state'] == 'dirty' else ''}]" if mod in s.info else f"stand-in {name}")

    def struct(self, name, /, **kw):
        a = self.S[name]()
        for k, v in kw.items():
            if isinstance(v, (list, tuple)):
                for i, x in enumerate(v):
                    getattr(a, k)[i] = x
            else:
                setattr(a, k, v)
        return a

    def geo(s, fn, *a):
        o = (C.c_uint32 * 4)()
        getattr(s.shim, fn)(*a, o)
        return tuple(o[:3]), o[3]


class LayerDev:
    """A layer's weights on the card (l None: the head; engram: only that layer's Engram projection)."""

    def __init__(s, st, l, engram=False):
        s.l, s.b = l, []
        up = lambda a: (s.b.append(H.of(a)), s.b[-1].p)[1]
        s.lin = {}
        for n in (["head"] if l is None else W.linears(l)):
            if (n == "engram.wkv") != engram:
                continue
            tr, suh, svh, K, N, b = st.linear(l, n)
            s.lin[n] = dict(T=up(W.strips(tr)), suh=up(suh), svh=up(svh), K=K, N=N, K2=2 * b)
        if l is None:
            s.nw = up(st.norm())
            return
        if engram:
            return
        s.p = {n: up(st.plain(l, n)) for n in W.plain(l) if not n.startswith("engram")}
        if l in W.IDX_SRC:
            s.p["wproj"] = up(st.plain(l, "attn.indexer.weights_proj.weight").astype(np.float16))
        s.woa_suh = up(np.concatenate([st.linear(l, f"attn.wo_a.slice.{i}")[1] for i in range(8)]))

    def free(s):
        for b in s.b:
            b.free()


class Tables:
    def __init__(s, ref, n=CTX):
        s.b = {c: [H.of(t) for t in ref.rope_tables(n, c)] for c in (False, True)}

    def __call__(s, ratio):
        return [b.p for b in s.b[ratio != 0]]


class State:
    """The buffers of a group of R rows (sized for MAXR)."""

    def __init__(s, pools=True):
        M = MAXR
        n = dict(h=M * 4 * D * 2, h1=M * 4 * D * 2, h2=M * 4 * D * 2, G=2 * M * D * 4, pre=M * 16, pre_a=M * 16, pre_f=M * 16, post=M * 16,
                 comb=M * 64, part=M * 40 * 128, moe=M * D * 2, cnt=4096, ctl=4096, eg=M * 12288, xeg=M * 12288, yeg=M * 25600 * 4, xA=M * D * 2, xa=4 * M * D * 2, qa=M * 2560, ykv=M * 1024, ckv=M * 2048,
                 cgate=M * 2048, qr=M * 2560, xq=M * 2560, xiq=M * 2560, kout=M * 1024, ring=RING * 1024, q=M * 65536, iq=M * 8192,
                 iq4=M * 8192, iw=M * 64, lat=M * 1024, lat2=M * 1024, raw_kv=RAW * 2048, raw_sc=RAW * 2048, kvg=M * 4096, sg=M * 4096, xik=M * 1024,
                 ikp=M * 256, ik=M * 256, top=M * 4096, cblk=M * 8192, o=M * 65536, xo=M * 65536, pm=M * 64 * 80, pl=M * 64 * 80, po=M * 64 * 20 * 2048, u=M * 16384,
                 xb=M * 16384, at=M * D * 4, xF=M * D * 2, xs=2 * M * D * 2, pick=M * 28, wts=M * 28, gl=64 + M * 20 * 384 * 4, g=M * 9216, uu=M * 9216,
                 xd=M * 4608, xh_head=M * D * 2, xN=M * D * 2, logits=M * 129280 * 4, tok=M * 4, sel=M * 1024, Z=32 << 20, counters=65536,
                 pos=M * 8, slot=M * 8, zero=4096, err=16, vis=M * 8, ctarget=M * 8, gpos=M * 8, rslot=M * 8, gi=M * 16, big=M * 8)
        if pools:
            n.update(keys=M * CTX * 8, score=M * CTX * 4, tmax=M * 4096 * 8, tpos=M * 4096, bmax=M * (CTX // 8) * 4,
                     comp=CTX * 256, comp_s=CTX * 32, ikeys=CTX * 64, ikeys_s=CTX * 4)
        s.b = {k: H.Buf(v) for k, v in n.items()}
        s.host = H.Host(1 << 20)

    def __getattr__(s, k):
        return s.b[k].p

    def free(s):
        for b in s.b.values():
            b.free()


def plan(K, N):
    """layout.h plan(): (K splits, warps) of gate 1's dense port."""
    kt, nb = K // 16, N // 128
    sk, wk = 1, 8 if nb >= 64 else 4
    if nb < 64:
        while nb * sk < 192 and sk < 64:
            sk *= 2
    while (wk > 4 or sk > 1) and (kt % (sk * wk) != 0 or kt // (sk * wk) < 8):
        if wk > 4:
            wk = 4
        else:
            sk //= 2
    return sk, wk


class GL(C.Structure):
    _fields_ = [(n, C.c_uint64) for n in ("xh", "T", "svh", "y", "Z", "counters")] + [(n, L_) for n in ("ldx", "ldy", "stride_k", "stride_nb")] + \
               [(n, C.c_int) for n in ("y_dtype", "K", "N", "SK", "first", "roff")] + [("rsuh", C.c_uint64), ("rxh", C.c_uint64), ("ldr", L_),
               ("rcos", C.c_uint64), ("rsin", C.c_uint64), ("rpos", C.c_uint64), ("rhd", C.c_int), ("rrd", C.c_int)]


class GA(C.Structure):
    _fields_ = [("l", GL * 12), ("n", C.c_int), ("M", C.c_int)]


class Steps:
    def __init__(s, k, w, t, tables, R):
        s.k, s.w, s.t, s.R, s.l = k, w, t, R, w.l
        s.ratio = RATIO[w.l] if w.l is not None else 0
        s.cos, s.sin = tables(s.ratio)
        s.n_keys = CTX // 2 if s.ratio == 2 else CTX
        s.src = w.l in W.KV_SRC if w.l is not None else False

    def card(s, fam):
        return fam in s.k.use

    # ---- shared pieces
    def glin(s, items):
        """items: (linear, xh, ldx, y, ldy, y dtype, fold) with fold = [rcos, rsin, rpos, rsuh, rxh, ldr, roff]"""
        k, t, M = s.k, s.t, s.R
        groups = {}
        for it in items:
            key = it[0]["K2"] if s.card("dense") else (it[0]["K2"], plan(it[0]["K"], it[0]["N"])[1])
            groups.setdefault(key, []).append(it)
        for key, g in groups.items():
            if s.card("dense"):
                a, grid, z = k.S["tf_ds_exl3_gargs"](), C.c_int(0), C.c_uint64(t.Z)
                cnt = t.counters
                for w, xh, ldx, y, ldy, dt, fold in g:
                    k.shim.s_glinear_add(C.byref(a), C.byref(grid), C.byref(z), M, w["K"], w["N"], w["K2"], *map(C.c_uint64, (w["T"], w["svh"], xh)), L_(ldx),
                                         C.c_uint64(y), L_(ldy), dt, C.c_uint64(cnt), (C.c_uint64 * 7)(*fold))
                    cnt += w["N"] // 128 * 4
                assert z.value - t.Z <= t.b["Z"].n and cnt - t.counters <= t.b["counters"].n
                k.run("dense", f"tf_ds_card_glinear_k{key}", (grid.value,), k.shim.s_dense_block(), a, shared=k.shim.s_dense_smem(M))
            else:
                a, first, z, cnt = GA(n=len(g), M=M), 0, t.Z, t.counters
                for i, (w, xh, ldx, y, ldy, dt, f) in enumerate(g):
                    sk, wk = plan(w["K"], w["N"])
                    a.l[i] = GL(xh, w["T"], w["svh"], y, z, cnt, ldx, ldy, 32 * w["K2"], w["K"] // 16 * 32 * w["K2"], dt, w["K"], w["N"], sk, first, f[6],
                                f[3], f[4], f[5], f[0], f[1], f[2], 512, 64)
                    first += w["N"] // 128 * sk
                    z += M * w["N"] * 4 * sk if sk > 1 else 0
                    cnt += w["N"] // 128 * 4
                assert z - t.Z <= t.b["Z"].n
                k.run("standin", f"_Z7glinearILi{key[0]}ELi{key[1]}ELi{M}ELi0EEv2GA", (first,), key[1] * 32, a)

    def rot(s, x, w, xh, dt=BF16):
        K = w["K"]
        if s.card("dense"):
            a, warps = s.k.S["tf_ds_exl3_rargs"](), C.c_int(0)
            s.k.shim.s_rot_add(C.byref(a), C.byref(warps), s.R, K, C.c_uint64(x), L_(K), dt, C.c_uint64(w["suh"]), C.c_uint64(xh))
            s.k.run("dense", "tf_ds_card_rot_many", ((warps.value + 3) // 4,), 128, a)
        else:
            s.k.run("standin", "chain_rot", ((s.R * (K // 128) + 3) // 4,), 128, x, L_(K), I(dt), w["suh"], xh, L_(K), I(s.R), I(K))

    def site(s, ffn, x, xo, parts, pre_in, pre_out, out, rots, nw=None, coef=True):
        """a sublayer's entry; parts: addresses of consecutive [R, D] partials (none: the streams are x)"""
        k, t, R, w = s.k, s.t, s.R, s.w
        nm = "ffn" if ffn else "attn"
        nw = nw or w.p[nm + "_norm.weight"]
        fn, sc, ba = (w.p[f"hc_{nm}_{q}"] for q in ("fn", "scale", "base")) if coef else (0, 0, 0)
        if s.card("mix"):
            a = k.struct("tf_ds_card_hc_args", x=x, xo=xo, g=parts, post=t.post, comb=t.comb, fn=fn, scale=sc, base=ba, pre_in=pre_in, pre_out=pre_out, nw=nw,
                         out=out, rot_s=[r[0]["suh"] for r in rots], rot_o=[r[1] for r in rots], part=t.part, cnt=t.cnt, eps=EPS, hc_eps=HC_EPS, rows=R,
                         np=len(parts), iters=20)
            nm = "tf_ds_card_hc_site" if coef else "tf_ds_card_hc_row"
            k.run("mix", nm, (k.shim.s_hc_site_grid(R) if coef else k.shim.s_hc_row_grid(R),), 256, a)
            return
        h = x
        if parts:
            k.T("post" if len(parts) == 1 else "post2", (R, 40), x, xo, parts[0], R * D, t.post, t.comb)
            h = xo
        r = rots[:2] if len(rots) >= 2 else [(rots[0][0], rots[0][1])] * 2
        k.T("fin", (R, 11), h, t.part, ba or t.zero, sc or t.zero, pre_in, nw, out, pre_out, t.post, t.comb, EPS, HC_EPS, r[0][0]["suh"], r[0][1], r[1][0]["suh"], r[1][1], *[out] * 4)
        for q in rots[2:]:
            s.rot(out, q[0], q[1])
        if coef:
            rb = {1: 1, 2: 2, 3: 3, 4: 2}[R]
            k.T(f"mix{rb}", ((R + rb - 1) // rb, 40, 3), h, h, h, 0, t.post, t.comb, fn, t.part, R)
            k.T("sink", (R,), t.part, ba, sc, pre_out, t.post, t.comb, EPS, HC_EPS)

    # ---- the steps, in order
    def mix_attn(s):
        t, w = s.t, s.w
        rots = [(w.lin[n], t.xa + i * s.R * D * 2) for i, n in enumerate(s.dense_names())]
        parts = [t.G, t.G + s.R * D * 4] if s.l else []
        s.site(False, t.h, t.h1, parts, t.pre, t.pre_a, t.xA, rots)

    def moe_add(s):
        """bf16((R0 + R1) + S), the sum mix_attn's post makes itself: checked, not part of the layer"""
        k, t, n = s.k, s.t, s.R * D
        k.run("route", "tf_ds_card_moe_add", (k.shim.s_moe_grid(L_(n)),), 128, k.struct("tf_ds_card_moe_add_args", r0=t.G, r1=t.G + n * 4, out=t.moe, n=n))

    def dense_names(s):
        return [n for n in ("attn.wq_a", "attn.wkv", "attn.compressor.wkv", "attn.compressor.wgate") if n in s.w.lin]

    def dense_in(s):
        t, w = s.t, s.w
        o = [(t.qa, BF16), (t.ykv, BF16), (t.ckv, BF16 if s.ratio == 1 else F32), (t.cgate, F32)]
        s.glin([(w.lin[n], t.xa + i * s.R * D * 2, D, o[i][0], w.lin[n]["N"], o[i][1], [0] * 7) for i, n in enumerate(s.dense_names())])

    def q_kv(s):
        k, t, w, R = s.k, s.t, s.w, s.R
        ix = s.l in W.IDX_SRC
        s0, s1 = w.lin["attn.wq_b"]["suh"], w.lin["attn.indexer.wq_b"]["suh"] if ix else 0
        nq, nk = w.p["attn.q_norm.weight"], w.p["attn.kv_norm.weight"]
        if s.card("attn"):
            a = k.struct("tf_ds_card_q_kv_norm_args", x=t.qa, w=nq, out=t.qr, s0=s0, h0=t.xq, s1=s1, h1=t.xiq if ix else 0, y=t.ykv, wk=nk, cos=s.cos, sin=s.sin,
                         pos=t.pos, kout=t.kout, ring=t.ring, slots=t.slot, xs=1280, rows=R, eps=EPS)
            g, b = k.geo("s_qkv_grid", R, 0, 0)
            k.run("attn", "tf_ds_card_q_kv_norm", g, b, a)
        else:
            k.T("qkvi" if ix else "qkv", (R, 4 if ix else 3), t.qa, 1280, nq, t.qr, 1280, EPS, s0, t.xq, s1 or t.qr, t.xiq if ix else t.qr, t.ykv, nk, s.cos, s.sin,
                t.pos, t.kout, t.ring, t.slot, RING)

    def wq_b(s):
        t, w = s.t, s.w
        s.glin([(w.lin["attn.wq_b"], t.xq, 1280, t.q, 32768, BF16, [s.cos, s.sin, t.pos, 0, 0, 0, 0])])
        if s.l in W.IDX_SRC:
            s.glin([(w.lin["attn.indexer.wq_b"], t.xiq, 1280, t.iq, 4096, BF16, [0] * 7)])

    def store(s, kv, gate, d, norm, lat, codes, scales):
        k, t, R = s.k, s.t, s.R
        if s.card("attn"):
            a = k.struct("tf_ds_card_kv_store_args", kv=kv, gate=gate, raw_kv=t.raw_kv, raw_score=t.raw_sc, rslot=t.rslot, gi=t.gi, w=norm, lat=lat, cos=s.cos, sin=s.sin,
                         gpos=t.gpos, codes=codes, scales=scales, target=t.ctarget, rows=R, d=d, flags=2 if gate else 0, eps=EPS)
            g, b = k.geo("s_store_grid", R, d, 0)
            k.run("attn", "tf_ds_card_kv_store", g, b, a)
            return
        if gate:
            for x, raw, y in ((kv, t.raw_kv, t.kvg), (gate, t.raw_sc, t.sg)):
                k.run("dsv41_ops", "tf_ds_scatter_rows_kernel", (R,), 256, x, L_(2048), t.rslot, raw, L_(2048), L_(2048), I(R))
                k.T_gather(raw, t.gi, y, 2 * R)
            k.run("dsv41_torch", "tf_ds_compress2_kernel", (2 * R,), 256, t.kvg, t.sg, t.lat2, I(R), I(512))
            kv = t.lat2
        k.run("dsv41_torch", "tf_ds_rms_norm_kernel", (R,), (d // 4 if d == 128 else 64, 1), kv, L_(d), norm, lat, L_(d), I(R), I(d), F(np.float32(R) / np.float32(R * d)), F(EPS),
              shared=0 if d == 128 else 256)
        nm = "store512" if d == 512 else "store128"
        # the row is roped in a copy, so `lat` keeps the row before RoPE as the card kernel leaves it
        k.run("dsv41_ops", "tf_ds_copy_rows16_kernel", (1, R), 256, lat, C.c_uint64(d // 8), t.sg, C.c_uint64(d // 8), C.c_uint64(d // 8))
        k.run("dsv41_torch", "tf_ds_rope_kernel", (1,), 256, t.sg, L_(d), I(d - 64), s.cos, s.sin, t.gpos, I(R), I(32), I(0))
        k.T(nm, (R,), t.sg, d, codes, scales, t.ctarget)

    def compress(s):
        t, w = s.t, s.w
        s.store(t.ckv, t.cgate if s.ratio == 2 else 0, 512, w.p["attn.compressor.norm.weight"], t.lat, t.comp, t.comp_s)

    def index_key(s):
        t, w = s.t, s.w
        wk = w.lin["attn.indexer.wk"]
        s.rot(t.lat, wk, t.xik)
        s.glin([(wk, t.xik, 512, t.ikp, 128, BF16, [0] * 7)])
        s.store(t.ikp, 0, 128, w.p["attn.indexer.k_norm.weight"], t.ik, t.ikeys, t.ikeys_s)

    def index_query(s):
        k, t, w, R = s.k, s.t, s.w, s.R
        if s.card("attn"):
            g, b = k.geo("s_ropeqd_grid", R, 0, 0)
            k.run("attn", "tf_ds_card_rope_qd", g, b, k.struct("tf_ds_card_rope_qd_args", x=t.iq, out=t.iq4, cos=s.cos, sin=s.sin, pos=t.pos, rows=R))
        else:
            k.T("ropeiq", (R, 2), t.iq, s.cos, s.sin, t.pos)
            k.T("fp4qd", (4 * R,), t.iq, t.iq4, R * 128)
        if s.card("index"):
            k.run("index", "tf_ds_card_index_wts", (R, 4), 256, t.xA, L_(D), w.p["wproj"], t.iw, 0.015625)
        else:
            k.T(f"iw{R}", (1, 32), t.xA, D, w.p["wproj"], t.iw, 0.015625, R)

    def index_top(s):
        k, t, R, n, l = s.k, s.t, s.R, s.n_keys, s.l
        if s.card("index"):
            a = k.struct("tf_ds_card_index_args", q=t.iq4, k=t.ikeys, ks=t.ikeys_s, w=t.iw, vis=t.vis, out=t.score, tmax=t.tmax, bmax=t.bmax if l == 20 else 0,
                         cblk=t.cblk if l > 20 else 0, err=t.err, rows=R, n=n, rb=4)                  # n here: 131,072 or 262,144
            if l > 20:
                k.run("index", "tf_ds_card_index_cand", (64, R), 128, a)
            else:
                k.run("index", "tf_ds_card_index_score_t2", (min(2 * H.SMS, -(-n // 256)), -(-R // 4)), 128, a)
            k.run("index", "tf_ds_card_index_select", (2 * R if l == 20 else R,), 1024,
                  k.struct("tf_ds_card_index_select_args", score=t.score, tmax=t.tmax, bmax=t.bmax if l == 20 else 0, vis=t.vis, cblk=t.cblk if l > 20 else 0, out=t.top,
                           pool=t.cblk if l == 20 else 0, rows=R, n=n, k=512))
            return
        if l > 20:
            k.T("icand", (R, 256), t.iq4, t.ikeys, t.ikeys_s, t.iw, t.vis, t.keys, n, 16384, t.zero, t.cblk, 2048)
            k.run("standin", "chain_topk_tiles", (R,), 1024, t.keys, L_(16384), 0, t.vis, t.top, I(16384), I(512), I(256))
            return
        nt = n // 64
        k.T("iscore", (R, nt), t.iq4, t.ikeys, t.ikeys_s, t.iw, t.vis, t.keys, n, t.zero, t.zero, 0, t.tmax, nt)
        k.T(f"tsel{nt}", (R,), t.tmax, t.big, t.tpos)
        k.run("standin", "chain_topk_tiles", (R,), 1024, t.keys, L_(n), t.tpos, t.vis, t.top, I(n), I(512), I(512))
        if l == 20:
            nb = n // 8
            k.run("standin", "chain_scores", (n // 256, R), 256, t.keys, t.score, t.vis, I(n))
            k.run("dsv41_ops", "tf_ds_block_max_kernel", (nb // 256, R), 256, t.score, L_(n), I(n), I(8), t.vis, t.bmax, L_(nb), I(nb))
            k.run("dsv41_ops", "tf_ds_topk_indices_kernel", (R,), 1024, t.bmax, L_(nb), I(nb), I(2048), t.big, t.keys)
            k.run("dsv41_ops", "tf_ds_pool_pick_kernel", (R,), 1024, t.bmax, L_(nb), I(nb), t.keys, I(2048), 0, L_(0), t.cblk)

    def attn(s):
        k, t, w, R = s.k, s.t, s.w, s.R
        n = 512 if s.ratio else 0
        sink, suh = w.p["attn.attn_sink"], w.woa_suh
        if s.card("attn"):
            k.shim.s_attn_scratch.restype = C.c_int64
            assert k.shim.s_attn_scratch(R) <= t.b["po"].n
            a = k.struct("tf_ds_card_attn_args", q=t.q, ring=t.ring, codes=t.comp if n else 0, scales=t.comp_s if n else 0, idx=t.top if n else 0, pos=t.pos, rbase=t.zero,
                         cbase=t.zero if n else 0, sink=sink, scores=t.po, out=t.o, cos=s.cos, sin=s.sin, suh=suh, xh=t.xo, rows=R, heads=HEADS, ring_size=RING, n_idx=n,
                         gh=8, flags=1, scale=SCALE)
            g, b = k.geo("s_score_grid", R, HEADS, n)
            k.run("attn", "tf_ds_card_attn_score", g, b, a)
            g, b = k.geo("s_value_grid", R, HEADS, 0)
            k.run("attn", "tf_ds_card_attn_value", g, b, a)
            return
        if n:
            k.T("attnc", (R, 4, 8), t.q, t.ring, t.zero, t.comp, t.comp_s, t.top, t.pos, t.pm, t.pl, t.po, sink, t.o, SCALE, RING, 512, t.zero, t.zero)
        else:
            k.T("attnw", (R, 4, 8), t.q, t.ring, t.zero, t.ring, t.ring, t.zero, t.pos, t.pm, t.pl, t.po, sink, t.o, SCALE, RING, 0, t.zero, t.zero)
        k.T("merge", (R, 64), t.pm, t.pl, t.po, sink, t.o, s.cos, s.sin, t.pos, suh, t.xo, R)

    def wo_a(s):
        t, w, R = s.t, s.w, s.R
        suh = w.lin["attn.wo_b"]["suh"]
        s.glin([(w.lin[f"attn.wo_a.slice.{i}"], t.xo + i * R * 8192, 4096, t.u + i * 2048, 8192, BF16, [0, 0, 0, suh, t.xb, 8192, i * 1024]) for i in range(8)])

    def wo_pair(s):
        k, t, w, R = s.k, s.t, s.w, s.R
        wb = w.lin["attn.wo_b"]
        a, grid, z, cnt = k.S["tf_ds_card_pair_args"](), C.c_int(0), C.c_uint64(t.Z), t.counters
        for i in range(9):
            v = w.lin[f"attn.wo_a.slice.{i}"] if i < 8 else wb
            io = (t.xo + i * R * 8192, 4096, t.u + i * 2048, 8192, BF16) if i < 8 else (t.xb, 8192, t.at, D, F32)
            fold = [0, 0, 0, wb["suh"], t.xb, 8192, i * 1024] if i < 8 else [0] * 7
            k.shim.s_pair_add(C.byref(a), C.byref(grid), C.byref(z), R, v["K"], v["N"], v["K2"], *map(C.c_uint64, (v["T"], v["svh"], io[0])), L_(io[1]), C.c_uint64(io[2]),
                              L_(io[3]), io[4], C.c_uint64(cnt), (C.c_uint64 * 7)(*fold))
            cnt += v["N"] // 128 * 4
        assert z.value - t.Z <= t.b["Z"].n
        k.run("dense", f"tf_ds_card_glinear_pair_k{wb['K2']}", (grid.value,), k.shim.s_dense_block(), a, t.ctl, shared=k.shim.s_dense_smem(R))

    def wo_b(s):
        s.glin([(s.w.lin["attn.wo_b"], s.t.xb, 8192, s.t.at, D, F32, [0] * 7)])

    def mix_ffn(s, part=None):
        """part "row": the critical path (post, collapse, norm, rotations); "coef": the rest, which may follow the publish"""
        t, w, k = s.t, s.w, s.k
        x, rots = t.h1 if s.l else t.h, [(w.lin[f"ffn.shared_experts.{n}"], t.xs + i * s.R * D * 2) for i, n in enumerate(("w1", "w3"))]
        if not s.card("mix"):
            return s.site(True, x, t.h2, [t.at], t.pre_a, t.pre_f, t.xF, rots)
        a = dict(xo=t.h2, post=t.post, comb=t.comb, fn=w.p["hc_ffn_fn"], scale=w.p["hc_ffn_scale"], base=w.p["hc_ffn_base"], pre_in=t.pre_a, pre_out=t.pre_f,
                 nw=w.p["ffn_norm.weight"], out=t.xF, rot_s=[r[0]["suh"] for r in rots], rot_o=[r[1] for r in rots], part=t.part, cnt=t.cnt, eps=EPS, hc_eps=HC_EPS, rows=s.R, iters=20)
        if part != "coef":
            k.run("mix", "tf_ds_card_hc_row", (k.shim.s_hc_row_grid(s.R),), 256, k.struct("tf_ds_card_hc_args", x=x, g=[t.at], np=1, **a))
        if part != "row":
            k.run("mix", "tf_ds_card_hc_coef", (k.shim.s_hc_coef_grid(s.R),), 256, k.struct("tf_ds_card_hc_args", x=t.h2, np=0, **a))

    def mix_row(s):
        s.mix_ffn("row")

    def mix_coef(s):
        s.mix_ffn("coef")

    def router(s):
        k, t, w, R = s.k, s.t, s.w, s.R
        gw, gb = w.p["ffn.gate.weight"], w.p["ffn.gate.bias"]
        if s.card("route"):
            k.run("route", "tf_ds_card_gate_logits", (384, (R + 3) // 4), 128, k.struct("tf_ds_card_gate_logits_args", x=t.xF, w=gw, lg=t.gl, xs=D, rows=R))
            k.run("route", "tf_ds_card_route_parts", (R,), 256,
                  k.struct("tf_ds_card_route_parts_args", s=t.gl, bias=gb, pick=t.pick, wts=t.wts, scale=1.5, shared_id=384, ne=384, topk=6, slots=7, kc=0))
        else:
            k.T(f"gate{R}", (24, 20), t.xF, D, gw, t.gl, R)
            k.T("route", (R,), t.gl, gb, t.pick, t.wts, 1.5, 384)

    def shared_in(s):
        t, w = s.t, s.w
        s.glin([(w.lin[f"ffn.shared_experts.{n}"], t.xs + i * s.R * D * 2, D, o, 2304, F32, [0] * 7) for i, (n, o) in enumerate((("w1", t.g), ("w3", t.uu)))])

    def act(s):
        k, t, R = s.k, s.t, s.R
        suh = s.w.lin["ffn.shared_experts.w2"]["suh"]
        if s.card("route"):
            k.run("route", "tf_ds_card_swiglu_rot", (k.shim.s_swiglu_grid(R),), 128,
                  k.struct("tf_ds_card_swiglu_args", g=t.g, u=t.uu, suh=suh, h=t.xd, ld=2304, ldh=2304, rows=R, width=2304, limit=10.0))
        else:
            k.run("standin", "chain_act_rot", ((R * 18 + 3) // 4,), 128, t.g, t.uu, suh, t.xd, I(R))

    def shared_out(s):
        s.glin([(s.w.lin["ffn.shared_experts.w2"], s.t.xd, 2304, s.t.G + s.R * D * 4, D, F32, [0] * 7)])

    def publish(s, flag=0, val=1, at=4096):
        t = s.t
        s.k.run("standin", "chain_publish", (1,), 256, t.host.p + flag, C.c_uint32(val), t.xF, t.host.p + at, I(s.R * D // 8), t.pick, t.wts, t.host.p + at + (1 << 17), I(s.R * 7))

    def names(s):
        n = ["mix_attn", "dense_in", "q_kv", "wq_b"]
        if s.src:
            n += ["compress", "index_key"]
        if s.l in W.IDX_SRC:
            n += ["index_query", "index_top"]
        return n + ["attn"] + (["wo_pair"] if s.k.pair else ["wo_a", "wo_b"]) + ["mix_ffn", "router", "shared_in", "act", "shared_out", "publish"]

    # ---- the head (w: LayerDev(None))
    def head_norm(s):
        s.site(False, s.t.h, 0, [], s.t.pre, 0, s.t.xN, [(s.w.lin["head"], s.t.xh_head)], s.w.nw, coef=False)

    def head_lin(s):
        s.glin([(s.w.lin["head"], s.t.xh_head, D, s.t.logits, 129280, F32, [0] * 7)])

    def head_pick(s):
        k, t, R = s.k, s.t, s.R
        if s.card("route"):
            k.run("route", "tf_ds_card_head_argmax", (k.shim.s_head_tiles(129280), R), 256,
                  k.struct("tf_ds_card_head_argmax_args", logits=t.logits, out=t.tok, scratch=t.sel, ld=129280, n=129280, rows=R))
        else:
            k.run("dsv41_ops", "tf_ds_argmax_rows_kernel", (R,), 1024, t.logits, C.c_uint64(129280), I(129280), t.tok)

    # ---- the Engram projection (w: LayerDev(l, engram=True)); its input rows are in t.eg, bf16
    def engram_rot(s):
        s.rot(s.t.eg, s.w.lin["engram.wkv"], s.t.xeg)

    def engram_lin(s):
        s.glin([(s.w.lin["engram.wkv"], s.t.xeg, 6144, s.t.yeg, 25600, F32, [0] * 7)])


def gather(k, raw, idx, dst, n):
    k.run("standin", "chain_gather", (n,), 256, raw, idx, dst)


Kernels.T_gather = gather
