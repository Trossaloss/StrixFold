"""Whole wavefront rounds of 40 layers with the card's kernels (rounds.cpp): gate 1's experiment on the real weights.
  rounds.py check [--rows ..] [--arch 86]    split rounds against the unsplit one, bit for bit, and against chain.py's own launches
  rounds.py mix OUT [ESC[:NAME=value,..] ..] one file "OUT_<n>.txt" for each argument, gate 1's lines (mixcalc.py reads them)
`mix` takes O/gpu-timing.lock itself, for each pass, after everything is loaded; start it under gate 1's mps.sh 37."""
import argparse, ctypes as C, fcntl, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import cuda as H
import ref as X
import steps as S
import weights as W
from build import OUT, HERE
from chain import P0, Case, b16
from ref import R as RF, bf
from weights import D, RATIO

RD = OUT / "rounds"
LOCK = OUT.parents[1] / "gpu-timing.lock"
ROWS, POOL = 16, 2097152                                      # gate 1's pools: 2,097,152 positions, 262,144 of them in use
LIN = dict(wqa="attn.wq_a", wkv="attn.wkv", cwkv="attn.compressor.wkv", cgate="attn.compressor.wgate", wqb="attn.wq_b", iwqb="attn.indexer.wq_b", iwk="attn.indexer.wk",
           wob="attn.wo_b", w1="ffn.shared_experts.w1", w3="ffn.shared_experts.w3", w2="ffn.shared_experts.w2")
PLAIN = dict(an="attn_norm.weight", fn_a="hc_attn_fn", sc_a="hc_attn_scale", ba_a="hc_attn_base", fnw="ffn_norm.weight", fn_f="hc_ffn_fn", sc_f="hc_ffn_scale", ba_f="hc_ffn_base",
             qn="attn.q_norm.weight", kvn="attn.kv_norm.weight", cn="attn.compressor.norm.weight", ikn="attn.indexer.k_norm.weight", sink="attn.attn_sink",
             gate="ffn.gate.weight", bias="ffn.gate.bias", wproj="wproj")


def inputs(st):
    """The synthetic state before the round (chain.py's Case, cached): each layer's window, the four sources' pools."""
    RD.mkdir(exist_ok=True)
    f = RD / "state.npz"
    if not f.exists():
        tabs, a = {c: X.rope_tables(S.CTX, c) for c in (False, True)}, {}
        for l in range(40):
            c = Case(st, l, tabs)
            a[f"ring{l}"] = c.a["ring"]
            if l in W.KV_SRC:
                a.update({f"{k}{l}": c.a[k] for k in ("comp", "comp_s", "ikeys", "ikeys_s", "raw_kv", "raw_sc") if k in c.a})
        g = np.random.default_rng(11)
        e = bf(st.embed(g.integers(0, 100000, ROWS)))
        n = X.fwht(g.standard_normal((ROWS, D))) * st.linear(20, "ffn.shared_experts.w2")[2].astype(np.float64)
        a.update(h0=b16(np.repeat(e[:, None], 4, 1)), part=(n / np.sqrt((n * n).mean(-1, keepdims=True)) * .3).astype(np.float32), eg=b16(g.standard_normal((ROWS, 6144))))
        np.savez(f, **a)
    return np.load(f)


class Rounds:
    def __init__(s, arch=89, copies=2):
        so = RD / "rounds.so"
        RD.mkdir(exist_ok=True)
        src = [HERE / "rounds.cpp", HERE / "rounds.h", OUT / "built.json"]
        if not so.exists() or so.stat().st_mtime < max(p.stat().st_mtime for p in src):
            subprocess.run(["g++", "-O3", "-std=c++20", "-shared", "-fPIC", "-I/usr/local/cuda/include", f"-I{OUT / 'src'}", str(src[0]), "-o", str(so), "-lcuda", "-lpthread"], check=True)
        s.so, T = C.CDLL(str(so)), H.structs(HERE / "rounds.h")
        s.so.rl_ptr.restype = C.c_uint64
        st, a, t0 = W.Store(), None, time.time()
        s.st, s.a = st, inputs(st)
        a = {k: s.a[k] for k in s.a.files}
        s.a = a
        s.tab = S.Tables(X)
        s.pool, s.ring = {}, [H.of(a[f"ring{l}"]) for l in range(40)]
        for l in W.KV_SRC:
            n = POOL // RATIO[l]
            p = s.pool[l] = dict(comp=H.Buf(n * 256), comp_s=H.Buf(n * 32), ikeys=H.Buf(n * 64), ikeys_s=H.Buf(n * 4), raw_kv=H.Buf(S.RAW * 2048), raw_sc=H.Buf(S.RAW * 2048))
            for k, b in p.items():
                if f"{k}{l}" in a:
                    b.up(a[f"{k}{l}"])
        s.ld, s.eng, table = [], {}, (T["rl_layer"] * 80)()
        for l in range(40):
            w = S.LayerDev(st, l)
            s.ld.append(w)
            if l in W.ENGRAM:
                s.eng[l] = S.LayerDev(st, l, engram=True), H.of(st.plain(l, "engram.q_weight") * st.plain(l, "engram.k_weight"))
        s.head = S.LayerDev(st, None)
        for c in range(2):
            for l, w in enumerate(s.ld):
                mv, r = {}, table[c * 40 + l]
                for b in w.b if c and copies > 1 else []:       # the second group's own copy, as gate 1 has one
                    n = H.Buf(b.n)
                    H.ck(H._l.cuMemcpyDtoD_v2(C.c_uint64(n.p), C.c_uint64(b.p), C.c_size_t(b.n)))
                    mv[b.p] = n.p
                at = lambda p: mv.get(p, p)

                def lin(q, v):
                    q.T, q.suh, q.svh, q.K, q.N, q.K2 = at(v["T"]), at(v["suh"]), at(v["svh"]), v["K"], v["N"], v["K2"]
                for k, n in LIN.items():
                    if n in w.lin:
                        lin(getattr(r, k), w.lin[n])
                for i in range(8):
                    lin(r.woa[i], w.lin[f"attn.wo_a.slice.{i}"])
                if l in s.eng:
                    lin(r.eng, s.eng[l][0].lin["engram.wkv"])
                    r.qk = s.eng[l][1].p
                for k, n in PLAIN.items():
                    if n in w.p:
                        setattr(r, k, at(w.p[n]))
                r.woa_suh, r.ring, r.l, r.ratio, r.src, r.index = at(w.woa_suh), s.ring[l].p, l, RATIO[l], int(l in W.KV_SRC), int(l in W.IDX_SRC)
                if RATIO[l]:
                    p = s.pool[W.kv_source(l)]
                    r.codes, r.scales, r.ikeys, r.iscales, r.raw_kv, r.raw_sc = (p[k].p for k in ("comp", "comp_s", "ikeys", "ikeys_s", "raw_kv", "raw_sc"))
        g = T["rl_glob"]()
        h = s.head.lin["head"]
        g.head.T, g.head.suh, g.head.svh, g.head.K, g.head.N, g.head.K2 = h["T"], h["suh"], h["svh"], h["K"], h["N"], h["K2"]
        g.head_nw, (g.cosp, g.sinp), (g.cosc, g.sinc), g.ctx, g.p0 = s.head.nw, s.tab(0), s.tab(1), S.CTX, P0
        s.table, s.keep = table, [a["h0"], a["part"], a["eg"]]
        v = lambda x: x.ctypes.data_as(C.c_void_p)
        s.so.rl_init(str(OUT).encode(), arch, table, C.byref(g), *map(v, s.keep))
        print(f"sm_{arch} on {H.SMS} SMs; {H.total / 1e9:.2f} GB of weights and pools on the card ({copies} copies of the layers); loaded in {time.time() - t0:.0f} s", flush=True)

    def poison(s):
        """What the round itself must write is overwritten first: a row read too early would else find the last round's right value."""
        p = np.arange(P0, P0 + ROWS)
        for l in range(40):
            for q in p % S.RING:
                s.ring[l].up(np.full(1024, 0x3c, np.uint8), int(q) * 1024)
        for l, b in s.pool.items():
            tg = {int(q) if RATIO[l] == 1 else int(q) // 2 for q in p}
            for k, n in (("comp", 256), ("comp_s", 32), ("ikeys", 64), ("ikeys_s", 4)):
                for q in tg:
                    b[k].up(np.full(n, 0x3c, np.uint8), q * n)
            if RATIO[l] == 2:
                for k in ("raw_kv", "raw_sc"):
                    for q in p % S.RAW:
                        b[k].up(np.full(2048, 0x3c, np.uint8), int(q) * 2048)

    def grab(s, groups, get):
        """The round's results by name, rows in order; get(group, name, bytes a row, offset)."""
        R = sum(groups)
        o = {n: np.concatenate([get(k, n, r, z) for k, r in enumerate(groups)]) for n, z in
             dict(h=4 * D * 2, pre=16, post=16, comb=64, at=D * 4, xF=D * 2, pick=28, wts=28, top=4096, cblk=8192, xN=D * 2, logits=129280 * 4, tok=4).items()}
        o["s"] = np.concatenate([get(k, "G", r, D * 4, r * D * 4) for k, r in enumerate(groups)])
        p = np.arange(P0, P0 + R)
        o["ring"] = np.stack([[s.ring[l].down((1024,), np.uint8, int(q) * 1024) for q in p % S.RING] for l in range(40)], 1)
        for l, b in s.pool.items():
            tg = [int(q) if RATIO[l] == 1 else int(q) // 2 for q in p if RATIO[l] == 1 or q % 2]
            for k, n in (("comp", 256), ("comp_s", 32), ("ikeys", 64), ("ikeys_s", 4)):
                o[f"{k}{l}"] = np.stack([b[k].down((n,), np.uint8, q * n) for q in tg])
        return o

    def run(s, a, b=0, live=0, two=1):
        s.poison()
        s.so.rl_check(a, b, live, two)

        def get(k, n, r, z, off=0):
            v = np.empty((r, z), np.uint8)
            H.ck(H._l.cuMemcpyDtoH_v2(v.ctypes.data_as(H.VP), C.c_uint64(s.so.rl_ptr(k, n.encode()) + off), C.c_size_t(v.nbytes)))
            return v
        for k in range(2):
            assert get(k, "err", 1, 4).view(np.int32)[0, 0] == 0, "index err flag"
        return s.grab([a, b] if b else [a], get)

    def python(s, R):
        """The same round by chain.py's launches (steps.py, checked step by step against float64), one stream, no polls."""
        s.poison()
        k = S.Kernels(None, s.arch)
        t = S.State(pools=False)
        t.b.update({n: H.Buf(v) for n, v in dict(score=R * S.CTX * 4, tmax=R * 4100 * 4, bmax=R * (S.CTX // 8) * 4).items()})
        p = np.arange(P0, P0 + R)
        a = s.a
        t.b["h"].up(a["h0"][:R])
        t.b["pre"].up(np.tile(np.float32([1, 0, 0, 0]), (R, 1)))
        t.b["pos"].up(p)
        t.b["slot"].up(p % S.RING)
        t.b["rslot"].up(p % S.RAW)
        g = p // 2
        t.b["gi"].up(np.stack([g * 2 % S.RAW, (g * 2 + 1) % S.RAW], 1))
        for l, w in enumerate(s.ld):
            r2 = RATIO[l] == 2
            t.b["vis"].up((p + 1) // 2 if r2 else p + 1)
            t.b["gpos"].up(g * 2 if r2 else p)
            t.b["ctarget"].up(np.where(p % 2 == 1, g, S.CTX // 2 - 1) if r2 else p)
            t.b["ring"] = s.ring[l]
            if RATIO[l]:
                t.b.update(s.pool[W.kv_source(l)])
            q = S.Steps(k, w, t, s.tab, R)
            for n in q.names()[:-1]:
                k.step = n
                getattr(q, n)()
            H.sync()
            t.b["G"].up(a["part"][:R])
            for x, y in (("h", "h2"), ("pre", "pre_f")):
                t.b[x], t.b[y] = t.b[y], t.b[x]
        at = t.b["at"].down((R, D * 4), np.uint8)
        s.site_head(k, t, R)
        H.sync()
        return s.grab([R], lambda _, n, r, z, off=0: at if n == "at" else t.b[n].down((r, z), np.uint8, off))

    def site_head(s, k, t, R):
        q = S.Steps(k, s.head, t, s.tab, R)
        k.step = "head"
        hd = s.head.lin["head"]
        a = k.struct("tf_ds_card_hc_args", x=t.h, xo=t.h1, g=[t.G, t.G + R * D * 4], post=t.post, comb=t.comb, pre_in=t.pre, nw=s.head.nw, out=t.xN, rot_s=[hd["suh"]],
                     rot_o=[t.xh_head], part=t.part, cnt=t.cnt, eps=S.EPS, hc_eps=S.HC_EPS, rows=R, np=2, iters=20)
        k.run("mix", "tf_ds_card_hc_row", (k.shim.s_hc_row_grid(R),), 256, a)
        q.head_lin()
        q.head_pick()


def diff(a, b):
    return [n for n in a if a[n].tobytes() != b[n].tobytes()]


def check(a):
    r = Rounds(a.arch, 2)
    r.arch, bad, plain = a.arch, 0, None
    r.so.rl_opt(0, 0, 0, 1)
    one, py = r.run(4), r.python(4)
    f = lambda v, t: v.reshape(-1).view(t)
    fin = all(np.isfinite(f(one[n], np.float32)).all() for n in ("logits", "s", "at"))
    d = diff(one, py)
    bad += bool(d) or not fin
    print(f"4 rows, 40 layers and the head: rounds.cpp against chain.py's launches: {'bits equal in ' + str(len(one)) + ' results' if not d else 'DIFFER in ' + ' '.join(d)}; finite: {fin}; "
          f"rms of the streams {np.sqrt((bf(f(one['h'], np.uint16)) ** 2).mean()):.3g}, tokens {f(one['tok'], np.uint32).tolist()}", flush=True)
    for eng in (0, 7):
        r.so.rl_opt(eng, 0, 0, 1)
        for R in a.rows:
            ref = r.run(R)
            splits = sorted({(x, R - x) for x in (R - R // 2, R - R // 2 + 1, 1, R - 1) if 0 < x < R}) if R > 1 else []
            if eng and R == a.rows[0]:
                assert diff(plain, ref), "the Engram layers changed nothing"
            plain = plain or ref
            n, was = 0, bad
            for it in range(a.repeats if not eng else 2):
                for x, y in [(R, 0)] + splits:
                    for live in (0, 1):
                        if live:
                            os.environ.update(JIT=".04", ESC="1.0")
                        d = diff(ref, r.run(x, y, live, 1))
                        n += 1
                        if d:
                            bad += 1
                            print(f"  rows {R} as {x}+{y}, {'live' if live else 'free'}, repeat {it}: DIFFERS in {' '.join(d)}")
            print(f"{'with the Engram layers, ' if eng else ''}{R} rows: {n} rounds (unsplit and splits {splits}, two streams, card alone and with the iGPU stand-in) against the unsplit one: {n - bad + was} equal", flush=True)
    r.so.rl_opt(0, 0, 0, 1)
    for name, o, x, y, live in (("the second group is queued first, without waiting for the first one's KV rows", (0, 2, 0, 1), 3, 3, 0),
                                ("no wait for the first group's KV rows, 13+1 rows", (0, 1, 0, 1), 13, 1, 0), ("the same, live", (0, 1, 0, 1), 13, 1, 1),
                                ("both groups use one part / cnt scratch (a race: seldom under a core limit)", (0, 0, 1, 1), 7, 7, 0)):
        r.so.rl_opt(0, 0, 0, 1)
        ref = r.run(x + y)
        r.so.rl_opt(*o)
        hits = [diff(ref, r.run(x, y, live)) for _ in range(40 if o[2] else 5)]
        ok = any(hits)
        bad += not ok
        print(f"broken on purpose, {name}: {sum(map(bool, hits))} of {len(hits)} rounds differ" + ("" if ok else "  NOT CAUGHT"), flush=True)
    print("RESULT:", "FAIL" if bad else "PASS")
    return bad


def mix(a):
    r = Rounds(a.arch, 1 if a.one_copy else 2)
    r.so.rl_opt(7 * int(a.engram), 0, 0, 0 if a.one_copy else 1)
    for i, v in enumerate(a.esc):
        esc, *more = v.replace(",", ":").split(":")
        os.environ.update(ESC=esc, JIT=".04", REP=str(a.rep), **{"HS": "0", "GSC": "1", "PCIE": "6.6"}, **dict(m.split("=") for m in more if m.split("=")[0] not in ("HS", "GSC", "PCIE")))
        os.environ.update(dict(m.split("=") for m in more))
        with open(LOCK, "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            u = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,clocks.sm", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            t0 = time.time()
            r.so.rl_mix(f"{a.out}_{esc}.txt".encode() if not a.names else f"{a.out}_{a.names[i]}.txt".encode())
        print(f"{v}: {time.time() - t0:.0f} s; the card before: {u}", flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("check", "mix"))
    p.add_argument("out", nargs="?")
    p.add_argument("esc", nargs="*", default=[])
    p.add_argument("--names", nargs="*")
    p.add_argument("--rows", type=lambda s: [int(x) for x in s.split(",")], default=[2, 3, 4, 5, 6, 8, 11, 14])
    p.add_argument("--arch", type=int, default=89)
    p.add_argument("--rep", type=int, default=9)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--engram", action="store_true")
    p.add_argument("--one-copy", action="store_true")
    a = p.parse_args()
    sys.exit(1 if (check if a.mode == "check" else mix)(a) else 0)
