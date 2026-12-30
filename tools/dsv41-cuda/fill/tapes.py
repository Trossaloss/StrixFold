#!/usr/bin/env python3
"""The prompt kernels against the kernels they replace, from the same inputs: tapes.py KERNELS BENCH LAYER...

BENCH: the folder with the recorded layers (tapes/L*.sm89.tape, tapes/data) and their kernels (cubin/89), which ran on the RTX 3080.
The first 1,024 rows are played launch by launch; first of all every recorded output must have its recorded bits again. In a second
pass each step's inputs, as they are at that moment, go to the fill kernel too, and the two outputs are compared. Bits are not
expected to be equal (another order of sums, bf16 butterflies there and fp32 here); what counts is that nothing lies far off."""
import ctypes as C, hashlib, sys
from pathlib import Path
import numpy as np
import fill as F
from fill import *                                                                                    # noqa: F401,F403

R = 1024


class Tape:
    def __init__(s, bench, l):
        s.b, s.m, s.B, s.runs, s.outs = Path(bench), {}, {}, [], []
        s.size = {}
        for ln in open(s.b / f"tapes/L{l}.sm89.tape"):
            w = ln.split()
            if not w: continue
            if w[0] == "buf":
                n = int(w[2]); s.B[w[1]] = b = Buf(n)
                if w[3] == "-": b.poison(0)
                else:
                    d = np.fromfile(s.b / "tapes/data" / w[3], np.uint8); b.poison(0); b.up(d[:n])
            elif w[0] == "run":
                s.runs.append(dict(group=w[1], step=w[2], mod=w[3], sym=w[4], g=[int(v) for v in w[5:8]], block=int(w[8]), shared=int(w[9]), sms=int(w[10]), p=[]))
            elif w[0] == "p":
                raw = bytearray(bytes.fromhex(w[1]))
                for r in w[2:]:
                    at, rest = r.split(":", 1); n, off = rest.rsplit(":", 1)
                    raw[int(at):int(at) + 8] = (s.B[n].p + int(off)).to_bytes(8, "little")
                s.runs[-1]["p"].append((C.c_char * len(raw)).from_buffer_copy(raw))
            elif w[0] == "out": s.outs.append((w[1], w[2], int(w[3]), w[4]))
        s.runs = [r for r in s.runs if r["group"] == "h0"]

    def play(s, r):
        if r["mod"] not in s.m: s.m[r["mod"]] = H.Module(s.b / "cubin/89" / (r["mod"] + ".cubin"))
        g = list(r["g"])
        if r["sms"]: g[0] = min(2 * 128, g[0])
        H.launch(s.m[r["mod"]].fn(r["sym"]), g, r["block"], r["p"], r["shared"], r["sym"])

    def dn(s, n, sh, dt, at=0): return s.B[n].down(sh, dt, at)


def steps(t, k, l, say):
    """after launch i of the tape: the fill kernel's output beside the tape's"""
    lin = LINS[l]
    p = lambda n, at=0: t.B[n].p + at
    mine = {n: Buf(b) for n, b in dict(y=R * 65536, part=R * 5120, xo=R * 40960, out=R * 10240, pre=R * 16, post=R * 16, comb=R * 64, win=R * 1024, xh=R * 65536, zero=R * 20480).items()}
    mine["zero"].poison(0)
    y = mine["y"]

    def show(what, a, b, fmt, limit):
        a, b = (bf(v).astype(np.float64) if v.dtype == np.uint16 else v.astype(np.float64) for v in (a, b))
        ok = a.shape == b.shape and a.size > 0 and np.isfinite(a).all() and np.isfinite(b).all()
        if ok:
            rms = np.sqrt((b ** 2).mean()); e = np.abs(a - b); rel = np.sqrt((e ** 2).mean()) / rms
            ok = rel <= limit
            say(what, ok, f"{100 * (a == b).mean():.2f} % equal, rms difference {rel:.2e} of the rms (limit {limit:.0e}), largest {e.max() / rms:.2e}")
        else: say(what, False, "shapes or not finite")

    def launch(name, a, grid, mod, sym=None):
        k.ok(name, a); H.launch(k.fn(mod, sym or "tf_ds_card_" + name), *grid, [a], 0, name)

    def linear(n, xh, ldx, tape_out, ldy, dt):
        w = lin[n]; a, g = SS["tf_ds_exl3_gargs"](), C.c_int(0)
        k.sh.s_gemm_add(C.byref(a), C.byref(g), R, w["K"], w["K"], w["N"], w["K2"], p(f"w.{n}.T"), p(f"w.{n}.svh"), xh, ldx, y.p, w["N"], dt)
        assert g.value > 0
        y.poison(); H.launch(k.fn("fill_gemm", f"tf_ds_card_fill_gemm_k{w['K2']}"), (g.value,), 256, [a], 0, n)
        ty = np.uint16 if dt == BF16 else np.float32
        b, at = tape_out
        rows = np.stack([t.dn(b, (w["N"],), ty, at + r * ldy * (2 if dt == BF16 else 4)) for r in range(R)]) if ldy != w["N"] else t.dn(b, (R, w["N"]), ty, at)
        show(n, y.down((R, w["N"]), ty), rows, dt, 4e-3 if dt == BF16 else 2e-3)

    def mix(site, x, g, pin, po, co):
        a = args_of("tf_ds_card_fill_mix_args", x=x, xo=mine["xo"].p, g=g, post=po, comb=co, pre_in=pin, fn=p(f"w.hc_{site}_fn"), part=mine["part"].p, out=mine["out"].p, rows=R, np=2)
        for n in ("xo", "part", "out", "pre", "post", "comb"): mine[n].poison()
        launch("fill_mix", a, k.grid("fill_mix_grid", R), "fill_mix")
        a = args_of("tf_ds_card_fill_finish_args", part=mine["part"].p, scale=p(f"w.hc_{site}_scale"), base=p(f"w.hc_{site}_base"), nw=p(f"w.{site}_norm.weight"), out=mine["out"].p, pre_out=mine["pre"].p, post=mine["post"].p,
                    comb=mine["comb"].p, eps=EPS, hc_eps=HEPS, rows=R, iters=20)
        launch("fill_finish", a, k.grid("fill_finish_grid", R), "fill_mix")

    def mixed(site, tx, tout, tpre):
        for n, m, b, sh, ty, lim in (("streams", "xo", tx, (R, 4 * D), np.uint16, 1e-3), ("x", "out", tout, (R, D), np.uint16, 4e-3), ("pre", "pre", tpre, (R, 4), np.float32, 1e-3), ("post", "post", "post", (R, 4), np.float32, 1e-3), ("comb", "comb", "comb", (R, 16), np.float32, 1e-3)):
            show(f"{site} mix, {n}", mine[m].down(sh, ty), t.dn(b, sh, ty), None, lim)

    ptr = lambda r, i: int.from_bytes(bytes(r["p"][i]), "little")
    held = {}
    for r in t.runs:
        st = r["step"]
        # what a step overwrites is compared before it runs, from inputs that are still there
        if st == "ffn_mix.mix": H.sync(); mix("ffn", p("h1"), [p("at"), mine["zero"].p], p("pre_a"), p("post"), p("comb"))   # (the tape has no halves: 0 is the second)
        t.play(r)
        n = {"wq_a.gemm": "attn.wq_a", "wkv.gemm": "attn.wkv", "c_wkv.gemm": "attn.compressor.wkv", "c_wgate.gemm": "attn.compressor.wgate", "i_wq_b.gemm": "attn.indexer.wq_b", "wq_b.gemm": "attn.wq_b", "wo_b.gemm": "attn.wo_b"}.get(st)
        if st == "wo_a.gemm": n = f"attn.wo_a.slice.{held.setdefault('i', 0)}"; held["i"] += 1
        if n:
            H.sync(); f32 = r["mod"].endswith("f")
            xh, out, ldy = ptr(r, 0), ptr(r, 5), ptr(r, 7)
            nm = next(q for q, b in t.B.items() if b.p <= out < b.p + b.size)
            linear(n, xh, lin[n]["K"], (nm, out - t.B[nm].p), ldy, F32 if f32 else BF16)
        if st == "ffn_mix.finish": H.sync(); mixed("ffn", "h2", "xF", "pre_f")
        if st == "attn_mix.finish" and not ENG(l):
            H.sync(); mix("attn", p("h"), [p("G0"), p("G0", R * 4 * D)], p("pre"), p("post0"), p("comb0")); mixed("attn", "h1", "xA", "pre_a")
        if st == "attn_value":
            H.sync()
            pos = int(t.dn("pos", (1,), np.int64)[0]); w = [(pos + i) % 4096 for i in range(R)]
            ring = t.dn("ring", (4096, 512), np.uint16); mine["win"].up(ring[w])
            top = "top" if l in IDX else "top_in"
            a = args_of("tf_ds_card_fill_attn_args", q=p("q"), win=mine["win"].p, ring=p("ring"), codes=p("comp"), scales=p("comp_s"), idx=p(top), sink=p("w.attn.attn_sink"), cos=p("cos"), sin=p("sin"), suh=p("w.woa_suh"),
                        xh=mine["xh"].p, out=y.p, start=pos, floor=0, rows=R, heads=64, ring_size=4096, n_idx=512, scale=SCALE)
            y.poison(); mine["xh"].poison()
            launch("fill_attn", a, k.grid("fill_attn_grid", R, 64), "fill_attn")
            show("attention", y.down((R, 32768), np.uint16), t.dn("o", (R, 32768), np.uint16), None, 4e-3)
            show("attention, rotated for wo_a", mine["xh"].down((R * 32768,), np.float16), t.dn("xo", (R * 32768,), np.float16), None, 4e-3)


ENG = lambda l: l in (1, 14)
IDX = (2, 8, 14)   # the layers that select keys themselves
LINS = {}


def main():
    kd, bench, layers = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3:]]
    st, bad, n = W.Store(), 0, 0
    for l in layers:
        def say(what, ok, txt):
            nonlocal bad, n
            n += 1; bad += not ok; print(f"  {'PASS' if ok else 'FAIL'} L{l} {what}: {txt}", flush=True)
        t = Tape(bench, l)
        for r in t.runs: t.play(r)
        H.sync()
        wrong = [b for g, b, z, sha in t.outs if g == "h0" and hashlib.sha256(t.dn(b, (z,), np.uint8).tobytes()).hexdigest() != sha]
        say("the recorded outputs again", not wrong, f"{sum(o[0] == 'h0' for o in t.outs)} outputs, wrong: {wrong}")
        Buf.drop()
        t = Tape(bench, l)
        LINS[l] = {}
        for r in {b[2:].rsplit(".", 1)[0] for b in t.B if b.startswith("w.") and b.endswith(".T")}:
            x = X.Linear(st, l, r); LINS[l][r] = dict(K=x.K, N=x.N, K2=t.B[f"w.{r}.T"].size * 16 // (x.K * x.N))
        steps(t, Kernels(kd, "89"), l, say)
        H.sync(); say("guard bytes", Buf.guards(), ""); Buf.drop()
    print(f"tapes: {n - bad} of {n} pass"); return bad > 0


if __name__ == "__main__": sys.exit(main())
