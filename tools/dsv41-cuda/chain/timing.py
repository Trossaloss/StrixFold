"""Card time of a layer's launches at 1..4 rows (chain.py time). Every measurement queues its launches behind a poll the
host then releases, so Python's launch cost is not in it; GPU events before and after; layers of distinct real weights, each
fed by the one before. Median of --reps (min .. max).

  attention   dense_in .. wo_b            gate 1: 193 us at 3 rows
  stage       poll (and the routed sum's copy), mix_attn (post, norm, rotations and the coefficients), attention, mix_row (the
              ffn site's post, norm, rotations), router, publish: what the iGPU waits for.  gate 1: 245 us, the same launches
  layer       stage, then mix_coef (the ffn site's coefficients) and the shared expert, which the routed experts' time covers
"sum" rows add the steps timed alone, as gate 1's chain37.txt did; the others time the launches queued one after another.
and each step alone; then the index and compressor steps on their own layers (131,072 or 262,144 keys: a full context)."""
import subprocess, time
import numpy as np
import cuda as H
import ref as X
import steps as S
import weights as W

PLAIN = (3, 4, 5, 6, 7, 9, 10, 11)
ATT = ["dense_in", "q_kv", "wq_b", "attn", "wo_a", "wo_b"]
STAGE = ["poll", "mix_attn", *ATT, "mix_row", "router", "publish"]
REST = ["mix_coef", "shared_in", "act", "shared_out"]


def main(a):
    import chain
    st = W.Store()
    k = S.Kernels(a.use, a.arch, a.pair)
    tabs, dev, t = {c: X.rope_tables(S.CTX, c) for c in (False, True)}, S.Tables(X), S.State()
    gate = H.Host(4096)
    flag = gate.a[:4].view(np.uint32)
    others = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,clocks.sm", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    print(f"sm_{k.arch} code on {H.SMS} SMs; the card before the run: {others}; card kernels: " + (", ".join(f"{n} {k.info[n]['commit']} ({k.info[n]['state']})" for n in k.use) or "none"))
    if k.pair:
        ATT[-2:] = ["wo_pair"]
        STAGE[STAGE.index("wo_a"):STAGE.index("wo_b") + 1] = ["wo_pair"]
    if "mix" not in k.use:                                     # the stand-ins have no split form: the coefficients stay in the stage
        STAGE[STAGE.index("mix_row")] = "mix_ffn"
        REST.remove("mix_coef")
    ev = H.Event(), H.Event()
    epoch = [0]

    def measure(layers, names, R):
        """us a layer"""
        q = []
        for i in range(a.reps + 2):
            H.sync()
            epoch[0] += 1
            if i == 0:
                flag[0] = epoch[0]
            k.run("standin", "chain_poll", (1,), 256, gate.p, H.C.c_uint32(epoch[0]), 0, 0, S.I(0))
            ev[0].record()
            for w in layers:
                s = S.Steps(k, w, t, dev, R)
                for n in names:
                    k.step = n
                    if n == "poll":                            # the routed sum from host memory; its flag is already up
                        k.run("standin", "chain_poll", (1,), 256, gate.p, H.C.c_uint32(epoch[0]), t.host.p + (1 << 18), t.G, S.I(R * S.D // 4))
                    else:
                        getattr(s, n)()
                if ("mix_row" in names or "mix_ffn" in names) and "mix_attn" in names:
                    for x, y in (("h", "h2"), ("pre", "pre_f")):
                        t.b[x], t.b[y] = t.b[y], t.b[x]
            ev[1].record()
            flag[0] = epoch[0]                                 # (the first pass ran released: it loads modules)
            H.sync()
            q.append(ev[1].us_since(ev[0]) / len(layers))
        q = np.sort(q[2:])
        return q[len(q) // 2], q[0], q[-1]

    t0 = time.time()
    ls = [S.LayerDev(st, l) for l in PLAIN]
    c = chain.Case(st, 3, tabs)
    rows = {}
    for R in a.rows:
        t.b["G"].fill(0)
        c.load(t, R)
        r = rows[R] = {}
        r["attention"], r["stage"], r["layer"] = (measure(ls, n, R) for n in (ATT, STAGE, STAGE + REST))
        for n in STAGE + REST:
            r[n] = measure(ls, [n], R)
        for nm, q in (("sum attention", ATT), ("sum stage", STAGE)):
            r[nm] = tuple(sum(r[n][i] for n in q) for i in range(3))
    for w in ls:
        w.free()
    kinds = {}
    for l, names in ((2, ["compress", "index_key", "index_query", "index_top"]), (20, ["compress", "index_key", "index_query", "index_top"]), (24, ["index_query", "index_top"])):
        c, w = chain.Case(st, l, tabs), S.LayerDev(st, l)
        for R in a.rows:
            c.load(t, R)
            chain.run_card.state = t
            chain.run_card(k, w, dev, c, R)                     # real queries and keys in the buffers
            kinds[l, R] = {n: measure([w] * 8, [n], R) for n in names + ["dense_in", "wq_b", "q_kv"]}
        w.free()
    w = S.LayerDev(st, None)
    for R in a.rows:
        for n in ("head_norm", "head_lin", "head_pick"):
            rows[R][n] = measure([w] * 2, [n], R)
    w.free()
    w = S.LayerDev(st, 14, engram=True)
    t.b["eg"].up(np.random.default_rng(1).integers(0x3e00, 0x4000, 4 * 6144).astype(np.uint16))     # bf16, 0.125 .. 2
    for R in a.rows:
        for n in ("engram_rot", "engram_lin"):
            rows[R][n] = measure([w] * 2, [n], R)
    f = lambda v: f"{v[0]:6.1f} ({v[1]:.0f}..{v[2]:.0f})"
    print(f"us a layer, median of {a.reps} (min .. max)\n{'':14s}" + "".join(f"{R} rows".rjust(20) for R in a.rows))
    for n in rows[a.rows[0]]:
        print(f"{n:14s}" + "".join(f(rows[R][n]).rjust(20) for R in a.rows))
    for l in (2, 20, 24):
        for n in kinds[l, a.rows[0]]:
            print(f"L{l} {n:11s}" + "".join(f(kinds[l, R][n]).rjust(20) for R in a.rows))
    print(f"[{time.time() - t0:.0f} s]")
    return 0
