"""Whole decode rounds of 40 layers with the card's kernels and its real link (rounds.cpp): stage A of the card port.
  rounds.py check [--rows ..] [--arch 86] [--ref DIR]   split rounds against unsplit ones bit for bit, 1 to 4 streams, every bucket kind, the
                                                        controls that must fail, state copies, the epoch's wrap; --ref: against the results
                                                        rounds_ref.sh recorded from the version with stand-ins for the link
  rounds.py reuse [--seconds N]                         one x and one sum buffer a group: random delays everywhere, the same bits
  rounds.py faults [--wait-ms N]                        each flag withheld, first, middle, last layer, both groups; takes O/gpu-timing.lock
  rounds.py memory                                      what the card holds with the engine's shapes
  rounds.py mix OUT [ESC[:NAME=value,..] ..]            a file "OUT_<n>.txt" for each argument, gate 1's lines (mixcalc.py reads them)
`mix` takes O/gpu-timing.lock itself, for each pass, after everything is loaded; start it under gate 1's mps.sh 37."""
import argparse, ctypes as C, fcntl, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cuda as H
import ref as X
import steps as S
import weights as W
from build import FLAGS, GATE1, HERE, OUT, ROOT, nvcc
from chain import P0
from ref import R as RF, bf
from weights import D, RATIO

RD = OUT.parent / "link"
LOCK = OUT.parents[1] / "gpu-timing.lock"
CARD = ROOT / "zig/kernels/cuda/dsv41_card"
SLAB = ROOT / "zig/kernels/dsv41_card_slab.h"
POOL, CONTEXT, SLOTS = 2097152, 1048576, 4                     # production's pool, RoPE rows and streams
LIN = dict(wqa="attn.wq_a", wkv="attn.wkv", cwkv="attn.compressor.wkv", cgate="attn.compressor.wgate", wqb="attn.wq_b", iwqb="attn.indexer.wq_b", iwk="attn.indexer.wk",
           wob="attn.wo_b", w1="ffn.shared_experts.w1", w3="ffn.shared_experts.w3", w2="ffn.shared_experts.w2")
PLAIN = dict(an="attn_norm.weight", fn_a="hc_attn_fn", sc_a="hc_attn_scale", ba_a="hc_attn_base", fnw="ffn_norm.weight", fn_f="hc_ffn_fn", sc_f="hc_ffn_scale", ba_f="hc_ffn_base",
             qn="attn.q_norm.weight", kvn="attn.kv_norm.weight", cn="attn.compressor.norm.weight", ikn="attn.indexer.k_norm.weight", sink="attn.attn_sink",
             gate="ffn.gate.weight", bias="ffn.gate.bias", wproj="wproj")
PLANES = dict(comp=256, comp_s=32, ikeys=64, ikeys_s=4)
AT = dict(pub=1, ret=2, r1=3, taps=4, head=5, engram=6)


def build(arch):
    """This worktree's kernels for `arch` and the host side, into O/work/link."""
    RD.mkdir(exist_ok=True)
    heads = [SLAB, *CARD.glob("*.h"), *CARD.glob("*.cuh"), ROOT / "zig/kernels/hip/dsv41/abi.h"]
    new = lambda dst, *src: not dst.exists() or dst.stat().st_mtime < max(p.stat().st_mtime for p in src)
    jobs = [(CARD / f"{n}.cu", RD / f"{n}.{arch}.cubin", FLAGS) for n in ("dense", "mix", "attn", "index", "route", "link")]
    jobs.append((HERE / "standin.cu", RD / f"standin.{arch}.cubin", ["-O3", "-std=c++20", "-I", str(GATE1)]))
    with ThreadPoolExecutor(3) as p:
        for e in p.map(lambda j: nvcc(j[0], j[1], arch, *j[2]) if new(j[1], j[0], *heads) else None, jobs):
            if e:
                sys.exit(e)
    so = RD / "rounds.so"
    if new(so, HERE / "rounds.cpp", HERE / "rounds.h", *heads):
        subprocess.run(["g++", "-O3", "-std=c++20", "-shared", "-fPIC", "-I/usr/local/cuda/include", f"-I{CARD}", str(HERE / "rounds.cpp"), "-o", str(so), "-lcuda", "-lpthread"], check=True)
    return so


class Arena:
    """cuda.Buf's calls on 256-byte steps of 64 MiB allocations, from 16 MiB up on their own: a driver allocation is rounded up to 2 MiB."""
    held, at, end, used = 0, 0, 0, 0

    def __init__(s, n, data=None):
        s.n = int(max(n, 16))
        m = (s.n + 255) & ~255
        if Arena.at + m > Arena.end:
            z, p = m if m >= 16 << 20 else 64 << 20, H.U64()
            H.ck(H._l.cuMemAlloc_v2(C.byref(p), H.SZ(z)), "arena")
            Arena.held += z
            if m >= 16 << 20:                                     # large ones alone
                s.p = p.value
            else:
                Arena.at, Arena.end = p.value, p.value + z
        if m < 16 << 20 or not hasattr(s, "p"):
            s.p = Arena.at
            Arena.at += m
        Arena.used += m
        if data is not None:
            s.up(data)
        else:
            s.fill(0)
    up, down, fill = H.Buf.up, H.Buf.down, H.Buf.fill


Plain = H.Buf


class Stream:
    """s: its number (its rows are the recorded state's, shifted by it, so no two streams hold the same); p0: its next position."""
    def __init__(s, n, slot, base, end, p0):
        s.n, s.slot, s.base, s.end, s.p0 = n, slot, base, end, p0


# one stream as the version before had it; then four with slots and bases of their own, one of them past every short bucket
OLD = Stream(0, 0, 0, 262144, P0)
A, B, E, F = Stream(1, 2, 700000, 962200, P0), Stream(2, 0, 500002, 600600, 100000), Stream(3, 3, 10, 1600, 1003), Stream(4, 1, 1200000, 1900300, 700001)
SMALL, MID = Stream(3, 3, 10, 1600, 900), Stream(2, 0, 500002, 600600, 9001)


class Rounds:
    def __init__(s, arch=89, rows=(16, 8)):
        so = build(arch)
        t0 = time.time()
        H.Buf = Arena
        s.so, s.T = C.CDLL(str(so)), H.structs(SLAB, HERE / "rounds.h")
        for f in ("rl_ptr", "rl_init", "rl_slab", "rl_zmax", "rl_tail"):
            getattr(s.so, f).restype = C.c_uint64
        s.so.rl_image.restype = s.so.rl_pool.restype = C.c_double
        st = W.Store()
        f = np.load(OUT / "rounds/state.npz")                   # chain.py's synthetic state (the version before made it)
        s.a = {k: f[k] for k in f.files}
        s.ring = [H.Buf(SLOTS * S.RING * 1024) for _ in range(40)]
        s.pool = {}
        for l in W.KV_SRC:
            s.pool[l] = {k: H.Buf(POOL // RATIO[l] * n) for k, n in PLANES.items()}
            if RATIO[l] == 2:
                s.pool[l].update({k: H.Buf(SLOTS * S.RAW * 2048) for k in ("raw_kv", "raw_sc")})
        s.state_bytes = Arena.used
        s.keep, s.wsum, s.odd = [], [], []
        tab = S.Tables(X, CONTEXT)
        s.rope_bytes = Arena.used - s.state_bytes
        table = (s.T["rl_layer"] * 40)()
        for l in range(40):
            w, r = S.LayerDev(st, l), table[l]
            s.keep.append(((l,), w.b))

            def lin(q, v):
                q.T, q.suh, q.svh, q.K, q.N, q.K2 = v["T"], v["suh"], v["svh"], v["K"], v["N"], v["K2"]
            for k, n in LIN.items():
                if n in w.lin:
                    lin(getattr(r, k), w.lin[n])
            for i in range(8):
                lin(r.woa[i], w.lin[f"attn.wo_a.slice.{i}"])
            for k, n in PLAIN.items():
                if n in w.p:
                    setattr(r, k, w.p[n])
            r.woa_suh, r.ring, r.l, r.ratio, r.src, r.index = w.woa_suh, s.ring[l].p, l, RATIO[l], int(l in W.KV_SRC), int(l in W.IDX_SRC)
            if RATIO[l]:
                p = s.pool[W.kv_source(l)]
                r.codes, r.scales, r.ikeys, r.iscales = (p[k].p for k in PLANES)
                r.raw_kv, r.raw_sc = (p[k].p if k in p else 0 for k in ("raw_kv", "raw_sc"))
            if l in W.ENGRAM:
                w = S.LayerDev(st, l, engram=True)
                s.keep.append(((l, True), w.b))
                lin(r.eng, w.lin["engram.wkv"])
                r.qk = H.of(st.plain(l, "engram.q_weight") * st.plain(l, "engram.k_weight")).p
        g, hd = s.T["rl_glob"](), S.LayerDev(st, None)
        h = hd.lin["head"]
        s.keep.append(((None,), hd.b))
        g.head.T, g.head.suh, g.head.svh, g.head.K, g.head.N, g.head.K2 = h["T"], h["suh"], h["svh"], h["K"], h["N"], h["K2"]
        g.head_nw, (g.cosp, g.sinp), (g.cosc, g.sinc), g.max_bucket = hd.nw, tab(0), tab(1), CONTEXT
        s.weight_bytes = Arena.used - s.state_bytes - s.rope_bytes
        s.emb = np.ascontiguousarray(s.a["h0"][:, 0])
        s.eg = np.stack([s.a["eg"], s.a["eg"]])
        v = lambda x: x.ctypes.data_as(C.c_void_p)
        s.table = table
        s.scratch_bytes = s.so.rl_init(str(RD).encode(), arch, table, C.byref(g), v(s.emb), v(s.a["part"]), v(s.eg), *rows)
        z = 0x1A30000
        s.slab = np.ctypeslib.as_array(C.cast(s.so.rl_slab(), C.POINTER(C.c_uint8)), (z,))
        s.tail = np.ctypeslib.as_array(C.cast(s.so.rl_tail(), C.POINTER(C.c_uint8)), (16 * (30720 + 528),))
        s.res = s.T["rl_res"]()
        s.sums, s.acc = H.Module(RD / f"standin.{arch}.cubin"), Arena(16)
        H.Buf = Plain                                            # what comes now is temporary
        s.weights_twice(st)
        print(f"sm_{arch} on {H.SMS} SMs, one copy of the weights, pool of {POOL:,} positions, RoPE of {CONTEXT:,}; loaded in {time.time() - t0:.0f} s", flush=True)

    def load(s, *streams):
        """The streams' state, uploaded twice with equal sums on the card."""
        old = None
        while True:
            s.upload(*streams)
            v = [s.sum(b.p, b.n) for b in s.ring + [b for p in s.pool.values() for b in p.values()]]
            if v == old:
                return
            if old:
                s.odd.append("upload")
                print("  DIFFERENCE between two uploads of the state", flush=True)
            old = v

    def upload(s, *streams):
        """A stream's window, raw stores and pool rows [0, p0)."""
        for q in streams:
            for l in range(40):
                s.ring[l].up(np.roll(s.a[f"ring{l}"], 13 * q.n, 0), q.slot * S.RING * 1024)
            for l, p in s.pool.items():
                r = RATIO[l]
                ix = (np.arange(q.p0 // r) + 7919 * q.n) % (S.CTX // r)
                for k, n in PLANES.items():
                    p[k].up(s.a[f"{k}{l}"][ix], q.base // r * n)
                if r == 2:
                    for k in ("raw_kv", "raw_sc"):
                        p[k].up(np.roll(s.a[f"{k}{l}"], 5 * q.n, 0), q.slot * S.RAW * 2048)

    def desc(s, wins, split=True, head=1, want=0):
        """wins: [(stream, rows)] in the round's order; split: slab.split's two groups, a number: that many rows first, False: one group"""
        d = s.T["tf_ds_card_slab_desc"]()
        rows = [(q, q.p0 + i) for q, n in wins for i in range(n)]
        R = len(rows)
        a = R if not split or R == 1 else (R + 1) // 2 if split is True else split
        d.rows, d.groups, d.head, d.want, d.taps, d.engram, d.streams = R, 1 + (a < R), head, want, 1, 2, len(wins)
        d.count[0], d.count[1], d.start[1] = a, R - a, a
        for i, (q, p) in enumerate(rows):
            d.id[i], d.pos[i], d.slot[i], d.base[i], d.end[i] = i, p, q.slot, q.base, q.end
        d.bucket = 1024
        while d.bucket < max(p for _, p in rows) + 1:
            d.bucket *= 2
        return d

    def places(s, d):
        """(buffer, byte offset, bytes, name, row, whether the round defines it) of every state row the round writes."""
        o = []
        for i in range(d.rows):
            p, sl, b = d.pos[i], d.slot[i], d.base[i]
            o += [(s.ring[l], (sl * S.RING + p % S.RING) * 1024, 1024, f"ring{l}", i, True) for l in range(40)]
            for l, q in s.pool.items():
                r = RATIO[l]
                row = b + p if r == 1 else b // 2 + p // 2 if p % 2 else d.end[i] // 2 - 1
                o += [(q[k], row * n, n, f"{k}{l}", i, r == 1 or p % 2 == 1) for k, n in PLANES.items()]
                if r == 2:
                    o += [(q[k], (sl * S.RAW + p % S.RAW) * 2048, 2048, f"{k}{l}", i, True) for k in ("raw_kv", "raw_sc")]
        return o

    def opts(s, **k):
        o = s.T["rl_opts"](engram=1, taps=1, head=1, wait_ms=20000.0)
        for n, v in k.items():
            setattr(o, n, v)
        return o

    def round(s, d, **k):
        o = s.opts(**k)
        return s.so.rl_run(C.byref(d), C.byref(o), C.byref(s.res))

    def run(s, d, **k):
        """A round over poisoned rows, and all it leaves, rows in order. What it must write is overwritten first: a row read too early
        would else find the last round's right value."""
        pl = s.places(d)
        for b, at, n, *_ in pl:
            H.ck(H._l.cuMemsetD8_v2(H.U64(b.p + at), C.c_ubyte(0x3c), H.SZ(n)))
        s.tail[:] = 0
        rc = s.round(d, **k)
        assert rc == 0, f"round {s.res.round}: faults {[hex(x) for x in s.res.why]}, index err {s.res.err0} {s.res.err1}, card state {s.res.failed}"
        return s.grab(d, pl, **k)

    def against(s, ref, d, **k):
        """The names that differ from ref, with a rare difference taken apart first (this machine's memory may flip bits): downloaded again,
        then the round run again. Every one is kept in s.odd and printed; only a wrong download is not the card's."""
        o = s.run(d, **k)
        x = diff(ref, o)
        if not x:
            return []
        again = diff(ref, s.grab(d, s.places(d), **k))
        n = {q: (int(np.unpackbits(o[q] ^ ref[q]).sum()), o[q].size) for q in x if q in ref and o[q].shape == ref[q].shape}
        q = "h" if "h" in x else x[0]
        at = np.argwhere(o[q] != ref[q])
        rerun = diff(ref, s.run(d, **k))
        kind = "download" if not again else "gone" if not rerun else "stays"
        np.savez(RD / f"odd-{time.time_ns()}.npz", got=o[q], want=ref[q])
        s.odd.append(kind)
        print(f"  DIFFERENCE, {dict(download='only in the first download', gone='on the card, gone when the round ran again', stays='there again when the round ran again')[kind]}: options {k}, {len(x)} results {x[:6]}, bits {list(n.items())[:4]}; "
              f"{q}: rows {sorted(set(at[:, 0].tolist()))}, bytes {at[:, 1].min()} .. {at[:, 1].max()}; weights on the card: {s.weights_same()}", flush=True)
        return [] if kind == "download" else x

    def ref(s, d, **k):
        """A reference is two equal runs."""
        o = s.run(d, host=2, **k)
        while (x := diff(o, p := s.run(d, host=2, **k))):
            s.odd.append("reference")
            print(f"  DIFFERENCE between two runs of a reference: {x[:6]}, bits {[int(np.unpackbits(o[q] ^ p[q]).sum()) for q in x[:4]]}", flush=True)
            o = p
        return o

    def sum(s, p, n):
        H.launch(s.sums.fn("chain_sum"), (min(4096, (n // 4 + 255) // 256),), 256, [H.U64(p), H.U64(n // 4), H.U64(s.acc.p)])
        v = int(s.acc.down((1,), np.uint64)[0])
        s.acc.fill(0)
        return v

    def weights_same(s):
        bad = sum(s.sum(p, n) != v for p, n, v in s.wsum)
        return "as loaded" if not bad else f"{bad} of {len(s.wsum)} tensors CHANGED"

    def weights_twice(s, st):
        """Sums of every tensor on the card, against a second reading and upload of its layer."""
        own, bad = s.keep, []
        for key, b in own:
            two = S.LayerDev(st, *key)
            assert len(two.b) == len(b)
            for i, (x, y) in enumerate(zip(b, two.b)):
                v = s.sum(x.p, x.n)
                if v != s.sum(y.p, y.n):
                    bad.append((key, i))
                s.wsum.append((x.p, x.n, v))
            two.free()
        print(f"weights on the card against a second reading and upload: {len(s.wsum)} tensors, " + (f"DIFFER {bad}" if bad else "equal"), flush=True)
        s.odd += ["upload"] * len(bad)

    def grab(s, d, pl, **k):
        o, G = {}, [(g, d.count[g], d.start[g]) for g in range(d.groups)]

        def get(g, n, r, z, off=0):
            v = np.empty((r, z), np.uint8)
            H.ck(H._l.cuMemcpyDtoH_v2(v.ctypes.data_as(H.VP), H.U64(s.so.rl_ptr(g, n.encode()) + off), H.SZ(v.nbytes)))
            return v
        names = dict(h=4 * D * 2, pre=16, post=16, comb=64, at=D * 4, xF=D * 2, pick=24, wts=24, top=4096)
        if k.get("taps", 1):
            names["taps"] = 30720
        if k.get("head", 1):
            names |= dict(xN=D * 2, logits=129280 * 4) | ({1: dict(tok=4), 3: dict(cand=528)}.get(d.head, {}))
        if d.bucket > 16384:
            names["cblk"] = 8192
        for n, z in names.items():
            o[n] = np.concatenate([get(g, n, r, z) for g, r, _ in G])
        o["s"] = np.concatenate([get(g, "G", r, D * 4, r * D * 4) for g, r, _ in G])
        o["sum"] = np.concatenate([get(g, "G", r, D * 4) for g, r, _ in G])
        if d.head == 3 and "cand" in o:                         # pairs in no particular order: by value and id
            q = o["cand"][:, 8:8 + 8 * d.want].copy().view(np.uint64)
            assert not o["cand"][:, :8].any(), "a candidate row's NaN flag"
            o["cand"] = np.sort(q, 1).view(np.uint8)
        for b, at, n, name, i, ok in pl:
            if ok:
                o.setdefault(name, []).append(b.down((n,), np.uint8, at))
        o = {n: np.stack(v) if isinstance(v, list) else v for n, v in o.items()}
        # what crossed the slab, as its readers have it: the taps and the head's rows
        R = d.rows
        if k.get("taps", 1):
            assert s.slab[0x1B8000:][:R * 30720].tobytes() == o["taps"].tobytes(), "the slab's taps"
            if k.get("host") == 2 and not k.get("broken"):
                assert s.tail[:R * 30720].tobytes() == o["taps"].tobytes(), "the taps when their flag was up"
        if k.get("head", 1) and d.head == 1:
            assert s.slab[0x230000:][:R * 4].tobytes() == o["tok"].tobytes(), "the slab's tokens"
            if k.get("host") == 2:
                assert s.tail[16 * 30720:][:R * 4].tobytes() == o["tok"].tobytes(), "the tokens when their flag was up"
        if k.get("head", 1) and d.head == 0:
            assert s.slab[0x240000:][:R * 517120].tobytes() == o["logits"].tobytes(), "the slab's logits"
        if k.get("head", 1) and d.head == 3:
            assert np.sort(s.slab[0x231000:][:R * 528].reshape(R, 528)[:, 8:8 + 8 * d.want].copy().view(np.uint64), 1).tobytes() == o["cand"].tobytes(), "the slab's candidates"
        return o


def diff(a, b):
    return [n for n in a if n not in b or a[n].tobytes() != b[n].tobytes()]


class Report:
    bad = 0

    def __call__(s, ok, what):
        s.bad += not ok
        print(("ok    " if ok else "FAILED"), what, flush=True)

    def end(s, r):
        print(f"differences seen and taken apart: {len(r.odd)} {({k: r.odd.count(k) for k in set(r.odd)}) if r.odd else ''}; weights on the card: {r.weights_same()}")
        print("RESULT:", "FAIL" if s.bad else "PASS", flush=True)
        return s.bad


def against_ref(r, say, d):
    """The same inputs as the version with chain_poll and chain_publish: one stream at slot 0 and base 0, constant sums."""
    r.load(OLD)
    for eng in (0, 1):
        bad, n, last = [], 0, None
        for R in range(1, 17):
            f = np.load(Path(d) / f"e{eng}r{R}.npz")
            want = {k: f[k] for k in f.files}
            for k in ("pick", "wts"):
                want[k] = want[k][:, :24]                         # it had the shared expert as a seventh slot
            for host, split in [(0, False)] + [(1, True)] * (R > 1):
                os.environ.update(JIT=".04", ESC="1.0")
                o = r.run(r.desc([(OLD, R)], split), host=host, engram=eng)
                ring = np.stack([o.pop(f"ring{l}") for l in range(40)], 1)
                o["ring"] = ring
                miss = [k for k in want if k not in o]
                b = [k for k in want if k in o and want[k].tobytes() != o[k].tobytes()] + miss
                n += len(want)
                bad += [(R, split, b)] if b else []
            assert last != want["h"].tobytes(), "one result twice"
            last = want["h"].tobytes()
        say(not bad, f"{'with' if eng else 'without'} the Engram layers, 1 to 16 rows, unsplit and split, the real link against the stand-ins: {n} results, " + (f"DIFFER {bad[:6]}" if bad else "all equal"))


def cases(r):
    """name -> windows; the group boundary cuts a stream in most of them"""
    return {"1 stream": lambda R: [(A, R)], "2 streams": lambda R: [(B, max(1, R // 3)), (A, R - max(1, R // 3))] if R > 1 else None,
            "3 streams, one shallow": lambda R: [(E, 1), (A, R - 1 - R // 4), (B, R // 4)] if R > 3 else None,
            "4 streams, one at 700,001": lambda R: [(F, R // 4), (E, R // 4), (B, R - 3 * (R // 4)), (A, R // 4)] if R > 3 else None}


def check(a):
    r, say = Rounds(a.arch), Report()
    if a.ref:
        against_ref(r, say, a.ref)
    r.load(A, B, E, F)
    r.eg[1] = np.roll(r.a["eg"], 5, 0)                            # the two Engram layers' rows differ
    fin = lambda o: all(np.isfinite(o[n].reshape(-1).view(np.float32)).all() for n in ("logits", "s", "at", "sum"))
    for name, wins in cases(r).items():
        n, bad, cut, seen = 0, [], 0, set()
        for R in a.rows:
            w = wins(R)
            if not w:
                continue
            ref = r.ref(r.desc(w, False), seed=R)
            if not fin(ref):
                bad.append((R, "not finite"))
            seen.add(ref["h"].tobytes())
            edge = np.cumsum([k for _, k in w])
            for it in range(a.repeats):
                for split in ([True] if R > 1 else []) + ([R // 2] if R > 2 and R % 2 and R // 2 >= 1 and R - R // 2 <= 8 else []):
                    d = r.desc(w, split)
                    cut += d.count[0] not in edge
                    x = r.against(ref, d, host=2, seed=100 * R + it, delay_us=(0, 40)[it % 2], early=it % 2, land_after=it % 3 == 2)
                    n += 1
                    bad += [(R, d.count[0], x)] if x else []
        say(not bad and len(seen) == len([R for R in a.rows if wins(R)]), f"{name}: {n} split rounds against the unsplit ones, {cut} of them cut a stream: " + (f"DIFFER {bad[:5]}" if bad else "all equal"))
    # the short buckets: 1,024 positions (every visible key taken, no scores), 16,384 (no candidate pool)
    for name, q in (("bucket 1,024", SMALL), ("bucket 16,384", MID)):
        r.load(q)
        bad, k = [], 0
        for R in (1, 2, 5, 9, 16):
            d = r.desc([(q, R)], False)
            ref = r.ref(d)
            k = d.bucket
            x = r.against(ref, r.desc([(q, R)]), host=2, seed=3) if R > 1 else []
            t = ref["top"].view(np.int64)
            bad += [x] if x or t.max() >= q.p0 + R or not fin(ref) else []
        say(not bad and k == int(name.split()[1].replace(",", "")), f"{name}: 5 row counts, split against unsplit: {bad or 'all equal'}")
    r.load(B, E)
    pairs(r, say)
    # rows do not depend on who else is in the round
    w = [(F, 3), (E, 2), (B, 4), (A, 3)]
    # (constant sums are by the round's row, so a stream alone gives other bits: compared through its own inputs only in split against unsplit)
    for head, want in ((0, 0), (3, 64), (3, 24)):
        x = [r.against(r.ref(r.desc(w[1:3], False, head, want)), r.desc(w[1:3], True, head, want), host=2, seed=5) for _ in range(3)]
        say(not any(x), f"head mode {head}, want {want}: split against unsplit, the slab's rows equal to the card's: {x if any(x) else 'equal'}")
    x = r.against(r.ref(r.desc(w, True)), r.desc(w, True), host=2, early=1)
    say(not x, f"the Engram projection before the sum's wait: {x or 'the same bits'}")
    outside(r, say, r.desc(w))
    controls(r, say)
    state(r, say)
    wrap(r, say)
    return say.end(r)


def pairs(r, say):
    """A stream cut between the groups: inside a compression pair (even row in A, odd in B: B compresses it from A's raw row) or between two."""
    raw = [f"{k}{l}" for l in (2, 8, 14) for k in PLANES]
    for name, inside in (("inside a pair", True), ("between two pairs", False)):
        bad, late, n, miss, hit, same = [], [], 0, 0, 0, 0
        for q in (A, B, E):                                       # an odd, an even and an odd first position
            for a in range(1, 9):
                if (((q.p0 + a - 1) % 2 == 0) != inside):
                    continue
                for b in (1, 2, 5):
                    w = [(q, a + b)]
                    ref, d = r.ref(r.desc(w, False)), r.desc(w, a)
                    n += 1
                    bad += [x for x in [r.against(ref, d, host=2, seed=n)] if x]
                    late += [x for x in [r.against(ref, d, host=2, broken=9)] if x]
                    x = diff(ref, r.run(d, host=2, broken=8))
                    hit += bool(x)
                    same += any(k in raw for k in x)
        say(not bad and not late, f"a stream cut {name}: {n} splits (A of 1 to 8 rows, B of 1, 2, 5; odd and even first positions) against the unsplit rounds, also with A's compressor held for 2 ms: {(bad + late)[:2] or 'all equal'}")
        if inside:
            say(hit == n and same == n, f"broken on purpose, B waits for A's window KV but not for its raw rows: {hit} of {n} differ, {same} in the ratio-2 pools")


def outside(r, say, d):
    """No byte of any stream's state changes but the round's own rows."""
    bufs = {f"ring{l}": b for l, b in enumerate(r.ring)} | {f"{k}{l}": b for l, p in r.pool.items() for k, b in p.items()}
    old = {n: b.down((b.n,), np.uint8) for n, b in bufs.items()}
    r.round(d, host=2)
    for b, at, n, name, i, ok in r.places(d):
        name = next(k for k, v in bufs.items() if v is b)
        old[name][at:at + n] = b.down((n,), np.uint8, at)
    bad = [n for n, b in bufs.items() if not np.array_equal(old[n], b.down((b.n,), np.uint8))]
    say(not bad, f"a round of 12 rows of 4 streams changes its own rows of {sum(b.n for b in bufs.values()) / 1e9:.2f} GB of rings and pools and nothing else: {bad or 'so it is'}")


def controls(r, say):
    """Broken on purpose: the comparison must see it."""
    for name, broken, n, w, split in (("the second group queued first, no event", 1, 5, [(A, 6)], 3), ("no event before the second group's KV", 2, 10, [(A, 9)], 8),
                                      ("both groups on one part / cnt scratch", 3, 40, [(A, 16)], 8), ("R1 raised before part 1 is written", 4, 5, [(A, 7)], True),
                                      ("RET raised before the sum is written", 5, 5, [(A, 7)], True)):
        ref = r.ref(r.desc(w, False))
        hit = 0
        for i in range(n):
            try:
                hit += bool(diff(ref, r.run(r.desc(w, split), host=2, broken=broken, seed=i, delay_us=60 if broken > 3 else 0)))
            except AssertionError:
                hit += 1
                r.so.rl_reset()
        r.so.rl_reset()                                          # (a race on cnt leaves it other than zero for good)
        after = r.against(ref, r.desc(w, split), host=2)
        say(hit > 0 and not after, f"broken on purpose, {name}: {hit} of {n} rounds differ; the right round after them: {after or 'equal'}")
    r.round(r.desc([(A, 7)]), host=2, broken=6)
    say(r.res.reread > 0, f"broken on purpose, the iGPU reads x again 300 us after RET: {r.res.reread} values had changed (the buffers are reused at once)")
    ref = r.run(r.desc([(A, 4)]), host=2)
    r.tail[:] = 0
    r.slab[0x1B8000:0x230000] = 0                                 # (the round before left the same taps there)
    r.round(r.desc([(A, 4)]), host=2, broken=7)
    say(r.tail[:4 * 30720].tobytes() != ref["taps"].tobytes(), "broken on purpose, the taps' flag raised before the taps: the tail read other bytes")


def state(r, say):
    """A stream's image and pool pieces card -> slab -> another slot and extent; the round there gives the same bits."""
    q = A
    ref = r.ref(r.desc([(q, 6)]))
    r.load(q)
    t = Stream(1, 0, 1000, 263200, q.p0)                          # B's slot, an extent over E's
    us = [r.so.rl_image(0, q.slot, 0)]
    img = r.slab[0xA30000:][:6684672].copy()
    want = np.concatenate([r.ring[l].down((S.RING * 1024,), np.uint8, q.slot * S.RING * 1024) for l in range(40)] +
                          [r.pool[l][k].down((S.RAW * 2048,), np.uint8, q.slot * S.RAW * 2048) for l in (2, 8, 14) for k in ("raw_kv", "raw_sc")])
    ok = np.array_equal(img, want)
    us.append(r.so.rl_image(1, t.slot, 0))
    out, back, n, L = 0, 0, 0, C.c_int64
    for at in range(0, q.p0, 8192):
        to = min(at + 8192, q.p0)
        out += r.so.rl_pool(0, L(q.base), L(at), L(to), n % 2)
        back += r.so.rl_pool(1, L(t.base), L(at), L(to), n % 2)
        n += 1
    x = r.against(ref, r.desc([(t, 6)]), host=2)
    say(ok and not x, f"image and {n} pool pieces of a stream of {q.p0:,} positions to the slab and into another slot and extent: the bytes are snapCopy's, a round there {'DIFFERS in ' + str(x) if x else 'has the same bits'}; "
        f"image {us[0]:.0f} us out, {us[1]:.0f} in; pool {q.p0 * 890 / out / 1e3:.1f} GB/s out, {q.p0 * 890 / back / 1e3:.1f} in (shared card)")
    r.load(B, E)


def wrap(r, say):
    d = r.desc([(B, 3), (A, 4)])
    ref = r.ref(d)
    bad, seen = [], []
    for start in (2**31 - 3, 2**32 - 3):
        r.so.rl_epoch(C.c_uint32(start))
        for i in range(5):
            x = r.against(ref, d, host=2, seed=i, delay_us=30 * (i & 1))
            seen.append(r.res.round)
            bad += [x] if x else []
    say(not bad and 0 in seen and 1 in seen, f"epochs over 2^31 and 2^32 ({seen[2]} .. {seen[-1]}): 10 rounds, {bad or 'the same bits'}")
    # a group that sat out: 2^30 rounds of one group, then two groups again
    r.so.rl_epoch(C.c_uint32(5))
    r.run(d, host=2)
    one = r.run(r.desc([(A, 1)], False), host=2)
    x = r.against(ref, d, host=2)
    say(not x and one is not None, "a round of one group between two of two groups: the second group's old flags are not taken for new")


def reuse(a):
    """slab.zig's claim: one x, one part 1 and one sum buffer a group serve all layers without more flags."""
    r, say = Rounds(a.arch), Report()
    r.load(A, B, E, F)
    sets = [[(A, 16)], [(F, 3), (E, 2), (B, 4), (A, 3)], [(A, 2)], [(B, 5), (A, 4)], [(A, 1)]]
    ref = [r.ref(r.desc(w, False)) for w in sets]
    n, bad, t0, rng, long = 0, [], time.time(), np.random.default_rng(1), 0
    each = [0] * len(sets)
    while n < a.rounds if a.rounds else time.time() - t0 < a.seconds:
        i = 3 if n % 2 else (0, 1, 2, 4)[n // 2 % 4]                     # (half on B 5 + A 4: the one that differed once, before the RAM was slowed)
        each[i] += 1
        k = dict(delay_us=int(rng.choice([0, 5, 30, 150, 600])), card_delay_us=int(rng.choice([0, 10, 100, 500])), seed=int(rng.integers(1 << 30)), early=int(rng.integers(2)), land_after=int(rng.integers(2)))
        x = r.against(ref[i], r.desc(sets[i]), host=2, **k)
        long = max(long, r.res.us)
        n += 1
        bad += [(i, k, x[:8])] if x else []
        if n % 1000 == 0:
            print(f"{n} rounds, {len(bad)} differ, {time.time() - t0:.0f} s", flush=True)
    say(not bad, f"{n} rounds, {each[3]} of them B 5 + A 4 ({n * 40 * 2} layer hand-overs a buffer at most) with random delays of up to 600 us in every host step and copy and 500 us on the card's streams: {bad[:3] or 'every result has the reference bits'}; the longest round {long / 1e3:.0f} ms")
    hits = [r.round(r.desc(sets[1]), host=2, broken=6, delay_us=30, seed=i) or r.res.reread for i in range(5)]
    say(all(hits), f"the same with one read after RET: changed values {hits}")
    return say.end(r)


def faults(a):
    r, say = Rounds(a.arch, (8, 8)), Report()
    r.load(A, B, E, F)
    w = [(F, 3), (E, 2), (B, 4), (A, 3)]
    d = r.desc(w)
    ref = r.ref(d)
    BY = ("host", "igpu", "card", "link")
    NAME = {v: k for k, v in AT.items()}
    text = lambda f: f"{'stopped at' if f & 255 == 7 else 'timeout at'} {NAME.get(f >> 8 & 255, '?')} {'AB'[f >> 16 & 255]} layer {f >> 24}"
    cells = [(k, l, g) for k in ("pub", "ret", "r1") for l in (0, 20, 39) for g in (0, 1)] + [("engram", j, 0) for j in (0, 1)] + [(k, 0, g) for k in ("taps", "head") for g in (0, 1)]
    OFF = {1: 0x3000, 2: 0x5000, 3: 0x7000, 4: 0x9000, 5: 0xB000, 6: 0xD000}
    with open(LOCK, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        t0 = time.time()
        r.run(d, host=2)
        print(f"launches of a whole round of two groups: {r.res.launches}, {r.res.launches0} on the first stream; queued in {r.res.submit_us / 1e3:.2f} ms", flush=True)
        base = r.res.us / 1e3
        worst = direct = 0
        for k, l, g in cells:
            for after in (0, 1) if k == "engram" else (0,):
                t = time.time()
                rc = r.round(d, host=2, withhold=AT[k], w_group=g, w_layer=l, wait_ms=float(a.wait_ms), land_after=after)
                ms = (time.time() - t) * 1e3
                why = {BY[i]: r.res.why[i] for i in range(4) if r.res.why[i]}
                layer = (1, 14)[l] if k == "engram" else l
                # right: each line names a flag of its round that is not up; the withheld one itself unless a wait behind it ended first
                up = lambda f: C.c_int32(int(r.slab[OFF[f >> 8 & 255] + (0 if f >> 8 & 255 == 6 else f >> 16 & 255) * 4096 + 64 * (f >> 24 if f >> 8 & 255 < 4 else int(f >> 24 == 14)):][:4].view(np.uint32)[0]) - r.res.round).value >= 0
                named = any(f >> 8 & 255 == AT[k] and f >> 24 == layer and (f >> 16 & 255 == g or k == "engram") for f in why.values())
                direct += named
                ok = rc and why and any(f & 255 == 1 for f in why.values()) and all(f & 255 in (1, 7) and not up(f) for f in why.values()) and all(r.res.epoch[i] == r.res.round for i in range(4) if r.res.why[i]) and ms < a.wait_ms + 100
                worst = max(worst, ms)
                say(bool(ok), f"no {k:6s} {'AB'[g] if k != 'engram' else ' '} layer {layer:2d}{', landed after the launches' if after else ''}: ended after {ms:4.0f} ms: " + "; ".join(f"{b} {text(f)}" for b, f in why.items()) + ("" if named else "  (the withheld flag is not named)"))
                r.so.rl_reset()
        x = r.against(ref, d, host=2)
        say(not x, f"after {len(cells) + 2} faults ({direct} name the withheld flag) and new flags the round has its first bits; every waiter ended within {worst:.0f} ms (limit {a.wait_ms} ms a wait, a round {base:.0f} ms); {time.time() - t0:.0f} s")
    return say.end(r)


def exit_(a):
    """One fault, then the way out the engine takes: a message and a normal end of the process."""
    r = Rounds(a.arch, (8, 8))
    r.load(A)
    rc = r.round(r.desc([(A, 6)]), host=2, withhold=AT["ret"], w_group=1, w_layer=20, wait_ms=float(a.wait_ms))
    print("fault lines", [hex(x) for x in r.res.why], flush=True)
    return 7 if rc else 0


def memory(a):
    def smi():
        o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        return next((int(v) for p, v in (x.split(",") for x in o.splitlines()) if int(p) == os.getpid()), None)
    m = 1 << 20
    print(f"before anything: this process holds {smi()} MiB (its context)")
    r = Rounds(a.arch, (8, 8))
    r.load(A, B, E, F)
    for w in ([(F, 4), (E, 4), (B, 4), (A, 4)], [(A, 1)]):
        for h, want in ((0, 0), (1, 0), (3, 64)):
            r.run(r.desc(w, True, h, want), host=2)
    u = smi()
    print(f"MiB: weights with the head and both Engram projections {r.weight_bytes / m:.0f}, RoPE {r.rope_bytes / m:.0f}, pools, rings and raw stores ({SLOTS} slots) {r.state_bytes / m:.0f}, scratch of two groups of 8 rows {r.scratch_bytes / m:.0f}; "
          f"allocated {(Arena.held + r.scratch_bytes) / m:.0f}, of which {(Arena.held - Arena.used) / m:.0f} is the loader's rounding; split sums used {r.so.rl_zmax() / m:.1f} a group")
    print(f"after rounds of 16 rows: this process holds {u} MiB; the 3080 has 9,878 free: {9878 - u} left")
    print("RESULT:", "PASS" if u <= 9878 else "FAIL")
    return u > 9878


def mix(a):
    r = Rounds(a.arch, (8, 8))
    r.load(OLD)
    for i, v in enumerate(a.esc):
        esc, *more = v.replace(",", ":").split(":")
        kv = dict(m.split("=") for m in more)
        o = r.opts(bare=1 - a.whole, head=a.whole, taps=a.whole, engram=int(a.engram), early=int(a.early), fifo=int(a.fifo), wait_ms=5000.0)
        os.environ.update({"ESC": esc, "JIT": ".04", "REP": str(a.rep), "HS": "0", "GSC": "1", "PCIE": "6.6"} | kv)
        with open(LOCK, "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            u = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,clocks.sm", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            t0 = time.time()
            rc = r.so.rl_mix(f"{a.out}_{a.names[i] if a.names else esc}.txt".encode(), C.byref(o))
        print(f"{v}: {time.time() - t0:.0f} s, {'FAULT' if rc else 'no fault'}; the card before: {u}", flush=True)
        if rc:
            return 1
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("check", "reuse", "faults", "exit", "memory", "mix"))
    p.add_argument("out", nargs="?")
    p.add_argument("esc", nargs="*", default=[])
    p.add_argument("--names", nargs="*")
    p.add_argument("--rows", type=lambda s: [int(x) for x in s.split(",")], default=list(range(1, 17)))
    p.add_argument("--arch", type=int, default=89)
    p.add_argument("--rep", type=int, default=9)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--ref")
    p.add_argument("--seconds", type=int, default=120)
    p.add_argument("--rounds", type=int, default=0, help="reuse: this many rounds instead of --seconds")
    p.add_argument("--wait-ms", type=int, default=300)
    for n in ("engram", "early", "fifo"):
        p.add_argument("--" + n, action="store_true")
    p.add_argument("--whole", action="store_const", const=1, default=0, help="mix: the glue's upload, embedding, taps and head inside the round")
    a = p.parse_args()
    sys.exit({"check": check, "reuse": reuse, "faults": faults, "exit": exit_, "memory": memory, "mix": mix}[a.mode](a) and (7 if a.mode == "exit" else 1) or 0)
