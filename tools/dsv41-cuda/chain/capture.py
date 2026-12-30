"""The card's kernels against numbers captured from the pair (TF_DS_CAPTURE, zig/src/families/dsv41/capture.zig).

  capture.py run DIR [--rounds 1,2] [--layers 0-39] [--no-free] [--arch 86] [--break STEP[@LAYER]]     the comparison and its verdict
  capture.py synth DIR [--pos 40001] [--rounds 1]    a capture in the same format from the stand-in kernels (gate 1's, no card kernel)
  capture.py files DIR                               only the files: complete, unbroken, the ranks alike

Per layer, from production's own inputs of that layer:
  steps    each output against float64 on the inputs that step itself had: the card's on the card's, production's on production's
  layer    the outputs against ONE float64 chain through the layer: the errors both have piled up by then, and card to production
  choices  index ids, pool blocks, experts, tokens: how many differ, and by what margin the float64 scores decide them
Free run: 40 layers from the captured first streams, windows and pools; the card's, and float64's with every step correctly rounded.
The routed experts are not on this machine: their sum is held at production's, (P0 + P1) - S, S being float64's shared expert on
production's own input. So a free run does not show how the experts would have answered the card's slightly other input.

THE CRITERIA (LIMITS) were written and committed before any capture existed. Each line below is GOOD, BAD or, between, UNSETTLED;
the verdict is the worst line. "Exact" is float64 with every stored value correctly rounded.
  1 steps       GOOD: every card output is inside its fp32 bound. BAD: one is not. (UNSETTLED if production is past the same bound there.)
  2 layer       card error / production error against the same chain, the median over layers, for the attention output, the ffn input,
                and q. GOOD <= 1.5, BAD > 3. A single layer where both made the same choices as exact: GOOD <= 4, BAD > 10,
                production's error counted as at least 2.5e-4 there (a quarter of what storing in bf16 costs by itself).
  3 choices     card and production differ in at most 2 x as many ids (or experts) as exact and production do, plus 2 a round: GOOD;
                more than 4 x plus 8: BAD.
  4 free run    distance of the card's logits from production's / exact's from production's (at least the same 2.5e-4). GOOD <= 2, BAD > 4.
                The same for the head alone on production's last streams.
  5 top-1       the same token in every row, or production's own lead over the card's token is under 2 x the largest change exact
                makes to production's logits in that row: GOOD. A flip with a lead over 4 x that: BAD.
  6 reference   production itself is within 2 % (nrmse) of exact in every step. Else UNSETTLED: this file and production then disagree
                about a definition, and no statement about the card holds from there on.
GOOD does not say the replies are the same: two correct roundings differ, and some tokens will.
Both floors of 2.5e-4 were added after synthetic captures (stand-in kernels, no pair) gave false alarms at errors of 1e-6 to 7e-5."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import cuda as H
import chain as Ch
import ref as X
import steps as S
import weights as W
from chain import b16, to64
from ref import R as RF, bf
from weights import D, RATIO

LIMITS = dict(median=(1.5, 3), layer=(4, 10), floor=2.5e-4, choices=((2, 2), (4, 8)), free=(2, 4), top1=(2, 4), reference=0.02)
SCHEMA = "dsv41-capture/1"
DT = {"bfloat16": np.uint16, "float16": np.float16, "float32": np.float32, "int32": np.int32, "int64": np.int64, "uint8": np.uint8}
HALVES = {"q": 1, "o": 1, "xo": 0, "u": 1, "xb": 1, "e_in": 1}       # the tensors of which each rank holds its half: the axis they join on
NL = W.NL
nr = lambda g, e: float(np.linalg.norm(to64(g) - to64(e)) / max(np.linalg.norm(to64(e)), 1e-300))


# ---- the files ----------------------------------------------------------------------------------------------------
def plan(pos):
    """[(name, layer, dtype, shape)] in the order capture.zig writes them, from the round's positions alone."""
    R, last, o = len(pos), pos[-1], []
    t = lambda n, l, d, *s: o.append((n, l, d, s))
    bf_, fp, hf = "bfloat16", "float32", "float16"
    for l in range(NL):
        if l == 0 or l in W.ENGRAM:
            t("h_in", l, bf_, R, 4, D), t("pre_in", l, fp, R, 4)
        if l in W.ENGRAM:
            t("e_in", l, bf_, R, 3072)
        t("ring", l, bf_, S.RING, 512)
        if l in W.KV_SRC and RATIO[l] == 2:
            t("raw_kv", l, fp, S.RAW, 512), t("raw_sc", l, fp, S.RAW, 512)
        if l in W.ENGRAM:
            t("h_gate", l, bf_, R, 4, D), t("ekv", l, bf_, R, 5 * D)
        for s, x in (("a", "h1"), ("f", "h2")):
            t(x, l, bf_, R, 4, D), t("pre_" + s, l, fp, R, 4), t("post_" + s, l, fp, R, 4), t("comb_" + s, l, fp, R, 4, 4), t("xA" if s == "a" else "xF", l, bf_, R, D)
            if s == "f":
                break
            t("qa", l, bf_, R, 1280), t("ykv", l, bf_, R, 512), t("qr", l, bf_, R, 1280), t("kout", l, bf_, R, 512), t("xq", l, hf, R, 1280)
            t("q", l, bf_, R, 32, 512), t("o", l, bf_, R, 32, 512), t("xo", l, hf, 4, R, 4096), t("u", l, bf_, R, 4096), t("xb", l, hf, R, 4096)
            if l in W.KV_SRC:
                t("ckv", l, bf_ if RATIO[l] == 1 else fp, R, 512)
                if RATIO[l] == 2:
                    t("cgate", l, fp, R, 512)
                t("lat_roped", l, bf_, R, 512), t("ikp", l, bf_, R, 128)
            if l in W.IDX_SRC:
                t("xiq", l, hf, R, 1280), t("iq4", l, bf_, R, 32, 128), t("iw", l, bf_, R, 32)
                if l == 20:
                    t("cblk", l, "int32", R, 2048)
            if RATIO[l]:
                t("top", l, "int64", R, 512)
            t("ga", l, fp, 2, R, D)
        t("gl", l, fp, R, 20, 384), t("pick", l, "int32", R, 7), t("wts", l, fp, R, 7), t("gm", l, fp, 2, R, D)
    t("h_last", NL, bf_, R, 4, D), t("pre_last", NL, fp, R, 4), t("xc", NL, bf_, R, D), t("logits", NL, fp, R, 129280)
    for l in W.KV_SRC:
        n = last // RATIO[l] + 1
        t("comp", l, "uint8", n, 256), t("comp_s", l, "uint8", n, 32), t("ikeys", l, "uint8", n, 64), t("ikeys_s", l, "uint8", n, 4)
    return o


class Broken(Exception):
    pass


class Round:
    """One captured round, the ranks' halves joined; every file and shared tensor checked first."""

    def __init__(s, d, n, check=True):
        head, bins, at = [], [], []
        for k in (0, 1):
            f = f"{d}/r{n}.rank{k}"
            j = json.loads(Path(f + ".json").read_text())
            b = np.fromfile(f + ".bin", np.uint8)
            if j["schema"] != SCHEMA or j["rank"] != k or j["round"] != n:
                raise Broken(f"{f}: not round {n} of rank {k} in {SCHEMA}")
            if b.size != j["bytes"] or (check and hashlib.sha256(b).hexdigest() != j["sha256"]):
                raise Broken(f"{f}.bin: {b.size} bytes, not the {j['bytes']} with the recorded sha256")
            head.append(j), bins.append(b)
            at.append({(t[0], t[1]): t for t in j["tensors"]})
        same = ("ids", "pos", "slot", "base", "bucket")
        if any(head[0][k] != head[1][k] for k in same):
            raise Broken(f"round {n}: the ranks' files are of different rounds")
        s.n, s.ids, s.pos, s.base, s.R = n, head[0]["ids"], np.array(head[0]["pos"]), head[0]["base"], len(head[0]["ids"])
        s.bucket = head[0]["bucket"]
        want = plan(head[0]["pos"])
        if s.bucket <= 16384:                                       # every block is in the pool: no choice of blocks (round.zig has_cblk)
            want = [t for t in want if t[0] != "cblk"]
        for k in (0, 1):
            got = [(t[0], t[1], t[2], tuple(t[3])) for t in head[k]["tensors"]]
            if got != want:
                raise Broken(f"round {n} rank {k}: the tensors are not the plan's, first at {next(((g, w) for g, w in zip(got, want) if g != w), 'the end')}")
        s.t, s.differ = {}, []
        for n_, l, dt, sh in want:
            p = [bins[k][at[k][n_, l][4]:][:at[k][n_, l][5]].view(DT[dt]).reshape(sh) for k in (0, 1)]
            if n_ in HALVES:
                s.t[n_, l] = np.concatenate(p, HALVES[n_])
                continue
            own = [head[k]["own"] for k in (0, 1)]
            if n_ == "cblk" and own[0] != [0, s.R]:                   # a rank makes and keeps the pool of the rows it scores only
                if sorted(i for a, b in own for i in range(a, b)) != list(range(s.R)):
                    raise Broken(f"round {n}: the ranks' index rows {own} are not the round's")
                s.t[n_, l] = np.concatenate([p[k][own[k][0]:own[k][1]] for k in sorted((0, 1), key=lambda k: own[k][0])])
                continue
            s.t[n_, l] = p[0]
            if check and p[0].tobytes() != p[1].tobytes():
                s.differ.append(f"{n_}.{l}")
        if s.differ:
            raise Broken(f"round {n}: the ranks differ in what both compute: {s.differ[:8]} ({len(s.differ)})")
        if np.any(np.diff(s.pos) != 1):
            raise Broken(f"round {n}: positions {s.pos.tolist()} are not consecutive")

    def __call__(s, n, l):
        return s.t[n, l]


def write(d, n, pos, ids, get):
    """A round's four files; get(name, layer, rank) gives the arrays."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    split = pos[-1] >= 131072                                   # round.zig indexSplit: 3 rows are split past 128K positions
    own = [[0, 2], [2, 3]] if split else [[0, len(pos)]] * 2
    for k in (0, 1):
        buf, ix = bytearray(), []
        for nm, l, dt, sh in plan(pos):
            a = np.ascontiguousarray(get(nm, l, k))
            if nm == "cblk" and split:                                          # as on the pair: the rows the other rank scored are stale
                a = a.copy()
                a[[i for i in range(len(pos)) if not own[k][0] <= i < own[k][1]]] = 0x55555555
            assert a.dtype == DT[dt] and a.shape == tuple(sh), (nm, l, a.dtype, a.shape, sh)
            buf += bytes(-len(buf) % 64)
            ix.append([nm, l, dt, list(sh), len(buf), a.nbytes])
            buf += a.tobytes()
        with open(d / f"r{n}.rank{k}.bin", "xb") as f:
            f.write(buf)
        with open(d / f"r{n}.rank{k}.json", "x") as f:
            json.dump(dict(schema=SCHEMA, rank=k, round=n, ids=[int(i) for i in ids], pos=[int(p) for p in pos], slot=0, base=0, bucket=65536, own=own[k], split_keys=split, bytes=len(buf),
                           sha256=hashlib.sha256(buf).hexdigest(), tensors=ix), f)


# ---- a layer's inputs, as chain.py's Case has them ------------------------------------------------------------------
class Layer:
    """post: the pending partials' coefficients (None at layer 0 and after an Engram gate: the streams are ready).
    pool: {comp, comp_s, ikeys, ikeys_s} of the layer's kv source; top, cblk: what the last index layer / layer 20 chose."""

    def __init__(s, lins, tabs, l, pos, h, pre, pending, ring, raw=None, pool=None, top=None, cblk=None):
        s.l, s.ratio, s.pool = l, RATIO[l], pool
        R, r = len(pos), s.ratio
        s.lin = lambda n, k=l: lins(k, n)
        s.cos, s.sin = tabs[r != 0]
        eye = np.tile(np.eye(4, dtype=np.float32), (R, 1, 1))
        post, comb, G = pending or (np.zeros((R, 4), np.float32), eye, np.zeros((2, R, D), np.float32))
        s.G = np.asarray(G, np.float32)
        a = s.a = dict(h=h, pre=pre, post=post, comb=comb, ring=ring, pos=pos, slot=pos % S.RING, big=np.full(R, 1 << 40))
        s.ring0 = bf(ring)
        s.vis = a["vis"] = (pos + 1) // 2 if r == 2 else pos + 1
        s.scratch = S.CTX // 2 - 1 if r == 2 else None
        g = pos // 2
        a["gpos"], a["ctarget"] = (g * 2, np.where(pos % 2 == 1, g, S.CTX // 2 - 1)) if r == 2 else (pos, pos)
        a["rslot"], a["gi"] = pos % S.RAW, np.stack([(g * 2) % S.RAW, (g * 2 + 1) % S.RAW], 1)
        s.raw = raw
        if raw:
            a["raw_kv"], a["raw_sc"] = raw
        if r:
            a["comp"], a["comp_s"] = pool["comp"], pool["comp_s"]
            if l in W.IDX_SRC:
                a["ikeys"], a["ikeys_s"] = pool["ikeys"], pool["ikeys_s"]
            else:
                a["top"] = top
            if l in W.IDX_SRC and l > 20:
                a["cblk"] = cblk
        s._keys = None

    @property
    def keys(s):
        if s._keys is None:
            s._keys = RF.fp4_unpack(s.a["ikeys"], s.a["ikeys_s"], 32, False).astype(np.float32)
        return s._keys

    load = Ch.Case.load


def captured_layer(c, lins, tabs, l):
    """Layer l from production's own state before it."""
    e = l in W.ENGRAM
    h, pre = (c("h_gate" if e else "h_in", l), c("pre_in", l)) if e or l == 0 else (c("h2", l - 1), c("pre_f", l - 1))
    pend = None if e or l == 0 else (c("post_f", l - 1), c("comb_f", l - 1), c("gm", l - 1))
    src = W.kv_source(l)
    pool = {k: c(k, src) for k in ("comp", "comp_s", "ikeys", "ikeys_s")} if RATIO[l] else None
    raw = [c("raw_kv", l), c("raw_sc", l)] if l in W.KV_SRC and RATIO[l] == 2 else None
    return Layer(lins, tabs, l, c.pos, h, pre, pend, c("ring", l), raw, pool, c("top", l) if RATIO[l] else None, c("cblk", 20) if l > 20 else None)


def production(c, l):
    """What production's round left of layer l, as run_card's {step: {output: raw array}}."""
    R, o = c.R, {}
    o["mix_attn"] = {**({} if l == 0 else {"h1": c("h1", l)}), "pre_a": c("pre_a", l), "post": c("post_a", l), "comb": c("comb_a", l), "xA": c("xA", l)}
    o["dense_in"] = {k: c(k, l) for k in ("qa", "ykv", "ckv", "cgate") if (k, l) in c.t}
    o["q_kv"] = {"qr": c("qr", l), "xq": c("xq", l), "ringrows": c("kout", l), **({"xiq": c("xiq", l)} if l in W.IDX_SRC else {})}
    o["wq_b"] = {"q": c("q", l).reshape(R, -1)}
    if l in W.KV_SRC:
        r = RATIO[l]
        at = [p // r if (p + 1) % r == 0 else None for p in c.pos]
        rows = lambda n: np.stack([np.concatenate([c(n, l)[i], c(n + "_s", l)[i]]) if i is not None else np.zeros(c(n, l).shape[1] + c(n + "_s", l).shape[1], np.uint8) for i in at])
        o["compress"] = {}                                     # the latent was overwritten by its rotation in production: stored_rows() checks the row
        o["index_key"] = {"ikp": c("ikp", l), "ikeys": rows("ikeys")}
    if l in W.IDX_SRC:
        o["index_query"] = {"iq4": c("iq4", l).reshape(R, -1), "iw": c("iw", l)}
        o["index_top"] = {"top": c("top", l), **({"cblk": np.sort(c("cblk", l), 1)} if l == 20 else {})}
    o["attn"] = {"o": c("o", l).reshape(R, -1), "xo": c("xo", l).transpose(1, 0, 2).reshape(R, -1)}
    o["wo_a"] = {"u": c("u", l), "xb": c("xb", l)}
    o["wo_b"] = {"at": c("ga", l).astype(np.float64).sum(0)}
    o["mix_ffn"] = {"h2": c("h2", l), "pre_f": c("pre_f", l), "post": c("post_f", l), "comb": c("comb_f", l), "xF": c("xF", l)}
    o["router"] = {"pick": c("pick", l), "wts": c("wts", l)}
    return o


def stored_rows(c, l):
    """Production's stored compressor rows are FP4 of the rotated latents it left: exact, both captured."""
    r = RATIO[l]
    on = [i for i, p in enumerate(c.pos) if (p + 1) % r == 0]
    if not on:
        return True
    v, codes, sc, _ = X.fp4_row(bf(c("lat_roped", l)[on]), 16, True)
    at = c.pos[on] // r
    return bool(np.array_equal(codes, c("comp", l)[at]) and np.array_equal(sc.view(np.uint8), c("comp_s", l)[at]))


def gate(st, l, h, ekv):
    """tri_kernels.py _engram_gate in float64: [R, 4, D] streams and [R, 5 D] projections (bf16 values) -> Out"""
    qk = (st.plain(l, "engram.q_weight") * st.plain(l, "engram.k_weight")).astype(np.float64)
    k, v = ekv[:, :4 * D].reshape(-1, 4, D), ekv[:, None, 4 * D:]
    rs = 1 / np.sqrt((h * h).mean(-1) + X.EPS) / np.sqrt((k * k).mean(-1) + X.EPS)
    dot = (h * qk * k).sum(-1) * rs / np.sqrt(D)
    g = 1 / (1 + np.exp(-np.sign(np.where(dot < 0, -1, 1)) * np.sqrt(np.maximum(np.abs(dot), 1e-6))))
    e = h + g[..., None] * v
    return X.out(e, X.gamma(64) * (np.abs(h) + np.abs(v)), "bf16")


# ---- the runs -------------------------------------------------------------------------------------------------------
class Lins:
    """The float64 linears of the layer in hand and of its kv source."""

    def __init__(s, st):
        s.st, s.m = st, {}

    def __call__(s, l, n):
        if (l, n) not in s.m:
            s.m[l, n] = X.Linear(s.st, l, n)
        return s.m[l, n]

    def drop(s):
        s.m.clear()


class Free:
    """The state of a free run between layers. The card's and float64's differ only in what makes the layers' outputs."""

    def __init__(s, c, st):
        s.c, s.st = c, st
        s.h, s.pre, s.pend = c("h_in", 0), c("pre_in", 0), None
        s.pool, s.top, s.cblk = {}, None, None

    def layer(s, lins, tabs, l, ekv=None):
        c = s.c
        if l in W.ENGRAM:
            s.settle()
            s.h = b16(gate(s.st, l, bf(s.h), bf(ekv)).value)
        if l in W.KV_SRC:
            s.pool = {k: c(k, l).copy() for k in ("comp", "comp_s", "ikeys", "ikeys_s")}
        raw = [c("raw_kv", l), c("raw_sc", l)] if l in W.KV_SRC and RATIO[l] == 2 else None
        return Layer(lins, tabs, l, c.pos, s.h, s.pre, s.pend, c("ring", l), raw, s.pool, s.top, s.cblk)

    def settle(s):
        """The pending partials into the streams, correctly rounded (no card kernel does this alone)."""
        post, comb, G = s.pend
        s.h, s.pend = b16(X.post(bf(s.h), [G[0].astype(np.float64), G[1].astype(np.float64)], post, comb).value), None

    def after(s, l, o, shared, routed):
        """o: h2, pre_f, post, comb, top, cblk; the rows a kv source stored go into the pool the next layers read"""
        s.h, s.pre = o["h2"], o["pre_f"]
        s.pend = (o["post"], o["comb"], np.stack([routed, shared]).astype(np.float32))
        s.top, s.cblk = o.get("top", s.top), o.get("cblk", s.cblk)
        for n, rows in o["rows"].items():
            for t, (codes, sc) in rows.items():
                s.pool[n][t], s.pool[n + "_s"][t] = codes, sc


def card_out(lay, raw):
    """run_card's result as Free.after reads it"""
    o = {**raw["mix_ffn"], **raw.get("index_top", {}), "rows": {}}
    for st_, n, d in (("compress", "comp", 256), ("index_key", "ikeys", 64)):
        if st_ in raw:
            o["rows"][n] = {int(t): (r[:d], r[d:]) for t, r in zip(lay.a["ctarget"], raw[st_][n]) if t != lay.scratch}
    return o


def exact_out(I):
    o = dict(h2=b16(I["h2"]), pre_f=I["pre_f"].astype(np.float32), post=I["post"].astype(np.float32), comb=I["comb"].astype(np.float32), rows={})
    o.update({k: I[k].astype(t) for k, t in (("top", np.int64), ("cblk", np.int32)) if k in I})
    for n, k, bl, e in (("comp", "comp_rows", 16, True), ("ikeys", "ikey_rows", 32, False)):
        if k in I and I[k]:
            t = sorted(I[k])
            _, codes, sc, _ = X.fp4_row(np.stack([I[k][i] for i in t]), bl, e)       # (FP4 of an FP4 row is that row)
            o["rows"][n] = {i: (codes[j], sc[j].view(np.uint8)) for j, i in enumerate(t)}
    return o


def overlap(a, b):
    """how many of a's choices b lacks, all rows together"""
    return int(sum(len(np.setdiff1d(x, y)) for x, y in zip(a, b)))


class Book:
    def __init__(s):
        s.lines, s.steps, s.layer, s.choice, s.margins = [], [], [], {}, []

    def add(s, name, state, text):
        s.lines.append((state, name, text))


def grade(v, lim):
    return "GOOD" if v <= lim[0] else "BAD" if v > lim[1] else "UNSETTLED"


def flat(raw):
    return {k: v for outs in raw.values() for k, v in outs.items()}


def last(raw, step, k):
    return raw[step][k]


CHAIN = (("h1", "mix_attn"), ("xA", "mix_attn"), ("q", "wq_b"), ("o", "attn"), ("at", None), ("h2", "mix_ffn"), ("xF", "mix_ffn"))


def one_layer(st, k, w, dev, lins, tabs, c, l, brk, book, verbose):
    """The card on production's inputs of layer l: steps, layer, choices."""
    lay, R = captured_layer(c, lins, tabs, l), c.R
    raw = Ch.run_card(k, w, dev, lay, R, brk)[1]
    prod = production(c, l)
    if l in W.KV_SRC and not stored_rows(c, l):
        book.add(f"layer {l}", "UNSETTLED", "production's stored compressor rows are not FP4 of its rotated latents")
    card = {(n, o): m for n, o, m in Ch.judge(st, lay, R, raw)}
    prd = {(n if n not in ("wo_a", "wo_b") or not k.pair else "wo_pair", o): m for n, o, m in Ch.judge(st, lay, R, prod)}
    for (n, o), m in card.items():
        book.steps.append((c.n, l, n, o, m, prd.get((n, o))))
    f = Ch.free_run(st, lay, R)
    a, b = flat(raw), flat(prod)
    row = dict(round=c.n, layer=l)
    for o, step in CHAIN:
        if o in b and o in a:
            row[o] = (nr(a[o], f[o]), nr(b[o], f[o]), nr(a[o], b[o]))
    row["ids"] = [overlap(a["top"], b["top"]), overlap(f["top"], b["top"]), overlap(a["top"], f["top"])] if l in W.IDX_SRC else [0, 0, 0]
    row["blocks"] = [overlap(a["cblk"], b["cblk"]), overlap(f["cblk"], b["cblk"]), overlap(a["cblk"], f["cblk"])] if l == 20 else [0, 0, 0]
    pk = [x["pick"][:, :6].astype(int) for x in (a, b, f)]
    row["experts"] = [overlap(pk[0], pk[1]), overlap(pk[2], pk[1]), overlap(pk[0], pk[2])]
    book.layer.append(row)
    margins(st, c, lay, l, a, b, book)
    return raw, f


def margins(st, c, lay, l, a, b, book):
    """Where card and production chose differently: how far the float64 score of each such choice is from the last one taken."""
    for r in range(c.R):
        if l in W.IDX_SRC and len(d := np.setxor1d(a["top"][r], b["top"][r])):
            ids = np.union1d(a["top"][r], b["top"][r])
            s, _ = X.scores(bf(b["iq4"][r]).reshape(32, 128), bf(b["iw"][r]), lay.keys[ids].astype(np.float64))
            cut = np.sort(s)[-512]
            book.margins.append((c.n, l, r, "ids", len(d) // 2, float(np.abs(s[np.isin(ids, d)] - cut).max() / max(abs(cut), 1e-300))))
        if len(d := np.setxor1d(a["pick"][r, :6], b["pick"][r, :6])):
            _, _, _, sel, *_ = X.route(bf(b["xF"][r:r + 1]), st.plain(l, "ffn.gate.weight"), st.plain(l, "ffn.gate.bias"))
            cut = np.sort(sel[0])[-6]
            book.margins.append((c.n, l, r, "experts", len(d) // 2, float(np.abs(sel[0][d.astype(int)] - cut).max())))


def engram_card(k, w, dev, t, e_in, R):
    t.b["counters"].fill(0)
    t.b["eg"].up(e_in)
    s = S.Steps(k, w, t, dev, R)
    for f in ("engram_rot", "engram_lin"):
        k.step = f
        getattr(s, f)()
    H.sync()
    return b16(t.b["yeg"].down((R, 5 * D), np.float32).astype(np.float64))


def head_card(k, w, dev, t, h, pre, R):
    for b in ("counters", "sel"):
        t.b[b].fill(0)
    t.b["h"].up(h)
    t.b["pre"].up(pre)
    s = S.Steps(k, w, t, dev, R)
    for f in ("head_norm", "head_lin", "head_pick"):
        k.step = f
        getattr(s, f)()
        H.sync()
    return {o: Ch.read(t, o, R, 0) for o in ("xN", "logits", "tok")}


def head_exact(st, lin, h, pre):
    x = X.collapse_norm(bf(h), pre, st.norm())
    return x, lin(lin.rot(x.value).value).value


def ratio(a, b):
    return a / b if b > 0 else (1.0 if a == 0 else float("inf"))


def verdict(book, heads, limits=LIMITS):
    """The six criteria over everything gathered."""
    out = [(m, p, f"round {n} layer {l} {s}.{o}") for n, l, s, o, m, p in book.steps if not m["ok"]]
    if not out:
        book.add("1 steps", "GOOD", f"all {len(book.steps)} card outputs inside their fp32 bounds")
    for m, p, at in out[:6]:
        both = p is not None and not p["ok"] and "max_of_bound" in p and p["max_of_bound"] >= m.get("max_of_bound", np.inf) / 2
        book.add("1 steps", "UNSETTLED" if both else "BAD", f"{at}: {Ch.verdict_line(m)}" + (f"; production there: {Ch.verdict_line(p)}" if p else "") + (f" (first of {len(out)})" if at == out[0][2] else ""))
    for o in ("q", "at", "xF"):
        v = [(ratio(*r[o][:2]), r) for r in book.layer if o in r]
        if not v:
            continue
        med = float(np.median([x for x, _ in v]))
        book.add("2 layer", grade(med, limits["median"]), f"{o}: card error / production error, median {med:.2f} over {len(v)} layers")
        same = [(r[o][0] / max(r[o][1], limits["floor"]), r) for _, r in v if not any(r[q][1] or r[q][2] for q in ("ids", "blocks", "experts"))]
        if same:
            x, r = max(same, key=lambda y: y[0])
            book.add("2 layer", grade(x, limits["layer"]), f"{o}: worst single layer {x:.2f} (round {r['round']} layer {r['layer']}: {r[o][0]:.1e} against {r[o][1]:.1e}), {len(same)} layers with the same choices")
    rounds = len({r["round"] for r in book.layer}) or 1
    for q in ("ids", "blocks", "experts"):
        n = [sum(r[q][i] for r in book.layer) for i in range(3)]
        g, b = ([m * n[1] + p * rounds for m, p in limits["choices"]])
        book.add("3 choices", grade(n[0], (g, b)), f"{q}: card and production differ in {n[0]}, exact and production in {n[1]}, card and exact in {n[2]}")
    for hd in heads:
        cp, ep, ce = nr(hd["card"], hd["prod"]), nr(hd["exact"], hd["prod"]), nr(hd["card"], hd["exact"])
        q = cp / max(ep, limits["floor"])
        book.add(hd["what"], grade(q, limits["free"]), f"round {hd['round']}: logits card to production {cp:.2e}, exact to production {ep:.2e} (ratio {q:.2f}), card to exact {ce:.2e}")
        for r in range(len(hd["prod"])):
            p, a, e = (hd[x][r].astype(np.float64) for x in ("prod", "card", "exact"))
            i, j = int(p.argmax()), int(a.argmax())
            lead = np.sort(p)[-1] - np.sort(p)[-2]
            if i == j:
                book.add("5 top-1", "GOOD", f"round {hd['round']} row {r}, {hd['what'][2:]}: token {i} in both, production's lead {lead:.3f}, largest change by the card {np.abs(a - p).max():.3f}")
            else:
                x = ratio(p[i] - p[j], np.abs(e - p).max())
                book.add("5 top-1", grade(x, limits["top1"]), f"round {hd['round']} row {r}, {hd['what'][2:]}: production {i}, card {j}, exact {int(e.argmax())}; production's lead over the card's token {p[i] - p[j]:.4f}, "
                         f"{x:.1f} x exact's largest change {np.abs(e - p).max():.4f}")
    far = {}
    for n, l, s, o, _, p in book.steps:
        if p and p.get("nrmse", 0) > limits["reference"]:
            far.setdefault((s, o), []).append((p["nrmse"], n, l))
        if p and "max_of_bound" not in p and not p["ok"]:
            far.setdefault((s, o), []).append((1.0, n, l))
    for (s, o), v in far.items():
        x, n, l = max(v)
        book.add("6 reference", "UNSETTLED", f"{s}.{o}: production is {x:.1e} from the reference (round {n} layer {l}, {len(v)} places): a definition differs, or the choice is outside the bound")
    if not far:
        book.add("6 reference", "GOOD", "production is within 2 % of the reference in every step")
    states = {s for s, *_ in book.lines}
    return "BAD" if "BAD" in states else "UNSETTLED" if "UNSETTLED" in states else "GOOD"


def report(book, verbose):
    worst = {}
    for n, l, s, o, m, p in book.steps:
        if "nrmse" in m:
            q = worst.setdefault((s, o), [0, 0, 0, 0])
            q[0], q[1] = max(q[0], m["max_of_bound"]), max(q[1], m["nrmse"])
            if p:
                q[2], q[3] = max(q[2], p["max_of_bound"]), max(q[3], p["nrmse"])
    print("\nsteps, worst over layers and rounds, each on its own inputs: error / bound and nrmse, card | production (- : not captured)")
    for (s, o), q in worst.items():
        print(f"  {s:12s} {o:9s} {q[0]:6.3f} {q[1]:.1e} | " + (f"{q[2]:6.3f} {q[3]:.1e}" if q[3] or q[2] else "     -"))
    print("\nlayers, nrmse against one float64 chain from production's inputs: card / production / card to production; differing ids, experts (card-production, exact-production)")
    for r in book.layer:
        print(f"  round {r['round']} layer {r['layer']:2d} " + "  ".join(f"{o} " + "/".join(f"{x:.1e}" for x in r[o]) for o in ("q", "at", "xF") if o in r) + f"  ids {r['ids'][0]},{r['ids'][1]}  experts {r['experts'][0]},{r['experts'][1]}")
    if book.margins:
        print("\nwhere card and production chose differently: distance of those float64 scores from the last one taken (ids: relative; experts: sqrt-sigmoid score)")
        for n, l, r, what, cnt, m in book.margins if verbose else sorted(book.margins, key=lambda x: -x[5])[:12]:
            print(f"  round {n} layer {l} row {r}: {cnt} {what}, at most {m:.1e}")


def run(a):
    st = W.Store()
    rounds = [Round(a.dir, n) for n in (a.rounds or sorted(int(p.name[1:].split(".")[0]) for p in Path(a.dir).glob("r*.rank0.json")))]
    if not rounds:
        raise Broken(f"no capture in {a.dir}")
    print(f"capture: {len(rounds)} rounds, " + "; ".join(f"{c.n}: tokens {c.ids} at {c.pos.tolist()}" for c in rounds) + "; both ranks' shared tensors equal", flush=True)
    k = S.Kernels(a.use, a.arch, True)
    R = rounds[0].R
    if any(c.R != R for c in rounds) or R > S.MAXR or max(c.pos[-1] for c in rounds) >= S.CTX // 2 * 2 - 2:
        raise Broken("rounds of one width of at most 4 rows, below position 262,142")
    tabs, dev, lins = {c: X.rope_tables(S.CTX, c) for c in (False, True)}, S.Tables(X), Lins(st)
    t = Ch.run_card.state = S.State()
    print(f"sm_{k.arch} code; card kernels: " + (", ".join(f"{n} {k.info[n]['commit']}" for n in k.use) or "none (stand-ins)"), flush=True)
    book, (brk, at) = Book(), (a.brk.split("@") + [None])[:2] if a.brk else (None, None)
    hit = lambda l: brk if brk and (at is None or int(at) == l) else None
    free = {c.n: (Free(c, st), Free(c, st)) for c in rounds}
    walk = not a.no_free and a.layers == list(range(NL))
    for c in rounds:
        e = np.repeat(st.embed(np.array(c.ids))[:, None], 4, 1)
        if not np.array_equal(e, c("h_in", 0)):
            book.add("6 reference", "UNSETTLED", f"round {c.n}: the first streams are not the embeddings of the captured tokens")
    for l in a.layers:
        t0, w = time.time(), S.LayerDev(st, l)
        we = S.LayerDev(st, l, engram=True) if l in W.ENGRAM else None
        for c in rounds:
            fc, fe = free[c.n]
            ek = ee = None
            if we:
                ek = engram_card(k, we, dev, t, c("e_in", l), c.R)
                lin = lins(l, "engram.wkv")
                y = lin(lin.rot(bf(c("e_in", l))).value, "bf16")
                ee = b16(y.value)
                g = gate(st, l, bf(c("h_in", l)), bf(c("ekv", l)))
                for o, m, p in (("ekv", Ch.compare(ek, y, 0.05), Ch.compare(c("ekv", l), y, 0.05)), ("gate", dict(ok=True, why="float64 on the host: no card kernel"), Ch.compare(c("h_gate", l), g))):
                    book.steps.append((c.n, l, "engram", o, m, p))
            raw, f = one_layer(st, k, w, dev, lins, tabs, c, l, hit(l), book, a.verbose)
            if walk:
                sh = lins(l, "ffn.shared_experts.w2")
                w1, w3 = (lins(l, f"ffn.shared_experts.{n}") for n in ("w1", "w3"))
                x = bf(c("xF", l))
                S64 = sh(sh.rot(X.swiglu(w1(w1.rot(x).value).value, w3(w3.rot(x).value).value)).value).exact
                routed = c("gm", l).astype(np.float64).sum(0) - S64
                lay = fc.layer(lins, tabs, l, ek)
                rc = Ch.run_card(k, w, dev, lay, c.R, hit(l))[1]
                fc.after(l, card_out(lay, rc), rc["shared_out"]["s"], routed)
                le = fe.layer(lins, tabs, l, ee)
                I = Ch.free_run(st, le, c.R)
                fe.after(l, exact_out(I), I["s"], routed)
        w.free()
        if we:
            we.free()
        if l + 1 not in W.IDX_SRC or l + 1 in W.KV_SRC:
            lins.drop()
        r = book.layer[-1]
        print(f"  layer {l:2d} [{time.time() - t0:4.1f} s]" + (f"  free run, ffn input against production's: card {nr(rc['mix_ffn']['xF'], c('xF', l)):.1e}, exact {nr(I['xF'], c('xF', l)):.1e}" if walk else ""), flush=True)
    heads = []
    if a.layers[-1] == NL - 1:
        w, lin = S.LayerDev(st, None), X.Linear(st, None, "head")
        for c in rounds:
            xc, ex = head_exact(st, lin, c("h_last", NL), c("pre_last", NL))
            q = head_card(k, w, dev, t, c("h_last", NL), c("pre_last", NL), c.R)
            book.steps += [(c.n, NL, "head", "xN", Ch.compare(q["xN"], xc), Ch.compare(c("xc", NL), xc))]
            one = dict(round=c.n, what="4 head alone", card=q["logits"], prod=c("logits", NL), exact=ex)
            # production's h_last by its own pending partials
            book.steps.append((c.n, NL, "head", "h_last", dict(ok=True, why="float64 on the host: no card kernel"),
                               Ch.compare(c("h_last", NL), X.post(bf(c("h2", NL - 1)), list(c("gm", NL - 1).astype(np.float64)), c("post_f", NL - 1), c("comb_f", NL - 1)))))
            heads.append(one)
            if walk:
                fc, fe = free[c.n]
                fc.settle(), fe.settle()
                q = head_card(k, w, dev, t, fc.h, fc.pre, c.R)
                if not np.array_equal(q["tok"], q["logits"].argmax(1)):
                    book.add("5 top-1", "BAD", "the card's token is not its logits' first maximum")
                heads.append(dict(round=c.n, what="4 free run", card=q["logits"], prod=c("logits", NL), exact=head_exact(st, lin, fe.h, fe.pre)[1]))
        w.free()
    v = verdict(book, heads)
    report(book, a.verbose)
    print("\ncriteria")
    for s, n, x in book.lines:
        print(f"  {s:9s} {n:12s} {x}")
    print(f"card memory in use by this run {H.total / 1e9:.2f} GB\nVERDICT: {v}" + ("" if walk else " (no free run: partial)"))
    return 0 if v == "GOOD" else 1 if v == "BAD" else 2


# ---- a synthetic capture --------------------------------------------------------------------------------------------
def synth(a):
    """Forty layers of the stand-in kernels, their outputs written as both ranks' files. Windows and pools: rounds.py's
    synthetic state; the routed experts: noise with w2's output scales; Engram rows: noise. Nothing in it is production's."""
    import rounds as Rd
    st = W.Store()
    z = Rd.inputs(st)
    k, tabs, dev, lins = S.Kernels([], a.arch, False), {c: X.rope_tables(S.CTX, c) for c in (False, True)}, S.Tables(X), Lins(st)
    t = Ch.run_card.state = S.State()
    for n in a.rounds or [1]:
        g, R = np.random.default_rng([7, n]), 3
        pos = np.arange(a.pos + 3 * (n - 1), a.pos + 3 * n)
        ids = g.integers(0, 100000, R)
        T = {("h_in", 0): np.repeat(st.embed(ids)[:, None], 4, 1), ("pre_in", 0): np.tile(np.float32([1, 0, 0, 0]), (R, 1))}
        for l in range(NL):
            T["ring", l] = z[f"ring{l}"]
            if l in W.KV_SRC:
                T.update({(q, l): z[f"{q}{l}"] for q in ("raw_kv", "raw_sc") if RATIO[l] == 2})
                m = int(pos[-1]) // RATIO[l] + 1
                T.update({(q, l): np.array(z[f"{q}{l}"][:m]).view(np.uint8) for q in ("comp", "comp_s", "ikeys", "ikeys_s")})
            if l in W.ENGRAM:
                T["e_in", l] = b16(g.standard_normal((R, 6144)))
        cap = lambda q, l: T[q, l]
        cap.pos = pos
        s = Free(cap, st)
        for l in range(NL):
            w, ek = S.LayerDev(st, l), None
            if l in W.ENGRAM:
                s.settle()
                T["h_in", l], T["pre_in", l] = s.h, s.pre
                we = S.LayerDev(st, l, engram=True)
                ek = T["ekv", l] = engram_card(k, we, dev, t, T["e_in", l], R)
                we.free()
                s.h = T["h_gate", l] = b16(gate(st, l, bf(s.h), bf(ek)).value)
                s.pend = None
                e, W.ENGRAM = W.ENGRAM, ()                      # the gate is done: the layer starts from its streams
                lay = s.layer(lins, tabs, l)
                W.ENGRAM = e
            else:
                lay = s.layer(lins, tabs, l)
            raw = Ch.run_card(k, w, dev, lay, R)[1]
            v = flat({q: o for q, o in raw.items() if q not in ("mix_attn", "mix_ffn")})
            for x, h, q in (("mix_attn", "h1", "a"), ("mix_ffn", "h2", "f")):
                o = raw[x]
                T[h, l] = o.get(h, s.h)
                T.update({("pre_" + q, l): o["pre_" + q], ("post_" + q, l): o["post"], ("comb_" + q, l): o["comb"], ("xA" if q == "a" else "xF", l): o["xA" if q == "a" else "xF"]})
            for q in ("qa", "ykv", "qr", "xq", "ckv", "cgate", "ikp", "xiq", "iw", "cblk", "u", "xb", "pick", "wts"):
                if q in v:
                    T[q, l] = v[q]
            T["kout", l], T["q", l], T["o", l] = v["ringrows"], v["q"].reshape(R, 64, 512), v["o"].reshape(R, 64, 512)
            T["xo", l] = v["xo"].reshape(R, 8, 4096).transpose(1, 0, 2)
            if l in W.IDX_SRC:
                T["iq4", l] = v["iq4"].reshape(R, 32, 128)
            if "lat" in v:
                T["lat_roped", l] = b16(X.rope(bf(v["lat"]), lay.cos[lay.a["gpos"]], lay.sin[lay.a["gpos"]]).value)
            if RATIO[l]:
                T["top", l] = v.get("top", s.top)
            T["ga", l] = np.stack([v["at"], np.zeros_like(v["at"])])
            T["gl", l] = t.b["gl"].down((R, 20, 384), np.float32)
            noise = X.fwht(g.standard_normal((R, D))) * st.linear(l, "ffn.shared_experts.w2")[2].astype(np.float64)
            routed = (noise / np.sqrt((noise * noise).mean(-1, keepdims=True)) * .3).astype(np.float32)
            T["gm", l] = np.stack([routed, v["s"]])
            s.after(l, card_out(lay, raw), v["s"], routed)
            for q in ("comp", "comp_s", "ikeys", "ikeys_s"):
                if l in W.KV_SRC:
                    T[q, l] = s.pool[q]
            w.free()
            if l + 1 not in W.IDX_SRC or l + 1 in W.KV_SRC:
                lins.drop()
        s.settle()
        T["h_last", NL], T["pre_last", NL] = s.h, s.pre
        w = S.LayerDev(st, None)
        q = head_card(k, w, dev, t, s.h, s.pre, R)
        w.free()
        T["xc", NL], T["logits", NL] = q["xN"], q["logits"]

        def get(nm, l, rank):
            x = T[nm, l]
            if nm not in HALVES:
                return x
            return np.split(x, 2, HALVES[nm])[rank]
        write(a.dir, n, pos.tolist(), ids, get)
        print(f"round {n}: tokens {ids.tolist()} at {pos.tolist()} written to {a.dir}", flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ints = lambda s: [i for x in s.split(",") for i in (range(int(x.split("-")[0]), int(x.split("-")[-1]) + 1))]
    p.add_argument("mode", choices=("run", "synth", "files"))
    p.add_argument("dir")
    p.add_argument("--rounds", type=ints)
    p.add_argument("--layers", type=ints, default=list(range(NL)))
    p.add_argument("--no-free", action="store_true")
    p.add_argument("--use", type=lambda s: [] if s == "none" else s.split(","))
    p.add_argument("--arch", type=int)
    p.add_argument("--pos", type=int, default=40001)
    p.add_argument("--break", dest="brk")
    p.add_argument("--verbose", "-v", action="store_true")
    a = p.parse_args()
    try:
        if a.mode == "files":
            for f in sorted(Path(a.dir).glob("r*.rank0.json")):
                c = Round(a.dir, int(f.name[1:].split(".")[0]))
                print(f"round {c.n}: {c.R} rows at {c.pos.tolist()}, tokens {c.ids}: complete, sha256 right, shared tensors equal")
            sys.exit(0)
        sys.exit(run(a) if a.mode == "run" else synth(a))
    except Broken as e:
        print(f"REFUSED: {e}")
        sys.exit(3)
