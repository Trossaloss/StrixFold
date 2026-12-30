"""Does a decode path say anything else of the next word than a harmless rounding does? Reads the TF_DS_FORCE_OUT files
(zig/src/families/dsv41/forced.zig) of servers that went through the same fixed texts, each with its own conversation state.

  kl.py A B C [C2 ...] [--texts texts.json] [--tokenizer tokenizer.json] [--json OUT]
      A: today's path. B: the path under test. C, C2 ..: today's path nudged by a rounding (NUDGE=2, one seed each).
      B, C ... were made with FORCE_REF=A.
  kl.py --selftest [N]     made-up logits of each kind and the answer each must get; N noise-only trials for the false alarms

KL(a||x) = sum p log(p/q) over A's k likeliest tokens and one lump of all the others; the lump can only make it smaller, and
by how much is measured on the positions whose whole logits were kept.

The answer never rests on a fixed limit: it asks whether B stands out among the nudged runs. If B is only another rounding,
then in every block of BLOCK neighbouring positions (neighbours go together, they are alike) it is chance which of the runs
is called B. So the names are drawn anew in every block, 20,000 times, and p is how often B looks at least as bad then as it
really does. Six such questions; DIFFERENT needs one with p under 1 % after Holm's correction for asking six. SAME does not
prove equality: the interval of the ratio says how large an excess would have gone unseen. Two seeds of C or more: the same
questions about the first C against the others, which must come out SAME.
"""
import argparse
import json
import sys

import numpy as np

HEAD = 4096
META = np.dtype([("done", "<u4"), ("text", "<u4"), ("j", "<u4"), ("round", "<u4"), ("rows", "u1"), ("row", "u1"), ("width", "u1"), ("at", "u1"), ("streams", "u1"), ("pad", "u1", 3),
                 ("ms", "<f4"), ("target", "<u4"), ("target_lp", "<f4"), ("top", "<u4", 2), ("top_lp", "<f4", 2), ("rest", "<f4"), ("spare", "<u4")])
BLOCK, DRAWS, ALPHA = 100, 20000, 0.01


class Broken(Exception):
    pass


def load(path):
    with open(path, "rb") as f:
        h = json.loads(f.read(HEAD))
    k = h["k"]
    rec = np.dtype([("m", META)] + ([] if h["ref"] else [("ids", "<u4", k)]) + [("lp", "<f4", k)])
    r = np.fromfile(path, dtype=rec, offset=HEAD)
    if len(r) != h["records"]:
        raise Broken(f"{path}: {len(r)} records, not {h['records']}")
    for v, what in ((0, "never written"), (2, "with a logit that is not finite")):
        bad = np.flatnonzero(r["m"]["done"] == v)
        if len(bad):
            raise Broken(f"{path}: {len(bad)} positions {what}, the first is record {bad[0]}")
    return h, r


def kl_terms(lp, lq):
    """p log(p/q) - p + q: never negative, and exact to the last digits where p and q are close."""
    d = lp - lq
    return np.exp(lp) * (d + np.expm1(-d))


def kl(a, x):
    p, q = a["m"]["rest"].astype(float), x["m"]["rest"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lump = np.where(p > 0, p * (np.log(p) - np.log(q)), 0) - p + q
    return kl_terms(a["lp"].astype(float), x["lp"].astype(float)).sum(1) + lump


def tv(a, x):
    return 0.5 * (np.abs(np.exp(a["lp"].astype(float)) - np.exp(x["lp"].astype(float))).sum(1) + np.abs(a["m"]["rest"].astype(float) - x["m"]["rest"]))


def logsoftmax(v):
    v = v.astype(float)
    v = v - v.max(1, keepdims=True)
    return v - np.log(np.exp(v).sum(1, keepdims=True))


def lost(paths, h, kls):
    """What the lump hides, from the whole logits: for each run its KL's sum there, exact and as stored."""
    n = (h["records"] + h["full_every"] - 1) // h["full_every"]
    at = np.arange(n) * h["full_every"]
    out = [[0.0, 0.0, 0.0] for _ in kls]
    files = [np.memmap(p + ".full", dtype="<f4", mode="r") for p in paths]
    for f, p in zip(files, paths):
        if f.size != n * h["vocab"]:
            raise Broken(f"{p}.full: {f.size} values, not {n} rows")
    for i in range(0, n, 16):
        rows = slice(i * h["vocab"], min(i + 16, n) * h["vocab"])
        la = logsoftmax(files[0][rows].reshape(-1, h["vocab"]))
        for o, f, k in zip(out, files[1:], kls):
            exact = kl_terms(la, logsoftmax(f[rows].reshape(-1, h["vocab"]))).sum(1)
            stored = k[at[i:i + 16]]
            o[0] += exact.sum()
            o[1] += stored.sum()
            o[2] = max(o[2], float((exact - stored).max()))
    return n, out


def blocks_of(m):
    """Each position's block (whole ones, the last of a text takes its rest) and each block's quarter of its text."""
    ids, quarter = np.zeros(len(m), int), []
    n = 0
    for t in np.unique(m["text"]):
        at = np.flatnonzero(m["text"] == t)
        c = max(1, len(at) // BLOCK)
        b = np.minimum(np.arange(len(at)) // BLOCK, c - 1) if c > 1 else np.zeros(len(at), int)
        ids[at] = n + b
        quarter += [int(4 * (np.flatnonzero(b == i).mean() + 0.5) / len(at)) for i in range(c)]
        n += c
    return ids, np.array(quarter)


def questions(kls, lls, m, seed=1):
    """Run 0 against the others. {question: (value, p)}; every value is larger the worse run 0 is."""
    rng = np.random.default_rng(seed)
    ids, quarter = blocks_of(m)
    n, runs = quarter.size, len(kls)
    add = lambda v, mask=None: np.bincount(ids if mask is None else ids[mask], weights=v if mask is None else v[mask], minlength=n)
    who = np.vstack([np.zeros((1, n), int), rng.integers(runs, size=(DRAWS, n))])  # the run called B in each block; first as it is
    cols = np.arange(n)

    def against(x):
        """[draws, blocks]: the called run's value less the mean of the others'."""
        total = x.sum(0)
        table = np.stack([x[r] - (total - x[r]) / (runs - 1) for r in range(runs)])
        return table[who, cols]

    tiny = 1e-9 * max(float(np.mean(kls[1:])), 1e-30)
    s = np.stack([add(k) for k in kls])
    logs = against(np.log(s + tiny))
    stats = {"typical size": logs.mean(1), "sum": against(s).sum(1)}
    high = np.quantile(np.concatenate(kls), 0.99)
    stats["highest 1 %"] = against(np.stack([add((k > high).astype(float)) for k in kls])).sum(1)
    if (quarter == 0).any() and (quarter == 3).any():
        stats["growth along a text"] = logs[:, quarter == 3].mean(1) - logs[:, quarter == 0].mean(1)
    stats["the text's likelihood"] = -against(np.stack([add(v) for v in lls])).sum(1)
    worst, where = np.full(DRAWS + 1, -np.inf), None
    for name, key in (("rows", m["rows"]), ("row", m["row"]), ("text", m["text"])):
        for v in np.unique(key):
            mask = key == v
            c = np.stack([add(k, mask) for k in kls])
            on = np.bincount(ids[mask], minlength=n) > 0
            if on.sum() < 5:
                continue
            d = against(np.log(c + tiny))[:, on]
            z = d.sum(1) / np.sqrt((d ** 2).sum(1) + 1e-30)
            if z[0] > worst[0]:
                where = f"{name} {v}"
            worst = np.maximum(worst, z)
    if where:
        stats[f"one kind of row ({where})"] = worst
    return {k: (float(v[0]), float((1 + (v[1:] >= v[0] - 1e-12 * abs(v[0])).sum()) / (1 + DRAWS))) for k, v in stats.items()}, n


def holm(ps):
    order, out, most = sorted(ps, key=ps.get), {}, 0.0
    for i, k in enumerate(order):
        most = max(most, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = most
    return out


def ratio(b, c, ids, seed=2, stat=np.mean, draws=2000):
    """stat(b) / stat(c) and its 95 % interval, whole blocks drawn again."""
    rng = np.random.default_rng(seed)
    at = [np.flatnonzero(ids == i) for i in np.unique(ids)]
    got = []
    for _ in range(draws):
        w = np.concatenate([at[i] for i in rng.integers(len(at), size=len(at))])
        got.append(stat(b[w]) / max(stat(c[w]), 1e-30))
    return stat(b) / max(stat(c), 1e-30), *np.quantile(got, (0.025, 0.975))


def answer(kls, lls, m):
    got, n = questions(kls, lls, m)
    adjusted = holm({k: p for k, (_, p) in got.items()})
    bad = [k for k, p in adjusted.items() if p < ALPHA]
    return ("DIFFERENT" if bad else "SAME"), got, adjusted, bad, n


def report(paths, texts=None, tokenizer=None):
    say = print
    h, a = load(paths[0])
    if h["ref"]:
        raise Broken(f"{paths[0]} was made with FORCE_REF: it cannot be A")
    others = []
    for p in paths[1:]:
        g, x = load(p)
        if not g["ref"] or any(g[k] != h[k] for k in ("texts_sha256", "k", "vocab", "records", "full_every")):
            raise Broken(f"{p} is not of the same texts as {paths[0]}, or was made without FORCE_REF")
        if (x["m"]["target"] != a["m"]["target"]).any():
            raise Broken(f"{p}: other target tokens than A's")
        others.append(x)
    names = ["b"] + ([f"c{i + 1}" for i in range(len(others) - 1)] if len(others) > 2 else ["c"])
    m = a["m"]
    label = [t["name"] for t in json.load(open(texts))["texts"]] if texts else [f"text {i}" for i in range(int(m["text"].max()) + 1)]
    kls = [kl(a, x) for x in others]
    lls = [x["m"]["target_lp"].astype(float) for x in others]
    if not all(np.isfinite(k).all() for k in kls):
        raise Broken("a KL that is not finite: a run gives no chance at all to what A's thinks possible")
    if min(k.mean() for k in kls[1:]) < 1e-9:
        raise Broken("a nudged run equals A: was NUDGE on?")
    say(f"{len(a)} positions of {len(label)} texts, {len(np.unique(m['round']))} rounds; {h['k']} tokens a position kept, the others' chance: median {np.median(m['rest']):.1e}, 99 % {np.quantile(m['rest'], 0.99):.1e}, largest {m['rest'].max():.1e}")
    for x, name in zip(others, names):
        moved = (x["m"]["rows"] != m["rows"]) | (x["m"]["row"] != m["row"])
        if moved.any():
            say(f"   {name}: {moved.sum()} positions ran in a round of other rows, or at another row, than in A (two streams did not start alike)")

    pick = lambda f: "".join(f"{f(k):>11.2e}" for k in kls)
    say(f"\nKL(a||x), nats{'':<12}" + "".join(f"{n:>11}" for n in names))
    for name, f in [("mean", np.mean)] + [(f"{q:g} %", lambda k, q=q: np.quantile(k, q / 100)) for q in (50, 90, 99)] + [("largest", np.max)]:
        say(f"  {name:<24}" + pick(f))
    say(f"  {'total variation, mean':<24}" + "".join(f"{tv(a, x).mean():>11.2e}" for x in others))
    n_full, e = lost(paths, h, kls)
    say(f"\nkept too little? On {n_full} positions with whole logits the stored KL is below the exact one by " + ", ".join(f"{100 * (1 - s / x if x else 0):.3f} % ({n}; at most {w:.1e} nats)" for n, (x, s, w) in zip(names, e)))
    share = max((x - s) / n_full for x, s, _ in e) / np.mean([k.mean() for k in kls[1:]])
    say(f"   that is {100 * share:.3f} % of the noise's mean KL" + ("" if share < 0.05 else "   TOO MUCH: raise k in the texts' file"))
    say(f"   b's sum / the nudged runs' there: exact {e[0][0] / np.mean([x[0] for x in e[1:]]):.4f}, stored {e[0][1] / np.mean([x[1] for x in e[1:]]):.4f}")

    noise = np.mean(kls[1:], 0)
    length = np.bincount(m["text"])[m["text"]]
    quarter = np.minimum(4 * m["j"] // length, 3)
    out = {}
    for title, key, show in (("quarter of a text", quarter, lambda v: f"{v + 1}"), ("text", m["text"], lambda v: label[v]), ("rows a round", m["rows"], str), ("row in the round", m["row"], str)):
        say(f"\n{title:<26}{'positions':>10}" + "".join(f"{'mean ' + n:>11}" for n in names) + f"{'b / c':>8}" + "".join(f"{'50 % ' + n:>11}" for n in names) + f"{'b / c':>8}")
        for v in np.unique(key):
            w = key == v
            half = [np.median(k[w]) for k in kls]
            say(f"  {show(int(v)):<24}{w.sum():>10}" + "".join(f"{k[w].mean():>11.2e}" for k in kls) + f"{kls[0][w].mean() / noise[w].mean():>8.2f}" + "".join(f"{x:>11.2e}" for x in half) + f"{half[0] / max(np.mean(half[1:]), 1e-30):>8.2f}")
            out[f"{title} {show(int(v))}"] = [float(k[w].mean()) for k in kls]

    say(f"\nthe likeliest token{'':<14}{'same as a':>10}{'others':>8}   a's lead over the token taken instead (nats): median, 90 %, largest")
    for x, name in zip(others, names):
        f = np.flatnonzero(x["m"]["top"][:, 0] != m["top"][:, 0])
        lead = []
        for i in f:
            w = np.flatnonzero(a["ids"][i] == x["m"]["top"][i, 0])
            lead.append(float(a["lp"][i, 0] - (a["lp"][i, w[0]] if len(w) else a["lp"][i, -1])))
        say(f"  {name:<31}{100 * (1 - len(f) / len(a)):>9.2f} %{len(f):>7}   " + (f"{np.median(lead):.3f}, {np.quantile(lead, 0.9):.3f}, {max(lead):.3f}" if lead else "-"))
    la = m["target_lp"].astype(float)
    say(f"\nthe text's log likelihood a token: a {la.mean():.5f}; " + "; ".join(f"{n} {v.mean():.5f} ({v.mean() - la.mean():+.5f})" for n, v in zip(names, lls)))

    say("\nms a round by rows, median (the whole head to the host's memory; nudged rounds are slow by their nature)\n  rows      " + "".join(f"{n:>9}" for n in ["a"] + names) + "    b / a   rounds")
    for r in np.unique(m["rows"]):
        ms = []
        for x in [a] + others:
            w = x["m"][x["m"]["rows"] == r]
            ms.append(float(np.median(w["ms"][np.unique(w["round"], return_index=True)[1]])) if len(w) else float("nan"))
        count = len(np.unique(m["round"][m["rows"] == r]))
        say(f"  {r:<10}" + "".join(f"{v:>9.1f}" for v in ms) + f"{ms[1] / ms[0]:>9.3f}{count:>9}")
        out[f"ms {r}"] = ms

    tok = None
    if tokenizer and texts:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tokenizer)
        ids = [t["tokens"] for t in json.load(open(texts))["texts"]]
    say("\nb's 20 worst positions\n  text            token    KL b     KL c   rows row  a's best  b's best    next" + ("   the words before" if tok else ""))
    for i in np.argsort(-kls[0])[:20]:
        r = m[i]
        words = repr(tok.decode(ids[r["text"]][max(0, int(r["j"]) - 11):int(r["j"]) + 1])) if tok else ""
        say(f"  {label[r['text']]:<14}{r['j']:>7}{kls[0][i]:>9.2e}{noise[i]:>9.2e}{r['rows']:>5}{r['row']:>4}{r['top'][0]:>10}{others[0]['m']['top'][i, 0]:>10}{r['target']:>8}   {words}")

    ids_, _ = blocks_of(m)
    v, lo, hi = ratio(kls[0], noise, ids_)
    word, got, adjusted, bad, n = answer(kls, lls, m)
    say(f"\nb's mean KL / the nudged runs': {v:.3f}, 95 % interval {lo:.3f} to {hi:.3f} (whole blocks of {BLOCK} positions drawn again, {n} blocks)")
    d = np.log((np.bincount(ids_, kls[0]) + 1e-30) / (np.bincount(ids_, noise) + 1e-30))
    if n > 10 and d.std() > 0:
        c = float(np.corrcoef(d[:-1], d[1:])[0, 1])
        say(f"neighbouring blocks' ratios correlate {c:+.2f}" + ("   MORE THAN CHANCE: the p below are too small, use longer texts and more seeds" if c > 3 / np.sqrt(n) else ""))
    say("is b worse than one more rounding?                 value         p   p for all")
    for k, (value, p) in got.items():
        say(f"  {k:<44}{value:>12.3e}{p:>10.4f}{adjusted[k]:>10.4f}" + ("   <--" if k in bad else ""))
    if len(kls) > 2:
        control, _, _, why, _ = answer(kls[1:], lls[1:], m)
        say(f"control, {names[1]} against the other seeds: {control}" + (f" ({', '.join(why)}): THE TEST ITSELF IS NOT TO BE TRUSTED HERE" if why else ""))
        out["control"] = control
    if word == "SAME" and kls[0].max() > 10 * max(k.max() for k in kls[1:]):
        word, bad = "LOOK", ["single positions far past anything the nudge did: too few for a test, see the worst ones"]
    say(f"\nANSWER: {word}" + {"SAME": f": b is not told from a rounding; a mean KL over {hi:.2f} times the rounding's would have shown", "DIFFERENT": f": b differs from a more than a rounding does: {', '.join(bad)}", "LOOK": f": {bad[0] if bad else ''}"}[word])
    out |= dict(answer=word, why=bad, ratio=[float(v), float(lo), float(hi)], mean=[float(k.mean()) for k in kls], p={k: p for k, (_, p) in got.items()}, blocks=n)
    return word, out


# ---- made-up runs ----

def write(path, logits, meta, texts, k, full_every, ref=None):
    """An OUT file from whole logits, as forced.zig makes it (its own tests hold the Zig side to the same layout)."""
    lp = logsoftmax(logits)
    ids = np.lexsort((np.broadcast_to(np.arange(lp.shape[1]), lp.shape), -logits), axis=1)[:, :k] if ref is None else ref
    n = len(lp)
    r = np.zeros(n, np.dtype([("m", META)] + ([("ids", "<u4", k)] if ref is None else []) + [("lp", "<f4", k)]))
    r["m"] = meta
    r["m"]["done"] = 1
    r["lp"] = np.take_along_axis(lp, ids.astype(int), 1)
    if ref is None:
        r["ids"] = ids
    p = np.exp(lp)
    np.put_along_axis(p, ids.astype(int), 0, 1)
    r["m"]["rest"] = p.sum(1)
    best = np.argsort(-logits, axis=1, kind="stable")[:, :2]
    r["m"]["top"], r["m"]["top_lp"] = best, np.take_along_axis(lp, best, 1)
    r["m"]["target_lp"] = lp[np.arange(n), meta["target"]]
    with open(path, "wb") as f:
        f.write(json.dumps(dict(forced=1, texts_sha256=texts, records=n, k=k, vocab=lp.shape[1], full_every=full_every, ref=ref is not None)).encode().ljust(HEAD - 1) + b"\n")
        r.tofile(f)
    logits[::full_every].astype("<f4").tofile(path + ".full")
    return ids


def made(kind, seed, n=(700, 700, 600), vocab=600):
    """Logits of A, B and two nudged runs: every position its own sharpness and its own sensitivity, an error that lasts from
    position to position in part (the state's), in windows of 16, 8, 4 and 1 rows."""
    rng = np.random.default_rng(seed)
    total = sum(n)
    m = np.zeros(total, META)
    at = 0
    for t, c in enumerate(n):
        j = rnd = 0
        while j < c:
            w = min((16, 8, 16, 1, 4)[rnd % 5], c - j)
            s = slice(at + j, at + j + w)
            m["text"][s], m["j"][s], m["round"][s], m["rows"][s], m["width"][s] = t, np.arange(j, j + w), 1000 * t + rnd, w, w
            m["row"][s] = m["at"][s] = np.arange(w)
            j, rnd = j + w, rnd + 1
        at += c
    a = rng.normal(size=(total, vocab)) * rng.uniform(1, 4, (total, 1)) - 3 * np.log1p(np.arange(vocab)) + rng.exponential(6, (total, 1)) * (np.arange(vocab) == 0)
    p = np.exp(logsoftmax(a))
    m["target"] = (p.cumsum(1) > rng.random((total, 1))).argmax(1)
    m["ms"] = 30 + 5 * m["rows"]
    size = 0.03 * np.exp(rng.normal(0, 0.7, (total, 1)))

    def nudged():
        own = rng.normal(size=(total, vocab))
        kept = rng.normal(size=(total // 40 + 2, vocab))
        w = (np.arange(total) % 40 / 40)[:, None]
        i = np.arange(total) // 40
        return size * (0.8 * own + 0.6 * ((1 - w) * kept[i] + w * kept[i + 1]))

    b, c1, c2 = nudged(), nudged(), nudged()
    if kind == "larger":
        b *= 1.4
    if kind == "smaller":
        b *= 0.6
    if kind == "drift":
        b *= (0.7 + 1.1 * m["j"] / np.array(n)[m["text"]])[:, None]
    if kind == "row":
        b[m["row"] >= 12] *= 2.2
    if kind == "one text":
        b[m["text"] == 1] *= 1.8
    if kind == "likelihood":  # a small push away from what the text says, hardly larger as a distance
        b[np.arange(total), m["target"]] -= 0.03
    if kind == "rare":
        b[[50, 51, 900]] += 8 * rng.normal(size=(3, vocab))
    if kind == "equal":
        b *= 0
    return [np.float32(x) for x in (a, a + b, a + c1, a + c2)], m


def selftest(trials):
    import contextlib
    import io
    import os
    import tempfile
    bad = 0

    def check(name, ok, text=""):
        nonlocal bad
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {text}" if text else ""), flush=True)

    with tempfile.TemporaryDirectory() as d:
        paths = [os.path.join(d, x) for x in ("a", "b", "c1", "c2")]

        def files(kind, seed, k=64):
            runs, m = made(kind, seed)
            ids = write(paths[0], runs[0], m, "x", k, 61)
            for p, r in zip(paths[1:], runs[1:]):
                write(p, r, m, "x", k, 61, ids)
            return runs

        for kind, want in (("noise", "SAME"), ("smaller", "SAME"), ("equal", "SAME"), ("larger", "DIFFERENT"), ("drift", "DIFFERENT"), ("row", "DIFFERENT"), ("one text", "DIFFERENT"), ("likelihood", "DIFFERENT"), ("rare", "LOOK")):
            files(kind, 5)  # (one seed: chance makes a harmless run DIFFERENT once in a hundred; the trials below count it)
            for some in (paths[:3], paths):
                with contextlib.redirect_stdout(io.StringIO()):
                    word, o = report(some)
                if kind in ("drift", "one text") and len(some) == 3:
                    print(f"     {kind}, 1 seed: {word} (on 2,000 positions one seed finds this one in two or three times)")
                    continue
                check(f"{kind}, {len(some) - 2} seed(s)", (word == want or kind == "rare" and word == "DIFFERENT") and o.get("control", "SAME") == "SAME", f"{word} {o['why']} ratio {o['ratio'][0]:.2f}")
        runs = files("noise", 12)
        h, a = load(paths[0])
        x = load(paths[1])[1]
        la, lb = logsoftmax(runs[0]), logsoftmax(runs[1])
        exact = (np.exp(la) * (la - lb)).sum(1)
        stored = kl(a, x)
        # (float32 log chances: a floor of about 1e-13 nats)
        check("the stored KL is the exact one's lower bound", (stored <= exact + 1e-9).all() and (stored >= -1e-12).all(), f"loses {100 * (1 - stored.sum() / exact.sum()):.2f} % with k = 64 of 600")
        check("total variation too", (tv(a, x) <= 0.5 * np.abs(np.exp(la) - np.exp(lb)).sum(1) + 1e-6).all())
        n, e = lost(paths[:2], h, [stored])
        check("what is lost, measured on the whole logits", n == 33 and abs(e[0][0] - exact[::61].sum()) < 1e-6 and abs(e[0][1] - stored[::61].sum()) < 1e-12)
        ids = write(paths[0], runs[0], a["m"], "x", 600, 61)
        write(paths[1], runs[1], a["m"], "x", 600, 61, ids)
        full = kl(load(paths[0])[1], load(paths[1])[1])
        check("every token kept: the exact KL", np.abs(full - exact).max() < 1e-7, f"off by at most {np.abs(full - exact).max():.1e}")
        for name, hurt in (("a position never written", lambda r: r["m"]["done"].__setitem__(5, 0)), ("a logit that is not finite", lambda r: r["m"]["done"].__setitem__(5, 2))):
            files("noise", 13)
            g, r = load(paths[1])
            hurt(r)
            with open(paths[1], "r+b") as f:
                f.seek(HEAD)
                r.tofile(f)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    report(paths)
                check(name, False)
            except Broken as err:
                check(name, True, str(err).replace(d, ""))
    false = {1: 0, 2: 0}
    for s in range(trials):
        runs, m = made("noise", 1000 + s)
        la = [logsoftmax(r) for r in runs]
        kls = [kl_terms(la[0], x).sum(1) for x in la[1:]]
        lls = [x[np.arange(len(m)), m["target"]] for x in la[1:]]
        for seeds in false:
            false[seeds] += answer(kls[:1 + seeds], lls[:1 + seeds], m)[0] != "SAME"
    if trials:
        # (1 % is meant; more than 3 % + 2 would be a test that cries wolf)
        check(f"false alarms in {trials} runs of pure noise", max(false.values()) <= 2 + 0.03 * trials, f"{false[1]} with one seed, {false[2]} with two")
    return bad


if __name__ == "__main__":
    if sys.argv[1:2] == ["--selftest"]:
        sys.exit(selftest(int(sys.argv[2]) if len(sys.argv) > 2 else 100) > 0)
    u = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    u.add_argument("a")
    u.add_argument("b")
    u.add_argument("c", nargs="+")
    u.add_argument("--texts")
    u.add_argument("--tokenizer")
    u.add_argument("--json")
    o = u.parse_args()
    try:
        word, out = report([o.a, o.b, *o.c], o.texts, o.tokenizer)
    except Broken as err:
        print(f"\nANSWER: BROKEN: {err}")
        sys.exit(2)
    if o.json:
        json.dump(out, open(o.json, "w"), indent=1)
    sys.exit(word != "SAME")
