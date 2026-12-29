"""Inputs of tf-dsv41-card-round (zig/src/families/dsv41/card/round_main.zig) as flat files, and the check of what it gave back.
  round_case.py synth OUT            rounds.py's synthetic state: 16 rows at P0, one routed sum for every layer
  round_case.py capture DIR N OUT    captured round N of DIR (capture.py): its rows, state, Engram rows and routed sums, the shared
                                     expert taken off in float64 as capture.py's free run does
  round_case.py compare DIR N OUT    OUT/logits.out, taps.out and tok.out against production's round N, by capture.py's limits
A case: case.json {rows, pos0, state (positions the pools hold), layers (of sum.bin)}, emb.bin bf16 [R, 5120], eg.bin bf16 [2, R, 6144],
sum.bin fp32 [layers, R, 5120], image.bin a slot's image in Model.snapCopy's order, pool.bin the pool rows of [0, state) in the pieces
of slab.poolSpans."""
import json, sys
from pathlib import Path
import numpy as np
import capture as K
import ref as X
import rounds as Rd
import weights as W
from chain import P0
from ref import bf
from weights import D, RATIO

PIECE = 8192


def write(out, R, pos0, state, emb, eg, total, ring, raw, pool):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    emb.tofile(out / "emb.bin"), eg.tofile(out / "eg.bin"), total.tofile(out / "sum.bin")
    with open(out / "image.bin", "wb") as f:
        for l in range(40):
            f.write(ring(l).tobytes())
        for l in (2, 8, 14):
            for k in ("raw_kv", "raw_sc"):
                f.write(raw(k, l).tobytes())
    with open(out / "pool.bin", "wb") as f:
        for a in range(0, state, PIECE):
            b = min(a + PIECE, state)
            for l in W.KV_SRC:
                for k in ("comp", "comp_s", "ikeys", "ikeys_s"):
                    f.write(pool(k, l)[a // RATIO[l]:b // RATIO[l]].tobytes())
    (out / "case.json").write_text(json.dumps(dict(rows=R, pos0=int(pos0), state=int(state), layers=len(total))))


def synth(out):
    a = Rd.inputs(W.Store())
    a = {k: a[k] for k in a.files}
    assert (a["h0"] == a["h0"][:, :1]).all()
    write(out, 16, P0, 262144, a["h0"][:, 0], np.stack([a["eg"]] * 2), a["part"][None], lambda l: a[f"ring{l}"], lambda k, l: a[f"{k}{l}"], lambda k, l: a[f"{k}{l}"])


def captured(d, n, out):
    st, c = W.Store(), K.Round(d, n)
    lins, total = K.Lins(st), np.empty((40, c.R, D), np.float32)
    for l in range(40):
        w1, w3, w2 = (lins(l, f"ffn.shared_experts.{x}") for x in ("w1", "w3", "w2"))
        x = bf(c("xF", l))
        total[l] = c("gm", l).astype(np.float64).sum(0) - w2(w2.rot(X.swiglu(w1(w1.rot(x).value).value, w3(w3.rot(x).value).value)).value).exact
        lins.drop()
    h = c("h_in", 0)
    assert (h == h[:, :1]).all()
    last = int(c.pos[-1])
    # the rows before the round (an open pair's first half is in the raw stores); its own rows are the card's to write
    write(out, c.R, c.pos[0], int(c.pos[0]), h[:, 0], np.stack([c("e_in", l) for l in W.ENGRAM]), total, lambda l: c("ring", l), c, c)
    print(f"round {n}: {c.R} rows at {c.pos.tolist()}, tokens {c.ids}, pools to {last + 1}")


def compare(d, n, out):
    c, out = K.Round(d, n), Path(out)
    R, NL = c.R, 40
    p, a = c("logits", NL), np.fromfile(out / "logits.out", np.float32).reshape(-1, 129280)
    assert a.shape == p.shape and np.isfinite(a).all()
    taps, tok = np.fromfile(out / "taps.out", np.uint16).reshape(R, 3, D), np.fromfile(out / "tok.out", np.uint32)
    bad = not np.array_equal(tok, a.argmax(1))
    print(f"round {n}: logits card to production {K.nr(a, p):.2e}, tokens card {tok.tolist()} production {p.argmax(1).tolist()}, largest change {np.abs(a - p).max(1).round(3).tolist()}")
    for r in range(R):
        if tok[r] != p[r].argmax():
            bad = True
            print(f"  row {r}: another token; production's lead over it {p[r].max() - p[r][tok[r]]:.4f}")
    for j, l in enumerate((37, 38, 39)):
        want = bf(c("h1", l)).mean(1)
        e = K.nr(taps[:, j], K.b16(want))
        bad |= e > .05
        print(f"  tap of layer {l}: card to production {e:.1e}")
    return bad


if __name__ == "__main__":
    m, *a = sys.argv[1:]
    sys.exit(int(bool(synth(a[0]) if m == "synth" else captured(a[0], int(a[1]), a[2]) if m == "capture" else compare(a[0], int(a[1]), a[2]))))
