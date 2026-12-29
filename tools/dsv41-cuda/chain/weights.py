"""The card's weights: rank0.bin + rank1.bin + rank1_woa.bin (tensors back to back, .json = [key, dtype, shape, offset,
bytes]) as one card doing both ranks' share sees them. Split tensors come back whole: halves of N joined on the columns,
halves of K on the rows, and what the halves must share (suh of an N split, svh of a K split) is checked equal.

`python weights.py` checks everything: sizes, dtypes, no gap or overlap, key coverage against each rank's full cache index
(idx0/idx1.json) and against the layer plan written below from config.zig, finite plain tensors."""
import json, os, re, sys
from pathlib import Path
import numpy as np

DIR = Path(os.environ.get("CHAIN_WEIGHTS", "/home/dturini/projects/strix-pair-deploy/out/egpu-port-20261229/weights"))
D, HEADS, HD, NL = 5120, 64, 512, 40
RATIO = [0, 0] + [2] * 18 + [1] * 20
KV_SRC, IDX_SRC, ENGRAM = (2, 8, 14, 20), (2, 8, 14, 20, 24, 28, 32, 36), (1, 14)
DT = {"int16": np.int16, "float16": np.float16, "float32": np.float32, "bfloat16": np.uint16}   # bf16 as its bits
SIZE = {"int16": 2, "float16": 2, "bfloat16": 2, "float32": 4}


def kv_source(l):
    return max(s for s in KV_SRC if s <= l) if RATIO[l] else None


def bits(name, l=None):
    """Bits a weight of an EXL3 linear, from the plan (checked against every tensor's shape)."""
    if name in ("head", "engram.wkv", "attn.indexer.wq_b"):
        return 6
    if name == "attn.indexer.wk":
        return 8
    if name.startswith("ffn.shared"):
        return 5
    return 6 if l in (0, NL - 1) else 5


def linears(l):
    """name -> (K, N, split axis or None) of a layer's EXL3 linears, whole shapes."""
    d = {"attn.wq_a": (D, 1280, None), "attn.wq_b": (1280, HEADS * HD, "N"), "attn.wkv": (D, HD, None),
         "attn.wo_b": (8192, D, "K")}
    for s in range(8):
        d[f"attn.wo_a.slice.{s}"] = (4096, 1024, None)
    for w, sh in (("w1", (D, 2304, "N")), ("w3", (D, 2304, "N")), ("w2", (2304, D, "K"))):
        d[f"ffn.shared_experts.{w}"] = sh
    if l in KV_SRC:
        d["attn.compressor.wkv"] = (D, HD, None)
        if RATIO[l] == 2:
            d["attn.compressor.wgate"] = (D, HD, None)
        d["attn.indexer.wk"] = (HD, 128, None)
    if l in IDX_SRC:
        d["attn.indexer.wq_b"] = (1280, 4096, None)
    if l in ENGRAM:
        d["engram.wkv"] = (6144, 5 * D, "K")
    return d


def plain(l):
    """name -> (dtype, shape) of a layer's other tensors (replicated on both ranks)."""
    d = {}
    for s in ("attn", "ffn"):
        d[f"hc_{s}_fn"], d[f"hc_{s}_scale"], d[f"hc_{s}_base"] = (("float32", (24, 4 * D)), ("float32", (3,)), ("float32", (24,)))
        d[f"{s}_norm.weight"] = ("bfloat16", (D,))
    d.update({"attn.q_norm.weight": ("bfloat16", (1280,)), "attn.kv_norm.weight": ("bfloat16", (HD,)),
              "attn.attn_sink": ("float32", (HEADS,)), "ffn.gate.weight": ("float16", (384, D)), "ffn.gate.bias": ("float32", (384,))})
    if l in KV_SRC:
        d["attn.compressor.norm.weight"], d["attn.indexer.k_norm.weight"] = ("bfloat16", (HD,)), ("bfloat16", (128,))
    if l in IDX_SRC:
        d["attn.indexer.weights_proj.weight"] = ("float32", (32, D))
    if l in ENGRAM:
        d["engram.q_weight"] = d["engram.k_weight"] = ("float32", (4, D))
    return d


def keys_of(prefix, name, K, N, split, b):
    """[(rank, stored key, dtype, shape)] of one linear's stored parts."""
    out = []
    woa = re.match(r"attn\.wo_a\.slice\.(\d)", name)
    for r in ((0, 1) if split else (int(woa.group(1)) // 4,) if woa else (0,)):
        k, n = (K // 2 if split == "K" else K), (N // 2 if split == "N" else N)
        cols = f"({r * n}, {r * n + n})" if split == "N" else "None"
        rows = f"({r * k}, {r * k + k})" if split == "K" else "None"
        at = f"{prefix}{name}|{cols}|{rows}|"
        out += [(r, at + "tr", "int16", (k // 16, n // 16, 16 * b)), (r, at + "suh", "float16", (k,)), (r, at + "svh", "float16", (n,))]
    return out


def expected():
    """{(rank, key): (dtype, shape)} of everything the card needs, from the plan alone."""
    e = {(0, "norm.weight|None"): ("bfloat16", (D,)), (0, "embed.weight|None"): ("bfloat16", (129280, D))}
    for r, k, dt, sh in keys_of("", "head", D, 129280, "N", 6):
        e[r, k] = (dt, sh)
    for l in range(NL):
        for n, (K, N, sp) in linears(l).items():
            for r, k, dt, sh in keys_of(f"layers.{l}.", n, K, N, sp, bits(n, l)):
                e[r, k] = (dt, sh)
        for n, (dt, sh) in plain(l).items():
            e[0, f"layers.{l}.{n}|" + suffix(dt, n)] = (dt, sh)
    return e


def suffix(dt, n):
    return "None" if dt == "bfloat16" else f"torch.{dt}"


class Store:
    def __init__(self, d=DIR):
        self.ix, self.mm = [{}, {}], [{}, {}]
        for r, stem in ((0, "rank0"), (1, "rank1"), (1, "rank1_woa")):
            mm = np.memmap(d / f"{stem}.bin", dtype=np.uint8, mode="r")
            at = 0
            for k, dt, sh, off, n in json.loads((d / f"{stem}.json").read_text()):
                if off != at or n != int(np.prod(sh)) * SIZE[dt] or k in self.ix[r]:
                    raise ValueError(f"{stem}: {k}: bad offset, size or a second copy")
                at += n
                self.ix[r][k] = (dt, tuple(sh), off, n)
                self.mm[r][k] = mm
            if at != mm.size:
                raise ValueError(f"{stem}.bin has {mm.size} bytes, its index {at}")

    def raw(self, r, key):
        dt, sh, off, n = self.ix[r][key]                                    # a missing tensor is an error, never replaced
        return np.asarray(self.mm[r][key][off:off + n]).view(DT[dt]).reshape(sh)

    def plain(self, l, name):
        dt, _ = plain(l)[name]
        return self.raw(0, f"layers.{l}.{name}|" + suffix(dt, name))

    def embed(self, ids):
        return np.array(self.raw(0, "embed.weight|None")[ids])

    def norm(self):
        return self.raw(0, "norm.weight|None")

    def linear(self, l, name):
        """(trellis int16 [K/16, N/16, 16 bits], suh [K], svh [N], K, N, bits) of the whole linear (l None: the head)."""
        K, N, sp = (D, 129280, "N") if l is None else linears(l)[name]
        b = bits(name, l)
        parts = keys_of("" if l is None else f"layers.{l}.", name, K, N, sp, b)
        p = [[self.raw(r, k) for r, k, _, _ in parts[i:i + 3]] for i in range(0, len(parts), 3)]
        if sp is None:
            return (*p[0], K, N, b)
        ax, same = (1, 1) if sp == "N" else (0, 2)
        if not np.array_equal(p[0][same].view(np.uint16), p[1][same].view(np.uint16)):
            raise ValueError(f"layer {l} {name}: the halves' shared scale differs")
        tr = np.concatenate([p[0][0], p[1][0]], ax)
        joined = np.concatenate([p[0][3 - same], p[1][3 - same]])
        return (tr, p[0][1], joined, K, N, b) if sp == "N" else (tr, joined, p[0][2], K, N, b)


def strips(tr):
    """weights.zig's device layout: int32 [N / 128, K / 16, 8 tiles, 8 bits words] from the stored [K / 16, N / 16, 16 bits]."""
    kt, nt, w = tr.shape
    return np.ascontiguousarray(np.ascontiguousarray(tr).view(np.int32).reshape(kt, nt // 8, 8, w // 2).transpose(1, 0, 2, 3))


def check():
    s, bad = Store(), []
    exp = expected()
    need = [set(k for r, k in exp if r == q) for q in (0, 1)]
    for (r, k), (dt, sh) in exp.items():
        if k in s.ix[r] and s.ix[r][k][:2] != (dt, sh):
            bad.append(f"rank {r} {k}: {s.ix[r][k][:2]}, the plan says {(dt, sh)}")
    bad += [f"missing: rank {r} {k}" for r, k in exp if k not in s.ix[r]]
    bad += [f"not in the plan: rank {r} {k}" for r in (0, 1) for k in s.ix[r] if k not in need[r]]
    # against the ranks' own cache indexes: every tensor that is not a routed expert or the drafter
    for r in (0, 1):
        full = {k[0]: k for k in json.loads((DIR / f"idx{r}.json").read_text())}
        card = {k for k in full if ".ffn.experts." not in k and not k.startswith("mtp.")}
        bad += [f"rank {r}'s cache holds {k}, the plan does not" for k in card - (need[r] | need[0])]
        bad += [f"the plan wants {k}, rank {r}'s cache does not hold it" for k in need[r] - set(full)]
        for k in s.ix[r]:
            if (full[k][1], tuple(full[k][2]), full[k][4]) != (s.ix[r][k][0], s.ix[r][k][1], s.ix[r][k][3]):
                bad.append(f"rank {r} {k}: the copy's entry differs from the cache's index")
    for (r, k), (dt, sh) in exp.items():
        if dt != "int16" and k in s.ix[r]:
            v = s.raw(r, k)
            f = (v.astype(np.uint32) << 16).view(np.float32) if dt == "bfloat16" else v
            if not np.isfinite(f).all():
                bad.append(f"rank {r} {k}: not finite")
    if not bad:
        joins = 0
        for l in [None] + list(range(NL)):
            for n, (K, N, sp) in ({"head": (D, 129280, "N")} if l is None else linears(l)).items():
                if sp:
                    tr, suh, svh, *_ = s.linear(l, n)
                    assert tr.shape[:2] == (K // 16, N // 16) and suh.size == K and svh.size == N
                    joins += 1
        print(f"{joins} split linears joined, their shared scales equal")
    print(f"tensors: rank 0 {len(s.ix[0])} of {len(need[0])}, rank 1 {len(s.ix[1])} of {len(need[1])}; bytes "
          f"{sum(v[3] for v in s.ix[0].values()):,} + {sum(v[3] for v in s.ix[1].values()):,}")
    print(f"layer kinds: window only {RATIO.count(0)}, ratio 2 {RATIO.count(2)}, ratio 1 {RATIO.count(1)}; kv sources {KV_SRC}; "
          f"index {IDX_SRC}; engram {ENGRAM}")
    print(len(bad), "errors", bad[:10])
    return not bad


if __name__ == "__main__":
    sys.exit(0 if check() else 1)
