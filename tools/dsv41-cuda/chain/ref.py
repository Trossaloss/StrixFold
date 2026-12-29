"""Independent float64 reference of the card's side of one decode layer, 1-16 rows. Written from the engine's Zig code
(round.zig, tri_*.zig, exl3_linear.zig, weights.zig) and the HIP kernels' comments, not from any CUDA kernel. The scalar
pieces (rounding, norms, FP8 / FP4 formats, mHC, gate) are tools/dsv41-hip/tri/refs.py's.

Every operator returns Out(exact, value, bound): the float64 result before the output format's rounding, the correctly
rounded output, and the elementwise error an fp32 kernel is allowed before that rounding.

`python ref.py` checks what can be checked against recorded or independent values, and prints what cannot."""
import hashlib, sys
from collections import namedtuple
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/dsv41-hip/tri"))
import refs as R                                                                                     # noqa: E402
import weights as W                                                                                  # noqa: E402
from weights import D, HD, HEADS, RATIO                                                              # noqa: E402

U = 2.0 ** -24
EPS, HC_EPS, ITERS, LIMIT = 1e-20, 1e-6, 20, 10.0
SCALE, IDX_SCALE = float(np.float32(512 ** -0.5)), 0.015625
WINDOW, RING, TOPK, CAND_BLOCKS, CB = 128, 144, 512, 2048, 8
Out = namedtuple("Out", "exact value bound fmt")
gamma = lambda m: m * U / (1 - m * U)
bf = lambda b: (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)     # bf16 bits -> fp64


def ulp(x, sig, emin):
    """Spacing of a format with `sig` significant bits at |x| (fp64)."""
    a = np.abs(np.asarray(x, np.float64))
    return np.ldexp(1.0, (np.maximum(np.frexp(np.where(a > 0, a, 2.0 ** emin))[1] - 1, emin) - (sig - 1)).astype(int))


ulp_bf16, ulp_f16 = (lambda x: ulp(x, 8, -126)), (lambda x: ulp(x, 11, -14))
ROUND = {"bf16": R.bf16, "f16": R.f16, "f32": R.f32}


def out(exact, bound, fmt):
    return Out(exact, ROUND[fmt](exact), np.broadcast_to(bound, np.shape(exact)), fmt)


# ---- EXL3 linears -------------------------------------------------------------------------------------------------
@lru_cache(None)
def codebook():
    """mul1: the byte sum of state * 0x83DCD12D, scaled and shifted once in fp16 (exl3.hip decode_pair)."""
    s = (np.arange(65536, dtype=np.uint64) * 0x83DCD12D) & 0xFFFFFFFF
    n = 1024 + sum((s >> (8 * i)) & 255 for i in range(4)).astype(np.float64)
    k = np.array([0x1EEE, 0xC931], np.uint16).view(np.float16).astype(np.float64)
    return R.f16(n * k[0] + k[1]).astype(np.float32)


def decode(tr, bits):
    """W_q [K, N] fp32 (fp16 values) of a trellis int16 [K/16, N/16, 16 bits]: value p of a tile is the 16 stream bits that
    end at bit (p + 1) bits of its big-endian bit string (32-bit words from little-endian int16 pairs), which is a ring."""
    kt, nt, nw = tr.shape
    w = np.ascontiguousarray(tr).view(np.uint16).reshape(-1, nw)
    halves = np.empty_like(w)
    halves[:, 0::2], halves[:, 1::2] = w[:, 1::2], w[:, 0::2]           # the stream, 16 bits at a time
    p = np.arange(256)
    end = (p + 1) * bits
    i, o = ((end - 16) // 16) % nw, ((end - 16) % 16).astype(np.uint32)
    lane, j = p // 8, p % 8
    row, col = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1), lane // 4 + 8 * (j >> 2)
    cb, W_ = codebook(), np.empty((kt, 16, nt, 16), np.float32)
    for q in range(256):
        a = halves[:, i[q]].astype(np.uint32) << 16 | halves[:, (i[q] + 1) % nw]
        W_[:, row[q], :, col[q]] = cb[(a >> (16 - o[q])) & 0xFFFF].reshape(kt, nt)
    return W_.reshape(kt * 16, nt * 16)


def fwht(z):
    """z [.., n 128] @ H128 / sqrt(128) a block."""
    return (z.reshape(-1, 128) @ R.H128).reshape(z.shape) / np.sqrt(128.0)


class Linear:
    """y = ((xh @ W_q) @ H / sqrt 128) * svh. The rotated input xh is fp16 (a stored tensor in production)."""

    def __init__(self, store, l, name):
        self.tr, self.suh, self.svh, self.K, self.N, self.bits = store.linear(l, name)
        self.w = None

    def rot(self, x):
        """xh = fp16((x * suh) @ H / sqrt 128)"""
        v = np.asarray(x, np.float64) * self.suh.astype(np.float64)
        return out(fwht(v), gamma(10) * np.repeat(np.abs(v).reshape(-1, self.K // 128, 128).sum(-1), 128, -1) / np.sqrt(128), "f16")

    def mul(self, xh, chunk=16384):
        """(y exact, its bound). An fp32 chain of K terms: 16 u sqrt(K) of the row's rms (the probabilistic size of the
        rounding errors; the worst case gamma(K) sum |a b| is hundreds of times wider and would hide mistakes)."""
        if self.w is None:
            self.w = np.concatenate([decode(self.tr[:, a:a + 512], self.bits) for a in range(0, self.N // 16, 512)], 1) \
                if self.N < 100000 else None
        x = np.asarray(xh, np.float64)
        y = np.empty((x.shape[0], self.N))
        for a in range(0, self.N, chunk):
            b = min(a + chunk, self.N)
            w = self.w[:, a:b] if self.w is not None else decode(self.tr[:, a // 16:b // 16], self.bits)
            y[:, a:b] = x @ w.astype(np.float64)
        sv = self.svh.astype(np.float64)
        z = fwht(y)
        rms = np.sqrt(np.mean(z.reshape(x.shape[0], -1, 128) ** 2, -1))
        return z * sv, 16 * U * np.sqrt(self.K) * np.repeat(rms, 128, -1) * np.abs(sv)

    def __call__(self, xh, fmt="f32"):
        e, b = self.mul(xh)
        return out(e, b, fmt)


# ---- RoPE ---------------------------------------------------------------------------------------------------------
KIT = Path("/home/dturini/projects/strix-pair-deploy/build/strixfold-inputs/kit-1m")


def rope_tables(n, compressed):
    """fp32 cos, sin [n, 32]: the tables the served engine loads (recorded files, their hashes checked in selftest)."""
    k = "compressed" if compressed else "plain"
    return [np.fromfile(KIT / f"rope-{k}-{p}.f32", np.float32, n * 32).reshape(n, 32) for p in ("cos", "sin")]


def rope(x, cs, sn, dx=0.0, inverse=False, fmt="bf16"):
    """The last 64 of the last axis rotated; dx: the inputs' own error bound (their rounding included)."""
    e = np.array(x, np.float64)
    dx = np.broadcast_to(dx, e.shape)
    b = np.array(dx)
    t = e[..., -64:]
    c, s = np.repeat(cs.astype(np.float64), 2, -1), np.repeat(sn.astype(np.float64), 2, -1)
    sw = lambda v: v.reshape(*v.shape[:-1], 32, 2)[..., ::-1].reshape(v.shape)
    b[..., -64:] = np.abs(c) * dx[..., -64:] + np.abs(s) * sw(dx[..., -64:]) + gamma(2) * (np.abs(c * t) + np.abs(s * sw(np.abs(t))))
    e[..., -64:] = R.rope_pairs(t, cs.astype(np.float64), sn.astype(np.float64), inverse)
    return out(e, b, fmt)


# ---- norms, mHC ---------------------------------------------------------------------------------------------------
def rmsnorm(x, w_bits, dx=None):
    x, w = np.asarray(x, np.float64), bf(w_bits)
    r = 1 / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    e = w * x * r
    b = gamma(24) * np.abs(e)                                  # the sum of squares: a few u in practice, never K u
    if dx is not None:
        b = b + np.abs(w) * r * dx
    return out(e, b, "bf16")


def moe_sum(parts):
    p = np.stack([np.asarray(q, np.float64) for q in parts])
    return out(p.sum(0), gamma(len(parts)) * np.abs(p).sum(0), "bf16")


def post(h, parts, pst, comb):
    """The pending partials' sum (exact, then bf16) into the four streams. No order of the additions is assumed: where the exact
    sum is so close to a rounding boundary that fp32 additions may land on its other side, the bound is one bf16 step wider."""
    s = moe_sum(parts)
    y = s.value
    dy = np.where(np.abs(np.abs(s.exact - y) - ulp_bf16(s.exact) / 2) <= s.bound, ulp_bf16(s.exact), 0)
    a = np.asarray(pst, np.float64)[:, :, None] * y[:, None]
    t = np.asarray(comb, np.float64)[:, :, :, None] * h[:, :, None]
    return out(a + t.sum(1), gamma(5) * (np.abs(a) + np.abs(t).sum(1)) + np.abs(np.asarray(pst, np.float64))[:, :, None] * dy[:, None], "bf16")


def coef(h, fn, scale, base):
    """(pre, post, comb) of a site from its streams."""
    x = h.reshape(h.shape[0], -1)
    raw = x @ fn.astype(np.float64).T
    rs = 1 / np.sqrt((x * x).mean(1) + EPS)
    mix = raw * rs[:, None]
    size = np.sqrt((x * x) @ (fn.astype(np.float64) ** 2).T) * rs[:, None]
    d = 16 * U * np.sqrt(552) * size + gamma(16) * np.abs(mix)      # 512-wide block chains, then 40 blocks
    v = R.hc_split_sinkhorn(mix, scale, base, 4, ITERS, HC_EPS)
    dev = [np.zeros_like(a) for a in v]
    g = np.random.default_rng(7)
    for t in range(12):
        s = g.choice([-1.0, 1.0], mix.shape) if t > 1 else np.full(mix.shape, 1.0 - 2 * t)
        dev = [np.maximum(q, np.abs(a - b)) for q, a, b in zip(dev, R.hc_split_sinkhorn(mix + s * d, scale, base, 4, ITERS, HC_EPS), v)]
    rel = (32, 32, 32 * ITERS)
    return [out(a, 2 * q + gamma(m) * np.abs(a), "f32") for a, q, m in zip(v, dev, rel)]


def collapse_norm(h, pre, w_bits):
    """bf16(w * c / rms(c)), c = bf16(sum_j pre[j] h[j]); one flipped rounding of c is allowed for."""
    t = np.asarray(pre, np.float64)[:, :, None] * h
    e = t.sum(1)
    d = gamma(4) * np.abs(t).sum(1)
    near = np.abs(np.abs(e - R.bf16(e)) - ulp_bf16(e) / 2) <= d + 1e-9 * ulp_bf16(e)       # c may round the other way
    return rmsnorm(R.bf16(e), w_bits, np.where(near, ulp_bf16(np.abs(e) + d) + d, 0))      # + d: a sum that cancels


# ---- q / kv, the compressor ---------------------------------------------------------------------------------------
def fp8_row(x):
    return R.bf16(R.fp8_qd_blocks(x, 32))


def kv_row(ykv, w_bits, cs, sn):
    """The window KV: RMSNorm, RoPE, FP8 in 32-blocks. value; bound = one FP8 step of the element (a rounding flip)."""
    n = rmsnorm(ykv, w_bits)
    r = rope(n.value, cs, sn)
    v = fp8_row(r.value)
    s = R.pow2_ceil(np.maximum(np.abs(r.value).reshape(len(v), -1, 32).max(-1), 1e-4) / 448)
    return Out(v, v, np.maximum(np.abs(v) / 8, np.repeat(s, 32, -1) * 2.0 ** -9) * 2 + 1e-30, "step")


def compress2(kv, score):
    """[R, 2, 512] fp32 pairs -> bf16(sum kv softmax(score))"""
    kv, sc = np.asarray(kv, np.float64), np.asarray(score, np.float64)
    p = np.exp(sc - sc.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return out((kv * p).sum(1), gamma(12) * (np.abs(kv) * p).sum(1), "bf16")


def fp4_row(x, block, e4m3):
    """(value, codes, scales, one step of each element)"""
    v, c, s = R.fp4_quant_rows(x, block, e4m3)
    sc = s.view(R.F8).astype(np.float64) if e4m3 else np.ldexp(1.0, s.astype(int) - 127)
    return v, R.fp4_pack(c), s, np.repeat(sc, block, -1) * 2


# ---- the index ----------------------------------------------------------------------------------------------------
def fp4_out(r, bl, e4m3):
    """FP4 of roped rows (Out) as Out: exact, but for values whose FP4 code the rope's own fp32 error could move."""
    v = fp4_row(r.value, bl, e4m3)[0]
    d = [np.abs(fp4_row(R.bf16(r.exact + s * r.bound), bl, e4m3)[0] - v) for s in (-1, 1)]
    return Out(v, v, np.maximum(*d), "step")


def rope_qd(iq, cs, sn):
    """iq [R, 32, 128]: RoPE, then FP4 quantize-dequantize in blocks of 32 with a power-of-two scale."""
    r = rope(iq, cs[:, None], sn[:, None])
    o = fp4_out(Out(*(np.reshape(a, (-1, 128)) for a in (r.exact, r.value, r.bound)), "bf16"), 32, False)
    return Out(*(a.reshape(iq.shape) for a in (o.exact, o.value, o.bound)), "step")


def idx_weights(x, wp):
    """bf16(bf16(x . w) / 64), w the fp16 copy of weights_proj."""
    w = wp.astype(np.float16).astype(np.float64)
    e = x @ w.T
    b = 16 * U * np.sqrt(D) * np.sqrt((x * x) @ (w * w).T)
    return out(R.bf16(e) * IDX_SCALE, np.where(np.abs(np.abs(e - R.bf16(e)) - ulp_bf16(e) / 2) <= b, ulp_bf16(e), 0) * IDX_SCALE, "bf16")


def scores(iq4, iw, keys):
    """One row's scores of keys [n, 128]: sum over the 32 heads of relu(q . k) w; and the fp32 bound."""
    d = iq4 @ keys.T
    t = np.maximum(d, 0) * iw[:, None]
    ad = np.abs(iq4) @ np.abs(keys).T
    return t.sum(0), gamma(128) * (np.abs(iw)[:, None] * ad).sum(0) + gamma(34) * np.abs(t).sum(0)


def top_exact(s, k):
    """The k best positions of fp32 scores (ties: the lower position), ascending."""
    return np.sort(np.lexsort((np.arange(s.size), -s))[:k])


def top_allowed(s, b, k, got):
    """Is `got` (ascending, distinct) a k best set of s, each score known to within b? Returns (ok, equal to the exact)."""
    ref = np.lexsort((np.arange(s.size), -s))[:k]
    c, bc = s[ref[-1]], b[ref[-1]]
    must, may = s > c + b + bc, s >= c - b - bc
    g = np.zeros(s.size, bool)
    g[got] = True
    return bool(got.size == min(k, s.size) and np.all(np.diff(got) > 0) and g[must].all() and may[g].all()), bool(np.array_equal(got, np.sort(ref)))


def block_max(s, b, vis):
    """Layer 20's block maxima of a row's scores (8 keys a block), the newest block pinned above all."""
    n = -(-s.size // CB) * CB
    a = np.pad(s, (0, n - s.size), constant_values=-np.inf).reshape(-1, CB)
    q = np.pad(b, (0, n - s.size)).reshape(-1, CB)
    m, e = a.max(1), q.max(1)
    m[(vis - 1) // CB] = np.inf
    return m, e


# ---- attention ----------------------------------------------------------------------------------------------------
def attention(q, keys, sink, cs, sn):
    """o [R, 64, 512]: softmax over each row's keys and the sink (the sink adds only to the denominator), to bf16, then the
    inverse RoPE to bf16. The bound is t_attn.py's: probabilities rounded to bf16 before the values' dot."""
    e, b = np.zeros(q.shape), np.zeros(q.shape)
    for r, k in enumerate(keys):
        s = q[r] @ k.T * SCALE
        ds = SCALE * gamma(HD) * (np.abs(q[r]) @ np.abs(k).T) + gamma(2) * np.abs(s)
        m = np.maximum(s.max(1), sink)
        p = np.exp(s - m[:, None])
        l = p.sum(1) + np.exp(sink - m)
        e[r] = p @ k / l[:, None]
        b[r] = (2.0 ** -8 + 4 * ds.max(1)[:, None] + gamma(len(k) + 8)) * (p @ np.abs(k)) / l[:, None]
    dx = b + ulp_bf16(np.abs(e) + b) / 2
    o = rope(R.bf16(e), cs[:, None], sn[:, None], dx + np.abs(R.bf16(e) - e), True)
    bnd = np.array(b)
    bnd[..., -64:] = o.bound[..., -64:]
    ex = np.array(e)
    ex[..., -64:] = o.exact[..., -64:]
    return out(ex, bnd, "bf16")


# ---- router, shared expert ----------------------------------------------------------------------------------------
def route(x, gw, bias):
    """(picks [R, 7], weights [R, 7], allowed(r, picks))"""
    w = gw.astype(np.float64)
    lg = x @ w.T
    dl = 16 * U * np.sqrt(D) * np.sqrt((x * x) @ (w * w).T)
    picks, wt, sc, margin = R.gate(lg, bias, 6, 1.5)
    dsc = dl * np.exp(-np.logaddexp(0, -lg)) / (2 * np.maximum(sc, 1e-300)) + 4 * U * sc
    sel = sc + bias.astype(np.float64)
    band = 2 * (dsc + U * np.abs(sel))
    return lg, sc, dsc, sel, band, picks, wt, margin


def swiglu(g, u):
    """silu(min(g, 10)) clamp(u, -10, 10), fp32 values in and no rounding between (exl3.hip gateup_act, act_mode 1)."""
    a, c = np.minimum(g, LIMIT), np.clip(u, -LIMIT, LIMIT)
    return a / (1 + np.exp(-a)) * c


# ---- checks of the reference itself -------------------------------------------------------------------------------
def selftest():
    import json
    res = []
    say = lambda ok, what: (res.append(ok), print("PASS" if ok else "FAIL", what))
    # recorded: the served engine's RoPE tables
    rec = json.loads((ROOT / "tools/dsv41-hip/assets/rope_reference_65536.json").read_text())
    for c in (False, True):
        for p, t in zip(("cos", "sin"), rope_tables(65536, c)):
            n = f"rope-{'compressed' if c else 'plain'}-{p}.f32"
            say(hashlib.sha256(t.tobytes()).hexdigest() == rec[n], f"recorded hash of {n}, 65,536 rows")
    # ... and those tables against the formula, in float64
    pos = np.arange(65536)[:, None]
    for c in (False, True):
        base, f = (160000.0, 16.0) if c else (10000.0, 1.0)
        inv = base ** (-np.arange(0, 64, 2) / 64)
        if c:
            corr = lambda rot: 64 * np.log(65536 / (rot * 2 * np.pi)) / (2 * np.log(base))
            lo, hi = max(np.floor(corr(32)), 0), min(np.ceil(corr(1)), 63)
            ramp = np.clip((np.arange(32) - lo) / max(hi - lo, 1e-3), 0, 1)
            inv = inv / f * ramp + inv * (1 - ramp)
        co, si = rope_tables(65536, c)
        e = max(np.abs(co - np.cos(pos * inv)).max(), np.abs(si - np.sin(pos * inv)).max())
        say(e < 0.02, f"RoPE formula ({'compressed' if c else 'plain'}) against the tables: largest difference {e:.1e} (fp32 angles)")
    # independent: the trellis decoder against TensorFold's numpy decoder, on real tensors of all three widths
    up = Path("/home/dturini/projects/strix-pair-deploy/out/egpu-port-20261229/upstream/tf-exl3")
    sys.path.insert(0, str(up))
    import format as F
    st = W.Store()
    for l, n in ((0, "attn.wkv"), (2, "attn.wkv"), (2, "attn.indexer.wk"), (3, "ffn.shared_experts.w2")):
        tr, *_, b = st.linear(l, n)
        say(np.array_equal(decode(tr, b), F.unpack(tr, b, "mul1").astype(np.float32)), f"decoder = format.py's on layers.{l}.{n} ({b} bits, {tr.size * 16 // b:,} weights)")
    # independent: refs.py pieces against ref_decode.py's separately written ones, and algebra
    import ref_decode as Q
    g = np.random.default_rng(1)
    s = g.standard_normal((2, 4096)).astype(np.float32)
    s[:, 100:140] = s[:, 99:100]                                                              # ties
    key = Q.ref_topk(Q.score_key(s, np.arange(4096)[None]), np.array([4096, 4096]), 512)
    say(all(np.array_equal(key[r], top_exact(s[r].astype(np.float64), 512)) for r in (0, 1)), "top-512 with ties = ref_decode.py's int64 keys")
    vis = np.array([4090, 4001])
    s2 = np.where(np.arange(20000) < 19990, g.standard_normal(20000), -np.inf).astype(np.float32)[None]
    cb, _ = Q.ref_candidate_blocks(s2, np.array([19990]))
    say(np.array_equal(cb[0], top_exact(block_max(s2[0].astype(np.float64), np.zeros(20000), 19990)[0], 2048)), "candidate blocks = ref_decode.py's")
    p, q, c = coef(g.standard_normal((3, 4, D)), g.standard_normal((24, 4 * D)) * .01, np.ones(3), g.standard_normal(24))
    say(np.abs(c.exact.sum(1) - 1).max() < 2e-5 and np.abs(c.exact.sum(2) - 1).max() < 1e-2, "Sinkhorn output is doubly stochastic")
    print("no recorded value exists here for: linears' outputs, mHC, norms, FP8 / FP4 stores, index scores, attention, router, shared "
          "expert, head. Their definitions come from the Zig / HIP sources and refs.py (which graded the served HIP kernels); a common "
          "misreading of those sources by refs.py and this file would not show here.")
    return all(res)


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)
