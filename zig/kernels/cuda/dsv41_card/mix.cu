/* The residual state's work of a decode round on the card (sm_86 and later): mix_abi.h says what each kernel takes and
 * computes. A port of the served HIP kernels (zig/kernels/hip/dsv41/aux_hc.hip hc_finish, coll.hip collect_hc_mix_part /
 * collect_hc_row) with the exchange taken out, folded into fewer launches; the launch folding (the pending post inside
 * the mixes, the norm inside the finish) is also ExLlamaV3's (hc_fuse.cuh). Every sum has the HIP kernels' order, so the
 * streams, the mixes' partial dots and the sums of squares carry their bits; exp2 and sqrt are the card's own (sqrtf is
 * correctly rounded) where gfx1151 uses v_exp_f32 and v_sqrt_f32, each within an ulp.
 * A row's result depends on its own inputs only: every sum runs over one row, in an order fixed by D. */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "mix_abi.h"

namespace {
constexpr int D = 5120, WIDE = 4 * D, NB = 40, KB = 512, RB = TF_DS_CARD_HC_RB, NT = TF_DS_CARD_MIX_BLOCK;
constexpr int NQ = D / 4 / NT;   // a thread's column quads of a row (hc_row)
constexpr unsigned ALL = 0xffffffffu;

template <class T> __device__ __forceinline__ T* gp(uint64_t a) { return reinterpret_cast<T*>(a); }
__device__ __forceinline__ float lo_f(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi_f(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

// fp32 -> bf16 in the high half, to nearest even. f comes out of arithmetic, so a NaN is NVIDIA's 0x7fffffff, which the signed
// minimum keeps a NaN (0x7fff, Triton's and the HIP kernels'); every other value is below the minimum
__device__ __forceinline__ uint32_t rne_hi(float f) {
    const int u = min(__float_as_int(f), 0x7fff0000);
    return (uint32_t)u + 0x7fffu + (((uint32_t)u >> 16) & 1u);
}
__device__ __forceinline__ uint2 pack(const float (&v)[4]) {
    return make_uint2(__byte_perm(rne_hi(v[0]), rne_hi(v[1]), 0x7632), __byte_perm(rne_hi(v[2]), rne_hi(v[3]), 0x7632));
}
__device__ __forceinline__ void unpack(uint2 u, float (&v)[4]) {
    v[0] = lo_f(u.x); v[1] = hi_f(u.x); v[2] = lo_f(u.y); v[3] = hi_f(u.y);
}

// e^x as Triton and the HIP kernels take it: 2^(x log2 e), the product rounded once
__device__ __forceinline__ float exp_(float x) { return exp2f(fmaf(x, 1.4426950216293335f, 0.f)); }

template <int O> __device__ __forceinline__ float xadd(float v) { return v + __shfl_xor_sync(ALL, v, O); }
// a warp's sum in the HIP kernels' order (row_shr 8, 4, 2, 1, then the halves); every lane gets it
__device__ __forceinline__ float warp_sum(float v) { return xadd<16>(xadd<1>(xadd<2>(xadd<4>(xadd<8>(v))))); }

// Two sums' next tree level in one shuffle: lanes without bit O go on with a, lanes with it with b
template <int O> __device__ __forceinline__ float two(float a, float b) {
    const bool up = (threadIdx.x & O) != 0;
    return (up ? b : a) + __shfl_xor_sync(ALL, up ? a : b, O);
}
// warp_sum of v[m][t], 12 sums in 13 shuffles, the same trees (so the same bits): lane l gets sum m = l & 3 (3: again 2),
// t = (l >> 2) & 3
__device__ __forceinline__ float warp_sum12(const float (&v)[3][4]) {
    float b[3][2], c[3];
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        b[m][0] = two<8>(v[m][0], v[m][2]);
        b[m][1] = two<8>(v[m][1], v[m][3]);
        c[m] = two<4>(b[m][0], b[m][1]);
    }
    // lanes l & 1: sum 1; else l & 2: sum 2 (kept by both halves of the last level), else sum 0
    return xadd<16>(two<1>(two<2>(c[0], c[2]), xadd<2>(c[1])));
}

// The post's inputs of one row's column quad: the partials and the old streams
struct Quad { float4 g[4]; uint2 x[4]; };
__device__ __forceinline__ void load_quad(const uint64_t (&g)[4], int np, uint64_t x, int row, int col, Quad& q) {
    const uint2* xr = reinterpret_cast<const uint2*>(gp<const uint16_t>(x) + (int64_t)row * WIDE + col);
#pragma unroll
    for (int j = 0; j < 4; ++j) q.x[j] = xr[j * (D / 4)];
#pragma unroll
    for (int k = 0; k < 4; ++k)
        if (k < np) q.g[k] = *reinterpret_cast<const float4*>(gp<const float>(g[k]) + (int64_t)row * D + col);
}
__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
// y = bf16(sum of the partials) in the order mix_abi.h gives
__device__ __forceinline__ void post_y(const Quad& q, int np, float (&y)[4]) {
    float4 s = q.g[0];
    if (np >= 2) s = add4(s, q.g[1]);
    if (np == 3) s = add4(s, q.g[2]);
    if (np == 4) s = add4(s, add4(q.g[2], q.g[3]));
    const float v[4] = {s.x, s.y, s.z, s.w};
    unpack(pack(v), y);
}
struct Coef { float c[4], p; };   // stream s's comb[., s] and post[s]
__device__ __forceinline__ Coef load_coef(uint64_t post, uint64_t comb, int row, int s) {
    Coef k;
#pragma unroll
    for (int j = 0; j < 4; ++j) k.c[j] = gp<const float>(comb)[row * 16 + j * 4 + s];
    k.p = gp<const float>(post)[row * 4 + s];
    return k;
}
__device__ __forceinline__ uint2 post_stream(const Coef& k, const float (&y)[4], const float (&x)[4][4]) {
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
        v[e] = fmaf(k.p, y[e], fmaf(k.c[3], x[3][e], fmaf(k.c[2], x[2][e], fmaf(k.c[0], x[0][e], k.c[1] * x[1][e]))));
    return pack(v);
}

// A butterfly over lane bit O for two values: the lanes without the bit take a's pair (sum, difference), those with it b's
template <int O> __device__ __forceinline__ void bfly(float& a, float& b) {
    const bool up = (threadIdx.x & O) != 0;
    const float mine = up ? b : a, other = __shfl_xor_sync(ALL, up ? a : b, O);
    const float lo = up ? other : mine, hi = up ? mine : other;   // (the pair's value at the lower column first)
    a = lo + hi;
    b = lo - hi;
}
// EXL3's input rotation of a 128-column block held by a warp, a quad a lane (Triton's _rot128 bits: the butterflies in column bit
// order), stored as fp16. Each lane butterfly also swaps its lane bit with one of the two bits of the place in the quad, so
// lane l ends with columns l, l + 32, l + 64, l + 96. dst: the block's first column
__device__ __forceinline__ void rot128_store(const float (&v)[4], uint2 sw, uint16_t* dst) {
    const float s0 = __half2float(__ushort_as_half(sw.x & 0xffffu)), s1 = __half2float(__ushort_as_half(sw.x >> 16));
    const float s2 = __half2float(__ushort_as_half(sw.y & 0xffffu)), s3 = __half2float(__ushort_as_half(sw.y >> 16));
    const float p1 = v[1] * s1, p3 = v[3] * s3;
    const float a0 = fmaf(v[0], s0, p1), a1 = fmaf(v[0], s0, -p1), a2 = fmaf(v[2], s2, p3), a3 = fmaf(v[2], s2, -p3);
    float b[4] = {a0 + a2, a1 + a3, a0 - a2, a1 - a3};   // place: column bits (0, 1)
    bfly<1>(b[0], b[1]);   // place bit 0 <-> lane bit 0
    bfly<1>(b[2], b[3]);
    bfly<2>(b[0], b[2]);   // place bit 1 <-> lane bit 1
    bfly<2>(b[1], b[3]);
    bfly<4>(b[0], b[1]);
    bfly<4>(b[2], b[3]);
    bfly<8>(b[0], b[2]);
    bfly<8>(b[1], b[3]);
    bfly<16>(b[0], b[1]);
    bfly<16>(b[2], b[3]);
    // now the lane's bits are column bits 0, 1, 2, 3, 4 and place bits 1, 0 are column bits 5, 6
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int e = 0; e < 4; ++e)
        dst[lane + 32 * ((e >> 1) + 2 * (e & 1))] = __half_as_ushort(__float2half_rn(b[e] * 0.08838834764831845f));
}

// 1 / rms of a row of n columns from each thread's share, summed in the HIP finish's order
__device__ __forceinline__ float rms_inv(float share, int n, float eps, float (&sh)[8]) {
    const float w = warp_sum(share);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = w;
    __syncthreads();
    const float t = ((sh[0] + sh[4]) + (sh[2] + sh[6])) + ((sh[1] + sh[5]) + (sh[3] + sh[7]));
    return 1.0f / sqrtf(t / (float)n + eps);
}

// 1024 columns of a row, all four streams: the post (np > 0), the tap and the collapse with pre_in, left in `out` before its norm
__device__ __forceinline__ void chunk_block(const tf_ds_card_hc_args& a, int row, int c) {
    const int col = c * 1024 + threadIdx.x * 4;
    Quad q;
    load_quad(a.g, a.np, a.x, row, col, q);
    float pi[4], x[4][4], v[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) pi[s] = gp<const float>(a.pre_in)[row * 4 + s];
#pragma unroll
    for (int j = 0; j < 4; ++j) unpack(q.x[j], x[j]);
    if (a.np > 0) {
        Coef k[4];
        float y[4];
        uint2 o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) k[s] = load_coef(a.post, a.comb, row, s);
        post_y(q, a.np, y);
#pragma unroll
        for (int s = 0; s < 4; ++s) o[s] = post_stream(k[s], y, x);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            *reinterpret_cast<uint2*>(gp<uint16_t>(a.xo) + (int64_t)row * WIDE + s * D + col) = o[s];
            unpack(o[s], x[s]);
        }
    }
    if (a.tap) {
#pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = (((x[0][e] + x[1][e]) + x[2][e]) + x[3][e]) * 0.25f;
        *reinterpret_cast<uint2*>(gp<uint16_t>(a.tap) + (int64_t)row * a.tap_ld + col) = pack(v);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) v[e] = fmaf(pi[3], x[3][e], fmaf(pi[2], x[2][e], fmaf(pi[0], x[0][e], pi[1] * x[1][e])));
    *reinterpret_cast<uint2*>(gp<uint16_t>(a.out) + (int64_t)row * D + col) = pack(v);
}

// The norm of a row whose collapse is in `out`, and its rotations, by one block
__device__ __forceinline__ void norm_row(const tf_ds_card_hc_args& a, int row, float (&sh)[8]) {
    const int tid = threadIdx.x;
    uint2 nw[NQ], cc[NQ];
    uint2* out = gp<uint2>(a.out) + (int64_t)row * (D / 4) + tid;
#pragma unroll
    for (int c = 0; c < NQ; ++c) {   // (volatile: other blocks of this launch wrote it)
        const volatile uint2* p = out + c * 256;
        cc[c].x = p->x;
        cc[c].y = p->y;
        nw[c] = gp<const uint2>(a.nw)[c * 256 + tid];
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NQ; ++c) {
        float v[4];
        unpack(cc[c], v);
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = fmaf(v[e], v[e], acc[e]);
    }
    const float rinv = rms_inv((acc[0] + acc[1]) + (acc[2] + acc[3]), D, a.eps, sh);
#pragma unroll
    for (int c = 0; c < NQ; ++c) {
        float v[4], w[4];
        unpack(cc[c], v);
        unpack(nw[c], w);
#pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = w[e] * (v[e] * rinv);
        out[c * 256] = cc[c] = pack(v);
    }
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        if (!a.rot_s[j]) continue;
        uint2 sw[NQ];
#pragma unroll
        for (int c = 0; c < NQ; ++c) sw[c] = gp<const uint2>(a.rot_s[j])[c * 256 + tid];
#pragma unroll
        for (int c = 0; c < NQ; ++c) {
            float v[4];
            unpack(cc[c], v);
            rot128_store(v, sw[c], gp<uint16_t>(a.rot_o[j]) + (int64_t)row * D + c * 1024 + (tid >> 5) * 128);
        }
    }
}

// a / b, correctly rounded for the Sinkhorn's operands (a in [0, 2], b near 1: no scaling, no special cases)
__device__ __forceinline__ float div_(float a, float b) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(b));
    r = fmaf(fmaf(-b, r, 1.f), r, r);
    const float q = a * r;
    return fmaf(fmaf(-q, b, a), r, q);
}

// The coefficients of row group g's rows from their 40 blocks' partial sums (aux.hc_finish's Sinkhorn), a warp a row
__device__ __forceinline__ void sinkhorn_rows(const tf_ds_card_hc_args& a, int g) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, row = g * RB + w;
    if (w >= RB || row >= a.rows) return;
    const float *sc = gp<const float>(a.scale), base = lane < 24 ? gp<const float>(a.base)[lane] : 0.f, s0 = sc[0], s1 = sc[1], s2 = sc[2];
    // volatile: other blocks of this launch wrote them (never a line this SM's cache already held)
    const volatile float* pr = gp<const volatile float>(a.part) + (int64_t)row * NB * 32 + min(lane, 24);
    float m[NB], mix = 0.f;
#pragma unroll
    for (int b = 0; b < NB; ++b) m[b] = pr[b * 32];
#pragma unroll
    for (int b = 0; b < NB; ++b) mix = mix + m[b];
    mix = mix * (1.0f / sqrtf(__shfl_sync(ALL, mix, 24) / (float)WIDE + a.eps));
    const float pre_l = fmaf(s0, mix, base), post_l = __shfl_sync(ALL, fmaf(s1, mix, base), (lane & 3) + 4);
    const float cl = __shfl_sync(ALL, fmaf(s2, mix, base), (lane & 15) + 8);   // lane i * 4 + j: comb[i][j]
    if (lane < 4) {
        gp<float>(a.pre_out)[row * 4 + lane] = 1.0f / (1.0f + exp_(-pre_l)) + a.hc_eps;
        gp<float>(a.post)[row * 4 + lane] = 2.0f * (1.0f / (1.0f + exp_(-post_l)));
    }
    float cmax = fmaxf(cl, __shfl_xor_sync(ALL, cl, 2));
    cmax = fmaxf(cmax, __shfl_xor_sync(ALL, cmax, 1));
    const float ce = exp_(cl - cmax);
    float comb = div_(ce, xadd<1>(xadd<2>(ce))) + a.hc_eps;
    comb = div_(comb, xadd<4>(xadd<8>(comb)) + a.hc_eps);
    for (int it = 1; it < a.iters; ++it) {
        comb = div_(comb, xadd<1>(xadd<2>(comb)) + a.hc_eps);
        comb = div_(comb, xadd<4>(xadd<8>(comb)) + a.hc_eps);
    }
    if (lane < 16) gp<float>(a.comb)[row * 16 + lane] = comb;
}

// Up to 8 rows' dots of the 24 mixing rows with block b of the (posted) streams, and their sums of squares. The warps share
// out the rows' 128-column tiles, two each at a time, and put them in xs; then a warp takes 3 mixing rows for every row.
// Sums as collect_hc_mix_part: a tree over a tile's lanes, the 4 tiles in order.
__device__ __forceinline__ void mix_block(const tf_ds_card_hc_args& a, int g, int b, float (&xs)[RB][KB], float (&ts)[RB][24][4]) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, s = b / 10, col = (b % 10) * KB + lane * 4;
    const int r0 = g * RB, nr = min(RB, a.rows - r0);
    float4 fw[4][3];
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int m = 0; m < 3; ++m)
            fw[t][m] = *reinterpret_cast<const float4*>(gp<const float>(a.fn) + (3 * w + m) * WIDE + b * KB + t * 128 + lane * 4);
#pragma unroll 1
    for (int h = 0; h < nr * 4; h += 16) {
        Quad q[2];
        Coef k[2];
        uint2 o[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int item = h + w + 8 * i, row = r0 + (item >> 2), c = col + (item & 3) * 128;
            if (item >= nr * 4) continue;
            if (a.np > 0) {
                k[i] = load_coef(a.post, a.comb, row, s);
                load_quad(a.g, a.np, a.x, row, c, q[i]);
            } else {
                o[i] = *reinterpret_cast<const uint2*>(gp<const uint16_t>(a.x) + (int64_t)row * WIDE + s * D + c);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int item = h + w + 8 * i;
            if (item >= nr * 4) continue;
            if (a.np > 0) {
                float x[4][4], y[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) unpack(q[i].x[j], x[j]);
                post_y(q[i], a.np, y);
                o[i] = post_stream(k[i], y, x);
            }
            float v[4];
            unpack(o[i], v);
            *reinterpret_cast<float4*>(&xs[item >> 2][(item & 3) * 128 + lane * 4]) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
    __syncthreads();
    // lane l keeps mixing row 3 w + m of tile t: m 0 for l & 3 == 0, 1 for 1, 2 for 2
    const int m = lane & 3, t = (lane >> 2) & 3;
    for (int i = 0; i < nr; ++i) {
        float d[3][4], sq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 x = *reinterpret_cast<const float4*>(&xs[i][k * 128 + lane * 4]);
            sq[0] = fmaf(x.x, x.x, sq[0]);
            sq[1] = fmaf(x.y, x.y, sq[1]);
            sq[2] = fmaf(x.z, x.z, sq[2]);
            sq[3] = fmaf(x.w, x.w, sq[3]);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const float4 f = fw[k][j];
                d[j][k] = fmaf(f.x, x.x, f.y * x.y) + fmaf(f.z, x.z, f.w * x.w);
            }
        }
        const float v = warp_sum12(d);
        if (lane < 16 && m < 3) ts[i][3 * w + m][t] = v;
        if (w == i) {   // columns 0..63 (lanes 0..15) and 64..127 each a tree, then the two
            const float ss = xadd<16>(xadd<8>(xadd<1>(xadd<2>(xadd<4>(sq[0] + sq[1]))) + xadd<1>(xadd<2>(xadd<4>(sq[2] + sq[3])))));
            if (lane == 0) gp<float>(a.part)[((int64_t)(r0 + i) * NB + b) * 32 + 24] = ss;
        }
    }
    __syncthreads();
    for (int k = tid; k < nr * 24; k += NT) {
        const float* v = ts[k / 24][k % 24];
        gp<float>(a.part)[((int64_t)(r0 + k / 24) * NB + b) * 32 + k % 24] = (((0.f + v[0]) + v[1]) + v[2]) + v[3];
    }
}

// Everything this block did so far is seen by the block that gets true: the last of `want` to come to counter i, which it
// leaves zero
__device__ __forceinline__ bool last_of(const tf_ds_card_hc_args& a, int i, int want, int& last) {
    int* c = gp<int>(a.cnt) + i;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(c, 1) == want - 1;
        if (last) *c = 0;
    }
    __syncthreads();
    const bool l = last != 0;
    __threadfence();
    __syncthreads();
    return l;
}
constexpr int ROW_CNT = TF_DS_CARD_MIX_ROWS / RB;   // cnt: the row groups' counters, then the rows'
}  // namespace

extern "C" __global__ __launch_bounds__(NT, 2) void tf_ds_card_hc_site(tf_ds_card_hc_args a) {
    __shared__ __align__(16) float xs[RB][KB];
    __shared__ float ts[RB][24][4];
    __shared__ float sh[8];
    __shared__ int last;
    const int nmix = (int)gridDim.x - NQ * a.rows, bid = blockIdx.x, row = (bid - nmix) / NQ;
    const int g = bid < nmix ? bid / NB : row / RB, want = NB + min(RB, a.rows - g * RB);
    if (bid < nmix) {
        mix_block(a, g, bid % NB, xs, ts);
    } else {
        chunk_block(a, row, (bid - nmix) % NQ);
        if (!last_of(a, ROW_CNT + row, NQ, last)) return;
    }
    // the group's 40 blocks have stored their sums and its rows' blocks have read post / comb: the last overwrites them
    if (last_of(a, g, want, last)) sinkhorn_rows(a, g);
    if (bid >= nmix) norm_row(a, row, sh);
}

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_hc_row(tf_ds_card_hc_args a) {
    __shared__ float sh[8];
    __shared__ int last;
    const int row = blockIdx.x / NQ;
    chunk_block(a, row, blockIdx.x % NQ);
    if (last_of(a, ROW_CNT + row, NQ, last)) norm_row(a, row, sh);
}

// a.np is ignored: the streams are x
extern "C" __global__ __launch_bounds__(NT, 2) void tf_ds_card_hc_coef(tf_ds_card_hc_args a) {
    __shared__ __align__(16) float xs[RB][KB];
    __shared__ float ts[RB][24][4];
    __shared__ int last;
    a.np = 0;
    const int g = blockIdx.x / NB;
    mix_block(a, g, blockIdx.x % NB, xs, ts);
    if (last_of(a, g, NB, last)) sinkhorn_rows(a, g);
}

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_hc_post(tf_ds_card_hc_args a) {
    if (a.np <= 0) return;   // nothing pending: xo is not written
    const int row = blockIdx.x / NQ, col = (blockIdx.x % NQ) * 1024 + threadIdx.x * 4;
    Quad q;
    load_quad(a.g, a.np, a.x, row, col, q);
    float x[4][4], y[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) unpack(q.x[j], x[j]);
    post_y(q, a.np, y);
#pragma unroll
    for (int s = 0; s < 4; ++s)
        *reinterpret_cast<uint2*>(gp<uint16_t>(a.xo) + (int64_t)row * WIDE + s * D + col) = post_stream(load_coef(a.post, a.comb, row, s), y, x);
}

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_rmsnorm(tf_ds_card_rmsnorm_args a) {
    __shared__ float sh[8];
    const int row = blockIdx.x, tid = threadIdx.x, n4 = a.d >> 2;
    const uint2* xr = reinterpret_cast<const uint2*>(gp<const uint16_t>(a.x) + (int64_t)row * a.xs);
    uint2 x[NQ];
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, v[4], w[4];
#pragma unroll
    for (int c = 0; c < NQ; ++c)
        if (c * 256 + tid < n4) x[c] = xr[c * 256 + tid];
#pragma unroll
    for (int c = 0; c < NQ; ++c)
        if (c * 256 + tid < n4) {
            unpack(x[c], v);
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[e] = fmaf(v[e], v[e], acc[e]);
        }
    const float rinv = rms_inv((acc[0] + acc[1]) + (acc[2] + acc[3]), a.d, a.eps, sh);
#pragma unroll
    for (int c = 0; c < NQ; ++c)
        if (c * 256 + tid < n4) {
            unpack(x[c], v);
            unpack(gp<const uint2>(a.w)[c * 256 + tid], w);
#pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = w[e] * (v[e] * rinv);
            x[c] = pack(v);
            *reinterpret_cast<uint2*>(gp<uint16_t>(a.out) + (int64_t)row * a.os + c * 1024 + tid * 4) = x[c];
        }
#pragma unroll
    for (int j = 0; j < 2; ++j)
        if (a.rot_s[j])
            for (int c = 0; c < NQ; ++c)
                if (c * 256 + tid < n4) {   // (d is a multiple of 128: a warp in or out as one)
                    unpack(x[c], v);
                    rot128_store(v, gp<const uint2>(a.rot_s[j])[c * 256 + tid],
                                 gp<uint16_t>(a.rot_o[j]) + (int64_t)row * a.d + c * 1024 + (tid >> 5) * 128);
                }
}

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_embed_init(tf_ds_card_embed_args a) {
    const int row = blockIdx.x / NQ, c = blockIdx.x % NQ, tid = threadIdx.x;
    const uint2* e = gp<const uint2>(a.emb) + gp<const int64_t>(a.ids)[row] * (D / 4);
    uint2* h = gp<uint2>(a.h) + (int64_t)row * D;
    const uint2 v = e[c * 256 + tid];
#pragma unroll
    for (int s = 0; s < 4; ++s) h[s * (D / 4) + c * 256 + tid] = v;
    if (c == 0 && tid < 4) gp<float>(a.pre)[row * 4 + tid] = tid == 0 ? 1.f : 0.f;
}

template <bool TAP>
__device__ __forceinline__ void collapse_block(const tf_ds_card_collapse_args& a) {
    const int row = blockIdx.x / NQ, col = (blockIdx.x % NQ) * 1024 + threadIdx.x * 4;
    float p[4] = {0.f, 0.f, 0.f, 0.f}, x[4][4], v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (!TAP) p[j] = gp<const float>(a.pre)[row * 4 + j];
        unpack(gp<const uint2>(a.h)[(int64_t)row * D + j * (D / 4) + col / 4], x[j]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e)
        v[e] = TAP ? (((x[0][e] + x[1][e]) + x[2][e]) + x[3][e]) * 0.25f
                   : fmaf(p[3], x[3][e], fmaf(p[2], x[2][e], fmaf(p[0], x[0][e], p[1] * x[1][e])));
    *reinterpret_cast<uint2*>(gp<uint16_t>(a.out) + (int64_t)row * a.ld + col) = pack(v);
}
extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_tap(tf_ds_card_collapse_args a) { collapse_block<true>(a); }
extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_collapse(tf_ds_card_collapse_args a) { collapse_block<false>(a); }

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_engram_gate(tf_ds_card_engram_args a) {
    __shared__ float sh[4][3][8];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    uint2 hv[NQ][4], val[NQ];
    Coef k[4];
    if (a.np > 0)
#pragma unroll
        for (int s = 0; s < 4; ++s) k[s] = load_coef(a.post, a.comb, row, s);
    const uint2* kv = gp<const uint2>(a.kv) + (int64_t)row * (5 * D / 4);
    float t[4][3][4];
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int i = 0; i < 3; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) t[s][i][e] = 0.f;
#pragma unroll
    for (int c = 0; c < NQ; ++c) {
        const int q4 = c * 256 + tid;
        Quad q;
        load_quad(a.g, a.np, a.h, row, q4 * 4, q);
        val[c] = kv[4 * (D / 4) + q4];
        float x[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) { hv[c][s] = q.x[s]; unpack(q.x[s], x[s]); }
        if (a.np > 0) {
            float y[4];
            post_y(q, a.np, y);
#pragma unroll
            for (int s = 0; s < 4; ++s) hv[c][s] = post_stream(k[s], y, x);
#pragma unroll
            for (int s = 0; s < 4; ++s) unpack(hv[c][s], x[s]);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float kk[4];
            unpack(kv[s * (D / 4) + q4], kk);
            const float4 w = gp<const float4>(a.qk)[s * (D / 4) + q4];
            const float wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                t[s][0][e] = fmaf(x[s][e], x[s][e], t[s][0][e]);
                t[s][1][e] = fmaf(kk[e], kk[e], t[s][1][e]);
                t[s][2][e] = fmaf(x[s][e] * wv[e], kk[e], t[s][2][e]);
            }
        }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float v = warp_sum((t[s][i][0] + t[s][i][1]) + (t[s][i][2] + t[s][i][3]));
            if (lane == 0) sh[s][i][tid >> 5] = v;
        }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float z[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float* p = sh[s][i];
            z[i] = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
        }
        const float rstd = (1.0f / sqrtf(z[0] / (float)D + a.eps)) * (1.0f / sqrtf(z[1] / (float)D + a.eps));
        const float dot = z[2] * rstd * (1.0f / sqrtf((float)D));
        const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        const float gate = 1.0f / (1.0f + exp_(dot < 0.f ? mag : -mag));
#pragma unroll
        for (int c = 0; c < NQ; ++c) {
            float x[4], v[4];
            unpack(hv[c][s], x);
            unpack(val[c], v);
#pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = fmaf(gate, v[e], x[e]);
            gp<uint2>(a.out)[(int64_t)row * D + s * (D / 4) + c * 256 + tid] = pack(v);
        }
    }
}
