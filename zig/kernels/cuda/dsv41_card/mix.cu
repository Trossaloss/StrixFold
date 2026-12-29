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

// fp32 -> bf16 bits, to nearest even; every NaN is 0x7fff (Triton's and the HIP kernels' conversion)
__device__ __forceinline__ uint32_t bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if (f != f) return 0x7fffu;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ uint2 pack(const float (&v)[4]) {
    return make_uint2(bf16_rne(v[0]) | (bf16_rne(v[1]) << 16), bf16_rne(v[2]) | (bf16_rne(v[3]) << 16));
}
__device__ __forceinline__ void unpack(uint2 u, float (&v)[4]) {
    v[0] = lo_f(u.x); v[1] = hi_f(u.x); v[2] = lo_f(u.y); v[3] = hi_f(u.y);
}

// e^x as Triton and the HIP kernels take it: 2^(x log2 e), the product rounded once
__device__ __forceinline__ float exp_(float x) { return exp2f(fmaf(x, 1.4426950216293335f, 0.f)); }

template <int O> __device__ __forceinline__ float xadd(float v) { return v + __shfl_xor_sync(ALL, v, O); }
// a warp's sum in the HIP kernels' order (row_shr 8, 4, 2, 1, then the halves); every lane gets it
__device__ __forceinline__ float warp_sum(float v) { return xadd<16>(xadd<1>(xadd<2>(xadd<4>(xadd<8>(v))))); }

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

// EXL3's input rotation of a 128-column block held by a warp, a quad a lane (Triton's _rot128 bits), stored as fp16
__device__ __forceinline__ void rot128_store(const float (&v)[4], uint2 sw, uint16_t* dst) {
    const float s0 = __half2float(__ushort_as_half(sw.x & 0xffffu)), s1 = __half2float(__ushort_as_half(sw.x >> 16));
    const float s2 = __half2float(__ushort_as_half(sw.y & 0xffffu)), s3 = __half2float(__ushort_as_half(sw.y >> 16));
    const float p1 = v[1] * s1, p3 = v[3] * s3;
    const float a0 = fmaf(v[0], s0, p1), a1 = fmaf(v[0], s0, -p1), a2 = fmaf(v[2], s2, p3), a3 = fmaf(v[2], s2, -p3);
    float b[4] = {a0 + a2, a1 + a3, a0 - a2, a1 - a3};
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float w = __shfl_xor_sync(ALL, b[e], o);
            b[e] = (lane & o) ? w - b[e] : b[e] + w;
        }
    uint32_t h[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) h[e] = __half_as_ushort(__float2half_rn(b[e] * 0.08838834764831845f));
    *reinterpret_cast<uint2*>(dst) = make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
}

// 1 / rms of a row of n columns from each thread's share, summed in the HIP finish's order
__device__ __forceinline__ float rms_inv(float share, int n, float eps, float (&sh)[8]) {
    const float w = warp_sum(share);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = w;
    __syncthreads();
    const float t = ((sh[0] + sh[4]) + (sh[2] + sh[6])) + ((sh[1] + sh[5]) + (sh[3] + sh[7]));
    return 1.0f / sqrtf(t / (float)n + eps);
}

// One row: the post (np > 0), the collapse with pre_in, the norm, its rotations and the tap
template <bool STORE_XO>
__device__ __forceinline__ void row_block(const tf_ds_card_hc_args& a, int row, float (&sh)[8]) {
    const int tid = threadIdx.x;
    Quad q[NQ];
    uint2 nw[NQ], cc[NQ];
#pragma unroll
    for (int c = 0; c < NQ; ++c) {
        load_quad(a.g, a.np, a.x, row, c * 1024 + tid * 4, q[c]);
        nw[c] = gp<const uint2>(a.nw)[c * 256 + tid];
    }
    float pi[4];
    Coef k[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        pi[s] = gp<const float>(a.pre_in)[row * 4 + s];
        if (a.np > 0) k[s] = load_coef(a.post, a.comb, row, s);
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NQ; ++c) {
        const int col = c * 1024 + tid * 4;
        float x[4][4], v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) unpack(q[c].x[j], x[j]);
        if (a.np > 0) {
            float y[4];
            uint2 o[4];
            post_y(q[c], a.np, y);
#pragma unroll
            for (int s = 0; s < 4; ++s) o[s] = post_stream(k[s], y, x);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (STORE_XO) *reinterpret_cast<uint2*>(gp<uint16_t>(a.xo) + (int64_t)row * WIDE + s * D + col) = o[s];
                unpack(o[s], x[s]);
            }
        }
        if (a.tap) {
#pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = (((x[0][e] + x[1][e]) + x[2][e]) + x[3][e]) * 0.25f;
            *reinterpret_cast<uint2*>(gp<uint16_t>(a.tap) + (int64_t)row * a.tap_ld + col) = pack(v);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
            v[e] = fmaf(pi[3], x[3][e], fmaf(pi[2], x[2][e], fmaf(pi[0], x[0][e], pi[1] * x[1][e])));
        cc[c] = pack(v);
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
        cc[c] = pack(v);
        gp<uint2>(a.out)[(int64_t)row * (D / 4) + c * 256 + tid] = cc[c];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (!a.rot_s[j]) continue;
        uint2 sw[NQ];
#pragma unroll
        for (int c = 0; c < NQ; ++c) sw[c] = gp<const uint2>(a.rot_s[j])[c * 256 + tid];
#pragma unroll
        for (int c = 0; c < NQ; ++c) {
            float v[4];
            unpack(cc[c], v);
            rot128_store(v, sw[c], gp<uint16_t>(a.rot_o[j]) + (int64_t)row * D + c * 1024 + tid * 4);
        }
    }
}

// A row's coefficients from its 40 blocks' partial sums, by one warp (aux.hc_finish's Sinkhorn)
__device__ __forceinline__ void sinkhorn_row(const tf_ds_card_hc_args& a, int row) {
    const int lane = threadIdx.x & 31;
    // volatile: other blocks of this launch wrote them (never a line this SM's cache already held)
    const volatile float* pr = gp<const volatile float>(a.part) + (int64_t)row * NB * 32;
    const float s0 = gp<const float>(a.scale)[0], s1 = gp<const float>(a.scale)[1], s2 = gp<const float>(a.scale)[2];
    const float base = lane < 24 ? gp<const float>(a.base)[lane] : 0.f;
    float m[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) m[b] = lane < 25 ? pr[b * 32 + lane] : 0.f;
    float mix = 0.f;
#pragma unroll
    for (int b = 0; b < NB; ++b) mix = mix + m[b];
    const float ss = __shfl_sync(ALL, mix, 24);
    mix = mix * (1.0f / sqrtf(ss / (float)WIDE + a.eps));
    const float pre_l = fmaf(s0, mix, base), post_l = __shfl_sync(ALL, fmaf(s1, mix, base), (lane & 3) + 4);
    if (lane < 4) {
        gp<float>(a.pre_out)[row * 4 + lane] = 1.0f / (1.0f + exp_(-pre_l)) + a.hc_eps;
        gp<float>(a.post)[row * 4 + lane] = 2.0f * (1.0f / (1.0f + exp_(-post_l)));
    }
    const float cl = __shfl_sync(ALL, fmaf(s2, mix, base), (lane & 15) + 8);   // lane i * 4 + j: comb[i][j]
    float cmax = fmaxf(cl, __shfl_xor_sync(ALL, cl, 2));
    cmax = fmaxf(cmax, __shfl_xor_sync(ALL, cmax, 1));
    const float ce = exp_(cl - cmax);
    float comb = ce / xadd<1>(xadd<2>(ce)) + a.hc_eps;
    comb = comb / (xadd<4>(xadd<8>(comb)) + a.hc_eps);
    for (int it = 1; it < a.iters; ++it) {
        comb = comb / (xadd<1>(xadd<2>(comb)) + a.hc_eps);
        comb = comb / (xadd<4>(xadd<8>(comb)) + a.hc_eps);
    }
    if (lane < 16) gp<float>(a.comb)[row * 16 + lane] = comb;
}

// Up to 8 rows' dots of the 24 mixing rows with block b of the (posted) streams: a warp makes a row's block, then a warp
// takes 3 mixing rows for every row. Sums as collect_hc_mix_part: 128 columns a tree, 4 trees in order.
template <bool STORE_XO>
__device__ __forceinline__ void mix_block(const tf_ds_card_hc_args& a, int g, int b, float (&xs)[RB][KB]) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, s = b / 10, col = (b % 10) * KB + lane * 4;
    const int r0 = g * RB, nr = min(RB, a.rows - r0);
    float4 fw[4][3];
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int m = 0; m < 3; ++m)
            fw[t][m] = *reinterpret_cast<const float4*>(gp<const float>(a.fn) + (3 * w + m) * WIDE + b * KB + t * 128 + lane * 4);
    if (w < nr) {
        const int row = r0 + w;
        float sq[4] = {0.f, 0.f, 0.f, 0.f};
        Quad q[4];
        uint2 o[4];
        if (a.np > 0) {
            const Coef k = load_coef(a.post, a.comb, row, s);
#pragma unroll
            for (int t = 0; t < 4; ++t) load_quad(a.g, a.np, a.x, row, col + t * 128, q[t]);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                float x[4][4], y[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) unpack(q[t].x[j], x[j]);
                post_y(q[t], a.np, y);
                o[t] = post_stream(k, y, x);
                if (STORE_XO) *reinterpret_cast<uint2*>(gp<uint16_t>(a.xo) + (int64_t)row * WIDE + s * D + col + t * 128) = o[t];
            }
        } else {
#pragma unroll
            for (int t = 0; t < 4; ++t)
                o[t] = *reinterpret_cast<const uint2*>(gp<const uint16_t>(a.x) + (int64_t)row * WIDE + s * D + col + t * 128);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float v[4];
            unpack(o[t], v);
            *reinterpret_cast<float4*>(&xs[w][t * 128 + lane * 4]) = make_float4(v[0], v[1], v[2], v[3]);
#pragma unroll
            for (int e = 0; e < 4; ++e) sq[e] = fmaf(v[e], v[e], sq[e]);
        }
        // the sum of squares: columns 0..63 (lanes 0..15) and 64..127 each a tree, then the two
        const float sp = xadd<1>(xadd<2>(xadd<4>(sq[0] + sq[1]))) + xadd<1>(xadd<2>(xadd<4>(sq[2] + sq[3])));
        const float ss = xadd<16>(xadd<8>(sp));
        if (lane == 0) gp<float>(a.part)[((int64_t)row * NB + b) * 32 + 24] = ss;
    }
    __syncthreads();
    for (int i = 0; i < nr; ++i) {
        float acc[3] = {0.f, 0.f, 0.f};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float4 x = *reinterpret_cast<const float4*>(&xs[i][t * 128 + lane * 4]);
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                const float4 f = fw[t][m];
                acc[m] = acc[m] + warp_sum(fmaf(f.x, x.x, f.y * x.y) + fmaf(f.z, x.z, f.w * x.w));
            }
        }
        if (lane < 3) gp<float>(a.part)[((int64_t)(r0 + i) * NB + b) * 32 + 3 * w + lane] = lane == 0 ? acc[0] : lane == 1 ? acc[1] : acc[2];
    }
}

// A block of row group g has finished its stores (and its reads of post / comb): the last of `want` makes the group's
// coefficients and leaves the counter zero
__device__ __forceinline__ void arrive(const tf_ds_card_hc_args& a, int g, int want, int& last) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(gp<int>(a.cnt) + g, 1) == want - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int w = threadIdx.x >> 5, row = g * RB + w;
    if (row < a.rows && w < RB) sinkhorn_row(a, row);
    if (threadIdx.x == 0) gp<int>(a.cnt)[g] = 0;
}
}  // namespace

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_hc_site(tf_ds_card_hc_args a) {
    __shared__ __align__(16) float xs[RB][KB];
    __shared__ float sh[8];
    __shared__ int last;
    const int nmix = (int)gridDim.x - a.rows, bid = blockIdx.x;
    int g;
    if (bid < nmix) {
        g = bid / NB;
        mix_block<false>(a, g, bid % NB, xs);
    } else {
        g = (bid - nmix) / RB;
        row_block<true>(a, bid - nmix, sh);
    }
    arrive(a, g, NB + min(RB, a.rows - g * RB), last);
}

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_hc_row(tf_ds_card_hc_args a) {
    __shared__ float sh[8];
    row_block<true>(a, blockIdx.x, sh);
}

// a.np is ignored: the streams are x
extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_hc_coef(tf_ds_card_hc_args a) {
    __shared__ __align__(16) float xs[RB][KB];
    __shared__ int last;
    a.np = 0;
    const int g = blockIdx.x / NB;
    mix_block<false>(a, g, blockIdx.x % NB, xs);
    arrive(a, g, NB, last);
}

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_hc_post(tf_ds_card_hc_args a) {
    const int row = blockIdx.x, tid = threadIdx.x;
    Coef k[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) k[s] = load_coef(a.post, a.comb, row, s);
    Quad q[NQ];
#pragma unroll
    for (int c = 0; c < NQ; ++c) load_quad(a.g, a.np, a.x, row, c * 1024 + tid * 4, q[c]);
#pragma unroll
    for (int c = 0; c < NQ; ++c) {
        float x[4][4], y[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) unpack(q[c].x[j], x[j]);
        post_y(q[c], a.np, y);
#pragma unroll
        for (int s = 0; s < 4; ++s)
            *reinterpret_cast<uint2*>(gp<uint16_t>(a.xo) + (int64_t)row * WIDE + s * D + c * 1024 + tid * 4) = post_stream(k[s], y, x);
    }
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
                                 gp<uint16_t>(a.rot_o[j]) + (int64_t)row * a.d + c * 1024 + tid * 4);
                }
}

extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_embed_init(tf_ds_card_embed_args a) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const uint2* e = gp<const uint2>(a.emb) + gp<const int64_t>(a.ids)[row] * (D / 4);
    uint2* h = gp<uint2>(a.h) + (int64_t)row * D;
    uint2 v[NQ];
#pragma unroll
    for (int c = 0; c < NQ; ++c) v[c] = e[c * 256 + tid];
#pragma unroll
    for (int c = 0; c < NQ; ++c)
#pragma unroll
        for (int s = 0; s < 4; ++s) h[s * (D / 4) + c * 256 + tid] = v[c];
    if (tid < 4) gp<float>(a.pre)[row * 4 + tid] = tid == 0 ? 1.f : 0.f;
}

template <bool TAP>
__device__ __forceinline__ void collapse_block(const tf_ds_card_collapse_args& a) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const uint2* h = gp<const uint2>(a.h) + (int64_t)row * D;
    float p[4] = {0.f, 0.f, 0.f, 0.f};
    if (!TAP)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[j] = gp<const float>(a.pre)[row * 4 + j];
#pragma unroll
    for (int c = 0; c < NQ; ++c) {
        float x[4][4], v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) unpack(h[j * (D / 4) + c * 256 + tid], x[j]);
#pragma unroll
        for (int e = 0; e < 4; ++e)
            v[e] = TAP ? (((x[0][e] + x[1][e]) + x[2][e]) + x[3][e]) * 0.25f
                       : fmaf(p[3], x[3][e], fmaf(p[2], x[2][e], fmaf(p[0], x[0][e], p[1] * x[1][e])));
        *reinterpret_cast<uint2*>(gp<uint16_t>(a.out) + (int64_t)row * a.ld + c * 1024 + tid * 4) = pack(v);
    }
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
