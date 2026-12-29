/* Bench only: kernels the card's were chosen against.
 *   cand_head_topk    zig/kernels/hip/dsv41/aux.hip's tf_ds_aux_head_topk (a row a block of 1024), ported word for word
 *   cand_gemv_*       ExLlamaV3's routing_gemv_rows_kernel (exllamav3_ext/routing.cu), its rows read as bf16.
 *                     Copyright (c) 2025 Turboderp, MIT License */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <type_traits>

__device__ inline void topk_bin(const unsigned int* hist, int want, int& bin, int& above) {
    const int lane = threadIdx.x & 31;
    unsigned int v[8], s = 0;                                  // lane l: bins 255 - 8 l - j, j = 0..7 (descending)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = hist[255 - 8 * lane - j];
        s += v[j];
    }
    unsigned int incl = s;                                     // inclusive prefix over lanes (lane 0 = the top bins)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned int t = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += t;
    }
    const unsigned int excl = incl - s;
    const uint64_t hit = __ballot_sync(0xffffffffu, incl >= (unsigned int)want && excl < (unsigned int)want);
    const int src = __ffsll((unsigned long long)hit) - 1;      // the lane whose bins reach want (exists: n >= k)
    unsigned int c = excl;
    int b = 0;
    if (lane == src) {
        b = 255 - 8 * lane - 7;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (c + v[j] >= (unsigned int)want) {
                b = 255 - 8 * lane - j;
                break;
            }
            c += v[j];
        }
    }
    bin = __shfl_sync(0xffffffffu, b, src);
    above = (int)__shfl_sync(0xffffffffu, c, src);
}
struct tf_ds_aux_cand {
    float v;
    uint32_t id;
};

__device__ __forceinline__ uint32_t tf_ds_head_key_hi(float x) {
    unsigned int bits = __float_as_uint(x);
    if (bits == 0x80000000u) bits = 0u;                        // + 0.0
    const int sb = (int)bits;
    const int ordered = sb < 0 ? (sb ^ 0x7FFFFFFF) : sb;
    return ((uint32_t)ordered) ^ 0x80000000u;
}

extern "C" __global__ void __launch_bounds__(1024) cand_head_topk(const float* logits, uint64_t ld, int32_t n,
                                                                       int32_t first, int32_t want, uint8_t* out,
                                                                       uint64_t stride) {
    __shared__ unsigned int hist[256];
    __shared__ uint64_t prefix_s, mask_s;
    __shared__ int want_s, done_s, count_s, avail_s;
    __shared__ unsigned int flag_s;
    const float* row = logits + (uint64_t)blockIdx.x * ld;
    uint8_t* orow = out + (uint64_t)blockIdx.x * stride;
    tf_ds_aux_cand* cand = reinterpret_cast<tf_ds_aux_cand*>(orow + 8);
    const float ninf = -__int_as_float(0x7f800000);
    const int tid = threadIdx.x;
    if (tid == 0) {
        avail_s = 0;
        flag_s = 0u;
        count_s = 0;
    }
    __syncthreads();
    int lc = 0, lf = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = row[i];
        if (v != v) {
            if (first && i < want) lf = 1;                    // topCandidates' first `want` indices, rank 0's half
        } else {
            lc++;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        lc += __shfl_down_sync(0xffffffffu, lc, off);
        lf |= __shfl_down_sync(0xffffffffu, lf, off);
    }
    if ((tid & 31) == 0) {
        atomicAdd(&avail_s, lc);
        if (lf) atomicOr(&flag_s, 1u);
    }
    __syncthreads();
    const int avail = avail_s;
    const int k = want < avail ? want : avail;
    if (tid == 0) *reinterpret_cast<uint64_t*>(orow) = (uint64_t)flag_s;
    for (int j = k + tid; j < want; j += blockDim.x) {
        cand[j].v = ninf;
        cand[j].id = 0xFFFFFFFFu;
    }
    if (k <= 0) return;
    if (tid == 0) {
        prefix_s = 0;
        mask_s = 0;
        want_s = k;
        done_s = 0;
        count_s = 0;
    }
    __syncthreads();
    for (int d = 7; d >= 0; --d) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        if (done_s) break;
        const uint64_t prefix = prefix_s, mask = mask_s;
        for (int i = tid; i < n; i += blockDim.x) {
            const float v = row[i];
            if (v != v) continue;
            const uint64_t u = ((uint64_t)tf_ds_head_key_hi(v) << 32) | (uint64_t)(0xFFFFFFFFu - (unsigned int)i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * d)) & 0xff], 1u);
        }
        __syncthreads();
        if (tid < 32) {
            const int w = want_s;
            int b, above;
            topk_bin(hist, w, b, above);
            if (tid == 0) {
                const int rest = w - above;                    // keys wanted from bin b
                want_s = rest;
                prefix_s = prefix | ((uint64_t)b << (8 * d));
                mask_s = mask | (0xffull << (8 * d));
                done_s = (int)hist[b] == rest;                 // bin b holds exactly the keys still wanted
            }
        }
        __syncthreads();
    }
    const uint64_t prefix = prefix_s, mask = mask_s;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = row[i];
        if (v != v) continue;
        const uint64_t u = ((uint64_t)tf_ds_head_key_hi(v) << 32) | (uint64_t)(0xFFFFFFFFu - (unsigned int)i);
        if ((u & mask) >= prefix) {
            const int at = atomicAdd(&count_s, 1);
            if (at < k) {
                cand[at].v = v;
                cand[at].id = (uint32_t)i;
            }
        }
    }
    __syncthreads();
    const int got = count_s;
    for (int j = got + tid; j < k; j += blockDim.x) {          // (a half with fewer non-NaN values than `want`)
        cand[j].v = ninf;
        cand[j].id = 0xFFFFFFFFu;
    }
}


__device__ __forceinline__ float2 bf2(unsigned int u) { return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)); }
#define RGEMV_ROWS_WARPS 4
#define RGEMV_ROWS_THREADS (RGEMV_ROWS_WARPS * 32)

template <typename OUT_T, int RB, bool VEC16>
__global__ __launch_bounds__(RGEMV_ROWS_THREADS)
void routing_gemv_rows_kernel
(
    const uint16_t* __restrict__ x,         // (R, k)
    const half* __restrict__ gate_t,    // (E, k)
    OUT_T* __restrict__ scores,         // (R, E)
    const int k,
    const int E,
    const int R_arg
)
{
    const int row_e = blockIdx.x;
    if (row_e >= E) return;
    const int r0 = blockIdx.y * RB;
    const int R = (RB == 1) ? 1 : min(RB, R_arg - r0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float sum[RB];
    #pragma unroll
    for (int r = 0; r < RB; ++r) sum[r] = 0.0f;

    if constexpr (VEC16)
    {
        const int k8 = k >> 3;
        const uint4* x8 = (const uint4*) (x + (size_t) r0 * k);
        const uint4* w8 = (const uint4*) (gate_t + (size_t) row_e * k);
        for (int j = tid; j < k8; j += RGEMV_ROWS_THREADS)
        {
            uint4 wv = w8[j];
            const half2* wh = (const half2*) &wv;
            float2 wf0 = __half22float2(wh[0]);
            float2 wf1 = __half22float2(wh[1]);
            float2 wf2 = __half22float2(wh[2]);
            float2 wf3 = __half22float2(wh[3]);
            #pragma unroll
            for (int r = 0; r < RB; ++r)
            {
                if (RB == 1 || r < R)
                {
                    uint4 xv = x8[(size_t) r * k8 + j];
                    const unsigned int* xh = (const unsigned int*) &xv;
                    float2 xf0 = bf2(xh[0]);
                    float2 xf1 = bf2(xh[1]);
                    float2 xf2 = bf2(xh[2]);
                    float2 xf3 = bf2(xh[3]);
                    sum[r] = fmaf(xf0.x, wf0.x, sum[r]);
                    sum[r] = fmaf(xf0.y, wf0.y, sum[r]);
                    sum[r] = fmaf(xf1.x, wf1.x, sum[r]);
                    sum[r] = fmaf(xf1.y, wf1.y, sum[r]);
                    sum[r] = fmaf(xf2.x, wf2.x, sum[r]);
                    sum[r] = fmaf(xf2.y, wf2.y, sum[r]);
                    sum[r] = fmaf(xf3.x, wf3.x, sum[r]);
                    sum[r] = fmaf(xf3.y, wf3.y, sum[r]);
                }
            }
        }
    }
    else
    {
        const int k2 = k >> 1;
        const half2* x2 = (const half2*) (x + (size_t) r0 * k);
        const half2* w2 = (const half2*) (gate_t + (size_t) row_e * k);
        for (int j = tid; j < k2; j += RGEMV_ROWS_THREADS)
        {
            float2 wf = __half22float2(w2[j]);
            #pragma unroll
            for (int r = 0; r < RB; ++r)
            {
                if (RB == 1 || r < R)
                {
                    float2 xf = bf2(((const unsigned int*) x2)[(size_t) r * k2 + j]);
                    sum[r] = fmaf(xf.x, wf.x, sum[r]);
                    sum[r] = fmaf(xf.y, wf.y, sum[r]);
                }
            }
        }
    }

    __shared__ float sh_sum[RGEMV_ROWS_WARPS][RB];
    #pragma unroll
    for (int r = 0; r < RB; ++r)
    {
        if (RB == 1 || r < R)
        {
            float s = sum[r];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, offset);
            if (lane == 0) sh_sum[warp][r] = s;
        }
    }
    __syncthreads();

    if (tid < R)
    {
        const int r = tid;
        float s = sh_sum[0][r];
        #pragma unroll
        for (int w = 1; w < RGEMV_ROWS_WARPS; ++w)
            s += sh_sum[w][r];
        const size_t idx = (size_t) (r0 + r) * E + row_e;
        if constexpr (std::is_same_v<OUT_T, float>) scores[idx] = s;
        else                                        scores[idx] = __float2half_rn(s);
    }
}

template __global__ void routing_gemv_rows_kernel<float, 1, true>(const uint16_t*, const half*, float*, int, int, int);
template __global__ void routing_gemv_rows_kernel<float, 4, true>(const uint16_t*, const half*, float*, int, int, int);
