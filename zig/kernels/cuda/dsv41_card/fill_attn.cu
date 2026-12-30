/* A prompt part's attention, its compressor's pairs and its window ring on the card (fill.h says what each kernel takes).
 * fill_attn: the arithmetic of zig/kernels/hip/dsv41/aux_attn.hip's one-split form, in its order: keys in blocks of 16 (the 128
 * window keys, then the picks), a running maximum and softmax, the sum so far scaled by exp(m_old - m) before the block's P V is
 * added, the sink last. Decode's two launches (attn.cu) take 32 keys a block and 90 KB of scratch a row; this one takes none. */
#include "attn.cuh"
#include "fill.h"

/* Tests only, builds broken on purpose: 7 the sum so far not rescaled at block 9, 8 floor ignored, 9 the pair's first row taken
 * twice, 10 the ring's last row left out */
#ifndef TF_DS_CARD_FILL_BREAK
#define TF_DS_CARD_FILL_BREAK 0
#endif

using namespace tf_attn;

namespace {
constexpr int WIN = TF_DS_CARD_FILL_WINDOW, CH = 16;   // window keys; keys a block
constexpr int KS = 16384, SS = 16384, OP = 1040;       // bytes of a block's keys, of its partial scores; an output row's pitch
constexpr uint32_t ALL = 0xffffffffu;

// The 16 keys (or a head group's 16 x 16 values) as 8 x 8 matrices of 128 contiguous bytes: no two lanes of an ldmatrix share a
// bank. Row row8 of matrix m of tile t
TF_FN int mat(int t, int m, int row8) { return (t * 4 + m) * 128 + row8 * 16; }

struct Keys { uint4 v[4]; uint32_t scl; bool ok; };   // a thread's sixteenth of one key: bf16 values, or v[0] = 16 code bytes
}  // namespace

extern "C" __global__ __launch_bounds__(TF_DS_CARD_FILL_BLOCK) void tf_ds_card_fill_attn(const __grid_constant__ tf_ds_card_fill_attn_args a) {
    __shared__ __align__(16) unsigned char sm[32 * OP];     // keys, then partial scores; the queries before, the output after
    __shared__ __align__(16) unsigned char pc[1024];        // P, bf16 [32 heads][16 keys] as matrices
    __shared__ float al_s[32];
    __shared__ int ok_s[CH];
    static_assert(KS + SS <= 32 * OP, "shared");
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, r = blockIdx.x, h0 = blockIdx.y * 32;
    const int g = lane >> 2, q = lane & 3, mr = lane & 7, mm = lane >> 3;
    const int part = w >> 1, odd = w & 1;                   // this warp's 64 values: 128 part + 16 (odd + 2 e) + ..
    const int key = tid >> 4, col = tid & 15;               // staging: a key and a sixteenth of it
    const int h = tid >> 3, k2 = 2 * (tid & 7);             // softmax: a head and two of the block's keys
    const int64_t pos = a.start + r, floor = TF_DS_CARD_FILL_BREAK == 8 ? 0 : max(a.floor, (int64_t)0);
    const int blocks = WIN / CH + (a.n_idx + CH - 1) / CH;
    const int64_t* ix = gp<const int64_t>(a.idx) + (int64_t)r * a.n_idx;
    const auto pick = [&](int b) {   // key `key` of block b, a pick's row or -1
        const int t = (b - WIN / CH) * CH + key;
        return t >= 0 && t < a.n_idx ? ix[t] : (int64_t)-1;
    };
    const auto fetch = [&](int b, int64_t id) {
        Keys k;
        k.scl = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) k.v[i] = make_uint4(0, 0, 0, 0);
        if (b < WIN / CH) {
            const int64_t p = pos - (WIN - 1 - (b * CH + key));
            k.ok = p >= floor;
            if (k.ok) {
                const uint4* src = p >= a.start ? gp<const uint4>(a.win) + (p - a.start) * 64 : gp<const uint4>(a.ring) + (int64_t)((uint32_t)p % (uint32_t)a.ring_size) * 64;
#pragma unroll
                for (int i = 0; i < 4; ++i) k.v[i] = src[16 * i + col];
            }
        } else {
            k.ok = id >= 0;
            if (k.ok) {
                k.v[0] = gp<const uint4>(a.codes)[id * 16 + col];
                const uint8_t* s = gp<const uint8_t>(a.scales) + id * 32 + col;
                k.scl = (uint32_t)s[0] | ((uint32_t)s[16] << 8);
            }
        }
        return k;
    };
    // piece c (8 values) of this thread's key into its matrix: keys 0-7 / 8-15 by values 0-7 / 8-15 of 16
    const auto put = [&](int c, uint4 v) { *reinterpret_cast<uint4*>(sm + mat(c >> 1, (key >> 3) * 2 + (c & 1), key & 7)) = v; };
    const auto stage = [&](int b, const Keys& k) {
        if (col == 0) ok_s[key] = k.ok;
        if (b < WIN / CH) {
#pragma unroll
            for (int i = 0; i < 4; ++i) put(16 * i + col, k.v[i]);
            return;
        }
        const half2 slo = as_half2(e4m3_f16(k.scl & 0xFF) * 0x10001u), shi = as_half2(e4m3_f16(k.scl >> 8) * 0x10001u);
        const uint32_t cw[4] = {k.v[0].x, k.v[0].y, k.v[0].z, k.v[0].w};
        uint32_t lo[8], hi[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            fp4_pairs(cw[i], slo, shi, lo[2 * i], hi[2 * i]);
            fp4_pairs(cw[i] >> 16, slo, shi, lo[2 * i + 1], hi[2 * i + 1]);
        }
        put(2 * col, make_uint4(lo[0], lo[1], lo[2], lo[3]));
        put(2 * col + 1, make_uint4(lo[4], lo[5], lo[6], lo[7]));
        put(2 * col + 32, make_uint4(hi[0], hi[1], hi[2], hi[3]));
        put(2 * col + 33, make_uint4(hi[4], hi[5], hi[6], hi[7]));
    };

    // the queries through shared memory into A fragments: heads 0-15 and 16-31 by this warp's four sixteens of values
    uint32_t qf[2][4][4];
    {
        const uint4* qg = gp<const uint4>(a.q) + ((int64_t)r * a.heads + h0) * 64;
        uint4 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = qg[i * 256 + tid];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int item = i * 256 + tid, hh = item >> 6, c = item & 63;
            *reinterpret_cast<uint4*>(sm + ((hh >> 4) * 32 + (c >> 1)) * 512 + (c & 1) * 256 + ((hh >> 3) & 1) * 128 + (hh & 7) * 16) = v[i];
        }
    }
    int64_t next_id = pick(1);
    Keys cur = fetch(0, -1);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) ldm(qf[i][e], sm + mat(i * 32 + part * 8 + odd + 2 * e, mm, mr));
    __syncthreads();

    float acc[4][2][2][4] = {};   // [sixteen of values][its half][16 heads]
    float m = -1e30f, l = 0.f;    // this thread's head's
#pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        stage(b, cur);
        if (b + 1 < blocks) {     // the next block's keys and the ids after it are on their way while this one is multiplied
            const int64_t id = next_id;
            next_id = pick(b + 2);
            cur = fetch(b + 1, id);
        }
        __syncthreads();
        {
            float s[2][2][4] = {};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint32_t kf[4];
                ldm(kf, sm + mat(part * 8 + odd + 2 * e, mm, mr));
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    mma(s[i][0], qf[i][e], kf);
                    mma(s[i][1], qf[i][e], kf + 2);
                }
            }
            float2* sp = reinterpret_cast<float2*>(sm + KS) + w * 256;   // [warp][32 heads][8 key pairs]
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    sp[(i * 16 + g) * 8 + 4 * k + q] = make_float2(s[i][k][0], s[i][k][1]);
                    sp[(i * 16 + g + 8) * 8 + 4 * k + q] = make_float2(s[i][k][2], s[i][k][3]);
                }
        }
        __syncthreads();
        {
            const float2* sp = reinterpret_cast<const float2*>(sm + KS) + tid;   // (head h, pair tid & 7)
            float2 t[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 x = sp[2 * k * 256], y = sp[(2 * k + 1) * 256];
                t[k] = make_float2(x.x + y.x, x.y + y.y);
            }
            float s0 = (((t[0].x + t[1].x) + t[2].x) + t[3].x) * a.scale, s1 = (((t[0].y + t[1].y) + t[2].y) + t[3].y) * a.scale;
            if (!ok_s[k2]) s0 = -__int_as_float(0x7f800000);
            if (!ok_s[k2 + 1]) s1 = -__int_as_float(0x7f800000);
            const float m_old = m;
            m = fmaxf(fmaxf(m, s0), s1);
#pragma unroll
            for (int x = 1; x < 8; x <<= 1) m = fmaxf(m, __shfl_xor_sync(ALL, m, x));
            const float p0 = expf(s0 - m), p1 = expf(s1 - m), alpha = expf(m_old - m);
            float sum = p0 + p1;
#pragma unroll
            for (int x = 1; x < 8; x <<= 1) sum += __shfl_xor_sync(ALL, sum, x);
            l = l * alpha + sum;
            *reinterpret_cast<uint32_t*>(pc + mat(h >> 4, (k2 >> 3) * 2 + ((h >> 3) & 1), h & 7) + (k2 & 7) * 2) = pack_bf16(p0, p1);
            if (k2 == 0) al_s[h] = TF_DS_CARD_FILL_BREAK == 7 && b == 9 ? 1.f : alpha;
        }
        __syncthreads();
        uint32_t pf[2][4];
        float al[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            ldm(pf[i], pc + mat(i, mm, mr));
            al[i][0] = al_s[i * 16 + g];
            al[i][1] = al_s[i * 16 + g + 8];
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            uint32_t vf[4];   // the same keys transposed: matrices (keys 0-7, values 0-7), (8-15, 0-7), (0-7, 8-15), (8-15, 8-15)
            ldm_t(vf, sm + mat(part * 8 + odd + 2 * e, (mm & 1) * 2 + (mm >> 1), mr));
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float(&c)[4] = acc[e][n][i];
                    c[0] *= al[i][0]; c[1] *= al[i][0]; c[2] *= al[i][1]; c[3] *= al[i][1];
                    mma(c, pf[i], vf + 2 * n);
                }
        }
        __syncthreads();
    }

    // the sink, and the rows through shared memory: from 64 values of 32 heads a warp to 128 values of 16 (head, quarter)s
    if (k2 == 0) al_s[h] = l + expf(gp<const float>(a.sink)[h0 + h] - m);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float d0 = al_s[i * 16 + g], d1 = al_s[i * 16 + g + 8];
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int at = (part * 128 + (odd + 2 * e) * 16 + n * 8 + 2 * q) * 2;
                const float(&c)[4] = acc[e][n][i];
                *reinterpret_cast<uint32_t*>(sm + (i * 16 + g) * OP + at) = pack_bf16(__fdiv_rn(c[0], d0), __fdiv_rn(c[1], d0));
                *reinterpret_cast<uint32_t*>(sm + (i * 16 + g + 8) * OP + at) = pack_bf16(__fdiv_rn(c[2], d1), __fdiv_rn(c[3], d1));
            }
    }
    __syncthreads();
    float2 cs = make_float2(1.f, 1.f), sn = make_float2(0.f, 0.f);
    if (lane >= 16) {
        cs = gp<const float2>(a.cos)[pos * 16 + lane - 16];
        sn = gp<const float2>(a.sin)[pos * 16 + lane - 16];
    }
#pragma unroll 1
    for (int i = w; i < 128; i += 8) {
        const int hh = i >> 2, pt = i & 3, head = h0 + hh, at = pt * 32 + lane;
        const uint2 u = reinterpret_cast<const uint2*>(sm + hh * OP)[at];
        float y[4] = {lo_bf16(u.x), hi_bf16(u.x), lo_bf16(u.y), hi_bf16(u.y)};
        if (pt == 3 && lane >= 16) {   // aux_rope.hip's inverse: re = fma(e, c, o s), im = fma(o, c, -(e s))
            const float re0 = fmaf(y[0], cs.x, y[1] * sn.x), im0 = fmaf(y[1], cs.x, -(y[0] * sn.x));
            const float re1 = fmaf(y[2], cs.y, y[3] * sn.y), im1 = fmaf(y[3], cs.y, -(y[2] * sn.y));
            y[0] = bf16_rn(re0); y[1] = bf16_rn(im0); y[2] = bf16_rn(re1); y[3] = bf16_rn(im1);
        }
        if (a.out) gp<uint2>(a.out)[((int64_t)r * a.heads + head) * 128 + at] = make_uint2(pack_bf16(y[0], y[1]), pack_bf16(y[2], y[3]));
        const uint2 z = gp<const uint2>(a.suh)[(int64_t)head * 128 + at];
        const float su[4] = {lo_f16(z.x), hi_f16(z.x), lo_f16(z.y), hi_f16(z.y)};
        rot128(y, su, lane);
        gp<uint2>(a.xh)[(((int64_t)(head / 8) * a.rows + r) * 8 + head % 8) * 128 + at] = make_uint2(pack_f16(y[0], y[1]), pack_f16(y[2], y[3]));
    }
}

/* Two pairs of rows a block: tf_ds_compress2_kernel's operations (dsv41_torch.cu, aux.hip); the last raw_rows rows stored */
extern "C" __global__ __launch_bounds__(TF_DS_CARD_FILL_BLOCK) void tf_ds_card_fill_compress(const __grid_constant__ tf_ds_card_fill_compress_args a) {
    const int pair = blockIdx.x * 2 + (threadIdx.x >> 7), at = threadIdx.x & 127;
    if (2 * pair >= a.rows) return;
    float4 k[2], s[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int row = 2 * pair + e;
        k[e] = gp<const float4>(a.kv)[(int64_t)row * 128 + at];
        s[e] = gp<const float4>(a.gate)[(int64_t)row * 128 + at];
        if (row >= a.rows - a.raw_rows) {
            const int64_t slot = (a.start + row) % a.raw_rows;
            gp<float4>(a.raw_kv)[slot * 128 + at] = k[e];
            gp<float4>(a.raw_gate)[slot * 128 + at] = s[e];
        }
    }
    if (TF_DS_CARD_FILL_BREAK == 9) k[1] = k[0];
    const float kk[2][4] = {{k[0].x, k[0].y, k[0].z, k[0].w}, {k[1].x, k[1].y, k[1].z, k[1].w}};
    const float ss[2][4] = {{s[0].x, s[0].y, s[0].z, s[0].w}, {s[1].x, s[1].y, s[1].z, s[1].w}};
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float m = fmaxf(ss[0][j], ss[1][j]), e0 = expf(ss[0][j] - m), e1 = expf(ss[1][j] - m), sum = e0 + e1;
        x[j] = kk[0][j] * __fdiv_rn(e0, sum) + kk[1][j] * __fdiv_rn(e1, sum);
    }
    gp<uint2>(a.lat)[(int64_t)pair * 128 + at] = make_uint2(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]));
}

/* The part's last ring_size window rows into the slot's ring, four rows a block */
extern "C" __global__ __launch_bounds__(TF_DS_CARD_FILL_BLOCK) void tf_ds_card_fill_ring(const __grid_constant__ tf_ds_card_fill_ring_args a) {
    const int n = min(a.rows, a.ring_size), i = blockIdx.x * 4 + (threadIdx.x >> 6), at = threadIdx.x & 63, row = a.rows - n + i;
    if (i >= n - (TF_DS_CARD_FILL_BREAK == 10 ? 1 : 0)) return;
    gp<uint4>(a.ring)[(a.start + row) % a.ring_size * 64 + at] = gp<const uint4>(a.win)[(int64_t)row * 64 + at];
}
