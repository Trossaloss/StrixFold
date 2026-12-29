// DeepSeek-V4.1 on one NVIDIA card (sm_86 and up): a decode round's attention apart from its linears and its index.
// Arguments, layouts and launch shapes: attn.h. Built like dsv41_torch.cu (--fmad=false --ftz=false; fused ops written out).
// A row's bits depend on that row's inputs alone: a block reads one row, and the key splits do not depend on the rows.
#include "attn.cuh"

using namespace tf_attn;

// The sparse attention's split partials. A block (row r, 32 heads, split) takes the key chunks split, split + splits, ...
// of 16 keys: chunks 0 .. 7 the window (positions pos - 127 .. pos), then the picks 16 at a time. Per chunk: S = Q K^T on
// the tensor cores (each of four warps a quarter of the 512 values, two groups of 16 heads), an online softmax a head,
// P (bf16) V with V = K. It is aux_attn.hip's plan (and _sparse_attn_part's arithmetic) with every chunk's global loads
// issued before the loop and the keys transposed by ldmatrix.
// Partials (scratch, for tf_ds_card_attn_merge): pm, pl [rows * heads][splits]; po [rows * heads / 16][splits][64] rows of
// 32 lanes x 4 floats: see the store at the end.
#define TF_MAX_CHUNKS 5
extern "C" __global__ __launch_bounds__(256) void tf_ds_card_attn_part(tf_ds_card_attn_args a) {
    constexpr int CH = 16, WC = 8;
    __shared__ __align__(16) uint32_t kc[2][CH][256];  // two chunks of keys, bf16 pairs
    __shared__ __align__(16) float sp[4][32][CH];
    __shared__ __align__(16) uint32_t pc[32][CH / 2];
    __shared__ float m_s[32], l_s[32], al_s[32];
    __shared__ int ok_s[2][CH];

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, r = blockIdx.x, split = blockIdx.z, splits = gridDim.z;
    const int hg = w >> 2, quarter = w & 3;           // heads 16 hg .., values 128 quarter ..
    const int g = lane >> 2, q = lane & 3;            // mma fragment coordinates
    const int mr = lane & 7, mm = lane >> 3;          // ldmatrix: row and matrix
    const int key = tid >> 4, col = tid & 15;         // staging: a key and a sixteenth of its bytes
    const int n_idx = (a.flags & 2) ? a.n_idx : 0;
    const int chunks = WC + (n_idx + CH - 1) / CH;
    const bool based = a.flags & 16;
    const int64_t p = gp<const int64_t>(a.pos)[r];

    // every global load of the block, before anything waits
    const uint4* qg = gp<const uint4>(a.q) + ((int64_t)r * a.heads + blockIdx.y * 32) * 64;  // 1 KB a head
    uint4 qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qg[i * 256 + tid];
    uint4 win[4];
    bool win_ok = false;
    if (split < WC) {
        const int64_t wp = p - (WC * CH - 1) + split * CH + key;
        win_ok = wp >= 0;
        if (win_ok) {
            const int64_t row = wp % a.ring_size + (based ? gp<const int64_t>(a.rbase)[r] : 0);
            const uint4* src = gp<const uint4>(a.wsrc) + row * 64 + col;
#pragma unroll
            for (int i = 0; i < 4; ++i) win[i] = src[16 * i];
        }
    }
    // the split's pick chunks: first pick chunk c0, then every `splits`
    const int c0 = split < WC ? split + ((WC - split + splits - 1) / splits) * splits : split;
    uint4 code[TF_MAX_CHUNKS];
    uint32_t scl[TF_MAX_CHUNKS];  // scale bytes: low half | high half << 8 | valid << 16
    {
        const int64_t cb = based && n_idx ? gp<const int64_t>(a.cbase)[r] : 0;
        const int64_t* ix = gp<const int64_t>(a.idx) + (int64_t)r * a.n_idx;
        int64_t row[TF_MAX_CHUNKS];
#pragma unroll
        for (int i = 0; i < TF_MAX_CHUNKS; ++i) {
            const int t = (c0 + i * splits - WC) * CH + key;
            row[i] = t < n_idx ? ix[t] : -1;
        }
#pragma unroll
        for (int i = 0; i < TF_MAX_CHUNKS; ++i) {
            scl[i] = 0;
            code[i] = make_uint4(0, 0, 0, 0);
            if (row[i] >= 0) {
                const int64_t at = row[i] + cb;
                code[i] = gp<const uint4>(a.comp)[at * 16 + col];
                const uint8_t* s = gp<const uint8_t>(a.csc) + at * 32 + col;
                scl[i] = (uint32_t)s[0] | ((uint32_t)s[16] << 8) | 0x10000u;
            }
        }
    }

    // the heads' queries through shared memory into A fragments: each warp its 16 heads x 128 values
    uint32_t qf[8][4];
    {
        uint4* dst = reinterpret_cast<uint4*>(kc);
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i * 256 + tid] = qv[i];
        if (tid < 32) {
            m_s[tid] = -1e30f;
            l_s[tid] = 0.f;
        }
        __syncthreads();
        const uint32_t* src = reinterpret_cast<const uint32_t*>(kc) + (hg * 16 + mr + 8 * (mm & 1)) * 256 + quarter * 64 + 4 * (mm >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) ldm(qf[k], src + 8 * k);
        __syncthreads();
    }
    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;

    auto stage_win = [&](int buf) {
        uint4* dst = reinterpret_cast<uint4*>(kc[buf][key]) + col;
        if (col == 0) ok_s[buf][key] = win_ok;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[16 * i] = win_ok ? win[i] : make_uint4(0, 0, 0, 0);
    };
    auto stage_picks = [&](int buf, uint4 c, uint32_t s) {
        uint4* dst = reinterpret_cast<uint4*>(kc[buf][key]) + 2 * col;
        if (col == 0) ok_s[buf][key] = s >> 16;
        const half2 slo = as_half2(e4m3_f16(s & 0xFF) * 0x10001u), shi = as_half2(e4m3_f16((s >> 8) & 0xFF) * 0x10001u);
        const uint32_t cw[4] = {c.x, c.y, c.z, c.w};
        uint32_t lo[8], hi[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            fp4_pairs(cw[i], slo, shi, lo[2 * i], hi[2 * i]);
            fp4_pairs(cw[i] >> 16, slo, shi, lo[2 * i + 1], hi[2 * i + 1]);
        }
        dst[0] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        dst[1] = make_uint4(lo[4], lo[5], lo[6], lo[7]);
        dst[32] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
        dst[33] = make_uint4(hi[4], hi[5], hi[6], hi[7]);
    };

    auto next_picks = [&](int buf) {  // the first pick chunk not staged yet (shifted registers: no indexed array)
        stage_picks(buf, code[0], scl[0]);
#pragma unroll
        for (int i = 0; i + 1 < TF_MAX_CHUNKS; ++i) {
            code[i] = code[i + 1];
            scl[i] = scl[i + 1];
        }
    };
    int it = 0;
    if (split < WC) stage_win(0);
    else next_picks(0);
    __syncthreads();
    // (window chunks come first, and at splits >= 8 a block has one at most)
    for (int c = split; c < chunks; c += splits, ++it) {
        const int buf = it & 1;
        {  // S = Q K^T, a quarter of the values a warp
            float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            const uint32_t* kp = &kc[buf][mr + 8 * (mm >> 1)][quarter * 64 + 4 * (mm & 1)];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t b[4];
                ldm(b, kp + 8 * k);
                mma(s[0], qf[k], b);
                mma(s[1], qf[k], b + 2);
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                *reinterpret_cast<float2*>(&sp[quarter][hg * 16 + g][8 * n + 2 * q]) = make_float2(s[n][0], s[n][1]);
                *reinterpret_cast<float2*>(&sp[quarter][hg * 16 + g + 8][8 * n + 2 * q]) = make_float2(s[n][2], s[n][3]);
            }
        }
        __syncthreads();
        {  // the online softmax: eight lanes a head
            const int h = tid >> 3, e = tid & 7;
            float2 v = make_float2(0.f, 0.f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 t = *reinterpret_cast<const float2*>(&sp[k][h][2 * e]);
                v.x = __fadd_rn(v.x, t.x);
                v.y = __fadd_rn(v.y, t.y);
            }
            const float ninf = -__int_as_float(0x7f800000);
            v.x = ok_s[buf][2 * e] ? __fmul_rn(v.x, a.scale) : ninf;
            v.y = ok_s[buf][2 * e + 1] ? __fmul_rn(v.y, a.scale) : ninf;
            const float m_old = m_s[h];
            float m = fmaxf(m_old, fmaxf(v.x, v.y));
#pragma unroll
            for (int x = 1; x < 8; x <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, x));
            const float p0 = expf(__fsub_rn(v.x, m)), p1 = expf(__fsub_rn(v.y, m));
            float sum = __fadd_rn(p0, p1);
#pragma unroll
            for (int x = 1; x < 8; x <<= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, x));
            pc[h][e] = pack_bf16(p0, p1);
            if (e == 0) {
                const float al = expf(__fsub_rn(m_old, m));
                l_s[h] = __fmaf_rn(l_s[h], al, sum);
                m_s[h] = m;
                al_s[h] = al;
            }
            // the next chunk into the other buffer (this one's keys are the values below)
            if (c + splits < chunks) next_picks(buf ^ 1);
        }
        __syncthreads();
        {  // acc = acc alpha + P V, a quarter of the values a warp
            uint32_t pf[4];
            ldm(pf, &pc[hg * 16 + mr + 8 * (mm & 1)][4 * (mm >> 1)]);
            if (it > 0) {
                const float a0 = al_s[hg * 16 + g], a1 = al_s[hg * 16 + g + 8];
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    acc[j][0] = __fmul_rn(acc[j][0], a0);
                    acc[j][1] = __fmul_rn(acc[j][1], a0);
                    acc[j][2] = __fmul_rn(acc[j][2], a1);
                    acc[j][3] = __fmul_rn(acc[j][3], a1);
                }
            }
            const uint32_t* vp = &kc[buf][mr + 8 * (mm & 1)][quarter * 64 + 4 * (mm >> 1)];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t b[4];
                ldm_t(b, vp + 8 * j);
                mma(acc[2 * j], pf, b);
                mma(acc[2 * j + 1], pf, b + 2);
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        const int64_t at = ((int64_t)r * a.heads + blockIdx.y * 32 + tid) * splits + split;
        gp<float>(a.pm)[at] = m_s[tid];
        gp<float>(a.pl)[at] = l_s[tid];
    }
    // row 2 (8 quarter + j) + hi of the 16 heads' split: lane 4 g + q holds head g + 8 hi, values 16 (8 quarter + j) +
    // 2 q + {0, 1, 8, 9}
    float4* po = gp<float4>(a.po) + ((((int64_t)r * a.heads / 16 + blockIdx.y * 2 + hg) * splits + split) * 64 + quarter * 16) * 32 + lane;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        po[(2 * j) * 32] = make_float4(acc[2 * j][0], acc[2 * j][1], acc[2 * j + 1][0], acc[2 * j + 1][1]);
        po[(2 * j + 1) * 32] = make_float4(acc[2 * j][2], acc[2 * j][3], acc[2 * j + 1][2], acc[2 * j + 1][3]);
    }
}

// The partials of (row, head) merged with the sink into the head's bf16 row; with flags 1 the inverse RoPE of its last 64
// values and wo_a's input rotation (_sparse_attn_merge_rot2's steps). A warp a 128 values.
extern "C" __global__ __launch_bounds__(128) void tf_ds_card_attn_merge(tf_ds_card_attn_merge_args a) {
    const int tid = threadIdx.x, lane = tid & 31, r = blockIdx.x, h = blockIdx.y, S = a.splits;
    const int jj = tid >> 2, q = tid & 3;  // values 16 jj + 2 q + {0, 1, 8, 9}
    const int v0 = 16 * jj + 2 * q;
    const int64_t hh = (int64_t)r * a.heads + h;
    const float* pm = gp<const float>(a.pm) + hh * S;
    const float* pl = gp<const float>(a.pl) + hh * S;
    const float4* po = gp<const float4>(a.po) + (((int64_t)r * a.heads / 16 + h / 16) * S * 64 + 2 * jj + ((h >> 3) & 1)) * 32 + 4 * (h & 7) + q;
    float4 v[TF_DS_CARD_ATTN_MAX_SPLITS];
    float ms[TF_DS_CARD_ATTN_MAX_SPLITS], ls[TF_DS_CARD_ATTN_MAX_SPLITS];
    const bool rot = a.flags & 1;
    const int64_t p = rot ? gp<const int64_t>(a.pos)[r] : 0;
#pragma unroll
    for (int s = 0; s < TF_DS_CARD_ATTN_MAX_SPLITS; ++s)
        if (s < S) {
            v[s] = po[(int64_t)s * 64 * 32];
            ms[s] = pm[s];
            ls[s] = pl[s];
        }
    const float sink = gp<const float>(a.sink)[h];
    uint32_t su[2];
    float cs = 1.f, sn = 0.f, cs1 = 1.f, sn1 = 0.f;
    const bool roped = rot && v0 >= 448;
    if (rot) {
        const uint32_t* sp = gp<const uint32_t>(a.suh) + (int64_t)h * 256 + v0 / 2;
        su[0] = sp[0];
        su[1] = sp[4];
        if (roped) {
            const float* c = gp<const float>(a.cos) + p * 32 + (v0 - 448) / 2;
            const float* s = gp<const float>(a.sin) + p * 32 + (v0 - 448) / 2;
            cs = c[0];
            cs1 = c[4];
            sn = -s[0];
            sn1 = -s[4];
        }
    }
    float m = -1e30f, l = 0.f, y[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < TF_DS_CARD_ATTN_MAX_SPLITS; ++s)
        if (s < S) m = fmaxf(m, ms[s]);
#pragma unroll
    for (int s = 0; s < TF_DS_CARD_ATTN_MAX_SPLITS; ++s)
        if (s < S) {
            const float al = expf(__fsub_rn(ms[s], m));
            l = __fmaf_rn(ls[s], al, l);
            y[0] = __fmaf_rn(v[s].x, al, y[0]);
            y[1] = __fmaf_rn(v[s].y, al, y[1]);
            y[2] = __fmaf_rn(v[s].z, al, y[2]);
            y[3] = __fmaf_rn(v[s].w, al, y[3]);
        }
    l = __fadd_rn(l, expf(__fsub_rn(sink, m)));
#pragma unroll
    for (int j = 0; j < 4; ++j) y[j] = bf16_rn(__fdiv_rn(y[j], l));
    if (roped) {
        rope_pair(y[0], y[1], cs, sn);
        rope_pair(y[2], y[3], cs1, sn1);
    }
    uint32_t* out = gp<uint32_t>(a.out) + hh * 256 + v0 / 2;
    out[0] = pack_bf16(y[0], y[1]);
    out[4] = pack_bf16(y[2], y[3]);
    if (!rot) return;
    const float s4[4] = {lo_f16(su[0]), hi_f16(su[0]), lo_f16(su[1]), hi_f16(su[1])};
    rot128_split(y, s4, lane);
    uint32_t* xh = gp<uint32_t>(a.xh) + (((int64_t)(h / a.gh) * a.rows + r) * a.gh + h % a.gh) * 256 + v0 / 2;
    xh[0] = pack_f16(y[0], y[1]);
    xh[4] = pack_f16(y[2], y[3]);
}

// Four consecutive bf16 / fp16 values
TF_FN void load4_bf16(const uint2* p, float (&v)[4]) {
    const uint2 u = *p;
    v[0] = lo_bf16(u.x); v[1] = hi_bf16(u.x); v[2] = lo_bf16(u.y); v[3] = hi_bf16(u.y);
}
TF_FN uint2 pack4_bf16(const float (&v)[4]) { return make_uint2(pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3])); }

// RMSNorm over a block of W warps, four values a lane: y = bf16(w (x r)), r = 1 / sqrt(sum(x^2) / D + eps)
template <int W> TF_FN void rmsnorm4(float (&x)[4], const float (&w)[4], float eps, float* sh) {
    float s = __fmul_rn(x[0], x[0]);
#pragma unroll
    for (int j = 1; j < 4; ++j) s = __fmaf_rn(x[j], x[j], s);
    s = block_sum<W>(s, sh);
    const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s, (float)(W * 128)), eps)));
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = bf16_rn(__fmul_rn(w[j], __fmul_rn(x[j], r)));
}
// The last 64 of D values roped (block of D / 4 threads, four values a lane)
template <int D> TF_FN void rope4(float (&x)[4], const float* cos, const float* sin, int64_t p) {
    const int at = threadIdx.x * 4 - (D - 64);
    if (at < 0) return;
    const float2 c = *reinterpret_cast<const float2*>(cos + p * 32 + at / 2), s = *reinterpret_cast<const float2*>(sin + p * 32 + at / 2);
    rope_pair(x[0], x[1], c.x, s.x);
    rope_pair(x[2], x[3], c.y, s.y);
}

// _q_kv_norm in one launch: block (r, 0) q's norm with both rotations, block (r, 1) the window KV row
extern "C" __global__ __launch_bounds__(320) void tf_ds_card_q_kv_norm(tf_ds_card_q_kv_norm_args a) {
    __shared__ float sh[10];
    const int tid = threadIdx.x, lane = tid & 31, r = blockIdx.x;
    if (blockIdx.y == 0) {
        float x[4], w[4], s0[4], s1[4], v[4];
        load4_bf16(gp<const uint2>(a.x + (uint64_t)r * a.xs * 2) + tid, x);
        load4_bf16(gp<const uint2>(a.w) + tid, w);
        const uint2 u0 = gp<const uint2>(a.s0)[tid], u1 = a.s1 ? gp<const uint2>(a.s1)[tid] : make_uint2(0, 0);
        rmsnorm4<10>(x, w, a.eps, sh);
        if (a.out) gp<uint2>(a.out)[(int64_t)r * 320 + tid] = pack4_bf16(x);
        s0[0] = lo_f16(u0.x); s0[1] = hi_f16(u0.x); s0[2] = lo_f16(u0.y); s0[3] = hi_f16(u0.y);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = x[j];
        rot128(v, s0, lane);
        gp<uint2>(a.h0)[(int64_t)r * 320 + tid] = make_uint2(pack_f16(v[0], v[1]), pack_f16(v[2], v[3]));
        if (a.s1) {
            s1[0] = lo_f16(u1.x); s1[1] = hi_f16(u1.x); s1[2] = lo_f16(u1.y); s1[3] = hi_f16(u1.y);
            rot128(x, s1, lane);
            gp<uint2>(a.h1)[(int64_t)r * 320 + tid] = make_uint2(pack_f16(x[0], x[1]), pack_f16(x[2], x[3]));
        }
        return;
    }
    const bool on = tid < 128;
    float x[4] = {0.f, 0.f, 0.f, 0.f}, w[4] = {0.f, 0.f, 0.f, 0.f};
    if (on) {
        load4_bf16(gp<const uint2>(a.y) + (int64_t)r * 128 + tid, x);
        load4_bf16(gp<const uint2>(a.wk) + tid, w);
    }
    {
        float s = __fmul_rn(x[0], x[0]);
#pragma unroll
        for (int j = 1; j < 4; ++j) s = __fmaf_rn(x[j], x[j], s);
        s = block_sum<4>(s, sh);
        const float k = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s, 512.f), a.eps)));
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = bf16_rn(__fmul_rn(w[j], __fmul_rn(x[j], k)));
    }
    if (!on) return;
    rope4<512>(x, gp<const float>(a.cos), gp<const float>(a.sin), gp<const int64_t>(a.pos)[r]);
    float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float s = __uint_as_float(pow2_ceil_exp(__fdiv_rn(fmaxf(m, 1e-4f), 448.0f)) << 23);
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = __fmul_rn(e4m3_rt(fminf(fmaxf(__fdiv_rn(x[j], s), -448.0f), 448.0f)), s);
    const uint2 o = pack4_bf16(x);
    if (a.kout) gp<uint2>(a.kout)[(int64_t)r * 128 + tid] = o;
    const int64_t slot = gp<const int64_t>(a.slots)[r];
    if (slot >= 0) gp<uint2>(a.ring)[slot * 128 + tid] = o;
}

// FP4 store of a row of D values, four a lane: scale blocks of 16 (E4M3) at D 512, of 32 (exponent) at D 128
template <int D> TF_FN void fp4_store(const float (&x)[4], uint8_t* codes, uint8_t* scales, int64_t row, uint32_t* sh) {
    constexpr bool E4 = D == 512;
    constexpr int BL = E4 ? 4 : 8;  // lanes a scale block
    const int tid = threadIdx.x;
    float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 1; o < BL; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    uint32_t sb;
    float s;
    if (E4) {
        sb = e4m3_code(__fdiv_rn(fmaxf(m, 0.01171875f), 6.0f));  // 6 * 2^-9
        s = e4m3_value(sb);
    } else {
        sb = pow2_ceil_exp(__fdiv_rn(fmaxf(m, 0x1.8p-124f), 6.0f));  // 6 * 2^-126
        s = __uint_as_float(sb << 23);
    }
    uint32_t c = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float t = clamp6(__fdiv_rn(x[j], s));
        const uint32_t i = e2m1_index(t);
        c |= (i | ((t < 0.f && i > 0) ? 8u : 0u)) << (8 * j);
    }
    sh[tid] = c;
    if (tid % BL == 0) scales[row * (D / (4 * BL)) + tid / BL] = (uint8_t)sb;
    __syncthreads();
    if (tid < D / 8) reinterpret_cast<uint32_t*>(codes)[row * (D / 8) + tid] = c | (sh[tid + D / 8] << 4);
}

template <int D> TF_FN void kv_store(const tf_ds_card_kv_store_args& a) {
    constexpr int W = D / 128;
    __shared__ float sums[4];
    __shared__ uint32_t sh[D / 4];
    const int tid = threadIdx.x, r = blockIdx.x;
    float x[4], w[4];
    load4_bf16(gp<const uint2>(a.w) + tid, w);
    if (a.flags & 2) {
        // scatter: this row's projections into the raw rings; gather: the group's two rows, from this launch's own inputs
        // where one of its rows holds them (their ring rows are being written), else from the rings; compress2
        const int64_t* rslot = gp<const int64_t>(a.rslot);
        const float4 *kv = gp<const float4>(a.kv), *gt = gp<const float4>(a.gate);
        float4 *rk = gp<float4>(a.raw_kv), *rs = gp<float4>(a.raw_score);
        const int64_t mine = rslot[r];
        const float4 k = kv[(int64_t)r * (D / 4) + tid], g = gt[(int64_t)r * (D / 4) + tid];
        rk[mine * (D / 4) + tid] = k;
        rs[mine * (D / 4) + tid] = g;
        float kk[2][4], ss[2][4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int64_t at = gp<const int64_t>(a.gi)[2 * r + e];
            int from = -1;
            for (int i = 0; i < a.rows; ++i)
                if (rslot[i] == at) from = i;
            const float4 u = from >= 0 ? kv[(int64_t)from * (D / 4) + tid] : rk[at * (D / 4) + tid];
            const float4 v = from >= 0 ? gt[(int64_t)from * (D / 4) + tid] : rs[at * (D / 4) + tid];
            kk[e][0] = u.x; kk[e][1] = u.y; kk[e][2] = u.z; kk[e][3] = u.w;
            ss[e][0] = v.x; ss[e][1] = v.y; ss[e][2] = v.z; ss[e][3] = v.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {  // tf_ds_compress2_kernel's operations (dsv41_torch.cu)
            const float m = fmaxf(ss[0][j], ss[1][j]);
            const float e0 = expf(__fsub_rn(ss[0][j], m)), e1 = expf(__fsub_rn(ss[1][j], m)), sum = __fadd_rn(e0, e1);
            x[j] = bf16_rn(__fadd_rn(__fmul_rn(kk[0][j], __fdiv_rn(e0, sum)), __fmul_rn(kk[1][j], __fdiv_rn(e1, sum))));
        }
    } else {
        load4_bf16(gp<const uint2>(a.kv) + (int64_t)r * (D / 4) + tid, x);
    }
    rmsnorm4<W>(x, w, a.eps, sums);
    if (a.lat) gp<uint2>(a.lat)[(int64_t)r * (D / 4) + tid] = pack4_bf16(x);
    rope4<D>(x, gp<const float>(a.cos), gp<const float>(a.sin), gp<const int64_t>(a.gpos)[r]);
    fp4_store<D>(x, gp<uint8_t>(a.codes), gp<uint8_t>(a.scales), gp<const int64_t>(a.target)[r], sh);
}
extern "C" __global__ __launch_bounds__(128) void tf_ds_card_kv_store(tf_ds_card_kv_store_args a) {
    if (a.d == 512) kv_store<512>(a);
    else kv_store<128>(a);
}

// _rope_heads then _fp4qd_p2 of the indexer's 32 heads: a warp a head, four values a lane
extern "C" __global__ __launch_bounds__(256) void tf_ds_card_rope_qd(tf_ds_card_rope_qd_args a) {
    const int lane = threadIdx.x & 31, r = blockIdx.x, h = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int64_t at = ((int64_t)r * 32 + h) * 32 + lane;
    float x[4];
    load4_bf16(gp<const uint2>(a.x) + at, x);
    if (lane >= 16) {
        const int64_t t = gp<const int64_t>(a.pos)[r] * 16 + (lane - 16);
        const float2 c = gp<const float2>(a.cos)[t], s = gp<const float2>(a.sin)[t];
        rope_pair(x[0], x[1], c.x, s.x);
        rope_pair(x[2], x[3], c.y, s.y);
    }
    float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float s = __uint_as_float(pow2_ceil_exp(__fdiv_rn(fmaxf(m, 0x1.8p-124f), 6.0f)) << 23);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float t = clamp6(__fdiv_rn(x[j], s));
        x[j] = __fmul_rn(copysignf(e2m1_value(e2m1_index(t)), t), s);
    }
    gp<uint2>(a.out)[at] = pack4_bf16(x);
}

// aux_rope.hip's kernel: a thread four pairs of one head
extern "C" __global__ __launch_bounds__(256) void tf_ds_card_rope_heads(tf_ds_card_rope_heads_args a) {
    const int quads = a.rd / 8;
    const int64_t t = (int64_t)blockIdx.x * 256 + threadIdx.x, per_row = (int64_t)a.h * quads;
    if (t >= a.rows * per_row) return;
    const int64_t r = t / per_row;
    const int rem = (int)(t - r * per_row), head = rem / quads, q = rem - head * quads;
    const int64_t p = gp<const int64_t>(a.pos)[r] * (a.rd / 2) + 4 * q;
    const float *cp = gp<const float>(a.cos) + p, *sp = gp<const float>(a.sin) + p;
    uint4* xp = reinterpret_cast<uint4*>(gp<uint16_t>(a.x) + (r * a.h + head) * a.hd + (a.hd - a.rd) + 8 * q);
    const uint4 v = *xp;
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float e = lo_bf16(u[i]), d = hi_bf16(u[i]), c = cp[i], s = (a.flags & 1) ? -sp[i] : sp[i];
        const float re = __fmaf_rn(e, c, -__fmul_rn(d, s));
        const float im = (a.flags & 1) ? __fmaf_rn(d, c, __fmul_rn(e, s)) : __fmaf_rn(e, s, __fmul_rn(d, c));
        o[i] = pack_bf16(re, im);
    }
    *xp = make_uint4(o[0], o[1], o[2], o[3]);
}
