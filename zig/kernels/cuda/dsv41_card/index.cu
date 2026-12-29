/* DeepSeek-V4.1's sparse-attention index on one CUDA card: every row's compressed keys scored, the 512 best kept, and the
 * candidate pool. index_abi.h has the arguments, the order of the launches and their geometry.
 *
 * score[r, t] = sum_h relu(q[r, h] . k[base[r] + t]) w[r, h], 32 heads of 128 dims (tools/dsv41-hip/tri/tri_kernels.py _index_score).
 * Both q (fp4_qd's output) and k are E2M1 values times a power of two per 32 elements: in units of half the scale a value is one
 * of 0, 1, 2, 3, 4, 6, 8, 12 with a sign, so a block of 32 products is an integer below 2^13 and four dp4a of bytes replace 16
 * fused multiply-adds. The four blocks then add in fp32: exact while their scales span less than 2^10 or so. The head sum has the
 * deployed _index_score's order (its fma side 0): p[h] = fma(relu lo[h], w[h], relu hi[h + 16] w[h + 16]), then p + p[h ^ 8],
 * ^ 4, ^ 2, ^ 1. A row's arithmetic does not see the other rows or the grid.
 *
 * The selection is a radix select on the scores' ordered bits, ties to the lower column, a row a block; its threshold search and
 * tile pruning follow dsv41_ops.cu's topk kernels and aux.hip's topk_i64_tiles. The int64 keys those carry are not needed: every
 * step keeps columns in ascending order, so a prefix sum over what is kept breaks ties and sorts the ids at once. */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "index_abi.h"

namespace {
constexpr int IH = 32, ID = 128, TILE = TF_DS_CARD_INDEX_TILE, CB = TF_DS_CARD_INDEX_CB, POOL = TF_DS_CARD_INDEX_POOL;
constexpr int DEAD = (int)0x80000000;                            // no value: below every score's ordered bits
constexpr int MAGIC = 0x4B400000;                                // 1.5 * 2^23: MAGIC + i as fp32 bits is 12582912 + i

template <class T> __device__ __forceinline__ T* gp(uint64_t a) { return (T*)a; }

// a score's bits, ordered as signed integers, -0 as +0
__device__ __forceinline__ int okey(int b) {
    if (b == (int)0x80000000) b = 0;
    return b < 0 ? max(b ^ 0x7FFFFFFF, DEAD + 1) : b;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// Four E2M1 codes (p's low 16 bits; x = p ^ 0x88888888) as bytes 12 + value: a selector's top bit gives 0 in place of the
// entry (whose own top bit is clear), so the first table answers for positive codes and the second for negative ones.
__device__ __forceinline__ uint32_t e2m1x4(uint32_t p, uint32_t x) {
    return prmt(0x0F0E0D0Cu, 0x18141210u, p) | prmt(0x090A0B0Cu, 0x00040608u, x);
}

// A key's 64 code bytes as 32 words of bytes 12 + value: words 8 g .. 8 g + 7 hold elements 32 g .. 32 g + 31, each eight
// elements e of them as e0 e4 e1 e5, e2 e6 e3 e7 (query_words packs q alike).
__device__ __forceinline__ void key_words(const uint32_t (&c)[16], uint32_t (&w)[32]) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const uint32_t a = c[2 * m], b = c[2 * m + 1];
        const uint32_t lo = (a & 0x0F0F0F0Fu) | ((b & 0x0F0F0F0Fu) << 4), hi = ((a >> 4) & 0x0F0F0F0Fu) | (b & 0xF0F0F0F0u);
        const uint32_t lx = lo ^ 0x88888888u, hx = hi ^ 0x88888888u;
        w[2 * m] = e2m1x4(lo, lx);
        w[2 * m + 1] = e2m1x4(lo >> 16, lx >> 16);
        w[16 + 2 * m] = e2m1x4(hi, hx);
        w[16 + 2 * m + 1] = e2m1x4(hi >> 16, hx >> 16);
    }
}

// A row's query: heads in quads {l, l + 8, l + 16, l + 24}, a member a component.
struct Query {
    uint32_t q[8][ID / 4][4];   // [l][word]: signed bytes
    int init[8][4][4];          // [l][g]: MAGIC less the key bytes' bias of 12
    float unit[8][4][4];        // [l][g]: the value of one (q unit) (k unit at scale 1)
    float w[8][4];
};

// Block g of head h of row r's q (bf16) into shared bytes; false when it is no E2M1 block.
__device__ __forceinline__ bool query_words(const uint16_t* q, Query& out, int h, int g) {
    uint32_t v[8][4];
    int top = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 x = ((const uint4*)q)[i];
        const uint32_t y[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[2 * i + (j >> 1)][2 * (j & 1)] = y[j] & 0xFFFFu;
            v[2 * i + (j >> 1)][2 * (j & 1) + 1] = y[j] >> 16;
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) top = max(top, (int)(v[i >> 2][i & 3] & 0x7FFFu));
    // the largest value is 1, 1.5, ... times 2^(E - 127): in units of 2^(E - 130) every value of the block is an integer
    // below 16. A block whose largest is below 2^-118 counts as zero (its products are below fp32's normal range).
    const int E = top >> 7, l = h & 7, m = h >> 3;
    const bool live = E > 8;
    const float inv = live ? __int_as_float((257 - E) << 23) : 0.f;
    bool ok = E != 255;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {                                // e0 e4 e1 e5 | e2 e6 e3 e7 of eight elements
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = (i >> 1) * 8 + (i & 1) * 2 + (j >> 1) + 4 * (j & 1);
            const float f = __fmul_rn(__uint_as_float(v[e >> 2][e & 3] << 16), inv);
            const int k = __float2int_rn(f);
            ok = ok && (float)k == f;
            sum += k;
            word |= (uint32_t)(k & 0xFF) << (8 * j);
        }
        out.q[l][g * 8 + i][m] = word;
    }
    out.init[l][g][m] = MAGIC - 12 * sum;
    out.unit[l][g][m] = live ? __int_as_float((E - 4) << 23) : 0.f;   // 2^(E - 130) times k's 1/2
    return ok;
}

// CAND: slot j's key is cblk's; KPT keys a thread, RBM rows a block at most
template <int KPT, int WARPS, int RBM, bool CAND> __device__ __forceinline__ void index_score(const tf_ds_card_index_args& a) {
    constexpr int NT = WARPS * 32, CHUNK = NT * KPT;
    __shared__ __align__(16) Query qs[RBM];
    const int tid = threadIdx.x, rb = CAND ? 1 : a.rb, r0 = blockIdx.y * rb, rows = min(rb, a.rows - r0);
    if (rows <= 0) return;
    const int nt = (a.n + TILE - 1) / TILE;
    __shared__ int64_t lims[RBM], bases[RBM];                     // each row's visible keys and first pool row
    int64_t end = 0;
#pragma unroll 1
    for (int i = 0; i < rows; ++i) {
        const int64_t v = gp<const int64_t>(a.vis)[r0 + i], lim = v < a.n ? v : (int64_t)a.n;
        if (tid == 0) {
            lims[i] = lim;
            bases[i] = a.base ? gp<const int64_t>(a.base)[r0 + i] : 0;
        }
        end = lim > end ? lim : end;
    }
    if (CAND) end = POOL * CB;
    if ((int64_t)blockIdx.x * CHUNK >= end) return;
    bool ok = true;
    for (int i = tid; i < rows * IH * 4; i += NT) {
        const int r = i >> 7, h = (i >> 2) & 31, g = i & 3;
        ok = query_words(gp<const uint16_t>(a.q) + ((int64_t)(r0 + r) * IH + h) * ID + g * 32, qs[r], h, g) && ok;
        if (g == 0) qs[r].w[h & 7][h >> 3] = __uint_as_float((uint32_t)gp<const uint16_t>(a.w)[(int64_t)(r0 + r) * IH + h] << 16);
    }
    if (!ok && a.err) *gp<volatile int>(a.err) = 1;
    __syncthreads();

    for (int64_t c0 = (int64_t)blockIdx.x * CHUNK; c0 < end; c0 += (int64_t)gridDim.x * CHUNK) {
        const int j0 = (int)c0 + tid * KPT;                       // the thread's first slot
        uint32_t kw[KPT][32];
        float ks[KPT][4];
        int64_t have = -1, upto = 0;                              // the pool row and the visible count kw was read for
        int64_t t0 = j0;
        if (CAND) {
            const int blk = gp<const int>(a.cblk)[(int64_t)r0 * POOL + j0 / CB];
            t0 = blk < 0 ? (int64_t)1 << 40 : (int64_t)blk * CB + j0 % CB;
        }
#pragma unroll 1
        for (int i = 0; i < rows; ++i) {
            const int64_t lim = lims[i];
            float s[KPT];
            if (t0 < lim) {
                if (have != bases[i] + t0 || upto < lim) {
                    have = bases[i] + t0;
                    upto = lim;
#pragma unroll
                    for (int k = 0; k < KPT; ++k) {
                        uint32_t c[16];
                        uint32_t e = 0x7F7F7F7Fu;
#pragma unroll
                        for (int j = 0; j < 16; ++j) c[j] = 0;
                        if (t0 + k < lim) {
                            const uint4* p = (const uint4*)(gp<const uint8_t>(a.k) + (have + k) * (ID / 2));
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint4 x = p[j];
                                c[4 * j] = x.x;
                                c[4 * j + 1] = x.y;
                                c[4 * j + 2] = x.z;
                                c[4 * j + 3] = x.w;
                            }
                            e = gp<const uint32_t>(a.ks)[have + k];
                        }
                        key_words(c, kw[k]);
#pragma unroll
                        for (int g = 0; g < 4; ++g) ks[k][g] = __uint_as_float(((e >> (8 * g)) & 0xFFu) << 23);
                    }
                }
                const Query& Q = qs[i];
                float st[3][KPT];
#pragma unroll
                for (int o = 0; o < 8; ++o) {
                    const int l = ((o & 1) << 2) | (o & 2) | (o >> 2);   // 0 4 2 6 1 5 3 7: the tree's leaves in order
                    float d[KPT][4];
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const int4 in = *(const int4*)Q.init[l][g];
                        int acc[KPT][4];
#pragma unroll
                        for (int k = 0; k < KPT; ++k) {
                            acc[k][0] = in.x;
                            acc[k][1] = in.y;
                            acc[k][2] = in.z;
                            acc[k][3] = in.w;
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int4 q = *(const int4*)Q.q[l][g * 8 + j];
#pragma unroll
                            for (int k = 0; k < KPT; ++k) {
                                const int x = (int)kw[k][g * 8 + j];
                                acc[k][0] = __dp4a(q.x, x, acc[k][0]);
                                acc[k][1] = __dp4a(q.y, x, acc[k][1]);
                                acc[k][2] = __dp4a(q.z, x, acc[k][2]);
                                acc[k][3] = __dp4a(q.w, x, acc[k][3]);
                            }
                        }
                        const float4 u = *(const float4*)Q.unit[l][g];
                        const float us[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                        for (int k = 0; k < KPT; ++k)
#pragma unroll
                            for (int m = 0; m < 4; ++m) {
                                const float v = __fmul_rn(__fsub_rn(__int_as_float(acc[k][m]), 12582912.f), us[m]);
                                d[k][m] = g == 0 ? __fmul_rn(v, ks[k][g]) : __fmaf_rn(v, ks[k][g], d[k][m]);
                            }
                    }
                    const float4 w = *(const float4*)Q.w[l];
#pragma unroll
                    for (int k = 0; k < KPT; ++k) {
                        const float a0 = fmaxf(d[k][0], 0.f), a1 = fmaxf(d[k][1], 0.f), a2 = fmaxf(d[k][2], 0.f), a3 = fmaxf(d[k][3], 0.f);
                        float p = __fadd_rn(__fmaf_rn(a0, w.x, __fmul_rn(a2, w.z)), __fmaf_rn(a1, w.y, __fmul_rn(a3, w.w)));
                        if (o & 1) p = __fadd_rn(st[0][k], p);
                        if ((o & 3) == 3) p = __fadd_rn(st[1][k], p);
                        if (o == 7) s[k] = __fadd_rn(st[2][k], p);
                        else if ((o & 3) == 3) st[2][k] = p;
                        else if (o & 1) st[1][k] = p;
                        else st[0][k] = p;
                    }
                }
            }
            // the slots of a tile with a visible key (cand: every slot), then the largest of each block and tile
            const int64_t r = r0 + i;
            int best = DEAD;
            if (CAND || j0 / TILE * TILE < lim) {
                float* o = gp<float>(a.out) + r * (CAND ? POOL * CB : nt * TILE) + j0;
#pragma unroll
                for (int k = 0; k < KPT; ++k) {
                    const bool in = t0 + k < lim;
                    const float v = in ? s[k] : __uint_as_float(0xFF800000u);
                    o[k] = v;
                    if (in) best = max(best, okey(__float_as_int(v)));
                }
            }
            if (!CAND) {
                constexpr int BL = CB / KPT, TL = TILE / KPT;     // lanes a block, a tile
#pragma unroll
                for (int x = 1; x < BL; x <<= 1) best = max(best, __shfl_xor_sync(~0u, best, x));
                if (a.bmax && (tid & (BL - 1)) == 0 && t0 < lim) gp<int>(a.bmax)[r * nt * (TILE / CB) + j0 / CB] = best;
#pragma unroll
                for (int x = BL; x < TL; x <<= 1) best = max(best, __shfl_xor_sync(~0u, best, x));
                if ((tid & (TL - 1)) == 0 && t0 < lim) gp<int>(a.tmax)[r * ((nt + 3) & ~3) + j0 / TILE] = best;
            }
        }
    }
}

// ---------- the selection ----------
constexpr int ST = 1024, BINS = 1024;                            // threads a block, histogram bins
struct Sel {
    int warp[32], off[32];
    unsigned hist[BINS];
    int list[POOL];
    int x, y;
};

// exclusive prefix sum over the block's threads; sum: the total
__device__ __forceinline__ unsigned scan(Sel& S, unsigned v, unsigned& sum) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    unsigned in = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned p = __shfl_up_sync(~0u, in, o);
        if (lane >= o) in += p;
    }
    if (lane == 31) S.warp[w] = (int)in;
    __syncthreads();
    if (w == 0) {
        unsigned t = (unsigned)S.warp[lane], u = t;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned p = __shfl_up_sync(~0u, u, o);
            if (lane >= o) u += p;
        }
        S.off[lane] = (int)(u - t);
        if (lane == 31) S.x = (int)u;
    }
    __syncthreads();
    sum = (unsigned)S.x;
    const unsigned r = (unsigned)S.off[w] + in - v;
    __syncthreads();                                              // (the next step may write warp, off and x)
    return r;
}

// The block's largest hi and least lo.
__device__ __forceinline__ void block_range(Sel& S, int& hi, int& lo) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    lo = ~lo;                                                     // (~ reverses the order)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        hi = max(hi, __shfl_xor_sync(~0u, hi, o));
        lo = max(lo, __shfl_xor_sync(~0u, lo, o));
    }
    if (lane == 0) {
        S.warp[w] = hi;
        S.off[w] = lo;
    }
    __syncthreads();
    if (w == 0) {
        hi = S.warp[lane];
        lo = S.off[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            hi = max(hi, __shfl_xor_sync(~0u, hi, o));
            lo = max(lo, __shfl_xor_sync(~0u, lo, o));
        }
        if (lane == 0) {
            S.x = hi;
            S.y = lo;
        }
    }
    __syncthreads();
    hi = S.x;
    lo = ~S.y;
    __syncthreads();
}

// What a selection takes: values above v, and the first `ties` of those equal to it.
struct Cut { int v, ties; };

// A thread's values are x[N]; DEAD: none. The cut that takes the k largest of the block's (all of them when they are fewer): the
// values' range cut into BINS ranges, the one that holds the k-th again, until a range is taken whole or is one value.
template <int N> __device__ __forceinline__ Cut kth(Sel& S, const int (&x)[N], int k) {
    int hi = DEAD, lo = 0x7FFFFFFF;
    unsigned n = 0, all;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        hi = max(hi, x[j]);
        lo = min(lo, x[j] == DEAD ? 0x7FFFFFFF : x[j]);
        n += x[j] != DEAD;
    }
    scan(S, n, all);
    if (all <= (unsigned)k) return {DEAD, 0};
    block_range(S, hi, lo);
    for (;;) {
        const unsigned span = (unsigned)hi - (unsigned)lo;
        const int sh = span < BINS ? 0 : 22 - __clz((int)span);   // (span >> sh) < BINS
        S.hist[threadIdx.x] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const unsigned u = (unsigned)x[j] - (unsigned)lo;     // (a value below lo, DEAD too, wraps past span)
            if (u <= span) atomicAdd(&S.hist[u >> sh], 1u);
        }
        __syncthreads();
        const int b = BINS - 1 - (int)threadIdx.x;                // from the top bin down
        const unsigned c = S.hist[b], above = scan(S, c, all);
        if (above < (unsigned)k && above + c >= (unsigned)k) {
            S.x = b;
            S.y = k - (int)above;
        }
        __syncthreads();
        const int bin = S.x;
        k = S.y;
        const bool whole = S.hist[bin] == (unsigned)k;
        __syncthreads();
        lo = (int)((unsigned)lo + ((unsigned)bin << sh));
        if (whole) return {lo - 1, 0};
        if (sh == 0) return {lo, k};
        hi = min(hi, (int)((unsigned)lo + ((1u << sh) - 1)));
    }
}

// Each taken value's place among the taken, in the values' order (thread by thread, j ascending), -1 for the rest; the count.
template <int N> __device__ __forceinline__ int places(Sel& S, const int (&x)[N], Cut c, int (&at)[N]) {
    unsigned n = 0, sum;
#pragma unroll
    for (int j = 0; j < N; ++j) n += (x[j] > c.v ? 1u : 0u) + (x[j] == c.v ? 0x10000u : 0u);
    const unsigned p = scan(S, n, sum);                           // (at most 32,768 values: 16 bits each)
    int g = p & 0xFFFF, e = p >> 16;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int up = x[j] > c.v, eq = x[j] == c.v, i = g + min(e, c.ties);
        at[j] = up | (eq & (int)(e < c.ties)) ? i : -1;
        g += up;
        e += eq;
    }
    return (int)(sum & 0xFFFF) + min((int)(sum >> 16), c.ties);
}

__device__ __forceinline__ int pow2_up(int n) { return n <= 1 ? 1 : 1 << (32 - __clz(n - 1)); }

// x[N] from p, four a load, those below n; every load is issued before the first is used.
template <int N> __device__ __forceinline__ void load(const int* p, int n, int (&x)[N]) {
    int4 v[N / 4];
#pragma unroll
    for (int j = 0; j < N / 4; ++j) {
        v[j] = make_int4(DEAD, DEAD, DEAD, DEAD);
        if (4 * j < n) v[j] = ((const int4*)p)[j];
    }
#pragma unroll
    for (int j = 0; j < N / 4; ++j) {
        x[4 * j] = v[j].x;
        x[4 * j + 1] = v[j].y;
        x[4 * j + 2] = v[j].z;
        x[4 * j + 3] = v[j].w;
    }
}

// The tiles that can hold one of the k best items, into S.list, ascending; their count. More than k: the k best by their maxima
// (ties to the lower tile), as each of them holds an item no worse than any item of the rest; floor: no kept item is below it.
template <int N> __device__ __forceinline__ void best_tiles(Sel& S, const int* tmax, int tiles, int pin, int k, int& floor) {
    const int c = max(4, pow2_up((tiles + ST - 1) / ST)), i0 = threadIdx.x * c;
    int x[N], at[N];
    load(tmax + i0, min(c, tiles - i0), x);
#pragma unroll
    for (int j = 0; j < N; ++j) x[j] = j < c && i0 + j < tiles ? (i0 + j == pin ? 0x7F800000 : x[j]) : DEAD;
    const Cut cut = kth(S, x, k);
    places(S, x, cut, at);
#pragma unroll
    for (int j = 0; j < N; ++j)
        if (at[j] >= 0) S.list[at[j]] = i0 + j;
    __syncthreads();
    floor = cut.ties ? cut.v : cut.v + 1;
}
__device__ __forceinline__ int pick_tiles(Sel& S, const int* tmax, int tiles, int pin, int k, int& floor) {
    floor = DEAD + 1;
    if (tiles <= k) {
        for (int i = threadIdx.x; i < tiles; i += ST) S.list[i] = i;
        __syncthreads();
        return tiles;
    }
    if (tiles <= 8 * ST) best_tiles<8>(S, tmax, tiles, pin, k, floor);
    else best_tiles<32>(S, tmax, tiles, pin, k, floor);
    return k;
}

// The ids of the k best of x into out, in x's order, and -1 after them.
template <int N, class T, class F> __device__ __forceinline__ void take(Sel& S, const int (&x)[N], int k, T* out, F id) {
    int at[N];
    const int got = places(S, x, kth(S, x, k), at);
#pragma unroll
    for (int j = 0; j < N; ++j)
        if (at[j] >= 0) out[at[j]] = id(j);
    for (int j = threadIdx.x; j < k; j += ST)
        if (j >= got) out[j] = -1;
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256) tf_ds_card_index_score_t4(tf_ds_card_index_args a) { index_score<4, 8, 8, false>(a); }
extern "C" __global__ void __launch_bounds__(128) tf_ds_card_index_score_t2(tf_ds_card_index_args a) { index_score<2, 4, 4, false>(a); }
extern "C" __global__ void __launch_bounds__(128) tf_ds_card_index_cand(tf_ds_card_index_args a) { index_score<2, 4, 1, true>(a); }

extern "C" __global__ void __launch_bounds__(1024) tf_ds_card_index_select(tf_ds_card_index_select_args a) {
    __shared__ Sel S;
    constexpr int NINF = (int)0xFF800000 ^ 0x7FFFFFFF;            // okey of -inf
    const int tid = threadIdx.x, nt = (a.n + TILE - 1) / TILE;
    const bool pool = (int)blockIdx.x >= a.rows;
    const int64_t r = pool ? blockIdx.x - a.rows : blockIdx.x;
    const int64_t vis = gp<const int64_t>(a.vis)[r];
    const int lim = (int)(vis < a.n ? (vis > 0 ? vis : 0) : a.n), tiles = (lim + TILE - 1) / TILE;
    const int* tmax = gp<const int>(a.tmax) + r * ((nt + 3) & ~3);
    int64_t* out = gp<int64_t>(a.out) + r * a.k;
    int floor;
    if (pool) {
        // blocks by their maxima, the newest key's block first of all (rounds.py _candidate_blocks)
        const int newest = lim > 0 ? (lim - 1) / CB : -1;
        const int m = pick_tiles(S, tmax, tiles, newest >> 3, POOL, floor) * 8;
        const int i0 = tid * 16;                                  // blocks of two tiles, 16 a thread
        int x[16], y[8], z[8], b[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) b[h] = i0 + 8 * h < m ? S.list[(i0 >> 3) + h] * 8 : -1;
        const int* bm = gp<const int>(a.bmax) + r * nt * 8;
        load(bm + b[0], b[0] < 0 ? 0 : 8, y);
        load(bm + b[1], b[1] < 0 ? 0 : 8, z);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int c = b[j >> 3] + (j & 7);
            const int v = c == newest ? 0x7F800000 : j < 8 ? y[j] : z[j - 8];
            x[j] = b[j >> 3] >= 0 && c <= newest && v >= floor ? v : DEAD;
        }
        take(S, x, POOL, gp<int>(a.pool) + r * POOL, [&](int j) { return x[j] > NINF ? b[j >> 3] + (j & 7) : -1; });   // (-inf: no block)
    } else if (a.cblk) {
        const int i0 = tid * 16;
        int x[16], b[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) b[h] = (gp<const int>(a.cblk) + r * POOL)[(i0 >> 3) + h];
        load(gp<const int>(a.score) + r * POOL * CB + i0, 16, x);
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = b[j >> 3] >= 0 && b[j >> 3] * CB + (j & 7) < lim ? okey(x[j]) : DEAD;
        take(S, x, a.k, out, [&](int j) { return (int64_t)(b[j >> 3] * CB + (j & 7)); });
    } else {
        const int m = pick_tiles(S, tmax, tiles, -1, a.k, floor) * TILE;
        const int c = max(4, pow2_up((m + ST - 1) / ST)), i0 = tid * c;   // at most 32: a thread's keys are in one tile
        const int t0 = i0 < m ? S.list[i0 >> 6] * TILE + (i0 & 63) : 0;
        const int* p = gp<const int>(a.score) + r * nt * TILE + t0;
        auto keys = [&](auto& x) {
            constexpr int N = sizeof(x) / sizeof(int);
            load(p, i0 < m ? c : 0, x);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const int v = okey(x[j]);
                x[j] = i0 < m && j < c && t0 + j < lim && v >= floor ? v : DEAD;
            }
            take(S, x, a.k, out, [&](int j) { return (int64_t)(t0 + j); });
        };
        if (c <= 8) {
            int x[8];
            keys(x);
        } else {
            int x[32];
            keys(x);
        }
    }
}

// ---------- from dsv41_ops.cu and dsv41_torch.cu, unchanged but for the names ----------
// The selection when the top-k takes every key it scans (nb <= 512): out[r, j] = j if j < vis[r] else -1.
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_iota_vis(const int64_t* vis, int64_t* out, int nb) {
    const int r = blockIdx.y;
    const int64_t v = vis[r];
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < nb; j += gridDim.x * blockDim.x) out[(int64_t)r * nb + j] = j < v ? (int64_t)j : -1;
}

// The head weights: wl to bf16, times s in fp32, to bf16 again.
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_bf16_scale(const float* in, __nv_bfloat16* out, uint64_t count, float s) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += uint64_t(gridDim.x) * blockDim.x)
        out[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(__float2bfloat16_rn(in[i])), s));
}
