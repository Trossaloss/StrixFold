/* DeepSeek-V4.1 on one NVIDIA card: the arguments and launch shapes of attn.cu, a decode round's attention apart from its
 * linears and its index (rows 1 .. 16, every head of the layer: 64 when the card does both ranks' share, 32 for one).
 * Plain C, no CUDA: launchers include it. uint64_t members are device addresses. Every kernel takes its one struct by
 * value. Take grids, splits and scratch sizes from the functions below: they may be retuned, the structs may not.
 *
 * Order in a layer (round.zig attention / compressKv):
 *   wq_a, wkv [, comp_wkv, comp_wgate]  (dense)
 *   tf_ds_card_q_kv_norm                q's norm -> wq_b's (and idx_wq_b's) rotated input rows; the window KV -> the ring
 *   wq_b [+ idx_wq_b]                   (dense; its epilogue applies q's RoPE)
 *   a kv source layer:  tf_ds_card_kv_store on the compressor's projections -> lat and the compressed pool
 *                       idx_wk (dense) on lat, then tf_ds_card_kv_store on its output -> the index key pool
 *   an index layer:     tf_ds_card_rope_qd on idx_wq_b's output; the index
 *   tf_ds_card_attn_part, tf_ds_card_attn_merge  -> o (roped back) and wo_a's rotated input rows
 *   wo_a, wo_b                          (dense) */
#ifndef TF_DS_CARD_ATTN_H
#define TF_DS_CARD_ATTN_H
#include <stdint.h>

#ifdef __CUDACC__
#define TF_DS_CARD_FN static __host__ __device__ inline
#else
#define TF_DS_CARD_FN static inline
#endif

typedef struct { uint32_t x, y, z, threads; } tf_ds_card_grid; /* grid, and block (threads, 1, 1) */

/* tf_ds_card_attn_part: the sparse attention's split partials. Field for field tf_ds_aux_attn_args (hip/dsv41/abi.h):
 * q bf16 [rows, heads, 512]; wsrc bf16 [ring rows, 512], slot = position % ring_size + rbase[r]; comp FP4 codes u8
 * [N, 256] and csc E4M3 scales u8 [N, 32]; idx int64 [rows, n_idx] (-1: none), pool row = idx + cbase[r]; pos int64
 * [rows]; pm, pl, po scratch, 16-byte aligned (tf_ds_card_attn_scratch); sink, out, wlo, win unread. flags: 1 ring (must be
 * set), 2 compressed keys, 4 packed (must accompany 2), 16 per-row bases (else rbase, cbase unread). n_idx <= 512.
 * scale = 512^-0.5 as fp32. heads a multiple of 32. splits = tf_ds_card_attn_splits(flags & 2 ? n_idx : 0). */
typedef struct {
    uint64_t q, wsrc, wlo, comp, csc, idx, pos, pm, pl, po, sink, out, rbase, cbase;
    int32_t ring_size, n_idx, rows, heads;
    int32_t win, splits, flags, pad0;
    float scale;
    int32_t pad1;
} tf_ds_card_attn_args;

/* tf_ds_card_attn_merge: o bf16 [rows, heads, 512] = the partials of the same launch merged with the sink (fp32 [heads]).
 * flags 1: then the inverse RoPE of the last 64 values (cos, sin fp32 [positions, 32], pos int64 [rows]) into out, and
 * wo_a's input rotation of that row into xh, fp16: slice g = h / gh at xh + g * rows * gh * 512, its row r at
 * r * gh * 512; suh fp16 [heads * 512], the slices' suh concatenated (gh = wo_a's K / 512 = 8). */
typedef struct {
    uint64_t pm, pl, po, sink, out, cos, sin, pos, suh, xh;
    int32_t rows, heads, splits, gh, flags, pad0;
} tf_ds_card_attn_merge_args;

/* tf_ds_card_q_kv_norm: q's RMSNorm of x bf16 [rows, 1280] (stride xs) with w bf16 [1280] into out bf16 [rows, 1280]
 * (0: not stored) and, from its rows, wq_b's rotated input h0 fp16 [rows, 1280] with suh s0 fp16 [1280], and idx_wq_b's
 * h1 with s1 (s1 0: none). And the window KV: y bf16 [rows, 512], RMSNorm with wk, RoPE of the last 64 values at pos[r],
 * FP8 quantize-dequantize in blocks of 32, into kout bf16 [rows, 512] (0: not stored) and ring row slots[r] (< 0: none). */
typedef struct {
    uint64_t x, w, out, s0, h0, s1, h1;
    uint64_t y, wk, cos, sin, pos, kout, ring, slots;
    int32_t xs, rows;
    float eps;
    int32_t pad0;
} tf_ds_card_q_kv_norm_args;

/* tf_ds_card_kv_store: compressKv's chain in one launch: [ratio 2: scatter, gather, compress2,] RMSNorm, RoPE, FP4 store.
 *   ratio 1 (flags 2 clear): kv bf16 [rows, d].
 *   ratio 2 (flags 2):       kv, gate fp32 [rows, d]; raw_kv, raw_score fp32 [raw rows, d] get this launch's rows at
 *                            rslot[r]; the row's group is raw rows gi[2 r], gi[2 r + 1] (as after every row's store).
 * lat bf16 [rows, d] = the normed row before RoPE (idx_wk's input; 0: not stored). w bf16 [d]. The last 64 values are
 * roped at gpos[r]; codes u8 [N, d / 2] (byte j: element j low nibble, j + d / 2 high) and scales u8 get row target[r].
 * d = 512: scale blocks of 16, E4M3 (the compressed pool); d = 128: blocks of 32, power-of-two exponent (the index keys). */
typedef struct {
    uint64_t kv, gate, raw_kv, raw_score, rslot, gi;
    uint64_t w, lat, cos, sin, gpos, codes, scales, target;
    int32_t rows, d, flags;
    float eps;
} tf_ds_card_kv_store_args;

/* tf_ds_card_rope_qd: the indexer's query: x bf16 [rows, 32, 128], RoPE of the last 64 values at pos[r], then FP4
 * quantize-dequantize in blocks of 32 (power-of-two scale) into out, bf16 of x's shape (out == x allowed). */
typedef struct {
    uint64_t x, out, cos, sin, pos;
    int32_t rows, pad0;
} tf_ds_card_rope_qd_args;

/* tf_ds_card_rope_heads: field for field tf_ds_aux_rope_heads_args. x bf16 [rows, h, hd] in place, last rd values; flags 1:
 * inverse. Not needed by the order above (each RoPE is folded into a neighbour). */
typedef struct {
    uint64_t x, cos, sin, pos;
    int32_t rows, h, hd, rd, flags, pad0;
} tf_ds_card_rope_heads_args;

#define TF_DS_CARD_ATTN_MAX_SPLITS 10
/* The key splits: a function of the pick count alone, never of the rows (a row's bits depend on it). */
TF_DS_CARD_FN int32_t tf_ds_card_attn_splits(int32_t n_idx) {
    const int32_t chunks = 8 + (n_idx + 15) / 16;
    return chunks < 10 ? chunks : 10;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_attn_part_grid(int32_t rows, int32_t heads, int32_t n_idx) {
    tf_ds_card_grid g = {(uint32_t)rows, (uint32_t)heads / 32, (uint32_t)tf_ds_card_attn_splits(n_idx), 256};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_attn_merge_grid(int32_t rows, int32_t heads) {
    tf_ds_card_grid g = {(uint32_t)rows, (uint32_t)heads, 1, 128};
    return g;
}
/* Bytes of pm and of pl; of po. Size for n_idx = 512. */
TF_DS_CARD_FN uint64_t tf_ds_card_attn_pm_bytes(int32_t rows, int32_t heads, int32_t splits) {
    return (uint64_t)rows * heads * splits * 4;
}
TF_DS_CARD_FN uint64_t tf_ds_card_attn_po_bytes(int32_t rows, int32_t heads, int32_t splits) {
    return (uint64_t)rows * heads * splits * 2048;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_q_kv_norm_grid(int32_t rows) {
    tf_ds_card_grid g = {(uint32_t)rows, 2, 1, 320};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_kv_store_grid(int32_t rows, int32_t d) {
    tf_ds_card_grid g = {(uint32_t)rows, 1, 1, (uint32_t)d / 4};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_rope_qd_grid(int32_t rows) {
    tf_ds_card_grid g = {(uint32_t)rows, 4, 1, 256};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_rope_heads_grid(int32_t rows, int32_t h, int32_t rd) {
    tf_ds_card_grid g = {(uint32_t)(((uint64_t)rows * h * rd / 8 + 255) / 256), 1, 1, 256};
    return g;
}

#ifdef __cplusplus
static_assert(sizeof(tf_ds_card_attn_args) == 152, "tf_ds_card_attn_args");
static_assert(sizeof(tf_ds_card_attn_merge_args) == 104, "tf_ds_card_attn_merge_args");
static_assert(sizeof(tf_ds_card_q_kv_norm_args) == 136, "tf_ds_card_q_kv_norm_args");
static_assert(sizeof(tf_ds_card_kv_store_args) == 128, "tf_ds_card_kv_store_args");
static_assert(sizeof(tf_ds_card_rope_qd_args) == 48, "tf_ds_card_rope_qd_args");
static_assert(sizeof(tf_ds_card_rope_heads_args) == 56, "tf_ds_card_rope_heads_args");
#endif
#endif
