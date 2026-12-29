/* DeepSeek-V4.1 on one CUDA card: the decode round's sparse-attention index (index.cu). Argument structs and launch geometry.
 * Every pointer is a device address; every struct is passed by value; no kernel needs scratch beyond what is named here.
 *
 * A round's index layer li (nb = bucket / ratio keys a row at most, vis[r] of them visible, k = 512, pool = 2048 blocks of 8):
 *   nb <= 512, li != 20    tf_ds_card_iota_vis                          (needs no q, no scores)
 *   li < 20                index_score,                 index_select
 *   li == 20               index_score with bmax,       index_select with pool (top-k and the candidate pool in one launch)
 *   li > 20, nb >  16384   index_cand on 20's pool,     index_select with cblk
 *   li > 20, nb <= 16384   index_score,                 index_select    (the pool holds every visible block: no mask)
 * One card holds all keys and scores every row: there is no split by rows or keys, no exchange, no merge, no int64 keys. */
#ifndef TF_DS_CARD_INDEX_ABI_H
#define TF_DS_CARD_INDEX_ABI_H
#include <stdint.h>

#define TF_DS_CARD_INDEX_TILE 64     /* keys a tile (tmax) */
#define TF_DS_CARD_INDEX_CB 8        /* keys a candidate block (bmax, cblk) */
#define TF_DS_CARD_INDEX_K 512       /* ids a row */
#define TF_DS_CARD_INDEX_POOL 2048   /* blocks of the candidate pool */
#define TF_DS_CARD_INDEX_N_MAX 2097152 /* keys a row at most */
#define TF_DS_CARD_INDEX_RB 8        /* rows a block at most */

/* tf_ds_card_index_score_t4 / _t1 and tf_ds_card_index_cand (the same struct).
 *   q     bf16 [rows, 32, 128]: fp4_qd's output (E2M1 values times a power of two per 32 elements); 16-byte aligned
 *   k,ks  FP4 codes u8 [pool, 64] (byte j: element j low, j + 64 high), E8M0 scales u8 [pool, 4]
 *   w     bf16 [rows, 32]
 *   vis   int64 [rows]; base int64 [rows], each row's first pool row (0: base 0 for every row)
 *   out   fp32 [rows, n] scores; cand: [rows, 16384], slot j = key cblk[r][j / 8] * 8 + j % 8
 *   tmax  int32 [rows, nt], nt = ceil(n / 64); cand: not used
 *   bmax  int32 [rows, ceil(n / 8)] or 0; cand: not used. Both are a tile's / block's largest score as its ordered bits
 *         (x < 0 ? x ^ 0x7fffffff : x, -0 as +0): signed integer order = score order
 *   cblk  cand only: int32 [rows, 2048] block ids, -1 none (index_select's pool)
 *   err   int32 [1] or 0: set to 1 when a row's q is no fp4_qd output (its scores are then meaningless); never cleared
 *   sides bit e: which product of a head pair is fused for keys t % 16 in {2e, 2e + 1}, as abi.h's FMA_SIDE bits (0 = the
 *         deployed _index_score_cand and most _index_score variants)
 * Written: scores of keys below vis[r]; other slots of a tile that holds one are -inf; nothing else (index_select reads no more). */
typedef struct {
    uint64_t q, k, ks, w, vis, base, out, tmax, bmax, cblk, err;
    int32_t rows, n, rb, sides;
} tf_ds_card_index_args; /* 104 B */

/* tf_ds_card_index_select: a row a block of 1024 threads.
 *   score, tmax, bmax, vis   as index_score left them (row strides n, ceil(n / 64), ceil(n / 8))
 *   cblk  0, or int32 [rows, 2048]: score is index_cand's [rows, 16384]
 *   out   int64 [rows, k]: the k best visible keys' columns (ties to the lower column), ascending, then -1
 *   pool  0, or int32 [rows, 2048] (needs bmax): the 2048 best blocks of 8 (the newest visible key's block always one of them,
 *         ties to the lower block), ascending, -1 for none */
typedef struct {
    uint64_t score, tmax, bmax, vis, cblk, out, pool;
    int32_t rows, n, k, pad0;
} tf_ds_card_index_select_args; /* 72 B */

#if defined(__cplusplus)
static_assert(sizeof(tf_ds_card_index_args) == 104 && sizeof(tf_ds_card_index_select_args) == 72, "index args");
#endif

/* Launch geometry. sms = the card's SM count (68 on a 3080, 128 on a 4090); any grid x >= 1 gives the same bits.
 *   score_t4 (4 keys a thread), block 256: grid (min(sms, ceil(n / 1024)), ceil(rows / rb), 1); for n >= 32768
 *   score_t1 (1 key a thread),  block 256: grid (min(sms, ceil(n / 256)),  ceil(rows / rb), 1); for n <  32768
 *   cand     (1 key a thread),  block 256: grid (64, rows, 1); rb = 1
 *   select, block 1024: grid (pool ? 2 * rows : rows, 1, 1)
 *   iota_vis(const int64_t* vis, int64_t* out, int nb), block 256: grid (ceil(nb / 256), rows, 1)
 *   bf16_scale(const float* in, bf16* out, uint64_t count, float s), block 256: grid (ceil(count / 256), 1, 1)
 * rb: rows a block scores, 1..8 (rows of one stream share the key loads: put them next to each other). */
#endif
