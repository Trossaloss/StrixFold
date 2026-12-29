/* The card headers' launch geometry, callable from Python. Built against the snapshot of each branch. */
#include "dense/zig/kernels/cuda/dsv41_card/dense.h"
#include "mix/zig/kernels/cuda/dsv41_card/mix_abi.h"
#include "attn/zig/kernels/cuda/dsv41_card/attn.h"
#include "route/zig/kernels/cuda/dsv41_card/route.h"
#include "index/zig/kernels/cuda/dsv41_card/index_abi.h"
int s_dense_block(void) { return TF_DS_CARD_DENSE_BLOCK; }
int s_dense_smem(int M) { return tf_ds_card_dense_smem(M); }
void s_glinear_add(void* a, int* grid, uint64_t* z, int M, int K, int N, int K2, uint64_t T, uint64_t svh, uint64_t xh, int64_t ldx,
                   uint64_t y, int64_t ldy, int dt, uint64_t cnt, const uint64_t* fold /* rcos rsin rpos rsuh rxh ldr roff */) {
    tf_ds_exl3_glayer* l = tf_ds_card_glinear_add((tf_ds_exl3_gargs*)a, grid, z, M, K, N, K2, T, svh, xh, ldx, y, ldy, dt, cnt);
    if (fold[0]) { l->rcos = fold[0]; l->rsin = fold[1]; l->rpos = fold[2]; l->rhd = 512; l->rrd = 64; }
    if (fold[3]) { l->rsuh = fold[3]; l->rxh = fold[4]; l->ldr = fold[5]; l->roff = fold[6]; }
}
void s_pair_add(void* a, int* grid, uint64_t* z, int M, int K, int N, int K2, uint64_t T, uint64_t svh, uint64_t xh, int64_t ldx,
                uint64_t y, int64_t ldy, int dt, uint64_t cnt, const uint64_t* fold) {
    tf_ds_exl3_glayer* l = tf_ds_card_pair_add((tf_ds_card_pair_args*)a, grid, z, M, K, N, K2, T, svh, xh, ldx, y, ldy, dt, cnt);
    if (fold[3]) { l->rsuh = fold[3]; l->rxh = fold[4]; l->ldr = fold[5]; l->roff = fold[6]; }
}
void s_rot_add(void* a, int* warps, int M, int K, uint64_t x, int64_t ldx, int dt, uint64_t suh, uint64_t xh) {
    tf_ds_card_rot_add((tf_ds_exl3_rargs*)a, warps, M, K, x, ldx, dt, suh, xh);
}
int s_hc_site_grid(int r) { return tf_ds_card_hc_site_grid(r); }
int s_hc_row_grid(int r) { return tf_ds_card_hc_row_grid(r); }
int64_t s_attn_scratch(int r) { return tf_ds_card_attn_scratch(r, 64); }
#define GR(name, call) void name(int a, int b, int c, uint32_t* o) { tf_ds_card_grid g = call; o[0] = g.x; o[1] = g.y; o[2] = g.z; o[3] = g.threads; }
GR(s_score_grid, tf_ds_card_attn_score_grid(a, b, c))
GR(s_value_grid, tf_ds_card_attn_value_grid(a, b))
GR(s_qkv_grid, tf_ds_card_q_kv_norm_grid(a))
GR(s_store_grid, tf_ds_card_kv_store_grid(a, b))
GR(s_ropeqd_grid, tf_ds_card_rope_qd_grid(a))
void s_gate_grid(int r, uint32_t* o) { tf_ds_card_gate_route_grid(r, o, o + 1); o[2] = 1; o[3] = TF_DS_CARD_GATE_ROUTE_BLOCK; }
int s_swiglu_grid(int r) { return tf_ds_card_swiglu_rot_grid(r, 2304); }
int s_moe_grid(int64_t n) { return tf_ds_card_moe_add_grid(n); }
int s_head_tiles(int n) { return tf_ds_card_head_tiles(n); }

int s_hc_coef_grid(int r) { return tf_ds_card_hc_coef_grid(r); }
