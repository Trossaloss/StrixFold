/* dense.h's guards on the CPU: every launch of a round is accepted at 1-16 rows, whole or as rank halves, and what the
 * kernels cannot take is refused. Exit 0: all as expected. */
#include <stdio.h>
#include <string.h>
#include "dense.h"
static int bad;
#define WANT(name, got, want) do { if ((got) != (want)) { ++bad; printf("FAIL %s: %d\n", name, (int)(got)); } } while (0)
static tf_ds_card_pair_args pair(int M, int K, int n, int N, int Kr, int Nr, int K2, int* grid) { /* n writers of K x N, a reader Kr x Nr */
    tf_ds_card_pair_args a;
    uint64_t z = 1 << 20;
    memset(&a, 0, sizeof a);
    *grid = 0;
    for (int i = 0; i < n; ++i) {
        tf_ds_exl3_glayer* l = tf_ds_card_pair_add(&a, grid, &z, M, K, N, K2, 4096, 4096, 4096, K, 4096, n * N, TF_DS_CARD_BF16, 4096);
        l->rsuh = 4096; l->rxh = 8200; l->ldr = Kr; l->roff = i * N;
    }
    tf_ds_card_pair_add(&a, grid, &z, M, Kr, Nr, K2, 4096, 4096, 8200, Kr, 4096, Nr, TF_DS_CARD_F32, 4096);
    return a;
}
static int linear(int M, int K, int N, int64_t ldy, uint64_t y, int rhd, int rrd) {
    tf_ds_exl3_gargs a;
    int grid = 0;
    uint64_t z = 1 << 20;
    memset(&a, 0, sizeof a);
    tf_ds_exl3_glayer* l = tf_ds_card_glinear_add(&a, &grid, &z, M, K, N, 10, 4096, 4096, 4096, K, y, ldy, TF_DS_CARD_F32, 4096);
    const int shape = grid > 0;
    if (rhd) { l->rcos = l->rsin = l->rpos = 4096; l->rhd = rhd; l->rrd = rrd; }
    return tf_ds_card_glinear_ok(&a) ? (shape ? 1 : -1) : shape ? 2 : 0; /* 2: only the finished args show it */
}
static int rot(int M, int K, int64_t ldx, uint64_t x) {
    tf_ds_exl3_rargs a;
    int warps = 0;
    memset(&a, 0, sizeof a);
    tf_ds_card_rot_add(&a, &warps, M, K, x, ldx, TF_DS_CARD_F32, 4096, 4096);
    tf_ds_card_rot_add(&a, &warps, M, 5120, 4096, 5120, TF_DS_CARD_F32, 4096, 4096); /* a good layer after a bad one does not mend it */
    return (warps + 3) / 4 > 0;
}
int main(void) {
    static const int s[][2] = {{5120, 1280}, {5120, 512}, {1280, 32768}, {1280, 16384}, {4096, 1024}, {8192, 5120}, {4096, 5120}, {5120, 2304},
        {5120, 1152}, {2304, 5120}, {1152, 5120}, {1280, 4096}, {512, 128}, {6144, 25600}, {3072, 25600}, {6144, 12800}, {5120, 129280}, {5120, 64640}};
    int g;
    for (int M = 1; M <= 16; ++M) {
        for (unsigned i = 0; i < sizeof s / sizeof *s; ++i) {
            const int K = s[i][0], N = s[i][1];
            WANT("a round's linear", linear(M, K, N, N, 4096, N % 512 ? 0 : 512, 64), 1);
            WANT("a round's rotation", rot(M, K, K, 4096), 1);
        }
        for (int K2 = 10; K2 <= 12; K2 += 2) {
            tf_ds_card_pair_args a = pair(M, 4096, 8, 1024, 8192, 5120, K2, &g);
            WANT("wo_a 0-7 and wo_b", tf_ds_card_pair_ok(&a) && g > 0, 1);
            WANT("wo_b's split in columns", a.l[8].K / a.l[8].SK, 512);
            a = pair(M, 4096, 4, 1024, 4096, 5120, K2, &g);
            WANT("one rank's half of them", tf_ds_card_pair_ok(&a) && g > 0, 1);
            if (M == 2) printf("K2 %d: one rank's wo_b splits are %d columns\n", K2, a.l[4].K / a.l[4].SK);
        }
    }
    tf_ds_card_pair_args a = pair(2, 4096, 1, 640, 640, 128, 10, &g);
    WANT("the review's 640 x 128 reader has 160-column splits", a.l[1].K / a.l[1].SK, 160);
    WANT("and is refused", tf_ds_card_pair_ok(&a), 0);
#define BAD(what, change) a = pair(2, 4096, 8, 1024, 8192, 5120, 10, &g); change; WANT(what, tf_ds_card_pair_ok(&a), 0)
    BAD("a column block missing", a.l[7].roff = 6144);
    BAD("a writer without split partials", a.l[3].SK = 1);
    BAD("a writer that does not rotate", a.l[3].rsuh = 0);
    BAD("another buffer", a.l[3].rxh += 8);
    BAD("another row stride", a.l[3].ldr = 8320);
    BAD("another K2", a.l[3].stride_k = 32 * 12);
    WANT("K 5128", linear(1, 5128, 1280, 1280, 4096, 0, 0), 0);
    WANT("N 1300", linear(1, 5120, 1300, 1300, 4096, 0, 0), 0);
    WANT("17 rows", linear(17, 5120, 1280, 1280, 4096, 0, 0), 0);
    WANT("fp32 rows 1281 apart", linear(2, 5120, 1280, 1281, 4096, 0, 0), 0);
    WANT("fp32 y at 8 bytes", linear(1, 5120, 1280, 1280, 4104, 0, 0), 0);
    WANT("heads of 64, 32 rotary", linear(2, 512, 128, 128, 4096, 64, 32), 1);
    WANT("heads of 66", linear(2, 512, 128, 128, 4096, 66, 32), 2);
    WANT("rotation of K 144", rot(1, 144, 144, 4096), 0);
    WANT("rotation of rows 129 apart", rot(2, 128, 129, 4096), 0);
    WANT("rotation of fp32 rows at 4 bytes", rot(1, 128, 128, 4100), 0);
    printf("plan   %d failures\n", bad);
    return bad != 0;
}
