/* What rounds.py hands to rounds.cpp: device addresses of the real weights and pools. Plain C (cuda.structs reads it too). */
#ifndef ROUNDS_H
#define ROUNDS_H
#include <stdint.h>
typedef struct { uint64_t T, suh, svh; int32_t K, N, K2, pad0; } rl_lin;
typedef struct {
    rl_lin wqa, wkv, cwkv, cgate, wqb, iwqb, iwk, woa[8], wob, w1, w3, w2, eng;
    uint64_t an, fn_a, sc_a, ba_a, fnw, fn_f, sc_f, ba_f, qn, kvn, cn, ikn, sink, woa_suh, gate, bias, wproj, qk;
    uint64_t ring, codes, scales, ikeys, iscales, raw_kv, raw_sc; /* the pools are those of the layer's kv source */
    int32_t l, ratio, src, index;
} rl_layer;
typedef struct {
    rl_lin head;
    uint64_t head_nw, cosp, sinp, cosc, sinc;
    int32_t ctx, p0; /* active positions; the first row's position */
} rl_glob;
#endif
