/* What rounds.py hands to rounds.cpp: device addresses of the real weights and pools, and what a round's test does. Plain C
 * (cuda.structs reads it too). */
#ifndef ROUNDS_H
#define ROUNDS_H
#include <stdint.h>
typedef struct { uint64_t T, suh, svh; int32_t K, N, K2, pad0; } rl_lin;
typedef struct {
    rl_lin wqa, wkv, cwkv, cgate, wqb, iwqb, iwk, woa[8], wob, w1, w3, w2, eng;
    uint64_t an, fn_a, sc_a, ba_a, fnw, fn_f, sc_f, ba_f, qn, kvn, cn, ikn, sink, woa_suh, gate, bias, wproj, qk;
    uint64_t ring, codes, scales, ikeys, iscales, raw_kv, raw_sc; /* row 0 of slot 0 and of the pool; the pools are those of the layer's kv source */
    int32_t l, ratio, src, index;
} rl_layer;
typedef struct {
    rl_lin head;
    uint64_t head_nw, cosp, sinp, cosc, sinc;
    int32_t max_bucket, pad0; /* the deepest bucket the scratch must hold */
} rl_glob;
/* who plays the other writers */
#define RL_FREE 0  /* every flag of theirs is up before the round: the card's own time */
#define RL_TIMED 1 /* the iGPU answers after gate 1's measured times; the sums are the constant part, in place before the round */
#define RL_REAL 2  /* rank 0's iGPU, the link's sender and receiver with rank 1 as threads: sums made from the x, picks and weights they read */
typedef struct {
    int32_t host;
    int32_t engram, taps, head; /* the round runs those layers; head: the head, inside the round, by desc.head */
    int32_t bare;               /* 1: the round starts with the embedding done and the glue in place, as gate 1 and the kit time it */
    int32_t early;              /* 1: an Engram layer's projection goes in before the wait for the layer before's sum */
    int32_t fifo;               /* RL_TIMED: the iGPU serves A0, B0, A1, .. (its one stream), not whichever is ready */
    int32_t land_after;         /* the Engram rows are landed by the launching thread after its last launch */
    int32_t delay_us;           /* RL_REAL: a random wait up to this before every host step, and as often inside its copies */
    int32_t card_delay_us;      /* the same on the card's streams, before every 4th launch group */
    int32_t seed;
    int32_t withhold, w_group, w_layer; /* TF_DS_CARD_AT_*: this one flag is never raised (engram: w_layer 0 or 1) */
    int32_t broken;             /* controls: 1 the second group is queued first, no event; 2 no event; 3 both groups on one part / cnt; 4 R1 raised before its
                                   data; 5 RET raised before its data; 6 the iGPU reads x again after RET; 7 taps' flag raised before the taps;
                                   8 the event recorded before the first group's compressor, which starts 2 ms late; 9 only the 2 ms: a right round */
    int32_t pad0;
    double wait_ms;
} rl_opts;
typedef struct {
    double us, submit_us, stage_us, idle_us;
    int32_t launches, launches0; /* all; the first stream's */
    int32_t err0, err1;          /* the index's err words */
    int32_t reread;              /* broken 6: values of x that had changed */
    int32_t failed;              /* the card's link state */
    uint32_t why[4], epoch[4];   /* the fault lines */
    uint32_t round, pad0;
} rl_res;
#endif
