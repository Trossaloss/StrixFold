// Whole decode rounds on the card with its real link: stage A of the card port (out/egpu-port-20261229/PLAN.md item 8). The card's kernels
// in the launch order the engine's scheduler takes over (card/sched.zig), the slab (dsv41_card_slab.h) for everything that crosses, and host
// threads in the other writers' places: rank 0's iGPU, the link with rank 1, the host's Engram rows.
// The round is a tf_ds_card_slab_desc: up to 16 rows of several streams, each with its slot, base and end, in one or two groups.
// Host-only C++ on the driver API; rounds.py loads the weights and calls this. Every module is loaded in rl_init, before any launch can
// wait behind a poll, and nothing is allocated in a round.
// The timing's iGPU stand-in (tables, jitter, transfer terms) is gate 1's (W/out/egpu-20261225/gate1/chain.cu), unchanged.
#include <cuda.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include "dense.h"
#include "mix_abi.h"
#undef TF_DS_CARD_FN
#include "attn.h"
#include "route.h"
#include "index_abi.h"
#include "link.h"
#include "rounds.h"

#define CK(x) do { CUresult e_ = (x); if (e_) { const char* s_ = "?"; cuGetErrorName(e_, &s_); printf("ERR %s line %d\n", s_, __LINE__); fflush(stdout); exit(1); } } while (0)
#define OK(x) do { if (!(x)) { printf("REFUSED line %d: %s\n", __LINE__, #x); fflush(stdout); exit(1); } } while (0)
using clk = std::chrono::steady_clock;
static double now() { return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count(); }
typedef uint64_t P;
typedef tf_ds_card_slab_desc Desc;
static const int D = 5120, NL = 40, RING = 144, RAW = 64, F16 = TF_DS_CARD_F16, BF16 = TF_DS_CARD_BF16, F32 = TF_DS_CARD_F32;
static const float EPS = 1e-20f, HC_EPS = 1e-6f;

static int nlaunch = 0, SMS = 0;
static rl_opts O;
static CUstream S[2];
static CUevent kvev[NL];
static rl_layer W[NL];
static rl_glob GL;
static CUfunction f_site, f_row, f_coef, f_gate, f_embed, f_k10, f_k12, f_k16, f_p10, f_p12, f_rot, f_qkv, f_store, f_score, f_value, f_ropeqd, f_iscore, f_icand, f_isel, f_iwts, f_iota,
    f_lg, f_route, f_swi, f_argmax, f_topk, f_poll, f_publish, f_spans, f_delay;

// a group's rows of glue, uploaded in one copy: 16 lists of up to 16 int64 (gi: two lists)
enum Glue { G_IDS, G_POS, G_WBASE, G_WSLOT, G_CB1, G_VIS1, G_TGT1, G_GPOS1, G_CB2, G_VIS2, G_TGT2, G_GPOS2, G_RSLOT, G_GI, G_GI_, GLUE_N };
struct Grp {
    int R, start, cap, g; // cap: the rows its buffers hold
    P h0, pre0, h[2], pre[2], post, comb, part, cnt, G, xA, xa, xs, qa, ykv, ckv, cgate, qr, xq, xiq, q, iq, iq4, iw, lat, xik, ikp, ik, score, tmax, bmax, top, cblk, err, o, sc, xo, u, xb, at,
        xF, lg, pick, wts, gg, uu, xd, Z, cn, ctl, xh, logits, tok, cand, sel, sel2, xN, eg, xeg, yeg, taps, glue;
    int64_t* hglue; // pinned
    P gl(Glue k) const { return glue + (P)k * 16 * 8; }
    P pos; // = gl(G_POS)
    int span; // the most consecutive positions of one stream
};
static Grp G2[2];
static char* slab; // the slab, mapped by both sides
static P dslab, lstate;
static float* PART; // fp32 [16, D]: the routed sums' constant part
static uint16_t* EGROWS; // bf16 [2, 16, 6144]: what the host lands
static int nb1; // the round's bucket
static uint64_t ZB(int cap) { return (uint64_t)cap << 21; } // the dense kernels' split sums: 2 MiB a row
static uint64_t zmax = 0;
static int per_stream[2];
// a group's data in the slab; wide: an unsplit test round of more than 8 rows, which the slab's group has no room for, uses the first staging buffer
static struct { bool wide; uint32_t x, pick, wts, p1, sum; } LAY;

template <class... A> static void go(CUfunction f, CUstream s, unsigned gx, unsigned gy, unsigned gz, unsigned block, A... a) {
    void* pp[] = {(void*)&a...};
    CUresult q = cuLaunchKernel(f, gx, gy, gz, block, 1, 1, 0, s, pp, nullptr);
    if (q) { const char* n = "?"; cuGetErrorName(q, &n); printf("launch %d: %s grid %u %u %u block %u\n", nlaunch, n, gx, gy, gz, block); fflush(stdout); exit(1); }
    nlaunch++; per_stream[s == S[1]]++;
}
template <class A> static void god(CUfunction f, CUstream s, unsigned gx, int M, A& a, P ctl = 0) { // the dense kernels: dynamic shared memory
    void* pp[] = {(void*)&a, (void*)&ctl};
    CK(cuLaunchKernel(f, gx, 1, 1, TF_DS_CARD_DENSE_BLOCK, 1, 1, tf_ds_card_dense_smem(M), s, pp, nullptr));
    nlaunch++; per_stream[s == S[1]]++;
}
static uint64_t wait_ns() { return (uint64_t)(O.wait_ms * 1e6); }
static void poll(tf_ds_card_poll_args& p, CUstream s) { OK(tf_ds_card_poll_ok(&p)); go(f_poll, s, TF_DS_CARD_POLL_GRID, 1, 1, TF_DS_CARD_LINK_BLOCK, p); }
static bool withheld(uint32_t at, int g, int l) { return O.withhold == (int)at && O.w_group == g && O.w_layer == l; }
static void publish(tf_ds_card_publish_args& p, CUstream s, uint32_t at, int g, int l) {
    OK(tf_ds_card_publish_ok(&p));
    if (!withheld(at, g, l)) go(f_publish, s, tf_ds_card_publish_grid(&p), 1, 1, TF_DS_CARD_LINK_BLOCK, p);
}
static std::mt19937 cr(1);
static void stall(CUstream s) { if (cr() % 4 == 0) go(f_delay, s, 1, 1, 1, 32, (uint64_t)(cr() % (uint32_t)(O.card_delay_us * 1000))); }

struct It { const rl_lin* w; P xh; int64_t ldx; P y; int64_t ldy; int dt; P rcos, rsin; };
static void glin(Grp& a, CUstream s, std::initializer_list<It> v) { // a launch for each bit width
    int64_t co = 0; uint64_t z = a.Z;
    for (int k2 : {10, 12, 16}) {
        tf_ds_exl3_gargs g; memset(&g, 0, sizeof g); int grid = 0;
        for (auto& i : v) if (i.w->K2 == k2) {
            auto* l = tf_ds_card_glinear_add(&g, &grid, &z, a.R, i.w->K, i.w->N, k2, i.w->T, i.w->svh, i.xh, i.ldx, i.y, i.ldy, i.dt, a.cn + co);
            co += i.w->N / 128 * 4;
            if (i.rcos) { l->rcos = i.rcos; l->rsin = i.rsin; l->rpos = a.pos; l->rhd = 512; l->rrd = 64; }
        }
        if (!g.n) continue;
        OK(tf_ds_card_glinear_ok(&g) && z - a.Z <= ZB(a.cap) && co <= 65536); zmax = std::max(zmax, z - a.Z);
        god(k2 == 10 ? f_k10 : k2 == 12 ? f_k12 : f_k16, s, grid, a.R, g);
    }
}
static void rot(Grp& a, CUstream s, P x, int dt, const rl_lin& w, P xh) {
    tf_ds_exl3_rargs r; memset(&r, 0, sizeof r); int warps = 0;
    tf_ds_card_rot_add(&r, &warps, a.R, w.K, x, w.K, dt, w.suh, xh);
    OK(warps > 0);
    go(f_rot, s, (warps + 3) / 4, 1, 1, 128, r);
}
static void store(Grp& a, CUstream s, const rl_layer& w, P kv, P gate, int d, P norm, P lat, P codes, P scales) {
    const bool r2 = w.ratio == 2;
    tf_ds_card_kv_store_args k; memset(&k, 0, sizeof k);
    k.kv = kv; k.gate = gate; k.raw_kv = w.raw_kv; k.raw_score = w.raw_sc; k.rslot = a.gl(G_RSLOT); k.gi = a.gl(G_GI); k.w = norm; k.lat = lat; k.cos = GL.cosc; k.sin = GL.sinc;
    k.gpos = a.gl(r2 ? G_GPOS2 : G_GPOS1); k.codes = codes; k.scales = scales; k.target = a.gl(r2 ? G_TGT2 : G_TGT1); k.rows = a.R; k.d = d; k.flags = gate ? 2 : 0; k.eps = EPS;
    auto g = tf_ds_card_kv_store_grid(a.R, d);
    go(f_store, s, g.x, g.y, g.z, g.threads, k);
}

static tf_ds_card_hc_args hc(Grp& a, P nw, P out) {
    tf_ds_card_hc_args h; memset(&h, 0, sizeof h);
    h.post = a.post; h.comb = a.comb; h.nw = nw; h.out = out; h.eps = EPS; h.hc_eps = HC_EPS; h.rows = a.R; h.iters = 20;
    h.part = (O.broken == 3) ? G2[0].part : a.part; h.cnt = (O.broken == 3) ? G2[0].cnt : a.cnt;
    return h;
}

// the rows' Engram projection: no other launch of the round is read by it
static void engram_in(Grp& a, int l, uint32_t e, CUstream s) {
    const rl_layer& w = W[l];
    auto p = tf_ds_card_poll_engram(dslab, lstate, wait_ns(), e, a.g, l, l == 1 ? 0 : 1, a.start, a.R, a.eg);
    poll(p, s);
    rot(a, s, a.eg, BF16, w.eng, a.xeg);
    glin(a, s, {{&w.eng, a.xeg, 6144, a.yeg, 25600, BF16, 0, 0}});
}
static void layer(Grp& a, int k, int l, P& cur, uint32_t e, CUstream s, bool multi) {
    const rl_layer& w = W[l];
    const int R = a.R; const P rd = (P)R * D;
    const P cs = w.ratio ? GL.cosc : GL.cosp, sn = w.ratio ? GL.sinc : GL.sinp;
    // the attention site: the pending post, collapse, norm, rotations and the next coefficients
    bool post = l > 0;
    if (O.card_delay_us) stall(s);
    if (O.engram && w.eng.T) {
        if (!O.early) engram_in(a, l, e, s);
        tf_ds_card_engram_args g; memset(&g, 0, sizeof g);
        g.h = g.out = cur; g.kv = a.yeg; g.qk = w.qk; g.g[0] = a.G; g.g[1] = a.G + rd * 4; g.post = a.post; g.comb = a.comb; g.eps = EPS; g.rows = R; g.np = 2;
        OK(tf_ds_card_engram_ok(&g));
        go(f_gate, s, R, 1, 1, TF_DS_CARD_MIX_BLOCK, g);
        post = false;
    }
    {
        tf_ds_card_hc_args h = hc(a, w.an, a.xA);
        h.x = cur; h.fn = w.fn_a; h.scale = w.sc_a; h.base = w.ba_a; h.pre_in = l ? a.pre[0] : a.pre0; h.pre_out = a.pre[1];
        if (post) { h.np = 2; h.g[0] = a.G; h.g[1] = a.G + rd * 4; h.xo = cur == a.h[0] ? a.h[1] : a.h[0]; }
        if (O.taps && l >= NL - TF_DS_CARD_TAPS) { h.tap = a.taps + (l - (NL - TF_DS_CARD_TAPS)) * D * 2; h.tap_ld = TF_DS_CARD_TAPS * D; }
        const rl_lin* r[4] = {&w.wqa, &w.wkv, &w.cwkv, &w.cgate};
        for (int i = 0; i < 4; i++) if (r[i]->T) { h.rot_s[i] = r[i]->suh; h.rot_o[i] = a.xa + i * rd * 2; }
        OK(tf_ds_card_hc_ok(&h));
        go(f_site, s, tf_ds_card_hc_site_grid(R), 1, 1, TF_DS_CARD_MIX_BLOCK, h);
        if (post) cur = h.xo;
    }
    if (!w.src) glin(a, s, {{&w.wqa, a.xa, D, a.qa, 1280, BF16, 0, 0}, {&w.wkv, a.xa + rd * 2, D, a.ykv, 512, BF16, 0, 0}});
    else if (w.ratio == 1) glin(a, s, {{&w.wqa, a.xa, D, a.qa, 1280, BF16, 0, 0}, {&w.wkv, a.xa + rd * 2, D, a.ykv, 512, BF16, 0, 0}, {&w.cwkv, a.xa + 2 * rd * 2, D, a.ckv, 512, BF16, 0, 0}});
    else glin(a, s, {{&w.wqa, a.xa, D, a.qa, 1280, BF16, 0, 0}, {&w.wkv, a.xa + rd * 2, D, a.ykv, 512, BF16, 0, 0}, {&w.cwkv, a.xa + 2 * rd * 2, D, a.ckv, 512, F32, 0, 0},
                     {&w.cgate, a.xa + 3 * rd * 2, D, a.cgate, 512, F32, 0, 0}});
    if (multi && k > 0 && O.broken != 1 && O.broken != 2) CK(cuStreamWaitEvent(s, kvev[l], 0));
    {
        tf_ds_card_q_kv_norm_args n; memset(&n, 0, sizeof n);
        n.x = a.qa; n.w = w.qn; n.out = a.qr; n.s0 = w.wqb.suh; n.h0 = a.xq; if (w.index) { n.s1 = w.iwqb.suh; n.h1 = a.xiq; }
        n.y = a.ykv; n.wk = w.kvn; n.cos = cs; n.sin = sn; n.pos = a.pos; n.ring = w.ring; n.slots = a.gl(G_WSLOT); n.xs = 1280; n.rows = R; n.eps = EPS;
        OK(tf_ds_card_q_kv_norm_args_ok(&n));
        auto g = tf_ds_card_q_kv_norm_grid(R);
        go(f_qkv, s, g.x, g.y, g.z, g.threads, n);
    }
    if (O.broken == 8 && multi && k == 0) CK(cuEventRecord(kvev[l], s)); // the window's KV alone
    if (O.broken >= 8 && k == 0 && w.src) go(f_delay, s, 1, 1, 1, 32, (uint64_t)2000000);
    if (w.src) { // the compressed row and its index key, before the event: a later group's rows may pick them
        store(a, s, w, a.ckv, w.ratio == 2 ? a.cgate : 0, 512, w.cn, a.lat, w.codes, w.scales);
        rot(a, s, a.lat, BF16, w.iwk, a.xik);
        glin(a, s, {{&w.iwk, a.xik, 512, a.ikp, 128, BF16, 0, 0}});
        store(a, s, w, a.ikp, 0, 128, w.ikn, a.ik, w.ikeys, w.iscales);
    }
    if (O.broken != 8 && multi && k == 0) CK(cuEventRecord(kvev[l], s)); // covers the ring, the raw stores (a pair cut by the groups: B compresses it from A's even row), the pool and its keys
    if (w.index) glin(a, s, {{&w.wqb, a.xq, 1280, a.q, 32768, BF16, cs, sn}, {&w.iwqb, a.xiq, 1280, a.iq, 4096, BF16, 0, 0}});
    else glin(a, s, {{&w.wqb, a.xq, 1280, a.q, 32768, BF16, cs, sn}});
    if (w.index) {
        const int n = w.ratio == 2 ? nb1 / 2 : nb1;
        const P vis = a.gl(w.ratio == 2 ? G_VIS2 : G_VIS1);
        if (n <= 512 && l != 20) go(f_iota, s, (n + 255) / 256, R, 1, 256, vis, a.top, n); // every visible key: no scores
        else {
        tf_ds_card_rope_qd_args r; memset(&r, 0, sizeof r);
        r.x = a.iq; r.out = a.iq4; r.cos = cs; r.sin = sn; r.pos = a.pos; r.rows = R;
        auto g = tf_ds_card_rope_qd_grid(R);
        go(f_ropeqd, s, g.x, g.y, g.z, g.threads, r);
        go(f_iwts, s, R, 4, 1, 256, a.xA, (int64_t)D, w.wproj, a.iw, 0.015625f);
        const bool pool = l > 20 && n > 8 * TF_DS_CARD_INDEX_POOL; // layer 20's blocks alone; below, they hold every visible key
        tf_ds_card_index_args i; memset(&i, 0, sizeof i);
        i.q = a.iq4; i.k = w.ikeys; i.ks = w.iscales; i.w = a.iw; i.vis = vis; i.base = a.gl(w.ratio == 2 ? G_CB2 : G_CB1); i.out = a.score; i.tmax = a.tmax; i.bmax = l == 20 ? a.bmax : 0; i.cblk = pool ? a.cblk : 0; i.err = a.err;
        i.rows = R; i.n = n; i.rb = n <= 16384 ? 1 : n <= 65536 ? 2 : 4;
        if (pool) go(f_icand, s, 64, R, 1, 128, i);
        else go(f_iscore, s, std::min(2 * SMS, (n + 255) / 256), (R + i.rb - 1) / i.rb, 1, 128, i);
        tf_ds_card_index_select_args t; memset(&t, 0, sizeof t);
        t.score = a.score; t.tmax = a.tmax; t.bmax = i.bmax; t.vis = vis; t.cblk = i.cblk; t.out = a.top; t.pool = l == 20 ? a.cblk : 0; t.rows = R; t.n = n; t.k = 512;
        go(f_isel, s, t.pool ? 2 * R : R, 1, 1, 1024, t);
        }
    }
    {
        tf_ds_card_attn_args t; memset(&t, 0, sizeof t);
        t.q = a.q; t.ring = w.ring; t.pos = a.pos; t.sink = w.sink; t.scores = a.sc; t.out = a.o; t.rbase = a.gl(G_WBASE); t.cos = cs; t.sin = sn; t.suh = w.woa_suh; t.xh = a.xo;
        if (w.ratio) { t.codes = w.codes; t.scales = w.scales; t.idx = a.top; t.n_idx = 512; t.cbase = a.gl(w.ratio == 2 ? G_CB2 : G_CB1); }
        t.rows = R; t.heads = 64; t.ring_size = 144; t.gh = 8; t.flags = 1; t.scale = 0.04419417382415922f;
        OK(tf_ds_card_attn_args_ok(&t, a.span));
        auto g = tf_ds_card_attn_score_grid(R, 64, t.n_idx);
        go(f_score, s, g.x, g.y, g.z, g.threads, t);
        g = tf_ds_card_attn_value_grid(R, 64);
        go(f_value, s, g.x, g.y, g.z, g.threads, t);
    }
    {
        tf_ds_card_pair_args p; memset(&p, 0, sizeof p); int grid = 0; uint64_t z = a.Z; P co = a.cn;
        for (int i = 0; i < 8; i++) {
            const rl_lin& v = w.woa[i];
            auto* q = tf_ds_card_pair_add(&p, &grid, &z, R, v.K, v.N, v.K2, v.T, v.svh, a.xo + (P)i * R * 8192, 4096, a.u + i * 2048, 8192, BF16, co);
            q->rsuh = w.wob.suh; q->rxh = a.xb; q->ldr = 8192; q->roff = i * 1024; co += v.N / 128 * 4;
        }
        tf_ds_card_pair_add(&p, &grid, &z, R, w.wob.K, w.wob.N, w.wob.K2, w.wob.T, w.wob.svh, a.xb, 8192, a.at, D, F32, co);
        OK(tf_ds_card_pair_ok(&p) && z - a.Z <= ZB(a.cap)); zmax = std::max(zmax, z - a.Z);
        god(w.wob.K2 == 10 ? f_p10 : f_p12, s, grid, R, p, a.ctl);
    }
    const P h2 = l == 0 ? a.h[0] : cur == a.h[0] ? a.h[1] : a.h[0];
    tf_ds_card_hc_args h = hc(a, w.fnw, a.xF);
    h.fn = w.fn_f; h.scale = w.sc_f; h.base = w.ba_f; h.pre_in = a.pre[1]; h.pre_out = a.pre[0]; h.xo = h2;
    h.x = cur; h.np = 1; h.g[0] = a.at; h.rot_s[0] = w.w1.suh; h.rot_o[0] = a.xs; h.rot_s[1] = w.w3.suh; h.rot_o[1] = a.xs + rd * 2;
    OK(tf_ds_card_hc_ok(&h));
    go(f_row, s, tf_ds_card_hc_row_grid(R), 1, 1, TF_DS_CARD_MIX_BLOCK, h);
    cur = h2;
    {
        tf_ds_card_gate_logits_args t; memset(&t, 0, sizeof t);
        t.x = a.xF; t.w = w.gate; t.lg = a.lg; t.xs = D; t.rows = R;
        OK(tf_ds_card_gate_logits_ok(&t));
        go(f_lg, s, 384, (R + 3) / 4, 1, TF_DS_CARD_GATE_LOGITS_BLOCK, t);
        tf_ds_card_route_parts_args r; memset(&r, 0, sizeof r);
        r.s = a.lg; r.bias = w.bias; r.pick = a.pick; r.wts = a.wts; r.scale = 1.5f; r.shared_id = 384; r.ne = 384; r.topk = r.slots = TF_DS_CARD_SLOTS;
        OK(tf_ds_card_route_parts_ok(&r));
        go(f_route, s, R, 1, 1, TF_DS_CARD_ROUTE_PARTS_BLOCK, r);
    }
    {
        auto p = tf_ds_card_publish_x(dslab, lstate, e, a.g, l, R, a.xF, a.pick, a.wts);
        if (LAY.wide) { p.part[0].dst = LAY.x; p.part[1].dst = LAY.pick; p.part[2].dst = LAY.wts; }
        publish(p, s, TF_DS_CARD_AT_PUB, a.g, l);
    }
    // what the experts' time covers: the next coefficients and the shared expert
    h.x = h2; h.np = 0; h.g[0] = 0;
    OK(tf_ds_card_hc_ok(&h));
    go(f_coef, s, tf_ds_card_hc_coef_grid(R), 1, 1, TF_DS_CARD_MIX_BLOCK, h);
    glin(a, s, {{&w.w1, a.xs, D, a.gg, 2304, F32, 0, 0}, {&w.w3, a.xs + rd * 2, D, a.uu, 2304, F32, 0, 0}});
    {
        tf_ds_card_swiglu_args t; memset(&t, 0, sizeof t);
        t.g = a.gg; t.u = a.uu; t.suh = w.w2.suh; t.h = a.xd; t.ld = t.ldh = t.width = 2304; t.rows = R; t.limit = 10.f;
        OK(tf_ds_card_swiglu_rot_ok(&t));
        go(f_swi, s, tf_ds_card_swiglu_rot_grid(R, 2304), 1, 1, TF_DS_CARD_SWIGLU_BLOCK, t);
    }
    glin(a, s, {{&w.w2, a.xd, 2304, a.G + rd * 4, D, F32, 0, 0}});
}

// the last post, collapse and norm, both vocabulary halves, the descriptor's output, all on the group's stream
static void head_launch(Grp& a, P cur, CUstream s, uint32_t mode, int want) {
    tf_ds_card_hc_args h = hc(a, GL.head_nw, a.xN);
    h.x = cur; h.xo = cur == a.h[0] ? a.h[1] : a.h[0]; h.np = 2; h.g[0] = a.G; h.g[1] = a.G + (P)a.R * D * 4; h.pre_in = a.pre[0]; h.rot_s[0] = GL.head.suh; h.rot_o[0] = a.xh;
    OK(tf_ds_card_hc_ok(&h));
    go(f_row, s, tf_ds_card_hc_row_grid(a.R), 1, 1, TF_DS_CARD_MIX_BLOCK, h);
    glin(a, s, {{&GL.head, a.xh, D, a.logits, TF_DS_CARD_VOCAB, F32, 0, 0}});
    if (mode == 1) {
        tf_ds_card_head_argmax_args t; memset(&t, 0, sizeof t);
        t.logits = a.logits; t.out = a.tok; t.scratch = a.sel; t.ld = t.n = TF_DS_CARD_VOCAB; t.rows = a.R;
        OK(tf_ds_card_head_argmax_ok(&t));
        go(f_argmax, s, tf_ds_card_head_tiles(TF_DS_CARD_VOCAB), a.R, 1, TF_DS_CARD_HEAD_ARGMAX_BLOCK, t);
    } else if (mode == 3) {
        tf_ds_card_head_topk_args t; memset(&t, 0, sizeof t);
        t.logits = a.logits; t.out = a.cand; t.scratch = a.sel2; t.ld = t.n = TF_DS_CARD_VOCAB; t.stride = TF_DS_CARD_CAND_STRIDE; t.rows = a.R; t.want = want; t.first = 1;
        OK(tf_ds_card_head_topk_ok(&t));
        go(f_topk, s, tf_ds_card_head_tiles(TF_DS_CARD_VOCAB), a.R, 1, TF_DS_CARD_HEAD_TOPK_BLOCK, t);
    }
}

// ---- iGPU + gather stand-in (us), sim.py's measured tables: gate 1's, unchanged
static double interp(const std::vector<std::pair<double,double>>&t,double r){ size_t i=1; while(i+1<t.size()&&t[i].first<r) i++; auto a=t[i-1],b=t[i]; return a.second+(b.second-a.second)*(r-a.first)/(b.first-a.first); }
static double Ex(int r){ static std::vector<std::pair<double,double>> f3={{1,245},{2,357},{3,469},{4,582},{5,686},{6,791},{8,1001},{12,1420}},f2={{1,217},{2,324},{3,430},{4,537},{5,636},{6,736},{8,935},{12,1334}}; return (33*interp(f3,r)+7*interp(f2,r))/40-11.06e3/215; }
static double Gx(int r){ static std::vector<std::pair<double,double>> g={{1,21},{2,25},{3,30},{4,38},{6,52},{8,89},{11,125}}; return interp(g,r); }
static double PCIE=6.6, X16=22, EXTRA_HS=0,JIT=0,ESC=1,GSC=1; static std::mt19937 jr(5); static double J(double x){ if(JIT<=0) return x; std::normal_distribution<double> n(1,JIT); return x*std::max(n(jr),.8); }

// ---- the host's side of the slab: slab.zig's raise, isUp, fail and failed
template <class T> static T* at(uint64_t off) { return reinterpret_cast<T*>(slab + off); }
static uint32_t load(uint64_t off) { return __atomic_load_n(at<uint32_t>(off), __ATOMIC_ACQUIRE); }
static void raise_flag(uint32_t off, int g, int i, uint32_t e) { __atomic_store_n(at<uint32_t>(tf_ds_card_flag_at(off, g, i)), e, __ATOMIC_RELEASE); }
static bool failed() { uint32_t w = 0; for (int i = 0; i < 4; i++) w |= load(TF_DS_CARD_FAULT_OFF + 64 * i); return w != 0; }
static void fail(int by, uint32_t word, uint32_t e) {
    auto* f = at<tf_ds_card_slab_fault>(TF_DS_CARD_FAULT_OFF + 64 * (by - 1));
    if (f->why) return;
    f->epoch = e; __atomic_store_n(&f->why, word, __ATOMIC_RELEASE);
}
static bool host_wait(int by, uint32_t kind, uint32_t off, int g, int i, int l, uint32_t e) { // whether the flag came up in time
    const double end = now() + O.wait_ms * 1e3;
    for (uint32_t turn = 1;; turn++) {
        if (tf_ds_card_reached(load(tf_ds_card_flag_at(off, g, i)), e)) return true;
        if (turn % 64 == 0) {
            const uint32_t why = failed() ? TF_DS_CARD_WHY_STOPPED : now() > end ? TF_DS_CARD_WHY_TIMEOUT : 0;
            if (why) { fail(by, tf_ds_card_fault(why, kind, g, l), e); return false; }
        }
        _mm_pause();
    }
}
struct Rng { std::mt19937 r; void nap() { if (!O.delay_us) return; const double t = now() + (r() % 4 == 0 ? r() % (O.delay_us + 1) : 0); while (now() < t) _mm_pause(); } };
static void copy(void* to, const void* from, size_t n, Rng& r) { // in pieces, with naps between them: what is overwritten meanwhile shows
    const size_t step = O.delay_us ? (n + 3) / 4 + 63 & ~(size_t)63 : n;
    for (size_t i = 0; i < n; i += step) { r.nap(); memcpy((char*)to + i, (const char*)from + i, std::min(step, n - i)); }
}
static float bf(uint16_t v) { uint32_t b = (uint32_t)v << 16; float f; memcpy(&f, &b, 4); return f; }

// RL_REAL's arithmetic: a rank's routed partial from the x, picks and weights it read (rows of the round from `start`)
struct Msg { int g, l, R, start; std::vector<uint16_t> x; std::vector<int32_t> pick; std::vector<float> wts; };
static void partial(const Msg& m, int rank, std::vector<float>& out) {
    out.resize((size_t)m.R * D);
    for (int r = 0; r < m.R; r++) {
        const uint16_t* x = &m.x[(size_t)r * D]; const float* p = PART + (size_t)(m.start + r) * D; float* o = &out[(size_t)r * D];
        float w[6]; for (int j = 0; j < 6; j++) { const int id = m.pick[r * 6 + j]; w[j] = m.wts[r * 6 + j] * (float)((id * 37 + rank * 11 + m.l) % 64 - 32) * .004f; }
        if (rank == 0) for (int i = 0; i < D; i++) o[i] = p[i] * .5f + bf(x[i]) * w[i % 6];
        else for (int i = 0; i < D; i++) o[i] = p[D - 1 - i] * .25f + bf(x[(i + 1031) % D]) * w[(i + 1) % 6];
    }
}
static Msg read_x(int g, int l, Rng& r) {
    Msg m; m.g = g; m.l = l; m.R = G2[g].R; m.start = G2[g].start; m.x.resize((size_t)m.R * D); m.pick.resize(m.R * 6); m.wts.resize(m.R * 6);
    const uint32_t o = g * TF_DS_CARD_X_STEP;
    copy(m.x.data(), at<char>(LAY.x + o), m.x.size() * 2, r); copy(m.pick.data(), at<char>(LAY.pick + o), m.pick.size() * 4, r); copy(m.wts.data(), at<char>(LAY.wts + o), m.wts.size() * 4, r);
    return m;
}
static std::atomic<int> reread;
static std::vector<char> TAIL(16 * (TF_DS_CARD_TAPS * D * 2 + TF_DS_CARD_CAND_STRIDE)); // what the tail read when the flags were up: taps, then the head's rows (tokens or candidates)
static void igpu_real(int n, uint32_t e, uint32_t head) { // igpu.queue: take, experts, give for A0, B0, A1, .. on one stream, then tail
    Rng r{std::mt19937(O.seed * 7 + 1)}; std::vector<float> own;
    for (int l = 0; l < NL; l++) for (int g = 0; g < n; g++) {
        if (!host_wait(TF_DS_CARD_BY_IGPU, TF_DS_CARD_AT_PUB, TF_DS_CARD_PUB_OFF, g, l, l, e)) return;
        Msg m = read_x(g, l, r); r.nap(); partial(m, 0, own);
        if (!host_wait(TF_DS_CARD_BY_IGPU, TF_DS_CARD_AT_R1, TF_DS_CARD_R1_OFF, g, l, l, e)) return;
        r.nap(); const float* p1 = at<float>(LAY.p1 + g * TF_DS_CARD_P_STEP);
        for (size_t i = 0; i < own.size(); i++) { if (i == own.size() / 2) r.nap(); own[i] += p1[i]; }
        if (O.broken == 5) raise_flag(TF_DS_CARD_RET_OFF, g, l, e);
        copy(at<char>(LAY.sum + g * TF_DS_CARD_P_STEP), own.data(), own.size() * 4, r); r.nap();
        if (!withheld(TF_DS_CARD_AT_RET, g, l)) raise_flag(TF_DS_CARD_RET_OFF, g, l, e);
        if (O.broken == 6) { const double t = now() + 300; while (now() < t) _mm_pause(); Msg q = read_x(g, l, r); int c = 0; for (size_t i = 0; i < q.x.size(); i++) c += q.x[i] != m.x[i]; reread += c; }
    }
    for (int g = 0; g < n; g++) {
        if (O.taps && !host_wait(TF_DS_CARD_BY_IGPU, TF_DS_CARD_AT_TAPS, TF_DS_CARD_TAPSF_OFF, g, 0, 0, e)) return;
        const size_t t = TF_DS_CARD_TAPS * D * 2, from = G2[g].start, rows = G2[g].R;
        if (O.taps) memcpy(&TAIL[from * t], at<char>(TF_DS_CARD_TAPS_OFF + from * t), rows * t);
        if (O.head && !host_wait(TF_DS_CARD_BY_IGPU, TF_DS_CARD_AT_HEAD, TF_DS_CARD_HEADF_OFF, g, 0, 0, e)) return;
        const size_t h = head == 1 ? 4 : TF_DS_CARD_CAND_STRIDE;
        if (O.head && head) memcpy(&TAIL[16 * t + from * h], at<char>((head == 1 ? TF_DS_CARD_TOK_OFF : TF_DS_CARD_CAND_OFF) + from * h), rows * h);
    }
}
struct Wire { std::mutex m; std::condition_variable c; std::deque<Msg> q; bool end = false; };
static void link_send(int n, uint32_t e, Wire& w) { // slab.toRank1's order; rank 1's receiver is the queue
    Rng r{std::mt19937(O.seed * 7 + 2)};
    auto done = [&] { std::lock_guard<std::mutex> k(w.m); w.end = true; w.c.notify_all(); };
    for (int l = 0; l < NL; l++) for (int g = 0; g < n; g++) {
        if (!host_wait(TF_DS_CARD_BY_LINK, TF_DS_CARD_AT_PUB, TF_DS_CARD_PUB_OFF, g, l, l, e)) return done();
        r.nap(); Msg m = read_x(g, l, r);
        { std::lock_guard<std::mutex> k(w.m); w.q.push_back(std::move(m)); } w.c.notify_all();
    }
    done();
    for (int g = 0; g < n && O.taps; g++) if (!host_wait(TF_DS_CARD_BY_LINK, TF_DS_CARD_AT_TAPS, TF_DS_CARD_TAPSF_OFF, g, 0, 0, e)) return;
}
static void link_receive(uint32_t e, Wire& w) { // rank 1 and the way back: its partial, in the order the x were sent
    Rng r{std::mt19937(O.seed * 7 + 3)}; std::vector<float> p;
    for (;;) {
        Msg m;
        { std::unique_lock<std::mutex> k(w.m); w.c.wait(k, [&] { return !w.q.empty() || w.end; }); if (w.q.empty()) return; m = std::move(w.q.front()); w.q.pop_front(); }
        partial(m, 1, p); r.nap();
        if (O.broken == 4) { raise_flag(TF_DS_CARD_R1_OFF, m.g, m.l, e); r.nap(); }
        copy(at<char>(LAY.p1 + m.g * TF_DS_CARD_P_STEP), p.data(), p.size() * 4, r); r.nap();
        if (!withheld(TF_DS_CARD_AT_R1, m.g, m.l)) raise_flag(TF_DS_CARD_R1_OFF, m.g, m.l, e);
    }
}
static void land(uint32_t e, int rows, bool slow) { // the host's Engram rows, both layers'
    Rng r{std::mt19937(O.seed * 7 + 4)};
    for (int j = 0; j < 2; j++) {
        if (slow) { r.nap(); r.nap(); }
        copy(at<char>(TF_DS_CARD_ENGRAM_OFF + j * TF_DS_CARD_ENGRAM_STEP), EGROWS + (size_t)j * 16 * 6144, (size_t)rows * 6144 * 2, r);
        if (!withheld(TF_DS_CARD_AT_ENGRAM, 0, j)) raise_flag(TF_DS_CARD_ENGRAMF_OFF, 0, j, e);
    }
}

struct Res { double us, stage, istall; int launches; double submit; };
static uint32_t epoch = 0;
static P last_h[2];

static void glue(Grp& a, const Desc& d) { // round.zig's setGlue, from the descriptor
    int64_t* v = a.hglue; memset(v, 0, GLUE_N * 16 * 8); a.span = 1;
    for (int i = 0; i < a.R; i++) {
        const int r = a.start + i; const int64_t p = d.pos[r], b = d.base[r], sl = d.slot[r], gr = p / 2, cb2 = b / 2;
        auto set = [&](Glue k, int64_t x) { v[k * 16 + i] = x; };
        set(G_IDS, r); // the slab's embedding rows are the round's, in order
        set(G_POS, p); set(G_WBASE, sl * RING); set(G_WSLOT, sl * RING + p % RING);
        set(G_CB1, b); set(G_TGT1, b + p); set(G_GPOS1, p); set(G_VIS1, p + 1);
        set(G_CB2, cb2); set(G_TGT2, p % 2 ? cb2 + gr : d.end[r] / 2 - 1); set(G_GPOS2, gr * 2); set(G_VIS2, (p + 1) / 2); // an open pair: the extent's last row
        set(G_RSLOT, sl * RAW + p % RAW); v[G_GI * 16 + 2 * i] = sl * RAW + gr * 2 % RAW; v[G_GI * 16 + 2 * i + 1] = sl * RAW + (gr * 2 + 1) % RAW;
        for (int j = 0; j <= i; j++) if (d.slot[a.start + j] == sl) a.span = std::max(a.span, (int)(p - d.pos[a.start + j]) + 1);
    }
}
static void embed(Grp& a, CUstream s) {
    tf_ds_card_embed_args b; memset(&b, 0, sizeof b);
    b.emb = dslab + TF_DS_CARD_EMB_OFF; b.ids = a.gl(G_IDS); b.h = a.h0; b.pre = a.pre0; b.rows = a.R;
    OK(tf_ds_card_embed_ok(&b));
    go(f_embed, s, tf_ds_card_hc_post_grid(a.R), 1, 1, TF_DS_CARD_MIX_BLOCK, b);
}
// one verify round of the descriptor; every flag, wait and byte between the card and the others goes through the slab
static Res round_(Desc d) {
    const int n = d.groups; const bool live = O.host == RL_TIMED, real = O.host == RL_REAL; const uint32_t e = ++epoch;
    CK(cuCtxSynchronize());
    LAY = {d.count[0] > TF_DS_CARD_GROUP_ROWS, TF_DS_CARD_X_OFF, TF_DS_CARD_PICK_OFF, TF_DS_CARD_WTS_OFF, TF_DS_CARD_P1_OFF, TF_DS_CARD_SUM_OFF};
    if (LAY.wide) { const uint32_t o = TF_DS_CARD_STATE_OFF; OK(n == 1); LAY = {true, o, o + 0x40000, o + 0x40400, o + 0x80000, o + 0x100000}; }
    nb1 = d.bucket; OK(nb1 >= 1024 && nb1 <= GL.max_bucket);
    Grp* g[2] = {&G2[0], &G2[1]};
    for (int k = 0; k < n; k++) { Grp& a = *g[k]; a.R = d.count[k]; a.start = d.start[k]; OK(a.R >= 1 && a.R <= a.cap); glue(a, d); }
    if (!real) for (int k = 0; k < n; k++) memcpy(at<char>(LAY.sum + k * TF_DS_CARD_P_STEP), PART + (size_t)g[k]->start * D, (size_t)g[k]->R * D * 4);
    if (!real && O.engram) for (int j = 0; j < 2; j++) memcpy(at<char>(TF_DS_CARD_ENGRAM_OFF + j * TF_DS_CARD_ENGRAM_STEP), EGROWS + (size_t)j * 16 * 6144, (size_t)d.rows * 6144 * 2);
    d.epoch = 0; *at<Desc>(TF_DS_CARD_DESC_OFF) = d; __atomic_store_n(at<uint32_t>(TF_DS_CARD_DESC_OFF), e, __ATOMIC_RELEASE);
    auto start = [&](int k) { CK(cuMemcpyHtoDAsync(g[k]->glue, g[k]->hglue, GLUE_N * 16 * 8, S[k])); embed(*g[k], S[k]); };
    if (O.bare) { for (int k = 0; k < n; k++) start(k); CK(cuCtxSynchronize()); }
    if (O.host == RL_FREE) for (int k = 0; k < n; k++) for (int l = 0; l < NL; l++) raise_flag(TF_DS_CARD_RET_OFF, k, l, e);
    if (!real && O.engram) for (int j = 0; j < 2; j++) raise_flag(TF_DS_CARD_ENGRAMF_OFF, 0, j, e);
    nlaunch = per_stream[0] = per_stream[1] = 0; reread = 0;
    std::vector<std::vector<double>> seen(n, std::vector<double>(NL, 0)), given(n, std::vector<double>(NL, 0)); double idle = 0; std::atomic<bool> stop{false};
    std::vector<std::thread> th; Wire wire;
    if (real) {
        th.emplace_back(igpu_real, n, e, d.head); th.emplace_back(link_send, n, e, std::ref(wire)); th.emplace_back(link_receive, e, std::ref(wire));
        if (O.engram && !O.land_after) th.emplace_back(land, e, (int)d.rows, true);
    }
    // gate 1's stand-in, its flags the slab's. fifo: a group's turn comes only after the other's, as on the iGPU's one stream
    if (live) th.emplace_back([&]{ std::vector<int> l(n,0); std::vector<double> due(n,0); std::vector<int> st(n,0); double freeat=0; int left=n*NL, turn=0; std::vector<double> ready(n,0);
      while(left&&!stop){ double t=now(); for(int k=0;k<n;k++){ if(l[k]>=NL) continue; int R=g[k]->R; if(st[k]==0){ if(tf_ds_card_reached(load(tf_ds_card_flag_at(TF_DS_CARD_PUB_OFF,k,l[k])),e)){ seen[k][l[k]]=t; ready[k]=t+EXTRA_HS+R*10.240*(1/PCIE-1/X16)+J(.8*Gx(R)*GSC); st[k]=1; } }
            else if(st[k]==1){ if(t>=ready[k]&&t>=freeat&&(!O.fifo||turn==k)){ bool first=true; if(!O.fifo) for(int j=0;j<n;j++) if(j!=k&&st[j]==1&&ready[j]<ready[k]) first=false; if(first){ double b=std::max(ready[k],freeat); if(freeat>0) idle+=b-freeat; freeat=b+5+J(Ex(R)*ESC); due[k]=freeat+J(Gx(R)*GSC)+R*20.480*std::max(0.,1/PCIE-1/6.0)+EXTRA_HS+4; st[k]=2; turn=(k+1)%n; } } }
            else if(t>=due[k]){ raise_flag(TF_DS_CARD_RET_OFF,k,l[k],e); given[k][l[k]]=t; l[k]++; st[k]=0; left--; } } _mm_pause(); } });
    const double t0 = now(); P cur[2] = {G2[0].h0, G2[1].h0};
    if (!O.bare) for (int k = 0; k < n; k++) start(k);
    for (int l = 0; l <= NL; l++) for (int i = 0; i < n; i++) {
        const int k = O.broken == 1 ? n - 1 - i : i; Grp& a = *g[k]; CUstream s = S[k];
        if (l < NL && O.early && O.engram && W[l].eng.T) engram_in(a, l, e, s);
        if (l > 0) { auto p = tf_ds_card_poll_sum(dslab, lstate, wait_ns(), e, k, l - 1, a.R, a.G); if (LAY.wide) p.src = LAY.sum; poll(p, s); }
        if (l < NL) { layer(a, k, l, cur[k], e, s, n > 1); if (l < NL - 1 || !O.taps) continue; }
        if (l == NL - 1) { // while the last experts run
            auto p = tf_ds_card_publish_taps(dslab, lstate, e, k, a.start, a.R, a.taps);
            if (O.broken == 7) { auto q = p; q.part[0].bytes = 16; publish(q, s, TF_DS_CARD_AT_TAPS, k, 0); go(f_delay, s, 1, 1, 1, 32, (uint64_t)20000000); }
            publish(p, s, TF_DS_CARD_AT_TAPS, k, 0);
        } else if (O.head) {
            head_launch(a, cur[k], s, d.head, d.want);
            auto p = tf_ds_card_publish_head(dslab, lstate, e, k, a.start, a.R, d.head, d.head == 0 ? a.logits : d.head == 1 ? a.tok : a.cand); publish(p, s, TF_DS_CARD_AT_HEAD, k, 0);
        }
    }
    const double sub = now() - t0;
    if (real && O.engram && O.land_after) land(e, d.rows, false);
    CK(cuCtxSynchronize()); const double t1 = now(); stop = true; for (auto& t : th) t.join();
    for (int k = 0; k < n; k++) last_h[k] = cur[k];
    double st = 0; int m = 0; for (int k = 0; k < n; k++) for (int l = 0; l + 1 < NL; l++) if (live) { st += seen[k][l + 1] - given[k][l]; m++; }
    return {t1 - t0, m ? st / m : 0, idle, nlaunch, sub};
}
static double head_alone(Grp& a) { CK(cuCtxSynchronize()); double b = 1e9; for (int i = 0; i < 5; i++) { double t = now(); head_launch(a, a.h[0], S[0], 1, 0); CK(cuCtxSynchronize()); b = std::min(b, now() - t); } return b; }
static double envf(const char* n, double d) { const char* s = getenv(n); return s ? atof(s) : d; }
static void env() { EXTRA_HS = envf("HS", 0); PCIE = envf("PCIE", 6.6); JIT = envf("JIT", 0); ESC = envf("ESC", 1); GSC = envf("GSC", 1); }

// one stream at slot 0, base 0, as gate 1 and the kit have it
static Desc one_stream(int a, int b, int64_t p0) {
    Desc d; memset(&d, 0, sizeof d); d.rows = a + b; d.groups = b ? 2 : 1; d.start[1] = a; d.count[0] = a; d.count[1] = b; d.head = 1; d.taps = 1; d.engram = 2; d.streams = 1; d.bucket = 262144;
    for (int i = 0; i < a + b; i++) { d.pos[i] = p0 + i; d.end[i] = 262144; }
    return d;
}

extern "C" {
// rows0, rows1: rows each group's buffers hold. Returns the bytes allocated here, the scratch and the state's glue
uint64_t rl_init(const char* dir, int arch, const rl_layer* w, const rl_glob* gl, const uint16_t* emb, const float* part, const uint16_t* eg, int rows0, int rows1) {
    memcpy(W, w, sizeof W); GL = *gl; PART = (float*)part; EGROWS = (uint16_t*)eg;
    CUdevice d; CK(cuCtxGetDevice(&d)); CK(cuDeviceGetAttribute(&SMS, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, d));
    auto mod = [&](const char* n) { CUmodule m; CK(cuModuleLoad(&m, (std::string(dir) + "/" + n + "." + std::to_string(arch) + ".cubin").c_str())); return m; };
    auto fn = [&](CUmodule m, const char* n, bool sh = false) { CUfunction f; CK(cuModuleGetFunction(&f, m, n)); if (sh) CK(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, tf_ds_card_dense_smem(16))); return f; };
    CUmodule m = mod("mix");
    f_site = fn(m, "tf_ds_card_hc_site"); f_row = fn(m, "tf_ds_card_hc_row"); f_coef = fn(m, "tf_ds_card_hc_coef"); f_gate = fn(m, "tf_ds_card_engram_gate"); f_embed = fn(m, "tf_ds_card_embed_init");
    m = mod("dense");
    f_k10 = fn(m, "tf_ds_card_glinear_k10", true); f_k12 = fn(m, "tf_ds_card_glinear_k12", true); f_k16 = fn(m, "tf_ds_card_glinear_k16", true);
    f_p10 = fn(m, "tf_ds_card_glinear_pair_k10", true); f_p12 = fn(m, "tf_ds_card_glinear_pair_k12", true); f_rot = fn(m, "tf_ds_card_rot_many");
    m = mod("attn");
    f_qkv = fn(m, "tf_ds_card_q_kv_norm"); f_store = fn(m, "tf_ds_card_kv_store"); f_score = fn(m, "tf_ds_card_attn_score"); f_value = fn(m, "tf_ds_card_attn_value"); f_ropeqd = fn(m, "tf_ds_card_rope_qd");
    m = mod("index");
    f_iscore = fn(m, "tf_ds_card_index_score_t2"); f_icand = fn(m, "tf_ds_card_index_cand"); f_isel = fn(m, "tf_ds_card_index_select"); f_iwts = fn(m, "tf_ds_card_index_wts"); f_iota = fn(m, "tf_ds_card_iota_vis");
    m = mod("route");
    f_lg = fn(m, "tf_ds_card_gate_logits"); f_route = fn(m, "tf_ds_card_route_parts"); f_swi = fn(m, "tf_ds_card_swiglu_rot"); f_argmax = fn(m, "tf_ds_card_head_argmax"); f_topk = fn(m, "tf_ds_card_head_topk");
    m = mod("link");
    f_poll = fn(m, "tf_ds_card_poll"); f_publish = fn(m, "tf_ds_card_publish"); f_spans = fn(m, "tf_ds_card_spans");
    f_delay = fn(mod("standin"), "chain_delay");
    for (auto& s : S) CK(cuStreamCreate(&s, 0));
    for (auto& e : kvev) CK(cuEventCreate(&e, CU_EVENT_DISABLE_TIMING));
    // the slab as the engine makes it: ordinary pages, then registered
    slab = (char*)mmap(nullptr, TF_DS_CARD_SLAB_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0); OK(slab != MAP_FAILED);
    CK(cuMemHostRegister(slab, TF_DS_CARD_SLAB_BYTES, CU_MEMHOSTREGISTER_DEVICEMAP)); CUdeviceptr p; CK(cuMemHostGetDevicePointer(&p, slab, 0)); dslab = p;
    memcpy(slab + TF_DS_CARD_EMB_OFF, emb, 16 * D * 2);
    // every buffer from one allocation: the list runs once for its size, once for its addresses. 256-byte steps
    uint64_t base = 0, used = 0; auto dev = [&](uint64_t n) { const uint64_t a = base + used; used += (n + 255) & ~255ull; return a; };
    const uint64_t nt = GL.max_bucket / 64;
    auto all = [&] {
        lstate = dev(TF_DS_CARD_LINK_STATE_BYTES);
        for (int k = 0; k < 2; k++) { // each group its own streams state, scratch and outputs
            Grp& a = G2[k]; const uint64_t r = k ? rows1 : rows0; a.cap = r; a.g = k;
            a.h0 = dev(r * 4 * D * 2); a.pre0 = dev(r * 16); a.h[0] = dev(r * 4 * D * 2); a.h[1] = dev(r * 4 * D * 2); a.pre[0] = dev(r * 16); a.pre[1] = dev(r * 16); a.post = dev(r * 16); a.comb = dev(r * 64);
            a.part = dev(TF_DS_CARD_HC_PART_BYTES(r)); a.cnt = dev(TF_DS_CARD_HC_CNT_BYTES); a.G = dev(2 * r * D * 4); a.xA = dev(r * D * 2); a.xa = dev(4 * r * D * 2); a.xs = dev(2 * r * D * 2);
            a.qa = dev(r * 2560); a.ykv = dev(r * 1024); a.ckv = dev(r * 2048); a.cgate = dev(r * 2048); a.qr = dev(r * 2560); a.xq = dev(r * 2560); a.xiq = dev(r * 2560); a.q = dev(r * 65536);
            a.iq = dev(r * 8192); a.iq4 = dev(r * 8192); a.iw = dev(r * 64); a.lat = dev(r * 1024); a.xik = dev(r * 1024); a.ikp = dev(r * 256); a.ik = dev(r * 256);
            a.score = dev(r * nt * 64 * 4); a.tmax = dev(r * (nt + 3) * 4); a.bmax = dev(r * nt * 8 * 4); a.top = dev(r * 4096); a.cblk = dev(r * 8192); a.err = dev(16);
            a.o = dev(r * 65536); a.sc = dev(tf_ds_card_attn_scratch(r, 64)); a.xo = dev(r * 65536); a.u = dev(r * 16384); a.xb = dev(r * 16384); a.at = dev(r * D * 4); a.xF = dev(r * D * 2);
            a.lg = dev(r * 1536); a.pick = dev(r * 24); a.wts = dev(r * 24); a.gg = dev(r * 9216); a.uu = dev(r * 9216); a.xd = dev(r * 4608); a.Z = dev(ZB(r)); a.cn = dev(65536); a.ctl = dev(4 * TF_DS_CARD_PAIR_CTL);
            a.xh = dev(r * D * 2); a.xN = dev(r * D * 2); a.logits = dev(r * TF_DS_CARD_VOCAB * 4); a.tok = dev(r * 4); a.cand = dev(r * TF_DS_CARD_CAND_STRIDE); a.sel = dev(TF_DS_CARD_ARGMAX_SCRATCH(r));
            a.sel2 = dev(TF_DS_CARD_TOPK_SCRATCH(r, TF_DS_CARD_VOCAB)); a.eg = dev(r * 12288); a.xeg = dev(r * 12288); a.yeg = dev(r * 51200); a.taps = dev(r * TF_DS_CARD_TAPS * D * 2); a.glue = dev(GLUE_N * 16 * 8);
            a.pos = a.gl(G_POS);
        }
    };
    all(); { CUdeviceptr q; CK(cuMemAlloc(&q, used)); CK(cuMemsetD8(q, 0, used)); base = q; used = 0; } all();
    for (auto& a : G2) CK(cuMemHostAlloc((void**)&a.hglue, GLUE_N * 16 * 8, 0));
    return used;
}
void rl_epoch(uint32_t e) { // the next round is e + 1; every flag as if round e had raised it (slab.publish's rewrite)
    CK(cuCtxSynchronize()); epoch = e;
    for (uint64_t off = TF_DS_CARD_PUB_OFF; off < TF_DS_CARD_ENGRAMF_OFF + 2 * 4096; off += TF_DS_CARD_FLAG_STEP) *at<uint32_t>(off) = e;
}
void rl_reset() { // after a fault, which is final for the engine: a new slab and card state for the next test
    CK(cuCtxSynchronize()); memset(slab, 0, TF_DS_CARD_X_OFF); CK(cuMemsetD8(lstate, 0, TF_DS_CARD_LINK_STATE_BYTES));
    for (auto& a : G2) { CK(cuMemsetD8(a.cnt, 0, TF_DS_CARD_HC_CNT_BYTES)); CK(cuMemsetD8(a.cn, 0, 65536)); CK(cuMemsetD8(a.ctl, 0, 4 * TF_DS_CARD_PAIR_CTL)); } // counters, zero at rest
    rl_epoch(epoch);
}
// one round. 0: no fault
int rl_run(const Desc* d, const rl_opts* o, rl_res* r) {
    O = *o; env(); cr.seed(o->seed + 99);
    for (auto& a : G2) CK(cuMemsetD8(a.err, 0, 4));
    const Res z = round_(*d); memset(r, 0, sizeof *r);
    r->us = z.us; r->submit_us = z.submit; r->stage_us = z.stage; r->idle_us = z.istall; r->launches = z.launches; r->launches0 = per_stream[0]; r->reread = reread; r->round = epoch;
    CK(cuMemcpyDtoH(&r->err0, G2[0].err, 4)); CK(cuMemcpyDtoH(&r->err1, G2[1].err, 4)); CK(cuMemcpyDtoH(&r->failed, lstate, 4));
    for (int i = 0; i < 4; i++) { auto* f = at<tf_ds_card_slab_fault>(TF_DS_CARD_FAULT_OFF + 64 * i); r->why[i] = f->why; r->epoch[i] = f->epoch; }
    return r->why[0] || r->why[1] || r->why[2] || r->why[3] || r->err0 || r->err1 || r->failed;
}
static double spans(tf_ds_card_spans_args a) { // us; blocks, as Card.image and Card.pool do
    OK(tf_ds_card_spans_ok(&a)); const double t = now(); if (tf_ds_card_spans_grid(&a)) go(f_spans, S[0], tf_ds_card_spans_grid(&a), 1, 1, TF_DS_CARD_LINK_BLOCK, a);
    CK(cuStreamSynchronize(S[0])); return now() - t;
}
double rl_image(int to_card, int slot, int buf) {
    P ring[NL], raw[6]; for (int l = 0; l < NL; l++) ring[l] = W[l].ring;
    const int src[3] = {2, 8, 14}; for (int i = 0; i < 3; i++) { raw[2 * i] = W[src[i]].raw_kv; raw[2 * i + 1] = W[src[i]].raw_sc; }
    return spans(tf_ds_card_spans_image(dslab, buf, to_card, slot, ring, raw));
}
double rl_pool(int to_card, int64_t base, int64_t from, int64_t to, int buf) {
    P plane[16]; const int src[4] = {2, 8, 14, 20};
    for (int i = 0; i < 4; i++) { const rl_layer& w = W[src[i]]; plane[4 * i] = w.codes; plane[4 * i + 1] = w.scales; plane[4 * i + 2] = w.ikeys; plane[4 * i + 3] = w.iscales; }
    return spans(tf_ds_card_spans_pool(dslab, buf, to_card, base, from, to, plane));
}
uint64_t rl_tail() { return (uint64_t)TAIL.data(); }
uint64_t rl_slab() { return (uint64_t)slab; }
uint64_t rl_zmax() { return zmax; } // the most bytes a group's split sums took
uint64_t rl_ptr(int k, const char* n) {
    Grp& a = G2[k]; std::string s = n;
    return s == "h" ? last_h[k] : s == "pre" ? a.pre[0] : s == "post" ? a.post : s == "comb" ? a.comb : s == "G" ? a.G : s == "at" ? a.at : s == "logits" ? a.logits : s == "tok" ? a.tok : s == "cand" ? a.cand : s == "top" ? a.top
         : s == "cblk" ? a.cblk : s == "pick" ? a.pick : s == "wts" ? a.wts : s == "xN" ? a.xN : s == "xF" ? a.xF : s == "taps" ? a.taps : 0;
}
static Res med(std::function<Res()> f, int n) { std::vector<Res> v; f(); for (int i = 0; i < n; i++) v.push_back(f()); std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.us < b.us; }); return v[n / 2]; }
// gate 1's "mix" mode and its lines: "M R a b live_ms card_free_ms head_us stage_us" for every row count of the traffic, unsplit and split;
// "#" lines: iGPU waits, launches, submit. With the head inside the round (O.head) the head's column is 0
int rl_mix(const char* path, const rl_opts* o) {
    O = *o; env(); jr.seed(5); const int N = (int)envf("REP", 7), rmax = (int)envf("RMAX", 14); FILE* f = fopen(path, "w"); OK(f); fprintf(f, "cores visible: %d SM\n", SMS);
    for (int R = 1; R <= rmax; R++) {
        std::vector<std::vector<int>> v; if (R <= 8) v.push_back({R}); if (R > 1) for (int a : {R - R / 2, R - R / 2 + 1}) if (R - a > 0 && a <= 8 && !(a == R - R / 2 + 1 && R < 5)) v.push_back({a, R - a});
        for (auto& q : v) {
            const Desc d = one_stream(q[0], q.size() > 1 ? q[1] : 0, 261745);
            O.host = RL_FREE; Res r = med([&] { return round_(d); }, 5); O.host = RL_TIMED; Res z = med([&] { return round_(d); }, N);
            double h = 0; if (!O.head) { h = head_alone(G2[0]); if (q.size() > 1) { G2[0].R = std::min(8, R); h = std::max(h, head_alone(G2[0])); } }
            fprintf(f, "M %d %d %d %.3f %.3f %.1f %.1f\n", R, q[0], q.size() > 1 ? q[1] : 0, z.us / 1e3, r.us / 1e3, h, z.stage);
            fprintf(f, "# %d %d %d igpu_waits_ms %.3f launches %d submit_ms %.3f\n", R, q[0], q.size() > 1 ? q[1] : 0, z.istall / 1e3, z.launches, z.submit / 1e3); fflush(f);
        }
    }
    int32_t er[2]; for (int k = 0; k < 2; k++) CK(cuMemcpyDtoH(&er[k], G2[k].err, 4)); fprintf(f, "index err flags %d %d\n", er[0], er[1]); fclose(f);
    return failed() || er[0] || er[1];
}
}
