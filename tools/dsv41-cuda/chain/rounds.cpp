// Whole wavefront rounds with the card's kernels: gate 1's experiment (W/out/egpu-20261225/gate1/chain.cu, round_ and the "mix"
// mode) with its kernels replaced. The iGPU stand-in (tables, jitter, transfer terms), the row splits, the repetitions, the two
// streams, the second copy of the weights for the second group and the output lines are gate 1's, copied.
// What differs besides the kernels: real weights; the compressor's and the index keys' stores (gate 1 left them out); layer 0 has
// no post; with rl_opt(7, ..) also the Engram projection and gate of layers 1 and 14. Host-only C++ on the driver API; rounds.py loads
// the weights and calls this. Every module is loaded in rl_init, before any launch can wait behind a poll.
#include <cuda.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include "dense/zig/kernels/cuda/dsv41_card/dense.h"
#include "mix/zig/kernels/cuda/dsv41_card/mix_abi.h"
#undef TF_DS_CARD_FN
#include "attn/zig/kernels/cuda/dsv41_card/attn.h"
#include "route/zig/kernels/cuda/dsv41_card/route.h"
#include "index/zig/kernels/cuda/dsv41_card/index_abi.h"
#include "rounds.h"

#define CK(x) do { CUresult e_ = (x); if (e_) { const char* s_ = "?"; cuGetErrorName(e_, &s_); printf("ERR %s line %d\n", s_, __LINE__); fflush(stdout); exit(1); } } while (0)
#define OK(x) do { if (!(x)) { printf("REFUSED line %d: %s\n", __LINE__, #x); fflush(stdout); exit(1); } } while (0)
using clk = std::chrono::steady_clock;
static double now() { return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count(); }
typedef uint64_t P;
static const int D = 5120, NL = 40, MAXR = 16, F16 = TF_DS_CARD_F16, BF16 = TF_DS_CARD_BF16, F32 = TF_DS_CARD_F32;
static const float EPS = 1e-20f, HC_EPS = 1e-6f;

static int nlaunch = 0, SMS = 0, ENGRAM = 0, NOEVENT = 0, SHAREPART = 0, COPY = 1;
static CUstream S[2];
static CUevent kvev[NL];
static rl_layer W[2 * NL];
static rl_glob GL;
static CUfunction f_site, f_row, f_coef, f_gate, f_k10, f_k12, f_k16, f_p10, f_p12, f_rot, f_qkv, f_store, f_score, f_value, f_ropeqd, f_iscore, f_icand, f_isel, f_iwts,
    f_lg, f_route, f_swi, f_argmax, f_poll, f_publish;

struct Grp {
    int R, start, wi;
    P h0, pre0, h[2], pre[2], post, comb, part, cnt, G, xA, xa, xs, qa, ykv, ckv, cgate, qr, xq, xiq, q, iq, iq4, iw, lat, xik, ikp, ik, score, tmax, bmax, top, cblk, err, o, sc, xo, u, xb, at,
        xF, lg, pick, wts, g, uu, xd, Z, cn, ctl, xh, logits, tok, sel, xN, eg, xeg, yeg, pos, slot, vis1, vis2, gpos1, gpos2, tgt1, tgt2, rslot, gi;
    char *hin, *hout;
    volatile uint32_t *fin, *fout;
};
static Grp G2[2];
static char* hostmem;
static uint16_t* H0; static float* PART; static uint16_t* EG; // rows 0..15 of the round's inputs, on the host

static P dev(size_t n) { CUdeviceptr p; CK(cuMemAlloc(&p, n)); CK(cuMemsetD8(p, 0, n)); return p; }
static void up(P p, const void* a, size_t n) { CK(cuMemcpyHtoD(p, a, n)); }

template <class... A> static void go(CUfunction f, CUstream s, unsigned gx, unsigned gy, unsigned gz, unsigned block, A... a) {
    void* pp[] = {(void*)&a...};
    CUresult q = cuLaunchKernel(f, gx, gy, gz, block, 1, 1, 0, s, pp, nullptr);
    if (q) { const char* n = "?"; cuGetErrorName(q, &n); printf("launch %d: %s grid %u %u %u block %u\n", nlaunch, n, gx, gy, gz, block); fflush(stdout); exit(1); }
    nlaunch++;
}
template <class A> static void god(CUfunction f, CUstream s, unsigned gx, int M, A& a, P ctl = 0) { // the dense kernels: dynamic shared memory
    void* pp[] = {(void*)&a, (void*)&ctl};
    CK(cuLaunchKernel(f, gx, 1, 1, TF_DS_CARD_DENSE_BLOCK, 1, 1, tf_ds_card_dense_smem(M), s, pp, nullptr));
    nlaunch++;
}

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
        OK(tf_ds_card_glinear_ok(&g) && z - a.Z <= (32u << 20) && co <= 65536);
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
    k.kv = kv; k.gate = gate; k.raw_kv = w.raw_kv; k.raw_score = w.raw_sc; k.rslot = a.rslot; k.gi = a.gi; k.w = norm; k.lat = lat; k.cos = GL.cosc; k.sin = GL.sinc;
    k.gpos = r2 ? a.gpos2 : a.gpos1; k.codes = codes; k.scales = scales; k.target = r2 ? a.tgt2 : a.tgt1; k.rows = a.R; k.d = d; k.flags = gate ? 2 : 0; k.eps = EPS;
    auto g = tf_ds_card_kv_store_grid(a.R, d);
    go(f_store, s, g.x, g.y, g.z, g.threads, k);
}
static tf_ds_card_hc_args hc(Grp& a, P nw, P out) {
    tf_ds_card_hc_args h; memset(&h, 0, sizeof h);
    h.post = a.post; h.comb = a.comb; h.nw = nw; h.out = out; h.eps = EPS; h.hc_eps = HC_EPS; h.rows = a.R; h.iters = 20;
    h.part = SHAREPART ? G2[0].part : a.part; h.cnt = SHAREPART ? G2[0].cnt : a.cnt;
    return h;
}

static void layer(Grp& a, int k, int l, P& cur, uint32_t e, CUstream s, bool multi) {
    const rl_layer& w = W[(COPY ? a.wi : 0) * NL + l];
    const int R = a.R; const P rd = (P)R * D;
    const P cs = w.ratio ? GL.cosc : GL.cosp, sn = w.ratio ? GL.sinc : GL.sinp;
    // the attention site: the pending post, collapse, norm, rotations and the next coefficients
    bool post = l > 0;
    if (ENGRAM && w.eng.T) {
        if (ENGRAM & 2) rot(a, s, a.eg, BF16, w.eng, a.xeg);
        if (ENGRAM & 4) glin(a, s, {{&w.eng, a.xeg, 6144, a.yeg, 25600, BF16, 0, 0}});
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
        const rl_lin* r[4] = {&w.wqa, &w.wkv, &w.cwkv, &w.cgate};
        for (int i = 0; i < 4; i++) if (r[i]->T) { h.rot_s[i] = r[i]->suh; h.rot_o[i] = a.xa + i * rd * 2; }
        OK(tf_ds_card_hc_ok(&h));
        go(f_site, s, tf_ds_card_hc_site_grid(R), 1, 1, TF_DS_CARD_MIX_BLOCK, h);
        if (post) cur = h.xo;
    }
    const P qk = 0;
    if (!w.src) glin(a, s, {{&w.wqa, a.xa, D, a.qa, 1280, BF16, 0, 0}, {&w.wkv, a.xa + rd * 2, D, a.ykv, 512, BF16, 0, 0}});
    else if (w.ratio == 1) glin(a, s, {{&w.wqa, a.xa, D, a.qa, 1280, BF16, 0, 0}, {&w.wkv, a.xa + rd * 2, D, a.ykv, 512, BF16, 0, 0}, {&w.cwkv, a.xa + 2 * rd * 2, D, a.ckv, 512, BF16, 0, 0}});
    else glin(a, s, {{&w.wqa, a.xa, D, a.qa, 1280, BF16, 0, 0}, {&w.wkv, a.xa + rd * 2, D, a.ykv, 512, BF16, 0, 0}, {&w.cwkv, a.xa + 2 * rd * 2, D, a.ckv, 512, F32, 0, 0},
                     {&w.cgate, a.xa + 3 * rd * 2, D, a.cgate, 512, F32, 0, 0}});
    (void)qk;
    if (multi && k > 0 && !NOEVENT) CK(cuStreamWaitEvent(s, kvev[l], 0));
    {
        tf_ds_card_q_kv_norm_args n; memset(&n, 0, sizeof n);
        n.x = a.qa; n.w = w.qn; n.out = a.qr; n.s0 = w.wqb.suh; n.h0 = a.xq; if (w.index) { n.s1 = w.iwqb.suh; n.h1 = a.xiq; }
        n.y = a.ykv; n.wk = w.kvn; n.cos = cs; n.sin = sn; n.pos = a.pos; n.ring = w.ring; n.slots = a.slot; n.xs = 1280; n.rows = R; n.eps = EPS;
        OK(tf_ds_card_q_kv_norm_args_ok(&n));
        auto g = tf_ds_card_q_kv_norm_grid(R);
        go(f_qkv, s, g.x, g.y, g.z, g.threads, n);
    }
    if (w.src) { // the compressed row and its index key, before the event: a later group's rows may pick them
        store(a, s, w, a.ckv, w.ratio == 2 ? a.cgate : 0, 512, w.cn, a.lat, w.codes, w.scales);
        rot(a, s, a.lat, BF16, w.iwk, a.xik);
        glin(a, s, {{&w.iwk, a.xik, 512, a.ikp, 128, BF16, 0, 0}});
        store(a, s, w, a.ikp, 0, 128, w.ikn, a.ik, w.ikeys, w.iscales);
    }
    if (multi && k == 0) CK(cuEventRecord(kvev[l], s));
    if (w.index) glin(a, s, {{&w.wqb, a.xq, 1280, a.q, 32768, BF16, cs, sn}, {&w.iwqb, a.xiq, 1280, a.iq, 4096, BF16, 0, 0}});
    else glin(a, s, {{&w.wqb, a.xq, 1280, a.q, 32768, BF16, cs, sn}});
    if (w.index) {
        tf_ds_card_rope_qd_args r; memset(&r, 0, sizeof r);
        r.x = a.iq; r.out = a.iq4; r.cos = cs; r.sin = sn; r.pos = a.pos; r.rows = R;
        auto g = tf_ds_card_rope_qd_grid(R);
        go(f_ropeqd, s, g.x, g.y, g.z, g.threads, r);
        go(f_iwts, s, R, 4, 1, 256, a.xA, (int64_t)D, w.wproj, a.iw, 0.015625f);
        const int n = w.ratio == 2 ? GL.ctx / 2 : GL.ctx;
        const P vis = w.ratio == 2 ? a.vis2 : a.vis1;
        tf_ds_card_index_args i; memset(&i, 0, sizeof i);
        i.q = a.iq4; i.k = w.ikeys; i.ks = w.iscales; i.w = a.iw; i.vis = vis; i.out = a.score; i.tmax = a.tmax; i.bmax = l == 20 ? a.bmax : 0; i.cblk = l > 20 ? a.cblk : 0; i.err = a.err;
        i.rows = R; i.n = n; i.rb = n <= 16384 ? 1 : n <= 65536 ? 2 : 4;
        if (l > 20) go(f_icand, s, 64, R, 1, 128, i);
        else go(f_iscore, s, std::min(2 * SMS, (n + 255) / 256), (R + i.rb - 1) / i.rb, 1, 128, i);
        tf_ds_card_index_select_args t; memset(&t, 0, sizeof t);
        t.score = a.score; t.tmax = a.tmax; t.bmax = i.bmax; t.vis = vis; t.cblk = i.cblk; t.out = a.top; t.pool = l == 20 ? a.cblk : 0; t.rows = R; t.n = n; t.k = 512;
        go(f_isel, s, t.pool ? 2 * R : R, 1, 1, 1024, t);
    }
    {
        tf_ds_card_attn_args t; memset(&t, 0, sizeof t);
        t.q = a.q; t.ring = w.ring; t.pos = a.pos; t.sink = w.sink; t.scores = a.sc; t.out = a.o; t.cos = cs; t.sin = sn; t.suh = w.woa_suh; t.xh = a.xo;
        if (w.ratio) { t.codes = w.codes; t.scales = w.scales; t.idx = a.top; t.n_idx = 512; }
        t.rows = R; t.heads = 64; t.ring_size = 144; t.gh = 8; t.flags = 1; t.scale = 0.04419417382415922f;
        OK(tf_ds_card_attn_args_ok(&t, R));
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
        OK(tf_ds_card_pair_ok(&p) && z - a.Z <= (32u << 20));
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
        r.s = a.lg; r.bias = w.bias; r.pick = a.pick; r.wts = a.wts; r.scale = 1.5f; r.shared_id = 384; r.ne = 384; r.topk = 6; r.slots = 7;
        OK(tf_ds_card_route_parts_ok(&r));
        go(f_route, s, R, 1, 1, TF_DS_CARD_ROUTE_PARTS_BLOCK, r);
    }
    go(f_publish, s, 1, 1, 1, 256, (P)(a.fout + l * 16), e, a.xF, (P)a.hout, R * D / 8, a.pick, a.wts, (P)(a.hout + (1 << 20)), R * 7);
    // what the experts' time covers: the next coefficients and the shared expert
    h.x = h2; h.np = 0; h.g[0] = 0;
    OK(tf_ds_card_hc_ok(&h));
    go(f_coef, s, tf_ds_card_hc_coef_grid(R), 1, 1, TF_DS_CARD_MIX_BLOCK, h);
    glin(a, s, {{&w.w1, a.xs, D, a.g, 2304, F32, 0, 0}, {&w.w3, a.xs + rd * 2, D, a.uu, 2304, F32, 0, 0}});
    {
        tf_ds_card_swiglu_args t; memset(&t, 0, sizeof t);
        t.g = a.g; t.u = a.uu; t.suh = w.w2.suh; t.h = a.xd; t.ld = t.ldh = t.width = 2304; t.rows = R; t.limit = 10.f;
        OK(tf_ds_card_swiglu_rot_ok(&t));
        go(f_swi, s, tf_ds_card_swiglu_rot_grid(R, 2304), 1, 1, TF_DS_CARD_SWIGLU_BLOCK, t);
    }
    glin(a, s, {{&w.w2, a.xd, 2304, a.G + rd * 4, D, F32, 0, 0}});
}

// ---- iGPU + gather stand-in (us), sim.py's measured tables: gate 1's, unchanged
static double interp(const std::vector<std::pair<double,double>>&t,double r){ size_t i=1; while(i+1<t.size()&&t[i].first<r) i++; auto a=t[i-1],b=t[i]; return a.second+(b.second-a.second)*(r-a.first)/(b.first-a.first); }
static double Ex(int r){ static std::vector<std::pair<double,double>> f3={{1,245},{2,357},{3,469},{4,582},{5,686},{6,791},{8,1001},{12,1420}},f2={{1,217},{2,324},{3,430},{4,537},{5,636},{6,736},{8,935},{12,1334}}; return (33*interp(f3,r)+7*interp(f2,r))/40-11.06e3/215; }
static double Gx(int r){ static std::vector<std::pair<double,double>> g={{1,21},{2,25},{3,30},{4,38},{6,52},{8,89},{11,125}}; return interp(g,r); }
static double PCIE=6.6, X16=22, EXTRA_HS=0,JIT=0,ESC=1,GSC=1; static std::mt19937 jr(5); static double J(double x){ if(JIT<=0) return x; std::normal_distribution<double> n(1,JIT); return x*std::max(n(jr),.8); }
struct Res{ double us,stage,istall; int launches; double submit; };
static uint32_t epoch=0;
static P last_h[2];
// one verify round. live: the iGPU stand-in answers after its measured time; otherwise every answer is already there (the card's own time)
static Res round_(std::vector<Grp*> g,bool live,bool twostream){ int n=g.size(); uint32_t e=++epoch; nlaunch=0; if(!live) for(auto*a:g) for(int l=0;l<NL;l++) a->fin[l*16]=e;
  std::vector<std::vector<double>> seen(n,std::vector<double>(NL,0)),given(n,std::vector<double>(NL,0)); double idle=0; std::atomic<bool> stop{false}; CK(cuCtxSynchronize());
  std::thread srv([&]{ if(!live) return; std::vector<int> l(n,0); std::vector<double> due(n,0); std::vector<int> st(n,0); double freeat=0; int left=n*NL; std::vector<double> ready(n,0);
    while(left&&!stop){ double t=now(); for(int k=0;k<n;k++){ if(l[k]>=NL) continue; int R=g[k]->R; if(st[k]==0){ if((int)(g[k]->fout[l[k]*16]-e)>=0){ seen[k][l[k]]=t; ready[k]=t+EXTRA_HS+R*10.240*(1/PCIE-1/X16)+J(.8*Gx(R)*GSC); st[k]=1; } }
          else if(st[k]==1){ if(t>=ready[k]&&t>=freeat){ bool first=true; for(int j=0;j<n;j++) if(j!=k&&st[j]==1&&ready[j]<ready[k]) first=false; if(first){ double b=std::max(ready[k],freeat); if(freeat>0) idle+=b-freeat; freeat=b+5+J(Ex(R)*ESC); due[k]=freeat+J(Gx(R)*GSC)+R*20.480*std::max(0.,1/PCIE-1/6.0)+EXTRA_HS+4; st[k]=2; } } }
          else if(t>=due[k]){ g[k]->fin[l[k]*16]=e; _mm_sfence(); given[k][l[k]]=t; l[k]++; st[k]=0; left--; } } _mm_pause(); } });
  double t0=now(); P cur[2]={g[0]->h0,n>1?g[1]->h0:0};
  for(int l=0;l<=NL;l++) for(int i=0;i<n;i++){ const int k=NOEVENT==2?n-1-i:i; Grp&a=*g[k]; CUstream s=S[twostream?k:0];
      if(l>0) go(f_poll,s,1,1,1,256,(P)(a.fin+(l-1)*16),e,(P)a.hin,a.G,a.R*D/4);
      if(l==NL) break;
      layer(a,k,l,cur[k],e,s,twostream&&n>1); }
  // (gate 1 polls the last answer of a second group twice; kept: two launches of about 10 us in a round)
  for(int k=1;k<n;k++){ Grp&a=*g[k]; go(f_poll,S[twostream?k:0],1,1,1,256,(P)(a.fin+(NL-1)*16),e,(P)a.hin,a.G,a.R*D/4); }
  double sub=now()-t0; CK(cuCtxSynchronize()); double t1=now(); stop=true; srv.join(); for(int k=0;k<n;k++) last_h[k]=cur[k];
  double st=0; int m=0; for(int k=0;k<n;k++) for(int l=0;l+1<NL;l++) if(live){ st+=seen[k][l+1]-given[k][l]; m++; }
  return {t1-t0,m?st/m:0,idle,nlaunch,sub}; }

static void head_launch(Grp& a, P cur) { // the last post, collapse, norm, both vocabulary halves, the greedy token
    tf_ds_card_hc_args h = hc(a, GL.head_nw, a.xN);
    h.x = cur; h.xo = cur == a.h[0] ? a.h[1] : a.h[0]; h.np = 2; h.g[0] = a.G; h.g[1] = a.G + (P)a.R * D * 4; h.pre_in = a.pre[0]; h.rot_s[0] = GL.head.suh; h.rot_o[0] = a.xh;
    OK(tf_ds_card_hc_ok(&h));
    go(f_row, S[0], tf_ds_card_hc_row_grid(a.R), 1, 1, TF_DS_CARD_MIX_BLOCK, h);
    glin(a, S[0], {{&GL.head, a.xh, D, a.logits, 129280, F32, 0, 0}});
    tf_ds_card_head_argmax_args t; memset(&t, 0, sizeof t);
    t.logits = a.logits; t.out = a.tok; t.scratch = a.sel; t.ld = t.n = 129280; t.rows = a.R;
    OK(tf_ds_card_head_argmax_ok(&t));
    go(f_argmax, S[0], tf_ds_card_head_tiles(129280), a.R, 1, TF_DS_CARD_HEAD_ARGMAX_BLOCK, t);
}
static double head(Grp& a) { CK(cuCtxSynchronize()); double b = 1e9; for (int i = 0; i < 5; i++) { double t = now(); head_launch(a, a.h[0]); CK(cuCtxSynchronize()); b = std::min(b, now() - t); } return b; }

static void rows(int k, int R, int start) { // group k takes rows start .. start + R - 1 of the round
    Grp& a = G2[k]; a.R = R; a.start = start;
    std::vector<int64_t> pos, slot, v1, v2, g1, g2, t1, t2, rs, gi;
    for (int i = 0; i < R; i++) {
        const int64_t p = GL.p0 + start + i, gr = p / 2;
        pos.push_back(p); slot.push_back(p % 144); v1.push_back(p + 1); v2.push_back((p + 1) / 2);
        g1.push_back(p); t1.push_back(p); g2.push_back(gr * 2); t2.push_back(p % 2 ? gr : GL.ctx / 2 - 1); rs.push_back(p % 64);
        gi.push_back(gr * 2 % 64); gi.push_back((gr * 2 + 1) % 64);
    }
    auto u = [&](P d, std::vector<int64_t>& v) { up(d, v.data(), v.size() * 8); };
    u(a.pos, pos); u(a.slot, slot); u(a.vis1, v1); u(a.vis2, v2); u(a.gpos1, g1); u(a.gpos2, g2); u(a.tgt1, t1); u(a.tgt2, t2); u(a.rslot, rs); u(a.gi, gi);
    up(a.h0, H0 + (size_t)start * 4 * D, (size_t)R * 4 * D * 2);
    up(a.eg, EG + (size_t)start * 6144, (size_t)R * 6144 * 2);
    memcpy(a.hin, PART + (size_t)start * D, (size_t)R * D * 4);
}
static double envf(const char* n, double d) { const char* s = getenv(n); return s ? atof(s) : d; }

extern "C" {
void rl_init(const char* dir, int arch, const rl_layer* w, const rl_glob* gl, const uint16_t* h0, const float* part, const uint16_t* eg) {
    memcpy(W, w, sizeof W); GL = *gl;
    H0 = (uint16_t*)h0; PART = (float*)part; EG = (uint16_t*)eg;
    CUdevice d; CK(cuCtxGetDevice(&d)); CK(cuDeviceGetAttribute(&SMS, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, d));
    auto mod = [&](const char* n) { CUmodule m; CK(cuModuleLoad(&m, (std::string(dir) + "/" + n + "." + std::to_string(arch) + ".cubin").c_str())); return m; };
    auto fn = [&](CUmodule m, const char* n, bool sh = false) { CUfunction f; CK(cuModuleGetFunction(&f, m, n)); if (sh) CK(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, tf_ds_card_dense_smem(MAXR))); return f; };
    CUmodule m = mod("mix");
    f_site = fn(m, "tf_ds_card_hc_site"); f_row = fn(m, "tf_ds_card_hc_row"); f_coef = fn(m, "tf_ds_card_hc_coef"); f_gate = fn(m, "tf_ds_card_engram_gate");
    m = mod("dense");
    f_k10 = fn(m, "tf_ds_card_glinear_k10", true); f_k12 = fn(m, "tf_ds_card_glinear_k12", true); f_k16 = fn(m, "tf_ds_card_glinear_k16", true);
    f_p10 = fn(m, "tf_ds_card_glinear_pair_k10", true); f_p12 = fn(m, "tf_ds_card_glinear_pair_k12", true); f_rot = fn(m, "tf_ds_card_rot_many");
    m = mod("attn");
    f_qkv = fn(m, "tf_ds_card_q_kv_norm"); f_store = fn(m, "tf_ds_card_kv_store"); f_score = fn(m, "tf_ds_card_attn_score"); f_value = fn(m, "tf_ds_card_attn_value"); f_ropeqd = fn(m, "tf_ds_card_rope_qd");
    m = mod("index");
    f_iscore = fn(m, "tf_ds_card_index_score_t2"); f_icand = fn(m, "tf_ds_card_index_cand"); f_isel = fn(m, "tf_ds_card_index_select"); f_iwts = fn(m, "tf_ds_card_index_wts");
    m = mod("route");
    f_lg = fn(m, "tf_ds_card_gate_logits"); f_route = fn(m, "tf_ds_card_route_parts"); f_swi = fn(m, "tf_ds_card_swiglu_rot"); f_argmax = fn(m, "tf_ds_card_head_argmax");
    m = mod("standin");
    f_poll = fn(m, "chain_poll"); f_publish = fn(m, "chain_publish");
    for (auto& s : S) CK(cuStreamCreate(&s, 0));
    for (auto& e : kvev) CK(cuEventCreate(&e, CU_EVENT_DISABLE_TIMING));
    CK(cuMemHostAlloc((void**)&hostmem, 64 << 20, CU_MEMHOSTALLOC_DEVICEMAP)); memset(hostmem, 0, 64 << 20);
    const size_t r = MAXR; const size_t nt = GL.ctx / 64;
    for (int k = 0; k < 2; k++) { // each group its own streams state, scratch and outputs
        Grp& a = G2[k]; a.wi = k;
        a.h0 = dev(r * 4 * D * 2); a.pre0 = dev(r * 16); a.h[0] = dev(r * 4 * D * 2); a.h[1] = dev(r * 4 * D * 2); a.pre[0] = dev(r * 16); a.pre[1] = dev(r * 16); a.post = dev(r * 16); a.comb = dev(r * 64);
        a.part = dev(TF_DS_CARD_HC_PART_BYTES(r)); a.cnt = dev(TF_DS_CARD_HC_CNT_BYTES); a.G = dev(2 * r * D * 4); a.xA = dev(r * D * 2); a.xa = dev(4 * r * D * 2); a.xs = dev(2 * r * D * 2);
        a.qa = dev(r * 2560); a.ykv = dev(r * 1024); a.ckv = dev(r * 2048); a.cgate = dev(r * 2048); a.qr = dev(r * 2560); a.xq = dev(r * 2560); a.xiq = dev(r * 2560); a.q = dev(r * 65536);
        a.iq = dev(r * 8192); a.iq4 = dev(r * 8192); a.iw = dev(r * 64); a.lat = dev(r * 1024); a.xik = dev(r * 1024); a.ikp = dev(r * 256); a.ik = dev(r * 256);
        a.score = dev(r * nt * 64 * 4); a.tmax = dev(r * (nt + 3) * 4); a.bmax = dev(r * nt * 8 * 4); a.top = dev(r * 4096); a.cblk = dev(r * 8192); a.err = dev(16);
        a.o = dev(r * 65536); a.sc = dev(tf_ds_card_attn_scratch(r, 64)); a.xo = dev(r * 65536); a.u = dev(r * 16384); a.xb = dev(r * 16384); a.at = dev(r * D * 4); a.xF = dev(r * D * 2);
        a.lg = dev(r * 1536); a.pick = dev(r * 28); a.wts = dev(r * 28); a.g = dev(r * 9216); a.uu = dev(r * 9216); a.xd = dev(r * 4608); a.Z = dev(32 << 20); a.cn = dev(65536); a.ctl = dev(4 * TF_DS_CARD_PAIR_CTL);
        a.xh = dev(r * D * 2); a.xN = dev(r * D * 2); a.logits = dev(r * 129280 * 4); a.tok = dev(r * 4); a.sel = dev(TF_DS_CARD_ARGMAX_SCRATCH(r)); a.eg = dev(r * 12288); a.xeg = dev(r * 12288); a.yeg = dev(r * 51200);
        for (P* p : {&a.pos, &a.slot, &a.vis1, &a.vis2, &a.gpos1, &a.gpos2, &a.tgt1, &a.tgt2, &a.rslot}) *p = dev(r * 8);
        a.gi = dev(r * 16);
        std::vector<float> one(r * 4, 0.f); for (size_t i = 0; i < r; i++) one[i * 4] = 1; up(a.pre0, one.data(), r * 16);
        a.hin = hostmem + (1 + 2 * k) * (4 << 20); a.hout = a.hin + (4 << 20); a.fin = (volatile uint32_t*)(hostmem + k * 65536); a.fout = (volatile uint32_t*)(hostmem + k * 65536 + 32768);
    }
}
void rl_opt(int engram, int noevent, int sharepart, int copy) { ENGRAM = engram; NOEVENT = noevent; SHAREPART = sharepart; COPY = copy; }
static void env() { EXTRA_HS = envf("HS", 0); PCIE = envf("PCIE", 6.6); JIT = envf("JIT", 0); ESC = envf("ESC", 1); GSC = envf("GSC", 1); }
// a round and the head of rows 0 .. a + b - 1 in one or two groups (b 0: one); the results stay on the card
void rl_check(int a, int b, int live, int two) {
    env(); rows(0, a, 0); std::vector<Grp*> g{&G2[0]}; if (b) { rows(1, b, a); g.push_back(&G2[1]); }
    round_(g, live, two); for (size_t k = 0; k < g.size(); k++) head_launch(*g[k], last_h[k]); CK(cuCtxSynchronize());
}
uint64_t rl_ptr(int k, const char* n) {
    Grp& a = G2[k]; std::string s = n;
    return s == "h" ? last_h[k] : s == "pre" ? a.pre[0] : s == "post" ? a.post : s == "comb" ? a.comb : s == "G" ? a.G : s == "at" ? a.at : s == "logits" ? a.logits : s == "tok" ? a.tok : s == "top" ? a.top
         : s == "cblk" ? a.cblk : s == "pick" ? a.pick : s == "wts" ? a.wts : s == "err" ? a.err : s == "xN" ? a.xN : s == "xF" ? a.xF : 0;
}
static Res med(std::function<Res()> f, int n) { std::vector<Res> v; f(); for (int i = 0; i < n; i++) v.push_back(f()); std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.us < b.us; }); return v[n / 2]; }
// the card's own time of a round of R rows, us, median of 25
double rl_free(int R) { env(); rows(0, R, 0); std::vector<Grp*> g{&G2[0]}; return med([&] { return round_(g, false, true); }, 25).us; }
// gate 1's "mix" mode: every row count of the traffic histograms, unsplit and split: "M R a b live_ms card_free_ms head_us stage_us"
// and a "#" line with what gate 1 prints in its "chain" mode (iGPU waits, launches, submit), and the head at all R rows
void rl_mix(const char* path) {
    env(); jr.seed(5); const int N = (int)envf("REP", 7), rmax = (int)envf("RMAX", 14); FILE* f = fopen(path, "w"); fprintf(f, "cores visible: %d SM\n", SMS);
    for (int R = 1; R <= rmax; R++) {
        std::vector<std::vector<int>> v; if (R <= 8) v.push_back({R}); if (R > 1) for (int a : {R - R / 2, R - R / 2 + 1}) if (R - a > 0 && a <= 8 && !(a == R - R / 2 + 1 && R < 5)) v.push_back({a, R - a});
        for (auto& q : v) {
            std::vector<Grp*> g; int at = 0; for (size_t k = 0; k < q.size(); k++) { rows(k, q[k], at); at += q[k]; g.push_back(&G2[k]); }
            Res r = med([&] { return round_(g, false, true); }, 5), z = med([&] { return round_(g, true, true); }, N);
            double h = head(G2[0]), hr = 0; if (q.size() > 1) { G2[0].R = std::min(8, R); h = std::max(h, head(G2[0])); } G2[0].R = R; hr = head(G2[0]); G2[0].R = q[0];
            fprintf(f, "M %d %d %d %.3f %.3f %.1f %.1f\n", R, q[0], q.size() > 1 ? q[1] : 0, z.us / 1e3, r.us / 1e3, h, z.stage);
            fprintf(f, "# %d %d %d igpu_waits_ms %.3f launches %d submit_ms %.3f head_all_rows_us %.1f\n", R, q[0], q.size() > 1 ? q[1] : 0, z.istall / 1e3, z.launches, z.submit / 1e3, hr); fflush(f);
        }
    }
    int32_t er[2]; for (int k = 0; k < 2; k++) CK(cuMemcpyDtoH(&er[k], G2[k].err, 4)); fprintf(f, "index err flags %d %d\n", er[0], er[1]); fclose(f);
}
}
