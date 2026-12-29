// Times of attn.cu's launches against the served Triton kernels' CUDA builds: bench ARCH ATTN.cubin
// warm: a kind's launches back to back in one stream, 40 "layers" of their own picks and rings, us a layer.
// cold: the caches overwritten (a 160 MB fill) before each layer, timed by events around it.
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "attn.h"
#define CK(x) do { CUresult e_ = (x); if (e_) { const char* m = ""; cuGetErrorString(e_, &m); printf("ERR %d %s line %d\n", e_, m, __LINE__); exit(1); } } while (0)
typedef uint64_t P;
static const char* dir_gate1 = getenv("GATE1_TRI"); static const char* dir_chain = getenv("CHAIN");
struct TK { CUfunction f; int threads, shared; std::vector<char> t; };
static std::map<std::string, TK> tk;
static CUstream S;
static void load(const std::string& d, int arch) {
    std::ifstream m(d + "/manifest.txt"); std::string line;
    while (std::getline(m, line)) {
        std::istringstream s(line); std::string ar, nm, sym, a; int w, sh; s >> ar >> nm >> sym >> w >> sh;
        if (ar != std::to_string(arch)) continue;
        TK k; k.threads = w * 32; k.shared = sh;
        while (s >> a) { auto t = a.substr(a.find(':') + 1); k.t.push_back(t[0] == '*' ? 'p' : t[0]); }
        CUmodule mod; CK(cuModuleLoad(&mod, (d + "/" + ar + "/" + nm + ".cubin").c_str())); CK(cuModuleGetFunction(&k.f, mod, sym.c_str()));
        if (sh > 0) CK(cuFuncSetAttribute(k.f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, sh));
        tk[nm] = k;
    }
}
union V { P p; int i; float f; V(P x) : p(x) {} V(int x) { p = 0; i = x; } V(float x) { p = 0; f = x; } };
static void T(const char* n, int x, int y, int z, std::initializer_list<V> v) {
    TK& k = tk.at(n); V a[40] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    void* pp[40]; int i = 0; if (v.size() != k.t.size()) { printf("%s: %zu args of %zu\n", n, v.size(), k.t.size()); exit(1); }
    for (auto& q : v) a[i++] = q; for (int j = 0; j < i + 2; ++j) pp[j] = &a[j];
    CK(cuLaunchKernel(k.f, x, y, z, k.threads, 1, 1, k.shared, S, pp, 0));
}
template <class A> static void N(CUfunction f, tf_ds_card_grid g, A a) { void* pp[1] = {&a}; CK(cuLaunchKernel(f, g.x, g.y, g.z, g.threads, 1, 1, 0, S, pp, 0)); }
static P dev(size_t n) { CUdeviceptr p; CK(cuMemAlloc(&p, n)); CK(cuMemsetD8(p, 0, n)); return p; }
template <class X> static P up(const std::vector<X>& v) { CUdeviceptr p; CK(cuMemAlloc(&p, v.size() * sizeof(X))); CK(cuMemcpyHtoD(p, v.data(), v.size() * sizeof(X))); return p; }
static std::mt19937_64 rg(1);
static P bf(size_t n, float s) { std::normal_distribution<float> d(0, s); std::vector<uint16_t> v(n); for (auto& x : v) { float f = d(rg); uint32_t u; memcpy(&u, &f, 4); x = u >> 16; } return up(v); }
static P f32(size_t n, float s) { std::normal_distribution<float> d(0, s); std::vector<float> v(n); for (auto& x : v) x = d(rg); return up(v); }

int main(int c, char** v) {
    if (c < 3) return 1;
    const int arch = atoi(v[1]);
    CK(cuInit(0)); CUdevice d; CUcontext cx; CK(cuDeviceGet(&d, 0)); CK(cuDevicePrimaryCtxRetain(&cx, d)); CK(cuCtxSetCurrent(cx)); CK(cuStreamCreate(&S, 0));
    CUmodule m; CK(cuModuleLoad(&m, v[2])); std::map<std::string, CUfunction> k;
    for (const char* n : {"attn_score", "attn_value", "q_kv_norm", "kv_store", "rope_qd"}) CK(cuModuleGetFunction(&k[n], m, (std::string("tf_ds_card_") + n).c_str()));
    load(dir_gate1, arch); load(dir_chain, arch);
    CUmodule mt; CUfunction cmp2; CK(cuModuleLoad(&mt, (std::string(dir_chain) + "/torch.cubin").c_str())); CK(cuModuleGetFunction(&cmp2, mt, "tf_ds_compress2_kernel"));
    CUfunction scat; CK(cuModuleLoad(&mt, (std::string(dir_chain) + "/ops.cubin").c_str())); CK(cuModuleGetFunction(&scat, mt, "tf_ds_scatter_rows_kernel"));
    CUfunction gath; CK(cuModuleLoad(&mt, (std::string(dir_chain) + "/movement.cubin").c_str())); CK(cuModuleGetFunction(&gath, mt, "tf_gather_rows_kernel"));
    const int L = 40, MR = 16; const size_t POOL = 262144;
    P q = bf(MR * 64 * 512, .35f), ring = bf(L * 144 * 512, 1), codes = dev(POOL * 256), sc = dev(POOL * 32), junk = dev(160 << 20);
    { std::vector<uint32_t> r(POOL * 64); for (auto& x : r) x = rg() & 0x77777777; CK(cuMemcpyHtoD(codes, r.data(), r.size() * 4)); std::vector<uint8_t> s(POOL * 32); for (auto& x : s) x = 40 + rg() % 24; CK(cuMemcpyHtoD(sc, s.data(), s.size())); }
    std::vector<int64_t> pos, slot, zero(64, 0), ix, tgt, rslot, gi;
    for (int i = 0; i < MR; ++i) { pos.push_back(100001 + i); slot.push_back((100001 + i) % 144); tgt.push_back(5000 + i); rslot.push_back((100001 + i) % 64); int g = (100001 + i) / 2 * 2; gi.push_back(g % 64); gi.push_back((g + 1) % 64); }
    for (int l = 0; l < L; ++l) for (int r = 0; r < MR; ++r) { std::vector<int64_t> x; for (int j = 0; j < 512; ++j) x.push_back(rg() % POOL); std::sort(x.begin(), x.end()); ix.insert(ix.end(), x.begin(), x.end()); }
    P posb = up(pos), slotb = up(slot), z = up(zero), idx = up(ix), tb = up(tgt), rsb = up(rslot), gib = up(gi), sink = f32(64, 1), cs = f32(200000 * 32, .7f), suh = dev(64 * 512 * 2);
    P pm = dev(MR * 64 * 40 * 4), pl = dev(MR * 64 * 40 * 4), po = dev((size_t)MR * 64 * 10 * 2048), o = dev(MR * 64 * 1024), xh = dev(MR * 64 * 1024);
    P x = bf(MR * 1280, 1), y = bf(MR * 512, 1), w = bf(1280, .4f), qo = dev(MR * 2560), h0 = dev(MR * 2560), h1 = dev(MR * 2560), ko = dev(MR * 1024), iq = bf(MR * 4096, 1), iqo = dev(MR * 8192);
    P kv = f32(MR * 512, 1), gt = f32(MR * 512, 1), rk = f32(64 * 512, 1), rs = f32(64 * 512, 1), kg = dev(MR * 4096), sg = dev(MR * 4096), lat = dev(MR * 1024), lat2 = dev(MR * 1024);
    const float scale = 0.04419417382415922f;
    typedef std::function<void(int, int)> F;  // (rows, layer)
    auto attn = [&](bool comp, bool value) -> F { return [=, &k](int R, int l) {
        const int n = comp ? 512 : 0;
        tf_ds_card_attn_args a{}; a.q = q; a.ring = ring + (P)l * 144 * 1024; a.codes = codes; a.scales = sc; a.idx = idx + (P)l * MR * 4096; a.pos = posb; a.rbase = a.cbase = z; a.sink = sink; a.scores = po;
        a.out = o; a.cos = a.sin = cs; a.suh = suh; a.xh = xh; a.rows = R; a.heads = 64; a.ring_size = 144; a.n_idx = n; a.gh = 8; a.flags = 1; a.scale = scale;
        if (!tf_ds_card_attn_args_ok(&a, R)) { puts("attn args"); exit(1); }
        if (value) N(k["attn_value"], tf_ds_card_attn_value_grid(R, 64), a); else N(k["attn_score"], tf_ds_card_attn_score_grid(R, 64, n), a); }; };
    auto both = [](F a, F b) -> F { return [=](int R, int l) { a(R, l); b(R, l); }; };
    F tpw = [&](int R, int l) { P g = ring + (P)l * 144 * 1024; T("attnw", R, 4, 8, {q, g, z, g, g, posb, posb, pm, pl, po, sink, o, scale, 144, 0, z, z}); };
    F tpc = [&](int R, int l) { P g = ring + (P)l * 144 * 1024; T("attnc", R, 4, 8, {q, g, z, codes, sc, idx + (P)l * MR * 4096, posb, pm, pl, po, sink, o, scale, 144, 512, z, z}); };
    F tm = [&](int R, int) { T("merge", R, 64, 1, {pm, pl, po, sink, o, cs, cs, posb, suh, xh, R}); };
    auto scatter = [&](P src, P ids, P dst, int R) { long long ld = 2048; int rr = R; void* pp[] = {&src, &ld, &ids, &dst, &ld, &ld, &rr}; CK(cuLaunchKernel(scat, R, 1, 1, 256, 1, 1, 0, S, pp, 0)); };
    const P invalid = dev(16);
    auto gather = [&](P src, P ids, P dst, int R) { uint64_t n = R, all = 64, bytes = 2048; P bad = invalid; void* pp[] = {&src, &dst, &ids, &n, &all, &bytes, &bad}; CK(cuLaunchKernel(gath, R, 1, 1, 256, 1, 1, 0, S, pp, 0)); };
    std::vector<std::pair<std::string, F>> K;
    for (bool comp : {false, true}) {
        const std::string t = comp ? "core picks " : "core window ";
        K.push_back({t + "triton", both(comp ? tpc : tpw, tm)});
        K.push_back({t + "card", both(attn(comp, false), attn(comp, true))});
        K.push_back({t + "card, score alone", attn(comp, false)});
        K.push_back({t + "card, value alone", attn(comp, true)});
    }
    K.push_back({"q_kv_norm triton", [&](int R, int l) { T("qkvi", R, 4, 1, {x, 1280, w, qo, 1280, 1e-20f, suh, h0, suh, h1, y, w, cs, cs, posb, ko, ring + (P)l * 144 * 1024, slotb, 144}); }});
    K.push_back({"q_kv_norm card", [&](int R, int l) { tf_ds_card_q_kv_norm_args a{x, w, qo, suh, h0, suh, h1, y, w, cs, cs, posb, ko, ring + (P)l * 144 * 1024, slotb, 1280, R, 1e-20f, 0}; N(k["q_kv_norm"], tf_ds_card_q_kv_norm_grid(R), a); }});
    K.push_back({"rope+qd triton", [&](int R, int) { T("ropeiq", R, 2, 1, {iq, cs, cs, posb}); T("fp4qd", 4 * R, 1, 1, {iq, iqo, R * 128}); }});
    K.push_back({"rope_qd card", [&](int R, int) { tf_ds_card_rope_qd_args a{iq, iqo, cs, cs, posb, R, 0}; N(k["rope_qd"], tf_ds_card_rope_qd_grid(R), a); }});
    K.push_back({"compressor chain (8 launches: ops, movement, torch, triton)", [&](int R, int) {
        scatter(kv, rsb, rk, R); scatter(gt, rsb, rs, R); gather(rk, gib, kg, 2 * R); gather(rs, gib, sg, 2 * R);
        { P a[] = {kg, sg, lat2}; int g = R, cc = 512; void* pp[] = {&a[0], &a[1], &a[2], &g, &cc}; CK(cuLaunchKernel(cmp2, 2 * R, 1, 1, 256, 1, 1, 0, S, pp, 0)); }
        T("rmsnorm512", R, 1, 1, {lat2, 512, w, lat, 512, 1e-20f}); T("rope512", R, 1, 1, {lat, cs, cs, posb}); T("store512", R, 1, 1, {lat, 512, codes, sc, tb}); }});
    auto store = [&](int dd, int fl) -> F { return [=, &k](int R, int) { tf_ds_card_kv_store_args a{fl ? kv : y, gt, rk, rs, rsb, gib, w, lat, cs, cs, posb, codes, sc, tb, R, dd, fl, 1e-20f}; N(k["kv_store"], tf_ds_card_kv_store_grid(R, dd), a); }; };
    K.push_back({"kv_store card (ratio 2, 512)", store(512, 2)});
    K.push_back({"index key chain (3 launches, triton)", [&](int R, int) { T("rmsnorm128", R, 1, 1, {y, 128, w, lat, 128, 1e-20f}); T("rope128", R, 1, 1, {lat, cs, cs, posb}); T("store128", R, 1, 1, {lat, 128, codes, sc, tb}); }});
    K.push_back({"kv_store card (index key, 128)", store(128, 0)});
    // the chain and kv_store must do the same work: the same latents and pool rows from the same inputs
    for (auto name : {"compressor chain", "kv_store card (ratio 2"}) for (auto& [n, f] : K) if (n.rfind(name, 0) == 0) {
        static std::vector<uint8_t> was; std::vector<uint8_t> got(8 * (1024 + 256 + 32));
        CK(cuMemsetD8(lat, 0, 8192)); CK(cuMemsetD8(codes + 5000 * 256, 0, 2048)); CK(cuMemsetD8(sc + 5000 * 32, 0, 256)); CK(cuMemsetD8(kg, 0, MR * 4096)); CK(cuMemsetD8(sg, 0, MR * 4096));
        f(8, 0); CK(cuStreamSynchronize(S)); CK(cuMemcpyDtoH(got.data(), codes + 5000 * 256, 2048)); CK(cuMemcpyDtoH(got.data() + 2048, sc + 5000 * 32, 256));
        if (was.empty()) was = got; else { size_t d = 0, nz = 0; for (size_t i = 0; i < 2304; ++i) { d += was[i] != got[i]; nz += got[i] != 0; } printf("chain against kv_store, 8 rows: %zu of 2304 pool bytes differ (%zu not zero)\n", d, nz); }
    }
    { uint32_t bad = 0; CK(cuMemcpyDtoH(&bad, invalid, 4)); if (bad) { puts("gather: a row out of range"); return 1; } }
    const int RS[] = {1, 2, 3, 4, 6, 8}; CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
    const bool cold = !getenv("WARM_ONLY");
    printf("us a layer: warm median (min-max of 15 batches of 200)%s\n%-50s", cold ? " | cold median of 60" : "", "rows"); for (int R : RS) printf("%26d", R); puts("");
    for (auto& [name, f] : K) {
        printf("%-50s", name.c_str());
        for (int R : RS) {
            std::vector<double> t; for (int l = 0; l < 60; ++l) f(R, l % L); CK(cuStreamSynchronize(S));
            for (int b = 0; b < 15; ++b) { auto s = std::chrono::steady_clock::now(); for (int i = 0; i < 200; ++i) f(R, i % L); CK(cuStreamSynchronize(S)); t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s).count() / 200); }
            std::sort(t.begin(), t.end()); std::vector<double> u;
            if (cold) for (int i = 0; i < 60; ++i) { CK(cuMemsetD32Async(junk, i, 40 << 20, S)); CK(cuEventRecord(e0, S)); f(R, i % L); CK(cuEventRecord(e1, S)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); u.push_back(ms * 1000); }
            std::sort(u.begin(), u.end()); char s[64]; snprintf(s, 64, cold ? "%.2f (%.1f-%.1f) |%.1f" : "%.2f (%.1f-%.1f)", t[7], t[0], t[14], cold ? u[30] : 0); printf("%26s", s); fflush(stdout);
        }
        puts("");
    }
}
