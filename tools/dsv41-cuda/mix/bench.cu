// Times a decode layer's residual work (two sublayer entries: the pending post, the collapse + norm + two input rotations, the
// mixes, the Sinkhorn), 40 layers of the real mixing weights back to back, by each candidate:
//   tri4  production's Triton kernels as gate 1 ran them: _hc_post_only, _hc_finish_s, _hc_mix_part, _hc_sinkhorn
//   tri2  the same source as HC_INLINE serves it: _hc_mix_part posted, _hc_finish_s with its Sinkhorn programs
//   exl2  ExLlamaV3's launch folds (hc_fuse.cuh hc_apply_partials_kernel, hc_mix.cu hc_mix_finalize_kernel NORM), below, taken
//         to bf16 streams, two partials, the carried pre and the two rotations
//   row+coef, site  mix.cu
// ONLY="name,name" times those alone.
// usage: bench MIX.FATBIN TRI_DIR RANK0.BIN RANK0.IDX [rows ...]      (RANK0.IDX: "offset" of each hc_*_fn, a line each)
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#define main mix_cu_has_no_main
#include "../../../zig/kernels/cuda/dsv41_card/mix.cu"
#undef main

// ---- ExLlamaV3's folds. Copyright (c) 2025 Turboderp, MIT License; changed as said above.
namespace {
constexpr int XT = 64, XC = 80;   // threads a stream's chunk, chunks a row (hc_mix_num_chunks: 256 columns)
__device__ __forceinline__ float down_sum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_down_sync(ALL, v, o); return v; }
}
__global__ __launch_bounds__(4 * XT) void exl_apply_partials(tf_ds_card_hc_args a) {   // grid (20, R)
    const int r = blockIdx.y, g = threadIdx.x / XT, t = threadIdx.x % XT, cd = blockIdx.x * 256 + t * 4;
    const Coef k = load_coef(a.post, a.comb, r, g);
    float4 w[24];
#pragma unroll
    for (int j = 0; j < 24; ++j) w[j] = *reinterpret_cast<const float4*>(gp<const float>(a.fn) + j * WIDE + g * D + cd);
    __shared__ uint2 xs[4][XT];
    xs[g][t] = *reinterpret_cast<const uint2*>(gp<const uint16_t>(a.x) + (int64_t)r * WIDE + g * D + cd);
    const float4 y0 = *reinterpret_cast<const float4*>(gp<const float>(a.g[0]) + (int64_t)r * D + cd), y1 = *reinterpret_cast<const float4*>(gp<const float>(a.g[1]) + (int64_t)r * D + cd);
    __syncthreads();
    float x[4][4], y[4], acc[25];
    const float ys[4] = {y0.x + y1.x, y0.y + y1.y, y0.z + y1.z, y0.w + y1.w};
    unpack(pack(ys), y);
#pragma unroll
    for (int h = 0; h < 4; ++h) unpack(xs[h][t], x[h]);
    const uint2 o = post_stream(k, y, x);
    *reinterpret_cast<uint2*>(gp<uint16_t>(a.xo) + (int64_t)r * WIDE + g * D + cd) = o;
    float s[4];
    unpack(o, s);
    acc[24] = fmaf(s[3], s[3], fmaf(s[2], s[2], fmaf(s[1], s[1], s[0] * s[0])));
#pragma unroll
    for (int j = 0; j < 24; ++j) acc[j] = fmaf(s[0], w[j].x, fmaf(s[1], w[j].y, fmaf(s[2], w[j].z, s[3] * w[j].w)));
    __shared__ float red[4][2][25];
#pragma unroll
    for (int j = 0; j < 25; ++j) { const float v = down_sum(acc[j]); if (t % 32 == 0) red[g][t / 32][j] = v; }
    __syncthreads();
    if (t < 25) gp<float>(a.part)[((int64_t)r * XC + g * 20 + blockIdx.x) * 32 + t] = red[g][0][t] + red[g][1][t];
}
__global__ __launch_bounds__(NT) void exl_finalize(tf_ds_card_hc_args a) {   // grid R; the row by all threads, then the Sinkhorn by warp 0
    __shared__ float red[8][25], m[25], sh[8];
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane < 25) { float v = 0; for (int i = warp; i < XC; i += 8) v += gp<const float>(a.part)[((int64_t)r * XC + i) * 32 + lane]; red[warp][lane] = v; }
    __syncthreads();
    if (threadIdx.x < 25) { float v = 0; for (int w = 0; w < 8; ++w) v += red[w][threadIdx.x]; m[threadIdx.x] = v; }
    __syncthreads();
    if (warp == 0) {
        const float rm = 1.f / sqrtf(m[24] / WIDE + a.eps), *sc = gp<const float>(a.scale), *ba = gp<const float>(a.base);
        if (lane < 4) { gp<float>(a.pre_out)[r * 4 + lane] = 1.f / (1.f + exp_(-fmaf(m[lane] * rm, sc[0], ba[lane]))) + a.hc_eps; gp<float>(a.post)[r * 4 + lane] = 2.f / (1.f + exp_(-fmaf(m[4 + lane] * rm, sc[1], ba[4 + lane]))); }
        const int l = lane & 15;
        float v = fmaf(m[8 + l] * rm, sc[2], ba[8 + l]), mx = fmaxf(v, __shfl_xor_sync(ALL, v, 1));
        mx = fmaxf(mx, __shfl_xor_sync(ALL, mx, 2));
        v = __expf(v - mx);
        v = __fdividef(v, xadd<2>(xadd<1>(v))) + a.hc_eps;
        v = __fdividef(v, xadd<8>(xadd<4>(v)) + a.hc_eps);
        for (int i = 1; i < a.iters; ++i) { v = __fdividef(v, xadd<2>(xadd<1>(v)) + a.hc_eps); v = __fdividef(v, xadd<8>(xadd<4>(v)) + a.hc_eps); }
        if (lane < 16) gp<float>(a.comb)[r * 16 + lane] = v;
    }
    // the collapse of the stored streams into `out`, then norm_row (their half collapse is also written and read back)
    for (int c = 0; c < NQ; ++c) {
        const int col = c * 1024 + threadIdx.x * 4;
        float x[4][4], v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) unpack(*reinterpret_cast<const uint2*>(gp<const uint16_t>(a.xo) + (int64_t)r * WIDE + j * D + col), x[j]);
        const float* p = gp<const float>(a.pre_in) + r * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = fmaf(p[3], x[3][e], fmaf(p[2], x[2][e], fmaf(p[1], x[1][e], p[0] * x[0][e])));
        *reinterpret_cast<uint2*>(gp<uint16_t>(a.out) + (int64_t)r * D + col) = pack(v);
    }
    __syncthreads();
    norm_row(a, r, sh);
}

#define CK(x) do { auto e_ = (x); if ((int)e_) { printf("error %d line %d\n", (int)e_, __LINE__); exit(1); } } while (0)
typedef uint64_t P;
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Tk { CUfunction f; int threads, shared, n; };
static std::map<std::string, Tk> tk;
union V { uint64_t p; int i; float f; V() : p(0) {} V(uint64_t x) : p(x) {} V(int x) : p(0) { i = x; } V(float x) : p(0) { f = x; } };
static void T(const std::string& n, int gx, int gy, int gz, std::vector<V> v) {
    Tk& k = tk.at(n);
    if ((int)v.size() != k.n) { printf("%s: %zu args, wants %d\n", n.c_str(), v.size(), k.n); exit(1); }
    v.push_back(V()); v.push_back(V());
    void* p[40];
    for (size_t i = 0; i < v.size(); ++i) p[i] = &v[i];
    CK(cuLaunchKernel(k.f, gx, gy, gz, k.threads, 1, 1, k.shared, 0, p, nullptr));
}
static P dev(size_t n, int fill = 0) { void* p; CK(cudaMalloc(&p, n)); CK(cudaMemset(p, fill, n)); return (P)p; }
template <class X> static P dev(const std::vector<X>& v) { P p = dev(v.size() * sizeof(X)); CK(cudaMemcpy((void*)p, v.data(), v.size() * sizeof(X), cudaMemcpyHostToDevice)); return p; }

int main(int ac, char** av) {
    if (ac < 5) return 2;
    CK(cudaSetDevice(0));
    void* tmp; CK(cudaMalloc(&tmp, 16));
    CUmodule mod; CK(cuModuleLoad(&mod, av[1]));
    std::map<std::string, CUfunction> cf;
    for (const char* n : {"hc_site", "hc_row", "hc_coef", "hc_post", "rmsnorm", "embed_init", "tap", "collapse", "engram_gate"}) CK(cuModuleGetFunction(&cf[n], mod, (std::string("tf_ds_card_") + n).c_str()));
    auto card = [&](const char* n, int grid, auto a) { void* p[1] = {&a}; CK(cuLaunchKernel(cf[n], grid, 1, 1, 256, 1, 1, 0, 0, p, nullptr)); };
    { std::ifstream m(std::string(av[2]) + "/manifest.txt"); std::string line; while (getline(m, line)) { std::istringstream s(line); std::string n, sym, t; Tk k; s >> n >> sym >> k.threads >> k.shared; k.n = 0; while (s >> t) ++k.n;
        CUmodule q; CK(cuModuleLoad(&q, (std::string(av[2]) + "/" + n + ".cubin").c_str())); CK(cuModuleGetFunction(&k.f, q, sym.c_str())); CK(cuFuncSetAttribute(k.f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, k.shared)); tk[n] = k; } }
    const size_t FN = 24ull * WIDE * 4;
    std::vector<size_t> off; { std::ifstream f(av[4]); size_t o; while (f >> o) off.push_back(o); }
    const int NS = off.size();   // 80 sites
    P fn = dev(FN * NS);
    { std::ifstream f(av[3], std::ios::binary); std::vector<char> b(FN); for (int i = 0; i < NS; ++i) { f.seekg(off[i]); f.read(b.data(), FN); CK(cudaMemcpy((void*)(fn + i * FN), b.data(), FN, cudaMemcpyHostToDevice)); } }
    std::mt19937 rg(1); std::normal_distribution<float> nd;
    auto rnd = [&](size_t n, float sc) { std::vector<float> v(n); for (auto& x : v) x = nd(rg) * sc; return dev(v); };
    auto bf = [&](size_t n, float sc) { std::vector<uint16_t> v(n); for (auto& x : v) { float f = nd(rg) * sc; uint32_t u; memcpy(&u, &f, 4); x = u >> 16; } return dev(v); };
    P scale = dev(std::vector<float>{.8f, 1.1f, .6f}), base = rnd(32, .5f), nw = bf(D, .5f), suh = dev(std::vector<uint16_t>(D, 0x3c00));
    int sm = 0; cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0); printf("%d SMs, %d sites; us a layer (two entries): median (min .. max of 21 passes of 40 layers)\n", sm, NS);
    std::vector<int> rows; for (int i = 5; i < ac; ++i) rows.push_back(atoi(av[i])); if (rows.empty()) rows = {1, 2, 3, 4, 6, 8, 16};
    auto time = [&](const char* n, int R, int per, std::function<void(int)> f) { if (getenv("ONLY") && !strstr(getenv("ONLY"), n)) return; std::vector<double> t; for (int i = 0; i < 23; ++i) { CK(cudaDeviceSynchronize()); double t0 = now(); for (int s = 0; s < NS; ++s) f(s); CK(cudaDeviceSynchronize()); if (i > 1) t.push_back((now() - t0) / NS * per); }
        std::sort(t.begin(), t.end()); printf("  %-26s rows %2d  %7.2f  (%.2f .. %.2f)\n", n, R, t[t.size() / 2], t[0], t.back()); fflush(stdout); };
    for (int R : rows) {
        const size_t r = R; const int rb = R == 1 ? 1 : R == 2 ? 2 : R == 3 ? 3 : R <= 6 ? (R == 5 ? 3 : R == 6 ? 2 : 4) : R <= 12 ? 4 : 8;
        P h[2] = {bf(r * WIDE, 1), bf(r * WIDE, 1)}, G = rnd(4 * r * D, .5f), post = rnd(r * 4, 0), comb = rnd(r * 16, 0), pre[2] = {rnd(r * 4, 1), rnd(r * 4, 1)}, out = dev(r * D * 2), part = dev(r * 80 * 128), cnt = dev(TF_DS_CARD_HC_CNT_BYTES), ro = dev(2 * r * D * 2);
        auto A = [&](int s, int np) { tf_ds_card_hc_args a{}; a.x = h[s & 1]; a.xo = h[~s & 1]; for (int i = 0; i < np; ++i) a.g[i] = G + (P)i * r * D * 4; a.post = post; a.comb = comb; a.fn = fn + s * FN; a.scale = scale; a.base = base; a.pre_in = pre[s & 1]; a.pre_out = pre[~s & 1]; a.nw = nw; a.out = out; a.part = part; a.cnt = cnt;
            a.rot_s[0] = a.rot_s[1] = suh; a.rot_o[0] = ro; a.rot_o[1] = ro + r * D * 2; a.eps = 1e-20f; a.hc_eps = 1e-6f; a.rows = R; a.np = np; a.iters = 20; return a; };
        auto fin = [&](const char* n, int gy, const tf_ds_card_hc_args& a) { T(n, R, gy, 1, {a.xo, a.part, a.base, a.scale, a.pre_in, a.nw, a.out, a.pre_out, a.post, a.comb, a.eps, a.hc_eps, suh, a.rot_o[0], suh, a.rot_o[1], a.out, a.out, a.out, a.out}); };
        const std::string b = std::to_string(rb);
        for (int s = 0; s < NS; ++s) card("hc_site", tf_ds_card_hc_site_grid(R), A(s, 2));   // sane post / comb / pre
        for (int pass = 0; pass < 2; ++pass) {
            time("tri4", R, 2, [&](int s) { auto a = A(s, 2); T("post2", R, 40, 1, {a.x, a.xo, G, (int)(R * D), post, comb}); fin("fin", 11, a); T("mix" + b, (R + rb - 1) / rb, 40, 3, {a.xo, a.xo, a.xo, 0, post, comb, a.fn, part, R}); T("sink", R, 1, 1, {part, base, scale, a.pre_out, post, comb, a.eps, a.hc_eps}); });
            time("tri2", R, 2, [&](int s) { auto a = A(s, 2); T("mixp2_" + b, (R + rb - 1) / rb, 40, 3, {a.x, a.xo, G, (int)(R * D), post, comb, a.fn, part, R}); fin("fins", 12, a); });
            time("exl2", R, 2, [&](int s) { auto a = A(s, 2); exl_apply_partials<<<dim3(20, R), 256>>>(a); exl_finalize<<<R, 256>>>(a); });
            time("row+coef", R, 2, [&](int s) { auto a = A(s, 2); card("hc_row", tf_ds_card_hc_row_grid(R), a); a.x = a.xo; card("hc_coef", tf_ds_card_hc_coef_grid(R), a); });
            time("site", R, 2, [&](int s) { card("hc_site", tf_ds_card_hc_site_grid(R), A(s, 2)); });
        }
        time("site, np 4 every other", R, 2, [&](int s) { card("hc_site", tf_ds_card_hc_site_grid(R), A(s, s & 1 ? 2 : 4)); });
        time("one hc_row", R, 1, [&](int s) { card("hc_row", tf_ds_card_hc_row_grid(R), A(s, 2)); });
        time("one hc_row, no rotation", R, 1, [&](int s) { auto a = A(s, 2); a.rot_s[0] = a.rot_s[1] = 0; card("hc_row", tf_ds_card_hc_row_grid(R), a); });
        time("one hc_coef", R, 1, [&](int s) { auto a = A(s, 2); card("hc_coef", tf_ds_card_hc_coef_grid(R), a); });
        time("one tri fin", R, 1, [&](int s) { fin("fin", 11, A(s, 2)); });
        time("one tri mix", R, 1, [&](int s) { auto a = A(s, 2); T("mix" + b, (R + rb - 1) / rb, 40, 3, {a.xo, a.xo, a.xo, 0, post, comb, a.fn, part, R}); });
        time("one tri sink", R, 1, [&](int s) { auto a = A(s, 2); T("sink", R, 1, 1, {part, base, scale, a.pre_out, post, comb, a.eps, a.hc_eps}); });
        P kv = bf(r * 5 * D, .7f), qk = rnd(4 * D, .3f), ids = dev(std::vector<int64_t>(R, 1)), sm_ = dev(r * WIDE * 2);
        time("hc_post", R, 1, [&](int s) { card("hc_post", 5 * R, A(s, 2)); });
        time("rmsnorm 1280 + 2 rot", R, 1, [&](int) { tf_ds_card_rmsnorm_args a{}; a.x = out; a.w = nw; a.out = sm_; a.xs = a.os = 1280; a.d = 1280; a.rows = R; a.eps = 1e-20f; a.rot_s[0] = a.rot_s[1] = suh; a.rot_o[0] = ro; a.rot_o[1] = ro + r * D * 2; card("rmsnorm", R, a); });
        time("embed_init", R, 1, [&](int) { card("embed_init", 5 * R, tf_ds_card_embed_args{nw - 2 * D, ids, sm_, pre[0], R, 0}); });
        time("tap", R, 1, [&](int) { card("tap", 5 * R, tf_ds_card_collapse_args{h[0], 0, sm_, D, R, 0}); });
        time("engram_gate + post", R, 1, [&](int) { tf_ds_card_engram_args a{}; a.h = h[0]; a.kv = kv; a.qk = qk; a.out = sm_; a.g[0] = G; a.g[1] = G + r * D * 4; a.post = post; a.comb = comb; a.eps = 1e-20f; a.rows = R; a.np = 2; card("engram_gate", R, a); });
    }
}
