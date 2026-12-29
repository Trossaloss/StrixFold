/* Times route.cu's kernels and the candidates they were chosen against, on the card alone: 200 launches queued behind a
 * spinning kernel, between two events, over 40 layers' worth of distinct buffers (more than the 4090's L2); the figure is
 * microseconds a launch (or a pair of launches), the gap between launches included. Median, least and most of 15 rounds.
 * bench GATE_CUBIN_DIR: the Triton kernels gate<rows>.cubin and route.cubin (gate1/tri/86). */
#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>
#include "../../../zig/kernels/cuda/dsv41_card/route.cu"
#include "candidates.cu"

extern "C" __global__ void spin_kernel(long long ns) {
    long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    while (t - t0 < ns);
}
#define CK(e) do { auto r_ = (e); if ((int)r_) { printf("error %d at line %d\n", (int)r_, __LINE__); exit(1); } } while (0)
typedef uint64_t P;
static P dev(size_t n, int fill) { void* p; CK(cudaMalloc(&p, n)); CK(cudaMemset(p, fill, n)); return (P)p; }
constexpr int NL = 40, LAUNCHES = 200;
static cudaStream_t S;

static void timed(const char* what, int rows, const std::function<void(int)>& f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> v;
    for (int k = 0; k < 16; ++k) {
        spin_kernel<<<1, 1, 0, S>>>(3000000);
        CK(cudaEventRecord(a, S));
        for (int i = 0; i < LAUNCHES; ++i) f(i % NL);
        CK(cudaEventRecord(b, S));
        CK(cudaStreamSynchronize(S));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        if (k) v.push_back(ms * 1000 / LAUNCHES);
    }
    std::sort(v.begin(), v.end());
    printf("%-34s rows %2d  %6.2f us  (%.2f .. %.2f)\n", what, rows, v[v.size() / 2], v.front(), v.back());
    fflush(stdout);
}

int main(int argc, char** argv) {
    CK(cudaStreamCreate(&S));
    const std::string dir = argc > 1 ? argv[1] : "";
    CUmodule mr; CUfunction fr;
    const bool tri = !dir.empty();
    if (tri) { CK(cuModuleLoad(&mr, (dir + "/route.cubin").c_str())); CK(cuModuleGetFunction(&fr, mr, "_route_parts")); }
    // arbitrary finite contents: the kernels' work does not depend on the values (head_topk's: see below)
    const P w = dev((size_t)NL * 384 * 5120 * 2, 0x12), x = dev((size_t)NL * 16 * 5120 * 2, 0x3e), bias = dev(NL * 384 * 4, 0x3e);
    const P pick = dev(16 * 7 * 4, 0), wts = dev(16 * 7 * 4, 0), scr = dev(TF_DS_CARD_GATE_SCRATCH(16), 0), s = dev(16 * 20 * 384 * 4, 0);
    const P g = dev((size_t)NL * 16 * 2304 * 4, 0x3e), suh = dev(2304 * 2, 0x3c), h = dev(16 * 2304 * 2, 0), sum = dev((size_t)NL * 16 * 5120 * 4, 0x3e), o = dev(16 * 5120 * 4, 0);
    constexpr int V = 129280, HB = 10;                         // ten logits buffers of 4 rows
    const P lg = dev((size_t)HB * 4 * V * 4, 0), as = dev(16 * 16, 0), ts = dev(TF_DS_CARD_TOPK_SCRATCH(16, V), 0), out = dev(16 * 528, 0);
    { std::vector<float> v((size_t)HB * 4 * V); uint32_t q = 1; for (auto& e : v) { float t = 0; for (int i = 0; i < 6; ++i) { q = q * 1664525u + 1013904223u; t += (q >> 8) * 0x1p-24f - 0.5f; } e = 3 * t; } CK(cudaMemcpy((void*)lg, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); }
    for (int R : {1, 2, 3, 4, 8, 16}) {
        auto X = [&](int l) { return x + (size_t)l * 16 * 5120 * 2; };
        auto Wt = [&](int l) { return w + (size_t)l * 384 * 5120 * 2; };
        auto B = [&](int l) { return bias + (size_t)l * 384 * 4; };
        auto route = [&](int l, P src, int kc) { tf_ds_card_route_parts<<<R, 256, 0, S>>>(tf_ds_card_route_parts_args{src, B(l), pick, wts, 1.5f, 384, 384, 6, 7, kc}); };
        timed("gate_route", R, [&](int l) { tf_ds_card_gate_route<<<dim3(24, 10), 128, 0, S>>>(tf_ds_card_gate_route_args{X(l), Wt(l), B(l), pick, wts, scr, 5120, 1.5f, 384, R, 6, 7, 0}); });
        timed("gate_parts + route_parts", R, [&](int l) {
            tf_ds_card_gate_parts<<<dim3(24, 10), 128, 0, S>>>(tf_ds_card_gate_parts_args{X(l), Wt(l), s, 5120, R, 0});
            route(l, s, 20); });
        timed("  gate_parts alone", R, [&](int l) { tf_ds_card_gate_parts<<<dim3(24, 10), 128, 0, S>>>(tf_ds_card_gate_parts_args{X(l), Wt(l), s, 5120, R, 0}); });
        timed("  route_parts alone", R, [&](int l) { route(l, s, 20); });
        if (tri && R <= 8) {
            CUmodule mg; CUfunction fg;
            CK(cuModuleLoad(&mg, (dir + "/gate" + std::to_string(R) + ".cubin").c_str())); CK(cuModuleGetFunction(&fg, mg, "_rowmm_parts"));
            auto G = [&](int l) { P a = X(l), b = Wt(l), c = s, z = 0; int xs = 5120, r = R; void* p[] = {&a, &xs, &b, &c, &r, &z, &z}; CK(cuLaunchKernel(fg, 384 / (R <= 6 ? 16 : 8), 20, 1, 64, 1, 1, 0, (CUstream)S, p, 0)); };
            auto Q = [&](int l) { P a = s, b = B(l), c = pick, d = wts, z = 0; float sc = 1.5f; int id = 384; void* p[] = {&a, &b, &c, &d, &sc, &id, &z, &z}; CK(cuLaunchKernel(fr, R, 1, 1, 32, 1, 1, 0, (CUstream)S, p, 0)); };
            timed("Triton _rowmm_parts + _route_parts", R, [&](int l) { G(l); Q(l); });
            CK(cudaStreamSynchronize(S)); CK(cuModuleUnload(mg));
        }
        timed("ExLlamaV3 gemv_rows + route_parts", R, [&](int l) {
            const auto a = (const uint16_t*)X(l); const auto b = (const __half*)Wt(l);
            if (R == 1) routing_gemv_rows_kernel<float, 1, true><<<384, 128, 0, S>>>(a, b, (float*)s, 5120, 384, R);
            else routing_gemv_rows_kernel<float, 4, true><<<dim3(384, (R + 3) / 4), 128, 0, S>>>(a, b, (float*)s, 5120, 384, R);
            route(l, s, 0); });
        timed("  ExLlamaV3 gemv_rows alone", R, [&](int l) {
            const auto a = (const uint16_t*)X(l); const auto b = (const __half*)Wt(l);
            if (R == 1) routing_gemv_rows_kernel<float, 1, true><<<384, 128, 0, S>>>(a, b, (float*)s, 5120, 384, R);
            else routing_gemv_rows_kernel<float, 4, true><<<dim3(384, (R + 3) / 4), 128, 0, S>>>(a, b, (float*)s, 5120, 384, R); });
        auto LG = [&](int l) { tf_ds_card_gate_logits<<<dim3(384, (R + 3) / 4), 128, 0, S>>>(tf_ds_card_gate_logits_args{X(l), Wt(l), s, 5120, R, 0}); };
        timed("gate_logits + route_parts", R, [&](int l) { LG(l); route(l, s, 0); });
        timed("  gate_logits alone", R, LG);
        timed("swiglu_rot", R, [&](int l) { const P q = g + (size_t)l * 16 * 2304 * 4; tf_ds_card_swiglu_rot<<<tf_ds_card_swiglu_rot_grid(R, 2304), 128, 0, S>>>(tf_ds_card_swiglu_args{q, q, suh, h, 2304, 2304, R, 2304, 10.f, 0}); });
        timed("moe_add, 2 inputs", R, [&](int l) { const P q = sum + (size_t)l * 16 * 5120 * 4; tf_ds_card_moe_add<<<tf_ds_card_moe_add_grid(R * 5120), 128, 0, S>>>(tf_ds_card_moe_add_args{q, 0, q, 0, o, R * 5120, 0, 0}); });
        if (R > 4) continue;
        auto L = [&](int l) { return lg + (size_t)(l % HB) * 4 * V * 4; };
        timed("head_argmax", R, [&](int l) { tf_ds_card_head_argmax<<<dim3(32, R), 256, 0, S>>>(tf_ds_card_head_argmax_args{L(l), out, as, V, V, R}); });
        timed("  argmax_rows (a row a block)", R, [&](int l) { tf_ds_card_argmax_rows<<<R, 1024, 0, S>>>((const float*)L(l), V, V, (uint32_t*)out); });
        timed("head_topk, want 64", R, [&](int l) { tf_ds_card_head_topk<<<dim3(32, R), 1024, 0, S>>>(tf_ds_card_head_topk_args{L(l), out, ts, V, 528, V, R, 64, 1}); });
        timed("  aux.head_topk (a row a block)", R, [&](int l) { cand_head_topk<<<R, 1024, 0, S>>>((const float*)L(l), V, V, 1, 64, (uint8_t*)out, 528); });
    }
    timed("copy_rows16, 10 KB rows", 4, [&](int l) { tf_ds_card_copy_rows16<<<dim3(3, 4), 256, 0, S>>>((const uint4*)(x + (size_t)l * 16 * 10240), 640, (uint4*)o, 640, 640); });
}
