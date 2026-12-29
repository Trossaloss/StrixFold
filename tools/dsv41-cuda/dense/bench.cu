// Speed of the card's dense linears: every launch group of a layer (both ranks' share, whole tensors) over LAY layers of
// distinct random words, so that nothing is read again from a cache; the median of 17 passes. The bracketed groups are not
// in the layer's sum. -DCANDIDATES adds kernels linked beside it (bench 0 1 2).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "dense.cu"
#ifdef CANDIDATES
void tf_launch(int K2, int M, const tf_ds_exl3_gargs& a, int blocks);
void gate1_launch(int wk, int M, const tf_ds_exl3_gargs& a, int blocks);
#endif
#define CK(x) do { cudaError_t e = (x); if (e) { printf("ERR %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
__global__ void rnd(uint32_t* p, size_t n) {
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) {
        uint64_t z = i * 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        p[i] = z ^ (z >> 31);
    }
}
struct Shape { int K, N; };
struct Group { const char* name; std::vector<Shape> l; bool pair, extra; };
int main(int argc, char** argv) {
    const int LAY = 20, K2 = 10;
    std::vector<int> vars;
    for (int i = 1; i < argc; ++i) vars.push_back(atoi(argv[i]));
    if (vars.empty()) vars = {0};
    std::vector<Shape> woa(8, {4096, 1024}), wo = woa;
    wo.push_back({8192, 5120});
    const std::vector<Group> gs = {{"wq_a+wkv", {{5120, 1280}, {5120, 512}}, false, false}, {"wq_b", {{1280, 32768}}, false, false}, {"wo_a", woa, false, false},
        {"wo_b", {{8192, 5120}}, false, false}, {"w1+w3", {{5120, 2304}, {5120, 2304}}, false, false}, {"w2", {{2304, 5120}}, false, false},
        {"[wo_a+wo_b pair", wo, true, true}, {"comp wkv+wgate", {{5120, 512}, {5120, 512}}, false, true}, {"idx.wq_b", {{1280, 4096}}, false, true}, {"idx.wk", {{512, 128}}, false, true}};
    size_t per = 0;
    for (auto& g : gs) for (auto& l : g.l) per += (size_t)l.K * l.N * K2 / 16;
    uint32_t* W;
    CK(cudaMalloc(&W, per * LAY));
    rnd<<<4096, 256>>>(W, per * LAY / 4);
    const size_t R = 16, ZB = R * 4 * 16384 * 32;
    char *x, *y, *Z, *cn, *sv, *ctl;
    CK(cudaMalloc(&x, R * 2 * 65536)); CK(cudaMemset(x, 0x31, R * 2 * 65536));
    CK(cudaMalloc(&y, R * 4 * 65536)); CK(cudaMalloc(&Z, ZB));
    CK(cudaMalloc(&cn, 65536)); CK(cudaMemset(cn, 0, 65536));
    CK(cudaMalloc(&ctl, 512)); CK(cudaMemset(ctl, 0, 512));
    CK(cudaMalloc(&sv, LAY * 2 * 65536)); CK(cudaMemset(sv, 0x31, LAY * 2 * 65536));
    for (int var : vars) for (int M : {1, 2, 3, 4, 8, 16}) {
        if (var == 2 && M > 8) continue;
        printf("%s rows %2d |", var == 0 ? "card " : var == 1 ? "tf   " : "gate1", M);
        double tot = 0, lo = 0, hi = 0, tb = 0;
        size_t off = 0;
        for (auto& g : gs) {
            std::vector<tf_ds_card_pair_args> a(LAY);
            size_t gb = 0;
            int blocks = 0, wk = 4;
            for (int L = 0; L < LAY; ++L) {
                auto& q = a[L];
                memset(&q, 0, sizeof q);
                size_t o = off, cno = 0, yo = 0;
                uint64_t z = (uint64_t)Z;
                blocks = 0;
                for (size_t i = 0; i < g.l.size(); ++i) {
                    const Shape l = g.l[i];
                    const bool reader = g.pair && i + 1 == g.l.size();
                    auto* e = tf_ds_card_pair_add(&q, &blocks, &z, M, l.K, l.N, K2, (uint64_t)W + per * L + o, (uint64_t)sv + (size_t)L * 2 * 65536 + i * 2 * 5120,
                                                     reader ? (uint64_t)Z + ZB - R * 2 * 8192 : (uint64_t)x, l.K, (uint64_t)y + yo, l.N, 2, (uint64_t)cn + cno);
                    if (g.l.size() >= 8 && !reader) { e->rsuh = (uint64_t)sv + (size_t)L * 2 * 65536 + 100000; e->rxh = (uint64_t)Z + ZB - R * 2 * 8192; e->ldr = 8192; e->roff = (int)i * 1024; }
                    if (var) { // the served plan (exl3_linear.zig plan)
                        int sk = 1; const int nb = l.N / 128, kt = l.K / 16;
                        wk = var == 2 && nb >= 64 ? 8 : 4;
                        if (nb < 64) while (nb * sk < 192 && sk < 64) sk *= 2;
                        while (sk > 1 && (kt % (sk * wk) || kt / (sk * wk) < 8)) sk /= 2;
                        blocks += nb * (sk - e->SK); e->SK = sk; z = sk > 1 ? (e->Z = i ? q.l[i - 1].Z + (uint64_t)q.l[i - 1].SK * M * q.l[i - 1].N * 4 : (uint64_t)Z) + (uint64_t)sk * M * l.N * 4 : z;
                    }
                    o += (size_t)l.K * l.N * K2 / 16; cno += l.N / 128 * 4; yo += (size_t)M * l.N * 4;
                    if (z > (uint64_t)Z + ZB - R * 2 * 8192) { printf("Z too small\n"); return 1; }
                }
                gb = o - off;
            }
            off += gb;
            if (var && (g.extra)) continue;
            std::vector<double> T;
            for (int rep = 0; rep < 17; ++rep) {
                CK(cudaDeviceSynchronize());
                const auto t = std::chrono::steady_clock::now();
                for (int L = 0; L < LAY; ++L) {
                    tf_ds_exl3_gargs s;
                    memcpy(s.l, a[L].l, sizeof s.l); s.n = a[L].n; s.M = M; s.discard = 1;
#ifdef CANDIDATES
                    if (var == 1) { tf_launch(K2, M, s, blocks); continue; }
                    if (var == 2) { gate1_launch(wk, M, s, blocks); continue; }
#endif
                    if (g.pair) tf_ds_card_glinear_pair_k10<<<blocks, 128, tf_ds_card_dense_smem(M)>>>(a[L], (int*)ctl);
                    else tf_ds_card_glinear_k10<<<blocks, 128, tf_ds_card_dense_smem(M)>>>(s);
                }
                CK(cudaDeviceSynchronize());
                T.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / LAY);
            }
            std::sort(T.begin(), T.end());
            if (!g.extra) { tot += T[8]; lo += T[1]; hi += T[15]; tb += gb; }
            printf(" %s %.1f |", g.name, T[8]);
        }
        printf(" layer %.1f us [%.0f-%.0f] %.0f GB/s\n", tot, lo, hi, tb / tot / 1e3);
        fflush(stdout);
    }
    std::vector<int> h(16384 + 128);
    CK(cudaMemcpy(h.data(), cn, 65536, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h.data() + 16384, ctl, 512, cudaMemcpyDeviceToHost));
    printf("counters and ctl left nonzero: %d\n", (int)std::count_if(h.begin(), h.end(), [](int v) { return v != 0; }));
}
