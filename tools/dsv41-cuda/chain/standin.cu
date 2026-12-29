// Stand-ins and the chain's own glue. NOT production kernels: they come from gate 1 (W/out/egpu-20261225/gate1: dense.cuh, chain.cu)
// and exist so that every step of the chain can run. chain_poll and chain_publish serve chain.py's single layers alone: whole rounds
// (rounds.cpp) have the real ones, zig/kernels/cuda/dsv41_card/link.cu.
#include "dense.cuh"
#define G extern "C" __global__ void
// the exact dense port for 1..4 rows, every width the card needs (mangled names: chain.py finds them by their arguments)
#define ONE(k, w, m) template __global__ void glinear<k, w, m, 0>(const GA);
#define ROWS(k, w) ONE(k, w, 1) ONE(k, w, 2) ONE(k, w, 3) ONE(k, w, 4)
ROWS(10, 4) ROWS(10, 8) ROWS(12, 4) ROWS(12, 8) ROWS(16, 4)

G chain_rot(const uint16_t* x, long long ldx, int dt, const uint16_t* suh, uint16_t* xh, long long ldh, int M, int K) {
    const int w = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, nb = K >> 7;
    if (w >= M * nb) return;
    const int row = w / nb, k = (w % nb) * 128 + 4 * lane;
    float v[4], s[4];
    load4(x, dt, (size_t)row * ldx + k, v);
    load4(suh, F16, k, s);
    rot128_in(v, s, lane);
    store4(xh, F16, (size_t)row * ldh + k, v);
}
// silu(min(g, 10)) * clamp(u) in fp32, rotated for w2 (exl3.hip gateup_act, act_mode 1)
G chain_act_rot(const float* g, const float* u, const uint16_t* suh, uint16_t* xh, int M) {
    const int w = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, row = w / 18, k = (w % 18) * 128 + 4 * lane;
    if (row >= M) return;
    float a[4], b[4], s[4];
    load4(g, F32, row * 2304 + k, a);
    load4(u, F32, row * 2304 + k, b);
    load4(suh, F16, k, s);
    for (int j = 0; j < 4; j++) {
        const float gg = fminf(a[j], 10.f), uu = fminf(fmaxf(b[j], -10.f), 10.f);
        a[j] = gg / (1.f + expf(-gg)) * uu;
    }
    rot128_in(a, s, lane);
    store4(xh, F16, row * 2304 + k, a);
}
G chain_poll(volatile uint32_t* flag, uint32_t want, const uint4* src, uint4* dst, int n) {
    if (threadIdx.x == 0) { while ((int)(*flag - want) < 0) {} __threadfence_system(); }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
G chain_publish(volatile uint32_t* flag, uint32_t val, const uint4* x, uint4* hx, int n, const uint32_t* pk, const uint32_t* wt, uint32_t* hp, int m) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) hx[i] = x[i];
    for (int i = threadIdx.x; i < m; i += blockDim.x) { hp[i] = pk[i]; hp[m + i] = wt[i]; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { *flag = val; __threadfence_system(); }
}
// holds its stream for ns (rounds.cpp's random delays)
G chain_delay(uint64_t ns) {
    uint64_t t0, t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
    do asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); while (t - t0 < ns);
}
// a 64-bit sum of n words and their places, on the card: out += sum of (word + 1) * odd(place)
G chain_sum(const uint32_t* p, uint64_t n, unsigned long long* out) {
    unsigned long long t = 0;
    for (uint64_t i = blockIdx.x * 256ull + threadIdx.x; i < n; i += gridDim.x * 256ull) t += (p[i] + 1ull) * (i * 0x9E3779B97F4A7C15ull | 1ull);
    atomicAdd(out, t);
}
// int64 keys back to fp32 scores (layer 20's pool); positions at or past vis: -inf (iscore leaves dead tiles unwritten)
G chain_scores(const long long* key, float* out, const long long* vis, int n) {
    const int r = blockIdx.y;
    for (int t = blockIdx.x * 256 + threadIdx.x; t < n; t += gridDim.x * 256) {
        int b = (int)(key[(size_t)r * n + t] >> 32);
        b = b < 0 ? b ^ 0x7fffffff : b;
        out[(size_t)r * n + t] = t < vis[r] ? __int_as_float(b) : -__int_as_float(0x7f800000);
    }
}
// the k = 512 largest int64 keys among up to 512 picked 64-key tiles, columns ascending (gate1's topk_tiles)
extern "C" __global__ void __launch_bounds__(1024) chain_topk_tiles(const int64_t* keys, int64_t ks, const int64_t* tpos, const int64_t* vis, int64_t* out, int n, int k, int ntile) {
    __shared__ uint32_t hist[256];
    __shared__ uint64_t pre, msk;
    __shared__ int want, cnt;
    __shared__ int64_t tp[512];
    __shared__ uint32_t cols[512];
    const int r = blockIdx.x, tid = threadIdx.x, g = tid >> 6, off = tid & 63;
    if (tid < 512) tp[tid] = tid < ntile ? (tpos ? tpos[(size_t)r * k + tid] : tid * 64ll) : -1;
    if (!tid) { pre = msk = 0; want = k; cnt = 0; }
    __syncthreads();
    uint64_t kr[32];
    for (int j = 0; j < 32; j++) {
        uint64_t u = 0;
        const int64_t p = tp[j * 16 + g];
        if (p >= 0) { const int64_t t = (p >> 6) * 64 + off; if (t < n) u = (uint64_t)keys[r * ks + t] ^ 0x8000000000000000ull; }
        kr[j] = u;
    }
    for (int d = 7; d >= 0; --d) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const uint64_t p = pre, m = msk;
        for (int j = 0; j < 32; j++) if ((kr[j] & m) == p) atomicAdd(&hist[(kr[j] >> (8 * d)) & 255], 1u);
        __syncthreads();
        if (!tid) {
            int w = want, b = 255;
            for (; b > 0; --b) { if ((int)hist[b] >= w) break; w -= hist[b]; }
            want = w; pre = p | ((uint64_t)b << (8 * d)); msk = m | (255ull << (8 * d));
        }
        __syncthreads();
    }
    for (int j = 0; j < 32; j++) if (kr[j] >= pre && kr[j]) { const int a = atomicAdd(&cnt, 1); if (a < 512) cols[a] = 0xFFFFFFFFu - (uint32_t)kr[j]; }
    __syncthreads();
    if (tid < 512 && tid >= cnt) cols[tid] = 0xFFFFFFFFu;
    for (int z = 2; z <= 512; z <<= 1)
        for (int st = z >> 1; st; st >>= 1) {
            __syncthreads();
            if (tid < 512) { const int j = tid ^ st; if (j > tid) { const bool up = !(tid & z); const uint32_t a = cols[tid], b = cols[j]; if ((a > b) == up) { cols[tid] = b; cols[j] = a; } } }
        }
    __syncthreads();
    if (tid < k) { const int64_t c = cols[tid]; out[(size_t)r * k + tid] = c < vis[r] ? c : -1; }
}
G chain_gather(const uint32_t* src, const long long* idx, uint32_t* dst) {   // rows of 512 fp32
    for (int i = threadIdx.x; i < 512; i += blockDim.x) dst[blockIdx.x * 512 + i] = src[idx[blockIdx.x] * 512 + i];
}
