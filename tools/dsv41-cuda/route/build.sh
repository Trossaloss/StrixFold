#!/bin/bash
# route.cu -> $OUT/route.fatbin (sm_86 and sm_89), and the broken variants the tests must reject -> $OUT/broken_*.fatbin
set -e
H=$(cd "$(dirname "$0")" && pwd); K=$H/../../../zig/kernels/cuda/dsv41_card; OUT=${1:?output directory}; mkdir -p "$OUT/broken"
NV="nvcc -O3 --fmad=false --ftz=false -std=c++20 --fatbin -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89"
broken() { # name, sed expression: the source must change
    sed -z -e "$2" "$K/route.cu" > "$OUT/broken/$1.cu"
    ! cmp -s "$K/route.cu" "$OUT/broken/$1.cu" || { echo "broken variant $1 changed nothing"; exit 1; }
    $NV -I"$K" "$OUT/broken/$1.cu" -o "$OUT/broken_$1.fatbin"
}
$NV "$K/route.cu" -o "$OUT/route.fatbin" &
nvcc -O3 --fmad=false --ftz=false -std=c++20 --fatbin -gencode arch=compute_86,code=sm_86 "$K/route.cu" -o "$OUT/route86.fatbin" & # the 3080's code alone
$NV "$H/hip_score.cu" -o "$OUT/hip_score.fatbin" &
$NV "$H/candidates.cu" -o "$OUT/candidates.fatbin" &
${NV/--fmad=false/--fmad=true} "$H/hip_score.cu" -o "$OUT/hip_score_fused.fatbin" &
broken order 's/t = xor_add(t, 8);/t = xor_add(t, 16);/; s/s\[e\] = xor_add(t, 16);/s[e] = xor_add(t, 8);/' &
broken ties 's/win = __reduce_min_sync/win = __reduce_max_sync/; s/bk == m ? id : INT32_MAX/bk == m ? id : -1/' &
broken gemv 's/ + sh\[3\]\[tid\]//' &
# the head's shared `want`: lanes 0-15 finish a digit before lanes 16-31 start it, a schedule CUDA allows. As the source
# reads it (before a __syncwarp) that must change nothing (turns); read late, as without the barrier, it must fail (want)
broken turns 's/if (c < w \&\& suf >= w) {/for (int turn = 0; turn < 2; ++turn) if ((lane >> 4) == turn \&\& c < w \&\& suf >= w) {/' &
broken want 's/const uint32_t w = sh.want;\n *__syncwarp();//; s/if (c < w \&\& suf >= w) {/for (int turn = 0; turn < 2; ++turn) if (const uint32_t w = *(volatile uint32_t*)\&sh.want; (lane >> 4) == turn \&\& c < w \&\& suf >= w) {/' &
broken offset 's/source + uint64_t(pick) \* row_bytes/source + (uint32_t)(uint64_t(pick) * row_bytes)/; s/dst + idx\[r\] \* dst_ld/dst + (uint32_t)(idx[r] * dst_ld)/; s/source\[group \* source_outer +/source[(uint32_t)(group * source_outer) +/; s/dst\[r \* dst_ld + i\]/dst[(uint32_t)(r * dst_ld * 16) \/ 16 + i]/' &
cc -O2 -shared -fPIC "$H/valid.c" -o "$OUT/valid.so"
broken limit 's/gg = fminf(gg, a.limit);//' &
broken headtie 's/w = min(w, __shfl/w = max(w, __shfl/; s/hi == m ? id : 0xffffffffu/hi == m ? id : 0u/' &
broken topk 's/| (0xffffffffu - (uint32_t)i);/| (uint32_t)(i + 1);/; s/const uint32_t id = 0xffffffffu - (uint32_t)t;/const uint32_t id = (uint32_t)t - 1u;/' &
for j in $(jobs -p); do wait $j; done
ls "$OUT"/*.fatbin | wc -l
