#!/bin/bash
# route.cu -> $OUT/route.fatbin (sm_86 and sm_89), and the broken variants the tests must reject -> $OUT/broken_*.fatbin
set -e
H=$(cd "$(dirname "$0")" && pwd); K=$H/../../../zig/kernels/cuda/dsv41_card; OUT=${1:?output directory}; mkdir -p "$OUT/broken"
NV="nvcc -O3 --fmad=false --ftz=false -std=c++20 --fatbin -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89"
broken() { # name, sed expression: the source must change
    sed -e "$2" "$K/route.cu" > "$OUT/broken/$1.cu"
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
broken limit 's/gg = fminf(gg, a.limit);//' &
broken headtie 's/w = min(w, __shfl/w = max(w, __shfl/; s/hi == m ? id : 0xffffffffu/hi == m ? id : 0u/' &
broken topk 's/| (0xffffffffu - (uint32_t)i);/| (uint32_t)(i + 1);/; s/const uint32_t id = 0xffffffffu - (uint32_t)t;/const uint32_t id = (uint32_t)t - 1u;/' &
for j in $(jobs -p); do wait $j; done
ls "$OUT"/*.fatbin | wc -l
