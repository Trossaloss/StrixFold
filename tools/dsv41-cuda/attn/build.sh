#!/bin/bash
# attn.cu for sm_86 and sm_89 into OUT (default: the port's work directory): attn86.cubin, attn89.cubin. Extra flags: "$@"
set -e
here=$(cd "$(dirname "$0")" && pwd); src=$here/../../../zig/kernels/cuda/dsv41_card
out=${OUT:-$here/../../../../../out/egpu-port-20261229/work/attn}; mkdir -p "$out"
for a in 86 89; do
  nvcc -O3 --fmad=false --ftz=false -std=c++20 -cubin -gencode arch=compute_$a,code=sm_$a "$@" "$src/attn.cu" -o "$out/${NAME:-attn}$a.cubin" &
done
wait
