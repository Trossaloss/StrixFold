#!/bin/bash
# bench.sh ARCH PERCENT: builds, then times under the port's timing lock; PERCENT < 100 through gate 1's MPS share.
set -e
here=$(cd "$(dirname "$0")" && pwd); root=$here/../../..; W=${TF_W:-$root/../..}; O=$W/out/egpu-port-20261229; work=$O/work/attn; arch=$1; pct=$2
"$here/build.sh"; mkdir -p $work/chain; py=$O/venv/bin/python
[ -f $work/chain/manifest.txt ] || $py "$here/tri_chain.py"
fl="-O3 --fmad=false --ftz=false -std=c++20 -cubin -gencode arch=compute_86,code=sm_86"
[ -f $work/chain/torch.cubin ] || nvcc $fl $root/zig/kernels/cuda/dsv41_torch.cu -o $work/chain/torch.cubin
[ -f $work/chain/ops.cubin ] || nvcc $fl $root/zig/kernels/cuda/dsv41_ops.cu -o $work/chain/ops.cubin
[ -f $work/chain/movement.cubin ] || nvcc $fl $root/zig/kernels/cuda/torch_ops/movement.cu -o $work/chain/movement.cubin
g++ -O2 -std=c++20 -I/usr/local/cuda/include -I$root/zig/kernels/cuda/dsv41_card "$here/bench.cpp" -lcuda -o $work/bench
export GATE1_TRI=$W/out/egpu-20261225/gate1/tri CHAIN=$work/chain
run=(); [ "$pct" -lt 100 ] && run=($W/out/egpu-20261225/gate1/mps.sh $pct)
flock $O/gpu-timing.lock "${run[@]}" $work/bench $arch $work/attn$arch.cubin
nvidia-smi --query-gpu=utilization.gpu,clocks.sm,memory.used --format=csv,noheader
