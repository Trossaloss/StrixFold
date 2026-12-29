#!/bin/bash
# run.sh OUTDIR [test|broken|bench]: builds dense.cu into OUTDIR and runs its tests (PYTHON: one with numpy), or the speed bench
set -e
here=$(cd "$(dirname "$0")" && pwd); src=$here/../../../zig/kernels/cuda/dsv41_card; out=$1; what=${2:-test}; py=${PYTHON:-python3}
flags="-std=c++17 -O3 --fmad=false --ftz=false -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89"
mkdir -p "$out"
case $what in
test) nvcc $flags -fatbin "$src/dense.cu" -o "$out/dense.fatbin"; p=()
    for i in 0 1 2; do "$py" "$here/test_dense.py" "$out/dense.fatbin" decode full part=$i/3 & p+=($!); done
    "$py" "$here/test_dense.py" "$out/dense.fatbin" folds & p+=($!)
    for i in "${p[@]}"; do wait "$i"; done ;;
broken) # each deliberately wrong build must fail
    for b in 1 2 3; do
        nvcc $flags -DTF_DS_CARD_DENSE_BREAK=$b -fatbin "$src/dense.cu" -o "$out/broken$b.fatbin"
        if "$py" "$here/test_dense.py" "$out/broken$b.fatbin" $([ $b = 3 ] && echo folds || echo decode full quick); then echo "broken build $b PASSED: the tests are blind"; exit 1; fi
    done
    echo "the three broken builds fail, as they must" ;;
bench) nvcc $flags -I"$src" "$here/bench.cu" -o "$out/bench"; ${BENCH_PREFIX:-} "$out/bench" ;;
esac
