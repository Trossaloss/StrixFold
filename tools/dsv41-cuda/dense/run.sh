#!/bin/bash
# run.sh OUTDIR [test|broken|bench]: builds dense.cu into OUTDIR and runs its tests (PYTHON: one with numpy), or the speed bench
set -e
here=$(cd "$(dirname "$0")" && pwd); src=$here/../../../zig/kernels/cuda/dsv41_card; out=$1; what=${2:-test}; py=${PYTHON:-python3}
flags="-std=c++17 -O3 --fmad=false --ftz=false -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89"
mkdir -p "$out"
case $what in
test) cc -std=c99 -Wall -Werror -I"$src" "$here/plan_test.c" -o "$out/plan_test"; "$out/plan_test"
    nvcc $flags "$here/litmus.cu" -o "$out/litmus"; "$out/litmus"
    nvcc $flags -fatbin "$src/dense.cu" -o "$out/dense.fatbin"; p=()
    for i in 0 1 2; do "$py" "$here/test_dense.py" "$out/dense.fatbin" decode full part=$i/3 & p+=($!); done
    "$py" "$here/test_dense.py" "$out/dense.fatbin" folds pair & p+=($!)
    for i in "${p[@]}"; do wait "$i"; done ;;
broken) # each deliberately wrong build must run to the end and fail the checks meant for it, and only those
    broken() {
        local b=$1 expect=$2; shift 2
        nvcc $flags -DTF_DS_CARD_DENSE_BREAK=$b -fatbin "$src/dense.cu" -o "$out/broken$b.fatbin"
        echo "broken build $b:"; "$py" "$here/test_dense.py" "$out/broken$b.fatbin" "$@" "expect=$expect" | tail -n 3
        [ "${PIPESTATUS[0]}" = 0 ] || { echo "broken build $b was not caught by $expect"; exit 1; }
    }
    broken 1 'wq_a decode$;wq_a nrmse$' decode full quick
    broken 2 'wq_a decode$;wq_a row invariance$' decode full quick
    # (a reader that does not wait also clears ctl before the writers have counted)
    broken 3 'pair = two launches, layer 12;pair = two launches, layer 0;pair leaves ctl zero' pair
    broken 4 'wq_a row invariance$' decode full quick
    broken 5 'pair = two launches, layer 0' pair
    broken 6 'rope heads of 64' folds
    echo "the six broken builds are caught" ;;
bench) nvcc $flags -I"$src" "$here/bench.cu" -o "$out/bench"; ${BENCH_PREFIX:-} "$out/bench" ;;
esac
