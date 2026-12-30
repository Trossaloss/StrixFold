#!/bin/bash
# build.sh OUT: the prompt part's kernels for sm_86 and sm_89 with zig/build/cuda.zig's flags, the broken builds (OUT/break<n>), and
# the header's functions as a library. In the CUDA container, the host's toolkit mounted; no network, 8 cores.
set -e
R=$(cd "$(dirname "$0")/../../.." && pwd); mkdir -p "$1"; O=$(cd "$1" && pwd)
# broken copies of the decode kernels the prompt part launches (fixtures.py says what each must fail)
python3 - "$R/zig/kernels/cuda/dsv41_card" "$O" <<'PY'
import pathlib, sys
K, O = map(pathlib.Path, sys.argv[1:])
for n, f, a, b in ((11, "attn", "gp<const uint2>(a.wk) + tid, w)", "gp<const uint2>(a.w) + tid, w)"),
                   (12, "attn", "gp<const int64_t>(a.gpos)[r]);", "gp<const int64_t>(a.gpos)[r] + 1);"),
                   (13, "index", "j < 20; ++j", "j < 19; ++j"),
                   (14, "index", "d[s][e] = fmaxf(d[s][e], 0.f)", "d[s][e] = fmaxf(d[s][e], -1.f)"),
                   (15, "index", "return (int64_t)(t0 + j);", "return (int64_t)(t0 + (j ^ 1));"),
                   (16, "mix", "dot < 0.f ? mag : -mag", "mag"),
                   (17, "dense", "rot128_in(v, s, lane);", "s[0] = -s[0]; rot128_in(v, s, lane);"),
                   (18, "attn", "if (lane >= 16) {\n        const int64_t t", "if (lane >= 17) {\n        const int64_t t")):
    s = (K / (f + ".cu")).read_text()
    assert s.count(a) == 1, (n, s.count(a))
    d = O / f"break{n}"; d.mkdir(exist_ok=True)
    (d / (f + ".cu")).write_text(s.replace(a, b))
PY
docker run --rm --network none --cpus 8 -u "$(id -u):$(id -g)" -v "$R:$R:ro" -v "$O:$O" -v /usr/local/cuda-13.3:/usr/local/cuda-13.3:ro \
  --entrypoint bash nvcr.io/nvidia/cuda:13.4.3-devel-ubuntu24.04 -c '
set -e; export PATH=/usr/local/cuda-13.3/bin:$PATH; K=$0/zig/kernels/cuda/dsv41_card; O=$1
gcc -O1 -Wall -shared -fPIC $0/tools/dsv41-cuda/fill/shim.c -o $O/shim.so
n() { mkdir -p $4; nvcc -O3 --fmad=false --ftz=false -std=c++20 -I$K -DTF_DS_CARD_FILL_BREAK=$3 -cubin -arch=sm_$2 ${5:-$K}/$1.cu -o $4/$1.$2.cubin; }
export -f n; export K O
J=""
for a in 86 89; do for f in fill_mix fill_gemm fill_attn mix attn index dense; do J="$J$f $a 0 $O\n"; done; done
for b in 1 2 3; do J="${J}fill_mix 89 $b $O/break$b\n"; done
for b in 4 5 6 19; do J="${J}fill_gemm 89 $b $O/break$b\n"; done
for b in 7 8 9 10; do J="${J}fill_attn 89 $b $O/break$b\n"; done
for x in "11 attn" "12 attn" "13 index" "14 index" "15 index" "16 mix" "17 dense" "18 attn"; do set -- $x; J="$J$2 89 0 $O/break$1 $O/break$1\n"; done
printf "$J" | xargs -P 8 -L 1 bash -c "n \$0 \$1 \$2 \$3 \$4"
' "$R" "$O"
