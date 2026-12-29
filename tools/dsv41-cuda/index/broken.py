"""Variants of index.cu with one fault each: t_index.py must fail on every one. Prints which part caught it."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
D = HERE + "/../../../zig/kernels/cuda/dsv41_card"
BUILD = os.environ.get("INDEX_BUILD", "/home/dturini/projects/strix-pair-deploy/out/egpu-port-20261229/work/index")
FAULTS = {
    "ties to the higher column": ("i = g + min(e, c.ties);\n        at[j] = up | (eq & (int)(e < c.ties)) ? i : -1;",
                                  "from = (int)(sum >> 16) - c.ties, i = g + max(e - from, 0);\n        at[j] = up | (eq & (int)(e >= from)) ? i : -1;", "select"),
    "the tile floor one value too high": ("floor = cut.ties ? cut.v : cut.v + 1;", "floor = cut.v + 1;", "select"),
    "the newest block not pinned": ("c == newest ? 0x7F800000 :", "", "select"),
    "keys kept for a row that sees more of them": ("if (have != base || upto < min(lim, (int64_t)(T + 1) * TILE))", "if (have != base)", "scores"),
    "pool rows past 1 M wrap": ("(base + t[i]) * (ID / 2)", "((base + t[i]) & 0xFFFFF) * (ID / 2)", "far"),
    "a head pair swapped": ("__fmul_rn(d[2][e], w[2][y])", "__fmul_rn(d[3][e], w[2][y])", "scores"),
    "a visible key's score is NaN": ("const float v = t[i] < lim ? sc[i] :", "const float v = t[i] < lim ? (t[i] == 3 ? __uint_as_float(0x7FC00000u) : sc[i]) :", "scores"),
    "small query blocks dropped": ("const float inv = __int_as_float((257 - E) << 23);", "const float inv = E > 8 ? __int_as_float((257 - E) << 23) : 0.f;", "tiny"),
    "tmax not padded": ("for (int x = T + 1; x & 3; ++x) tm[x] = DEAD;", ";", "scores"),
    "a sum that depends on the grid": ("sc[2 * o + x] = __fadd_rn(p[0], p[1]);", "sc[2 * o + x] = __fadd_rn(p[0], p[1]) * (1.f + 1e-7f * (gridDim.x & 1));", "rows"),
}


def one(i):
    name, (a, b, part) = list(FAULTS.items())[i]
    s = open(D + "/index.cu").read()
    assert s.count(a) == 1, (name, s.count(a))
    f = f"{BUILD}/broken{i}"
    open(f + ".cu", "w").write(s.replace(a, b))
    subprocess.run(["nvcc", "-O3", "-std=c++17", "--fmad=false", "--ftz=false", "-gencode", "arch=compute_86,code=sm_86", "-gencode", "arch=compute_89,code=sm_89", "-I", D, "-fatbin", f + ".cu", "-o", f + ".fatbin"], check=True)
    r = subprocess.run([sys.executable, HERE + "/t_index.py", part, f + ".fatbin"], capture_output=True, text=True)
    fails = r.stdout.count("FAIL ")
    first = next((x for x in r.stdout.splitlines() if x.startswith("FAIL ")), r.stderr[-300:])
    return name, part, r.returncode != 0 and fails > 0, fails, first


with ThreadPoolExecutor(4) as p:
    out = list(p.map(one, range(len(FAULTS))))
for name, part, ok, n, first in out:
    print("caught" if ok else "MISSED", f"{name}: t_index.py {part}, {n} failures, first: {first[:150]}")
sys.exit(not all(o[2] for o in out))
