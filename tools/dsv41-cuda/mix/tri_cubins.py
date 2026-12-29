"""The Triton candidates bench.cu times: production's tri_kernels.py compiled for CUDA (sm_89), into OUT/<name>.cubin and OUT/manifest.txt
(name, symbol, threads, shared bytes). usage: tri_cubins.py OUT"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/dsv41-hip/tri"))
TY = {"float32": "*fp32", "bfloat16": "*bf16", "float16": "*fp16", "int64": "*i64", "int32": "*i32"}
ROT = {"S0": "*fp16", "H0": "*fp16", "S1": "*fp16", "H1": "*fp16"}
JOBS = [("post2", "_hc_post_only", {}, {"WORLD": 2}), ("post3", "_hc_post_only", {}, {"WORLD": 3}), ("sink", "_hc_sinkhorn", {}, {}),
        ("fin", "_hc_finish_s", ROT, {"NROT": 2, "RSPLIT": 5, "SINK": False}), ("fins", "_hc_finish_s", ROT, {"NROT": 2, "RSPLIT": 5, "SINK": True})]
JOBS += [(f"mix{r}", "_hc_mix_part", {}, {"RB": r, "POSTED": 0, "WORLD": 1, "XPF": 0}) for r in (1, 2, 3, 4, 8)]
JOBS += [(f"mixp{w}_{r}", "_hc_mix_part", {"G": "*fp32"}, {"RB": r, "POSTED": 1, "WORLD": w, "XPF": 0}) for r in (1, 2, 3, 4, 8) for w in (2, 3)]


def job(j):
    import tri_kernels as T
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    name, fn, over, cons = j
    case = json.loads((ROOT / "zig/src/families/dsv41/fixtures/launches.json").read_text())[fn][0]
    f, c, sig, at = getattr(T, fn), {**case["consts"], **cons}, {}, {}
    if "PDL" in f.arg_names:
        c["PDL"] = False
    c.pop("rows", None)
    c = {k: v for k, v in c.items() if k in f.arg_names}
    for i, n in enumerate(f.arg_names):
        if n in c:
            sig[n] = "constexpr"
        elif n in case["tensors"]:
            sig[n], at[(i,)] = over.get(n, TY[case["tensors"][n][0]]), [["tt.divisibility", 16]]
        else:
            sig[n] = "fp32" if n in ("eps", "hc_eps") else "i32"
    k = triton.compile(ASTSource(f, sig, constexprs=c, attrs=at), target=GPUTarget("cuda", 89, 80), options={"num_warps": case["num_warps"]})
    (Path(sys.argv[1]) / f"{name}.cubin").write_bytes(k.asm["cubin"])
    return f"{name} {k.metadata.name} {k.metadata.num_warps * 32} {k.metadata.shared} " + " ".join(f"{n}:{sig[n]}" for n in f.arg_names if sig[n] != "constexpr")


if __name__ == "__main__":
    Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as p:
        out = list(p.map(job, JOBS))
    Path(sys.argv[1], "manifest.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
