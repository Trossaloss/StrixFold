"""Builds what the chain loads into O/work/chain (never in another agent's tree): the stand-ins, and a snapshot of each
kernel branch as committed (git archive), compiled for sm_86 and sm_89 with zig/build/cuda.zig's flags.
  build.py            snapshot the branches' heads and build everything that changed
  build.py --worktree also take files a branch's worktree has but has not committed (named "dirty" in every report)"""
import json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT.parent
OUT = Path(os.environ.get("CHAIN_OUT", ROOT.parents[1] / "out/egpu-port-20261229/work/chain"))
GATE1 = ROOT.parents[1] / "out/egpu-20261225/gate1"
FLAGS = ["-O3", "--fmad=false", "--ftz=false", "-std=c++20"]
NAMES = {"dense": "dense", "mix": "mix", "attn": "attn", "index": "index", "route": "route"}
run = lambda *a, **k: subprocess.run([str(x) for x in a], check=True, capture_output=True, text=True, **k).stdout.strip()


def nvcc(src, dst, arch, *flags):
    p = subprocess.run(["nvcc", *flags, "-cubin", f"-arch=sm_{arch}", str(src), "-o", str(dst)], capture_output=True, text=True)
    return None if p.returncode == 0 else p.stderr[-1500:]


def tri(arch):
    """_fp4_store for CUDA (gate 1 compiled the other Triton kernels)."""
    sys.path.insert(0, str(GATE1))
    import tri as T
    T.H = str(OUT)
    os.makedirs(OUT / "tri", exist_ok=True)
    return [T.job((n, "_fp4_store", i, {}, {}, {}, arch)) for n, i in (("store512", 1), ("store128", 3))]


def main():
    info, jobs = {}, []
    dirty = "--worktree" in sys.argv
    for name, stem in NAMES.items():
        wt, snap = SRC / f"egpu-cuda-{name}", OUT / "src" / name
        commit = run("git", "-C", ROOT, "rev-parse", "--short=10", f"local/egpu-cuda-{name}")
        shutil.rmtree(snap, ignore_errors=True)
        snap.mkdir(parents=True)
        tar = subprocess.run(["git", "-C", str(ROOT), "archive", commit, "zig/kernels/cuda/dsv41_card", "zig/kernels/hip/dsv41"], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(snap)], input=tar, check=True)
        card = snap / "zig/kernels/cuda/dsv41_card"
        state = "committed"
        if dirty and (wt / "zig/kernels/cuda/dsv41_card").exists():
            st = run("git", "-C", wt, "status", "--porcelain", "--", "zig/kernels/cuda/dsv41_card")
            if st:
                shutil.copytree(wt / "zig/kernels/cuda/dsv41_card", card, dirs_exist_ok=True)
                state = "dirty"
        info[name] = dict(commit=commit, state=state, built=False)
        for a in (86, 89):
            (OUT / f"{name}.{a}.cubin").unlink(missing_ok=True)
            if (card / f"{stem}.cu").exists():
                jobs.append((name, card / f"{stem}.cu", OUT / f"{name}.{a}.cubin", a, FLAGS))
    for a in (86, 89):
        jobs.append(("standin", HERE / "standin.cu", OUT / f"standin.{a}.cubin", a, ["-O3", "-std=c++20", "-I", str(GATE1)]))
        for r in ("dsv41_ops", "dsv41_torch"):
            jobs.append((r, ROOT / f"zig/kernels/cuda/{r}.cu", OUT / f"{r}.{a}.cubin", a, FLAGS))
    keep = lambda j: j[0] not in NAMES and j[2].exists() and j[2].stat().st_mtime > j[1].stat().st_mtime
    jobs = [j for j in jobs if not keep(j)]
    with ThreadPoolExecutor(8) as p:
        for j, err in zip(jobs, p.map(lambda j: nvcc(j[1], j[2], j[3], *j[4]), jobs)):
            if err:
                print("FAILED", j[0], j[3], err)
            elif j[0] in info:
                info[j[0]]["built"] = True
    if not (OUT / "tri/manifest.txt").exists():
        (OUT / "tri").mkdir(exist_ok=True)
        (OUT / "tri/manifest.txt").write_text("\n".join(tri(89) + tri(86)) + "\n")
    p = subprocess.run(["gcc", "-O1", "-shared", "-fPIC", "-I", str(OUT / "src"), str(HERE / "shim.c"), "-o", str(OUT / "shim.so")], capture_output=True, text=True)
    if p.returncode:
        print("shim:", p.stderr[:3000])
    (OUT / "built.json").write_text(json.dumps(info, indent=1))
    for k, v in info.items():
        print(k, v)


if __name__ == "__main__":
    main()
