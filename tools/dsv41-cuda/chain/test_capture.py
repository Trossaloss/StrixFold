"""test_capture.py: capture.py must refuse damaged files and name what is wrong in a wrong kernel or a wrong definition. Uses the card (0.3 GB), about 3 minutes."""
import atexit, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
T = Path(tempfile.mkdtemp(prefix="capture-test-"))
atexit.register(shutil.rmtree, T)
bad = 0


def run(*a):
    p = subprocess.run([sys.executable, str(HERE / "capture.py"), *map(str, a)], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def case(what, d, rc, *text, args=("run",), extra=()):
    global bad
    got, out = run(*args, d, *extra)
    ok = got == rc and all(t in out for t in text)
    bad += not ok
    print("PASS" if ok else "FAIL", what, "->", next((x.strip() for x in reversed(out.splitlines()) if x.startswith(("VERDICT", "REFUSED"))), f"rc {got}"), flush=True)
    if not ok:
        print("\n".join(out.splitlines()[-40:]))
    return out


def edit(name, layer, f, ranks=(0, 1), rehash=True):
    """a copy of the capture with one tensor changed"""
    d = Path(tempfile.mkdtemp(dir=T))
    for p in (T / "c").iterdir():
        (d / p.name).write_bytes(p.read_bytes())
    for k in ranks:
        j, b = json.loads((d / f"r1.rank{k}.json").read_text()), bytearray((d / f"r1.rank{k}.bin").read_bytes())
        n, l, dt, sh, off, size = next(t for t in j["tensors"] if t[0] == name and t[1] == layer)
        ty = dict(float32=np.float32, bfloat16=np.uint16, int64=np.int64, int32=np.int32)[dt]
        v = np.frombuffer(bytes(b[off:off + size]), ty).reshape(sh).copy()
        b[off:off + size] = f(v).astype(ty).tobytes()
        if rehash:
            j["sha256"] = hashlib.sha256(b).hexdigest()
        (d / f"r1.rank{k}.bin").write_bytes(b), (d / f"r1.rank{k}.json").write_text(json.dumps(j))
    return d


assert run("synth", T / "c", "--rounds", "1,2")[0] == 0
part = ("--no-free", "--rounds", "1", "--layers", "19-21")
case("two whole rounds, files only", T / "c", 0, "round 2: 3 rows", args=("files",))
case("layers 19-21 as captured", T / "c", 0, "VERDICT: GOOD", extra=part)
assert run("synth", T / "far", "--pos", "140001")[0] == 0
case("past 128K positions: each rank holds the pool of its own rows only", T / "far", 0, "VERDICT: GOOD", extra=("--no-free", "--layers", "20-24"))
flip = lambda v: v ^ np.uint16(1)
case("a changed byte", edit("xA", 5, flip, (0, 1), False), 3, "not the")
case("the ranks disagree", edit("xA", 5, flip, (1,)), 3, "xA.5")
cut = edit("xA", 5, lambda v: v)
(cut / "r1.rank1.bin").write_bytes((cut / "r1.rank1.bin").read_bytes()[:-64])
case("a file cut short", cut, 3, "REFUSED")
for s in ("mix_attn", "wq_b", "attn", "wo_pair", "index_top", "router", "shared_in"):
    case(f"the card's {s} given a broken input at layer 20", T / "c", 1, "BAD       1 steps", f"layer 20 {s}", extra=(*part, "--break", f"{s}@20"))
case("the card takes one wrong index id", T / "c", 1, "layer 20 index_top.top", extra=(*part, "--break", "select@20"))
case("production's index weights mean something else", edit("iw", 20, lambda v: np.where(v & 0x7f80, v + 0x80, v)), 2, "6 reference", "index_query.iw", extra=part)
case("production's attention is 5 % larger", edit("ga", 20, lambda v: v * np.float32(1.05)), 2, "6 reference", "at", extra=part)
print("RESULT:", "FAIL" if bad else "PASS")
sys.exit(bad > 0)
