#!/bin/bash
# rounds_ref.sh [ARCH]: the results of the rounds with stand-ins for the link (commit BASE, chain_poll and chain_publish), for rounds.py check --ref DIR.
# Runs that commit's own files from a copy; nothing of today's sources is in it but the recorded state.
set -euo pipefail; cd "$(dirname "$0")"
BASE=023fe5473f A=${1:-89} O=$(cd ../../../../../out/egpu-port-20261229/work && pwd); T=$O/link/ref; mkdir -p "$T/out/work/chain/rounds" "$T/tree"
mkdir -p "$T/tree/src/x"; ln -sfn "$(dirname "$O")/.." "$T/tree/out"
git -C "$(git rev-parse --show-toplevel)" archive "$BASE" tools/dsv41-cuda/chain tools/dsv41-hip/tri | tar -x -C "$T/tree/src/x"
C=$T/out/work/chain; for f in "$O"/chain/*.cubin "$O"/chain/built.json "$O"/chain/shim.so "$O"/chain/src "$O"/chain/tri; do ln -sfn "$f" "$C/"; done; ln -sfn "$O/chain/rounds/state.npz" "$C/rounds/state.npz"
cat > "$T/record.py" <<'PY'
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1])
import rounds as Q
from weights import RATIO
r = Q.Rounds(int(sys.argv[2]), 1)
for eng in (0, 7):
    r.so.rl_opt(eng, 0, 0, 0)
    for R in range(1, 17):
        np.savez(f"{sys.argv[3]}/e{int(eng > 0)}r{R}.npz", **r.run(R))
print("recorded", sys.argv[3])
PY
D=$(find "$T/tree" -name rounds.py -printf '%h\n' | head -1); mkdir -p "$T/$A"; CHAIN_OUT=$C "${PYTHON:-/home/dturini/projects/strix-pair-deploy/out/egpu-port-20261229/venv/bin/python}" "$T/record.py" "$D" "$A" "$T/$A"
