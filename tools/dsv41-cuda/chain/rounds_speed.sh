#!/bin/bash
# rounds_speed.sh DIR [PASSES]: the round times with the real link beside the kit's (stand-ins for the link), on the emulated 3080: gate 1's
# mps.sh 37, sm_86 code, the kit's ESC, HS, PCIE. Each program loads outside O/gpu-timing.lock and measures inside it, turn about.
set -euo pipefail; cd "$(dirname "$0")"; mkdir -p "$1"; D=$(cd "$1" && pwd) N=${2:-2}
O=$(cd ../../../../../out && pwd); P=$O/egpu-port-20261229; PY=${PYTHON:-$P/venv/bin/python}; K=$P/work/chain/kit3080; M=$O/egpu-20261225/gate1/mps.sh
export HS=3.05 PCIE=22 REP=${REP:-7} JIT=.04; E="1.008:HS=3.05:PCIE=22 1.0685:HS=3.05:PCIE=22"
ours() { local n=$1; shift; "$M" 37 "$PY" rounds.py mix "$D/$n" $E --names 1.0 1.06 --arch 86 --rep "$REP" "$@" | tail -2; }
for i in $(seq 1 "$N"); do
  (cd "$K" && for e in 1.0:1.008 1.06:1.0685; do for g in 0 1; do flock "$P/gpu-timing.lock" "$M" 37 ./kit engram $g mix "$D/kit$g-${i}_${e%:*}.txt" "${e#*:}" | tail -1; done; done)
  ours "bare0-$i"; ours "bare1-$i" --engram; ours "early1-$i" --engram --early; ours "whole1-$i" --engram --whole; ours "wholeearly1-$i" --engram --whole --early; ours "wholefifo1-$i" --engram --whole --early --fifo
done
"$PY" - "$D" "$O/egpu-20261225/gate1" <<'PY'
import sys, glob, os
sys.path.insert(0, sys.argv[2])
import mixcalc
for f in sorted(glob.glob(sys.argv[1] + "/*_1.0.txt")):
    g, m = mixcalc.calc(f, f.replace("_1.0.txt", "_1.06.txt"))[1]
    print(f"{os.path.basename(f)[:-8]:16s} gain % at 1/2/3/4 streams {g}, mix {m}")
PY
