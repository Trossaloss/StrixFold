#!/bin/bash
# test_serve_card.sh [OLD_SERVE_LIB [CONF...]]: serve_lib.sh's CARD keys (decode rounds on an NVIDIA card; both ranks). With
# OLD_SERVE_LIB, another version of serve_lib.sh: that CARD=0 and no CARD at all resolve to its command lines and
# environment byte for byte, on this folder's serve.conf and every CONF.
set -u
here=$(cd "$(dirname "$0")" && pwd)
old=${1:-}
[ $# -gt 0 ] && shift
confs=("$here/serve.conf" "$@")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/deploy/ds-kit" "$tmp/deploy/native-hip/bin" "$tmp/home"
echo '{"commit": "70cfb8c"}' >"$tmp/deploy/DEPLOY.json"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((1048576 * 128)) "$tmp/deploy/ds-kit/$f.f32"
done
pass=0 fail=0
export HOME=$tmp/home CARD=1 CARD_PREFILL=1 CARD_PORT=1 CARD_CHECK=1 CARD_ENGINE_CPUS=9 # (the shell's own values: never read)

# resolve LIB CONF RANK KEY=VALUE... (appended to CONF); prints SERVE_ENV and SERVE_CMD one word a line, or the die.
# CHECK=1 in the shell: serve_card_check's result instead
resolve() {
  local lib=$1 conf=$2 rank=$3; shift 3
  { cat "$conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  (
    set -eo pipefail # as serve-rank0.sh and the container's rank script run it
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$lib"
    serve_load "$rank"
    if [ -n "${CHECK:-}" ]; then
      if [ "$CARD" = 1 ]; then serve_card_check; fi
      echo checked
      exit 0
    fi
    serve_env
    serve_cmd
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    printf 'CMD %s\n' "${SERVE_CMD[@]}"
    echo "PIN $ENGINE_CPUS"
  ) 2>&1
}

ok() { pass=$((pass + 1)); echo "PASS $1"; }
bad() { fail=$((fail + 1)); echo "FAIL $1"; tail -n 20 <<<"$2" | sed 's/^/    /'; }

# (every case with REPLAY_FLOOR=1, which CARD=1 needs; a later REPLAY_FLOOR wins)
# check NAME WANT_STATUS PATTERN_PRESENT PATTERN_ABSENT RANK KEY=VALUE...: the resolution's exit status, a line it must
# print (grep -x; empty: none) and a line it must not print (grep -x; empty: none)
check() {
  local name=$1 want=$2 has=$3 hasnt=$4 rank=$5; shift 5
  local out st good=1
  out=$(resolve "$here/serve_lib.sh" "$here/serve.conf" "$rank" REPLAY_FLOOR=1 "$@"); st=$?
  if [ "$want" = 0 ] && [ "$st" != 0 ]; then good=0; fi
  if [ "$want" != 0 ] && [ "$st" = 0 ]; then good=0; fi
  if [ -n "$has" ] && ! grep -qxE -- "$has" <<<"$out"; then good=0; fi
  if [ -n "$hasnt" ] && grep -qxE -- "$hasnt" <<<"$out"; then good=0; fi
  if [ "$good" = 1 ]; then ok "$name"; else bad "$name (status $st)" "$out"; fi
}

w=$HOME/models/tf-port/card-nixlab1214-31507125/card2.bin
for r in 0 1; do
  check "nothing exported by default, the shell's own CARD ignored (rank $r)" 0 "ENV TF_DS_AUX=.*" ".*(CARD|card).*" $r
  check "CARD=0 exports nothing whatever the other keys say (rank $r)" 0 "ENV TF_DS_AUX=.*" ".*(CARD|card).*" $r CARD=0 CARD_LIB=x CARD_PORT=x CARD_SEND_CPU=1 HEAD_ARGMAX=check
  check "the switch on rank $r" 0 "ENV TF_DS_CARD=1" "" $r CARD=1
  check "the port's default on rank $r" 0 "ENV TF_DS_CARD_PORT=29652" "" $r CARD=1
  check "the sender's core on rank $r" 0 "ENV TF_DS_CARD_SEND_CPU=2" "" $r CARD=1
  check "the receiver's core on rank $r" 0 "ENV TF_DS_CARD_RECV_CPU=3" "" $r CARD=1
  check "the second sender's core on rank $r" 0 "ENV TF_DS_CARD_SEND_CPU2=4" "" $r CARD=1
  check "the second receiver's core on rank $r" 0 "ENV TF_DS_CARD_RECV_CPU2=5" "" $r CARD=1
  check "CARD_CHECK without the card refused on rank $r" 1 ".*CARD_CHECK=1 needs CARD=1.*" "" $r CARD=0 CARD_CHECK=1 SERVE_PORT=18731
  check "the engine's cores with the card on rank $r" 0 "PIN 0,1,8-17,24-31" "" $r CARD=1
  check "the engine's cores without it on rank $r" 0 "PIN 0-3" "" $r CARD=0 CARD_ENGINE_CPUS=4 ENGINE_CPUS=0-3
  check "the check mode on rank $r" 0 "ENV TF_DS_CARD_CHECK=1" "" $r CARD=1 CARD_CHECK=1 SERVE_PORT=18731
  check "no check mode by default (rank $r)" 0 "ENV TF_DS_CARD=1" "ENV TF_DS_CARD_CHECK=.*" $r CARD=1
  check "the check mode refused on 8731 (rank $r)" 1 ".*CARD_CHECK is a test setting: refused on port 8731.*" "" $r CARD=1 CARD_CHECK=1 SERVE_PORT=8731
  check "CARD_PREFILL on rank $r" 0 "ENV TF_DS_CARD_PREFILL=1" "" $r CARD=1 CARD_PREFILL=1
  check "no CARD_PREFILL by default (rank $r)" 0 "ENV TF_DS_CARD=1" "ENV TF_DS_CARD_PREFILL=.*" $r CARD=1
  check "CARD_PREFILL=0 exports nothing (rank $r)" 0 "ENV TF_DS_CARD=1" "ENV TF_DS_CARD_PREFILL=.*" $r CARD=1 CARD_PREFILL=0
  check "CARD_PREFILL without the card refused on rank $r" 1 ".*CARD_PREFILL=1 needs CARD=1.*" "" $r CARD=0 CARD_PREFILL=1
  check "CARD_PREFILL=0 without the card (rank $r)" 0 "ENV TF_DS_AUX=.*" ".*(CARD|card).*" $r CARD=0 CARD_PREFILL=0
  check "CARD_PREFILL with the check mode refused on rank $r" 1 ".*CARD_PREFILL=1 cannot run with CARD_CHECK.*" "" $r CARD=1 CARD_PREFILL=1 CARD_CHECK=1 SERVE_PORT=18731
  check "CARD_PREFILL with PREFILL_INDEX_ROWS=check refused on rank $r" 1 ".*cannot run PREFILL_INDEX_ROWS=check.*" "" $r CARD=1 CARD_PREFILL=1 PREFILL_INDEX_ROWS=check
  check "CARD_PREFILL with chunks of 4096 refused on rank $r" 1 ".*takes PREFILL_CHUNK_ROWS=2048.*" "" $r CARD=1 CARD_PREFILL=1 PREFILL_CHUNK_ROWS=4096
  check "EDIT refused on rank $r" 1 ".*cannot serve EDIT's weights.*" "" $r CARD=1 EDIT=/x
done
check "the driver's library on rank 0" 0 "ENV TF_DS_CARD_LIB=/usr/local/lib/strixfold-card/driver/lib/libcuda.so.1" "" 0 CARD=1
check "the weight file on rank 0" 0 "ENV TF_DS_CARD_WEIGHTS=$w" "" 0 CARD=1
check "neither on rank 1" 0 "ENV TF_DS_CARD=1" "ENV TF_DS_CARD_(LIB|WEIGHTS)=.*" 1 CARD=1
check "a weight file of the config's" 0 "ENV TF_DS_CARD_WEIGHTS=$HOME/c.bin" "" 0 CARD=1 "CARD_WEIGHTS='\$HOME/c.bin'"
check "a relative weight file refused" 1 ".*CARD_WEIGHTS must be an absolute path.*" "" 0 CARD=1 CARD_WEIGHTS=c.bin
check "a port of the config's" 0 "ENV TF_DS_CARD_PORT=29700" "" 1 CARD=1 CARD_PORT=29700
check "the transport's port refused" 1 ".*among the transport's ports.*" "" 0 CARD=1 CARD_PORT=29637
check "the control port refused" 1 ".*among the transport's ports.*" "" 0 CARD=1 CARD_PORT=29620
check "a bad port refused" 1 ".*CARD_PORT must be a port.*" "" 0 CARD=1 CARD_PORT=70000
check "CARD_PREFILL=yes refused" 1 ".*CARD_PREFILL must be 0 or 1.*" "" 0 CARD=1 CARD_PREFILL=yes
check "CARD=2 refused" 1 ".*CARD must be 0 or 1.*" "" 0 CARD=2
check "cores of the config's" 0 "ENV TF_DS_CARD_RECV_CPU2=21" "" 1 CARD=1 CARD_SEND_CPU=4 CARD_RECV_CPU=20 CARD_SEND_CPU2=5 CARD_RECV_CPU2=21 CARD_ENGINE_CPUS=0-3,8-19,24-31
check "an engine list of the config's" 0 "PIN 0-3,8-19,24-31" "" 1 CARD=1 CARD_SEND_CPU=4 CARD_RECV_CPU=20 CARD_SEND_CPU2=5 CARD_RECV_CPU2=21 CARD_ENGINE_CPUS=0-3,8-19,24-31
check "an engine core refused" 1 ".*CARD_SEND_CPU 12 is one of CARD_ENGINE_CPUS.*" "" 0 CARD=1 CARD_SEND_CPU=12
check "an engine core refused for the second cable" 1 ".*CARD_RECV_CPU2 12 is one of CARD_ENGINE_CPUS.*" "" 0 CARD=1 CARD_RECV_CPU2=12
check "a proxy core refused" 1 ".*CARD_RECV_CPU 6 is a proxy thread's core.*" "" 0 CARD=1 CARD_RECV_CPU=6
check "one core for two threads refused" 1 ".*CARD_SEND_CPU2 3 is another link thread's core.*" "" 0 CARD=1 CARD_SEND_CPU2=3
check "a bad engine list refused" 1 ".*must be a taskset list.*" "" 0 CARD=1 CARD_ENGINE_CPUS=0-
check "four ports that reach the control port refused" 1 ".*29617 to 29620 is among the transport's ports.*" "" 0 CARD=1 CARD_PORT=29617
check "the server's port refused" 1 ".*holds SERVE_PORT 18731.*" "" 0 CARD=1 SERVE_PORT=18731 CARD_PORT=18730
for k in 29649 29653; do check "CARD_PORT=$k: the fourth port or the first" $([ $k = 29649 ] && echo 1 || echo 0) "" "" 0 CARD=1 CARD_PORT=$k; done
if grep -q CARD_CHECK "$here/serve.conf"; then bad "serve.conf names CARD_CHECK" ""; else ok "serve.conf does not name CARD_CHECK"; fi
check "CARD_CHECK=2 refused" 1 ".*CARD_CHECK must be 1 or empty.*" "" 0 CARD=1 CARD_CHECK=2
for c in 0 1; do
  check "FORCE with CARD=$c" 0 "ENV TF_DS_FORCE=$HOME/t.json" "" 0 CARD=$c "FORCE='\$HOME/t.json'" FORCE_OUT=/o SERVE_PORT=18731
  check "FORCE_OUT with CARD=$c" 0 "ENV TF_DS_FORCE_OUT=/o" ".*TF_DS_FORCE_REF.*" 0 CARD=$c FORCE=/t FORCE_OUT=/o SERVE_PORT=18731
  check "FORCE_REF with CARD=$c" 0 "ENV TF_DS_FORCE_REF=/r" "" 0 CARD=$c FORCE=/t FORCE_OUT=/o FORCE_REF=/r SERVE_PORT=18731
done
check "FORCE on rank 1: nothing" 0 "ENV TF_DS_AUX=.*" ".*TF_DS_FORCE.*" 1 FORCE=/t FORCE_OUT=/o SERVE_PORT=18731
check "no FORCE by default" 0 "ENV TF_DS_AUX=.*" ".*TF_DS_FORCE.*" 0
check "FORCE refused on 8731" 1 ".*FORCE is a test setting: refused on port 8731.*" "" 0 FORCE=/t FORCE_OUT=/o SERVE_PORT=8731
check "FORCE without FORCE_OUT refused" 1 ".*FORCE and FORCE_OUT go together.*" "" 0 FORCE=/t SERVE_PORT=18731
check "FORCE_REF = FORCE_OUT refused" 1 ".*FORCE_REF is FORCE_OUT.*" "" 0 FORCE=/t FORCE_OUT=/o FORCE_REF=/o SERVE_PORT=18731
pk=(FORCE=/t FORCE_OUT=/a,/b,/c SERVE_PORT=18731)
for r in 0 1; do for c in 0 1; do
  check "PREFILL_KL on rank $r, CARD=$c" 0 "ENV TF_DS_PREFILL_KL=-,0,1" "" $r CARD=$c PREFILL_KL=-,0,1 "${pk[@]}"
done
  check "no PREFILL_KL by default (rank $r)" 0 "ENV TF_DS_AUX=.*" ".*PREFILL_KL.*" $r
  check "PREFILL_KL refused on 8731 (rank $r)" 1 ".*FORCE is a test setting: refused on port 8731.*" "" $r PREFILL_KL=- FORCE=/t FORCE_OUT=/a SERVE_PORT=8731
  check "PREFILL_KL alone refused on 8731 (rank $r)" 1 ".*PREFILL_KL is a test setting: refused on port 8731.*" "" $r PREFILL_KL=- SERVE_PORT=8731
  check "PREFILL_KL with the disk cache refused (rank $r)" 1 ".*needs PROMPT_DISK_GIB=0.*" "" $r PREFILL_KL=-,0,1 "${pk[@]}" PROMPT_CACHE_GIB=2 PROMPT_DISK_GIB=1
done
check "a planted error" 0 "ENV TF_DS_PREFILL_KL=e7:0:2048:4" "" 0 PREFILL_KL=e7:0:2048:4 FORCE=/t FORCE_OUT=/a SERVE_PORT=18731
check "planted errors on a nudge" 0 "ENV TF_DS_PREFILL_KL=5e7:0:2048:4,5s7:767:768,5o7:20" "" 1 PREFILL_KL=5e7:0:2048:4,5s7:767:768,5o7:20 "${pk[@]}"
check "every second chunk on HIP" 0 "ENV TF_DS_PREFILL_KL=-,h" "" 0 CARD=1 CARD_PREFILL=1 PREFILL_KL=-,h FORCE=/t FORCE_OUT=/a,/b SERVE_PORT=18731
check "PREFILL_KL without FORCE refused" 1 ".*PREFILL_KL needs FORCE and FORCE_OUT.*" "" 0 PREFILL_KL=- SERVE_PORT=18731
check "a file too few refused" 1 ".*a file in FORCE_OUT for every entry.*" "" 0 PREFILL_KL=-,0,1,2 "${pk[@]}"
check "no list refused" 1 ".*PREFILL_KL is a list of.*" "" 0 PREFILL_KL=on "${pk[@]}"
check "several files without PREFILL_KL refused" 1 ".*takes several files with PREFILL_KL only.*" "" 0 "${pk[@]}"
check "a nudge with CARD_PREFILL refused" 1 ".*with CARD_PREFILL=1 only - and h.*" "" 0 CARD=1 CARD_PREFILL=1 PREFILL_KL=-,0,1 "${pk[@]}"
check "CARD_PREFILL read plainly" 0 "ENV TF_DS_PREFILL_KL=-" "" 1 CARD=1 CARD_PREFILL=1 PREFILL_KL=- FORCE=/t FORCE_OUT=/a SERVE_PORT=18731
check "a bad core refused" 1 ".*CARD_SEND_CPU must be a core number.*" "" 0 CARD=1 CARD_SEND_CPU=a
check "WORLD=1 refused" 1 ".*TP2 pair.*" "" 0 CARD=1 WORLD=1
check "ROUND_ROWS=17 refused" 1 ".*at most 16 ROUND_ROWS.*" "" 0 CARD=1 ROUND_ROWS=17 GRAPHS=0
for k in HEAD_ARGMAX INDEX_TILE_SELECT ROUND_INDEX_ROWS ROUND_ENGRAM_ROWS DENSE_FUSE; do
  check "$k=check refused" 1 ".*CARD=1 cannot run $k=check.*" "" 1 CARD=1 $k=check
  check "$k=1 kept" 0 "ENV TF_DS_$k=1" "" 0 CARD=1 $k=1
done
check "INDEX_SPLIT_KEYS=check refused" 1 ".*CARD=1 cannot run INDEX_SPLIT_KEYS=check.*" "" 0 CARD=1 INDEX_SPLIT_KEYS=check ROUND_INDEX_ROWS=1
check "ROUND_LOGITS_SHA refused" 1 ".*CARD=1 cannot run ROUND_LOGITS_SHA.*" "" 0 CARD=1 ROUND_LOGITS_SHA=1
check "WINDOW_LOGITS refused" 1 ".*CARD=1 cannot run WINDOW_LOGITS.*" "" 0 CARD=1 WINDOW_LOGITS=/x
check "REPLAY_FLOOR=0 refused on rank 0" 1 ".*CARD=1 needs REPLAY_FLOOR=1, not 0.*" "" 0 CARD=1 REPLAY_FLOOR=0
check "REPLAY_FLOOR=0 refused on rank 1" 1 ".*CARD=1 needs REPLAY_FLOOR=1, not 0.*" "" 1 CARD=1 REPLAY_FLOOR=0
check "REPLAY_FLOOR=0 as before with CARD=0" 0 "ENV TF_DS_REPLAY_FLOOR=0" "" 0 REPLAY_FLOOR=0
check "the prompt's digests kept" 0 "ENV TF_DS_LOGITS_SHA=1" "" 0 CARD=1 LOGITS_SHA=1

# what rank 0 needs on its box, each missing thing named before anything starts
export CHECK=1
bin=$tmp/deploy/native-hip/bin/tensorfold-native
echo "no card in it" >"$bin"
check "CARD=0 looks at nothing" 0 "checked" "" 0 CARD=0
check "rank 1 needs no card" 0 "checked" "" 1 CARD=1
check "a server without the card's kernels named" 1 ".*built with the card's kernels.*" "" 0 CARD=1
echo "cuInit" >"$bin"
check "no driver library named" 1 ".*CARD_LIB $tmp/lib.*" "" 0 CARD=1 "CARD_LIB=$tmp/lib"
touch "$tmp/lib"
check "no weight file named" 1 ".*not readable here: CARD_WEIGHTS $w" "" 0 CARD=1 "CARD_LIB=$tmp/lib"
mkdir -p "${w%/*}"; touch "$w"
if [ -c /dev/nvidia0 ]; then
  check "all there" 0 "checked" "" 0 CARD=1 "CARD_LIB=$tmp/lib"
else
  check "no device named" 1 ".*CARD=1 needs /dev/nvidia0.*" "" 0 CARD=1 "CARD_LIB=$tmp/lib"
fi
unset CHECK

if [ -n "$old" ]; then
  touch "$tmp/vocab" # (a conf's own list may be on the pair only)
  for conf in "${confs[@]}"; do for r in 0 1; do for off in "" CARD=0; do
    # one conf's bytes for both, so TF_DS_CONF (its sha256) is the same too; the old version reads CARD as nothing
    a=$(resolve "$old" "$conf" $r "DRAFT_VOCAB_FILE=$tmp/vocab" $off); sa=$?
    b=$(resolve "$here/serve_lib.sh" "$conf" $r "DRAFT_VOCAB_FILE=$tmp/vocab" $off); sb=$?
    name="byte for byte the old one's: ${conf##*/} rank $r ${off:-without CARD}"
    if [ "$sa" = 0 ] && [ "$sb" = 0 ] && [ "$a" = "$b" ]; then ok "$name ($(wc -l <<<"$b") words)"; else bad "$name (status $sa, $sb)" "$(diff <(echo "$a") <(echo "$b"))"; fi
  done; done; done
fi
echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
