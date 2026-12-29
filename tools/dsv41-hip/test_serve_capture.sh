#!/bin/bash
# test_serve_capture.sh: serve_lib.sh's CAPTURE_DIR and CAPTURE keys (test only: both ranks, never on the production port).
set -u
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/deploy/ds-kit"
echo '{"commit": "70cfb8c"}' >"$tmp/deploy/DEPLOY.json"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((16384 * 128)) "$tmp/deploy/ds-kit/$f.f32"
done
pass=0 fail=0

# resolve KEY=VALUE... (appended to serve.conf) for RANK; prints SERVE_ENV and SERVE_CMD one word a line, or the die
resolve() {
  local rank=$1; shift
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_env
    if [ "$rank" = 1 ]; then serve_lanes_cmd; fi
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    [ "$rank" = 1 ] && printf 'CMD %s\n' "${SERVE_CMD[@]}"
    exit 0
  ) 2>&1
}

# check NAME WANT_STATUS PATTERN_PRESENT PATTERN_ABSENT RANK KEY=VALUE...: the resolution's exit status, a line it must
# print (grep -x; empty: none) and a line it must not print (grep -x; empty: none)
check() {
  local name=$1 want=$2 has=$3 hasnt=$4 rank=$5; shift 5
  local out st ok=1
  out=$(resolve "$rank" "$@"); st=$?
  if [ "$want" = 0 ] && [ "$st" != 0 ]; then ok=0; fi
  if [ "$want" != 0 ] && [ "$st" = 0 ]; then ok=0; fi
  if [ -n "$has" ] && ! grep -qxE -- "$has" <<<"$out"; then ok=0; fi
  if [ -n "$hasnt" ] && grep -qxE -- "$hasnt" <<<"$out"; then ok=0; fi
  if [ "$ok" = 1 ]; then
    pass=$((pass + 1)); echo "PASS $name"
  else
    fail=$((fail + 1)); echo "FAIL $name (status $st)"; sed 's/^/    /' <<<"$out" | tail -n 20
  fi
}

export HOME=$tmp/home CAPTURE_DIR=/ambient CAPTURE=1:1:3:0
d=$HOME/tfp/perf/cap
mkdir -p "$d" "$HOME/tfp/perf/full" "$HOME/tfp/deploy/x"; touch "$HOME/tfp/perf/full/f"
on=(SERVE_PORT=18731 ROUND_LOGITS_SHA=1 "CAPTURE_DIR='\$HOME/tfp/perf/cap'" CAPTURE=2:4:3:16384)
for r in 0 1; do
  check "off by default, the shell's own values ignored (rank $r)" 0 "ENV TF_DS_AUX=.*" "ENV TF_DS_CAPTURE.*" $r
  check "the folder reaches rank $r" 0 "ENV TF_DS_CAPTURE_DIR=$d" "" $r "${on[@]}"
  check "the rule reaches rank $r" 0 "ENV TF_DS_CAPTURE=2:4:3:16384" "" $r "${on[@]}"
done
check "refused on the production port" 1 ".*refused on port 8731.*" "" 0 "${on[@]}" SERVE_PORT=8731
check "refused without the digests" 1 ".*needs ROUND_LOGITS_SHA=1.*" "" 0 "${on[@]}" ROUND_LOGITS_SHA=
check "refused under tfp/deploy" 1 ".*must be below ~/tfp/perf.*" "" 0 "${on[@]}" "CAPTURE_DIR='\$HOME/tfp/deploy/x'"
check "refused through .." 1 ".*must be below ~/tfp/perf.*" "" 0 "${on[@]}" "CAPTURE_DIR='\$HOME/tfp/perf/../deploy/x'"
check "refused when not empty" 1 ".*must be there and empty.*" "" 0 "${on[@]}" "CAPTURE_DIR='\$HOME/tfp/perf/full'"
check "refused when missing" 1 ".*must be there and empty.*" "" 1 "${on[@]}" "CAPTURE_DIR='\$HOME/tfp/perf/none'"
check "a bad rule refused" 1 ".*CAPTURE must be PASS.*" "" 0 "${on[@]}" CAPTURE=2:4:3
echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
