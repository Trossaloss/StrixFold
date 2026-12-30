#!/bin/bash
# serve_lib.sh's COLL_PROMPT_THREADS and COLL_PROMPT_CPU keys: 2 reaches both ranks with its core, 1 exports nothing (host only; exit 0 = all pass)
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

# check NAME STATUS WANT RANK KEY=VALUE...: WANT = SERVE_ENV's TF_COLL_PROMPT_* (status 0), or the refusal's text
check() {
  local name=$1 want=$2 has=$3 rank=$4 out st ok=1; shift 4
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  out=$( (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_env
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    exit 0
  ) 2>&1 ); st=$?
  if [ "$want" = 0 ]; then
    { [ "$st" = 0 ] && grep -q '^ENV TF_DS_AUX=' <<<"$out" &&
      [ "$(sed -n 's/^ENV \(TF_COLL_PROMPT_\)/\1/p' <<<"$out" | paste -sd' ')" = "$has" ]; } || ok=0
  else
    { [ "$st" != 0 ] && grep -q -- "$has" <<<"$out"; } || ok=0
  fi
  if [ "$ok" = 1 ]; then
    pass=$((pass + 1)); echo "PASS $name"
  else
    fail=$((fail + 1)); echo "FAIL $name (status $st)"; sed 's/^/    /' <<<"$out" | tail -n 20
  fi
}

for rank in 0 1; do
  two="TF_COLL_PROMPT_THREADS=2 TF_COLL_PROMPT_CPU"
  card="REPLAY_FLOOR=1 CARD=1"
  # shellcheck disable=SC2086
  {
    check "off by default (rank $rank)" 0 '' $rank
    check "1 is off (rank $rank)" 0 '' $rank COLL_PROMPT_THREADS=1 COLL_PROMPT_CPU=9
    check "empty is off (rank $rank)" 0 '' $rank COLL_PROMPT_THREADS=
    check "2 (rank $rank)" 0 "$two=23" $rank COLL_PROMPT_THREADS=2
    check "2 with a core (rank $rank)" 0 "$two=22" $rank COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=22
    check "2 with the card (rank $rank)" 0 "$two=23" $rank $card COLL_PROMPT_THREADS=2
    check "2 over tcp_host (rank $rank)" 0 "$two=23" $rank COLL_KIND=host GRAPHS=0 COLL_PIECE_KIB=0 COLL_PROMPT_THREADS=2
    check "an engine core refused (rank $rank)" 1 "is one of the engine's cores" $rank COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=9
    check "a core the card leaves the engine refused (rank $rank)" 1 "is one of the engine's cores" $rank $card COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=24
    check "a proxy's core refused (rank $rank)" 1 "is COLL_PROXY_CPU2's core" $rank COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=7
    check "a link's core refused (rank $rank)" 1 "is CARD_RECV_CPU2's core" $rank $card COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=5
    check "one cable refused (rank $rank)" 1 "needs the second cable" $rank TP_STRIPE= COLL_PROXY_STRIPE_KIB=0 COLL_PROMPT_THREADS=2
    check "a bad core refused (rank $rank)" 1 "must be a core number" $rank COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=-1
    for v in 0 3 on; do check "COLL_PROMPT_THREADS=$v refused (rank $rank)" 1 "must be 1 or 2, not $v" $rank COLL_PROMPT_THREADS=$v; done
  }
done

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
