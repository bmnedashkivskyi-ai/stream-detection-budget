#!/usr/bin/env bash
# Run one D15 dev attempt twice (A, B) on the 45 SportsMOT train sequences, stride 12 (12 phases),
# require A == B (CSV and tracker files), then the pin check: proxy-d15 against the dev base
# (results/d15_dev_d10.csv from scripts/d15_base.sh), "pin_ok True|False" last.
# Usage: scripts/d15_attempt.sh NN   (config configs/d15_attemptNN.json, carrier lightb)
#   results/d15_dev_attemptNN.csv   lightb stride12   45 x 12 = 540 rows; B copy -> runs/d15_dev/check/
# D15_RESUME=1 after a crash: every pass that has <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume; a pass without state starts fresh.
set -euo pipefail
cd "$(dirname "$0")/.."
git diff --quiet HEAD -- sdb && [ -z "$(git status --porcelain -- sdb)" ] \
  || { echo "sdb/ dirty; commit first" >&2; exit 5; }
NN=${1:?usage: scripts/d15_attempt.sh NN}
[[ "$NN" =~ ^[0-9][0-9]$ ]] || { echo "NN must be two digits, got '$NN'" >&2; exit 2; }
CFG=configs/d15_attempt$NN.json
test -f "$CFG" || { echo "config $CFG missing" >&2; exit 2; }
PY=".venv/bin/python -X faulthandler"
SEQS=$(ls data/sportsmot/train | LC_ALL=C sort | tr '\n' ' ')
[ "$(echo $SEQS | wc -w)" -eq 45 ] || { echo "need 45 train sequences" >&2; exit 4; }
DETS=runs/dets/sportsmot_train; LIGHT=runs/dets_light/sportsmot_train
test -d "$DETS" || { echo "$DETS missing (scripts/d10_caches.sh train)" >&2; exit 9; }
test -d "$LIGHT" || { echo "$LIGHT missing (scripts/d10_caches.sh train)" >&2; exit 9; }
BASE=results/d15_dev_d10.csv
test -f "$BASE.meta.json" || { echo "$BASE missing (scripts/d15_base.sh)" >&2; exit 4; }
OUT=results/d15_dev_attempt$NN.csv
C=runs/d15_dev/check; mkdir -p $C
OUTB=$C/d15_dev_attempt${NN}_B.csv
SHA=$(sha256sum $CFG | cut -d' ' -f1)
echo "config $CFG sha256 $SHA; HEAD $(git rev-parse HEAD)"
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D15_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run() { # $1 runs dir, $2 out csv
  local R; R=$(resume_flag "$1")
  taskset -c 0-6,8-11 $PY -m sdb.run_schedules --data data/sportsmot/train --dets $DETS --seqs $SEQS \
    --tracker lightb --carrier-config $CFG --light-dets $LIGHT --schedules stride12 \
    --runs "$1" --out "$2" --workers 4 $R >> "$1.log" 2>&1 \
    || { tail -20 "$1.log" >&2; exit 1; }
  test "$(($(wc -l < "$2")-1))" -eq 540   # 45 sequences x 12 phases
}
meta_ok() { # $1 csv, $2 pass name: tracker lightb, config sha, both cache shas equal to the base's
  $PY -c 'import json,sys; m=json.load(open(sys.argv[1]+".meta.json")); b=json.load(open(sys.argv[3]+".meta.json")); sys.exit(0 if m.get("tracker")=="lightb" and m.get("carrier_config_sha256")==sys.argv[2] and m["dets_sha256"]==b["dets_sha256"] and m["light_dets_sha256"]==b["light_dets_sha256"] else 1)' "$1" $SHA $BASE \
    || { echo "attempt $NN $2 meta: tracker != lightb, carrier_config_sha256 != sha256 of $CFG, or dets_sha256 / light_dets_sha256 != $BASE's" >&2; exit 6; }
}
run runs/d15_dev/attempt${NN}_A $OUT
meta_ok $OUT A
run runs/d15_dev/attempt${NN}_B $OUTB
meta_ok $OUTB B
scripts/ab_check.sh $OUT $OUTB runs/d15_dev/attempt${NN}_A runs/d15_dev/attempt${NN}_B
echo "attempt $NN: A == B (CSV and tracker files)"
sha256sum $OUT $OUTB
$PY -m sdb.gate_stats proxy-d15 $BASE $OUT
