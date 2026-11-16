#!/usr/bin/env bash
# Run one D13 dev attempt twice (A, B) on the 45 SportsMOT train sequences, require A == B,
# then the pin check (proxy-d11, OC-106). Usage: scripts/d13_attempt.sh NN
# (config configs/d13_attemptNN.json; needs the R50 train cache and results/d10_dev_base.csv;
#  no light cache: the lkb carrier needs no second detector)
# D13_RESUME=1 after a crash: every pass that has <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume (stored tracking jobs and evaluations reused, the CSV is the same bytes;
#   Ruling 2026-11-12 "Evaluation resumable by phase"); a pass without state starts fresh.
set -euo pipefail
cd "$(dirname "$0")/.."
git diff --quiet HEAD -- sdb && [ -z "$(git status --porcelain -- sdb)" ] \
  || { echo "sdb/ dirty; commit first" >&2; exit 5; }
NN=${1:?usage: scripts/d13_attempt.sh NN}; CFG=configs/d13_attempt$NN.json
test -f "$CFG" || { echo "config $CFG missing" >&2; exit 2; }
PY=".venv/bin/python -X faulthandler"
SEQS=$(ls data/sportsmot/train | LC_ALL=C sort | tr '\n' ' ')
[ "$(echo $SEQS | wc -w)" -eq 45 ] || { echo "need 45 train sequences" >&2; exit 4; }
C=runs/d13_dev/check; mkdir -p $C
BASE=results/d10_dev_base.csv
OUT=results/d13_dev_attempt$NN.csv
OUTB=$C/d13_dev_attempt${NN}_B.csv
DETS=runs/dets/sportsmot_train
SHA=$(sha256sum $CFG | cut -d' ' -f1)
echo "config $CFG sha256 $SHA; HEAD $(git rev-parse HEAD)"
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json")).get("tracker", "lk")=="lk" else 1)' $BASE \
  || { echo "$BASE meta tracker is not lk (or absent)" >&2; exit 4; }
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D13_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run() { # $1 runs dir, $2 out csv
  R=$(resume_flag "$1")
  taskset -c 0-6,8-11 $PY -m sdb.run_schedules --data data/sportsmot/train --dets $DETS --seqs $SEQS \
    --tracker lkb --schedules stride12 --carrier-config $CFG \
    --runs "$1" --out "$2" --workers 4 $R >> "$1.log" 2>&1 \
    || { tail -20 "$1.log" >&2; exit 1; }
  test "$(($(wc -l < "$2")-1))" -eq 540   # 45 sequences x 12 phases
}
meta_ok() { # $1 csv, $2 pass name
  $PY -c 'import json,sys; m=json.load(open(sys.argv[1]+".meta.json")); sys.exit(0 if m.get("tracker")=="lkb" and m.get("carrier_config_sha256")==sys.argv[2] else 1)' "$1" $SHA \
    || { echo "attempt $NN $2 meta tracker != lkb or carrier_config_sha256 != sha256 of $CFG" >&2; exit 6; }
}
run runs/d13_dev/attempt${NN}_A $OUT
meta_ok $OUT A
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json"))["dets_sha256"]==json.load(open(sys.argv[2]+".meta.json"))["dets_sha256"] else 1)' $BASE $OUT \
  || { echo "dets_sha256 differs between $BASE and attempt $NN A meta" >&2; exit 7; }
run runs/d13_dev/attempt${NN}_B $OUTB
meta_ok $OUTB B
$PY -c 'import json,sys; a=json.load(open(sys.argv[1]+".meta.json")); b=json.load(open(sys.argv[2]+".meta.json")); sys.exit(0 if a["dets_sha256"]==b["dets_sha256"] else 1)' $OUT $OUTB \
  || { echo "dets_sha256 differs between attempt $NN A and B metas" >&2; exit 8; }
scripts/ab_check.sh $OUT $OUTB runs/d13_dev/attempt${NN}_A runs/d13_dev/attempt${NN}_B
echo "attempt $NN: A == B (CSV and tracker files)"
sha256sum $OUT $OUTB
$PY -m sdb.gate_stats proxy-d11 $BASE $OUT
