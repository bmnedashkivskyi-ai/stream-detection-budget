#!/usr/bin/env bash
# Run one D6 dev attempt twice (A, B), require A == B, then validity and proxy-s8.
# Usage: scripts/d6_attempt.sh NN   (config configs/d6_attemptNN.json; needs scripts/d5_base.sh first; reuses results/d5_dev_base.csv)
set -euo pipefail
cd "$(dirname "$0")/.."
NN=$1; CFG=configs/d6_attempt$NN.json
PY=".venv/bin/python -X faulthandler"
SEQS="dancetrack0006 dancetrack0008 dancetrack0012 dancetrack0032 dancetrack0051"
C=runs/d6_dev/check; mkdir -p $C
SHA=$(sha256sum $CFG | cut -d' ' -f1)
BASE=results/d5_dev_base.csv
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json")).get("tracker", "lk")=="lk" else 1)' $BASE \
  || { echo "$BASE meta tracker is not lk (or absent)" >&2; exit 4; }
$PY -c 'import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if c.get("rule")=="windowed_policy" else 1)' $CFG \
  || { echo "$CFG rule is not windowed_policy" >&2; exit 5; }
$PY -c 'import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if c.get("budget")==12 else 1)' $CFG \
  || { echo "$CFG budget is not 12" >&2; exit 7; }
MODEL=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_path"])' $CFG)
$PY -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if r.get("cv_skipped") is False and r.get("stop") is False else 1)' "$MODEL.report.json" \
  || { echo "$MODEL.report.json missing, CV skipped, or stop check failed" >&2; exit 8; }
run() { # $1 runs dir, $2 out csv
  rm -rf "$1"
  $PY -m sdb.run_schedules --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $SEQS \
    --tracker lk --schedules trigger --trigger-config $CFG --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq 5
}
run runs/d6_dev/attempt${NN}_A results/d6_dev_attempt$NN.csv
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json"))["dets_sha256"]==json.load(open(sys.argv[2]+".meta.json"))["dets_sha256"] else 1)' $BASE results/d6_dev_attempt$NN.csv \
  || { echo "dets_sha256 differs between $BASE and attempt $NN A meta" >&2; exit 6; }
run runs/d6_dev/attempt${NN}_B $C/d6_dev_attempt${NN}_B.csv
scripts/ab_check.sh results/d6_dev_attempt$NN.csv $C/d6_dev_attempt${NN}_B.csv \
  runs/d6_dev/attempt${NN}_A runs/d6_dev/attempt${NN}_B
echo "attempt $NN: A == B (CSV and tracker files)"
sha256sum results/d6_dev_attempt$NN.csv $C/d6_dev_attempt${NN}_B.csv
$PY -m sdb.gate_stats validity $BASE results/d6_dev_attempt$NN.csv --sha $SHA --budget 12 --expect-seqs $SEQS
$PY -m sdb.gate_stats proxy-s8 $BASE results/d6_dev_attempt$NN.csv
