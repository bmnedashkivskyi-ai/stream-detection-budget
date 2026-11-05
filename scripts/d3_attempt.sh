#!/usr/bin/env bash
# Run one D3 dev attempt twice (A, B), require A == B, then validity and proxy.
# Usage: scripts/d3_attempt.sh NN   (config configs/d3_attemptNN.json)
set -euo pipefail
cd "$(dirname "$0")/.."
NN=$1; CFG=configs/d3_attempt$NN.json
PY=".venv/bin/python -X faulthandler"
SEQS="dancetrack0006 dancetrack0008 dancetrack0012 dancetrack0032 dancetrack0051"
C=runs/d3_dev/check; mkdir -p $C
SHA=$(sha256sum $CFG | cut -d' ' -f1)
BASE=results/d1_dev_base.csv  # LK base; D1 meta predates the tracker key
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json")).get("tracker", "lk")=="lk" else 1)' $BASE \
  || { echo "$BASE meta tracker is not lk (or absent)" >&2; exit 4; }
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("rule")=="frac_low_conf_app" else 1)' $CFG \
  || { echo "$CFG rule is not frac_low_conf_app" >&2; exit 5; }
run() { # $1 runs dir, $2 out csv
  rm -rf "$1"
  $PY -m sdb.run_schedules --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $SEQS \
    --tracker lk --schedules trigger --trigger-config $CFG --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq 5
}
run runs/d3_dev/attempt${NN}_A results/d3_dev_attempt$NN.csv
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json"))["dets_sha256"]==json.load(open(sys.argv[2]+".meta.json"))["dets_sha256"] else 1)' $BASE results/d3_dev_attempt$NN.csv \
  || { echo "dets_sha256 differs between $BASE and attempt $NN A meta" >&2; exit 6; }
run runs/d3_dev/attempt${NN}_B $C/d3_dev_attempt${NN}_B.csv
scripts/ab_check.sh results/d3_dev_attempt$NN.csv $C/d3_dev_attempt${NN}_B.csv \
  runs/d3_dev/attempt${NN}_A runs/d3_dev/attempt${NN}_B
echo "attempt $NN: A == B (CSV and tracker files)"
sha256sum results/d3_dev_attempt$NN.csv $C/d3_dev_attempt${NN}_B.csv
$PY -m sdb.gate_stats validity $BASE results/d3_dev_attempt$NN.csv --sha $SHA --expect-seqs $SEQS
$PY -m sdb.gate_stats proxy $BASE results/d3_dev_attempt$NN.csv
