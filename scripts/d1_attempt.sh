#!/usr/bin/env bash
# Run one D1 dev attempt twice (A, B), require A == B, then validity and proxy.
# Usage: scripts/d1_attempt.sh NN   (config configs/d1_attemptNN.json)
set -euo pipefail
cd "$(dirname "$0")/.."
NN=$1; CFG=configs/d1_attempt$NN.json
PY=".venv/bin/python -X faulthandler"
SEQS="dancetrack0006 dancetrack0008 dancetrack0012 dancetrack0032 dancetrack0051"
C=runs/d1_dev/check; mkdir -p $C
SHA=$(sha256sum $CFG | cut -d' ' -f1)
run() { # $1 runs dir, $2 out csv
  rm -rf "$1"
  $PY -m sdb.run_schedules --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $SEQS \
    --schedules trigger --trigger-config $CFG --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq 5
}
run runs/d1_dev/attempt${NN}_A results/d1_dev_attempt$NN.csv
run runs/d1_dev/attempt${NN}_B $C/d1_dev_attempt${NN}_B.csv
cmp results/d1_dev_attempt$NN.csv $C/d1_dev_attempt${NN}_B.csv && echo "attempt $NN: A == B"
sha256sum results/d1_dev_attempt$NN.csv $C/d1_dev_attempt${NN}_B.csv
$PY -m sdb.gate_stats validity results/d1_dev_base.csv results/d1_dev_attempt$NN.csv --sha $SHA --expect-seqs $SEQS
$PY -m sdb.gate_stats proxy results/d1_dev_base.csv results/d1_dev_attempt$NN.csv
