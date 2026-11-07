#!/usr/bin/env bash
# D7 val gate run (G-0015): every + stride8 (8 phases) + stride12 (12 phases) + the pinned
# D7 policy on the 25 DanceTrack val sequences, twice (A, B), require A == B, then validity.
# A -> results/d7_val_gate.csv (runs/d7_val/A); B -> runs/d7_val/check/d7_val_gate_B.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -X faulthandler"
CFG=configs/d7_attempt02.json
SHA=$(sha256sum $CFG | cut -d' ' -f1)
[ "$SHA" = 886445badc383a711a11e86e011c817d444b2eb9f66095e6f091f8422a28b587 ] || { echo "config is not the pinned one" >&2; exit 5; }
SEQS=$(cat runs/val_seqs.txt)
[ "$(echo $SEQS | wc -w)" -eq 25 ] || { echo "need 25 val sequences" >&2; exit 4; }
C=runs/d7_val/check; mkdir -p $C
run() { # $1 runs dir, $2 out csv
  rm -rf "$1"
  $PY -m sdb.run_schedules --data data/dancetrack/val --dets runs/dets/val --seqs $SEQS \
    --tracker lk --schedules every stride8 stride12 trigger --trigger-config $CFG \
    --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq $((25 * 22))   # 25 sequences x (1 + 8 + 12 + 1)
}
run runs/d7_val/A results/d7_val_gate.csv
run runs/d7_val/B $C/d7_val_gate_B.csv
scripts/ab_check.sh results/d7_val_gate.csv $C/d7_val_gate_B.csv runs/d7_val/A runs/d7_val/B
echo "val: A == B (CSV and tracker files)"
sha256sum results/d7_val_gate.csv $C/d7_val_gate_B.csv
$PY -m sdb.gate_stats validity results/d7_val_gate.csv --sha $SHA --budget 12 --expect-seqs $SEQS
