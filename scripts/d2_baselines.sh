#!/usr/bin/env bash
# D2 plan Task 4 Steps 2-3: Kalman baseline curve and dev base (every + 16-phase
# stride 16), each run twice (A, B) and accepted only if byte-identical.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -X faulthandler"
SEQS="dancetrack0006 dancetrack0008 dancetrack0012 dancetrack0032 dancetrack0051"
C=runs/d2_dev/check; mkdir -p $C
bc() { # $1 runs dir, $2 out csv
  rm -rf "$1"
  $PY -m sdb.baseline_curve --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $SEQS \
    --tracker kalman --strides 1 2 4 8 16 32 --runs "$1" --out "$2" > "$1.log" 2>&1
}
base() { # $1 runs dir, $2 out csv
  rm -rf "$1"
  $PY -m sdb.run_schedules --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $SEQS \
    --tracker kalman --schedules every stride16 --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq 85
}
bc runs/d2_dev/bc_A results/d2_baseline_curve_train_dev.csv
bc runs/d2_dev/bc_B $C/d2_baseline_curve_train_dev_B.csv
scripts/ab_check.sh results/d2_baseline_curve_train_dev.csv $C/d2_baseline_curve_train_dev_B.csv runs/d2_dev/bc_A runs/d2_dev/bc_B
base runs/d2_dev/base_A results/d2_dev_base.csv
base runs/d2_dev/base_B $C/d2_dev_base_B.csv
scripts/ab_check.sh results/d2_dev_base.csv $C/d2_dev_base_B.csv runs/d2_dev/base_A runs/d2_dev/base_B
sha256sum results/d2_baseline_curve_train_dev.csv $C/d2_baseline_curve_train_dev_B.csv results/d2_dev_base.csv $C/d2_dev_base_B.csv
echo "D2 BASELINES DONE"
