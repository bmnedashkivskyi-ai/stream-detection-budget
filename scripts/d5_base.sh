#!/usr/bin/env bash
# D5 dev base: every + stride8 (phases 0..7) + stride12 (phases 0..11) on the 5 dev
# sequences, LK tracker, run twice (A, B); require A == B.
# A -> results/d5_dev_base.csv (runs/d5_dev/base_A); B -> runs/d5_dev/check/d5_dev_base_B.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -X faulthandler"
SEQS="dancetrack0006 dancetrack0008 dancetrack0012 dancetrack0032 dancetrack0051"
C=runs/d5_dev/check; mkdir -p $C
run() { # $1 runs dir, $2 out csv
  rm -rf "$1"
  $PY -m sdb.run_schedules --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $SEQS \
    --tracker lk --schedules every stride8 stride12 --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq 105   # 5 sequences x (1 + 8 + 12)
}
run runs/d5_dev/base_A results/d5_dev_base.csv
run runs/d5_dev/base_B $C/d5_dev_base_B.csv
scripts/ab_check.sh results/d5_dev_base.csv $C/d5_dev_base_B.csv runs/d5_dev/base_A runs/d5_dev/base_B
sha256sum results/d5_dev_base.csv $C/d5_dev_base_B.csv
