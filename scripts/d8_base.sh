#!/usr/bin/env bash
# D8 dev base: LK stride8 (phases 0..7) + stride12 (phases 0..11) on the 20 train1 dev
# sequences, run twice (A, B); require A == B (CSV and tracker files).
# A -> results/d8_dev_base.csv (runs/d8_dev/base_A); B -> runs/d8_dev/check/d8_dev_base_B.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -X faulthandler"
SEQS="dancetrack0001 dancetrack0002 dancetrack0006 dancetrack0008 dancetrack0012 dancetrack0015 dancetrack0016 dancetrack0020 dancetrack0023 dancetrack0024 dancetrack0027 dancetrack0029 dancetrack0032 dancetrack0033 dancetrack0037 dancetrack0039 dancetrack0044 dancetrack0045 dancetrack0049 dancetrack0051"
C=runs/d8_dev/check; mkdir -p $C
run() { # $1 runs dir, $2 out csv
  rm -rf "$1"
  $PY -m sdb.run_schedules --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $SEQS \
    --tracker lk --schedules stride8 stride12 --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq 400   # 20 sequences x (8 + 12)
}
run runs/d8_dev/base_A results/d8_dev_base.csv
run runs/d8_dev/base_B $C/d8_dev_base_B.csv
scripts/ab_check.sh results/d8_dev_base.csv $C/d8_dev_base_B.csv runs/d8_dev/base_A runs/d8_dev/base_B
sha256sum results/d8_dev_base.csv $C/d8_dev_base_B.csv
