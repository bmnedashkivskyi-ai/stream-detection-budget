#!/usr/bin/env bash
# Goal 06 selection analysis (exploratory dev): oracle carriers at stride 12 and LK every frame
# on the 20 train1 sequences, each run twice (A, B) and required byte-identical.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -X faulthandler"
SEQS="dancetrack0001 dancetrack0002 dancetrack0006 dancetrack0008 dancetrack0012 dancetrack0015 dancetrack0016 dancetrack0020 dancetrack0023 dancetrack0024 dancetrack0027 dancetrack0029 dancetrack0032 dancetrack0033 dancetrack0037 dancetrack0039 dancetrack0044 dancetrack0045 dancetrack0049 dancetrack0051"
mkdir -p runs/goal06 runs/goal06/check
for X in A B; do
  O=results/goal06_ceiling_dev.csv; E=results/goal06_every_dev.csv
  [ $X = B ] && { O=runs/goal06/check/goal06_ceiling_dev_B.csv; E=runs/goal06/check/goal06_every_dev_B.csv; }
  rm -rf runs/goal06/ceiling_$X runs/goal06/every_$X
  PYTHONPATH=. $PY scripts/goal06_carrier_ceiling.py runs/goal06/ceiling_$X $O $SEQS > runs/goal06/ceiling_$X.log 2>&1
  test "$(($(wc -l < $O)-1))" -eq 480
  $PY -m sdb.run_schedules --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $SEQS \
    --tracker lk --schedules every --runs runs/goal06/every_$X --out $E --workers 4 > runs/goal06/every_$X.log 2>&1
  test "$(($(wc -l < $E)-1))" -eq 20
done
cmp results/goal06_ceiling_dev.csv runs/goal06/check/goal06_ceiling_dev_B.csv
cmp results/goal06_every_dev.csv runs/goal06/check/goal06_every_dev_B.csv
sha256sum results/goal06_ceiling_dev.csv results/goal06_every_dev.csv
echo "goal06 ceiling: A == B"
