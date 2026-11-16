#!/usr/bin/env bash
# Goal 08 grounding (exploratory dev): the Goal 06 oracle carriers (trans: GT centre motion, size
# kept; full: GT box map) at stride 12 on the 45 SportsMOT train sequences, run twice (A, B) and
# required byte-identical. Dev GT is read as an oracle; SportsMOT val is not touched.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -X faulthandler"
SEQS=$(ls data/sportsmot/train | LC_ALL=C sort | tr '\n' ' ')
[ "$(echo $SEQS | wc -w)" -eq 45 ] || { echo "need 45 train sequences" >&2; exit 4; }
mkdir -p runs/goal08/check
export ORACLE_DATA=data/sportsmot/train ORACLE_DETS=runs/dets/sportsmot_train
# GOAL08_RESUME=B (OC-102): keep a finished pass A (1080 rows) and re-run pass B only.
PASSES="A B"
if [ "${GOAL08_RESUME:-}" = B ]; then
  test "$(($(wc -l < results/goal08_ceiling_dev.csv)-1))" -eq 1080 || { echo "pass A incomplete" >&2; exit 4; }
  PASSES="B"
fi
for X in $PASSES; do
  O=results/goal08_ceiling_dev.csv
  [ $X = B ] && O=runs/goal08/check/goal08_ceiling_dev_B.csv
  rm -rf runs/goal08/ceiling_$X
  PYTHONPATH=. $PY scripts/goal06_carrier_ceiling.py runs/goal08/ceiling_$X $O $SEQS > runs/goal08/ceiling_$X.log 2>&1 \
    || { tail -20 runs/goal08/ceiling_$X.log >&2; exit 1; }
  test "$(($(wc -l < $O)-1))" -eq 1080   # 2 modes x 12 phases x 45 sequences
done
cmp results/goal08_ceiling_dev.csv runs/goal08/check/goal08_ceiling_dev_B.csv
diff -r runs/goal08/ceiling_A runs/goal08/ceiling_B > /dev/null
sha256sum results/goal08_ceiling_dev.csv
echo "goal08 ceiling: A == B"
