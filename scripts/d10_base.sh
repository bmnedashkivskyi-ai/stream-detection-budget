#!/usr/bin/env bash
# D10 dev base on the 45 SportsMOT train sequences, each run twice (A, B), A == B required
# (CSV and tracker files); <= 4 workers, 1 thread per worker (run_schedules).
#   results/d10_dev_base.csv   LK stride8 (8 phases) + stride12 (12 phases)   45 x 20 = 900 rows
#   results/d10_dev_d9ref.csv  light stride12 with configs/d10_d9ref.json (D9 unchanged)  45 x 12 = 540 rows
# B copies -> runs/d10_dev/check/. Needs scripts/d10_caches.sh train first.
# D10_RESUME=d9ref: keep the finished LK base (A and B), re-check A == B, run only the d9ref part.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -X faulthandler"
SEQS=$(ls data/sportsmot/train | LC_ALL=C sort | tr '\n' ' ')
[ "$(echo $SEQS | wc -w)" -eq 45 ] || { echo "need 45 train sequences" >&2; exit 4; }
DETS=runs/dets/sportsmot_train; LIGHT=runs/dets_light/sportsmot_train
test -d "$DETS" || { echo "$DETS missing (scripts/d10_caches.sh train)" >&2; exit 9; }
test -d "$LIGHT" || { echo "$LIGHT missing (scripts/d10_caches.sh train)" >&2; exit 9; }
C=runs/d10_dev/check; mkdir -p $C
run_lk() { # $1 runs dir, $2 out csv
  rm -rf "${1:?}"
  $PY -m sdb.run_schedules --data data/sportsmot/train --dets $DETS --seqs $SEQS \
    --tracker lk --schedules stride8 stride12 --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq 900   # 45 sequences x (8 + 12)
}
run_light() { # $1 runs dir, $2 out csv
  rm -rf "${1:?}"
  $PY -m sdb.run_schedules --data data/sportsmot/train --dets $DETS --seqs $SEQS \
    --tracker light --schedules stride12 --light-dets $LIGHT --carrier-config configs/d10_d9ref.json \
    --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq 540   # 45 sequences x 12
}
if [ "${D10_RESUME:-}" = d9ref ]; then
  test "$(($(wc -l < results/d10_dev_base.csv)-1))" -eq 900
  test "$(($(wc -l < $C/d10_dev_base_B.csv)-1))" -eq 900
  echo "resume: LK base kept"
else
  run_lk runs/d10_dev/base_A results/d10_dev_base.csv
  run_lk runs/d10_dev/base_B $C/d10_dev_base_B.csv
fi
scripts/ab_check.sh results/d10_dev_base.csv $C/d10_dev_base_B.csv runs/d10_dev/base_A runs/d10_dev/base_B
run_light runs/d10_dev/d9ref_A results/d10_dev_d9ref.csv
run_light runs/d10_dev/d9ref_B $C/d10_dev_d9ref_B.csv
$PY -c 'import json,sys; a=json.load(open(sys.argv[1]+".meta.json")); b=json.load(open(sys.argv[2]+".meta.json")); sys.exit(0 if a["tracker"]=="light" and a["carrier_config_sha256"]==b["carrier_config_sha256"] and a["light_dets_sha256"]==b["light_dets_sha256"] and a["dets_sha256"]==b["dets_sha256"] else 1)' results/d10_dev_d9ref.csv $C/d10_dev_d9ref_B.csv \
  || { echo "d9ref A/B meta mismatch" >&2; exit 6; }
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json"))["dets_sha256"]==json.load(open(sys.argv[2]+".meta.json"))["dets_sha256"] else 1)' results/d10_dev_d9ref.csv results/d10_dev_base.csv \
  || { echo "dets_sha256 differs between d9ref and base metas" >&2; exit 7; }
scripts/ab_check.sh results/d10_dev_d9ref.csv $C/d10_dev_d9ref_B.csv runs/d10_dev/d9ref_A runs/d10_dev/d9ref_B
sha256sum results/d10_dev_base.csv $C/d10_dev_base_B.csv results/d10_dev_d9ref.csv $C/d10_dev_d9ref_B.csv
echo "d10 dev base: A == B"
