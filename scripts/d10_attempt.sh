#!/usr/bin/env bash
# Run one D10 dev attempt twice (A, B) on the 45 SportsMOT train sequences, require A == B,
# then the proxy. Usage: scripts/d10_attempt.sh NN   (config configs/d10_attemptNN.json; needs
# scripts/d10_caches.sh train and scripts/d10_base.sh first)
# D10_RESUME=B: keep a finished pass A (540 rows; its meta checks are re-run), run pass B onwards (OC-094).
set -euo pipefail
cd "$(dirname "$0")/.."
NN=${1:?usage: scripts/d10_attempt.sh NN}; CFG=configs/d10_attempt$NN.json
PY=".venv/bin/python -X faulthandler"
SEQS=$(ls data/sportsmot/train | LC_ALL=C sort | tr '\n' ' ')
[ "$(echo $SEQS | wc -w)" -eq 45 ] || { echo "need 45 train sequences" >&2; exit 4; }
C=runs/d10_dev/check; mkdir -p $C
BASE=results/d10_dev_base.csv
LIGHT=runs/dets_light/sportsmot_train
DETS=runs/dets/sportsmot_train
SHA=$(sha256sum $CFG | cut -d' ' -f1)
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json")).get("tracker", "lk")=="lk" else 1)' $BASE \
  || { echo "$BASE meta tracker is not lk (or absent)" >&2; exit 4; }
test -d "$LIGHT" || { echo "light cache $LIGHT missing (run scripts/d10_caches.sh train)" >&2; exit 9; }
run() { # $1 runs dir, $2 out csv
  rm -rf "${1:?}"
  $PY -m sdb.run_schedules --data data/sportsmot/train --dets $DETS --seqs $SEQS \
    --tracker light --schedules stride12 --light-dets $LIGHT --carrier-config $CFG \
    --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq 540   # 45 sequences x 12 phases
}
if [ "${D10_RESUME:-}" = B ]; then
  test "$(($(wc -l < results/d10_dev_attempt$NN.csv)-1))" -eq 540
  echo "resume: pass A kept"
else
  run runs/d10_dev/attempt${NN}_A results/d10_dev_attempt$NN.csv
fi
$PY -c 'import json,sys; m=json.load(open(sys.argv[1]+".meta.json")); sys.exit(0 if m.get("tracker")=="light" and m.get("carrier_config_sha256")==sys.argv[2] else 1)' results/d10_dev_attempt$NN.csv $SHA \
  || { echo "attempt $NN A meta tracker != light or carrier_config_sha256 != sha256 of $CFG" >&2; exit 6; }
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json"))["dets_sha256"]==json.load(open(sys.argv[2]+".meta.json"))["dets_sha256"] else 1)' $BASE results/d10_dev_attempt$NN.csv \
  || { echo "dets_sha256 differs between $BASE and attempt $NN A meta" >&2; exit 7; }
run runs/d10_dev/attempt${NN}_B $C/d10_dev_attempt${NN}_B.csv
$PY -c 'import json,sys; m=json.load(open(sys.argv[1]+".meta.json")); sys.exit(0 if m.get("tracker")=="light" and m.get("carrier_config_sha256")==sys.argv[2] else 1)' $C/d10_dev_attempt${NN}_B.csv $SHA \
  || { echo "attempt $NN B meta tracker != light or carrier_config_sha256 != sha256 of $CFG" >&2; exit 6; }
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json"))["light_dets_sha256"]==json.load(open(sys.argv[2]+".meta.json"))["light_dets_sha256"] else 1)' results/d10_dev_attempt$NN.csv $C/d10_dev_attempt${NN}_B.csv \
  || { echo "light_dets_sha256 differs between attempt $NN A and B metas" >&2; exit 8; }
scripts/ab_check.sh results/d10_dev_attempt$NN.csv $C/d10_dev_attempt${NN}_B.csv \
  runs/d10_dev/attempt${NN}_A runs/d10_dev/attempt${NN}_B
echo "attempt $NN: A == B (CSV and tracker files)"
sha256sum results/d10_dev_attempt$NN.csv $C/d10_dev_attempt${NN}_B.csv
$PY -m sdb.gate_stats proxy-d10 $BASE results/d10_dev_attempt$NN.csv
