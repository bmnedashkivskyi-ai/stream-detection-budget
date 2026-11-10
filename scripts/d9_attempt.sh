#!/usr/bin/env bash
# Run one D9 dev attempt twice (A, B), require A == B, then the proxy.
# Usage: scripts/d9_attempt.sh NN   (config configs/d9_attemptNN.json; needs scripts/d9_light.sh train1 <20 seqs>
#   first; reuses results/d8_dev_base.csv)
set -euo pipefail
cd "$(dirname "$0")/.."
NN=$1; CFG=configs/d9_attempt$NN.json
PY=".venv/bin/python -X faulthandler"
SEQS="dancetrack0001 dancetrack0002 dancetrack0006 dancetrack0008 dancetrack0012 dancetrack0015 dancetrack0016 dancetrack0020 dancetrack0023 dancetrack0024 dancetrack0027 dancetrack0029 dancetrack0032 dancetrack0033 dancetrack0037 dancetrack0039 dancetrack0044 dancetrack0045 dancetrack0049 dancetrack0051"
C=runs/d9_dev/check; mkdir -p $C
BASE=results/d8_dev_base.csv
LIGHT=runs/dets_light/train1
SHA=$(sha256sum $CFG | cut -d' ' -f1)
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json")).get("tracker", "lk")=="lk" else 1)' $BASE \
  || { echo "$BASE meta tracker is not lk (or absent)" >&2; exit 4; }
test -d "$LIGHT" || { echo "light cache $LIGHT missing (run scripts/d9_light.sh train1 ...)" >&2; exit 9; }
run() { # $1 runs dir, $2 out csv
  rm -rf "$1"
  $PY -m sdb.run_schedules --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $SEQS \
    --tracker light --schedules stride12 --light-dets $LIGHT --carrier-config $CFG \
    --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq 240   # 20 sequences x 12 phases
}
run runs/d9_dev/attempt${NN}_A results/d9_dev_attempt$NN.csv
$PY -c 'import json,sys; m=json.load(open(sys.argv[1]+".meta.json")); sys.exit(0 if m.get("tracker")=="light" and m.get("carrier_config_sha256")==sys.argv[2] else 1)' results/d9_dev_attempt$NN.csv $SHA \
  || { echo "attempt $NN A meta tracker != light or carrier_config_sha256 != sha256 of $CFG" >&2; exit 6; }
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json"))["dets_sha256"]==json.load(open(sys.argv[2]+".meta.json"))["dets_sha256"] else 1)' $BASE results/d9_dev_attempt$NN.csv \
  || { echo "dets_sha256 differs between $BASE and attempt $NN A meta" >&2; exit 7; }
run runs/d9_dev/attempt${NN}_B $C/d9_dev_attempt${NN}_B.csv
$PY -c 'import json,sys; m=json.load(open(sys.argv[1]+".meta.json")); sys.exit(0 if m.get("tracker")=="light" and m.get("carrier_config_sha256")==sys.argv[2] else 1)' $C/d9_dev_attempt${NN}_B.csv $SHA \
  || { echo "attempt $NN B meta tracker != light or carrier_config_sha256 != sha256 of $CFG" >&2; exit 6; }
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json"))["light_dets_sha256"]==json.load(open(sys.argv[2]+".meta.json"))["light_dets_sha256"] else 1)' results/d9_dev_attempt$NN.csv $C/d9_dev_attempt${NN}_B.csv \
  || { echo "light_dets_sha256 differs between attempt $NN A and B metas" >&2; exit 8; }
scripts/ab_check.sh results/d9_dev_attempt$NN.csv $C/d9_dev_attempt${NN}_B.csv \
  runs/d9_dev/attempt${NN}_A runs/d9_dev/attempt${NN}_B
echo "attempt $NN: A == B (CSV and tracker files)"
sha256sum results/d9_dev_attempt$NN.csv $C/d9_dev_attempt${NN}_B.csv
$PY -m sdb.gate_stats proxy-d8 $BASE results/d9_dev_attempt$NN.csv
