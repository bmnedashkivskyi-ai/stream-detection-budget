#!/usr/bin/env bash
# Run one D8 dev attempt twice (A, B), require A == B, then the proxy.
# Usage: scripts/d8_attempt.sh NN   (config configs/d8_attemptNN.json; needs scripts/d8_flow.sh train1 <20 seqs>
#   for the config's scale/updates and scripts/d8_base.sh first; reuses results/d8_dev_base.csv)
set -euo pipefail
cd "$(dirname "$0")/.."
NN=$1; CFG=configs/d8_attempt$NN.json
PY=".venv/bin/python -X faulthandler"
SEQS="dancetrack0001 dancetrack0002 dancetrack0006 dancetrack0008 dancetrack0012 dancetrack0015 dancetrack0016 dancetrack0020 dancetrack0023 dancetrack0024 dancetrack0027 dancetrack0029 dancetrack0032 dancetrack0033 dancetrack0037 dancetrack0039 dancetrack0044 dancetrack0045 dancetrack0049 dancetrack0051"
C=runs/d8_dev/check; mkdir -p $C
BASE=results/d8_dev_base.csv
SHA=$(sha256sum $CFG | cut -d' ' -f1)
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json")).get("tracker", "lk")=="lk" else 1)' $BASE \
  || { echo "$BASE meta tracker is not lk (or absent)" >&2; exit 4; }
FLOW=runs/flow/train1/$($PY -c 'import json,sys; from sdb.flow import cache_dir_name; c=json.load(open(sys.argv[1])); print(cache_dir_name(c["flow_scale"], c["num_flow_updates"]))' $CFG)
test -d "$FLOW" || { echo "flow cache $FLOW missing (run scripts/d8_flow.sh train1 ...)" >&2; exit 9; }
run() { # $1 runs dir, $2 out csv
  rm -rf "$1"
  $PY -m sdb.run_schedules --data data/dancetrack/train1 --dets runs/dets/train1 --seqs $SEQS \
    --tracker raft --schedules stride12 --flow-cache $FLOW --carrier-config $CFG \
    --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq 240   # 20 sequences x 12 phases
}
run runs/d8_dev/attempt${NN}_A results/d8_dev_attempt$NN.csv
$PY -c 'import json,sys; m=json.load(open(sys.argv[1]+".meta.json")); sys.exit(0 if m.get("tracker")=="raft" and m.get("carrier_config_sha256")==sys.argv[2] else 1)' results/d8_dev_attempt$NN.csv $SHA \
  || { echo "attempt $NN A meta carrier_config_sha256 != sha256 of $CFG" >&2; exit 6; }
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json"))["dets_sha256"]==json.load(open(sys.argv[2]+".meta.json"))["dets_sha256"] else 1)' $BASE results/d8_dev_attempt$NN.csv \
  || { echo "dets_sha256 differs between $BASE and attempt $NN A meta" >&2; exit 7; }
run runs/d8_dev/attempt${NN}_B $C/d8_dev_attempt${NN}_B.csv
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json")).get("carrier_config_sha256")==sys.argv[2] and json.load(open(sys.argv[1]+".meta.json")).get("tracker")=="raft" else 1)' $C/d8_dev_attempt${NN}_B.csv $SHA \
  || { echo "attempt $NN B meta tracker != raft or carrier_config_sha256 != sha256 of $CFG" >&2; exit 6; }
scripts/ab_check.sh results/d8_dev_attempt$NN.csv $C/d8_dev_attempt${NN}_B.csv \
  runs/d8_dev/attempt${NN}_A runs/d8_dev/attempt${NN}_B
echo "attempt $NN: A == B (CSV and tracker files)"
sha256sum results/d8_dev_attempt$NN.csv $C/d8_dev_attempt${NN}_B.csv
$PY -m sdb.gate_stats proxy-d8 $BASE results/d8_dev_attempt$NN.csv
