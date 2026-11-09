#!/usr/bin/env bash
# D9 val gate run (Task 4): the pinned light carrier at stride 12 (12 phases) on the 25 DanceTrack val
# sequences, twice (A, B), A == B required. Needs scripts/d9_light.sh val <25 seqs> first.
# Usage: scripts/d9_val.sh CONFIG   (the pinned config, configs/d9_attempt01.json)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=$1
PY=".venv/bin/python -X faulthandler"
SEQS="dancetrack0004 dancetrack0005 dancetrack0007 dancetrack0010 dancetrack0014 dancetrack0018 dancetrack0019 dancetrack0025 dancetrack0026 dancetrack0030 dancetrack0034 dancetrack0035 dancetrack0041 dancetrack0043 dancetrack0047 dancetrack0058 dancetrack0063 dancetrack0065 dancetrack0073 dancetrack0077 dancetrack0079 dancetrack0081 dancetrack0090 dancetrack0094 dancetrack0097"
C=runs/d9_val/check; mkdir -p $C
run() { # $1 runs dir, $2 out csv
  rm -rf "$1"
  $PY -m sdb.run_schedules --data data/dancetrack/val --dets runs/dets/val --seqs $SEQS \
    --tracker light --schedules stride12 --light-dets runs/dets_light/val --carrier-config $CFG \
    --runs "$1" --out "$2" --workers 4 > "$1.log" 2>&1
  test "$(($(wc -l < "$2")-1))" -eq 300   # 25 sequences x 12 phases
}
run runs/d9_val/A results/d9_val_gate.csv
run runs/d9_val/B $C/d9_val_gate_B.csv
$PY -c 'import json,sys; a=json.load(open(sys.argv[1]+".meta.json")); b=json.load(open(sys.argv[2]+".meta.json")); sys.exit(0 if a["tracker"]=="light" and a["carrier_config_sha256"]==b["carrier_config_sha256"] and a["light_dets_sha256"]==b["light_dets_sha256"] and a["dets_sha256"]==b["dets_sha256"] else 1)' results/d9_val_gate.csv $C/d9_val_gate_B.csv \
  || { echo "A/B meta mismatch" >&2; exit 6; }
scripts/ab_check.sh results/d9_val_gate.csv $C/d9_val_gate_B.csv runs/d9_val/A runs/d9_val/B
sha256sum results/d9_val_gate.csv $C/d9_val_gate_B.csv
echo "d9 val: A == B"
