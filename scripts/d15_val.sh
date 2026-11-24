#!/usr/bin/env bash
# D15 val gate run (G-0032, G-0033, G-0034): both arms, the D10 light carrier (configs/d10_attempt01.json)
# and the pinned lightb attempt (configs/d15_attemptNN.json), on the 45 SportsMOT val sequences (third
# use), stride 12, each run twice (A, B) with A == B required. Refuses to run unless research/LEDGER.md
# has a line starting "## ... · Ruling · ...pinned for G-0032" whose entry quotes the config's sha256
# and the dev attempt's git_commit (results/d15_dev_attemptNN.csv.meta.json), and sdb/ at HEAD equals
# that commit's except sdb/gate_stats.py (scripts/d15_pin_guard.sh); val is untouched before it.
#   results/d15_val_d10.csv      light stride12, configs/d10_attempt01.json   45 x 12 = 540 rows
#   results/d15_val_lightb.csv   lightb stride12, the pinned config           540 rows
# Then OC-117: prints "equal" if results/d15_val_d10.csv equals results/d10_val_gate.csv on the
# columns schedule, phase, seq, calls, frames, HOTA, DetA, AssA, MOTA, IDF1, IDSW row for row, else
# "differ N" (N rows); no metric value is printed. The new run is the baseline either way.
# Usage: scripts/d15_val.sh NN   (the pinned attempt number)
# D15_RESUME=1 after a crash: every pass that has <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume; a pass without state starts fresh.
set -euo pipefail
cd "$(dirname "$0")/.."
NN=${1:?usage: scripts/d15_val.sh NN}
[[ "$NN" =~ ^[0-9][0-9]$ ]] || { echo "NN must be two digits, got '$NN'" >&2; exit 2; }
. scripts/d15_pin_guard.sh
pin_guard15 research/LEDGER.md configs/d15_attempt$NN.json results/d15_dev_attempt$NN.csv || exit $?
git diff --quiet HEAD -- sdb scripts configs \
  || { echo "tracked changes in sdb/ scripts/ configs/ vs HEAD; commit first" >&2; exit 5; }
test -z "$(git status --porcelain -- sdb scripts configs)" \
  || { echo "untracked or modified files in sdb/ scripts/ configs/ (git status --porcelain); commit or remove first" >&2; exit 5; }
echo "HEAD $(git rev-parse HEAD)"
D10SHA=$(sha256sum configs/d10_attempt01.json | cut -d' ' -f1)
LBSHA=$(sha256sum configs/d15_attempt$NN.json | cut -d' ' -f1)
REF=results/d10_val_gate.csv
PY=".venv/bin/python -X faulthandler"
SEQS=$(ls data/sportsmot/val | LC_ALL=C sort | tr '\n' ' ')
[ "$(echo $SEQS | wc -w)" -eq 45 ] || { echo "need 45 val sequences" >&2; exit 4; }
DETS=runs/dets/sportsmot_val; LIGHT=runs/dets_light/sportsmot_val
test -d "$DETS" || { echo "$DETS missing (scripts/d10_caches.sh val)" >&2; exit 9; }
test -d "$LIGHT" || { echo "$LIGHT missing (scripts/d10_caches.sh val)" >&2; exit 9; }
$PY -c 'import hashlib,json,sys; ref=json.load(open(sys.argv[1]+".meta.json")); seqs=sys.argv[4:]; sha=lambda d,q: hashlib.sha256(open(f"{d}/{q}.npz","rb").read()).hexdigest(); ok=ref["dets_sha256"]=={q: sha(sys.argv[2], q) for q in seqs} and ref["light_dets_sha256"]=={q: sha(sys.argv[3], q) for q in seqs}; sys.exit(0 if ok else 1)' \
  $REF $DETS $LIGHT $SEQS \
  || { echo "cache files in $DETS / $LIGHT do not match dets_sha256 / light_dets_sha256 of $REF.meta.json (before any run)" >&2; exit 7; }
C=runs/d15_val/check; mkdir -p $C
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D15_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run_arm() { # $1 runs dir, $2 out csv, $3... tracker arguments
  local runs=$1 out=$2 R
  shift 2
  R=$(resume_flag "$runs")
  taskset -c 0-6,8-11 $PY -m sdb.run_schedules --data data/sportsmot/val --dets $DETS --seqs $SEQS \
    "$@" --light-dets $LIGHT --schedules stride12 --runs "$runs" --out "$out" --workers 4 $R >> "$runs.log" 2>&1 \
    || { tail -20 "$runs.log" >&2; exit 1; }
  test "$(($(wc -l < "$out")-1))" -eq 540 \
    || { echo "$out: expected 540 rows (45 sequences x 12 phases)" >&2; exit 1; }
}
eq_check() { # $1 new csv, $2 reference csv: "equal" or "differ N" on the metric columns (no values)
  $PY -c 'import csv,sys
cols = ["schedule", "phase", "seq", "calls", "frames", "HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"]
r = [[[x[c] for c in cols] for x in csv.DictReader(open(p, newline=""))] for p in sys.argv[1:3]]
n = sum(a != b for a, b in zip(*r)) + abs(len(r[0]) - len(r[1]))
print("equal" if n == 0 else f"differ {n}")' "$1" "$2"
}
D10=results/d15_val_d10.csv; LB=results/d15_val_lightb.csv
run_arm runs/d15_val/d10_A $D10 --tracker light --carrier-config configs/d10_attempt01.json
run_arm runs/d15_val/d10_B $C/d15_val_d10_B.csv --tracker light --carrier-config configs/d10_attempt01.json
run_arm runs/d15_val/lightb_A $LB --tracker lightb --carrier-config configs/d15_attempt$NN.json
run_arm runs/d15_val/lightb_B $C/d15_val_lightb_B.csv --tracker lightb --carrier-config configs/d15_attempt$NN.json
$PY -c 'import json,sys; m=[json.load(open(p+".meta.json")) for p in sys.argv[1:5]]; ref=json.load(open(sys.argv[5]+".meta.json")); ok=all(x["tracker"]=="light" and x["carrier_config_sha256"]==sys.argv[6] for x in m[:2]) and all(x["tracker"]=="lightb" and x["carrier_config_sha256"]==sys.argv[7] for x in m[2:]) and all(x["dets_sha256"]==ref["dets_sha256"] and x["light_dets_sha256"]==ref["light_dets_sha256"] for x in m); sys.exit(0 if ok else 1)' \
  $D10 $C/d15_val_d10_B.csv $LB $C/d15_val_lightb_B.csv $REF $D10SHA $LBSHA \
  || { echo "meta mismatch (tracker, carrier_config_sha256, dets_sha256 / light_dets_sha256 vs $REF)" >&2; exit 6; }
scripts/ab_check.sh $D10 $C/d15_val_d10_B.csv runs/d15_val/d10_A runs/d15_val/d10_B
scripts/ab_check.sh $LB $C/d15_val_lightb_B.csv runs/d15_val/lightb_A runs/d15_val/lightb_B
sha256sum $D10 $LB $C/d15_val_d10_B.csv $C/d15_val_lightb_B.csv
echo "OC-117: $D10 vs $REF, metric columns row for row:"
eq_check results/d15_val_d10.csv results/d10_val_gate.csv
echo "d15 val: A == B (both arms); git commit $(git rev-parse HEAD)"
