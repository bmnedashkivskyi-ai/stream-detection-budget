#!/usr/bin/env bash
# D14 val gate run (G-0029, G-0030, G-0031): both arms, LK stride 12 and the D13 attempt-01 candidate
# (lkb stride12, configs/d13_attempt01.json), on the 45 SportsMOT val sequences (second use), each run
# twice (A, B) with A == B required. Refuses to run unless research/LEDGER.md has a line starting
# "## ... · Ruling · ...pinned for G-0029" whose entry quotes the config's sha256 and the pinned commit
# (the pin Ruling); val is untouched before it. The guard runs before any data access.
#   results/d14_val_lk12.csv  LK stride12 (12 phases)        45 x 12 = 540 rows
#   results/d14_val_lkb.csv   candidate lkb stride12         540 rows
# Usage: scripts/d14_val.sh   (no arguments)
# D14_RESUME=1 after a crash: every pass that has <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume; a pass without state starts fresh.
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/d14_pin_guard.sh
pin_guard14 research/LEDGER.md configs/d13_attempt01.json || exit $?
git diff --quiet HEAD -- sdb scripts configs \
  || { echo "tracked changes in sdb/ scripts/ configs/ vs HEAD; commit first" >&2; exit 5; }
test -z "$(git status --porcelain -- sdb scripts configs)" \
  || { echo "untracked or modified files in sdb/ scripts/ configs/ (git status --porcelain); commit or remove first" >&2; exit 5; }
echo "HEAD $(git rev-parse HEAD)"
CSHA=$(sha256sum configs/d13_attempt01.json | cut -d' ' -f1)
D10=results/d10_val_lk.csv
PY=".venv/bin/python -X faulthandler"
SEQS=$(ls data/sportsmot/val | LC_ALL=C sort | tr '\n' ' ')
[ "$(echo $SEQS | wc -w)" -eq 45 ] || { echo "need 45 val sequences" >&2; exit 4; }
DETS=runs/dets/sportsmot_val
test -d "$DETS" || { echo "$DETS missing (scripts/d10_caches.sh val)" >&2; exit 9; }
C=runs/d14_val/check; mkdir -p $C
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D14_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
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
    "$@" --schedules stride12 --runs "$runs" --out "$out" --workers 4 $R >> "$runs.log" 2>&1 \
    || { tail -20 "$runs.log" >&2; exit 1; }
  test "$(($(wc -l < "$out")-1))" -eq 540 \
    || { echo "$out: expected 540 rows (45 sequences x 12 phases)" >&2; exit 1; }
}
LK=results/d14_val_lk12.csv; LKB=results/d14_val_lkb.csv
run_arm runs/d14_val/lk12_A $LK --tracker lk
run_arm runs/d14_val/lk12_B $C/d14_val_lk12_B.csv --tracker lk
run_arm runs/d14_val/lkb_A $LKB --tracker lkb --carrier-config configs/d13_attempt01.json
run_arm runs/d14_val/lkb_B $C/d14_val_lkb_B.csv --tracker lkb --carrier-config configs/d13_attempt01.json
$PY -c 'import json,sys; m=[json.load(open(p+".meta.json")) for p in sys.argv[1:5]]; ref=json.load(open(sys.argv[5]+".meta.json"))["dets_sha256"]; ok=all(x["tracker"]=="lk" for x in m[:2]) and all(x["tracker"]=="lkb" and x["carrier_config_sha256"]==sys.argv[6] for x in m[2:]) and all(x["dets_sha256"]==ref for x in m); sys.exit(0 if ok else 1)' \
  $LK $C/d14_val_lk12_B.csv $LKB $C/d14_val_lkb_B.csv $D10 $CSHA \
  || { echo "meta mismatch (tracker, carrier_config_sha256, dets_sha256 vs $D10)" >&2; exit 6; }
scripts/ab_check.sh $LK $C/d14_val_lk12_B.csv runs/d14_val/lk12_A runs/d14_val/lk12_B
scripts/ab_check.sh $LKB $C/d14_val_lkb_B.csv runs/d14_val/lkb_A runs/d14_val/lkb_B
sha256sum $LK $LKB $C/d14_val_lk12_B.csv $C/d14_val_lkb_B.csv
echo "d14 val: A == B (both arms); git commit $(git rev-parse HEAD)"
