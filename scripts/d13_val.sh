#!/usr/bin/env bash
# D13 val gate run (G-0026, G-0027, G-0028): the candidate only, run twice (A, B) with A == B
# required, on the 45 SportsMOT val sequences (second use). The LK arm is results/d10_val_lk.csv,
# unchanged (sha256 checked below). Refuses to run unless research/LEDGER.md has a line starting
# "## ... · Ruling · ...pinned for G-0026" whose entry quotes the config's sha256 (the pin Ruling;
# val is untouched before it).
#   results/d13_val_gate.csv  candidate: lkb stride12 (12 phases) with CONFIG   45 x 12 = 540 rows
# Usage: scripts/d13_val.sh CONFIG   (the pinned config, e.g. configs/d13_attempt01.json)
# D13_RESUME=1 after a crash: every pass that has <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume (Ruling 2026-11-12 "Evaluation resumable by phase"); a pass without
#   state starts fresh.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?usage: scripts/d13_val.sh CONFIG}
. scripts/d13_pin_guard.sh
test -f "$CFG" || { echo "config $CFG missing" >&2; exit 2; }
pin_guard research/LEDGER.md "$CFG" || exit $?
CSHA=$(sha256sum "$CFG" | cut -d' ' -f1)
git diff --quiet HEAD -- sdb scripts configs \
  || { echo "tracked changes in sdb/ scripts/ configs/ vs HEAD; commit first" >&2; exit 5; }
echo "HEAD $(git rev-parse HEAD)"
LK=results/d10_val_lk.csv
LK_SHA=9616dbce1f2ff5ab94ef7a251886851ddf9e46f982e3ee77616f9f4d4de9b8ab
test "$(sha256sum $LK | cut -d' ' -f1)" = "$LK_SHA" \
  || { echo "$LK sha256 is not $LK_SHA (the LK arm of G-0026..G-0028)" >&2; exit 3; }
PY=".venv/bin/python -X faulthandler"
SEQS=$(ls data/sportsmot/val | LC_ALL=C sort | tr '\n' ' ')
[ "$(echo $SEQS | wc -w)" -eq 45 ] || { echo "need 45 val sequences" >&2; exit 4; }
DETS=runs/dets/sportsmot_val
test -d "$DETS" || { echo "$DETS missing (scripts/d10_caches.sh val)" >&2; exit 9; }
C=runs/d13_val/check; mkdir -p $C
OUT=results/d13_val_gate.csv; OUTB=$C/d13_val_gate_B.csv
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D13_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run_gate() { # $1 runs dir, $2 out csv
  R=$(resume_flag "$1")
  taskset -c 0-6,8-11 $PY -m sdb.run_schedules --data data/sportsmot/val --dets $DETS --seqs $SEQS \
    --tracker lkb --schedules stride12 --carrier-config $CFG \
    --runs "$1" --out "$2" --workers 4 $R >> "$1.log" 2>&1 \
    || { tail -20 "$1.log" >&2; exit 1; }
  test "$(($(wc -l < "$2")-1))" -eq 540   # 45 sequences x 12 phases
}
run_gate runs/d13_val/gate_A $OUT
run_gate runs/d13_val/gate_B $OUTB
$PY -c 'import json,sys; a=json.load(open(sys.argv[1]+".meta.json")); b=json.load(open(sys.argv[2]+".meta.json")); sys.exit(0 if a["tracker"]=="lkb" and b["tracker"]=="lkb" and a["carrier_config_sha256"]==sys.argv[3]==b["carrier_config_sha256"] and a["dets_sha256"]==b["dets_sha256"] else 1)' $OUT $OUTB $CSHA \
  || { echo "gate A/B meta mismatch (tracker, carrier_config_sha256, dets_sha256)" >&2; exit 6; }
$PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+".meta.json"))["dets_sha256"]==json.load(open(sys.argv[2]+".meta.json"))["dets_sha256"] else 1)' $OUT $LK \
  || { echo "dets_sha256 differs between $OUT and $LK metas" >&2; exit 7; }
scripts/ab_check.sh $OUT $OUTB runs/d13_val/gate_A runs/d13_val/gate_B
sha256sum $OUT $OUTB $LK
echo "d13 val: A == B; git commit $(git rev-parse HEAD)"
