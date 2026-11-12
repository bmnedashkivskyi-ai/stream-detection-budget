#!/usr/bin/env bash
# D10 val gate run (G-0018, G-0019; OC-093): two files from this one script at one commit, each run
# twice (A, B) with A == B required, on the 45 SportsMOT val sequences. Needs
# scripts/d10_caches.sh val first. Refuses to run unless research/LEDGER.md has a line starting
# "## " containing "pinned for G-0018" (the pin Ruling; val is untouched before it, OC-091).
#   results/d10_val_gate.csv  candidate: light stride12 (12 phases) with CONFIG   45 x 12 = 540 rows
#   results/d10_val_lk.csv    LK stride8 (8 phases)                               45 x 8  = 360 rows
# Usage: scripts/d10_val.sh CONFIG   (the pinned config, e.g. configs/d10_attempt01.json)
# D10_RESUME=1 after a crash: every pass that has <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume (stored tracking jobs and evaluations reused, the CSV is the same bytes;
#   Ruling 2026-11-12 "Evaluation resumable by phase"); a pass without state starts fresh.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?usage: scripts/d10_val.sh CONFIG}
grep -qE '^## .*pinned for G-0018' research/LEDGER.md \
  || { echo "no pin Ruling ('## ... pinned for G-0018') in research/LEDGER.md; refusing to touch val" >&2; exit 5; }
test -f "$CFG" || { echo "config $CFG missing" >&2; exit 2; }
CSHA=$(sha256sum "$CFG" | cut -d' ' -f1)
grep -E '^## .*pinned for G-0018' research/LEDGER.md >/dev/null  # (checked above)
# the pin Ruling entry must quote the config's sha256 (any line from the pin heading to the next "## ")
awk '/^## /{p=($0 ~ /pinned for G-0018/)} p' research/LEDGER.md | grep -q "$CSHA" \
  || { echo "sha256 $CSHA of $CFG is not quoted in the pin Ruling entry of research/LEDGER.md" >&2; exit 5; }
echo "config $CFG sha256 $CSHA (quoted in the pin Ruling)"
git diff --quiet HEAD -- sdb scripts configs \
  || { echo "tracked changes in sdb/ scripts/ configs/ vs HEAD; commit first" >&2; exit 5; }
echo "HEAD $(git rev-parse HEAD)"
PY=".venv/bin/python -X faulthandler"
SEQS=$(ls data/sportsmot/val | LC_ALL=C sort | tr '\n' ' ')
[ "$(echo $SEQS | wc -w)" -eq 45 ] || { echo "need 45 val sequences" >&2; exit 4; }
DETS=runs/dets/sportsmot_val; LIGHT=runs/dets_light/sportsmot_val
test -d "$DETS" || { echo "$DETS missing (scripts/d10_caches.sh val)" >&2; exit 9; }
test -d "$LIGHT" || { echo "$LIGHT missing (scripts/d10_caches.sh val)" >&2; exit 9; }
C=runs/d10_val/check; mkdir -p $C
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D10_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run_gate() { # $1 runs dir, $2 out csv
  R=$(resume_flag "$1")
  $PY -m sdb.run_schedules --data data/sportsmot/val --dets $DETS --seqs $SEQS \
    --tracker light --schedules stride12 --light-dets $LIGHT --carrier-config $CFG \
    --runs "$1" --out "$2" --workers 4 $R >> "$1.log" 2>&1 \
    || { tail -20 "$1.log" >&2; exit 1; }
  test "$(($(wc -l < "$2")-1))" -eq 540   # 45 sequences x 12 phases
}
run_lk() { # $1 runs dir, $2 out csv
  R=$(resume_flag "$1")
  $PY -m sdb.run_schedules --data data/sportsmot/val --dets $DETS --seqs $SEQS \
    --tracker lk --schedules stride8 --runs "$1" --out "$2" --workers 4 $R >> "$1.log" 2>&1 \
    || { tail -20 "$1.log" >&2; exit 1; }
  test "$(($(wc -l < "$2")-1))" -eq 360   # 45 sequences x 8 phases
}
run_gate runs/d10_val/gate_A results/d10_val_gate.csv
run_gate runs/d10_val/gate_B $C/d10_val_gate_B.csv
$PY -c 'import json,sys; a=json.load(open(sys.argv[1]+".meta.json")); b=json.load(open(sys.argv[2]+".meta.json")); sys.exit(0 if a["tracker"]=="light" and a["carrier_config_sha256"]==b["carrier_config_sha256"] and a["light_dets_sha256"]==b["light_dets_sha256"] and a["dets_sha256"]==b["dets_sha256"] else 1)' results/d10_val_gate.csv $C/d10_val_gate_B.csv \
  || { echo "gate A/B meta mismatch" >&2; exit 6; }
scripts/ab_check.sh results/d10_val_gate.csv $C/d10_val_gate_B.csv runs/d10_val/gate_A runs/d10_val/gate_B
run_lk runs/d10_val/lk_A results/d10_val_lk.csv
run_lk runs/d10_val/lk_B $C/d10_val_lk_B.csv
$PY -c 'import json,sys; a=json.load(open(sys.argv[1]+".meta.json")); b=json.load(open(sys.argv[2]+".meta.json")); sys.exit(0 if a["tracker"]=="lk" and b["tracker"]=="lk" and a["dets_sha256"]==b["dets_sha256"] else 1)' results/d10_val_lk.csv $C/d10_val_lk_B.csv \
  || { echo "lk A/B meta mismatch" >&2; exit 6; }
scripts/ab_check.sh results/d10_val_lk.csv $C/d10_val_lk_B.csv runs/d10_val/lk_A runs/d10_val/lk_B
sha256sum results/d10_val_gate.csv $C/d10_val_gate_B.csv results/d10_val_lk.csv $C/d10_val_lk_B.csv
echo "d10 val: A == B (both files); git commit $(git rev-parse HEAD)"
