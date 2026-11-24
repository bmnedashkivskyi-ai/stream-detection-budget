#!/usr/bin/env bash
# D15 dev base: the D10 light carrier (configs/d10_attempt01.json) re-run at the D15 code commit on the
# 45 SportsMOT train sequences, stride 12 (12 phases), twice (A, B) with A == B required (CSV and
# tracker files); <= 4 workers, 1 thread per worker (run_schedules), pinned off CPU 7.
#   results/d15_dev_d10.csv   light stride12, configs/d10_attempt01.json   45 x 12 = 540 rows
# B copy -> runs/d15_dev/check/. Then prints "equal" if its columns schedule, phase, seq, calls, frames,
# HOTA, DetA, AssA, MOTA, IDF1, IDSW equal results/d10_dev_attempt01.csv row for row, else "differ N"
# (N rows; no metric value is printed); either way exit 0 once A == B (the re-run is the base).
# Usage: scripts/d15_base.sh   (needs scripts/d10_caches.sh train)
# D15_RESUME=1 after a crash: every pass that has <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume; a pass without state starts fresh.
set -euo pipefail
cd "$(dirname "$0")/.."
git diff --quiet HEAD -- sdb && [ -z "$(git status --porcelain -- sdb)" ] \
  || { echo "sdb/ dirty; commit first" >&2; exit 5; }
CFG=configs/d10_attempt01.json
PY=".venv/bin/python -X faulthandler"
SEQS=$(ls data/sportsmot/train | LC_ALL=C sort | tr '\n' ' ')
[ "$(echo $SEQS | wc -w)" -eq 45 ] || { echo "need 45 train sequences" >&2; exit 4; }
DETS=runs/dets/sportsmot_train; LIGHT=runs/dets_light/sportsmot_train
test -d "$DETS" || { echo "$DETS missing (scripts/d10_caches.sh train)" >&2; exit 9; }
test -d "$LIGHT" || { echo "$LIGHT missing (scripts/d10_caches.sh train)" >&2; exit 9; }
REF=results/d10_dev_attempt01.csv
OUT=results/d15_dev_d10.csv
C=runs/d15_dev/check; mkdir -p $C
OUTB=$C/d15_dev_d10_B.csv
SHA=$(sha256sum $CFG | cut -d' ' -f1)
echo "config $CFG sha256 $SHA; HEAD $(git rev-parse HEAD)"
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D15_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run() { # $1 runs dir, $2 out csv
  local R; R=$(resume_flag "$1")
  taskset -c 0-6,8-11 $PY -m sdb.run_schedules --data data/sportsmot/train --dets $DETS --seqs $SEQS \
    --tracker light --carrier-config configs/d10_attempt01.json --light-dets $LIGHT --schedules stride12 \
    --runs "$1" --out "$2" --workers 4 $R >> "$1.log" 2>&1 \
    || { tail -20 "$1.log" >&2; exit 1; }
  test "$(($(wc -l < "$2")-1))" -eq 540   # 45 sequences x 12 phases
}
eq_check() { # $1 new csv, $2 reference csv: "equal" or "differ N" on the metric columns (no values)
  $PY -c 'import csv,sys
cols = ["schedule", "phase", "seq", "calls", "frames", "HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"]
r = [[[x[c] for c in cols] for x in csv.DictReader(open(p, newline=""))] for p in sys.argv[1:3]]
n = sum(a != b for a, b in zip(*r)) + abs(len(r[0]) - len(r[1]))
print("equal" if n == 0 else f"differ {n}")' "$1" "$2"
}
run runs/d15_dev/d10_A $OUT
run runs/d15_dev/d10_B $OUTB
$PY -c 'import json,sys; m=[json.load(open(p+".meta.json")) for p in sys.argv[1:4]]; ok=all(x["tracker"]=="light" and x["carrier_config_sha256"]==sys.argv[4] for x in m[:2]) and all(x["dets_sha256"]==m[2]["dets_sha256"] and x["light_dets_sha256"]==m[2]["light_dets_sha256"] for x in m[:2]); sys.exit(0 if ok else 1)' \
  $OUT $OUTB $REF $SHA \
  || { echo "meta mismatch (tracker light, carrier_config_sha256 of $CFG, dets_sha256 / light_dets_sha256 vs $REF)" >&2; exit 6; }
scripts/ab_check.sh $OUT $OUTB runs/d15_dev/d10_A runs/d15_dev/d10_B
sha256sum $OUT $OUTB
echo "d15 dev base vs $REF, metric columns row for row:"
eq_check results/d15_dev_d10.csv results/d10_dev_attempt01.csv
echo "d15 dev base: A == B; git commit $(git rev-parse HEAD)"
