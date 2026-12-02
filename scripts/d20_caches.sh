#!/usr/bin/env bash
# D20 detector caches for DanceTrack train2 (20 sequences, gate data), each computed twice (A, B) and compared
# with sdb.compare_dets (box 0.01 px, score 1e-4); non-zero exit on any mismatch.
#   expensive (sdb.detect default model): A runs/dets/train2, B runs/dets/train2_check
#   light (--model mobilenet_v3_large_fpn): A runs/dets_light/train2, B runs/dets_light/train2_check
# Refuses (exit 5) unless research/LEDGER.md has the headings "Gate-committed · G-0047" and
# "Gate-committed · G-0048". Prints `sha256sum` lines "<sha256>  runs/dets/train2/<seq>.npz" and
# "<sha256>  runs/dets_light/train2/<seq>.npz" for every A file (for data_manifest/README.md).
# DETERMINISTIC=1 passes --deterministic to sdb.detect.
# Smoke only: LIMIT=N (--limit N) with OUT_ROOT=runs/scratch, and then SEQS="..." may override the sequence
# list; SEQS without LIMIT and OUT_ROOT=runs/scratch is refused, and the full run needs all 20 sequences.
set -euo pipefail
cd "$(dirname "$0")/.."
for g in G-0047 G-0048; do
  grep -qE "^## .*Gate-committed · $g" research/LEDGER.md \
    || { echo "research/LEDGER.md has no 'Gate-committed · $g' heading; refusing" >&2; exit 5; }
done
SMOKE=0
if [ -n "${LIMIT:-}" ] || { [ -n "${OUT_ROOT:-}" ] && [ "$OUT_ROOT" != runs ]; }; then
  if [ -n "${LIMIT:-}" ] && [ "${OUT_ROOT:-}" = runs/scratch ]; then
    SMOKE=1
  else
    echo "LIMIT and an OUT_ROOT other than runs are allowed only together as a smoke (LIMIT with OUT_ROOT=runs/scratch); refusing" >&2
    exit 5
  fi
fi
[ -z "${SEQS:-}" ] || [ "$SMOKE" = 1 ] \
  || { echo "SEQS override is allowed only in smoke mode (LIMIT with OUT_ROOT=runs/scratch); refusing" >&2; exit 5; }
PY=".venv/bin/python -X faulthandler"
DATA=data/dancetrack/train2
[ -d "$DATA" ] || { echo "$DATA missing" >&2; exit 2; }
SEQS=${SEQS:-$(ls "$DATA" | LC_ALL=C sort | tr '\n' ' ')}
if [ "$SMOKE" = 0 ]; then
  [ "$(echo $SEQS | wc -w)" -eq 20 ] || { echo "need 20 train2 sequences in $DATA" >&2; exit 4; }
else
  [ -n "${SEQS// /}" ] || { echo "no sequences in $DATA" >&2; exit 2; }
fi
DET=""; [ "${DETERMINISTIC:-0}" = 1 ] && DET="--deterministic"
LIM=""; [ -n "${LIMIT:-}" ] && LIM="--limit $LIMIT"
ROOT=${OUT_ROOT:-runs}
LM=mobilenet_v3_large_fpn
echo "d20_caches: sequences=$(echo $SEQS | wc -w) LIMIT=${LIMIT:-none} out_root=$ROOT" \
     "(expensive $ROOT/dets/train2, light $ROOT/dets_light/train2)"
build() { # $1 label, $2 cache dir A, $3 extra detect args
  local A=${2:?} B=${2:?}_check D Q
  for D in "$A" "$B"; do
    mkdir -p "$D"
    for Q in $SEQS; do rm -f "${D:?}/${Q:?}.npz"; done  # only the named sequences
    $PY -m sdb.detect --data "$DATA" --seqs $SEQS --out "$D" $3 $DET $LIM > "$D.log" 2>&1
  done
  $PY -m sdb.compare_dets "$A" "$B" --seqs $SEQS
  for Q in $SEQS; do sha256sum "$A/$Q.npz"; done
  echo "$1 cache train2: A == B within tolerances"
}
build expensive "$ROOT/dets/train2" ""
build "light $LM" "$ROOT/dets_light/train2" "--model $LM"
