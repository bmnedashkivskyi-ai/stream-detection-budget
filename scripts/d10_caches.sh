#!/usr/bin/env bash
# D10 detector caches for one SportsMOT split, each computed twice (A, B) and compared with
# sdb.compare_dets (box 0.01 px, score 1e-4); non-zero exit on any mismatch.
#   expensive (torchvision Faster R-CNN R50-FPN v2, sdb.detect default): A runs/dets/sportsmot_SPLIT,
#                                                                   B runs/dets/sportsmot_SPLIT_check
#   light (--model mobilenet_v3_large_fpn): A runs/dets_light/sportsmot_SPLIT, B ..._check
# DETERMINISTIC=1 passes --deterministic to sdb.detect (OC-084 fallback after an A != B mismatch).
# LIMIT=N passes --limit N (smoke runs; use with OUT_ROOT=runs/scratch and SEQS="...").
# Usage: scripts/d10_caches.sh SPLIT     (SPLIT = train or val; frames data/sportsmot/SPLIT/<seq>/img1)
#   The sequence list is `ls data/sportsmot/SPLIT` sorted, unless SEQS is set.
#   val: run only after the pin Ruling naming G-0018 and G-0019 (OC-091).
set -euo pipefail
cd "$(dirname "$0")/.."
SPLIT=${1:?usage: scripts/d10_caches.sh SPLIT (train|val)}
case "$SPLIT" in train|val) ;; *) echo "SPLIT must be train or val" >&2; exit 2;; esac
if [ "$SPLIT" = val ]; then  # val is untouched before the pin Ruling (OC-091)
  grep -qE '^## .*pinned for G-0018' research/LEDGER.md \
    || { echo "no pin Ruling ('## ... pinned for G-0018') in research/LEDGER.md; refusing to touch val" >&2; exit 5; }
  [ -z "${LIMIT:-}" ] || { echo "LIMIT is not allowed for val" >&2; exit 5; }
  [ -z "${SEQS:-}" ] || { echo "SEQS override is not allowed for val" >&2; exit 5; }
  [ -z "${OUT_ROOT:-}" ] || [ "$OUT_ROOT" = runs ] || { echo "OUT_ROOT override is not allowed for val" >&2; exit 5; }
fi
PY=".venv/bin/python -X faulthandler"
DATA=data/sportsmot/$SPLIT
[ -d "$DATA" ] || { echo "$DATA missing" >&2; exit 2; }
SEQS=${SEQS:-$(ls "$DATA" | LC_ALL=C sort | tr '\n' ' ')}
[ -n "${SEQS// /}" ] || { echo "no sequences in $DATA" >&2; exit 2; }
DET=""; [ "${DETERMINISTIC:-0}" = 1 ] && DET="--deterministic"
LIM=""; [ -n "${LIMIT:-}" ] && LIM="--limit $LIMIT"
ROOT=${OUT_ROOT:-runs}
LM=mobilenet_v3_large_fpn
echo "d10_caches: split=$SPLIT sequences=$(echo $SEQS | wc -w) LIMIT=${LIMIT:-none} out_root=$ROOT" \
     "(expensive $ROOT/dets/sportsmot_$SPLIT, light $ROOT/dets_light/sportsmot_$SPLIT)"
build() { # $1 label, $2 cache dir A, $3 extra detect args
  local A=${2:?} B=${2:?}_check
  for D in "$A" "$B"; do
    mkdir -p "$D"
    for Q in $SEQS; do rm -f "${D:?}/${Q:?}.npz"; done  # only the named sequences
    $PY -m sdb.detect --data "$DATA" --seqs $SEQS --out "$D" $3 $DET $LIM > "$D.log" 2>&1
  done
  $PY -m sdb.compare_dets "$A" "$B" --seqs $SEQS
  (cd "$A" && sha256sum $(for Q in $SEQS; do echo "$Q.npz"; done))
  echo "$1 cache $SPLIT: A == B within tolerances"
}
build expensive "$ROOT/dets/sportsmot_$SPLIT" ""
build "light $LM" "$ROOT/dets_light/sportsmot_$SPLIT" "--model $LM"
