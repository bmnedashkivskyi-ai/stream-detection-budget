#!/usr/bin/env bash
# D16 detector caches for MOT17 train (data/mot17/train from scripts/mot17_prepare.sh), each computed
# twice (A, B) and compared with sdb.compare_dets (box 0.01 px, score 1e-4); non-zero exit on any
# mismatch. A copy of scripts/d10_caches.sh for data/mot17/train.
#   expensive (torchvision Faster R-CNN R50-FPN v2, sdb.detect default): A runs/dets/mot17_train,
#                                                                   B runs/dets/mot17_train_check
#   light (--model mobilenet_v3_large_fpn): A runs/dets_light/mot17_train, B ..._check
# Prints the sha256 of every A cache file as "<sha256>  runs/dets/mot17_train/MOT17-NN.npz" (and
# runs/dets_light/...): the lines scripts/d16_mot17.sh expects in data_manifest/README.md.
# DETERMINISTIC=1 passes --deterministic to sdb.detect (OC-084 fallback after an A != B mismatch).
# Smoke runs only: LIMIT=N (--limit N), SEQS="..." and OUT_ROOT=runs/scratch[/...]; LIMIT or SEQS
#   require OUT_ROOT under runs/scratch, and OUT_ROOT may not be anything else.
# Usage: scripts/d16_caches.sh   (no arguments; the 7 sequences MOT17-02, -04, -05, -09, -10, -11, -13)
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -eq 0 ] || { echo "usage: scripts/d16_caches.sh (no arguments)" >&2; exit 2; }
if [ -n "${OUT_ROOT:-}" ]; then
  [[ "$OUT_ROOT" =~ ^runs/scratch(/|$) ]] && [[ "$OUT_ROOT" != *..* ]] \
    || { echo "OUT_ROOT must be under runs/scratch (smoke runs only)" >&2; exit 5; }
elif [ -n "${LIMIT:-}" ] || [ -n "${SEQS:-}" ]; then
  echo "LIMIT / SEQS are for smoke runs only: set OUT_ROOT=runs/scratch/..." >&2; exit 5
fi
PY=".venv/bin/python -X faulthandler"
DATA=data/mot17/train
[ -d "$DATA" ] || { echo "$DATA missing (scripts/mot17_prepare.sh)" >&2; exit 2; }
ALL="MOT17-02 MOT17-04 MOT17-05 MOT17-09 MOT17-10 MOT17-11 MOT17-13"
[ "$(ls "$DATA" | LC_ALL=C sort | tr '\n' ' ')" = "$ALL " ] \
  || { echo "$DATA must hold exactly $ALL" >&2; exit 4; }
SEQS=${SEQS:-$ALL}
[ -n "${SEQS// /}" ] || { echo "no sequences" >&2; exit 2; }
DET=""; [ "${DETERMINISTIC:-0}" = 1 ] && DET="--deterministic"
LIM=""; [ -n "${LIMIT:-}" ] && LIM="--limit $LIMIT"
ROOT=${OUT_ROOT:-runs}
LM=mobilenet_v3_large_fpn
echo "d16_caches: sequences=$(echo $SEQS | wc -w) LIMIT=${LIMIT:-none} out_root=$ROOT" \
     "(expensive $ROOT/dets/mot17_train, light $ROOT/dets_light/mot17_train)"
build() { # $1 label, $2 cache dir A, $3 extra detect args
  local A=${2:?} B=${2:?}_check
  for D in "$A" "$B"; do
    mkdir -p "$D"
    for Q in $SEQS; do rm -f "${D:?}/${Q:?}.npz"; done  # only the named sequences
    $PY -m sdb.detect --data "$DATA" --seqs $SEQS --out "$D" $3 $DET $LIM > "$D.log" 2>&1
  done
  $PY -m sdb.compare_dets "$A" "$B" --seqs $SEQS
  sha256sum $(for Q in $SEQS; do echo "$A/$Q.npz"; done)
  echo "$1 cache mot17_train: A == B within tolerances"
}
build expensive "$ROOT/dets/mot17_train" ""
build "light $LM" "$ROOT/dets_light/mot17_train" "--model $LM"
