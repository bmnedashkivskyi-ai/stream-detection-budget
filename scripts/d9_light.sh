#!/usr/bin/env bash
# D9 light-detector cache (MobileNetV3-Large-FPN, COCO_V1), computed twice (A, B) and compared
# with sdb.compare_dets (box 0.01 px, score 1e-4). Exits non-zero on any mismatch.
# DETERMINISTIC=1 passes --deterministic to sdb.detect (OC-084 fallback after an A != B mismatch).
# Usage: [LIGHT_MODEL=mobilenet_v3_large_fpn] scripts/d9_light.sh SPLIT SEQ...
#   SPLIT = train1 or val (frames data/dancetrack/<SPLIT>/<SEQ>/img1).
# A -> runs/dets_light/<SPLIT>/, B -> runs/dets_light/<SPLIT>_check/.
set -euo pipefail
cd "$(dirname "$0")/.."
SPLIT=$1; shift
[ $# -ge 1 ] || { echo "usage: scripts/d9_light.sh SPLIT SEQ..." >&2; exit 2; }
PY=".venv/bin/python -X faulthandler"
M=${LIGHT_MODEL:-mobilenet_v3_large_fpn}
DET=""; [ "${DETERMINISTIC:-0}" = 1 ] && DET="--deterministic"
A=runs/dets_light/$SPLIT; B=runs/dets_light/${SPLIT}_check
for D in "$A" "$B"; do
  mkdir -p "$D"
  for Q in "$@"; do rm -f "$D/$Q.npz"; done  # only the named sequences
  $PY -m sdb.detect --data data/dancetrack/$SPLIT --seqs "$@" --out "$D" --model "$M" $DET > "$D.log" 2>&1
done
$PY -m sdb.compare_dets "$A" "$B" --seqs "$@"
(cd "$A" && sha256sum $(for Q in "$@"; do echo "$Q.npz"; done))
echo "light cache $SPLIT $M: A == B within tolerances"
