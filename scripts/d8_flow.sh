#!/usr/bin/env bash
# D8 RAFT-small flow cache, computed twice (A, B) and compared (max |A-B| <= 0.01 px per sequence).
# Usage: [FLOW_SCALE=0.5] [FLOW_UPDATES=12] scripts/d8_flow.sh SPLIT SEQ...
#   SPLIT = train1 or val (frames data/dancetrack/<SPLIT>/<SEQ>/img1).
#   Scale and updates come from the environment (defaults 0.5 and 12 = configs/d8_attempt01.json),
#   not from a config file: the cache directory name s<scale>_u<updates> is what runs select by.
# A -> runs/flow/<SPLIT>/s<scale>_u<updates>/, B -> runs/flow_check/<SPLIT>/s<scale>_u<updates>/.
# Exits non-zero on any mismatch (sdb.flow compare).
set -euo pipefail
cd "$(dirname "$0")/.."
SPLIT=$1; shift
[ $# -ge 1 ] || { echo "usage: scripts/d8_flow.sh SPLIT SEQ..." >&2; exit 2; }
PY=".venv/bin/python -X faulthandler"
S=${FLOW_SCALE:-0.5}; U=${FLOW_UPDATES:-12}
NAME=$($PY -c 'import sys; from sdb.flow import cache_dir_name; print(cache_dir_name(float(sys.argv[1]), int(sys.argv[2])))' "$S" "$U")
A=runs/flow/$SPLIT/$NAME; B=runs/flow_check/$SPLIT/$NAME
mkdir -p runs/flow/$SPLIT runs/flow_check/$SPLIT
for D in "$A" "$B"; do
  mkdir -p "$D"
  for Q in "$@"; do rm -f "$D/$Q.npy" "$D/$Q.timing.json"; done  # only the named sequences
  $PY -m sdb.flow compute --data data/dancetrack/$SPLIT --seqs "$@" --out "$D" --scale "$S" --updates "$U" \
 > "$D.log" 2>&1
done
$PY -m sdb.flow compare "$A" "$B" --seqs "$@"
(cd "$A" && sha256sum $(for Q in "$@"; do echo "$Q.npy"; done))
echo "flow cache $SPLIT $NAME: A == B within 0.01 px"
