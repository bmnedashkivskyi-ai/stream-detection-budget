#!/usr/bin/env bash
# D23 dev sweep (practice 6): RT-DETR (sdb.detect --model rtdetr_r50vd --deterministic) on DanceTrack train1
# (20 sequences, dev), then LK with detection on every frame at each score threshold 0.3 0.4 0.5 0.6 0.7.
# Refuses to run unless research/LEDGER.md has the heading "Direction-opened · D23:" and sdb/, configs/,
# scripts/ are clean; nothing is read or made before that. One pass at a time, at most 4 workers, off vCPU 7:
#   1. caches A runs/dets_rtdetr/train1, B runs/dets_rtdetr/train1_check; every cache file's npz model is
#      "rtdetr_r50vd" (exit 8); sdb.compare_dets (exit 3 on a mismatch); prints the sha256sum lines "<sha256>  runs/dets_rtdetr/train1/<seq>.npz" of the A files.
#   2. per threshold T: run_schedules --tracker lk --schedules every --det-score T, A then B
#      -> results/d23_dev_every_t<T>.csv (20 rows; B copy in runs/d23_dev/check/), meta check (tracker lk,
#      det_score T, dets_sha256 = the A caches; exit 6), scripts/ab_check.sh (CSV and run dirs; exit 3).
# Prints no metric value, only checksums. The pin is read afterwards with `sdb.gate_stats pin-d23`.
# D23_RESUME=1 after a crash: cache files already present are kept (sdb.detect skips them; compare_dets
#   still runs) and every arm that has <runs>.state/fingerprint.json is resumed with run_schedules --resume;
#   without it the named cache files and run dirs are cleared first.
# D23_SMOKE=1: dancetrack0016 and dancetrack0027, sdb.detect --limit 50, the first 50 frames of each
#   (img1 symlinks, gt.txt rows of frames <= 50, seqLength=50) under runs/scratch/d23_smoke/data/train1,
#   everything under runs/scratch/d23_smoke/ (results files too); 2 rows per CSV. The guard still applies.
set -euo pipefail
cd "$(dirname "$0")/.."
grep -qE "^## .*Direction-opened · D23:" research/LEDGER.md \
  || { echo "research/LEDGER.md has no 'Direction-opened · D23:' heading; refusing" >&2; exit 5; }
git diff --quiet HEAD -- sdb configs scripts && [ -z "$(git status --porcelain -- sdb configs scripts)" ] \
  || { echo "sdb/, configs/ or scripts/ dirty; commit first" >&2; exit 5; }
echo "HEAD $(git rev-parse HEAD)"
PY=".venv/bin/python -X faulthandler"
TS="taskset -c 0-6,8-11"
THRESHOLDS="0.3 0.4 0.5 0.6 0.7"
SRC=data/dancetrack/train1
smoke_data() { # first 50 frames of each $SEQS sequence of $SRC under $DATA (symlinks; gt and seqinfo cut)
  local q f
  rm -rf "${DATA:?}"
  for q in $SEQS; do
    mkdir -p "$DATA/$q/img1" "$DATA/$q/gt"
    for f in $(ls "$SRC/$q/img1" | LC_ALL=C sort | head -n 50); do
      ln -s "$(realpath "$SRC/$q/img1/$f")" "$DATA/$q/img1/$f"
    done
    awk -F, '$1 <= 50' "$SRC/$q/gt/gt.txt" > "$DATA/$q/gt/gt.txt"
    sed 's/^seqLength=.*/seqLength=50/' "$SRC/$q/seqinfo.ini" > "$DATA/$q/seqinfo.ini"
  done
}
if [ "${D23_SMOKE:-}" = 1 ]; then
  SEQS="dancetrack0016 dancetrack0027"; R=runs/scratch/d23_smoke; RES=$R/results; LIM="--limit 50"; ROWS=2
  DETS=$R/dets_rtdetr/train1; DATA=$R/data/train1
  smoke_data
else
  SEQS=$(ls "$SRC" | LC_ALL=C sort | tr '\n' ' '); R=runs/d23_dev; RES=results; LIM=""; ROWS=20
  DETS=runs/dets_rtdetr/train1; DATA=$SRC
  [ "$(echo $SEQS | wc -w)" -eq 20 ] || { echo "need 20 train1 sequences in $SRC" >&2; exit 4; }
fi
echo "d23_dev: sequences=$(echo $SEQS | wc -w) caches $DETS, ${DETS}_check; runs $R; results $RES"
C=$R/check; mkdir -p "$RES" "$C"
build_cache() { # $1 cache dir; RT-DETR on $SEQS of $SRC (D23_RESUME=1 keeps files already there)
  local q
  mkdir -p "$1"
  if [ "${D23_RESUME:-}" != 1 ]; then
    for q in $SEQS; do rm -f "${1:?}/${q:?}.npz"; done   # only the named sequences
  fi
  $TS $PY -m sdb.detect --model rtdetr_r50vd --deterministic --data "$SRC" --seqs $SEQS --out "$1" $LIM \
    >> "$1.log" 2>&1 || { tail -20 "$1.log" >&2; exit 1; }
}
model_check() { # $1... cache dirs: <dir>/<seq>.npz of every $SEQS sequence has npz model "rtdetr_r50vd"
  local d q f=()
  for d in "$@"; do for q in $SEQS; do f+=("$d/$q.npz"); done; done
  $PY -c 'import sys
import numpy as np
bad = []
for p in sys.argv[1:]:
    try:
        with np.load(p, allow_pickle=False) as z:
            ok = "model" in z.files and str(z["model"]) == "rtdetr_r50vd"
    except Exception:
        ok = False
    if not ok:
        bad.append(p)
        print(p + ": npz model is not rtdetr_r50vd", file=sys.stderr)
sys.exit(1 if bad else 0)' "${f[@]}" \
    || { echo "RT-DETR caches $*: a file without model rtdetr_r50vd; refusing" >&2; exit 8; }
}
build_cache "$DETS"
build_cache "${DETS}_check"
model_check "$DETS" "${DETS}_check"
$PY -m sdb.compare_dets "$DETS" "${DETS}_check" --seqs $SEQS \
  || { echo "A != B: RT-DETR caches $DETS vs ${DETS}_check" >&2; exit 3; }
for q in $SEQS; do sha256sum "$DETS/$q.npz"; done
echo "RT-DETR cache train1: A == B within tolerances"
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D23_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run_arm() { # $1 runs dir, $2 out csv, $3 det_score
  local R2
  R2=$(resume_flag "$1")
  $TS $PY -m sdb.run_schedules --data "$DATA" --seqs $SEQS --tracker lk --dets "$DETS" \
    --schedules every --det-score "$3" --runs "$1" --out "$2" --workers 4 $R2 >> "$1.log" 2>&1 \
    || { tail -20 "$1.log" >&2; exit 1; }
  test "$(($(wc -l < "$2")-1))" -eq "$ROWS" || { echo "$2: expected $ROWS rows" >&2; exit 1; }
}
for T in $THRESHOLDS; do
  OUT=$RES/d23_dev_every_t$T.csv; OB=$C/d23_dev_every_t${T}_B.csv
  run_arm "$R/every_t${T}_A" "$OUT" "$T"
  run_arm "$R/every_t${T}_B" "$OB" "$T"
  $PY -c 'import hashlib,json,sys; t=float(sys.argv[1]); d=sys.argv[2]; q=sys.argv[3].split(); want={s: hashlib.sha256(open(f"{d}/{s}.npz","rb").read()).hexdigest() for s in q}; m=[json.load(open(p+".meta.json")) for p in sys.argv[4:]]; sys.exit(0 if all(x["tracker"]=="lk" and x["det_score"]==t and x["dets_sha256"]==want for x in m) else 1)' \
    "$T" "$DETS" "$SEQS" "$OUT" "$OB" \
    || { echo "meta mismatch (tracker lk, det_score $T, dets_sha256 = $DETS) in $OUT / $OB" >&2; exit 6; }
  scripts/ab_check.sh "$OUT" "$OB" "$R/every_t${T}_A" "$R/every_t${T}_B"
done
for T in $THRESHOLDS; do sha256sum "$RES/d23_dev_every_t$T.csv"; done
echo "d23 dev: A == B (caches, five thresholds); git commit $(git rev-parse HEAD)"
