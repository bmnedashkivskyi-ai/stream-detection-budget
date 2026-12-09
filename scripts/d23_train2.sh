#!/usr/bin/env bash
# D23 gate run (G-0050, G-0051, G-0052) on DanceTrack train2 (20 sequences): RT-DETR caches, then LK and the
# D10 light carrier at the pinned score threshold PIN.
# Refuses (exit 5) unless, in the committed state (HEAD) only: research/LEDGER.md at HEAD has the headings
# "Gate-committed · G-0050", "· G-0051" and "· G-0052"; PIN (required env var) is one of 0.3 0.4 0.5 0.6 0.7;
# research/gates/G-0050.toml, G-0051.toml, G-0052.toml are tracked and unchanged against HEAD and every
# "--det-score X" in each HEAD version is "--det-score $PIN" (at least one each); and sdb/, configs/,
# scripts/ are clean. Refuses (exit 7) if data_manifest/d23_train2_rtdetr.sha256 exists without D23_RESUME=1
# (caches and manifest of an earlier pass). Nothing on train2 is read or made before that. Then, one pass
# at a time, at most 4 workers, off vCPU 7:
#   1. runs/dets_light/train2/*.npz checked against data_manifest/README.md (one "<sha256>  <path>" line each).
#   2. RT-DETR caches (--deterministic) A runs/dets_rtdetr/train2, B runs/dets_rtdetr/train2_check; every
#      cache file's npz model is "rtdetr_r50vd" (exit 8); sdb.compare_dets (exit 3); the sha256sum lines of
#      the A files are printed and written (via a .tmp file and mv) to data_manifest/d23_train2_rtdetr.sha256
#      (20 lines; on a resume an existing file must be equal, else exit 7), the manifest G-0050..G-0052
#      check the run metas against.
#   3. all with --dets runs/dets_rtdetr/train2 --det-score $PIN, A then B, scripts/ab_check.sh (exit 3):
#      results/d23_train2_lk.csv   lk every stride4 stride8 stride12 stride16  20 x 41 = 820 rows
#      results/d23_train2_d10.csv  light stride12 (configs/d10_attempt01.json) 20 x 12 = 240 rows
#      (B copies in runs/d23_train2/check/); meta check (det_score PIN, dets_sha256 = the manifest,
#      tracker, carrier_config_sha256, light_dets_sha256 A == B; exit 6).
# Prints no metric value. D23_RESUME=1 after a crash: cache files already present are kept (sdb.detect skips
#   them; compare_dets still runs) and every arm with <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume; without it the named cache files and run dirs are cleared first.
set -euo pipefail
cd "$(dirname "$0")/.."
LEDGER=$(git show HEAD:research/LEDGER.md 2>/dev/null) \
  || { echo "research/LEDGER.md is not committed at HEAD; refusing" >&2; exit 5; }
for g in G-0050 G-0051 G-0052; do
  grep -qE "^## .*Gate-committed · $g" <<< "$LEDGER" \
    || { echo "research/LEDGER.md at HEAD has no 'Gate-committed · $g' heading (commit it first); refusing" >&2; exit 5; }
done
case "${PIN:-}" in
  0.3|0.4|0.5|0.6|0.7) ;;
  *) echo "PIN must be the pinned threshold, one of 0.3 0.4 0.5 0.6 0.7 (got '${PIN:-}'); refusing" >&2; exit 5 ;;
esac
GATES="research/gates/G-0050.toml research/gates/G-0051.toml research/gates/G-0052.toml"
git ls-files --error-unmatch -- $GATES > /dev/null 2>&1 && git diff --quiet HEAD -- $GATES \
  || { echo "$GATES must be tracked and unchanged against HEAD (commit them first); refusing" >&2; exit 5; }
for g in G-0050 G-0051 G-0052; do
  f=research/gates/$g.toml
  GT=$(git show "HEAD:$f" 2>/dev/null) || { echo "$f is not in HEAD; refusing" >&2; exit 5; }
  grep -qF -- "--det-score $PIN" <<< "$GT" \
    || { echo "$f at HEAD does not contain '--det-score $PIN'; refusing" >&2; exit 5; }
  [ "$(grep -oE -- '--det-score [0-9]+(\.[0-9]+)?' <<< "$GT" | sort -u)" = "--det-score $PIN" ] \
    || { echo "$f at HEAD names a --det-score other than $PIN; refusing" >&2; exit 5; }
done
git diff --quiet HEAD -- sdb configs scripts && [ -z "$(git status --porcelain -- sdb configs scripts)" ] \
  || { echo "sdb/, configs/ or scripts/ dirty; commit first" >&2; exit 5; }
MAN=data_manifest/d23_train2_rtdetr.sha256
if [ -f "$MAN" ] && [ "${D23_RESUME:-}" != 1 ]; then
  echo "$MAN exists: the RT-DETR caches and manifest of an earlier pass exist; use D23_RESUME=1 to resume" \
    "(or remove $MAN deliberately); refusing" >&2
  exit 7
fi
echo "HEAD $(git rev-parse HEAD) PIN $PIN"
PY=".venv/bin/python -X faulthandler"
TS="taskset -c 0-6,8-11"
SEQS=$(ls data/dancetrack/train2 | LC_ALL=C sort | tr '\n' ' ')
[ "$(echo $SEQS | wc -w)" -eq 20 ] || { echo "need 20 train2 sequences in data/dancetrack/train2" >&2; exit 4; }
manifest_check() { # $1 manifest, $2... cache dirs: each <dir>/<seq>.npz has exactly one matching line
  local man=$1 d q n want got
  shift
  for d in "$@"; do
    for q in $SEQS; do
      test -f "$d/$q.npz" || { echo "$d/$q.npz missing" >&2; return 7; }
      n=$(grep -cE "^[0-9a-f]{64}  $d/$q\.npz\$" "$man" || true)
      [ "$n" -eq 1 ] || { echo "$man: $n lines '<sha256>  $d/$q.npz', exactly one required" >&2; return 7; }
      want=$(grep -E "^[0-9a-f]{64}  $d/$q\.npz\$" "$man" | cut -c1-64)
      got=$(sha256sum "$d/$q.npz" | cut -c1-64)
      [ "$want" = "$got" ] || { echo "$d/$q.npz sha256 $got != $want in $man (before any run)" >&2; return 7; }
    done
  done
}
manifest_check data_manifest/README.md runs/dets_light/train2 || exit $?
echo "light cache runs/dets_light/train2: sha256 = data_manifest/README.md"
DETS=runs/dets_rtdetr/train2
build_cache() { # $1 cache dir; RT-DETR on the 20 train2 sequences (D23_RESUME=1 keeps files already there)
  local q
  mkdir -p "$1"
  if [ "${D23_RESUME:-}" != 1 ]; then
    for q in $SEQS; do rm -f "${1:?}/${q:?}.npz"; done   # only the named sequences
  fi
  $TS $PY -m sdb.detect --model rtdetr_r50vd --deterministic --data data/dancetrack/train2 --seqs $SEQS \
    --out "$1" >> "$1.log" 2>&1 || { tail -20 "$1.log" >&2; exit 1; }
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
NEW=$(for q in $SEQS; do sha256sum "$DETS/$q.npz"; done)
echo "$NEW"
[ "$(echo "$NEW" | wc -l)" -eq 20 ] || { echo "expected 20 sha256 lines" >&2; exit 7; }
if [ -f "$MAN" ]; then
  [ "$NEW" = "$(cat "$MAN")" ] || { echo "$MAN exists and differs from the caches; refusing" >&2; exit 7; }
else
  printf '%s\n' "$NEW" > "$MAN.tmp"
  mv "$MAN.tmp" "$MAN"
fi
echo "RT-DETR cache train2: A == B within tolerances; sha256 in $MAN"
C=runs/d23_train2/check; mkdir -p "$C"
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D23_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run_arm() { # $1 runs dir, $2 out csv, $3 expected rows, $4... tracker and schedule arguments
  local runs=$1 out=$2 rows=$3 R
  shift 3
  R=$(resume_flag "$runs")
  $TS $PY -m sdb.run_schedules --data data/dancetrack/train2 --seqs $SEQS --dets "$DETS" --det-score "$PIN" \
    "$@" --runs "$runs" --out "$out" --workers 4 $R >> "$runs.log" 2>&1 \
    || { tail -20 "$runs.log" >&2; exit 1; }
  test "$(($(wc -l < "$out")-1))" -eq "$rows" \
    || { echo "$out: expected $rows rows (20 sequences x phases)" >&2; exit 1; }
}
LK=results/d23_train2_lk.csv; D10=results/d23_train2_d10.csv
run_arm runs/d23_train2/lk_A $LK 820 --tracker lk --schedules every stride4 stride8 stride12 stride16
run_arm runs/d23_train2/lk_B $C/d23_train2_lk_B.csv 820 --tracker lk --schedules every stride4 stride8 stride12 stride16
scripts/ab_check.sh $LK $C/d23_train2_lk_B.csv runs/d23_train2/lk_A runs/d23_train2/lk_B
run_arm runs/d23_train2/d10_A $D10 240 --tracker light --light-dets runs/dets_light/train2 --carrier-config configs/d10_attempt01.json --schedules stride12
run_arm runs/d23_train2/d10_B $C/d23_train2_d10_B.csv 240 --tracker light --light-dets runs/dets_light/train2 --carrier-config configs/d10_attempt01.json --schedules stride12
scripts/ab_check.sh $D10 $C/d23_train2_d10_B.csv runs/d23_train2/d10_A runs/d23_train2/d10_B
CFGSHA=$(sha256sum configs/d10_attempt01.json | cut -d' ' -f1)
$PY -c 'import json,sys; pin=float(sys.argv[1]); man={l.split()[1].rsplit("/",1)[1][:-4]: l.split()[0] for l in open(sys.argv[2]) if l.strip()}; m=[json.load(open(p+".meta.json")) for p in sys.argv[4:8]]; ok=len(man)==20 and all(x["det_score"]==pin and x["dets_sha256"]==man for x in m) and all(x["tracker"]=="lk" for x in m[:2]) and all(x["tracker"]=="light" and x["carrier_config_sha256"]==sys.argv[3] for x in m[2:]) and m[2]["light_dets_sha256"]==m[3]["light_dets_sha256"]; sys.exit(0 if ok else 1)' \
  "$PIN" "$MAN" "$CFGSHA" $LK $C/d23_train2_lk_B.csv $D10 $C/d23_train2_d10_B.csv \
  || { echo "meta mismatch (det_score $PIN, dets_sha256 = $MAN, tracker, carrier_config_sha256, light_dets_sha256 A/B)" >&2; exit 6; }
sha256sum $LK $D10 $C/d23_train2_lk_B.csv $C/d23_train2_d10_B.csv
echo "d23 train2: A == B (both arms, PIN $PIN); git commit $(git rev-parse HEAD)"
