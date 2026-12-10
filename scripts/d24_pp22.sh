#!/usr/bin/env bash
# D24 gate run (G-0053, G-0054, G-0055) on the 40 PersonPath22 videos of data_manifest/d24_pp22_videos.txt:
# light and RT-DETR caches, then LK and the D10 light carrier at PIN 0.6, scored on the annotated key frames.
# Refuses (exit 5) unless, in the committed state (HEAD) only: research/LEDGER.md at HEAD has the headings
# "Gate-committed · G-0053", "· G-0054" and "· G-0055"; PIN (required env var) is 0.6;
# research/gates/G-0053.toml, G-0054.toml, G-0055.toml are tracked and unchanged against HEAD and every
# "--det-score X" in each HEAD version is "--det-score 0.6" (at least one each); the videos list
# data_manifest/d24_pp22_videos.txt is tracked and unchanged against HEAD; and sdb/, configs/, scripts/ are
# clean. Refuses (exit 7) if data_manifest/d24_pp22_light.sha256 or d24_pp22_rtdetr.sha256 exists without
# D24_RESUME=1 (caches and manifests of an earlier pass). Nothing on PersonPath22 is read or made before
# that. Exit 4: the list is not 40 distinct uids, or a uid lacks data/personpath22/<uid>/img1 or the key-frame
# GT data/personpath22_kf/<uid>/gt/gt.txt, or data/personpath22/keyframes.json is missing, or
# `sha256sum -c data_manifest/d24_pp22_gt.sha256` fails (full GT, keyframes.json, key-frame GT; exactly one
# keyframes.json line). Then, one pass at a time, at most 4 workers, off vCPU 7:
#   1. light caches (--model mobilenet_v3_large_fpn) A runs/dets_light/pp22, B runs/dets_light/pp22_check;
#      every file's npz model is mobilenet_v3_large_fpn (exit 8); sdb.compare_dets (exit 3); the sha256sum
#      lines of the A files are printed and written (via a .tmp file and mv) to data_manifest/d24_pp22_light.sha256
#      (40 lines; on a resume an existing file must be equal, else exit 7).
#   2. RT-DETR caches (--model rtdetr_r50vd --deterministic) A runs/dets_rtdetr/pp22, B runs/dets_rtdetr/pp22_check;
#      model rtdetr_r50vd (exit 8); compare_dets (exit 3); data_manifest/d24_pp22_rtdetr.sha256 as in 1.
#   3. all with --dets runs/dets_rtdetr/pp22 --det-score 0.6 --eval-frames data/personpath22/keyframes.json
#      --eval-gt data/personpath22_kf, A then B, scripts/ab_check.sh (exit 3):
#      results/d24_pp22_lk.csv   lk every stride4 stride8 stride12 stride16  40 x 41 = 1640 rows
#      results/d24_pp22_d10.csv  light stride12 (configs/d10_attempt01.json)  40 x 12 = 480 rows
#      (B copies in runs/d24_pp22/check/); meta check (det_score 0.6, dets_sha256 = the RT-DETR manifest,
#      tracker, carrier_config_sha256, light_dets_sha256 = the light manifest, eval_frames_sha256 = sha256 of
#      keyframes.json = its d24_pp22_gt.sha256 line, git_commit = the HEAD printed at the start; exit 6).
# Prints no metric value. D24_RESUME=1 after a crash: cache files already present are kept (sdb.detect skips
#   them; compare_dets still runs) and every arm with <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume; without it the named cache files and run dirs are cleared first.
# D24_SMOKE=1: the same passes on the uids of runs/scratch/pp22_smoke_videos.txt (sdb.personpath prepare
#   --start 60 output: frames runs/scratch/pp22_smoke, key-frame GT runs/scratch/pp22_smoke_kf), every
#   output under runs/scratch/d24_smoke (caches, manifests, runs, results); refused (exit 5) if any of them
#   is in data_manifest/d24_pp22_videos.txt or that list is missing. Row counts scale with the uid count.
set -euo pipefail
cd "$(dirname "$0")/.."
LEDGER=$(git show HEAD:research/LEDGER.md 2>/dev/null) \
  || { echo "research/LEDGER.md is not committed at HEAD; refusing" >&2; exit 5; }
for g in G-0053 G-0054 G-0055; do
  grep -qE "^## .*Gate-committed · $g" <<< "$LEDGER" \
    || { echo "research/LEDGER.md at HEAD has no 'Gate-committed · $g' heading (commit it first); refusing" >&2; exit 5; }
done
[ "${PIN:-}" = 0.6 ] \
  || { echo "PIN must be 0.6, the RT-DETR threshold pinned in D23 (got '${PIN:-}'); refusing" >&2; exit 5; }
GATES="research/gates/G-0053.toml research/gates/G-0054.toml research/gates/G-0055.toml"
git ls-files --error-unmatch -- $GATES > /dev/null 2>&1 && git diff --quiet HEAD -- $GATES \
  || { echo "$GATES must be tracked and unchanged against HEAD (commit them first); refusing" >&2; exit 5; }
for g in G-0053 G-0054 G-0055; do
  f=research/gates/$g.toml
  GT=$(git show "HEAD:$f" 2>/dev/null) || { echo "$f is not in HEAD; refusing" >&2; exit 5; }
  grep -qF -- "--det-score $PIN" <<< "$GT" \
    || { echo "$f at HEAD does not contain '--det-score $PIN'; refusing" >&2; exit 5; }
  [ "$(grep -oE -- '--det-score [0-9]+(\.[0-9]+)?' <<< "$GT" | sort -u)" = "--det-score $PIN" ] \
    || { echo "$f at HEAD names a --det-score other than $PIN; refusing" >&2; exit 5; }
done
SAMPLE=data_manifest/d24_pp22_videos.txt
git ls-files --error-unmatch -- $SAMPLE > /dev/null 2>&1 && git diff --quiet HEAD -- $SAMPLE \
  || { echo "$SAMPLE must be tracked and unchanged against HEAD (commit it first); refusing" >&2; exit 5; }
git diff --quiet HEAD -- sdb configs scripts && [ -z "$(git status --porcelain -- sdb configs scripts)" ] \
  || { echo "sdb/, configs/ or scripts/ dirty; commit first" >&2; exit 5; }
if [ "${D24_SMOKE:-}" = 1 ]; then
  VIDEOS=runs/scratch/pp22_smoke_videos.txt
  DATA=runs/scratch/pp22_smoke; KFGT=runs/scratch/pp22_smoke_kf
  R=runs/scratch/d24_smoke; RES=$R/results; MDIR=$R
  DETS=$R/dets_rtdetr/pp22; LDETS=$R/dets_light/pp22
else
  VIDEOS=$SAMPLE
  DATA=data/personpath22; KFGT=data/personpath22_kf
  R=runs/d24_pp22; RES=results; MDIR=data_manifest
  DETS=runs/dets_rtdetr/pp22; LDETS=runs/dets_light/pp22
fi
KF=$DATA/keyframes.json
MAN=$MDIR/d24_pp22_rtdetr.sha256; LMAN=$MDIR/d24_pp22_light.sha256
for m in "$LMAN" "$MAN"; do
  if [ -f "$m" ] && [ "${D24_RESUME:-}" != 1 ]; then
    echo "$m exists: the caches and manifest of an earlier pass exist; use D24_RESUME=1 to resume" \
      "(or remove $m deliberately); refusing" >&2
    exit 7
  fi
done
[ -f "$VIDEOS" ] || { echo "$VIDEOS missing" >&2; exit 4; }
SEQS=$(grep -v '^[[:space:]]*$' "$VIDEOS" | LC_ALL=C sort | tr '\n' ' ')
N=$(echo $SEQS | wc -w)
[ "$N" -eq "$(echo $SEQS | tr ' ' '\n' | sort -u | wc -l)" ] || { echo "$VIDEOS: repeated uid" >&2; exit 4; }
for q in $SEQS; do
  [[ "$q" =~ ^[A-Za-z0-9_]+$ ]] || { echo "$VIDEOS: bad uid '$q'" >&2; exit 4; }
done
if [ "${D24_SMOKE:-}" = 1 ]; then
  [ "$N" -ge 1 ] || { echo "$VIDEOS: no uid" >&2; exit 4; }
  for q in $SEQS; do
    if grep -qxF -- "$q" "$SAMPLE"; then
      echo "smoke uid $q is one of the 40 in $SAMPLE; refusing" >&2; exit 5
    fi
  done
else
  [ "$N" -eq 40 ] || { echo "$VIDEOS: $N uids, need 40" >&2; exit 4; }
fi
for q in $SEQS; do
  [ -d "$DATA/$q/img1" ] || { echo "$DATA/$q/img1 missing" >&2; exit 4; }
  [ -f "$KFGT/$q/gt/gt.txt" ] || { echo "$KFGT/$q/gt/gt.txt missing" >&2; exit 4; }
done
[ -f "$KF" ] || { echo "$KF missing" >&2; exit 4; }
if [ "${D24_SMOKE:-}" = 1 ]; then
  KFWANT=$(sha256sum "$KF" | cut -c1-64)
else
  GTMAN=data_manifest/d24_pp22_gt.sha256   # Task 3: full GT, keyframes.json and key-frame GT as prepared
  [ -f "$GTMAN" ] || { echo "$GTMAN missing" >&2; exit 4; }
  git ls-files --error-unmatch -- "$GTMAN" > /dev/null 2>&1 && git diff --quiet HEAD -- "$GTMAN" \
    || { echo "$GTMAN must be tracked and unchanged against HEAD; refusing" >&2; exit 5; }
  sha256sum -c --quiet "$GTMAN" >&2 \
    || { echo "GT / key-frame files differ from $GTMAN; refusing" >&2; exit 4; }
  [ "$(grep -cE "^[0-9a-f]{64}  $KF\$" "$GTMAN" || true)" -eq 1 ] \
    || { echo "$GTMAN: need exactly one '<sha256>  $KF' line" >&2; exit 4; }
  KFWANT=$(grep -E "^[0-9a-f]{64}  $KF\$" "$GTMAN" | cut -c1-64)
fi
HEAD0=$(git rev-parse HEAD)
echo "HEAD $HEAD0 PIN $PIN uids $N"
PY=".venv/bin/python -X faulthandler"
TS="taskset -c 0-6,8-11"
LM=mobilenet_v3_large_fpn
build_cache() { # $1 cache dir, $2... sdb.detect model arguments (D24_RESUME=1 keeps files already there)
  local d=$1 q
  shift
  mkdir -p "$d"
  if [ "${D24_RESUME:-}" != 1 ]; then
    for q in $SEQS; do rm -f "${d:?}/${q:?}.npz"; done   # only the named uids
  fi
  $TS $PY -m sdb.detect "$@" --data "$DATA" --seqs $SEQS --out "$d" >> "$d.log" 2>&1 \
    || { tail -20 "$d.log" >&2; exit 1; }
}
model_check() { # $1 model, $2... cache dirs: <dir>/<uid>.npz of every uid has npz model $1
  local want=$1 d q f=()
  shift
  for d in "$@"; do for q in $SEQS; do f+=("$d/$q.npz"); done; done
  $PY -c 'import sys
import numpy as np
want, bad = sys.argv[1], []
for p in sys.argv[2:]:
    try:
        with np.load(p, allow_pickle=False) as z:
            ok = "model" in z.files and str(z["model"]) == want
    except Exception:
        ok = False
    if not ok:
        bad.append(p)
        print(p + ": npz model is not " + want, file=sys.stderr)
sys.exit(1 if bad else 0)' "$want" "${f[@]}" \
    || { echo "caches $*: a file without model $want; refusing" >&2; exit 8; }
}
compare() { # $1 A dir, $2 B dir
  $PY -m sdb.compare_dets "$1" "$2" --seqs $SEQS || { echo "A != B: caches $1 vs $2" >&2; exit 3; }
}
write_manifest() { # $1 manifest, $2 A cache dir: its sha256sum lines, printed, then .tmp + mv
  local man=$1 d=$2 new q
  new=$(for q in $SEQS; do sha256sum "$d/$q.npz"; done)
  echo "$new"
  [ "$(echo "$new" | wc -l)" -eq "$N" ] || { echo "expected $N sha256 lines" >&2; exit 7; }
  if [ -f "$man" ]; then
    [ "$new" = "$(cat "$man")" ] || { echo "$man exists and differs from the caches; refusing" >&2; exit 7; }
  else
    printf '%s\n' "$new" > "$man.tmp"
    mv "$man.tmp" "$man"
  fi
  echo "cache $d: A == B within tolerances; sha256 in $man"
}
build_cache "$LDETS" --model $LM
build_cache "${LDETS}_check" --model $LM
model_check $LM "$LDETS" "${LDETS}_check"
compare "$LDETS" "${LDETS}_check"
write_manifest "$LMAN" "$LDETS"
build_cache "$DETS" --model rtdetr_r50vd --deterministic
build_cache "${DETS}_check" --model rtdetr_r50vd --deterministic
model_check rtdetr_r50vd "$DETS" "${DETS}_check"
compare "$DETS" "${DETS}_check"
write_manifest "$MAN" "$DETS"
C=$R/check; mkdir -p "$C" "$RES"
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D24_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run_arm() { # $1 runs dir, $2 out csv, $3 expected rows, $4... tracker and schedule arguments
  local runs=$1 out=$2 rows=$3 X
  shift 3
  X=$(resume_flag "$runs")
  $TS $PY -m sdb.run_schedules --data "$DATA" --seqs $SEQS --dets "$DETS" --det-score "$PIN" \
    --eval-frames "$KF" --eval-gt "$KFGT" "$@" --runs "$runs" --out "$out" --workers 4 $X >> "$runs.log" 2>&1 \
    || { tail -20 "$runs.log" >&2; exit 1; }
  test "$(($(wc -l < "$out")-1))" -eq "$rows" \
    || { echo "$out: expected $rows rows ($N uids x phases)" >&2; exit 1; }
}
LK=$RES/d24_pp22_lk.csv; D10=$RES/d24_pp22_d10.csv
D10ARGS="--tracker light --light-dets $LDETS --carrier-config configs/d10_attempt01.json --schedules stride12"
run_arm $R/lk_A $LK $((N * 41)) --tracker lk --schedules every stride4 stride8 stride12 stride16
run_arm $R/lk_B $C/d24_pp22_lk_B.csv $((N * 41)) --tracker lk --schedules every stride4 stride8 stride12 stride16
scripts/ab_check.sh $LK $C/d24_pp22_lk_B.csv $R/lk_A $R/lk_B
run_arm $R/d10_A $D10 $((N * 12)) $D10ARGS
run_arm $R/d10_B $C/d24_pp22_d10_B.csv $((N * 12)) $D10ARGS
scripts/ab_check.sh $D10 $C/d24_pp22_d10_B.csv $R/d10_A $R/d10_B
CFGSHA=$(sha256sum configs/d10_attempt01.json | cut -d' ' -f1)
KFSHA=$(sha256sum "$KF" | cut -d' ' -f1)
$PY -c 'import json,sys
pin, n = float(sys.argv[1]), int(sys.argv[2])
def man(p): return {l.split()[1].rsplit("/", 1)[1][:-4]: l.split()[0] for l in open(p) if l.strip()}
rt, light, cfg, kf, kfwant, head = man(sys.argv[3]), man(sys.argv[4]), *sys.argv[5:9]
m = [json.load(open(p + ".meta.json")) for p in sys.argv[9:13]]
ok = (len(rt) == n and len(light) == n and kf == kfwant and len(head) == 40
      and all(x["det_score"] == pin and x["dets_sha256"] == rt and x.get("eval_frames_sha256") == kf
              and x.get("git_commit") == head for x in m)
      and all(x["tracker"] == "lk" for x in m[:2])
      and all(x["tracker"] == "light" and x["carrier_config_sha256"] == cfg and x["light_dets_sha256"] == light
              for x in m[2:]))
sys.exit(0 if ok else 1)' "$PIN" "$N" "$MAN" "$LMAN" "$CFGSHA" "$KFSHA" "$KFWANT" "$HEAD0" $LK $C/d24_pp22_lk_B.csv $D10 $C/d24_pp22_d10_B.csv \
  || { echo "meta mismatch (det_score $PIN, dets_sha256 = $MAN, tracker, carrier_config_sha256," \
         "light_dets_sha256 = $LMAN, eval_frames_sha256 = sha256 of $KF = its manifest line," \
         "git_commit = $HEAD0)" >&2; exit 6; }
sha256sum $LK $D10 $C/d24_pp22_lk_B.csv $C/d24_pp22_d10_B.csv
echo "d24 pp22: A == B (both arms, PIN $PIN, $N uids); git commit $HEAD0"
