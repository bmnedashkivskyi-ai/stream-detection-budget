#!/usr/bin/env bash
# D27 gate run (G-0062, G-0063, G-0064) on the 40 Caltech videos of data_manifest/d27_caltech_videos.txt
# (sdb.caltech prepare): light and RT-DETR caches, then LK and the D10 light carrier at PIN 0.6, scored on every
# frame (keyframes.json = frames 1..900 of each seq, OC-199).
# Refuses (exit 5) unless, in the committed state (HEAD) only: research/LEDGER.md at HEAD has the headings
# "Gate-committed · G-0062", "· G-0063" and "· G-0064"; PIN (required env var) is 0.6;
# research/gates/G-0062.toml, G-0063.toml, G-0064.toml are tracked and unchanged against HEAD and every
# "--det-score X" in each HEAD version is "--det-score 0.6" (at least one each); the videos list
# data_manifest/d27_caltech_videos.txt is tracked and unchanged against HEAD; and sdb/, configs/, scripts/ are
# clean. Refuses (exit 7) if data_manifest/d27_caltech_light.sha256 or d27_caltech_rtdetr.sha256 exists without
# D27_RESUME=1 (caches and manifests of an earlier pass). Nothing on Caltech is read or made before that.
# Exit 4: the list is not 40 distinct c<NN>_V<NNN> names; a seq lacks data/caltech/<seq>/img1, gt/gt.txt or seqinfo.ini;
# data/caltech/keyframes.json is missing; data_manifest/d27_caltech_gt.sha256 is missing (exit 5 if untracked or
# changed), fails `sha256sum -c`, or is not in the layout sdb.gate_stats._d27_gt_manifest reads (exactly one
# "<sha256>  data/caltech/<seq>/gt/gt.txt" line per seq and one "<sha256>  data/caltech/keyframes.json" line,
# nothing else).
# Per-set frame shift (owner Ruling, research/LEDGER.md 2026-12-23 "D27 alignment: frame shift decided per recording
# set"; sdb.caltech.SHIFT_SETS): data_manifest/d27_caltech_shifts.txt and data_manifest/d27_caltech_frames.sha256
# must be tracked and unchanged against HEAD (exit 5); `sdb.caltech verify --videos <list> --shifts <shifts file>
# --data data/caltech --videos-dir data/raw/caltech/videos` must pass (shifts file = the list's names in order, each
# shift = SHIFT_SETS, img1 = .seq frames k + shift byte for byte; exit 4), and the output of
# research/diagnostics/pp22_frames_sha256.py <list> data/caltech must equal the frames manifest byte for byte
# (exit 4). All of this before any cache. Then, one pass at a time, at most 4 workers, off vCPU 7:
#   1. light caches (--model mobilenet_v3_large_fpn) A runs/dets_light/caltech, B runs/dets_light/caltech_check;
#      every file's npz model is mobilenet_v3_large_fpn (exit 8); sdb.compare_dets (exit 3); the sha256sum lines
#      of the A files are printed and written (via a .tmp file and mv) to data_manifest/d27_caltech_light.sha256
#      (40 lines; on a resume an existing file must be equal, else exit 7).
#   2. RT-DETR caches (--model rtdetr_r50vd --deterministic) A runs/dets_rtdetr/caltech, B ..._check; model
#      rtdetr_r50vd (exit 8); compare_dets (exit 3); data_manifest/d27_caltech_rtdetr.sha256 as in 1.
#   3. all with --dets runs/dets_rtdetr/caltech --det-score 0.6 --eval-frames data/caltech/keyframes.json
#      --eval-gt data/caltech, A then B, scripts/ab_check.sh (exit 3):
#      results/d27_caltech_lk.csv   lk every stride4 stride8 stride12 stride16  40 x 41 = 1640 rows
#      results/d27_caltech_d10.csv  light stride12 (configs/d10_attempt01.json)  40 x 12 = 480 rows
#      (B copies in runs/d27_caltech/check/); meta check (det_score 0.6, dets_sha256 = the RT-DETR manifest,
#      tracker, carrier_config_sha256, light_dets_sha256 = the light manifest, eval_frames_sha256 = sha256 of
#      keyframes.json = its GT-manifest line, eval_gt_sha256 = the gt.txt lines of the GT manifest, git_commit =
#      the HEAD printed at the start; exit 6).
# Prints no metric value. D27_RESUME=1 after a crash: cache files already present are kept (sdb.detect skips
#   them; compare_dets still runs) and every arm with <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume; without it the named cache files and run dirs are cleared first.
# D27_SMOKE=1: the same passes on the seqs of runs/scratch/cal_smoke_videos.txt (sdb.caltech prepare output for
#   sample positions 60-61: frames, GT and keyframes.json in runs/scratch/cal_smoke), every output under
#   runs/scratch/d27_smoke (caches, manifests, a GT manifest written from the smoke files and checked with the same
#   parser, runs, results); shifts file runs/scratch/cal_smoke_shifts.txt (not tracked; missing: exit 4), checked by
#   the same sdb.caltech verify (exit 4), no frames manifest; refused (exit 5) if any smoke seq is in data_manifest/d27_caltech_videos.txt or that
#   list is missing. Row counts scale with the seq count.
set -euo pipefail
cd "$(dirname "$0")/.."
LEDGER=$(git show HEAD:research/LEDGER.md 2>/dev/null) \
  || { echo "research/LEDGER.md is not committed at HEAD; refusing" >&2; exit 5; }
for g in G-0062 G-0063 G-0064; do
  grep -qE "^## .*Gate-committed · $g" <<< "$LEDGER" \
    || { echo "research/LEDGER.md at HEAD has no 'Gate-committed · $g' heading (commit it first); refusing" >&2; exit 5; }
done
[ "${PIN:-}" = 0.6 ] \
  || { echo "PIN must be 0.6, the RT-DETR threshold pinned in D23 (got '${PIN:-}'); refusing" >&2; exit 5; }
GATES="research/gates/G-0062.toml research/gates/G-0063.toml research/gates/G-0064.toml"
git ls-files --error-unmatch -- $GATES > /dev/null 2>&1 && git diff --quiet HEAD -- $GATES \
  || { echo "$GATES must be tracked and unchanged against HEAD (commit them first); refusing" >&2; exit 5; }
for g in G-0062 G-0063 G-0064; do
  f=research/gates/$g.toml
  GT=$(git show "HEAD:$f" 2>/dev/null) || { echo "$f is not in HEAD; refusing" >&2; exit 5; }
  grep -qF -- "--det-score $PIN" <<< "$GT" \
    || { echo "$f at HEAD does not contain '--det-score $PIN'; refusing" >&2; exit 5; }
  [ "$(grep -oE -- '--det-score [0-9]+(\.[0-9]+)?' <<< "$GT" | sort -u)" = "--det-score $PIN" ] \
    || { echo "$f at HEAD names a --det-score other than $PIN; refusing" >&2; exit 5; }
done
SAMPLE=data_manifest/d27_caltech_videos.txt
git ls-files --error-unmatch -- $SAMPLE > /dev/null 2>&1 && git diff --quiet HEAD -- $SAMPLE \
  || { echo "$SAMPLE must be tracked and unchanged against HEAD (commit it first); refusing" >&2; exit 5; }
git diff --quiet HEAD -- sdb configs scripts && [ -z "$(git status --porcelain -- sdb configs scripts)" ] \
  || { echo "sdb/, configs/ or scripts/ dirty; commit first" >&2; exit 5; }
if [ "${D27_SMOKE:-}" = 1 ]; then
  VIDEOS=runs/scratch/cal_smoke_videos.txt
  DATA=runs/scratch/cal_smoke
  R=runs/scratch/d27_smoke; RES=$R/results; MDIR=$R
  DETS=$R/dets_rtdetr/caltech; LDETS=$R/dets_light/caltech
else
  VIDEOS=$SAMPLE
  DATA=data/caltech
  R=runs/d27_caltech; RES=results; MDIR=data_manifest
  DETS=runs/dets_rtdetr/caltech; LDETS=runs/dets_light/caltech
fi
KF=$DATA/keyframes.json
MAN=$MDIR/d27_caltech_rtdetr.sha256; LMAN=$MDIR/d27_caltech_light.sha256
for m in "$LMAN" "$MAN"; do
  if [ -f "$m" ] && [ "${D27_RESUME:-}" != 1 ]; then
    echo "$m exists: the caches and manifest of an earlier pass exist; use D27_RESUME=1 to resume" \
      "(or remove $m deliberately); refusing" >&2
    exit 7
  fi
done
[ -f "$VIDEOS" ] || { echo "$VIDEOS missing" >&2; exit 4; }
SEQS=$(grep -v '^[[:space:]]*$' "$VIDEOS" | LC_ALL=C sort | tr '\n' ' ')
N=$(echo $SEQS | wc -w)
[ "$N" -eq "$(echo $SEQS | tr ' ' '\n' | sort -u | wc -l)" ] || { echo "$VIDEOS: repeated seq" >&2; exit 4; }
for q in $SEQS; do
  [[ "$q" =~ ^c[0-9]{2}_V[0-9]{3}$ ]] || { echo "$VIDEOS: bad seq name '$q' (want c<NN>_V<NNN>)" >&2; exit 4; }
done
if [ "${D27_SMOKE:-}" = 1 ]; then
  [ "$N" -ge 1 ] || { echo "$VIDEOS: no seq" >&2; exit 4; }
  for q in $SEQS; do
    if grep -qxF -- "$q" "$SAMPLE"; then
      echo "smoke seq $q is one of the 40 in $SAMPLE; refusing" >&2; exit 5
    fi
  done
  NARG=-
else
  [ "$N" -eq 40 ] || { echo "$VIDEOS: $N seqs, need 40" >&2; exit 4; }
  NARG=40
fi
for q in $SEQS; do
  [ -d "$DATA/$q/img1" ] || { echo "$DATA/$q/img1 missing" >&2; exit 4; }
  [ -f "$DATA/$q/gt/gt.txt" ] || { echo "$DATA/$q/gt/gt.txt missing" >&2; exit 4; }
  [ -f "$DATA/$q/seqinfo.ini" ] || { echo "$DATA/$q/seqinfo.ini missing" >&2; exit 4; }
done
[ -f "$KF" ] || { echo "$KF missing" >&2; exit 4; }
if [ "${D27_SMOKE:-}" = 1 ]; then
  mkdir -p "$R"
  GTMAN=$R/smoke_gt.sha256   # the smoke files as they are now (no committed manifest)
  SHIFTS=runs/scratch/cal_smoke_shifts.txt   # sdb.caltech prepare --shifts output for the smoke seqs
  { for q in $SEQS; do sha256sum "$DATA/$q/gt/gt.txt"; done; sha256sum "$KF"; } > "$GTMAN"
else
  GTMAN=data_manifest/d27_caltech_gt.sha256   # Task 1: the 40 gt.txt and keyframes.json as prepared
  [ -f "$GTMAN" ] || { echo "$GTMAN missing" >&2; exit 4; }
  git ls-files --error-unmatch -- "$GTMAN" > /dev/null 2>&1 && git diff --quiet HEAD -- "$GTMAN" \
    || { echo "$GTMAN must be tracked and unchanged against HEAD; refusing" >&2; exit 5; }
  SHIFTS=data_manifest/d27_caltech_shifts.txt   # per-set frame shift of the 40 (sdb.caltech prepare --shifts)
  FRAMESMAN=data_manifest/d27_caltech_frames.sha256   # the 40 img1 trees as prepared
  for m in "$SHIFTS" "$FRAMESMAN"; do
    git ls-files --error-unmatch -- "$m" > /dev/null 2>&1 && git diff --quiet HEAD -- "$m" \
      || { echo "$m must be tracked and unchanged against HEAD (commit it first); refusing" >&2; exit 5; }
  done
  sha256sum -c --quiet "$GTMAN" >&2 \
    || { echo "GT / keyframes.json files differ from $GTMAN; refusing" >&2; exit 4; }
fi
PY=".venv/bin/python -X faulthandler"
# the layout the gate reads: one gt.txt line per seq and one keyframes.json line under $DATA, nothing else
$PY -c 'import sys
from sdb.gate_stats import _d27_gt_manifest, _d27_videos
seqs = _d27_videos(sys.argv[2], None if sys.argv[4] == "-" else int(sys.argv[4]))
sys.exit(0 if seqs is not None and _d27_gt_manifest(sys.argv[1], seqs, sys.argv[3]) is not None else 1)' \
  "$GTMAN" "$VIDEOS" "$DATA" "$NARG" \
  || { echo "$GTMAN: structure is not the d27 GT manifest (exactly one '<sha256>  $DATA/<seq>/gt/gt.txt' line per" \
         "seq of $VIDEOS and one '<sha256>  $KF' line, nothing else); refusing" >&2; exit 4; }
# per-set frame shift (owner Ruling, research/LEDGER.md 2026-12-23): the frames must be the .seq frames k + shift
# with shift = sdb.caltech.SHIFT_SETS, as GT, keyframes.json and the meta checksums do not depend on the shift
[ -f "$SHIFTS" ] || { echo "$SHIFTS missing; refusing" >&2; exit 4; }
$PY -m sdb.caltech verify --videos "$VIDEOS" --shifts "$SHIFTS" --data "$DATA" --videos-dir data/raw/caltech/videos \
  || { echo "sdb.caltech verify failed ($SHIFTS and $DATA against SHIFT_SETS and the .seq files); refusing" >&2
       exit 4; }
if [ "${D27_SMOKE:-}" != 1 ]; then
  cmp -s <($PY research/diagnostics/pp22_frames_sha256.py "$VIDEOS" "$DATA") "$FRAMESMAN" \
    || { echo "img1 trees under $DATA differ from $FRAMESMAN; refusing" >&2; exit 4; }
fi
KFWANT=$(awk -v kf="$KF" 'length($1)==64 && $1 ~ /^[0-9a-f]+$/ && NF==2 && $2==kf {print $1}' "$GTMAN")
HEAD0=$(git rev-parse HEAD)
echo "HEAD $HEAD0 PIN $PIN seqs $N"
TS="taskset -c 0-6,8-11"
LM=mobilenet_v3_large_fpn
build_cache() { # $1 cache dir, $2... sdb.detect model arguments (D27_RESUME=1 keeps files already there)
  local d=$1 q
  shift
  mkdir -p "$d"
  if [ "${D27_RESUME:-}" != 1 ]; then
    for q in $SEQS; do rm -f "${d:?}/${q:?}.npz"; done   # only the named seqs
  fi
  $TS $PY -m sdb.detect "$@" --data "$DATA" --seqs $SEQS --out "$d" >> "$d.log" 2>&1 \
    || { tail -20 "$d.log" >&2; exit 1; }
}
model_check() { # $1 model, $2... cache dirs: <dir>/<seq>.npz of every seq has npz model $1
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
  if [ "${D27_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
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
    --eval-frames "$KF" --eval-gt "$DATA" "$@" --runs "$runs" --out "$out" --workers 4 $X >> "$runs.log" 2>&1 \
    || { tail -20 "$runs.log" >&2; exit 1; }
  test "$(($(wc -l < "$out")-1))" -eq "$rows" \
    || { echo "$out: expected $rows rows ($N seqs x phases)" >&2; exit 1; }
}
LK=$RES/d27_caltech_lk.csv; D10=$RES/d27_caltech_d10.csv
D10ARGS="--tracker light --light-dets $LDETS --carrier-config configs/d10_attempt01.json --schedules stride12"
run_arm $R/lk_A $LK $((N * 41)) --tracker lk --schedules every stride4 stride8 stride12 stride16
run_arm $R/lk_B $C/d27_caltech_lk_B.csv $((N * 41)) --tracker lk --schedules every stride4 stride8 stride12 stride16
scripts/ab_check.sh $LK $C/d27_caltech_lk_B.csv $R/lk_A $R/lk_B
run_arm $R/d10_A $D10 $((N * 12)) $D10ARGS
run_arm $R/d10_B $C/d27_caltech_d10_B.csv $((N * 12)) $D10ARGS
scripts/ab_check.sh $D10 $C/d27_caltech_d10_B.csv $R/d10_A $R/d10_B
CFGSHA=$(sha256sum configs/d10_attempt01.json | cut -d' ' -f1)
KFSHA=$(sha256sum "$KF" | cut -d' ' -f1)
$PY -c 'import json,sys
pin, n = float(sys.argv[1]), int(sys.argv[2])
def man(p): return {l.split()[1].rsplit("/", 1)[1][:-4]: l.split()[0] for l in open(p) if l.strip()}
def tree(p, pre):   # {seq: sha} of the "<sha>  <pre>/<seq>/gt/gt.txt" lines
    out = {}
    for l in open(p):
        w = l.split()
        if len(w) == 2 and w[1].startswith(pre + "/") and w[1].endswith("/gt/gt.txt"):
            out[w[1][len(pre) + 1:-len("/gt/gt.txt")]] = w[0]
    return out
rt, light, cfg, kf, kfwant, head, gtman, data = man(sys.argv[3]), man(sys.argv[4]), *sys.argv[5:11]
gt = tree(gtman, data)
m = [json.load(open(p + ".meta.json")) for p in sys.argv[11:15]]
ok = (len(rt) == n and len(light) == n and len(gt) == n and kf == kfwant
      and all(x.get("det_score") == pin and x.get("dets_sha256") == rt and x.get("eval_frames_sha256") == kf
              and x.get("eval_gt_sha256") == gt and x.get("git_commit") == head for x in m)
      and all(x.get("tracker") == "lk" for x in m[:2])
      and all(x.get("tracker") == "light" and x.get("carrier_config_sha256") == cfg
              and x.get("light_dets_sha256") == light for x in m[2:]))
sys.exit(0 if ok else 1)' "$PIN" "$N" "$MAN" "$LMAN" "$CFGSHA" "$KFSHA" "$KFWANT" "$HEAD0" "$GTMAN" "$DATA" \
  $LK $C/d27_caltech_lk_B.csv $D10 $C/d27_caltech_d10_B.csv \
  || { echo "meta mismatch (det_score $PIN, dets_sha256 = $MAN, tracker, carrier_config_sha256," \
         "light_dets_sha256 = $LMAN, eval_frames_sha256 = sha256 of $KF = its $GTMAN line," \
         "eval_gt_sha256 = the $DATA gt.txt lines of $GTMAN, git_commit = $HEAD0)" >&2; exit 6; }
sha256sum $LK $D10 $C/d27_caltech_lk_B.csv $C/d27_caltech_d10_B.csv
echo "d27 caltech: A == B (both arms, PIN $PIN, $N seqs); git commit $HEAD0"
