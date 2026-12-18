#!/usr/bin/env bash
# D25 dev sweep (pin of D10's light threshold, before any D25 gate exists) on the PersonPath22 dev videos of
# data_manifest/d25_pp22_dev_videos.txt (sample-order positions 40-59, sdb.personpath prepare --start 40 --n 20
# --stop 60 --allow-fewer: 1..20 uids): light and RT-DETR caches, then LK stride8 and D10 stride12 at the five light
# thresholds, all at --det-score 0.6, scored on the annotated key frames against the amodal key-frame GT.
# Refuses (exit 5), before anything on PersonPath22 is read or made: research/gates/G-0056.toml, G-0057.toml or
# G-0058.toml exists in the working tree or in HEAD (the gates are committed after the pin: the dev sweep is over);
# the dev list or data_manifest/d24_pp22_videos.txt is untracked or changed against HEAD; sdb/, configs/, scripts/
# are dirty; a dev uid is one of D24's 40. Refuses (exit 7) if data_manifest/d25_pp22_dev_light.sha256 or
# d25_pp22_dev_rtdetr.sha256 exists without D25_RESUME=1. Exit 4: the list is not 1..20 distinct uids, a uid lacks
# data/personpath22_d25dev/<uid>/img1 or data/personpath22_d25dev_kf/<uid>/gt/gt.txt, keyframes.json is missing, or
# data_manifest/d25_pp22_dev_gt.sha256 is missing, fails `sha256sum -c` (full GT, keyframes.json, kf and kfv GT,
# kfv dropped.json) or is not in the layout sdb.gate_stats._d25_gt_manifest reads (those five kinds only,
# each per-uid kind = the uids; not checked under D25_SMOKE) or has not exactly one keyframes.json line; exit 5 if
# that manifest is untracked or changed.
# Then, one pass at a time, at most 4 workers, off vCPU 7:
#   1. light caches (mobilenet_v3_large_fpn) A runs/dets_light/pp22_d25dev, B ..._check; npz model check (exit 8);
#      sdb.compare_dets (exit 3); the A sha256sum lines to data_manifest/d25_pp22_dev_light.sha256 (.tmp + mv;
#      on a resume an existing file must be equal, else exit 7).
#   2. RT-DETR caches (rtdetr_r50vd --deterministic) A runs/dets_rtdetr/pp22_d25dev, B ..._check; as 1, manifest
#      data_manifest/d25_pp22_dev_rtdetr.sha256.
#   3. --dets runs/dets_rtdetr/pp22_d25dev --det-score 0.6 --eval-frames data/personpath22_d25dev/keyframes.json
#      --eval-gt data/personpath22_d25dev_kf, A then B (runs/d25_dev/check/), scripts/ab_check.sh (exit 3):
#      results/d25_dev_lk8.csv            lk stride8                                N x 8 rows
#      results/d25_dev_d10_t{T}.csv       light stride12, T = 03 04 05 06 07         N x 12 rows each
#      (configs/d25_light{T}.json; T = 05 is configs/d10_attempt01.json); meta check (exit 6): det_score 0.6,
#      dets_sha256 = the RT-DETR manifest, tracker, carrier_config_sha256 = sha256 of the arm's config,
#      light_dets_sha256 = the light manifest, eval_frames_sha256 = sha256 of keyframes.json = its GT-manifest line,
#      eval_gt_sha256 = the _kf lines of the GT manifest, git_commit = the HEAD printed at the start.
# Prints no metric value (the pin is sdb.gate_stats pin-d25 on the five D10 CSVs).
# D25_RESUME=1 after a crash: cache files already present are kept (compare_dets still runs) and every arm with
#   <runs>.state/fingerprint.json is resumed with run_schedules --resume; without it they are cleared first.
# D25_SMOKE=1: the same passes on the uids of runs/scratch/pp22_smoke_videos.txt (sdb.personpath prepare --start 60
#   output: frames runs/scratch/pp22_smoke, key-frame GT runs/scratch/pp22_smoke_kf, visible runs/scratch/pp22_smoke_kfv),
#   every output under runs/scratch/d25_dev_smoke (caches, manifests, a GT manifest written from the smoke files,
#   runs, results); refused (exit 5) if a smoke uid is in the dev list or D24's. Row counts scale with the uid count.
set -euo pipefail
cd "$(dirname "$0")/.."
for g in G-0056 G-0057 G-0058; do
  f=research/gates/$g.toml
  if [ -e "$f" ] || git cat-file -e "HEAD:$f" 2> /dev/null; then
    echo "$f exists (working tree or HEAD): the D25 gates are committed, the dev sweep is closed; refusing" >&2
    exit 5
  fi
done
DET=0.6
SAMPLE=data_manifest/d25_pp22_dev_videos.txt
D24LIST=data_manifest/d24_pp22_videos.txt
for f in $SAMPLE $D24LIST; do
  git ls-files --error-unmatch -- "$f" > /dev/null 2>&1 && git diff --quiet HEAD -- "$f" \
    || { echo "$f must be tracked and unchanged against HEAD (commit it first); refusing" >&2; exit 5; }
done
git diff --quiet HEAD -- sdb configs scripts && [ -z "$(git status --porcelain -- sdb configs scripts)" ] \
  || { echo "sdb/, configs/ or scripts/ dirty; commit first" >&2; exit 5; }
if [ "${D25_SMOKE:-}" = 1 ]; then
  VIDEOS=runs/scratch/pp22_smoke_videos.txt
  DATA=runs/scratch/pp22_smoke; KFGT=runs/scratch/pp22_smoke_kf
  R=runs/scratch/d25_dev_smoke; RES=$R/results; MDIR=$R
  DETS=$R/dets_rtdetr/pp22_d25dev; LDETS=$R/dets_light/pp22_d25dev
else
  VIDEOS=$SAMPLE
  DATA=data/personpath22_d25dev; KFGT=data/personpath22_d25dev_kf
  R=runs/d25_dev; RES=results; MDIR=data_manifest
  DETS=runs/dets_rtdetr/pp22_d25dev; LDETS=runs/dets_light/pp22_d25dev
fi
KF=$DATA/keyframes.json
MAN=$MDIR/d25_pp22_dev_rtdetr.sha256; LMAN=$MDIR/d25_pp22_dev_light.sha256
for m in "$LMAN" "$MAN"; do
  if [ -f "$m" ] && [ "${D25_RESUME:-}" != 1 ]; then
    echo "$m exists: the caches and manifest of an earlier pass exist; use D25_RESUME=1 to resume" \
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
[ "$N" -ge 1 ] || { echo "$VIDEOS: no uid" >&2; exit 4; }
if [ "${D25_SMOKE:-}" = 1 ]; then
  for q in $SEQS; do
    if grep -qxF -- "$q" "$SAMPLE"; then echo "smoke uid $q is a dev video ($SAMPLE); refusing" >&2; exit 5; fi
  done
else
  [ "$N" -le 20 ] || { echo "$VIDEOS: $N uids, need 1..20" >&2; exit 4; }
fi
for q in $SEQS; do
  if grep -qxF -- "$q" "$D24LIST"; then echo "uid $q is one of D24's videos ($D24LIST); refusing" >&2; exit 5; fi
done
for q in $SEQS; do
  [ -d "$DATA/$q/img1" ] || { echo "$DATA/$q/img1 missing" >&2; exit 4; }
  [ -f "$KFGT/$q/gt/gt.txt" ] || { echo "$KFGT/$q/gt/gt.txt missing" >&2; exit 4; }
done
[ -f "$KF" ] || { echo "$KF missing" >&2; exit 4; }
if [ "${D25_SMOKE:-}" = 1 ]; then
  mkdir -p "$R"
  GTMAN=$R/smoke_gt.sha256   # the smoke files as they are now (no committed manifest)
  { sha256sum "$KF"; for q in $SEQS; do sha256sum "$KFGT/$q/gt/gt.txt"; done; } > "$GTMAN"
else
  GTMAN=data_manifest/d25_pp22_dev_gt.sha256   # full GT, keyframes.json, kf and kfv GT, dropped.json as prepared
  [ -f "$GTMAN" ] || { echo "$GTMAN missing" >&2; exit 4; }
  git ls-files --error-unmatch -- "$GTMAN" > /dev/null 2>&1 && git diff --quiet HEAD -- "$GTMAN" \
    || { echo "$GTMAN must be tracked and unchanged against HEAD; refusing" >&2; exit 5; }
  sha256sum -c --quiet "$GTMAN" >&2 \
    || { echo "GT / key-frame files differ from $GTMAN; refusing" >&2; exit 4; }
fi
PY=".venv/bin/python -X faulthandler"
if [ "${D25_SMOKE:-}" != 1 ]; then   # the layout gate_stats reads: five line kinds, each per-uid kind = the uids
  $PY -c 'import sys
from sdb.gate_stats import _d25_gt_manifest, _d25_videos
seqs = _d25_videos(sys.argv[2], None if sys.argv[4] == "-" else int(sys.argv[4]))
sys.exit(0 if seqs is not None and _d25_gt_manifest(sys.argv[1], sys.argv[3], seqs) is not None else 1)' \
    "$GTMAN" "$VIDEOS" personpath22_d25dev - \
    || { echo "$GTMAN: structure is not the d25 GT manifest (full GT, keyframes.json, kf and kfv GT of every uid," \
           "kfv dropped.json; data/personpath22_d25dev... paths; nothing else); refusing" >&2; exit 4; }
fi
[ "$(grep -cE "^[0-9a-f]{64}  $KF\$" "$GTMAN" || true)" -eq 1 ] \
  || { echo "$GTMAN: need exactly one '<sha256>  $KF' line" >&2; exit 4; }
KFWANT=$(grep -E "^[0-9a-f]{64}  $KF\$" "$GTMAN" | cut -c1-64)
HEAD0=$(git rev-parse HEAD)
echo "HEAD $HEAD0 det_score $DET uids $N"
TS="taskset -c 0-6,8-11"
LM=mobilenet_v3_large_fpn
build_cache() { # $1 cache dir, $2... sdb.detect model arguments (D25_RESUME=1 keeps files already there)
  local d=$1 q
  shift
  mkdir -p "$d"
  if [ "${D25_RESUME:-}" != 1 ]; then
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
  if [ "${D25_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run_arm() { # $1 runs dir, $2 out csv, $3 expected rows, $4... tracker and schedule arguments
  local runs=$1 out=$2 rows=$3 X
  shift 3
  X=$(resume_flag "$runs")
  $TS $PY -m sdb.run_schedules --data "$DATA" --seqs $SEQS --dets "$DETS" --det-score "$DET" \
    --eval-frames "$KF" --eval-gt "$KFGT" "$@" --runs "$runs" --out "$out" --workers 4 $X >> "$runs.log" 2>&1 \
    || { tail -20 "$runs.log" >&2; exit 1; }
  test "$(($(wc -l < "$out")-1))" -eq "$rows" \
    || { echo "$out: expected $rows rows ($N uids x phases)" >&2; exit 1; }
}
cfg_of() { # $1 threshold tag 03..07: the D10 carrier config at that light_score
  if [ "$1" = 05 ]; then echo configs/d10_attempt01.json; else echo "configs/d25_light$1.json"; fi
}
d10args() { # $1 threshold tag
  echo "--tracker light --light-dets $LDETS --carrier-config $(cfg_of "$1") --schedules stride12"
}
run_arm $R/lk8_A $RES/d25_dev_lk8.csv $((N * 8)) --tracker lk --schedules stride8
run_arm $R/lk8_B $C/d25_dev_lk8_B.csv $((N * 8)) --tracker lk --schedules stride8
scripts/ab_check.sh $RES/d25_dev_lk8.csv $C/d25_dev_lk8_B.csv $R/lk8_A $R/lk8_B
SPECS=("$RES/d25_dev_lk8.csv|lk|-" "$C/d25_dev_lk8_B.csv|lk|-")
for T in 03 04 05 06 07; do
  run_arm "$R/d10_t${T}_A" "$RES/d25_dev_d10_t$T.csv" $((N * 12)) $(d10args "$T")
  run_arm "$R/d10_t${T}_B" "$C/d25_dev_d10_t${T}_B.csv" $((N * 12)) $(d10args "$T")
  scripts/ab_check.sh "$RES/d25_dev_d10_t$T.csv" "$C/d25_dev_d10_t${T}_B.csv" "$R/d10_t${T}_A" "$R/d10_t${T}_B"
  CS=$(sha256sum "$(cfg_of "$T")" | cut -d' ' -f1)
  SPECS+=("$RES/d25_dev_d10_t$T.csv|light|$CS" "$C/d25_dev_d10_t${T}_B.csv|light|$CS")
done
KFSHA=$(sha256sum "$KF" | cut -d' ' -f1)
$PY -c 'import json,sys
det, n = float(sys.argv[1]), int(sys.argv[2])
def man(p): return {l.split()[1].rsplit("/", 1)[1][:-4]: l.split()[0] for l in open(p) if l.strip()}
def tree(p, pre):   # {uid: sha} of the "<sha>  <pre>/<uid>/gt/gt.txt" lines
    out = {}
    for l in open(p):
        if len(l.split()) == 2 and l.split()[1].startswith(pre + "/") and l.split()[1].endswith("/gt/gt.txt"):
            out[l.split()[1][len(pre) + 1:-len("/gt/gt.txt")]] = l.split()[0]
    return out
rt, light, kf, kfwant, head, gt = man(sys.argv[3]), man(sys.argv[4]), *sys.argv[5:8], tree(sys.argv[8], sys.argv[9])
ok = len(rt) == n and len(light) == n and kf == kfwant and len(head) == 40 and len(gt) == n
for spec in sys.argv[10:]:
    path, trk, cfg = spec.split("|")
    m = json.load(open(path + ".meta.json"))
    good = (m.get("tracker") == trk and m.get("det_score") == det and m.get("dets_sha256") == rt
            and m.get("eval_frames_sha256") == kf and m.get("eval_gt_sha256") == gt and m.get("git_commit") == head)
    if trk == "light":
        good = good and m.get("carrier_config_sha256") == cfg and m.get("light_dets_sha256") == light
    if not good:
        print(path + ": meta differs", file=sys.stderr)
    ok = ok and good
sys.exit(0 if ok else 1)' "$DET" "$N" "$MAN" "$LMAN" "$KFSHA" "$KFWANT" "$HEAD0" "$GTMAN" "$KFGT" "${SPECS[@]}" \
  || { echo "meta mismatch (det_score $DET, dets_sha256 = $MAN, tracker, carrier_config_sha256 = the arm's config," \
         "light_dets_sha256 = $LMAN, eval_frames_sha256 = sha256 of $KF = its $GTMAN line," \
         "eval_gt_sha256 = the $KFGT lines of $GTMAN, git_commit = $HEAD0)" >&2; exit 6; }
sha256sum $RES/d25_dev_lk8.csv $RES/d25_dev_d10_t0[34567].csv
echo "d25 dev: A == B (6 arms, $N uids); git commit $HEAD0"
