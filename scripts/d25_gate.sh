#!/usr/bin/env bash
# D25 gate run (G-0056, G-0057, G-0058) on the 40 PersonPath22 videos of data_manifest/d25_pp22_gate_videos.txt
# (sdb.personpath prepare --start 63 --n 40): light and RT-DETR caches, then LK stride8+stride12, D10 stride12 at the
# pinned light threshold PIN_LIGHT and D10 stride12 at 0.5, all at --det-score 0.6, scored on the annotated key frames
# against the amodal key-frame GT, then every CSV scored again against the visible key-frame GT with sdb.rescore.
# Refuses (exit 5) unless, in the committed state (HEAD) only: research/LEDGER.md at HEAD has the headings
# "Gate-committed · G-0056" and "· G-0057", and either "Gate-committed · G-0058" with PIN_LIGHT other than 0.5 or
# "Gate-withdrawn · G-0058" with PIN_LIGHT 0.5; PIN_LIGHT (required env var) is one of 0.3 0.4 0.5 0.6 0.7 written
# exactly so; research/gates/G-0056.toml, G-0057.toml (and G-0058.toml unless withdrawn) are tracked and unchanged
# against HEAD and every "--light-score X" in each HEAD version is "--light-score $PIN_LIGHT" and every
# "--det-score X" is "--det-score 0.6" (at least one each); the gate list, the dev list
# data_manifest/d25_pp22_dev_videos.txt and D24's data_manifest/d24_pp22_videos.txt are tracked and unchanged against
# HEAD; sdb/, configs/, scripts/ are clean; no gate uid is a dev or D24 video. Refuses (exit 7) if
# data_manifest/d25_pp22_gate_light.sha256 or d25_pp22_gate_rtdetr.sha256 exists without D25_RESUME=1. Nothing on
# PersonPath22 is read or made before that. Exit 4: the list is not 40 distinct uids; a uid lacks
# data/personpath22_d25/<uid>/img1, data/personpath22_d25_kf/<uid>/gt/gt.txt or data/personpath22_d25_kfv/<uid>/gt/gt.txt;
# keyframes.json is missing; data_manifest/d25_pp22_gate_gt.sha256 is missing, fails `sha256sum -c` (full GT,
# keyframes.json, kf and kfv GT, kfv dropped.json) or is not in the layout sdb.gate_stats._d25_gt_manifest reads
# (those five kinds only, each per-uid kind = the uids; not checked under D25_SMOKE) or has not exactly one
# keyframes.json line (exit 5 if untracked or changed). Then, one pass at a time, at most 4 workers, off vCPU 7:
#   1. light caches (mobilenet_v3_large_fpn) A runs/dets_light/pp22_d25, B ..._check; npz model check (exit 8);
#      sdb.compare_dets (exit 3); the A sha256sum lines to data_manifest/d25_pp22_gate_light.sha256 (.tmp + mv; on a
#      resume an existing file must be equal, else exit 7).
#   2. RT-DETR caches (rtdetr_r50vd --deterministic) A runs/dets_rtdetr/pp22_d25, B ..._check; as 1, manifest
#      data_manifest/d25_pp22_gate_rtdetr.sha256.
#   3. --dets runs/dets_rtdetr/pp22_d25 --det-score 0.6 --eval-frames data/personpath22_d25/keyframes.json
#      --eval-gt data/personpath22_d25_kf, A then B (runs/d25_gate/check/), scripts/ab_check.sh (exit 3):
#      results/d25_gate_lk.csv      lk stride8 stride12                                   40 x 20 = 800 rows
#      results/d25_gate_d10.csv     light stride12, the config of PIN_LIGHT                40 x 12 = 480 rows
#      results/d25_gate_d10_05.csv  light stride12, configs/d10_attempt01.json (0.5)       40 x 12 = 480 rows
#      (the last arm is skipped when PIN_LIGHT is 0.5; the config of T is configs/d25_light0X.json, of 0.5
#      configs/d10_attempt01.json).
#   4. sdb.rescore of every A and B CSV with its own run dir against data/personpath22_d25_kfv: results/<name>_vis.csv
#      and runs/d25_gate/check/<name>_B_vis.csv; scripts/ab_check.sh on each pair (exit 3).
#   Meta check (exit 6) of all A and B CSVs: det_score 0.6, dets_sha256 = the RT-DETR manifest, tracker,
#   carrier_config_sha256 = sha256 of the arm's config, light_dets_sha256 = the light manifest, eval_frames_sha256 =
#   sha256 of keyframes.json = its GT-manifest line, eval_gt_sha256 = the _kf (amodal) or _kfv (visible) lines of the
#   GT manifest, git_commit = the HEAD printed at the start; visible metas also rescored_from = sha256 of their source
#   CSV and rescore_git_commit = that HEAD.
# Prints no metric value. D25_RESUME=1 after a crash: cache files already present are kept (compare_dets still runs)
#   and every arm with <runs>.state/fingerprint.json is resumed with run_schedules --resume (rescore always reruns);
#   without it the named cache files and run dirs are cleared first.
# D25_SMOKE=1: the same passes on the uids of runs/scratch/pp22_smoke_videos.txt (sdb.personpath prepare --start 60
#   output: frames runs/scratch/pp22_smoke, key-frame GT runs/scratch/pp22_smoke_kf, visible runs/scratch/pp22_smoke_kfv),
#   every output under runs/scratch/d25_gate_smoke (caches, manifests, a GT manifest written from the smoke files,
#   runs, results); refused (exit 5) if a smoke uid is a gate, dev or D24 video. Row counts scale with the uid count.
set -euo pipefail
cd "$(dirname "$0")/.."
LEDGER=$(git show HEAD:research/LEDGER.md 2>/dev/null) \
  || { echo "research/LEDGER.md is not committed at HEAD; refusing" >&2; exit 5; }
for g in G-0056 G-0057; do
  grep -qE "^## .*Gate-committed · $g" <<< "$LEDGER" \
    || { echo "research/LEDGER.md at HEAD has no 'Gate-committed · $g' heading (commit it first); refusing" >&2; exit 5; }
done
case "${PIN_LIGHT:-}" in
  0.3|0.4|0.5|0.6|0.7) ;;
  *) echo "PIN_LIGHT must be the pinned light threshold, one of 0.3 0.4 0.5 0.6 0.7 (got '${PIN_LIGHT:-}'); refusing" >&2
     exit 5 ;;
esac
if grep -qE "^## .*Gate-withdrawn · G-0058" <<< "$LEDGER"; then
  [ "$PIN_LIGHT" = 0.5 ] \
    || { echo "G-0058 is withdrawn (pin 0.5) but PIN_LIGHT is $PIN_LIGHT; refusing" >&2; exit 5; }
  GATES="research/gates/G-0056.toml research/gates/G-0057.toml"
else
  grep -qE "^## .*Gate-committed · G-0058" <<< "$LEDGER" \
    || { echo "research/LEDGER.md at HEAD has no 'Gate-committed · G-0058' (or 'Gate-withdrawn · G-0058') heading;" \
           "refusing" >&2; exit 5; }
  [ "$PIN_LIGHT" != 0.5 ] \
    || { echo "PIN_LIGHT 0.5 needs G-0058 withdrawn ('Gate-withdrawn · G-0058' in the Ledger); refusing" >&2; exit 5; }
  GATES="research/gates/G-0056.toml research/gates/G-0057.toml research/gates/G-0058.toml"
fi
DET=0.6
git ls-files --error-unmatch -- $GATES > /dev/null 2>&1 && git diff --quiet HEAD -- $GATES \
  || { echo "$GATES must be tracked and unchanged against HEAD (commit them first); refusing" >&2; exit 5; }
for f in $GATES; do
  GT=$(git show "HEAD:$f" 2>/dev/null) || { echo "$f is not in HEAD; refusing" >&2; exit 5; }
  grep -qF -- "--light-score $PIN_LIGHT" <<< "$GT" \
    || { echo "$f at HEAD does not contain '--light-score $PIN_LIGHT'; refusing" >&2; exit 5; }
  [ "$(grep -oE -- '--light-score [0-9]+(\.[0-9]+)?' <<< "$GT" | sort -u)" = "--light-score $PIN_LIGHT" ] \
    || { echo "$f at HEAD names a --light-score other than $PIN_LIGHT; refusing" >&2; exit 5; }
  grep -qF -- "--det-score $DET" <<< "$GT" \
    || { echo "$f at HEAD does not contain '--det-score $DET'; refusing" >&2; exit 5; }
  [ "$(grep -oE -- '--det-score [0-9]+(\.[0-9]+)?' <<< "$GT" | sort -u)" = "--det-score $DET" ] \
    || { echo "$f at HEAD names a --det-score other than $DET; refusing" >&2; exit 5; }
done
SAMPLE=data_manifest/d25_pp22_gate_videos.txt
DEVLIST=data_manifest/d25_pp22_dev_videos.txt
D24LIST=data_manifest/d24_pp22_videos.txt
git ls-files --error-unmatch -- $SAMPLE > /dev/null 2>&1 && git diff --quiet HEAD -- $SAMPLE \
  || { echo "$SAMPLE must be tracked and unchanged against HEAD (commit it first); refusing" >&2; exit 5; }
for f in $DEVLIST $D24LIST; do
  git ls-files --error-unmatch -- "$f" > /dev/null 2>&1 && git diff --quiet HEAD -- "$f" \
    || { echo "$f must be tracked and unchanged against HEAD; refusing" >&2; exit 5; }
done
git diff --quiet HEAD -- sdb configs scripts && [ -z "$(git status --porcelain -- sdb configs scripts)" ] \
  || { echo "sdb/, configs/ or scripts/ dirty; commit first" >&2; exit 5; }
if [ "${D25_SMOKE:-}" = 1 ]; then
  VIDEOS=runs/scratch/pp22_smoke_videos.txt
  DATA=runs/scratch/pp22_smoke; KFGT=runs/scratch/pp22_smoke_kf; KFVGT=runs/scratch/pp22_smoke_kfv
  R=runs/scratch/d25_gate_smoke; RES=$R/results; MDIR=$R
  DETS=$R/dets_rtdetr/pp22_d25; LDETS=$R/dets_light/pp22_d25
else
  VIDEOS=$SAMPLE
  DATA=data/personpath22_d25; KFGT=data/personpath22_d25_kf; KFVGT=data/personpath22_d25_kfv
  R=runs/d25_gate; RES=results; MDIR=data_manifest
  DETS=runs/dets_rtdetr/pp22_d25; LDETS=runs/dets_light/pp22_d25
fi
KF=$DATA/keyframes.json
MAN=$MDIR/d25_pp22_gate_rtdetr.sha256; LMAN=$MDIR/d25_pp22_gate_light.sha256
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
if [ "${D25_SMOKE:-}" = 1 ]; then
  [ "$N" -ge 1 ] || { echo "$VIDEOS: no uid" >&2; exit 4; }
  for q in $SEQS; do
    if grep -qxF -- "$q" "$SAMPLE"; then echo "smoke uid $q is a gate video ($SAMPLE); refusing" >&2; exit 5; fi
  done
else
  [ "$N" -eq 40 ] || { echo "$VIDEOS: $N uids, need 40" >&2; exit 4; }
fi
for q in $SEQS; do
  for f in $DEVLIST $D24LIST; do
    if grep -qxF -- "$q" "$f"; then echo "uid $q is in $f (a dev or D24 video); refusing" >&2; exit 5; fi
  done
done
for q in $SEQS; do
  [ -d "$DATA/$q/img1" ] || { echo "$DATA/$q/img1 missing" >&2; exit 4; }
  [ -f "$KFGT/$q/gt/gt.txt" ] || { echo "$KFGT/$q/gt/gt.txt missing" >&2; exit 4; }
  [ -f "$KFVGT/$q/gt/gt.txt" ] || { echo "$KFVGT/$q/gt/gt.txt missing" >&2; exit 4; }
done
[ -f "$KF" ] || { echo "$KF missing" >&2; exit 4; }
if [ "${D25_SMOKE:-}" = 1 ]; then
  mkdir -p "$R"
  GTMAN=$R/smoke_gt.sha256   # the smoke files as they are now (no committed manifest)
  { sha256sum "$KF"; for q in $SEQS; do sha256sum "$KFGT/$q/gt/gt.txt" "$KFVGT/$q/gt/gt.txt"; done; } > "$GTMAN"
else
  GTMAN=data_manifest/d25_pp22_gate_gt.sha256   # full GT, keyframes.json, kf and kfv GT, dropped.json as prepared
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
    "$GTMAN" "$VIDEOS" personpath22_d25 40 \
    || { echo "$GTMAN: structure is not the d25 GT manifest (full GT, keyframes.json, kf and kfv GT of every uid," \
           "kfv dropped.json; data/personpath22_d25... paths; nothing else); refusing" >&2; exit 4; }
fi
[ "$(grep -cE "^[0-9a-f]{64}  $KF\$" "$GTMAN" || true)" -eq 1 ] \
  || { echo "$GTMAN: need exactly one '<sha256>  $KF' line" >&2; exit 4; }
KFWANT=$(grep -E "^[0-9a-f]{64}  $KF\$" "$GTMAN" | cut -c1-64)
HEAD0=$(git rev-parse HEAD)
echo "HEAD $HEAD0 PIN_LIGHT $PIN_LIGHT det_score $DET uids $N"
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
cfg_of() { # $1 light threshold 0.3..0.7: the D10 carrier config at that light_score
  if [ "$1" = 0.5 ]; then echo configs/d10_attempt01.json; else echo "configs/d25_light0${1#0.}.json"; fi
}
rescore() { # $1 source csv, $2 its run dir, $3 out csv: the same tracker files scored against the visible GT
  $TS $PY -m sdb.rescore --src "$1" --runs "$2" --eval-frames "$KF" --eval-gt "$KFVGT" --out "$3" \
    >> "$R/rescore.log" 2>&1 || { tail -20 "$R/rescore.log" >&2; exit 1; }
  test "$(wc -l < "$3")" -eq "$(wc -l < "$1")" || { echo "$3: row count differs from $1" >&2; exit 1; }
}
PCFG=$(cfg_of "$PIN_LIGHT"); RCFG=$(cfg_of 0.5)
LK=$RES/d25_gate_lk.csv; D10=$RES/d25_gate_d10.csv; D10R=$RES/d25_gate_d10_05.csv
D10ARGS="--tracker light --light-dets $LDETS --carrier-config $PCFG --schedules stride12"
D10RARGS="--tracker light --light-dets $LDETS --carrier-config $RCFG --schedules stride12"
run_arm $R/lk_A $LK $((N * 20)) --tracker lk --schedules stride8 stride12
run_arm $R/lk_B $C/d25_gate_lk_B.csv $((N * 20)) --tracker lk --schedules stride8 stride12
scripts/ab_check.sh $LK $C/d25_gate_lk_B.csv $R/lk_A $R/lk_B
run_arm $R/d10_A $D10 $((N * 12)) $D10ARGS
run_arm $R/d10_B $C/d25_gate_d10_B.csv $((N * 12)) $D10ARGS
scripts/ab_check.sh $D10 $C/d25_gate_d10_B.csv $R/d10_A $R/d10_B
ARMS="lk:-:d25_gate_lk d10:$PCFG:d25_gate_d10"
if [ "$PIN_LIGHT" != 0.5 ]; then
  run_arm $R/d10r_A $D10R $((N * 12)) $D10RARGS
  run_arm $R/d10r_B $C/d25_gate_d10_05_B.csv $((N * 12)) $D10RARGS
  scripts/ab_check.sh $D10R $C/d25_gate_d10_05_B.csv $R/d10r_A $R/d10r_B
  ARMS="$ARMS d10r:$RCFG:d25_gate_d10_05"
fi
SPECS=()
for arm in $ARMS; do   # <run dir stem>:<config or ->:<csv name>
  IFS=: read -r stem cfg name <<< "$arm"
  rescore "$RES/$name.csv" "$R/${stem}_A" "$RES/${name}_vis.csv"
  rescore "$C/${name}_B.csv" "$R/${stem}_B" "$C/${name}_B_vis.csv"
  scripts/ab_check.sh "$RES/${name}_vis.csv" "$C/${name}_B_vis.csv"
  trk=light; cs=-
  if [ "$cfg" = - ]; then trk=lk; else cs=$(sha256sum "$cfg" | cut -d' ' -f1); fi
  SPECS+=("$RES/$name.csv|$trk|$cs|$KFGT|-" "$C/${name}_B.csv|$trk|$cs|$KFGT|-"
          "$RES/${name}_vis.csv|$trk|$cs|$KFVGT|$RES/$name.csv" "$C/${name}_B_vis.csv|$trk|$cs|$KFVGT|$C/${name}_B.csv")
done
KFSHA=$(sha256sum "$KF" | cut -d' ' -f1)
$PY -c 'import hashlib,json,sys
det, n = float(sys.argv[1]), int(sys.argv[2])
def man(p): return {l.split()[1].rsplit("/", 1)[1][:-4]: l.split()[0] for l in open(p) if l.strip()}
def tree(p, pre):   # {uid: sha} of the "<sha>  <pre>/<uid>/gt/gt.txt" lines
    out = {}
    for l in open(p):
        if len(l.split()) == 2 and l.split()[1].startswith(pre + "/") and l.split()[1].endswith("/gt/gt.txt"):
            out[l.split()[1][len(pre) + 1:-len("/gt/gt.txt")]] = l.split()[0]
    return out
rt, light, kf, kfwant, head, gtman = man(sys.argv[3]), man(sys.argv[4]), *sys.argv[5:9]
ok = len(rt) == n and len(light) == n and kf == kfwant and len(head) == 40
for spec in sys.argv[9:]:
    path, trk, cfg, pre, src = spec.split("|")
    m, gt = json.load(open(path + ".meta.json")), tree(gtman, pre)
    good = (len(gt) == n and m.get("tracker") == trk and m.get("det_score") == det and m.get("dets_sha256") == rt
            and m.get("eval_frames_sha256") == kf and m.get("eval_gt_sha256") == gt and m.get("git_commit") == head)
    if trk == "light":
        good = good and m.get("carrier_config_sha256") == cfg and m.get("light_dets_sha256") == light
    if src != "-":
        good = (good and m.get("rescored_from") == hashlib.sha256(open(src, "rb").read()).hexdigest()
                and m.get("rescore_git_commit") == head)
    if not good:
        print(path + ": meta differs", file=sys.stderr)
    ok = ok and good
sys.exit(0 if ok else 1)' "$DET" "$N" "$MAN" "$LMAN" "$KFSHA" "$KFWANT" "$HEAD0" "$GTMAN" "${SPECS[@]}" \
  || { echo "meta mismatch (det_score $DET, dets_sha256 = $MAN, tracker, carrier_config_sha256 = the arm's config," \
         "light_dets_sha256 = $LMAN, eval_frames_sha256 = sha256 of $KF = its $GTMAN line, eval_gt_sha256 = the" \
         "$KFGT / $KFVGT lines of $GTMAN, rescored_from = the source CSV, git_commit = $HEAD0)" >&2; exit 6; }
for s in "${SPECS[@]}"; do sha256sum "${s%%|*}"; done
echo "d25 gate: A == B ($(echo $ARMS | wc -w) arms amodal and visible, PIN_LIGHT $PIN_LIGHT, $N uids); git commit $HEAD0"
