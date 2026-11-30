#!/usr/bin/env bash
# D18 MOT17 gate run (G-0041, G-0042, G-0044): the pinned lights attempt (configs/d18_attemptNN.json,
# stride12, 12 phases) against LK stride8 (8 phases) on the 7 MOT17 train sequences (second use), each
# arm run twice (A, B) with A == B required. Refuses to run unless research/LEDGER.md has a line
# starting "## ... · Ruling · ...pinned for G-0041" whose entry quotes the config's sha256 and the dev
# attempt's git_commit (results/d18_dev_attemptNN.csv.meta.json), and sdb/ at HEAD equals that commit's
# except sdb/gate_stats.py (scripts/d18_pin_guard.sh); no tracker runs on MOT17 and no MOT17 cache is
# read before it.
#   results/d18_mot17_lights.csv  lights stride12, the pinned config   7 x 12 = 84 rows (+ .timing.json)
#   results/d18_mot17_lk8.csv     lk stride8                           7 x 8  = 56 rows
#   results/d18_mot17_cache_ms.csv  seq, expensive_ms, light_ms: per sequence the mean ms_per_frame of
#     runs/dets/mot17_train/SEQ.npz and runs/dets_light/mot17_train/SEQ.npz, frame 1 excluded (G-0044
#     file (4)); written only after the pin guard and the sha256 check below have passed.
# Before any run the MOT17 cache files are checked against data_manifest/README.md, which must hold,
# for each of the 7 sequences, exactly one line "<sha256>  runs/dets/mot17_train/MOT17-NN.npz" and one
# line "<sha256>  runs/dets_light/mot17_train/MOT17-NN.npz" (sha256sum output format, two spaces; as
# printed by scripts/d16_caches.sh). Prints no metric value.
# Usage: scripts/d18_mot17.sh NN   (the pinned attempt number)
# D18_RESUME=1 after a crash: every pass that has <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume; a pass without state starts fresh.
set -euo pipefail
cd "$(dirname "$0")/.."
NN=${1:?usage: scripts/d18_mot17.sh NN}
[[ "$NN" =~ ^[0-9][0-9]$ ]] || { echo "NN must be two digits, got '$NN'" >&2; exit 2; }
. scripts/d18_pin_guard.sh
pin_guard18 research/LEDGER.md configs/d18_attempt$NN.json results/d18_dev_attempt$NN.csv || exit $?
git diff --quiet HEAD -- sdb scripts configs \
  || { echo "tracked changes in sdb/ scripts/ configs/ vs HEAD; commit first" >&2; exit 5; }
test -z "$(git status --porcelain -- sdb scripts configs)" \
  || { echo "untracked or modified files in sdb/ scripts/ configs/ (git status --porcelain); commit or remove first" >&2; exit 5; }
echo "HEAD $(git rev-parse HEAD)"
LIGHTSHA=$(sha256sum configs/d18_attempt$NN.json | cut -d' ' -f1)
PY=".venv/bin/python -X faulthandler"
SEQS="MOT17-02 MOT17-04 MOT17-05 MOT17-09 MOT17-10 MOT17-11 MOT17-13"
[ "$(ls data/mot17/train | LC_ALL=C sort | tr '\n' ' ')" = "$SEQS " ] \
  || { echo "data/mot17/train must hold exactly $SEQS (scripts/mot17_prepare.sh)" >&2; exit 4; }
DETS=runs/dets/mot17_train; LIGHT=runs/dets_light/mot17_train
manifest_check() { # $1 manifest, $2... cache dirs: each <dir>/<seq>.npz has exactly one matching line
  local man=$1 d q n want got
  shift
  for d in "$@"; do
    for q in $SEQS; do
      test -f "$d/$q.npz" || { echo "$d/$q.npz missing (scripts/d16_caches.sh)" >&2; return 7; }
      n=$(grep -cE "^[0-9a-f]{64}  $d/$q\.npz\$" "$man" || true)
      [ "$n" -eq 1 ] || { echo "$man: $n lines '<sha256>  $d/$q.npz', exactly one required" >&2; return 7; }
      want=$(grep -E "^[0-9a-f]{64}  $d/$q\.npz\$" "$man" | cut -c1-64)
      got=$(sha256sum "$d/$q.npz" | cut -c1-64)
      [ "$want" = "$got" ] || { echo "$d/$q.npz sha256 $got != $want in $man (before any run)" >&2; return 7; }
    done
  done
}
manifest_check data_manifest/README.md $DETS $LIGHT || exit $?
echo "MOT17 caches $DETS, $LIGHT: sha256 = data_manifest/README.md"
write_cache_ms() { # $1 out csv, $2 expensive cache dir, $3 light cache dir; frame 1 excluded
  $PY -I -c '
import sys
import numpy as np
out, dets, light = sys.argv[1:4]
rows = ["seq,expensive_ms,light_ms"]
for q in sys.argv[4:]:
    v = []
    for d in (dets, light):
        with np.load(f"{d}/{q}.npz") as z:
            v.append(float(np.mean(np.asarray(z["ms_per_frame"], np.float64)[1:])))
    rows.append(f"{q},{v[0]!r},{v[1]!r}")
open(out, "w").write("\n".join(rows) + "\n")
' "$@"
}
write_cache_ms results/d18_mot17_cache_ms.csv $DETS $LIGHT $SEQS
echo "wrote results/d18_mot17_cache_ms.csv"
C=runs/d18_mot17/check; mkdir -p $C
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D18_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run_arm() { # $1 runs dir, $2 out csv, $3 schedule, $4 expected rows, $5... tracker arguments
  local runs=$1 out=$2 sched=$3 rows=$4 R
  shift 4
  R=$(resume_flag "$runs")
  taskset -c 0-6,8-11 $PY -m sdb.run_schedules --data data/mot17/train --dets $DETS --seqs $SEQS \
    "$@" --schedules "$sched" --runs "$runs" --out "$out" --workers 4 $R >> "$runs.log" 2>&1 \
    || { tail -20 "$runs.log" >&2; exit 1; }
  test "$(($(wc -l < "$out")-1))" -eq "$rows" \
    || { echo "$out: expected $rows rows (7 sequences x phases)" >&2; exit 1; }
}
LK8=results/d18_mot17_lk8.csv; LIGHTS=results/d18_mot17_lights.csv
run_arm runs/d18_mot17/lk8_A $LK8 stride8 56 --tracker lk
run_arm runs/d18_mot17/lk8_B $C/d18_mot17_lk8_B.csv stride8 56 --tracker lk
run_arm runs/d18_mot17/lights_A $LIGHTS stride12 84 --tracker lights --carrier-config configs/d18_attempt$NN.json --light-dets $LIGHT
run_arm runs/d18_mot17/lights_B $C/d18_mot17_lights_B.csv stride12 84 --tracker lights --carrier-config configs/d18_attempt$NN.json --light-dets $LIGHT
$PY -c 'import json,sys; m=[json.load(open(p+".meta.json")) for p in sys.argv[1:5]]; ok=all(x["tracker"]=="lk" for x in m[:2]) and all(x["tracker"]=="lights" and x["carrier_config_sha256"]==sys.argv[5] for x in m[2:]) and all(x["dets_sha256"]==m[0]["dets_sha256"] for x in m) and m[2]["light_dets_sha256"]==m[3]["light_dets_sha256"]; sys.exit(0 if ok else 1)' \
  $LK8 $C/d18_mot17_lk8_B.csv $LIGHTS $C/d18_mot17_lights_B.csv $LIGHTSHA \
  || { echo "meta mismatch (tracker, carrier_config_sha256, dets_sha256 across the four, light_dets_sha256 across lights A/B)" >&2; exit 6; }
scripts/ab_check.sh $LK8 $C/d18_mot17_lk8_B.csv runs/d18_mot17/lk8_A runs/d18_mot17/lk8_B
scripts/ab_check.sh $LIGHTS $C/d18_mot17_lights_B.csv runs/d18_mot17/lights_A runs/d18_mot17/lights_B
sha256sum $LK8 $LIGHTS $C/d18_mot17_lk8_B.csv $C/d18_mot17_lights_B.csv results/d18_mot17_cache_ms.csv
echo "d18 MOT17: A == B (both arms); git commit $(git rev-parse HEAD)"
