#!/usr/bin/env bash
# D17 MOT17 gate run (G-0038, G-0039, G-0040): both arms, the D10 light carrier
# (configs/d10_attempt01.json) and the pinned sotg attempt (configs/d17_attemptNN.json), on the 7 MOT17
# train sequences (first use), stride 12, each run twice (A, B) with A == B required. Refuses to run
# unless research/LEDGER.md has a line starting "## ... · Ruling · ...pinned for G-0038" whose entry
# quotes the config's sha256 and the dev attempt's git_commit (results/d17_dev_attemptNN.csv.meta.json),
# and sdb/ at HEAD equals that commit's except sdb/gate_stats.py (scripts/d17_pin_guard.sh); no tracker
# runs on MOT17 before it.
#   results/d17_mot17_d10.csv   light stride12, configs/d10_attempt01.json   7 x 12 = 84 rows
#   results/d17_mot17_sotg.csv  sotg stride12, the pinned config             84 rows
# Before any run the MOT17 cache files are checked against data_manifest/README.md, which must hold,
# for each of the 7 sequences, exactly one line "<sha256>  runs/dets/mot17_train/MOT17-NN.npz" and one
# line "<sha256>  runs/dets_light/mot17_train/MOT17-NN.npz" (sha256sum output format, two spaces; as
# printed by scripts/d16_caches.sh). Prints no metric value.
# Usage: scripts/d17_mot17.sh NN   (the pinned attempt number)
# D17_RESUME=1 after a crash: every pass that has <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume; a pass without state starts fresh.
set -euo pipefail
cd "$(dirname "$0")/.."
NN=${1:?usage: scripts/d17_mot17.sh NN}
[[ "$NN" =~ ^[0-9][0-9]$ ]] || { echo "NN must be two digits, got '$NN'" >&2; exit 2; }
. scripts/d17_pin_guard.sh
pin_guard17 research/LEDGER.md configs/d17_attempt$NN.json results/d17_dev_attempt$NN.csv || exit $?
git diff --quiet HEAD -- sdb scripts configs \
  || { echo "tracked changes in sdb/ scripts/ configs/ vs HEAD; commit first" >&2; exit 5; }
test -z "$(git status --porcelain -- sdb scripts configs)" \
  || { echo "untracked or modified files in sdb/ scripts/ configs/ (git status --porcelain); commit or remove first" >&2; exit 5; }
echo "HEAD $(git rev-parse HEAD)"
D10SHA=$(sha256sum configs/d10_attempt01.json | cut -d' ' -f1)
SOTGSHA=$(sha256sum configs/d17_attempt$NN.json | cut -d' ' -f1)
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
C=runs/d17_mot17/check; mkdir -p $C
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D17_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run_arm() { # $1 runs dir, $2 out csv, $3... tracker arguments
  local runs=$1 out=$2 R
  shift 2
  R=$(resume_flag "$runs")
  taskset -c 0-6,8-11 $PY -m sdb.run_schedules --data data/mot17/train --dets $DETS --seqs $SEQS \
    "$@" --schedules stride12 --runs "$runs" --out "$out" --workers 4 $R >> "$runs.log" 2>&1 \
    || { tail -20 "$runs.log" >&2; exit 1; }
  test "$(($(wc -l < "$out")-1))" -eq 84 \
    || { echo "$out: expected 84 rows (7 sequences x 12 phases)" >&2; exit 1; }
}
D10=results/d17_mot17_d10.csv; SOTG=results/d17_mot17_sotg.csv
run_arm runs/d17_mot17/d10_A $D10 --tracker light --carrier-config configs/d10_attempt01.json --light-dets $LIGHT
run_arm runs/d17_mot17/d10_B $C/d17_mot17_d10_B.csv --tracker light --carrier-config configs/d10_attempt01.json --light-dets $LIGHT
run_arm runs/d17_mot17/sotg_A $SOTG --tracker sotg --carrier-config configs/d17_attempt$NN.json
run_arm runs/d17_mot17/sotg_B $C/d17_mot17_sotg_B.csv --tracker sotg --carrier-config configs/d17_attempt$NN.json
$PY -c 'import json,sys; m=[json.load(open(p+".meta.json")) for p in sys.argv[1:5]]; ok=all(x["tracker"]=="light" and x["carrier_config_sha256"]==sys.argv[5] for x in m[:2]) and all(x["tracker"]=="sotg" and x["carrier_config_sha256"]==sys.argv[6] for x in m[2:]) and all(x["dets_sha256"]==m[0]["dets_sha256"] for x in m) and m[0]["light_dets_sha256"]==m[1]["light_dets_sha256"]; sys.exit(0 if ok else 1)' \
  $D10 $C/d17_mot17_d10_B.csv $SOTG $C/d17_mot17_sotg_B.csv $D10SHA $SOTGSHA \
  || { echo "meta mismatch (tracker, carrier_config_sha256, dets_sha256 across the four, light_dets_sha256 across d10 A/B)" >&2; exit 6; }
scripts/ab_check.sh $D10 $C/d17_mot17_d10_B.csv runs/d17_mot17/d10_A runs/d17_mot17/d10_B
scripts/ab_check.sh $SOTG $C/d17_mot17_sotg_B.csv runs/d17_mot17/sotg_A runs/d17_mot17/sotg_B
sha256sum $D10 $SOTG $C/d17_mot17_d10_B.csv $C/d17_mot17_sotg_B.csv
echo "d17 MOT17: A == B (both arms); git commit $(git rev-parse HEAD)"
