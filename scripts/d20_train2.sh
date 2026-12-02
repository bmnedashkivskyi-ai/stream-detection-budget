#!/usr/bin/env bash
# D20 gate run (G-0047, G-0048) on DanceTrack train2 (20 sequences, first use): LK stride8 (8 phases) and the
# D10 light carrier stride12 (12 phases, configs/d10_attempt01.json), each arm run twice (A, B) with A == B
# required (CSV and tracker files), one pass at a time, in this order: lk8_A, lk8_B, d10_A, d10_B.
# Refuses to run unless research/LEDGER.md has the headings "Gate-committed · G-0047" and
# "Gate-committed · G-0048" and sdb/ is clean; no train2 cache is read and no run starts before that. Before
# any run every runs/dets/train2/*.npz and runs/dets_light/train2/*.npz is checked against data_manifest/README.md,
# which must hold exactly one line "<sha256>  runs/dets/train2/<seq>.npz" and one
# "<sha256>  runs/dets_light/train2/<seq>.npz" per sequence (sha256sum output format, two spaces).
#   results/d20_train2_lk8.csv   lk stride8      20 x 8  = 160 rows (B copy in runs/d20_train2/check/)
#   results/d20_train2_d10.csv   light stride12  20 x 12 = 240 rows (B copy in runs/d20_train2/check/)
# A mismatch (rows, meta, A != B) exits non-zero. Prints no metric value.
# D20_RESUME=1 after a crash: every pass that has <runs>.state/fingerprint.json is resumed with
#   run_schedules --resume; a pass without state starts fresh.
set -euo pipefail
cd "$(dirname "$0")/.."
for g in G-0047 G-0048; do
  grep -qE "^## .*Gate-committed · $g" research/LEDGER.md \
    || { echo "research/LEDGER.md has no 'Gate-committed · $g' heading; refusing" >&2; exit 5; }
done
git diff --quiet HEAD -- sdb configs && [ -z "$(git status --porcelain -- sdb configs)" ] \
  || { echo "sdb/ or configs/ dirty; commit first" >&2; exit 5; }
echo "HEAD $(git rev-parse HEAD)"
PY=".venv/bin/python -X faulthandler"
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
manifest_check data_manifest/README.md runs/dets/train2 runs/dets_light/train2 || exit $?
echo "train2 caches runs/dets/train2, runs/dets_light/train2: sha256 = data_manifest/README.md"
C=runs/d20_train2/check; mkdir -p $C
resume_flag() { # $1 runs dir; prints --resume (and keeps the dir) or clears the dir
  if [ "${D20_RESUME:-}" = 1 ] && [ -f "$1.state/fingerprint.json" ]; then
    echo "resume $1" >&2; echo --resume
  else
    rm -rf "${1:?}" "$1.state" "$1.log"
  fi
}
run_arm() { # $1 runs dir, $2 out csv, $3 schedule, $4 expected rows, $5... tracker arguments
  local runs=$1 out=$2 sched=$3 rows=$4 R
  shift 4
  R=$(resume_flag "$runs")
  taskset -c 0-6,8-11 $PY -m sdb.run_schedules --data data/dancetrack/train2 --seqs $SEQS \
    "$@" --schedules "$sched" --runs "$runs" --out "$out" --workers 4 $R >> "$runs.log" 2>&1 \
    || { tail -20 "$runs.log" >&2; exit 1; }
  test "$(($(wc -l < "$out")-1))" -eq "$rows" \
    || { echo "$out: expected $rows rows (20 sequences x phases)" >&2; exit 1; }
}
LK8=results/d20_train2_lk8.csv; D10=results/d20_train2_d10.csv
run_arm runs/d20_train2/lk8_A $LK8 stride8 160 --tracker lk --dets runs/dets/train2
run_arm runs/d20_train2/lk8_B $C/d20_train2_lk8_B.csv stride8 160 --tracker lk --dets runs/dets/train2
run_arm runs/d20_train2/d10_A $D10 stride12 240 --tracker light --dets runs/dets/train2 --light-dets runs/dets_light/train2 --carrier-config configs/d10_attempt01.json
run_arm runs/d20_train2/d10_B $C/d20_train2_d10_B.csv stride12 240 --tracker light --dets runs/dets/train2 --light-dets runs/dets_light/train2 --carrier-config configs/d10_attempt01.json
CFGSHA=$(sha256sum configs/d10_attempt01.json | cut -d' ' -f1)
$PY -c 'import json,sys; m=[json.load(open(p+".meta.json")) for p in sys.argv[1:5]]; ok=all(x["tracker"]=="lk" for x in m[:2]) and all(x["tracker"]=="light" and x["carrier_config_sha256"]==sys.argv[5] for x in m[2:]) and all(x["dets_sha256"]==m[0]["dets_sha256"] for x in m) and m[2]["light_dets_sha256"]==m[3]["light_dets_sha256"]; sys.exit(0 if ok else 1)' \
  $LK8 $C/d20_train2_lk8_B.csv $D10 $C/d20_train2_d10_B.csv $CFGSHA \
  || { echo "meta mismatch (tracker, carrier_config_sha256, dets_sha256 across the four, light_dets_sha256 across d10 A/B)" >&2; exit 6; }
scripts/ab_check.sh $LK8 $C/d20_train2_lk8_B.csv runs/d20_train2/lk8_A runs/d20_train2/lk8_B
scripts/ab_check.sh $D10 $C/d20_train2_d10_B.csv runs/d20_train2/d10_A runs/d20_train2/d10_B
sha256sum $LK8 $D10 $C/d20_train2_lk8_B.csv $C/d20_train2_d10_B.csv
echo "d20 train2: A == B (both arms); git commit $(git rev-parse HEAD)"
