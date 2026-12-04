#!/usr/bin/env bash
# D21 gate run (G-0049): live end-to-end time per frame of D10 (light carrier, stride 12) and LK (stride 8), plus
# the report arms LK stride 4, 12, 1, on DanceTrack train2 (20 sequences), phase 0, one process (sdb.e2e_time).
# Refuses to run unless research/LEDGER.md has the heading "Gate-committed · G-0049" and sdb/ and configs/ are
# clean; no train2 cache is read and no run starts before that. Before the run every runs/dets/train2/*.npz and
# runs/dets_light/train2/*.npz is checked against data_manifest/README.md (one "<sha256>  <path>" line each).
# The D20 phase-0 tracker files runs/d20_train2/d10_A/stride12_p0 and runs/d20_train2/lk8_A/stride8_p0 (20 files
# each) are the references: a tracker output that differs by one byte stops the run.
#   results/d21_e2e_time.csv   20 x (3 + 3 + 3) = 180 rows; meta in results/d21_e2e_time.csv.meta.json
# Prints no metric value. D21_RESUME=1 after a crash passes --resume.
# D21_SMOKE=1: harness check on train1 dev sequences dancetrack0006 dancetrack0008 (caches runs/dets/train1,
#   runs/dets_light/train1, --limit 200, no references), output runs/scratch/d21_smoke.csv; no guard, no gate data.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -X faulthandler"
if [ "${D21_SMOKE:-}" = 1 ]; then
  mkdir -p runs/scratch
  OUT=runs/scratch/d21_smoke.csv
  taskset -c 0-6,8-11 $PY -m sdb.e2e_time --data data/dancetrack/train1 --seqs dancetrack0006 dancetrack0008 \
    --dets runs/dets/train1 --light-dets runs/dets_light/train1 --carrier-config configs/d10_attempt01.json \
    --limit 200 --out "$OUT"
  test "$(($(wc -l < "$OUT")-1))" -eq 18 || { echo "$OUT: expected 18 rows (2 sequences x 9)" >&2; exit 1; }
  echo "d21 smoke: 18 rows"
  exit 0
fi
grep -qE "^## .*Gate-committed · G-0049" research/LEDGER.md \
  || { echo "research/LEDGER.md has no 'Gate-committed · G-0049' heading; refusing" >&2; exit 5; }
git diff --quiet HEAD -- sdb configs && [ -z "$(git status --porcelain -- sdb configs)" ] \
  || { echo "sdb/ or configs/ dirty; commit first" >&2; exit 5; }
echo "HEAD $(git rev-parse HEAD)"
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
REF10=runs/d20_train2/d10_A/stride12_p0
REF8=runs/d20_train2/lk8_A/stride8_p0
for d in $REF10 $REF8; do
  for q in $SEQS; do
    test -f "$d/$q.txt" || { echo "$d/$q.txt missing" >&2; exit 8; }
  done
  [ "$(ls "$d" | wc -l)" -eq 20 ] || { echo "$d must hold exactly 20 files" >&2; exit 8; }
done
OUT=results/d21_e2e_time.csv
R=""
if [ "${D21_RESUME:-}" = 1 ]; then echo "resume $OUT" >&2; R=--resume; fi
taskset -c 0-6,8-11 $PY -m sdb.e2e_time --data data/dancetrack/train2 --seqs $SEQS \
  --dets runs/dets/train2 --light-dets runs/dets_light/train2 --carrier-config configs/d10_attempt01.json \
  --ref-d10 $REF10 --ref-lk8 $REF8 --out "$OUT" $R
test "$(($(wc -l < "$OUT")-1))" -eq 180 || { echo "$OUT: expected 180 rows (20 sequences x (3 + 3 + 3))" >&2; exit 1; }
sha256sum "$OUT"
echo "d21 train2: 180 rows, checks (a)-(c) passed; git commit $(git rev-parse HEAD)"
