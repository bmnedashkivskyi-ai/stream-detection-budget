# Sourced by scripts/d18_mot17.sh (and by tests/test_d18_scripts.py). Defines pin_guard18 only.
# pin_guard18 LEDGER CONFIG ATTEMPT_CSV: succeeds (0, prints one line) only if
#   - CONFIG and ATTEMPT_CSV.meta.json exist (else returns 2),
#   - LEDGER has exactly one heading line "## ... · Ruling · ...pinned for G-0041" (the pin Ruling),
#   - that entry (heading to the next "## ") quotes CONFIG's sha256 and the attempt meta's
#     git_commit (a 40-hex run not inside a longer hex run),
#   - the attempt meta's carrier_config_sha256 equals CONFIG's sha256,
#   - that commit exists and sdb/ at HEAD differs from it at most in sdb/gate_stats.py (the D18 gate
#     modes; track.py (lights carrier) and run_schedules are the pinned ones).
# Any other failure returns 5 with a message on stderr. It reads the git repository of the cwd.
# The paths are arguments: scripts/d18_mot17.sh passes research/LEDGER.md, configs/d18_attemptNN.json
# and results/d18_dev_attemptNN.csv written out.
pin_guard18() {
  local ledger=$1 cfg=$2 att=$3 pin='^## .* · Ruling · .*pinned for G-0041'
  test -f "$cfg" || { echo "config $cfg missing" >&2; return 2; }
  test -f "$att.meta.json" || { echo "attempt meta $att.meta.json missing" >&2; return 2; }
  grep -qE "$pin" "$ledger" \
    || { echo "no pin Ruling ('## ... · Ruling · ...pinned for G-0041') in $ledger; refusing to run on MOT17" >&2; return 5; }
  local npin; npin=$(grep -cE "$pin" "$ledger")
  [ "$npin" -eq 1 ] \
    || { echo "$npin pin Ruling headings ('## ... · Ruling · ...pinned for G-0041') in $ledger; exactly one required" >&2; return 5; }
  local csha entry pinc msha
  csha=$(sha256sum "$cfg" | cut -d' ' -f1)
  pinc=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get("git_commit", ""))' "$att.meta.json") \
    || { echo "cannot read git_commit from $att.meta.json" >&2; return 5; }
  msha=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get("carrier_config_sha256", ""))' "$att.meta.json") \
    || { echo "cannot read carrier_config_sha256 from $att.meta.json" >&2; return 5; }
  [[ "$pinc" =~ ^[0-9a-f]{40}$ ]] \
    || { echo "git_commit '$pinc' in $att.meta.json is not a 40-hex commit" >&2; return 5; }
  [ "$msha" = "$csha" ] \
    || { echo "carrier_config_sha256 $msha in $att.meta.json != sha256 $csha of $cfg" >&2; return 5; }
  entry=$(awk -v pin="$pin" '/^## /{p=($0 ~ pin)} p' "$ledger")
  grep -q "$csha" <<<"$entry" \
    || { echo "sha256 $csha of $cfg is not quoted in the pin Ruling entry of $ledger" >&2; return 5; }
  local rest; rest=$(sed "s/$csha//g" <<<"$entry")
  grep -qE "(^|[^0-9a-f])$pinc($|[^0-9a-f])" <<<"$rest" \
    || { echo "the pin Ruling entry does not quote the attempt's git_commit $pinc" >&2; return 5; }
  git rev-parse --verify -q "$pinc^{commit}" >/dev/null \
    || { echo "attempt commit $pinc not found" >&2; return 5; }
  git diff --quiet "$pinc" HEAD -- sdb ':(exclude)sdb/gate_stats.py' \
    || { echo "sdb/ differs from the attempt commit $pinc (beyond sdb/gate_stats.py)" >&2; return 5; }
  echo "config $cfg sha256 $csha (quoted in the pin Ruling, = $att meta), attempt commit $pinc (quoted; sdb/ at HEAD differs at most in gate_stats.py)"
}
