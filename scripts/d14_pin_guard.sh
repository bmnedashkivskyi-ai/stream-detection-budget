# Sourced by scripts/d14_val.sh (and by tests/test_d14_scripts.py). Defines pin_guard14 only.
# pin_guard14 LEDGER CONFIG [COMMIT]: succeeds (0, prints one line) only if
#   - CONFIG exists (else returns 2),
#   - LEDGER has a heading line "## ... · Ruling · ...pinned for G-0029" (the pin Ruling),
#   - that entry (heading to the next "## ") quotes CONFIG's sha256 and the pinned 40-hex git commit,
#   - that commit exists and sdb/ at HEAD differs from it at most in sdb/gate_stats.py (the D14
#     gate modes; the trackers and run_schedules are the pinned ones).
# Any other failure returns 5 with a message on stderr. It reads the git repository of the cwd.
# The ledger path is an argument: scripts/d14_val.sh passes research/LEDGER.md as a literal.
# COMMIT defaults to the D13 attempt-01 commit; scripts/d14_val.sh passes no third argument
# (the argument exists so that tests/test_d14_scripts.py can use a fixture repository).
PIN14_COMMIT=ac681d10e803004711d53dd950a0dd6f86cd168e
pin_guard14() {
  local ledger=$1 cfg=$2 pinc=${3:-$PIN14_COMMIT} pin='^## .* · Ruling · .*pinned for G-0029'
  grep -qE "$pin" "$ledger" \
    || { echo "no pin Ruling ('## ... · Ruling · ...pinned for G-0029') in $ledger; refusing to touch val" >&2; return 5; }
  test -f "$cfg" || { echo "config $cfg missing" >&2; return 2; }
  local csha entry
  csha=$(sha256sum "$cfg" | cut -d' ' -f1)
  entry=$(awk -v pin="$pin" '/^## /{p=($0 ~ pin)} p' "$ledger")
  grep -q "$csha" <<<"$entry" \
    || { echo "sha256 $csha of $cfg is not quoted in the pin Ruling entry of $ledger" >&2; return 5; }
  local rest; rest=$(sed "s/$csha//g" <<<"$entry")
  grep -qE "(^|[^0-9a-f])$pinc($|[^0-9a-f])" <<<"$rest" \
    || { echo "the pin Ruling entry does not quote the pinned 40-hex git commit $pinc" >&2; return 5; }
  git rev-parse --verify -q "$pinc^{commit}" >/dev/null \
    || { echo "pinned commit $pinc not found" >&2; return 5; }
  git diff --quiet "$pinc" HEAD -- sdb ':(exclude)sdb/gate_stats.py' \
    || { echo "sdb/ differs from the pinned commit $pinc (beyond sdb/gate_stats.py)" >&2; return 5; }
  echo "config $cfg sha256 $csha (quoted in the pin Ruling), pinned commit $pinc (sdb/ at HEAD differs at most in gate_stats.py)"
}
