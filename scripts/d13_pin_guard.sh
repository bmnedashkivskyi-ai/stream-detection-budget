# Sourced by scripts/d13_val.sh (and by tests/test_d13_scripts.py). Defines pin_guard only.
# pin_guard LEDGER CONFIG: succeeds (0, prints one line) only if
#   - CONFIG exists (else returns 2),
#   - LEDGER has a heading line "## ... · Ruling · ...pinned for G-0026" (the pin Ruling),
#   - that entry (heading to the next "## ") quotes CONFIG's sha256 and a 40-hex git commit,
#   - that commit exists and its sdb/ tree equals HEAD's sdb/ tree (OC-108).
# Any other failure returns 5 with a message on stderr. It reads the git repository of the cwd.
# The ledger path is an argument: scripts/d13_val.sh passes research/LEDGER.md as a literal.
pin_guard() {
  local ledger=$1 cfg=$2 pin='^## .* · Ruling · .*pinned for G-0026'
  grep -qE "$pin" "$ledger" \
    || { echo "no pin Ruling ('## ... · Ruling · ...pinned for G-0026') in $ledger; refusing to touch val" >&2; return 5; }
  test -f "$cfg" || { echo "config $cfg missing" >&2; return 2; }
  local csha entry pinc pin_tree head_tree
  csha=$(sha256sum "$cfg" | cut -d' ' -f1)
  entry=$(awk -v pin="$pin" '/^## /{p=($0 ~ pin)} p' "$ledger")
  echo "$entry" | grep -q "$csha" \
    || { echo "sha256 $csha of $cfg is not quoted in the pin Ruling entry of $ledger" >&2; return 5; }
  pinc=$(echo "$entry" | sed "s/$csha//g" | grep -oE '(^|[^0-9a-f])[0-9a-f]{40}($|[^0-9a-f])' | head -1 | grep -oE '[0-9a-f]{40}' || true)
  [ -n "$pinc" ] \
    || { echo "the pin Ruling entry quotes no 40-hex git commit (the dev attempt's git_commit)" >&2; return 5; }
  pin_tree=$(git rev-parse "$pinc:sdb" 2>/dev/null) \
    || { echo "pinned commit $pinc not found or has no sdb/" >&2; return 5; }
  head_tree=$(git rev-parse HEAD:sdb)
  [ "$pin_tree" = "$head_tree" ] \
    || { echo "sdb/ differs from the pinned commit: $pinc:sdb = $pin_tree, HEAD:sdb = $head_tree" >&2; return 5; }
  echo "config $cfg sha256 $csha (quoted in the pin Ruling), pinned commit $pinc (same sdb/ tree as HEAD)"
}
