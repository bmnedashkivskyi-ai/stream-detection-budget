# Research Ledger — stream-detection-budget

Append-only. Never edit or delete an entry; correct it with a new entry
that references the old one. Format: draft v0 (spec §4.2).

Kinds: Ruling · Gate-committed · Gate-evaluated · Override ·
Direction-opened · Direction-closed · Parked-finding ·
Goal-opened · Concept-review · Goal-closed

<!-- entry template
## YYYY-MM-DD · <Kind> · <short title>
- Decision: <one line>
- Why: <reasoning>
- Cost if wrong: <what breaks, how it would be noticed>
- Evidence: <file path / commit / gate id>
  (Gate-committed: exactly the line printed by the research-gate skill's
   `gate_check.py record` command,
   i.e. `- Evidence: research/gates/<id>.toml @ <commit> sha256:<hex>`)
- Source: <plan ledger line or conversation, if promoted>
-->
