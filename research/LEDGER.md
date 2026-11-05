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

## 2026-11-05 · Ruling · Practice selection for stream-detection-budget
- Decision: Adopt practices 1 (design before plan), 2 (pre-committed gates), 3 (cheap before expensive), 4 (unspent data), 5 (iteration budgets), 8 (independent recomputation), 9 (results critique), 10 (claim audit), 11 (decision ledger), 12 (long jobs and resources), 13 (measuring the process). Minimal: 7 (plan code is a draft), following its "Minimal version without the plugin". Skip: 6 (parallel variants), on the stated condition that the confidence-triggered rule and the fixed-stride baseline are each one configuration fixed in advance; any sweep of variants (e.g. several confidence thresholds compared by result) needs a new Ruling that adopts 6 first.
- Why: The claim is a comparison (triggered detection vs a fixed stride at equal average cost) where the bar and the operating point could drift after the data is seen; detector runs over MOT video are GPU jobs long enough to lose; off-the-shelf detector/tracker code is called, so its signatures are read, but nothing is patched in depth.
- Cost if wrong: If 6 is skipped while thresholds are in practice tuned on results, the reported comparison is a hidden best-of-N; noticed when more than one configuration of a rule reaches a gate. If 7 is too light, a wrapper binds to a wrong API and runs produce wrong outputs; noticed by recomputation (8) or a failed smoke test.
- Evidence: /home/consul/prjs/research-methodology/playbook/README.md (selection table)
- Source: conversation 2026-11-05: the owner accepted the proposal ("погоджуй пропозицію") in which 1–5, 8–13 were adopted, 7 minimal, 6 skipped if each rule is one pre-specified configuration.
