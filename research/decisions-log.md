# Decisions log — orchestrator calls under the owner's delegation

Every design or process call the orchestrator makes on its own (Ledger
Ruling 2026-11-05 "Owner delegates closable design calls to the
orchestrator"). One row per call; owner decisions stay in the Ledger.
Columns: ID, date, scope, decision, alternatives considered, why,
how it would show up if wrong.

| ID | Date | Scope | Decision | Alternatives | Why | Signal if wrong |
|---|---|---|---|---|---|---|
| OC-001 | 2026-11-05 | process | Do not re-run the H2 CPU stability test after the BIOS/microcode update; keep duplicate runs (≤ 4 workers). | Re-run H2 now (a few CPU minutes). | A clean pass would not prove stability (microcode does not repair prior degradation), and the duplicate-run Ruling stays either way, so the test cannot change what is done. Owner chose to return to design. | Duplicate runs disagree or crash; logged in process-log Lost compute. |
