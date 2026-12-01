# Input for the M8 retro (dogfood 3): stream-detection-budget against the watch-list

Date: 2026-12-01. For the author of `docs/retro-dogfood-3.md` in the
research-orchestrator repository (this project cannot write there). Each
item follows /mnt/e/hobby/research-orchestrator/docs/dogfood-3-watchlist.md
and points to the evidence in this repository. It reports what happened,
not research results; for those see research/summary-2026-11-06-goals-01-04.md,
research/summary-2026-11-07-goal-05.md,
research/summary-2026-12-01-goals-06-12.md and
research/summary-2026-12-01-goal-13.md.

## Scale of the run
- 13 Goals, 19 directions (D1–D19), 46 gate files (G-0001..G-0046), all
  between 2026-11-05 and 2026-12-01 (research/LEDGER.md).
- 15 gates evaluated: G-0015, G-0017, G-0018, G-0019, G-0029..G-0034,
  G-0038..G-0040, G-0045, G-0046 (3 failed: G-0015, G-0032, G-0045). One
  gate withdrawn (G-0043).
  The rest stay committed without a result because their direction closed
  on the dev rule first.

## 1. Selection Ruling
Present before the first `Direction-opened`: "2026-11-05 · Ruling ·
Practice selection for stream-detection-budget" (LEDGER line 22) precedes
"2026-11-05 · Direction-opened · D1 …" (line 85). Adopted 1–5, 8–13;
minimal 7; skipped 6 on a stated condition (each rule one pre-specified
configuration).

## 2. Skipped and minimal practices
- **6 (parallel variants), skipped.** It bit as a stop rule, not as a missed
  error: in D1 and D3 the only moves left were threshold tuning by dev
  result, and the skip condition forced a stop-or-adopt decision (process
  log, "Where a skipped practice would have caught something"). Later
  directions changed one setting per attempt under an owner Ruling or an
  orchestrator call (e.g. OC-140, OC-145..OC-148), so no gate saw a hidden
  best-of-N; every outcome note states N.
- **7 (plan code is a draft), minimal.** Reading real signatures caught
  nothing; plan defects were caught by implementers' tests and builder
  checks instead (process log 2026-11-05, D4, D6 rows).

## 3. SessionStart hook and `pending claim-audit` after a restart
Seen live: the Concept-review "Goal 11 after D16" (2026-11-28) left a
`pending claim-audit` line that was still reported by `gate_check.py check`
on 2026-11-30; it was cleared by a scoped
re-audit of the Goal note before any gate was evaluated (Ruling 2026-11-30
"claim-audit: research/goal-11-sot-carrier.md (concept review 1) — clear").
The pending line had not stopped the D17 pin Ruling and the MOT17 run in
between.

## 4. Scoped re-audits (ADR-0025)
Used throughout: briefs with `Scope: re-audit of <diff>; previous findings:
<Ledger heading>`, diff files committed next to the artifact
(`*.reaudit1.diff`, `*.concept1.diff`, `*.closure.diff`, `*.final.diff`),
and verdicts recorded as `claim-audit: <artifact> (re-audit N) — clear |
blocking`. Several re-audits found a new problem in the changed text itself
(e.g. Goal 12 note re-audit 1: a causal sentence added by the fix), which
the scope rule handled as designed.

## 5. Stop rule (ADR-0025)
Hit once, at the final review of the Goal 12 branch: the whole-artifact
audit of the Goal 12 note blocked only on a sentence three earlier audits
had passed (a pooled-mean timing figure). The owner was asked and chose to
commit without another round (Ruling 2026-12-01 "claim-audit:
research/goal-12-cheap-light-carrier.md (final review) — committed without
another round"). At the Goal 11 final
review the audit also found ORPHAN and TOO BROAD items in text earlier
audits had cleared, but an ORPHAN was among them, so the normal path
(fix, scoped re-audit) applied.

## 6. Cheap before expensive
- Checked, not assumed, where it failed: in Goal 05 a 5-sequence dev proxy
  passed and DanceTrack val failed (G-0015); the critique named the
  unestimated proxy noise (summary of Goal 05).
- From Goal 07 on, dev used all 45 SportsMOT train sequences, and dev
  pin rules used a paired bootstrap CI bound rather than a mean.
- Dev-to-gate shrinkage was measured when a gate ran: D17's dev pin
  margins were larger than its MOT17 means (results critique 2026-11-30,
  finding 6).

## 7. Blind recompute
Every evaluated gate has `blind_cmd` and `blind_value` in its `[result]`,
written by a fresh subagent from the metric text and raw files only. All
15 agreed with the Orchestrator's value; two (G-0038, G-0039) differed
only in the last floating-point digits (summation order), recorded in
their Gate-evaluated entries.

## 8. Long jobs
- All runs above `t_safe_minutes` (10) were the Orchestrator's own
  background jobs with one completion notification; done = exit status
  plus row count plus A == B of duplicate runs.
- Partial output was never used: lost runs were re-run or resumed from
  stored per-job state (process log, "Lost compute").
- Host instability (i9-14900K: SIGSEGV and a recurring numpy ValueError in
  unchanged code) cost re-runs on 2026-11-05..2026-11-18; owner Rulings
  added duplicate runs and ≤ 4 workers; the Orchestrator added CPU pinning
  off vCPU 7 (OC-103); no failure was logged
  after the owner turned XMP off on 2026-11-24 (process log, 2026-11-24 notes and later run lines "no host stop").
- Peak-memory smoke runs are not recorded in this log for the GPU caches;
  the GPU work was small next to the CPU tracking and evaluation.

## 9. Data freshness
Benchmarks, splits, detector weights and model checksums were fixed before
any gate number (data_manifest/README.md, Goal notes). Spent data was
tracked by content: DanceTrack val 3 uses, SportsMOT val 3 uses, MOT17
train 1 use (summary of Goals 06–12, Data use; Goal 13 for the third
DanceTrack use). The rule shaped Goal 13: MOT17 train and SportsMOT val
were ruled out as its gate data because D10's results on them were
already known (Ledger Ruling 2026-12-01 "Goal 13: …"). Gate-data timings were not
read before a pin (Goal 12 design, OC-143; the MOT17 cache timings stayed
unread).

## 10. Process measurement
Transcripts are kept in
/home/consul/.claude/projects/-home-consul-prjs-stream-detection-budget/
(5 session files). Token shares by role were not computed here: the
scripts in /home/consul/prjs/research-methodology/evidence/scripts/ read
that repository's evidence/tokens.csv, which this project may not write.

## Plugin defects and frictions found in this run
- **Gate placeholder check.** `PLACEHOLDER_RE` (`<[a-z][^<>]*>`) also matches
  a path template such as `<seq>.npz` inside a metric; `gate_check.py record`
  does not run the schema check before the Gate-committed entry, so the
  error appeared only after commit. The withdrawn gate (G-0043) keeps the
  error forever, because the metric is frozen and the schema check also
  runs on withdrawn gates (Ledger Ruling 2026-11-30 "gate_check: the
  withdrawn G-0043 keeps one schema error that no allowed edit can clear").
- **Timing semantics.** `flow_ms` covered different work per carrier, and
  two outcome notes compared it as cost until the final review caught it
  (Ruling 2026-11-30 "Final review: timing is not a cost ratio"). Nothing in
  the plugin asks what a timing number includes.
- **Late audit findings.** Final whole-branch audits found problems that
  earlier scoped audits had passed (Goal 11: a rounding ORPHAN and the
  timing comparison; Goal 12: the pooled-mean figure).
- **Manifest format.** The DanceTrack val cache checksums were recorded in
  a per-section list format, while the D19 run script's `manifest_check`
  reads `<sha256>  <path>` lines (scripts/d19_val.sh). The Orchestrator
  re-hashed all 50 files, found them equal to the recorded values and added
  path-form lines (data_manifest/README.md, 2026-12-01).
- **Pending claim-audit and Ruling titles.** `gate_check` clears pending
  results events only on a Ruling whose title starts with `claim-audit:`
  and ends with `— clear` (gatelib.py `unaudited_results`,
  `CLEAR_AUDIT_PREFIX`/`CLEAR_AUDIT_SUFFIX`). After the final reviews of
  the Goal 12 and Goal 13 branches were each recorded as one combined
  Ruling, `check` reported a pending event, and an extra
  `claim-audit: … (final review) — clear` Ruling was appended each time
  (research/process-log.md, 2026-12-01).
- **Subagent hand-off.** Implementers sometimes committed before a final
  full-suite run or showed RED only as an ImportError; reviewers flagged
  it, and the Orchestrator re-ran the suite (process log, D18 Task 2).
