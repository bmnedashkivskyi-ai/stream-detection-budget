# Hand-off for claim-audit: the D22 and Goal 16 closure entries of research/LEDGER.md (verbatim)

## 2026-12-08 · Direction-closed · D22: segment-DP call-timing oracle vs fixed stride (LK, train1 dev)
- Decision: Close D22 with the owner's rule outcome "reopen": exploratory, 20 train1 dev sequences, no gate; the oracle is the GT-selected best of a schedule family scored on the same GT. Oracle − phase-mean stride at 1 in 12: an exploratory +3.12, CI [2.16, 4.15]. Oracle − best phase: an exploratory +1.04, CI [0.45, 1.67] at 1 in 8; an exploratory +1.01, CI [−0.004, 1.93] at 1 in 12; an exploratory +0.34, CI [−0.67, 1.22] at 1 in 16. The oracle's call frames have lower own-detection error than the stride's (an exploratory 0.1691 vs an exploratory 0.2014 at 1 in 12), a GT-only signal.
- Why: Single pre-fixed configuration run once (A == B); decision by 2026-12-07 · Ruling · Goal 16 decision rule; claims as in 2026-12-08 · Ruling · D22 claims: accept the critic's conditions.
- Cost if wrong: As in 2026-12-08 · Ruling · Goal 16 outcome.
- Evidence: research/designs/2026-12-07-d22-call-timing-oracle.outcome.md; results/d22_table.csv
- Source: outcome note, claim-audit clear 2026-12-08.

## 2026-12-08 · Goal-closed · Goal 16: oracle bound for call timing with the LK carrier on dev
- Decision: Close Goal 16: the owner's rule reopens the call-timing line (D22, exploratory, no gate, 20 train1 dev sequences); the owner's Ruling takes the exploratory oracle − best-phase contrast at 1 in 12 (about +1 HOTA) as the ceiling for a call policy. 1 of 1 directions used. Project budget: 1 of 3 Goals used (Goals 16–18).
- Why: K = 1 reached; the decision rule produced its outcome; no new Goal opens for the line now (Goal 17, A1, is next).
- Cost if wrong: As in 2026-12-08 · Ruling · Goal 16 outcome.
- Evidence: research/goal-16-call-timing-oracle.md; research/designs/2026-12-07-d22-call-timing-oracle.outcome.md
- Source: owner's Rulings 2026-12-08.

