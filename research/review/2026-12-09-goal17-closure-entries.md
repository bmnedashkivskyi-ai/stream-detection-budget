# Hand-off for claim-audit: the D23 and Goal 17 closure entries of research/LEDGER.md (verbatim)

## 2026-12-09 · Direction-closed · D23: RT-DETR as the expensive detector, threshold pinned on train1, D10 and the LK stride curve on DanceTrack train2
- Decision: Close D23 positive within the tested scope: G-0050 (HOTA CI lower of D10 stride 12 − LK stride 8) 1.475651192171342 > −1, G-0051 (mean IDSW difference) −12.002083333333335 ≤ 0, G-0052 (HOTA CI lower of LK stride 8 − LK stride 12) 1.3821916115905037 > 0, on DanceTrack train2 (second gate use), RT-DETR R50 at threshold 0.6 (best of 5 on train1), one run. Fewer expensive calls, not less compute (D10's light detector runs on 91.6% of sequence-phase frames); a weak replication of Goal 14 on the same sequences (r = 0.835), not a stronger-detector gain at strides 8–12.
- Why: All three gates passed; claims as in 2026-12-09 · Ruling · D23 claims: accept the critic's conditions.
- Cost if wrong: As in the claims Ruling.
- Evidence: research/designs/2026-12-08-d23-rtdetr-pipeline.outcome.md; research/gates/G-0050.toml, G-0051.toml, G-0052.toml
- Source: outcome note, claim-audit clear 2026-12-09.

## 2026-12-09 · Goal-closed · Goal 17: the stride curve and D10 at stride 12 vs LK at stride 8 with an RT-DETR detector
- Decision: Close Goal 17 positive within the tested scope (D23, one of K = 1 directions). Project budget: 2 of 3 Goals used (Goals 16–18); one Goal remains before a project review.
- Why: The Goal's positive answer (all three gates passed) holds within the scope of the D23 claims Ruling.
- Cost if wrong: As in 2026-12-09 · Ruling · D23 claims: accept the critic's conditions.
- Evidence: research/goal-17-rtdetr-pipeline.md; research/designs/2026-12-08-d23-rtdetr-pipeline.outcome.md
- Source: owner's Ruling 2026-12-09; gate results.
