# Hand-off for claim-audit: the D24 and Goal 18 closure entries of research/LEDGER.md (verbatim), and the Goal 18 note's closing lines

## 2026-12-10 · Direction-closed · D24: Goal 17's configuration on 40 PersonPath22 videos, no tuning
- Decision: Close D24 negative within the tested scope: G-0053 (HOTA CI lower of D10 stride 12 − LK stride 8) -1.2890883621317648, bar > −1, failed; G-0054 (mean IDSW difference) -3.693749999999999 ≤ 0, passed; G-0055 (HOTA CI lower of LK stride 8 − LK stride 12) 0.6342555687073314 > 0, passed; a partial pass. 40 PersonPath22 videos (first use), key-frame HOTA against amodal boxes, RT-DETR R50 at threshold 0.6 (best of 5 on DanceTrack train1, not checked on PersonPath22), D10 configuration unchanged, one run. Non-inferiority within 1 HOTA point not shown, and D10 stride 12 is worse than LK stride 8 (CI excludes 0), not shown to be worse by more than 1 point; fewer counted switches, not better association; fewer expensive calls, not less compute; the cause of the difference from DanceTrack is not attributed.
- Why: G-0053 failed (on_fail: close D24 negative); claims as in 2026-12-10 · Ruling · D24 claims: accept the critic's conditions.
- Cost if wrong: As in the claims Ruling.
- Evidence: research/designs/2026-12-09-d24-personpath22-replication.outcome.md; research/gates/G-0053.toml, G-0054.toml, G-0055.toml
- Source: outcome note, claim-audit clear 2026-12-10.

## 2026-12-10 · Goal-closed · Goal 18: independent replication of Goal 17 on PersonPath22
- Decision: Close Goal 18 negative within the tested scope (D24, one of K = 1 directions): Goal 17's result is not replicated on these 40 PersonPath22 videos with this detector, threshold and D10 configuration. Project budget: 3 of 3 Goals used (Goals 16–18); a project review by the owner is next.
- Why: A gate of the Goal's answer failed (G-0053), which is the Goal's negative answer.
- Cost if wrong: As in 2026-12-10 · Ruling · D24 claims: accept the critic's conditions.
- Evidence: research/goal-18-personpath22-replication.md; research/designs/2026-12-09-d24-personpath22-replication.outcome.md
- Source: gate results; owner's Ruling 2026-12-10.

## Goal 18 note: status line and direction line
Date: 2026-12-09 · Status: closed negative within the tested scope, 2026-12-10 (D24: G-0053 failed, G-0054 and G-0055 passed, a partial pass, on 40 PersonPath22 videos, RT-DETR R50 at threshold 0.6 pinned as best of 5 on DanceTrack train1, one run; outcome note research/designs/2026-12-09-d24-personpath22-replication.outcome.md)

- 2026-12-09 · research/designs/2026-12-09-d24-personpath22-replication.md · negative within the tested scope: G-0053 (HOTA CI lower of D10 stride 12 − LK stride 8) -1.2890883621317648, bar > −1, failed; G-0054 (mean IDSW difference) -3.693749999999999 ≤ 0, passed; G-0055 (HOTA CI lower of LK stride 8 − LK stride 12) 0.6342555687073314 > 0, passed; non-inferiority within 1 HOTA point not shown, D10 stride 12 worse than LK stride 8 (CI excludes 0); fewer counted switches, not better association; at equal expensive calls the light carrier added no detectable HOTA over LK; threshold best of 5 on train1; outcome research/designs/2026-12-09-d24-personpath22-replication.outcome.md
