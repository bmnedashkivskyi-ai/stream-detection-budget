# Hand-off for claim-audit: the D25 and Goal 19 closure entries of research/LEDGER.md (verbatim, to be appended), and the Goal 19 note's closing lines

## 2026-12-18 · Direction-closed · D25: D10 light threshold pinned on PersonPath22 dev videos, gated on 40 new videos against amodal and visible boxes
- Decision: Close D25 negative within the tested scope: G-0056 (HOTA CI lower of D10 stride 12 at light threshold 0.3 − LK stride 8, amodal) -1.5000756680514542, bar > −1, failed; G-0057 (the same against visible boxes) -1.676553822783772, bar > −1, failed; G-0058 (HOTA CI lower of D10 stride 12 at 0.3 − at 0.5, amodal) -0.03046571591371338, bar > 0, failed. 40 new PersonPath22 videos, key-frame HOTA, RT-DETR R50 at 0.6, D10 with only its light threshold changed (pinned at 0.3, best of 5 thresholds in 0.3–0.7 on 20 dev videos), one run. Non-inferiority within 1 HOTA point not shown against amodal or visible boxes, and D10 stride 12 is worse than LK stride 8 (CIs exclude 0), not shown to be worse by more than 1 point; 0.3 not shown better than 0.5; fewer expensive calls, not less compute; the visible scoring rescores the same tracker outputs.
- Why: All three gates failed (on_fail: document as negative result); claims as in 2026-12-18 · Ruling · D25 claims: accept the critic's conditions; runs accepted by 2026-12-18 · Ruling · Goal 19 stop rule.
- Cost if wrong: As in the claims Ruling.
- Evidence: research/designs/2026-12-10-d25-personpath22-threshold-visible.outcome.md; research/gates/G-0056.toml, G-0057.toml, G-0058.toml
- Source: outcome note, claim-audit clear 2026-12-18.

## 2026-12-18 · Goal-closed · Goal 19: is the Goal 18 failure on PersonPath22 a matter of setup (light-detector threshold, box type)?
- Decision: Close Goal 19 negative within the tested scope (D25, one of K = 1 directions): with D10's light threshold pinned on PersonPath22 dev videos (0.3, best of 5 in 0.3–0.7) and with visible instead of amodal boxes, D10 at stride 12 still did not show non-inferiority to LK at stride 8 on 40 new PersonPath22 videos; these two setup changes, in the tested range and with the other D10 settings unchanged, did not remove the Goal 18 gap. That the method itself fails on PersonPath22 is a hypothesis. Project budget of 2026-12-10: 1 of 1 Goal used; a project review by the owner is next.
- Why: The Goal's gates failed, which is the Goal's negative answer.
- Cost if wrong: As in 2026-12-18 · Ruling · D25 claims: accept the critic's conditions.
- Evidence: research/goal-19-personpath22-threshold-visible.md; research/designs/2026-12-10-d25-personpath22-threshold-visible.outcome.md
- Source: gate results; owner's Rulings 2026-12-18.

## Goal 19 note (research/goal-19-personpath22-threshold-visible.md), status and direction lines
Date: 2026-12-10 · Status: closed negative (2026-12-18)
- 2026-12-10 · research/designs/2026-12-10-d25-personpath22-threshold-visible.md · negative within the tested scope: G-0056 (HOTA CI lower of D10 stride 12 at 0.3 − LK stride 8, amodal) -1.5000756680514542, bar > −1, failed; G-0057 (the same, visible boxes) -1.676553822783772, bar > −1, failed; G-0058 (HOTA CI lower of D10 at 0.3 − at 0.5) -0.03046571591371338, bar > 0, failed; non-inferiority within 1 HOTA point not shown, D10 stride 12 worse than LK stride 8 (CIs exclude 0); 0.3 (best of 5 in 0.3–0.7 on 20 dev videos) not shown better than 0.5; runs after the calendar limit accepted by the owner; outcome research/designs/2026-12-10-d25-personpath22-threshold-visible.outcome.md
