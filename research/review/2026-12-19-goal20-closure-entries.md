# Hand-off for claim-audit: the D26 and Goal 20 closure entries of research/LEDGER.md (verbatim, to be appended), and the Goal 20 note's closing lines

## 2026-12-19 · Direction-closed · D26: Goal 18's configuration on 40 MOTSynth videos (first 900 frames), Goal 18's three gates
- Decision: Close D26 positive within the tested scope: G-0059 (HOTA CI lower of D10 stride 12 − LK stride 8) 0.12065203203758292, bar > −1, passed; G-0060 (mean IDSW difference of the same arms) -17.715625, bar ≤ 0, passed; G-0061 (HOTA CI lower of LK stride 8 − LK stride 12) 1.1746081622904796, bar > 0, passed. 40 MOTSynth videos (synthetic), first 900 frames, every frame scored, RT-DETR R50 at 0.6 (best of 5 thresholds on DanceTrack train1), D10 attempt 1 unchanged (light threshold 0.5), one run. D10 stride 12 within 1 HOTA point of LK stride 8; "better than LK stride 8" only with the caveat that the lower bound is just above 0; fewer expensive (RT-DETR) calls, not less compute or time; fewer counted identity switches and higher AssA, not better tracking overall (MOTA lower, IDF1 not separable from 0).
- Why: All three gates passed (on_pass: results-critique, claim audit, report within scope); claims as in 2026-12-19 · Ruling · D26 claims: accept the critic's conditions.
- Cost if wrong: As in the claims Ruling.
- Evidence: research/designs/2026-12-18-d26-motsynth-replication.outcome.md; research/gates/G-0059.toml, G-0060.toml, G-0061.toml
- Source: outcome note, claim-audit (re-audit) 2026-12-19.

## 2026-12-19 · Goal-closed · Goal 20: does the D10 result hold on a third, unused dataset (MOTSynth)?
- Decision: Close Goal 20 positive within the tested scope (D26, one of K = 1 directions): with every setting fixed as in Goal 18, D10 at stride 12 kept HOTA within one point of LK at stride 8 on 40 MOTSynth videos (first 900 frames, every frame scored), and the identity-switch and LK stride 8 → 12 results of Goals 17 and 18 held there. Across the two external datasets tested with this bar it passed on 1 of 2: on MOTSynth, which is synthetic, and not on the real PersonPath22 videos (Goals 18 and 19); any explanation of the contrast is a hypothesis. Project budget of 2026-12-18: 1 of 1 Goal used; a project review by the owner is next.
- Why: The Goal's gates passed, which is the Goal's positive answer.
- Cost if wrong: As in 2026-12-19 · Ruling · D26 claims: accept the critic's conditions.
- Evidence: research/goal-20-motsynth-replication.md; research/designs/2026-12-18-d26-motsynth-replication.outcome.md
- Source: gate results; owner's Ruling 2026-12-19.

## Goal 20 note (research/goal-20-motsynth-replication.md), status and direction lines
Date: 2026-12-18 · Status: closed positive (2026-12-19)
- 2026-12-18 · research/designs/2026-12-18-d26-motsynth-replication.md · positive within the tested scope: G-0059 (HOTA CI lower of D10 stride 12 − LK stride 8) 0.12065203203758292, bar > −1, passed; G-0060 (mean IDSW difference of the same arms) -17.715625, bar ≤ 0, passed; G-0061 (HOTA CI lower of LK stride 8 − LK stride 12) 1.1746081622904796, bar > 0, passed; D10 stride 12 within 1 HOTA point of LK stride 8 on 40 MOTSynth videos (first 900 frames), "better" only with the caveat of a lower bound just above 0; the −1 bar passed on 1 of 2 external datasets (the synthetic one); fewer RT-DETR calls, not less compute; fewer counted identity switches and higher AssA, not better tracking overall (MOTA lower); outcome research/designs/2026-12-18-d26-motsynth-replication.outcome.md
