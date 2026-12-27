claim-audit: research/designs/2026-12-25-d28-light-detector-cause.outcome.md (whole file) + research/goal-22-cause-diagnosis.md (Status line, last Directions line) @ working tree (HEAD 9267942)
Verdict: blocking

claim_scan: 106 numbers, 99 unmatched, 7 "matched" (0.6, 0.5, 0.3 against the G-0055, G-0038 and G-0039 thresholds). Those are settings, not results. I checked every number myself.
This is an exploratory Goal with no gates, so no number comes from a gate `[result]`. The sources are the tracked outputs listed under each line.

Numbers:
- Table, "+2.256 [1.892, 2.665]", "+1.409 [0.949, 1.953]", "+1.663 [1.287, 2.049]", "−0.055 [−0.227, 0.130]", "+1.964 [1.665, 2.300]", "+2.700 [2.061, 3.452]" → research/diagnostics/d28_reported_output.txt (S and G lines) via `cat`; also matched by d28_posthoc_output.txt. Verified by running `cat research/diagnostics/d28_reported_output.txt`
- "seed 20261225", "paired bootstrap over the 40 videos" → OC-205 and the design-note rule, as in d28_reported_output.txt. Read only
- "+0.251 [−0.526, 1.039]" (PersonPath22), "+0.584 [0.157, 1.055]" (Caltech), D10rt − LK every → d28_reported_output.txt "D10rt - LK every" lines; the means are also derived from the HOTA lines (33.43 − 33.18, 22.90 − 22.31). Verified by running `cat`
- "+0.292 [−0.193, 0.806]", "−0.301 [−0.806, 0.197]" → d28_posthoc_output.txt, "failing − MOTSynth (unpaired) S". Verified by running `cat research/diagnostics/d28_posthoc_output.txt`
- "+5.036 [3.754, 6.479]", "+1.158 [0.228, 2.198]", "−0.639 [−1.145, −0.170]" → d28_posthoc_output.txt, E lines. The means also match the HOTA lines (25.64 − 20.61, 33.18 − 32.02, 22.31 − 22.95). Verified by running `cat`
- "Spearman 0.90–0.96 per set" → not in any tracked output; the text cites "the critique", whose script is scratch. I recomputed it from d28_detector_quality.csv (light recall against RT-DETR recall, per video): 0.904, 0.953, 0.959. OK, but the reproducing command is not tracked. Verified by running a python3 Spearman over d28_detector_quality.csv
- "Spearman −0.555" (Caltech) → d28_reported_output.txt, Caltech Spearman line. Verified by running `cat`
- "0.343 against 0.403", "0.329 against 0.349", "0.929 against 0.749", "0.968 against 0.776" → d28_detector_quality.csv, pooled with recall weighted by gt and precision weighted by dets: PersonPath22 0.343/0.403 and 0.929/0.749, MOTSynth 0.329/0.349 and 0.968/0.776. Verified by running a python3 pooling script
- "+2.846 against +1.878", "+2.572 against +1.058" (AssA, DetA) → d28_reported_output.txt. Verified by running `cat`
- "recall at most 0.009" (< 50 px, PersonPath22 and MOTSynth), "0.124 light, 0.135 RT-DETR" (Caltech) → pooled by gt_lt50: 0.007/0.009, 0.004/0.005, 0.124/0.135. Verified by running the pooling script
- "0.422", "0.686" (Caltech precision) → pooled by dets. Verified by running the pooling script
- "0.3–0.7 sweep of the light threshold on PersonPath22" (Goal 19) → LEDGER.md line 3338, Goal 19 design Ruling (D25 dev sweep, light_score in {0.3..0.7}). Read only
- "2 h 52 min of wall time", "4 workers" → git log f6baf0e 18:52:30 to 3090c7c 21:44:59 (2 h 52 min); last run log mtime 21:44:33; OC-207 (≤ 4 workers). The start is the commit time, not a logged start. Read only
- "about 11.5 worker-hours" → derived: 2.87 h × 4. This assumes all four workers were busy throughout. The sentence adds "actual CPU time was not measured", so it is labelled. OK. Read only
- "under 4 CPU-hours", "12 CPU-hours" → design note line 94; goal-22 Stop rules. Verified by running `rg -n "under 4" research/designs/2026-12-25-d28-light-detector-cause.md`
- "all 12 phases", "120 videos", "40 videos" → run metas and runs/d28_run.out ("A == B" three times). Read only
- "byte-identical outputs (A == B)" → runs/d28_run.out, equal sha256 for the A and B CSVs on all three sets. Verified by running `tail runs/d28_run.out`
- ORPHAN: none.
- Goal-22 Directions line: all numbers repeat the table above and are sourced.

Claims:
- (goal-22 Status line) "cause of the dataset contrast not the light detector (post hoc)" → tested: the light-box penalty S, with RT-DETR boxes substituted, compared across three sets (paired and unpaired bootstrap). TOO BROAD: that is a statement about the cause, and the study tested only whether the light-box penalty differs between sets. The owner's Ruling says "does not explain". Narrower wording: "the light-box penalty is the same on the three sets within noise, so it does not explain the contrast; post hoc, the contrast follows LK's loss from every frame to stride 8". Read only
- (outcome, Per-video bullet) "Per-video light recall tracks how hard a video is, not the light model" → tested: Spearman of per-video light recall against RT-DETR recall (0.90–0.96), and against D10 − LK s8 (Caltech −0.555). TOO BROAD: "how hard a video is" was not measured. The "not the light model" part rests on the critic's residual analysis (p 0.17/0.51/0.27), which is not tracked and not cited. Narrower wording: "per-video light recall correlates with RT-DETR recall (Spearman 0.90–0.96 per set)". Verified by running the Spearman script
- (outcome line 39, and goal-22 Directions "positive by the exploratory rule") "the direction is positive by the rule" / "positive by the exploratory rule OC-205" → tested: the rule has the outcomes sufficient, partial and not shown. TOO BROAD (minor): "positive" is not an OC-205 outcome and reads as support for the light-detector hypothesis. The owner's condition limits "sufficient" to "within 1 HOTA of LK s8 with RT-DETR boxes". Narrower wording: replace it with "'sufficient' by rule OC-205". Read only
- "With RT-DETR's boxes on every non-call frame, D10 at stride 12 is not more than 1 HOTA point below LK at stride 8 on these PersonPath22 and Caltech videos" → tested: G lower bounds +0.949 and −0.227, both above −1, on 40 videos each, used data, one run; OK. Read only
- "D10rt is a diagnostic arm, not a usable one … No cost is claimed" → OK; this is the owner's condition. Read only
- "does not explain why D10 passed on MOTSynth and failed on the other two" → tested: S equal across sets within the unpaired CIs; OK, it does not claim a cause. Verified by running `cat d28_posthoc_output.txt`
- "Post hoc, and hypothesis-generating on used data: the contrast follows how much LK loses …" → tested: three set-level E values; OK. It is labelled post hoc and hypothesis-generating, and "follows" is a descriptive match across three points. Read only
- "on Caltech light recall and D10 − LK stride 8 correlate negatively (Spearman −0.555)" → OK. Verified by running `cat`
- "RT-DETR at 0.6 does not have higher recall … on PersonPath22 … or MOTSynth" → pooled recall; OK. The sentence leaves out Caltech, where RT-DETR is higher (0.355 against 0.338). That is not a violation. Verified by running the pooling script
- "the gain is larger in AssA than in DetA (PersonPath22 …; Caltech …)" → OK for the two failing sets; on MOTSynth it is the other way round (DetA +2.157, AssA +1.880), and the sentence does not say so. Verified by running `cat`
- "The arm does not separate detector quality from this consistency" → OK; it is a statement of the limits. Read only
- "Below 50 px … small-pedestrian recall is not tested as an explanation" → OK. Verified by running the pooling script
- "Caltech precision is low … may reflect the GT … not examined" → OK; hedged and marked unexamined. Read only
- "One configuration, one threshold (N = 1), after Goal 19's sweep" → OK; configs/d28_light_rtdetr.json differs from d10_attempt01.json only in light_model and light_score. Verified by running `diff configs/d28_light_rtdetr.json configs/d10_attempt01.json`
- "Every other argument as the original D10 run (checked on the run metas)" → OK, with one correction. The argv differs only in the dets path, config path, out and run dirs, and, on MOTSynth only, the original had `--resume`, which D28 did not. Verified by running `diff` of the meta argv
- "rule committed on 2026-12-25, before the run on 2026-12-27, but D10's, LK every frame's and LK stride 8's results … were known" → git 0f3ea1a 2026-12-25 09:40; run f6baf0e 2026-12-27 18:52; OK. Verified by running `git log`
- "Compute … Design Note estimate of under 4 CPU-hours and a Goal budget of 12" → OK, as above. Read only
- (goal-22 Status line) "closed (2026-12-27), exploratory; rule outcome 'sufficient' on both failing sets" → OK; matches the Ruling "D28 claims: accept the critic's conditions". Read only
- (goal-22 Directions line) "the light-box penalty S equal across the three sets within noise, so it does not explain the dataset contrast, which post hoc follows LK's loss from every frame to stride 8" → OK, aside from "positive" above. Read only

Owner's conditions (Ruling "D28 claims: accept the critic's conditions") against the outcome note: every condition is present, and "licenses only…", no cost claim, post hoc, N = 1 after the D25 sweep and the compute figures are respected. The two Per-video and Status-line wordings above go beyond the Ruling.
Not in the artifacts, so not blocking: the Ruling's "Then … update the report as v1.6".

## Re-audit 1 (scope: research/designs/2026-12-25-d28-light-detector-cause.outcome.reaudit1.diff)
Verdict: clear

Numbers:
- "Spearman 0.904, 0.953 and 0.959 on PersonPath22, MOTSynth and Caltech" → research/diagnostics/d28_posthoc_output.txt (Spearman lines, now printed by d28_posthoc.py from d28_detector_quality.csv); the same values as my earlier recomputation. Verified by running `tail research/diagnostics/d28_posthoc_output.txt` (scipy is not installed for `python3 -I`, so I did not rerun the script itself)
- "Spearman −0.555" (Caltech, in the touched bullet, unchanged) → d28_reported_output.txt, as in the first audit. Read only
- S and G values in the table and the Goal-22 Directions line (unchanged) → same sources as in the first audit. Read only
- ORPHAN: none.

Claims:
- (Status line) "the light-box penalty is the same on the three sets within noise, so it does not explain the dataset contrast" → tested: S compared across sets (unpaired CIs include 0: +0.292 [−0.193, 0.806], −0.301 [−0.806, 0.197]); OK. Verified by running `tail research/diagnostics/d28_posthoc_output.txt`
- (Directions line, outcome line "Both failing sets are 'sufficient' by rule OC-205") → tested: OC-205 outcome only; OK, "positive" removed. Read only
- (Per-video bullet) "Per-video light recall correlates with RT-DETR's recall (Spearman 0.904, 0.953, 0.959) … so it is not a measure of the light model alone" → tested: per-video rank correlation; OK, "how hard a video is" is gone and the inference is hedged ("not … alone"). Read only
- (Method line) "MOTSynth's original run also had `--resume`" → OK; matches my earlier check of the meta argv. Read only

Previous findings:
- "Status line: 'cause of the dataset contrast not the light detector'" → resolved (now says only that S is equal within noise, so it does not explain the contrast)
- "Per-video bullet: 'tracks how hard a video is, not the light model'" → resolved (reproducing command is now tracked in d28_posthoc.py and its output)
- "'positive by the rule' / 'positive by the exploratory rule OC-205'" → resolved (both replaced with '"sufficient" by rule OC-205')
