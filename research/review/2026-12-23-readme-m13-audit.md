claim-audit: CITATION.cff, README.md, README.uk.md (changed text of paper/readme.m13.diff) @ working tree (branch paper-m13)
Verdict: blocking
Numbers:
- "twenty-one research questions, thirteen tested on held-out data" (README, README.uk, CITATION title) → paper/paper.md lines 13, 17 ("twenty-one", "Fourteen Goals reached a gate (thirteen on held-out data)"); Ledger: Goal-closed Goal 21 (1 of 1 Goal used, 20→21); OK; verified by running `rg -n "twenty-one|thirteen" paper/paper.md`
- "version 1.5, date-released 2026-12-23" → Ledger: "Project review: finish the research; report v1.5 with Goal 21" (2026-12-23); OK; read only
- "40 real Caltech Pedestrians videos; first 900 frames each" → outcome note "What was run"; data_manifest/README.md (40 videos, 36,000 frames); OK; verified by running `wc -l data_manifest/d27_caltech_videos.txt`
- "a one-frame image shift in five recording sets" → outcome note (sets 00, 01, 02, 06, 08); data_manifest/README.md (SHIFT_SETS, 21 shifted); G-0062.toml metric; OK; read only
- "HOTA CI [−2.126, −1.333] against −1" → G-0062 [result].value -2.126217297393028 (lower); upper −1.333 from research/diagnostics/d27_reported_output.txt via `cat research/diagnostics/d27_reported_output.txt` (line "D10 s12 - LK s8 HOTA ... CI [-2.126, -1.333]"); bar −1 = G-0062 threshold; OK; verified by running `cat research/diagnostics/d27_reported_output.txt`
- "(HOTA −0.989)" at equal calls → d27_reported_output.txt "D10 s12 - LK s12 (equal calls) HOTA: mean -0.989"; OK; verified by running `cat research/diagnostics/d27_reported_output.txt`
- "G-0063 failed ... +0.016 per video" → G-0063 [result].value 0.015625000000000076, verdict failed; OK; verified by running `cat research/gates/G-0063.toml`
- "G-0064, CI lower bound 0.536 against 0" → G-0064 [result].value 0.536069418364271, verdict passed, threshold 0; OK; verified by running `cat research/gates/G-0064.toml`
- "median 20.9 with detection on every frame" → d27_reported_output.txt "LK every per-video HOTA: min 0.0 median 20.9 max 42.0"; Ledger: D27 results critique (median 20.9); OK; verified by running `cat research/diagnostics/d27_reported_output.txt`
- "40 videos come from 9 related recording sets" → d27_reported_output.txt "recording sets 9: c00 9, c01 2, ..."; recounted from data_manifest/d27_caltech_videos.txt; OK; verified by running `cut -d_ -f1 data_manifest/d27_caltech_videos.txt | sort -u | wc -l` (9)
- "passed on 1 of 3, the synthetic MOTSynth" → outcome note ("it passed on 1 of 3: MOTSynth ... not PersonPath22 (Goals 18, 19) and not Caltech"); Ledger: Goal-closed Goal 21; OK; read only
- "RT-DETR R50 in Goals 17–21" → outcome note (Goal 21 uses RT-DETR R50 at 0.6); paper.md line 18 "Except in Goals 17–21"; OK; read only
- "CC BY 4.0", "record f6rph-90m20", "data_and_labels.zip", "HTTP range requests", "python -m sdb.caltech" → data_manifest/README.md section "Caltech Pedestrians (Goal 21, D27)"; sdb/caltech.py exists (range reader); OK; verified by running `rg -n "f6rph|CC BY 4.0" data_manifest/README.md; ls sdb/caltech.py`
- "Goal 21: research/designs/2026-12-23-d27-caltech-replication.outcome.md" link → file exists; OK; verified by running `ls research/designs/2026-12-23-d27-caltech-replication.outcome.md`
- No ORPHAN found. Ukrainian numbers (двадцять одне, тринадцять, 40, 900, п'яти, −2,126; −1,333, −1, −0,989, +0,016, 0,536, 20,9, 9, 1 з 3, CC BY 4.0) match the English; read only
Claims:
- "D10 at stride 12 was more than one point below LK at stride 8 (G-0062 failed ...)" and, in the same bullet, "The same configuration, untuned, on 40 real Caltech Pedestrians videos" (EN lines of the Goal 21 bullet; UK "Та сама конфігурація без налаштування на 40 реальних відео") → tested: D10 attempt 1 vs LK, RT-DETR R50 at 0.6 (best of 5 on DanceTrack train1), light 0.5, 40 of the 62 eligible Caltech videos (OC-197), first 900 frames, one run, no multiplicity correction. TOO BROAD: the bullet never states "40 of the 62 eligible videos" (a sample, so a reader takes the 40 as the dataset's videos) and does not restate RT-DETR 0.6 (best of 5 on DanceTrack train1) or D10 light 0.5; "the same configuration" points to the Goal 20 bullet, which says "the Goal 18 configuration", an indirect chain. The owner's claim condition (4) requires every statement of Goal 21 results to carry the scope. Narrower wording: "The Goal 20 configuration, untuned (RT-DETR threshold 0.6, the best of 5 on DanceTrack train1; D10's light threshold 0.5), on 40 of the 62 Caltech Pedestrians videos that pass the density rule (real; camera in a moving car; first 900 frames each ...)". Same fix in README.uk.md ("40 з 62 придатних відео", поріг RT-DETR 0,6 — найкращий із 5 на DanceTrack train1, поріг легкого детектора 0,5). verified by running `rg -n "40 of the 62|best of 5|0\.6" README.md` (no such wording in the Goal 21 bullet)
- "and below LK at stride 12 at equal calls (HOTA −0.989)" → tested: D10 s12 − LK s12, equal RT-DETR calls (75.92 per video-phase). OK as to the number; remark (not blocking, the sentence says "equal calls" and the Goal 20 bullet carries "Fewer expensive (RT-DETR) calls, not less compute"): the Ledger condition (2) also names D10's extra light-detector work, which the Goal 21 bullet omits; consider adding "D10 also runs its light detector on every frame". read only
- "no identity-switch difference was shown (G-0063 failed at noise level, +0.016 per video, which does not show more switches)" → tested: mean per-video IDSW, D10 s12 − LK s8, 40 videos; matches owner condition (1) and outcome note (CI −0.49..+0.52); OK; read only
- "LK again lost HOTA from stride 8 to stride 12 (G-0064, CI lower bound 0.536 against 0)" → tested: LK s8 − s12 HOTA, 40 videos, paired bootstrap; OK (only the 8→12 step, as the sentence says); read only
- "HOTA is low (median 20.9 with detection on every frame)" → tested: per-video HOTA, LK every frame; OK (low-HOTA regime stated, not an explanation); read only
- "the ground truth is not shown to be aligned frame for frame" and "fixed on other videos after the pre-set alignment check failed" → tested: OC-200 failed on sample positions 60–61 (outside the 40), per-set shift fixed on 24 videos outside the 40; best offset 0 on 17 of 40; OK, matches condition (3); read only
- "the 40 videos come from 9 related recording sets" → condition on related videos of one set; OK; read only
- "Across the three external datasets the non-inferiority bar passed on 1 of 3, the synthetic MOTSynth; the datasets differ in more than being real or synthetic, and why is a hypothesis" → tested: G-0050-type bar on PersonPath22, MOTSynth, Caltech; no attribution to real vs synthetic; OK, matches the last owner condition; read only
- "An unused real dataset (Goal 21)" / "40 real Caltech Pedestrians videos" → real video, not generalized to "real video in general" in the bullet; OK; read only
- "RT-DETR R50 in Goals 17–21 only" → OK; read only
- README.uk.md faithfulness: every changed Goal 21 sentence corresponds to the English (numbers, G-ids, hedges "не доведено", "не означає більше перемикань", "гіпотеза"); the only gap is the same scope omission as above (no "40 з 62", no 0,6/best of 5); "recording sets" is rendered "записів" (could read as "recordings"; "наборів записів" is closer), a wording note, not a claim error; read only
- CITATION.cff title "Twenty-One Research Questions", version "1.5", date 2026-12-23 → matches paper.md title; OK; verified by running `rg -n "^title" paper/paper.md CITATION.cff`
Previous findings (re-audit only): none (first audit of this diff).
Counts: ORPHAN 0, TOO BROAD 1 (applies to README.md and README.uk.md), previous findings n/a.

## Re-audit 1 (paper/readme.m13.reaudit1.diff) @ working tree
claim-audit: README.md, README.uk.md (Goal 21 bullet, changed lines of paper/readme.m13.reaudit1.diff)
Verdict: clear
Numbers:
- "RT-DETR threshold 0.6, the best of 5 on DanceTrack train1" → outcome note "What was run" and "Scope" (0.6, best of 5 thresholds on DanceTrack train1, Goal 17); OK; verified by running `rg -n "best of 5" research/designs/2026-12-23-d27-caltech-replication.outcome.md`
- "D10's light threshold 0.5" → outcome note (configs/d10_attempt01.json, light threshold 0.5); OK; read only
- "40 of the 62 ... Caltech Pedestrians videos" → outcome note (first 40 of a seeded sample of the 62 passing OC-197); decisions-log OC-197 (62 eligible); OK; verified by running `rg -n "OC-197" research/decisions-log.md`
- README.uk.md: 0,6; 5; DanceTrack train1; 0,5; 40 з 62 → match the English; read only
- No ORPHAN in the changed lines.
Claims:
- "The same configuration, untuned (RT-DETR threshold 0.6, the best of 5 on DanceTrack train1; D10's light threshold 0.5), on 40 of the 62 real Caltech Pedestrians videos with enough pedestrians (...)" → tested: Goal 20 configuration, RT-DETR R50 at 0.6, D10 light 0.5, 40 of the 62 videos passing OC-197 (>= 1 person box per frame on average, >= 2 people), first 900 frames; OK. The best-of-5 N and the 40-of-62 scope are now stated; "enough pedestrians" is a short paraphrase of the OC-197 density rule, not a result claim. read only
- README.uk.md "на 40 з 62 реальних відео Caltech Pedestrians з достатньою кількістю пішоходів" → same as English; OK; read only
Previous findings:
- "TOO BROAD: Goal 21 bullet omitted '40 of the 62 eligible', RT-DETR 0.6 best of 5 on DanceTrack train1, light threshold 0.5 (README.md and README.uk.md)" → resolved; verified by running `rg -n "best of 5|40 of the 62|40 з 62" README.md README.uk.md`
Counts: ORPHAN 0, TOO BROAD 0, unresolved previous findings 0.
