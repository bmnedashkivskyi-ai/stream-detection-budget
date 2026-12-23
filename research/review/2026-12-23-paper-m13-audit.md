claim-audit: paper/paper.md (+ make_levels.py, table_levels.csv, references.bib), diff paper/paper.m13.diff @ working tree (branch paper-m13)
Verdict: clear
Scope: whole diff (all '+' lines), in context of paper/paper.md. Sources: G-0062..G-0064 [result], Ledger 2026-12-23 entries (D27 results critique, D27 claims, alignment Rulings, claim-audit entries), outcome note, Design Note, d27_reported_output.txt, d27_align40.txt, data_manifest/README.md, results/d27_caltech_{lk,d10}.csv.

Totals: ORPHAN 0, TOO BROAD 0, wording notes (non-blocking) 3.

Numbers:
- "HOTA CI [−2.126, −1.333], bar −1" (abstract, UA abstract, 4.12, Table 11, Conclusion) → G-0062 [result].value = −2.126217297393028; upper −1.333 from d27_reported_output.txt; bar = G-0062 threshold −1.0. Recomputed from the CSVs with numpy seed 20261223, which gave [−2.1262, −1.3327]. verified by running a python recompute over results/d27_caltech_d10.csv and results/d27_caltech_lk.csv
- "Table 2 G-0062 −2.126 failed / G-0063 0.016 failed / G-0064 0.536 passed" → G-0062/63/64 [result].value = −2.126217…, 0.015625…, 0.536069…; verdicts failed/failed/passed; blind_value equal. verified by running the recompute (0.015625000000000076, 0.536069418364271)
- "mean −1.718 … lower on 38 of 40 videos" → d27_reported_output.txt; recompute gives mean −1.7181, 38 negative. verified by running the recompute
- Table 11 rows (HOTA −1.718 [−2.126,−1.333] 38; DetA −1.362 [−1.633,−1.102] 39; AssA −2.298 [−3.033,−1.612] 35; MOTA −4.554 [−5.750,−3.450] 37; IDF1 −2.668 [−3.433,−1.944] 36; IDSW +0.016 [−0.492, 0.518] 25 of 40) → d27_reported_output.txt. HOTA, DetA, AssA, MOTA, IDF1 and IDSW rechecked by running the recompute. verified by running the recompute (HOTA..IDF1 rows, IDSW row)
- "G-0063 failed by +0.016 … CI from −0.49 to +0.52" → G-0063 [result].value; CI [−0.492, 0.518] from the recompute. verified by running the recompute
- "D10 at stride 12 below LK at stride 12 (HOTA −0.989, CI [−1.416, −0.572])" → d27_reported_output.txt (equal calls); recompute −0.9887, [−1.416, −0.572], 33 negative. verified by running the recompute
- "LK s8 vs s12 CI lower 0.536 (G-0064; mean +0.729)" → G-0064 [result].value; mean 0.7295 from the recompute. verified by running the recompute
- "LK at every frame, mean 22.31, median 20.9 over videos, from 0 to 42" → d27_reported_output.txt; recompute 22.31, 20.91, 0.0–42.01. verified by running the recompute
- "every frame below strides 4 and 8" (22.31 < 23.29, 22.95) → Table 3 / d27_reported_output.txt. read only
- "395,560 of 432,000 video-phase frames (91.6%)" → d27_reported_output.txt; 40×900×12 = 432,000; 395560/432000 = 91.57%. read only
- "9 recording sets" → d27_reported_output.txt ("recording sets 9"); recompute counts 9 distinct set prefixes. verified by running the recompute
- "62 of its 137 videos", "40 videos", "36,000 frames", "21 of the 40 videos shifted", "five recording sets" → data_manifest/README.md (Caltech section: 137 members, 62 eligible, 40 videos, 21 shifted, sets 00,01,02,06,08); 40×900 = 36,000. read only
- "best alignment at offset 0 on only 17" (4.12, Limitations) → d27_align40.txt; d27_reported_output.txt "alignment best offset 0 on 17 of 40". Counted best=0 lines in d27_align40.txt: 17. read only
- "24 informative videos" → Ledger "claim-audit: D27 outcome note" fix (23 outside the 62, plus c01_V000) and data_manifest/README.md. read only
- "in three rounds" (Discussion) → Ledger "D27 results critique" finding 9 ("3 alignment rounds"). read only
- "one video … scores 0 in every arm" → results CSVs: max HOTA of c08_V006 is 0.0 for LK every/4/8/12/16 and D10 s12; d27_align40.txt best IoU 0 at all offsets; "no RT-DETR box at 0.6 on its GT" is the critique's finding (Ledger finding 6). verified by running the recompute (HOTA part); read only (no-box part)
- Table 3 Caltech rows (6 rows) and table_levels.csv → regenerated with `.venv/bin/python paper/make_levels.py`; the output is identical to the committed file; values match d27_reported_output.txt (22.31, 23.29, 22.95, 22.22, 21.45, 21.23; calls 1.000/0.251/0.126/0.084/0.064/0.084). verified by running `.venv/bin/python paper/make_levels.py` and diff
- Counts: "twenty-one research questions" → 21 files research/goal-*.md. verified by running `ls research/goal-*.md | wc -l`
- "Fourteen Goals reached a gate (thirteen on held-out data)" → previous 13/12 (v1.4) + Goal 21 (G-0062..64, held-out gate data) = 14/13; 14 + 6 dev-bar + 1 exploratory = 21. read only
- "thirteen tested on held-out data" (contributions, Conclusion) → same 13. read only
- "Thirteen of the fourteen critiques that followed gate evaluations" → the Ledger has 14 results-critique entries before D27 (G-0015, 17, 18/19, 29–31 clear, 32–34, 38–40, 45/46, 47/48, 49, D22, D23, D24, D25, D26). Excluding D22 (Goal 16, exploratory; the paper counts it separately) leaves 13, 12 of them blocking, which matches the previous "twelve of thirteen". D27 is blocking, so 13 of 14. The count has gone up by one per Goal since v1.0 (git history). read only
- "Faster R-CNN in every Goal but five" → Goals 17–21 use RT-DETR; was "four" for 17–20. read only
- UA abstract: "Двадцять одне", "Чотирнадцять (тринадцять)", "1 з 3", "[−2,126; −1,333]" → same as the English values; 14 + 6 + 1 = 21. read only
- "stride 16 appeared on held-out data only in Goals 17, 18, 20 and 21" → results/d27_caltech_lk.csv has stride16 rows (Table 3). verified by running the recompute (schedule list)
- Reference dollar2009caltech → author, title, CVPR 2009, pp. 304–311, doi 10.1109/CVPR.2009.5206631: matches the caller's reference check. read only

Claims:
- "On 40 real videos of Caltech Pedestrians … the same configuration failed: D10 at stride 12 was more than one point below LK at stride 8 (HOTA CI [−2.126, −1.333], bar −1)" → tested: HOTA, D10 s12 − LK s8, 40 of 62 eligible Caltech videos, first 900 frames, RT-DETR 0.6 (best of 5 stated in the preceding sentence), light 0.5; OK. read only
- "no identity-switch difference was shown" / "does not show that D10 has more switches" → tested: G-0063 mean IDSW, CI spans 0; matches the owner's condition 1; OK. read only
- "LK again lost HOTA from stride 8 to stride 12" → G-0064 passed (CI lower 0.536); only that step was gated and 4.12 says so; OK. read only
- "The non-inferiority bar thus passed on 1 of the 3 external datasets, the synthetic one; Caltech differs from the other two in more than being real, and the reasons are not known" → three datasets tested with this bar; the contrast is not attributed to real vs synthetic; OK. read only
- "the gap is not only the sparser stride" → equal-calls comparison D10 s12 vs LK s12, HOTA −0.989; OK. read only
- "the ground truth is not shown to be aligned frame for frame; every arm was scored against the same ground truth" → post-hoc check, best offset 0 on 17 of 40; OK. read only
- "That RT-DETR at 0.6 misses Caltech's small pedestrians is a hypothesis, not tested" → matches the owner's condition 4; OK. read only
- "the critic found the same under other bootstrap seeds, a t-interval and a bootstrap over the 9 recording sets" → Ledger critique finding 1 (seeds, t, set-cluster); OK. read only
- "D10 ran its light detector on 395,560 of 432,000 … nothing was timed" → no cost claim; OK. read only
- "The 40 videos come from 9 recording sets, and videos of one set are related" → matches the owner's scope condition; OK. read only
- Limitations: "(of the 62 with enough pedestrians) … ground truth is not shown to be aligned … HOTA is low (median 20.9 with detection on every frame)" → tested: LK every-frame HOTA over the 40 videos; OK. read only
- Discussion/Conclusion: "on 40 unused real Caltech Pedestrians videos it was more than one point below LK at stride 8, and below LK at stride 12 at equal calls" / "it failed … for reasons not tested" → the dataset is named, not "real video in general"; the configuration (best of 5 and light threshold) is stated in the same paragraph; OK. read only
- "gates were committed before any detector ran on the 40 videos; every arm ran once (two byte-identical copies)" → outcome note ("Gates committed (e2b2696) … before any cache or run on the 40 videos"; "ran twice with identical CSVs"). OK for the timing and run claims; see wording note 1 for the phrase "the three gates of Goal 20". read only
- "Goals 20 and 21 had no dev runs and took every setting from Goal 18" → goal-21 file ("No dev data: every setting comes from Goals 18 and 20"); OK. read only
- "Caltech differs from PersonPath22 in every-frame against key-frame scoring and from both in … camera … and resolution, and by a reading of two annotation files in pedestrian size; none of these was tested" → outcome note and Design Note "Named risk"; hedged; OK, but see wording note 3. read only

Wording notes (non-blocking; no ORPHAN or TOO BROAD):
1. Section 4.12: "The three gates of Goal 20 were committed before any detector ran on the 40 videos." The gates committed were G-0062..G-0064 (Goal 21), with Goal 20's bars. Goal 20's own gates were committed before the MOTSynth run. Suggested: "Three gates with Goal 20's bars (G-0062–G-0064) were committed before any detector ran on the 40 videos."
2. Section 4.12: "so the author had 24 informative videos outside the 40 checked" reads as if 24 videos were left over. The Ledger's fixed wording is "checked 24 informative videos outside the 40 gate videos (23 outside the 62, plus c01_V000)".
3. "by a reading of two annotation files in pedestrian size" does not say what the size is compared against. The Design Note gives median box height 34–54 px for two Caltech files only; nothing is measured for PersonPath22 or MOTSynth. The sentence is hedged with "none of these was tested", which is acceptable. Suggested: "(pedestrians that looked small in two annotation files first read, not compared with the other datasets)".
Also noted: the Discussion and Conclusion sentences on Goal 21 do not repeat the owner's caveats (low-HOTA regime, GT not aligned, 1 of 3 gates). They are in the abstract, 4.12, the contributions bullet (shift, G-0063 noise-level) and Limitations. Not required in every sentence.

Previous findings: none (first audit of this diff).
