claim-audit: paper/arxiv_metadata.md @ working tree (branch arxiv-meta-v1.5, base 59f09ce)
Verdict: blocking
Scope: whole artifact (title, Comments, abstract); diff vs main read. Sources: paper/paper.md v1.5, research/gates/*.toml [result], research/LEDGER.md, research/designs/*outcome.md, paper/arxiv/main.log, main.tex.

Numbers:
- "Twenty-One Research Questions" / "twenty-one research questions" → paper.md Table 1 (Goals 01–21) | read only
- "Fourteen questions reached a gate, thirteen on held-out data" → paper.md abstract and Table 1 (14 rows with gate data; Goal 15 is the end-to-end timing) | read only
- "five missed their development bars" → Table 1 / §4.1: D1, D3, D4, D5, D6 (D2 stopped before any attempt) | read only
- "learned call policy failed non-inferiority to stride 8 on DanceTrack val" → G-0015 [result].value = -1.862 (bar > -1), verdict failed; verified by running `rg -A8 '^\[result\]' research/gates/G-0015.toml`
- "about +1 HOTA at 1 call in 12" → design note 2026-12-07-d22-call-timing-oracle.outcome.md: "an exploratory +1.01 [−0.004, 1.93]"; labelled "(dev data, exploratory)" in its own clause; verified by running `rg -n '1\.01' research/designs/2026-12-07-d22-call-timing-oracle.outcome.md`
- "within one HOTA point of LK at stride 8 … SportsMOT val" → G-0018 [result].value = -0.151 (> -1, passed); verified by running `rg -A8 '^\[result\]' research/gates/G-0018.toml`
- "… DanceTrack train2 with a COCO Faster R-CNN" → G-0047 [result].value = 1.091 (> -1, passed); verified by running (same command, G-0047)
- "about two thirds of the expensive calls" → Table 3 calls/frame 0.085 vs 0.127 (SportsMOT), 0.084 vs 0.126 (train2) = 0.67; read only
- "on train2 again with RT-DETR R50 (threshold 0.6, best of 5 on dev data)" → G-0050 [result].value = 1.476 (passed); best of 5 on train1 per §4.8/§6; verified by running G-0050 toml read
- "did not show less time per frame end to end" → G-0049 [result].value = 10.758 (CI upper, bar < 0, failed); verified by running G-0049 toml read
- "on DanceTrack val had lower HOTA than LK at stride 4" → G-0045 [result].value = -2.402; Table 4 mean -1.502, CI [-2.402, -0.680] excludes 0; verified by running G-0045 toml read
- "passed on 1 of 3 datasets: … MOTSynth" → G-0059 [result].value = 0.121 (> -1, passed); verified by running
- "not on PersonPath22 (two sets of 40 videos)" → G-0053 -1.289 failed; G-0056 -1.500 failed; verified by running
- "40 real Caltech Pedestrians videos, where D10 was more than one point below" → G-0062 [result].value = -2.126 (CI [-2.126, -1.333]); verified by running
- "background-motion mask improved plain LK at equal calls (stride 12) on SportsMOT val (best of 2 development attempts)" → G-0029 [result].value = 0.355 (> 0, passed); G-0030, G-0031 passed per Table 2; N=2 per §4.3/§6; verified by running G-0029 toml read
- "MOTA on SportsMOT is about -150 for every arm" → Table 3, SportsMOT val rows -146.77 … -152.49; read only
- "27 pages" → paper/arxiv/main.log "Output written on main.pdf (27 pages, 335761 bytes)"; verified by running `rg -n "Output written" paper/arxiv/main.log`
- "11 tables" → 11 "Table: Table N" lines in paper.md; verified by running `rg -c "Table: Table" paper/paper.md`
- "1 figure" → main.tex has 1 \begin{figure}; verified by running `rg -c "begin\{figure\}" paper/arxiv/main.tex`
- "10.5281/zenodo.25573467" → Ledger: "Release v1.5: publication copy pushed, tagged and released" (2026-12-23); read only
- Abstract length 1852 characters (limit 1920) → verified by running python len() of the abstract line
No ORPHAN numbers.

Claims:
- "Each gate was committed to git before its candidate ran on the gate data, settings were tuned only on dev splits, and each gate was evaluated once and recomputed blind." → tested: protocol §3.2 (gates = held-out gate data; dev bars are not gates); OK; read only
- "No trigger rule tried passed: five missed their development bars, and a learned call policy failed non-inferiority …" → tested: D1–D7 with LK carrier, Faster R-CNN, DanceTrack, 1 in 16 / 1 in 12; OK (bounded by "tried"); advisory below; read only
- "A GT-reading oracle (dev data, exploratory) beat the best GT-chosen phase by only about +1 HOTA at 1 call in 12." → tested: Goal 16, 20 train1 dev sequences, CI [-0.004, 1.93]; OK, labelled exploratory; advisory: "beat" with a CI lower bound of about 0 (paper's own wording)
- "A carrier … (D10), at stride 12, stayed within one HOTA point of LK at stride 8 … SportsMOT val and DanceTrack train2 with a COCO Faster R-CNN, and on train2 again with RT-DETR R50 …" → tested: HOTA non-inferiority, single pre-fixed runs; OK; advisory: the RT-DETR result is on the same train2 sequences (weak replication, Faster R-CNN result known), only implied by "again"
- "but it runs the cheap detector on almost every frame, did not show less time per frame end to end, and on DanceTrack val had lower HOTA than LK at stride 4" → tested: G-0049 (train2 frames, serial, batch 1, one run), G-0045; OK; read only
- "With RT-DETR, untuned, on unused external data, this non-inferiority passed on 1 of 3 datasets: … MOTSynth, not on PersonPath22 (two sets of 40 videos) nor on 40 real Caltech Pedestrians videos …" → tested: Goals 18–21. TOO BROAD: "untuned" does not hold for the second PersonPath22 set (Goal 19), where D10's light threshold was pinned at 0.3 on 20 PersonPath22 dev videos (best of 5; LEDGER 2026-12-10 "Goal 19 design", 2026-12-17 "D25 pin"). Narrower: "untuned (on the second PersonPath22 set, light threshold pinned on PersonPath22 dev videos)". verified by running `rg -n "D25 pin" research/LEDGER.md`
- "…where D10 was more than one point below" → tested: Caltech only (G-0062); PersonPath22 was "worse, not shown worse by more than one point" (LEDGER D24 ruling, "never 'worse by more than 1 point'"); OK by nearest antecedent but ambiguous; advisory
- "the datasets differ in more than being real or synthetic, and why is not known" → paper §4.12/Conclusion ("reasons not tested"); OK; read only
- "The one robust gain from changing LK itself: a background-motion mask improved plain LK at equal calls (stride 12) on SportsMOT val (best of 2 development attempts)." → tested: Goal 09 (G-0029–G-0031) with Faster R-CNN; OK
- "With Faster R-CNN, MOTA on SportsMOT is about -150 for every arm, and all results hold on small gate sets." → tested: Table 3, §6, Conclusion; OK (advisory: "hold on" reads as validity; "were obtained on" is safer)
- Comments line (pages, figure, tables, DOI, URL) → OK
- Title → identical to paper.md title; OK

Advisories (non-blocking, 68 characters spare in abstract):
1. Caltech failure: omit scope that the paper attaches (first 900 frames; GT not shown aligned, post-hoc one-frame shift fixed on other videos).
2. Oracle "beat": add "(CI lower bound about 0)".
3. D10 results on SportsMOT val and MOTSynth come with lower MOTA/DetA (Table 3); the previous version said so for SportsMOT, this one dropped it.
4. Reorder the PersonPath22/Caltech clause so "more than one point below" cannot attach to PersonPath22.

Previous findings: n/a (whole-artifact audit).

Counts: ORPHAN 0; TOO BROAD 1 (untuned); advisories 4.

---

## Re-audit 1 (scope: paper/arxiv_metadata.v1.5.reaudit1.diff; working tree, branch arxiv-meta-v1.5)

Verdict: clear

Numbers:
- Abstract length 1912 characters (limit 1920) → python len() of the abstract line; verified by running python len()
- "twenty-one", "Fourteen … thirteen on held-out data", "five missed their development bars" → unchanged from audit 1 (Table 1); read only
- "+1 HOTA (CI lower bound about 0) at 1 call in 12" → d22 outcome note "+1.01 [−0.004, 1.93]", labelled "(dev data, exploratory)" in its clause; verified by running `rg -n '1\.01' research/designs/2026-12-07-d22-call-timing-oracle.outcome.md`
- "(2 × 40 videos)" → G-0053 -1.289 failed (40 videos), G-0056 -1.500 failed (40 further videos); verified by running `rg -A8 '^\[result\]' research/gates/G-0053.toml research/gates/G-0056.toml`
- "MOTSynth … (MOTA lower)" → Table 3: D10 s12 MOTA 25.80 vs LK s8 26.61 (DetA 26.41 vs 26.57); read only
- "SportsMOT … (MOTA and DetA lower)" → Table 3 SportsMOT rows (unchanged from previous text); read only
- "1 of 3 datasets", "40 real Caltech … more than one point below" → G-0059 0.121 passed; G-0062 -2.126 failed; verified by running `rg -A8 '^\[result\]' research/gates/G-0059.toml research/gates/G-0062.toml`
- "failed its held-out gate" (learned call policy) → G-0015 [result].value = -1.862, failed; verified by running `rg -A8 '^\[result\]' research/gates/G-0015.toml`
- "was not shown faster end to end" → G-0049 CI upper 10.758 (bar < 0), failed; verified by running `rg -A8 '^\[result\]' research/gates/G-0049.toml`
- "SportsMOT MOTA is about -150 for every arm" → Table 3 (-146.77 … -152.49); read only
No ORPHAN numbers.

Claims:
- "(untuned, except a light threshold pinned on PersonPath22 dev videos for its second set)" → matches paper.md and LEDGER (Goal 19 design; D25 pin 0.3); OK
- "on 40 real Caltech Pedestrians videos (first 900 frames; GT alignment not shown) D10 was more than one point below" → paper.md Goal 21 ("first 900 frames", "not shown to be aligned frame for frame"); the Caltech clause now stands apart from PersonPath22; OK
- "a learned call policy failed its held-out gate" → G-0015 on DanceTrack val; OK
- "was not shown faster end to end" → G-0049; weaker than the earlier "did not show less time", and supported; OK
- "all gate sets are small" → paper.md §6 ("Small gate sets limit what each test can show"); OK
- "The one robust change to LK itself: a background-motion mask improved plain LK at equal calls (stride 12) on SportsMOT val (best of 2 development attempts)" → unchanged substance; OK
- Title, Comments → unchanged from audit 1; OK
No new unsupported or too-broad claims. Dropped details (train2 comparator choice, "third use", ms/frame, "second use") are omissions and do not add claims.

Previous findings:
- TOO BROAD "untuned" for PersonPath22 second set → resolved: the exception is stated in the abstract.
- Advisory 1 (Caltech scope) → resolved: "first 900 frames; GT alignment not shown".
- Advisory 2 (oracle "beat") → resolved: "(CI lower bound about 0)".
- Advisory 3 (lower MOTA/DetA) → resolved: "(MOTA and DetA lower)" for SportsMOT, "(MOTA lower)" for MOTSynth.
- Advisory 4 (clause order) → resolved: Caltech now reads as the subject of "more than one point below".

Counts: ORPHAN 0; TOO BROAD 0; unresolved 0. Remaining nit (non-blocking): "all gate sets are small" is a blanket statement; paper §6 supports it.
