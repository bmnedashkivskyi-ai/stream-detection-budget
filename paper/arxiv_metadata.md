# arXiv submission metadata

Upload: `paper/arxiv/stream-detection-budget-arxiv.tar.gz` (built by `paper/build_arxiv.sh`; pdfLaTeX; `main.tex`, `main.bbl`, `fig1_g0045_hota.csv`).

- Title: Detector Calls and Box Carriers in Video Multi-Object Tracking: Twenty-Two Research Questions with Pre-committed Gates, Mostly Negative
- Authors: Bogdan Nedashkivskyi
- Primary category: cs.CV (Computer Vision and Pattern Recognition)
- Cross-list: cs.LG
- License: CC BY 4.0
- Comments: 28 pages, 1 figure, 12 tables. Version 1.6 of the report (Zenodo DOI 10.5281/zenodo.25699876). Code, gates, decision ledger and per-sequence results: https://github.com/bmnedashkivskyi-ai/stream-detection-budget
- Report number, journal reference, DOI: none
- MSC / ACM classes: none

## Abstract (plain text for the form, at most 1920 characters)

A person detector run on every frame dominates video tracking cost. We report twenty-two research questions on two levers: calling the expensive detector only when needed, and carrying boxes between calls better than a point tracker. Gates were committed before their candidates ran on gate data, settings were tuned only on dev splits, and each gate was evaluated once and recomputed blind. Fourteen questions reached a gate, thirteen on held-out data. No trigger rule tried passed: five missed their dev bars and a learned call policy failed its held-out gate. A carrier re-anchoring Lucas-Kanade (LK) tracks to a cheap detector on non-call frames (D10), at stride 12, stayed within one HOTA point of LK at stride 8 with about two thirds of the expensive calls on SportsMOT val (MOTA and DetA lower) and DanceTrack train2 with a COCO Faster R-CNN, and on train2 again with RT-DETR R50 (threshold 0.6, best of 5 on dev data), but runs the cheap detector on almost every frame, was not shown faster end to end, and on DanceTrack val had lower HOTA than LK at stride 4. With RT-DETR on unused external data (untuned, except a light threshold pinned on PersonPath22 dev videos for its second set), this non-inferiority passed on 1 of 3 datasets: on 40 synthetic MOTSynth videos (MOTA lower), not on PersonPath22 (2 × 40 videos), and on 40 real Caltech Pedestrians videos (first 900 frames; GT alignment not shown) D10 was more than one point below. In an exploratory diagnosis on these used videos, replacing the light boxes by RT-DETR's gained about 2 HOTA on all three, so they do not explain the contrast; post hoc, it follows LK's own loss from every frame to stride 8. The one robust change to LK itself: a background-motion mask improved plain LK at equal calls (stride 12) on SportsMOT val (best of 2 dev attempts). With Faster R-CNN, SportsMOT MOTA is about -150 for every arm; all gate sets are small.
