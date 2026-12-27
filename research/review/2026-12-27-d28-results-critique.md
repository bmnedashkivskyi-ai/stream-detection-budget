# D28 (Goal 22) results critique (2026-12-27)

Adversarial results critic, brief /mnt/e/hobby/research-orchestrator/skills/results-critique/critic-brief.md.
D28 is exploratory and has no gates (reuse rule). In this critique, "gate" means the decision rule OC-205
of the Design Note. No artifact states these results yet, so the wording check (check 5, second part) is
done against what the rule's output allows to be said.

Inputs read: research/designs/2026-12-25-d28-light-detector-cause.md, research/goal-22-cause-diagnosis.md,
research/decisions-log.md OC-203..OC-207, research/LEDGER.md (Goal 22 and D28 entries), the raw results
results/d28_{pp22,motsynth,caltech}_d10rt.csv (+ meta, timing), results/d24_pp22_{lk,d10}.csv,
results/d26_motsynth_{lk,d10}.csv and results/d27_caltech_{lk,d10}.csv, research/diagnostics/d28_detector_quality.csv,
the scripts d28_reported.py, d28_detector_quality.py and scripts/d28_substitute.sh, runs/d28_run.out,
and research/review/2026-12-27-d28-script-review.md (for the git_dirty note only).

Analysis script (read-only; scratch, not in the repo): /tmp/claude-1000/s/931215967230/scratchpad/crit.py,
run as `.venv/bin/python /tmp/claude-1000/s/931215967230/scratchpad/crit.py` from the repo root.
Notation per video: F = D10 s12 − LK s8 (the original failure quantity), S = D10rt − D10, G = D10rt − LK s8
(so F = G − S exactly), E = LK every − LK s8, RE = D10rt − LK every. All HOTA values are phase means.

```
results-critique: D28 decision rule OC-205 (no gates) @ 3090c7c
Verdict: blocking (claims)
```

## Findings

1. [confound] **Light-box quality does not explain the contrast between datasets. It explains only a
   roughly uniform offset.** F = G − S holds exactly. S is about the same on the control and on both
   failing sets: MOTSynth +1.96, PersonPath22 +2.26, Caltech +1.66. The between-set differences in S
   are PersonPath22 − MOTSynth +0.29 [−0.19, +0.79] and Caltech − MOTSynth −0.30 [−0.81, +0.19]
   (unpaired bootstrap over videos). Both include 0. The between-set differences in F (−1.58
   [−2.42, −0.79] and −2.45 [−3.27, −1.72]) are carried entirely by G: −1.29 [−2.16, −0.46] and
   −2.76 [−3.50, −2.11]. So D10 with RT-DETR boxes on every non-call frame still trails its own
   MOTSynth margin over LK s8 by the same amount as D10 does. Whatever makes MOTSynth different
   persists after the light detector is removed. G in turn follows E, how much LK gains from running
   the expensive detector every frame instead of every 8th: MOTSynth +5.04 [+3.75, +6.48],
   PersonPath22 +1.16 [+0.23, +2.20], Caltech −0.64 [−1.15, −0.17]. The between-set differences in E
   are −3.88 and −5.68. The rule's "sufficient" on both failing sets is therefore true as computed,
   but it says something narrower than the Goal's question ("why did D10 pass on MOTSynth and fail
   on PersonPath22 and Caltech"). Better light boxes would lift D10 by about 2 HOTA on every set.
   Because the failing sets' F was only −0.85 and −1.72, that lift crosses the −1 margin there. The
   sets differ in how much stride matters (E), not in how much the light boxes cost (S).
   — verified by running `.venv/bin/python /tmp/claude-1000/s/931215967230/scratchpad/crit.py` (output: "Caltech-MOTSynth S: -0.301 [-0.806,+0.191]", "Caltech-MOTSynth G: -2.755 [-3.499,-2.107]", "PersonPath22-MOTSynth S: +0.292 [-0.192,+0.792]", "Caltech E: mean -0.639 CI [-1.145,-0.170]")

2. [scope] **D10rt is in effect "LK every frame with D10's snapping". The G > −1 bar could be read
   off the known LK numbers before the run.** In timing.json, `light_frames` is 825 of 900 on Caltech
   c00_V001: RT-DETR boxes on every non-call frame. RE = D10rt − LK every is +0.25 [−0.53, +1.04] on
   PersonPath22 and +0.58 [+0.16, +1.06] on Caltech. On both failing sets D10rt is at or slightly
   above LK every. On Caltech, LK every is itself below LK s8 (E = −0.64). Any arm that roughly
   reproduces LK every would meet G's lower bound > −1 there, whatever the light detector's quality.
   On PersonPath22, E = +1.16 makes the same true. The Design Note names this risk, but the rule does
   not guard against it: no outcome compares G with E. "Sufficient" licenses only this statement:
   with the expensive detector's boxes on every frame, D10 at stride 12 is within 1 HOTA of LK s8 on
   these 80 videos. It does not license "the light detector is the cause", and it does not license
   "a better cheap detector would make D10 pass". The arm's per-frame detector cost is RT-DETR's
   cost, which the CSV does not carry (script review, Verified, light_score semantics).
   — verified by running the same command (output: "PersonPath22 RE: mean +0.251 CI [-0.526,+1.039]", "Caltech RE: mean +0.584 CI [+0.157,+1.055]"); read only (results/d28_caltech_d10rt.csv.timing.json: "light_frames": 825)

3. [confound] **The per-video light-recall correlation is a scene-difficulty proxy, and its sign on
   Caltech contradicts the hypothesis.** Within each set, light recall and RT-DETR recall correlate at
   ρ = 0.90 (PersonPath22), 0.95 (MOTSynth) and 0.96 (Caltech) across videos. Light recall also
   tracks the LK s8 HOTA level (ρ = 0.58, 0.57, 0.90). On Caltech, ρ(light recall, F) = −0.555 and
   ρ(RT-DETR recall, F) = −0.618. Videos where both detectors find more pedestrians are the ones
   where D10 loses more to LK s8. The hypothesis predicts the opposite sign. The light-specific part
   (light recall residual after regressing on RT-DETR recall) has no association with F on any set:
   ρ = +0.22 (p 0.17), −0.11 (p 0.51), +0.18 (p 0.27). The one indicator that does point toward the
   hypothesis is ρ(RT-DETR recall − light recall, S): +0.45 (p 0.004) on PersonPath22 and +0.46
   (p 0.003) on Caltech, but −0.10 on MOTSynth. It is about how much the substitution helps, not
   about why F differs between sets. None of these Spearman values should be reported as support
   for light-detector quality as the cause. The −0.555 is better read as "D10 at stride 12 loses
   more where there is more to detect", which matches finding 1's E.
   — verified by running the same command (output: "Caltech rho(light rec, rt rec) 0.959", "rtrec vs F (-0.618…)", "rho(light rec residual given rt rec, F) (0.178…, 0.271…)")

4. [confound] **"RT-DETR boxes" are not "better light boxes" on recall. The substitution also swaps
   in box consistency with the call frames.** Pooled recall at the operating thresholds:
   PersonPath22 light 0.403 vs RT-DETR 0.343; MOTSynth 0.349 vs 0.329; Caltech 0.338 vs 0.355. On
   PersonPath22 and MOTSynth, RT-DETR at 0.6 finds fewer pedestrians than the light detector at 0.5.
   What improves is precision: pooled 0.75→0.93, 0.78→0.97, 0.42→0.69. A second change comes with
   it: the snap boxes now come from the same model and score as the call-frame boxes. Calibration and
   box geometry therefore match at call boundaries, which the light detector's never do. S also
   rises more in AssA than in DetA on the failing sets (PersonPath22 +2.85 vs +1.88; Caltech +2.57
   vs +1.06). The arm cannot separate "fewer false or misplaced snaps" from "same-detector
   consistency". A claim of "light-detector quality" should say precision/box agreement, not recall.
   Goal 19 already found light thresholds 0.3–0.7 did not change PersonPath22. That fits a
   non-threshold factor (box geometry or consistency) better than a recall/precision operating point.
   — verified by running the same command (output: "PersonPath22 light: pooled recall 0.403", "rtdetr: pooled recall 0.343"; pooled precision 0.749 / 0.929, 0.776 / 0.968, 0.422 / 0.686); read only (research/diagnostics/d28_reported_output.txt: AssA and DetA lines)

5. [confound] **Caltech precision is low for both detectors. That points at the GT as much as at the
   light detector, and S is smallest there.** Caltech light precision is 0.42 pooled (mean over
   videos 0.46) against 0.75–0.78 elsewhere. RT-DETR's is 0.69 against 0.93–0.97. The light/RT-DETR
   precision ratio is lower on Caltech (0.62 vs about 0.80). But the set where the light detector's
   relative precision is worst has the smallest S (+1.66), against the hypothesis's direction.
   Caltech's absolute precision deficit for both detectors is consistent with unannotated
   pedestrians, or with "people"/"person?" crowd boxes the one-to-one distractor removal does not
   absorb (sdb/caltech.py:101 maps them to class 8; one distractor box can absorb only one
   detection). It is not specific to the light model. c08_V006 has 0 recall for both detectors and
   0 RT-DETR detections.
   — verified by running the same command (output: Caltech pooled precision light 0.422, rtdetr 0.686); read only (research/diagnostics/d28_detector_quality.csv, Caltech rows; sdb/caltech.py:101)

6. [scope] **The < 50 px bin is unreadable for both detectors, and Goal 21's small-pedestrian
   hypothesis is not tested on recall.** Recall < 50 px: PersonPath22 0.007 / 0.009 (5 % of GT),
   MOTSynth 0.004 / 0.005 (24 % of GT), Caltech 0.124 / 0.135 (49 % of GT), light / RT-DETR. The two
   detectors do not differ in this bin on any set. The bin's share is largest on MOTSynth (24 %,
   where D10 passed) apart from Caltech. Small pedestrians therefore cannot be what separates
   MOTSynth from PersonPath22. On Caltech, RT-DETR finds them no better than the light detector, so
   "D10rt reaches LK s8" says nothing about small-pedestrian recall. 50–100 px: 0.17 / 0.13 (PP22),
   0.19 / 0.17 (MOTSynth), 0.49 / 0.52 (Caltech). Any statement that "detector recall on small
   pedestrians" explains Caltech has no support here.
   — verified by running the same command (output: "lt50 share 0.490 rec 0.124" / "rec 0.135" Caltech; "lt50 share 0.237 rec 0.004" MOTSynth)

7. [noise] **The margins are well outside the bootstrap noise. Determinism is established.** The
   S lower bounds are +1.89, +1.67 and +1.29, and G's lower bounds on the failing sets are +0.95 and
   −0.23 against the −1 bar. Neither decision of the rule is near its threshold. A == B
   byte-identical on all three sets (runs/d28_run.out). Only one source of variance exists (40
   videos per set; one deterministic run, phase-averaged), and the bootstrap covers it. The rule's
   reproduced numbers match my recomputation (S, G, RE means and CIs identical with seed 20261225).
   This finding blocks nothing.
   — verified by running the same command (output: "Caltech G: mean -0.055 CI [-0.227,+0.130]", "S: mean +1.663 CI [+1.287,+2.049]"); read only (runs/d28_run.out: three "A == B")

8. [best-of-n] **One arm, one threshold: N = 1, as in the Design Note budget.** The arm was not
   tuned (config diff is light_model and light_score only: configs/d28_light_rtdetr.json vs
   configs/d10_attempt01.json). The comparison arms (LK s8, LK every, D10 s12) are the originals of
   Goals 18/20/21, not reruns. Best-of-N is not an issue, but the earlier attempts belong in any
   write-up: D10 is "attempt 1" after D25's threshold sweep on PersonPath22.
   — read only (configs/d28_light_rtdetr.json; configs/d10_attempt01.json; Design Note "Iteration budget")

9. [disjointness] **There is no held-out data. All 120 videos had already been used by gates, and
   the rule was fixed knowing the quantities that largely determine its outcome.** The intersection
   with gate data is 40/40 per set (seqs equal the originals; d28_reported.py argv check True; 40
   seqs in each original meta). The Design Note and rule were committed (0f3ea1a, 2026-12-25 09:40)
   before the run (f6baf0e, 2026-12-27 18:52), so the ordering holds. But F, LK every and LK s8 were
   known when the −1 margin and "sufficient" were defined. Finding 2 shows that E (known) nearly
   fixes G for an every-frame-RT-DETR arm. The exploratory label is correct. The outcome should be
   reported as hypothesis-generating, not as a test of the cause.
   — verified by running `for s in d24_pp22 d26_motsynth d27_caltech; do jq -r '.argv|join(" ")' results/${s}_d10.csv.meta.json | rg -o 'seqs .* --dets' | wc -w; done` (output: 42, 42, 42 = 40 seqs + 2 flag words); read only (git log: 0f3ea1a 2026-12-25 09:40:31, f6baf0e 2026-12-27 18:52:30)

10. [confound] **CPU budget: the estimate was off by about 3×, and actual CPU use was not measured.**
    Wall time was 18:52–21:44 UTC (2.87 h) for six runs (A and B × 3 sets) at 4 workers. That is about
    11.5 worker-hours against the Goal's 12 CPU-hour budget, and against the Design Note's estimate
    of "under 4 CPU-hours". No CPU-time measurement exists (timing.json holds only flow_ms and
    counters). If any worker used more than one thread (OpenCV, numpy, TrackEval), CPU-hours could
    exceed 12. The measurement scripts add more on top. Under the Goal's stop rule ("past either
    with runs unfinished, nothing more runs"), no further D28 run (for example an E-matched control,
    finding 1) fits without the owner's Ruling. The process log should record the estimate error and
    the unmeasured CPU time.
    — read only (runs/d28_run.out; git log 3090c7c 21:44:59; Design Note "Timing and cost numbers"; research/goal-22-cause-diagnosis.md "Stop rules")

11. [confound] **Minor provenance point: git_dirty is true in the D10rt metas.** The run script refuses
    to start unless sdb/, configs/ and scripts/ are clean (scripts/d28_substitute.sh:13), and the
    metas record commit f6baf0e. The dirt is the results/ files written during the run, as the script
    review predicted. This affects no number.
    — read only (results/d28_caltech_d10rt.csv.meta.json: "git_dirty": true; scripts/d28_substitute.sh:13)

## What the rule's output does and does not license

Licensed (exploratory, these 120 used videos, RT-DETR R50 at 0.6, D10 attempt 1, one deterministic run):
- With RT-DETR's boxes in place of the light detector's on every non-call frame, D10 at stride 12 gains
  +1.7 to +2.3 HOTA on all three sets, and is within 1 HOTA of LK at stride 8 on PersonPath22 and Caltech
  (rule OC-205: "sufficient" on both).

Not licensed (findings 1–6):
- "The light detector's quality is why D10 fails on PersonPath22 and Caltech but passes on MOTSynth."
  The substitution gain S does not differ between the control and the failing sets. The between-set
  difference is in G and tracks how much LK gains from every-frame detection (E).
- "Light-detector recall" or "small-pedestrian recall" as the mechanism. RT-DETR at 0.6 has lower recall
  than the light detector on two of three sets, and both detectors are near zero below 50 px.
- Any cost-side reading ("a better cheap detector would rescue D10"). The arm's per-frame boxes cost
  RT-DETR, and the arm is close to LK every frame.
- The Caltech Spearman −0.555 as evidence for the hypothesis. Its sign is against the hypothesis, and it
  is shared by RT-DETR recall.

A wording consistent with the data: "Replacing the light boxes by RT-DETR's lifts D10 by about 2 HOTA on
all three sets alike (sufficient by the pre-fixed rule on both failing sets). The difference between
MOTSynth and the failing sets is not in this lift. It is in how much more frequent expensive detection
helps LK on each set (LK every − LK s8: +5.0 MOTSynth, +1.2 PersonPath22, −0.6 Caltech)."

## Not checked
- Per-video tracker outputs, and whether D10rt's snaps actually replaced LK boxes on the frames where
  light and RT-DETR disagree. That would need runs/d28/* and a new diagnostic; not done.
- CPU time actually consumed. No measurement exists; only wall time and worker count.
- Whether Caltech's low precision comes from unannotated pedestrians or from crowd boxes. That needs
  frame inspection, outside read-only analysis of the listed files.
- Recomputing d28_detector_quality.csv from the caches. I took its per-video values as given and
  checked only aggregates and correlations derived from it.
- The partial-correlation and between-set analyses above are my own post-hoc analyses on used data.
  They carry the same exploratory status as the rule.
