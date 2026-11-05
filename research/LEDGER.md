# Research Ledger — stream-detection-budget

Append-only. Never edit or delete an entry; correct it with a new entry
that references the old one. Format: draft v0 (spec §4.2).

Kinds: Ruling · Gate-committed · Gate-evaluated · Override ·
Direction-opened · Direction-closed · Parked-finding ·
Goal-opened · Concept-review · Goal-closed

<!-- entry template
## YYYY-MM-DD · <Kind> · <short title>
- Decision: <one line>
- Why: <reasoning>
- Cost if wrong: <what breaks, how it would be noticed>
- Evidence: <file path / commit / gate id>
  (Gate-committed: exactly the line printed by the research-gate skill's
   `gate_check.py record` command,
   i.e. `- Evidence: research/gates/<id>.toml @ <commit> sha256:<hex>`)
- Source: <plan ledger line or conversation, if promoted>
-->

## 2026-11-05 · Ruling · Practice selection for stream-detection-budget
- Decision: Adopt practices 1 (design before plan), 2 (pre-committed gates), 3 (cheap before expensive), 4 (unspent data), 5 (iteration budgets), 8 (independent recomputation), 9 (results critique), 10 (claim audit), 11 (decision ledger), 12 (long jobs and resources), 13 (measuring the process). Minimal: 7 (plan code is a draft), following its "Minimal version without the plugin". Skip: 6 (parallel variants), on the stated condition that the confidence-triggered rule and the fixed-stride baseline are each one configuration fixed in advance; any sweep of variants (e.g. several confidence thresholds compared by result) needs a new Ruling that adopts 6 first.
- Why: The claim is a comparison (triggered detection vs a fixed stride at equal average cost) where the bar and the operating point could drift after the data is seen; detector runs over MOT video are GPU jobs long enough to lose; off-the-shelf detector/tracker code is called, so its signatures are read, but nothing is patched in depth.
- Cost if wrong: If 6 is skipped while thresholds are in practice tuned on results, the reported comparison is a hidden best-of-N; noticed when more than one configuration of a rule reaches a gate. If 7 is too light, a wrapper binds to a wrong API and runs produce wrong outputs; noticed by recomputation (8) or a failed smoke test.
- Evidence: /home/consul/prjs/research-methodology/playbook/README.md (selection table)
- Source: conversation 2026-11-05: the owner accepted the proposal ("погоджуй пропозицію") in which 1–5, 8–13 were adopted, 7 minimal, 6 skipped if each rule is one pre-specified configuration.

## 2026-11-05 · Ruling · Primary metric HOTA
- Decision: The Goal's primary accuracy metric is HOTA, computed with TrackEval; IDF1, MOTA, DetA and AssA are reported as secondary metrics, and no gate decides on them unless a gate names them before its run.
- Why: HOTA balances detection and association. Sparse detection degrades both (boxes drift and identities switch), so a single metric that sees both fits the question.
- Cost if wrong: An effect that only shows in identity (IDF1) could be diluted in HOTA. Noticed when the secondary metrics disagree with HOTA, which is reported, not gated.
- Evidence: research/goal-01-confidence-triggered-detection.md
- Source: conversation 2026-11-05, owner chose "HOTA (Recommended)".

## 2026-11-05 · Ruling · Benchmark and split: DanceTrack, dev from train, gate on val
- Decision: The benchmark is DanceTrack. Dev and iteration data come from the train split only; the val split (25 sequences, public GT) is gate data, unspent: no run of any direction's intervention or baseline is scored on val before its gate is committed. The exact dev subset is fixed in the first Design Note. Licence (per the DanceTrack repository, to be confirmed at download and recorded in data/README): videos for non-commercial research only, annotations CC BY 4.0. This project is non-commercial research.
- Why: Val gives 25 sequences of gate data with public GT, against 7 for MOT17 train. Dancers who look alike and move nonlinearly stress a cheap appearance-free tracker, which is where a confidence trigger should matter.
- Cost if wrong: Results may not transfer to pedestrian MOT (MOT17/20), so claims are scoped to DanceTrack. If val were touched early, the gate would not be fresh; noticed by a gate_check audit and the run logs.
- Evidence: research/goal-01-confidence-triggered-detection.md
- Source: conversation 2026-11-05, owner chose "DanceTrack (Recommended)".

## 2026-11-05 · Ruling · Detector, tracker and licences
- Decision: Detector: torchvision `fasterrcnn_resnet50_fpn_v2` with COCO weights, person class only, no fine-tuning (torchvision code BSD-3-Clause; weight terms to be confirmed and recorded at download). Cheap tracker: per-box Lucas–Kanade optical flow (OpenCV, Apache-2.0); the box moves by the median flow of points tracked inside it, and its confidence comes from forward–backward error and the fraction of surviving points. Association at detection frames: own SORT-style IoU plus Hungarian matching (scipy, BSD-3). Evaluation: TrackEval (MIT), vendored at a pinned commit.
- Why: All licences are permissive and no training is needed. The tracker looks at the image between detections, so it has a confidence signal that a Kalman-only predictor (ByteTrack) lacks. AGPL Ultralytics was avoided.
- Cost if wrong: Faster R-CNN is slow, which makes every-frame baselines cost GPU time against the 10 h budget; this is checked by timing in the first direction. A detector weaker than DanceTrack-tuned ones lowers absolute HOTA, so claims are relative and within this stack.
- Evidence: research/goal-01-confidence-triggered-detection.md
- Source: conversation 2026-11-05, owner chose "torchvision + LK flow (Recommended)".

## 2026-11-05 · Ruling · Python environment
- Decision: Project-local `.venv` (git-ignored) created with `python3 -m venv` on system Python 3.12.3, with pip installing from a pinned `requirements.txt` (torch/torchvision CUDA 12.x wheels, opencv-python-headless, numpy, scipy). TrackEval is vendored at a pinned commit. Nothing is installed outside the repository.
- Why: There is no uv or conda on the host; this keeps the environment reproducible and contained.
- Cost if wrong: Slower installs and no lockfile hashes. Reproducibility then rests on exact pins plus `pip freeze` output, which is committed.
- Evidence: requirements.txt (to be committed with the environment set-up)
- Source: conversation 2026-11-05, owner chose "python -m venv + pip (Recommended)".

## 2026-11-05 · Goal-opened · Confidence-triggered detection vs fixed stride on DanceTrack
- Decision: Open Goal 01 with K = 3, M = 3, budget of 10 GPU-hours and calendar time to 2026-11-12.
- Why: The starting question from ADR-0026, worded with the owner's metric, benchmark and stack Rulings above.
- Cost if wrong: A badly scoped Goal spends directions on the wrong question; caught at the concept review.
- Evidence: research/goal-01-confidence-triggered-detection.md
- Source: conversation 2026-11-05, owner chose K = 3 and "10 GPU-hours, 1 week".

## 2026-11-05 · Ruling · Accuracy margin vs every-frame; call budget and stride margin wait for a baseline curve on train
- Decision: The confidence-triggered rule may lose at most 5 HOTA points (absolute) against every-frame detection. The call budget (fraction of frames sent to the detector) and the required improvement over an equal-cost fixed stride are not fixed yet. The owner asked for "5%" over the stride, and that is held until a baseline-only measurement of HOTA versus call fraction (every frame; fixed strides 2, 4, 8 with the LK-flow tracker) on a few DanceTrack train sequences shows where the curve bends. No trigger rule is run in that measurement, and val is not touched.
- Why: At half the calls (stride 2 at 20 fps), stride likely sits within 1–2 HOTA points of every-frame (a guess), so a 5% bar over stride could be out of reach by construction. The informative operating point may be sparser; the curve decides that before any gate is committed.
- Cost if wrong: If the budget or margins are chosen after seeing the trigger rule's results, the bar moves; prevented by measuring only baselines now and committing the gate before any trigger run. The measured train sequences become spent dev data and are listed in the Design Note.
- Evidence: research/goal-01-confidence-triggered-detection.md; baseline curve to be committed under results/
- Source: conversation 2026-11-05: owner said "5 points" (absolute, vs every-frame), "5%" (vs equal-cost stride) and "yes" to measuring the baseline curve first.

## 2026-11-05 · Ruling · Call budget 1/16, stride bar 5% relative, paired bootstrap on val
- Decision: Direction 1's gate compares at a call budget of 1 in 16 frames (6.25%): the confidence-triggered rule may call the detector at most as often as the fixed stride 16 on each sequence. Pass needs all three: (a) mean over val sequences of per-sequence HOTA(trigger) ≥ mean per-sequence HOTA(every frame) − 5 points; (b) mean per-sequence HOTA(trigger) − mean per-sequence HOTA(stride 16) ≥ 0.05 × mean per-sequence HOTA(stride 16); (c) the 95% paired bootstrap CI (10,000 resamples over the 25 val sequences, fixed seed) of the per-sequence difference trigger − stride 16 has a lower bound > 0. This supersedes the "5%" held open in the 2026-11-05 Ruling "Accuracy margin vs every-frame; call budget and stride margin wait for a baseline curve on train"; the 5-point margin is unchanged.
- Why: On the 5 train dev sequences (results/baseline_curve_train_dev*.csv, baseline only), stride 2 ties every frame (−0.1) and stride 8 is within 5 points (−4.0), so neither margin binds there; at stride 16 (−7.4) both do. Per-sequence spread of about ±4 points calls for a paired test over sequences.
- Cost if wrong: The 1/16 operating point may favour or penalise the trigger compared with other budgets; claims are scoped to 1/16. A bootstrap over 25 sequences treats sequences as exchangeable, so it says nothing about other scene types.
- Evidence: results/baseline_curve_train_dev.csv, results/baseline_curve_train_dev_sparse.csv @ 97f9d14
- Source: conversation 2026-11-05: owner chose "1 in 16 (6.25%)", "5% relative", "Bootstrap CI > 0".

## 2026-11-05 · Ruling · Stride 16 as a 16-phase mean
- Decision: In the dev proxy and in G-0001 bars (b) and (c), the stride-16 HOTA of a sequence is the mean over the 16 phases (phase p calls frame 1 and every frame t with (t − 1 − p) mod 16 = 0). Every frame stays a single run. This refines the 2026-11-05 Ruling "Call budget 1/16, stride bar 5% relative, paired bootstrap on val", whose "stride 16" meant this from now on.
- Why: Per-sequence HOTA moves by a few points with the schedule's alignment (baseline curve spread about ±4); one phase can land lucky or unlucky for the stride. Detections are cached, so the mean costs only CPU.
- Cost if wrong: None for fairness. CPU time of about 1–2 h on val; if it overruns, it is a long job under practice 12, not a reason to drop phases.
- Evidence: research/designs/2026-11-05-budgeted-confidence-trigger.md
- Source: conversation 2026-11-05: builder check question 5; owner chose "Mean over 16 phases (Recommended)".

## 2026-11-05 · Direction-opened · D1 budgeted confidence trigger at 1 in 16
- Decision: Open direction 1 of Goal 01 as described in its approved Design Note: a budgeted trigger on LK point-survival confidence, 10 sequential attempts on 5 train dev sequences, gate G-0001 on DanceTrack val.
- Why: The baseline curve puts the bend between 1/8 and 1/16; both gate bars bind at 1/16.
- Cost if wrong: One of K = 3 directions spent; claims scoped as in the note.
- Evidence: research/designs/2026-11-05-budgeted-confidence-trigger.md
- Source: conversation 2026-11-05: owner "approve, go ahead".

## 2026-11-05 · Gate-committed · G-0001 D1: trigger beats phase-mean stride 16 by >= 5% relative HOTA on val
- Decision: Commit G-0001 for direction 1 before any trigger run and before val is downloaded.
- Why: Bars from the owner's Rulings of 2026-11-05; one number per gate (ADR-0012); the Design Note's validity check (d) is a hard assertion in sdb/run_schedules.py, not a gate.
- Cost if wrong: A bar that misreads the owner's intent; noticed at results-critique; changing it later would be moving the bar.
- Evidence: research/gates/G-0001.toml @ d21f8d1ba62b sha256:7f5f4723d2a18a0d816e20b8f5d73bd4d07f903d5895fd1a62360e1e784033ee

## 2026-11-05 · Gate-committed · G-0002 D1: trigger within 5 HOTA points of every-frame detection on val
- Decision: Commit G-0002 for direction 1 before any trigger run and before val is downloaded.
- Why: Bars from the owner's Rulings of 2026-11-05; one number per gate (ADR-0012); the Design Note's validity check (d) is a hard assertion in sdb/run_schedules.py, not a gate.
- Cost if wrong: A bar that misreads the owner's intent; noticed at results-critique; changing it later would be moving the bar.
- Evidence: research/gates/G-0002.toml @ d21f8d1ba62b sha256:8f8855ee72e832c302ce0d8d0b35aeb7f81e855adc461154f0691630f41096a6

## 2026-11-05 · Gate-committed · G-0003 D1: paired bootstrap 95% CI lower bound of trigger - stride 16 HOTA > 0 on val
- Decision: Commit G-0003 for direction 1 before any trigger run and before val is downloaded.
- Why: Bars from the owner's Rulings of 2026-11-05; one number per gate (ADR-0012); the Design Note's validity check (d) is a hard assertion in sdb/run_schedules.py, not a gate.
- Cost if wrong: A bar that misreads the owner's intent; noticed at results-critique; changing it later would be moving the bar.
- Evidence: research/gates/G-0003.toml @ d21f8d1ba62b sha256:554b9f3c490777611debcee7e0b130fb03501bd4b152207d8174dfc49c3917d6

## 2026-11-05 · Ruling · Host CPU instability: every result-producing job runs twice and must match
- Decision: From now on, every job that produces numbers used for a decision (detection caches, tracker/evaluation CSVs, baseline curve, dev attempts, val gate CSV) runs twice independently, with at most 4 workers. It is accepted only if both outputs agree: CSVs byte-identical (sha256); detection caches identical in per-frame box counts with max absolute differences of boxes ≤ 0.01 px and scores ≤ 1e-4 (GPU convolution may be non-bitwise-deterministic). A mismatch means neither copy is used; the job runs again. The train detection cache and the committed baseline curve (97f9d14) are re-checked the same way before further use. Both copies' sha256 are recorded with the result.
- Why: The host CPU is an Intel i9-14900K (Raptor Lake). Identical deterministic TrackEval work on identical files gave two segfaults at different points, one Python exception inside HOTA arithmetic and one clean pass (process-log 2026-11-05). Crashes are caught by the long-job done criterion, but a silent bit flip in a value would not be. Only a second, independent computation detects it.
- Cost if wrong: About 2× CPU time and about 1 extra GPU-hour for val detection. If the instability is in software rather than hardware, the duplicate check still holds (it detects any non-determinism). It does not detect an error that happens identically in both runs, which a random hardware fault essentially never does.
- Evidence: runs/d1_dev/base_crashed.time, runs/d1_dev/base.time (faulthandler trace in numpy allocation), kernel log "general protection fault ... python3.12" 2026-11-05; /proc/cpuinfo model name.
- Source: conversation 2026-11-05: owner chose "Duplicate runs + fewer workers (Recommended)".
