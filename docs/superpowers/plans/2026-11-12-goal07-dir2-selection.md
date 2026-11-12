# Goal 07 Direction 2: Selection Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Task 1 (code). Tasks 2–4 are done by the Orchestrator: long jobs, then the selection note.

**Step 4 answers (research-cycle):** the plan evaluates no gate; it runs long jobs (the instrumented and oracle replays, research-orchestrator:long-job); it has 4 tasks; it writes a results-stating note (the selection note, claim-audited before commit). So it is not lite mode.

**Status:** this is a selection analysis before Goal 07 direction 2's Design Note. The Goal 06 precedent is research/designs/2026-11-09-goal06-direction2-selection.md. No candidate of direction 2 is run. Only two kinds of replay run: the closed D10 carrier unchanged, and oracle carriers that read dev GT. Oracle numbers are bounds, not results. Val is not touched.

**Goal:** Find out, hypothesis by hypothesis, why D10's boxes slide off their people between expensive-detector calls on dev, and how much MOTA and DetA each fix could recover at most. Then the owner picks direction 2.

**Architecture:**
- `sdb/track.py` `run_sequence` gains an optional `snap_hook`. With None it is byte-identical to D10.
- Diagnostics scripts under `research/diagnostics/` use the hook:
  - a logging hook classifies every "lost localization" event of the unchanged D10 carrier;
  - oracle hooks replace the snap decision using dev GT, one hypothesis per oracle, to bound what fixing it is worth.
- Replays run on 3 of the 12 stride-12 phases (0, 4, 8), 45 train sequences, A/B, ≤ 4 workers.

**Tech Stack:** as D10 (numpy, OpenCV LK, TrackEval vendored).

**Spec:**
- Owner request 2026-11-12: "побудуй план перевірки всіх гіпотез по черзі, та після цього виберемо напрямок що найбільше перспективно дозволяє підійти до отримання результату".
- Ledger Ruling 2026-11-12 "Goal 07 direction 2: MOTA and DetA not lower on average than LK stride 8".
- Grounding: research/diagnostics/d10_error_decomp_output.txt (exploratory, dev). On dev, D10 against LK stride 8: FN +160.41, FP +161.78, the same number of output boxes, LocA −1.14.

## Hypotheses (checked in this order)

A track's **own person** is the GT id matched to the track's reported box at its last call frame (Hungarian, IoU ≥ 0.5).

A **lost-localization event** is a pair (track, frame t) where:
- t is a non-call frame;
- the track is reported (misses == 0) and has an own person g;
- g is present at frame t;
- IoU(reported box, g) < 0.5.

Each event counts once as an FN and once as an FP.

- **H0 (premise):** lost-localization events account for most of D10's FN and FP excess over LK stride 8. Check: events per sequence of D10 against (FN − FN of LK stride 8). If H0 fails, stop and report: the other hypotheses assume it.
- **H1 (veto):** at frame t the D10 Hungarian step paired the track with a light box j with IoU(j, g) ≥ 0.5, and the ambiguity veto blocked it.
- **H2 (out of reach):** a light box j with score ≥ 0.5 and IoU(j, g) ≥ 0.5 exists, but the track was not paired with it. Bands of IoU(pre-snap box, j): [0.3, 0.5), [0.1, 0.3), [0, 0.1). Separate count: j was taken by another track.
- **H3 (light miss):** no light box with score ≥ 0.5 has IoU ≥ 0.5 with g. Sub-counts: one exists with score in [0.2, 0.5); none at any score.
- **H4 (wrong snap):** the track was snapped at t to a light box j with IoU(j, g) < 0.5.
- **H5 (drift with time):** the share of reported tracks in an event, by frames since the last call, 1..11. Accumulated LK drift predicts a rise with distance; an error at the first frames predicts a flat curve.

Each event is classified once: H4, else H1, else H2, else H3. H5 is a breakdown of all events. The classes are exclusive, and with H0's total their counts sum to it.

**Oracle bounds** (dev GT picks; not reachable; each adds to D10 unchanged):
- **O1:** a vetoed pair is snapped when its light box is the track's own person (IoU(j, g) ≥ 0.5).
- **O2:** a track not snapped by D10 is snapped to its own person's light box (score ≥ 0.5, IoU(j, g) ≥ 0.5), whatever IoU it has with the track, if no other track took j.
- **O3:** O2 with score ≥ 0.2.
- **O4:** O1 + O2 + O3, and every H4 snap reverted to the pre-snap box.
- **O5:** ceiling: every reported track's box between calls is set to its own person's GT box when g is present.

Each oracle is reported as HOTA, DetA, MOTA and IDSW against LK stride 8. D10 unchanged on the same 3 phases is the reference row.

## Global Constraints

- Data:
  - dev only: `data/sportsmot/train`, 45 sequences, sorted directory listing;
  - caches `runs/dets/sportsmot_train` and `runs/dets_light/sportsmot_train`;
  - no file under `data/sportsmot/val` or `runs/*/sportsmot_val*` is read.
- Carrier config: `configs/d10_attempt01.json` (sha256 5f380186…f0d8), unchanged in every replay.
- Phases: stride12 phases 0, 4 and 8 only, for every replay. The LK stride 8 reference is the 8 phases of `results/d10_dev_base.csv`. The D10 reference is the same 3 phases of `results/d10_dev_attempt01.csv`.
- Every replay runs twice (A, B) with ≤ 4 workers and one thread per worker. CSVs and tracker files A == B (scripts/ab_check.sh).
- The no-op check: the logging replay's tracker files for phases 0, 4, 8 are byte-identical to `runs/d10_dev/attempt01_A/stride12_p{0,4,8}/`.
- All numbers are exploratory dev numbers. In the selection note each is labelled "an exploratory …" in its own clause; oracle rows are labelled bounds.
- Outputs:
  - CSVs and summaries: `research/diagnostics/goal07_dir2_*`;
  - replay run dirs: `runs/goal07_dir2/` (git-ignored);
  - the selection note: `research/designs/2026-11-12-goal07-direction2-selection.md`.

## Review Focus

- `snap_hook=None` leaves run_sequence output byte-identical for carrier "light" with and without amb_iou, and for "lk" (test against the existing golden tests and the no-op replay).
- The hook is called on every non-call frame t ≥ 2 with tracks, including frames with no light box at score ≥ 0.5 (oracle O3 needs those frames) (test).
- Own-person assignment uses only call frames and reported boxes. A track born at a call gets its own person at that call; a track with no GT match at its last call has none and enters no event (test on a hand-built 2-track, 3-frame case).
- Event classes are exclusive and sum to the event total per sequence (assert in the script, test on a hand-built frame).
- Oracle hooks read GT only through the own-person map and the frame's GT boxes; O5 changes boxes only for reported tracks with g present (test).

---

### Task 1: `snap_hook` in run_sequence and the event / oracle library

**Files:**
- Modify `sdb/track.py`:
  - `snap_boxes` gains an optional `detail: dict | None`;
  - `run_sequence` gains `snap_hook`.
- Create `research/diagnostics/goal07_dir2_lib.py`: own-person map, event classifier, oracle hooks.
- Create the runners `research/diagnostics/goal07_dir2_events.py` (Task 2) and `research/diagnostics/goal07_dir2_oracles.py` (Task 3). Each takes `--runs DIR --out CSV` and replays the 45 train sequences at phases 0, 4, 8 with `configs/d10_attempt01.json` and ≤ 4 workers. They are run twice by the Orchestrator for A/B.
- Test `tests/test_track.py`, `tests/test_goal07_dir2_lib.py`.

**Interfaces:**
- `snap_boxes(..., stats=None, detail=None)`. If `detail` is a dict, it gets the lists `detail["pairs"]` (Hungarian pairs (i, j) with IoU ≥ snap_iou), `detail["vetoed"]` and `detail["snapped"]`, as lists of (i, j).
- `run_sequence(..., snap_hook=None)`, carrier "light" only. On every non-call frame t ≥ 2 with tracks, it calls:

  ```
  snap_hook(t: int, tids: list[int], reported: list[bool],
            pre: np.ndarray (N,4), light_all: np.ndarray (M,4), light_scores: np.ndarray (M,),
            out: np.ndarray (N,4), detail: dict) -> np.ndarray (N,4)
  ```

  - `pre` holds the boxes after LK and before the snap.
  - `light_all` and `light_scores` hold every light box of frame t, unfiltered.
  - `out` and `detail` are D10's snap result, indexed into the score-filtered light boxes. `detail["light_idx"]` maps those indices to rows of `light_all`.
  - The returned boxes replace the track boxes. On frames with no filtered light box, `out` = `pre` and the detail lists are empty.
- `goal07_dir2_lib.own_person(rows, gt, call_frames) -> dict[(tid, t), gid]` holds, for every reported row of a non-call frame, the own person id.
- `classify(t, tids, reported, pre, light_all, light_scores, out, detail, gt_t, own) -> list[(tid, cls)]`, where cls ∈ {"H1", "H2a", "H2b", "H2c", "H2taken", "H3low", "H3none", "H4"} for event tracks only. H2a, H2b and H2c are the IoU bands of H2 in that order.
- `make_oracle(name, gt, own) -> snap_hook`, for name ∈ {"O1", "O2", "O3", "O4", "O5"}.
- GT is loaded once per sequence as `dict[int frame, (ids (K,), boxes (K,4) xyxy)]` from `gt/gt.txt`.

- [ ] Failing tests:
  - `test_snap_hook_none_is_d10_identical`: carrier light with amb_iou 0.3, the golden output with and without the new argument.
  - `test_snap_hook_called_on_frames_without_light_boxes`.
  - `test_snap_detail_lists` (pairs ⊇ vetoed ∪ snapped, disjoint vetoed and snapped).
  - `test_own_person_from_last_call_only`.
  - `test_classify_exclusive_and_total`: a hand-built frame with one event of each class.
  - `test_oracle_o5_only_reported_with_gt`.
  - `test_oracle_o1_snaps_only_own_person_vetoed`.
  - RED.
- [ ] Implement. Smoke, not a long job: one train sequence, phase 0, logging hook. Its tracker file must equal `runs/d10_dev/attempt01_A/stride12_p0/<seq>.txt`, and the event classes must sum to the total. Report the exact commands for Tasks 2 and 3.
- [ ] Full suite PASS; commit.

### Task 2: H0–H5 on the unchanged D10 carrier (Orchestrator, long job; about 25 min per pass, A + B about 50 min)
- [ ] `research/diagnostics/goal07_dir2_events.py` (written in Task 1) runs the logging replay (A/B) and the no-op check. It writes `research/diagnostics/goal07_dir2_events.csv`, one row per (phase, seq, class, frames since call), and prints:
  - H0: events per sequence against the FN excess over LK stride 8, from research/diagnostics/d10_error_decomp.csv;
  - the class shares for H1–H4;
  - the H5 curve.
- [ ] If H0 fails (events explain less than half of the FN excess), stop: report to the owner before Task 3.
- [ ] Commit the CSV and the output.

### Task 3: oracle bounds O1–O5 (Orchestrator, long job; 5 oracles × about 25 min per pass, A + B about 4 h 10 min; no GPU)
- [ ] `research/diagnostics/goal07_dir2_oracles.py` runs O1–O5 (A/B each) and scores them with TrackEval as in research/diagnostics/d10_error_decomp.py. It writes `research/diagnostics/goal07_dir2_oracles.csv` and prints:
  - per oracle: HOTA, DetA, DetRe, DetPr, LocA, MOTA, IDSW;
  - paired mean differences against LK stride 8, with the number of sequences below LK stride 8 for MOTA and DetA;
  - the share of D10's MOTA gap each oracle closes.
- [ ] Commit the CSV and the output.

### Task 4: selection note (Orchestrator)
- [ ] Write `research/designs/2026-11-12-goal07-direction2-selection.md`. Its content:
  - the H0–H5 results;
  - the oracle table;
  - for each hypothesis, the candidate fixes that use the same light detector, with how much of the gap the oracle says each can reach;
  - a ranked recommendation with reserves, as in the Goal 06 note.
- [ ] claim_scan, claim audit (fresh subagent), fixes, scoped re-audit; then commit. Ledger `Ruling`s for the audit verdicts.
- [ ] Ask the owner to choose direction 2. Record the owner's choice as a `Ruling`. The Design Note follows (research-cycle step 2).
