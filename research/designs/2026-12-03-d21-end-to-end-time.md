# Design Note: D21, live end-to-end time per frame, D10 at stride 12 vs LK at stride 8 on DanceTrack train2 frames

Date: 2026-12-03 · Status: approved by the owner (calls OC-158..OC-164)
Goal: research/goal-15-end-to-end-time.md (direction 1 of K = 1, "D21")

## Hypothesis
On the frames of the 20 DanceTrack train2 sequences, on this machine (RTX
4070 Ti, WSL2), batch 1, one process, phase 0 of each stride, the D10
carrier (configs/d10_attempt01.json) at a fixed stride of 12 takes less
wall-clock time per frame than the LK tracker at a fixed stride of 8,
counting frame decode, the torchvision Faster R-CNN R50-FPN v2 detector on
call frames, the MobileNetV3-Large-FPN light detector on D10's non-call
frames t ≥ 2, and the tracker (LK step, association and, for D10, the box
snap): the upper bound of the paired bootstrap 95% CI of the mean
per-sequence difference D10 − LK stride 8 is below 0.

## Grounding: what was actually read or run
- sdb/detect.py `detect_sequence`: `decode_jpeg(read_file(p), device)`,
  `torch.cuda.synchronize()`, `model([transform(img)])`, person filter,
  `.cpu()`; `load_model(device, name)` for `resnet50_fpn_v2` and
  `mobilenet_v3_large_fpn`; the cached `ms_per_frame` times the forward
  only (no decode, no read).
- sdb/track.py `run_sequence(frame_files, dets, schedule, timing, carrier,
  carrier_cfg, light_dets)`: reads every frame itself (`load_gray_sized`,
  OpenCV, CPU); carrier "light" uses `light_dets` only on non-call frames
  t ≥ 2 (docstring; `timing["light_frames"]` counts them);
  `stride_schedule(k, phase)` calls frames 1+phase, 1+phase+k, ….
- scripts/d20_train2.sh and runs/d20_train2/{lk8_A,d10_A}/stride{8,12}_p0/:
  the Goal 14 tracker outputs for phase 0, one MOT file per train2
  sequence, from the same caches and config (A == B).
- data_manifest/README.md: the 20 train2 sequences, 20,077 frames; the
  checksums of runs/dets/train2 and runs/dets_light/train2; the dev
  sequences dancetrack0006, 0008, 0012, 0032, 0051 (train1) with caches in
  runs/dets/train1 and runs/dets_light/train1.
- paper/table_levels.csv (Goal note): cached detector ms per frame on
  train2, D10 at stride 12 14.45, LK at stride 8 5.39.
- No timing of any kind has been run for this direction.

## My calls
- OC-158 (harness): new module `sdb/e2e_time.py`. For one sequence and one
  arm (stride k, carrier "lk" or "light"), phase 0, two stages timed with
  `time.perf_counter` in one process:
  1. Detector stage: for each frame t in order, if t is a call frame,
     read the JPEG, decode it on the GPU, run the expensive detector,
     filter persons and copy to the CPU; for D10, if t ≥ 2 is a non-call
     frame, the same with the light detector. `torch.cuda.synchronize()`
     after decode and after the forward, so decode time and forward time
     are recorded separately and summed into the stage time.
  2. Tracker stage: `run_sequence` on the same frames with the cached
     dets (and, for D10, the cached light dets and the config), timed as a
     whole (its own CPU frame loading included).
  End-to-end ms per frame = (detector stage + tracker stage) / frames.
  The tracker stage uses the cached dets so its output can be checked
  byte for byte; the live boxes are checked against the cache (OC-161).
  A real pipeline would decode each frame once; here the detector frames
  are decoded twice (GPU and CPU). That adds the GPU decode on about 100%
  of D10's frames and 12.5% of LK stride 8's, so it counts against D10;
  decode time is reported per arm so its size is visible.
- OC-159 (arms, repeats, order): gated arms D10 stride 12 and LK stride 8,
  3 repeats each; report arms LK stride 4, LK stride 12 and every frame
  (LK with `stride_schedule(1, 0)`), 1 repeat each. Sequences in sorted
  order; before a sequence, every frame file is read once into memory
  (page cache warm, untimed); then repeats r = 1..3, the two gated arms
  in the order (D10, LK8) for odd r and (LK8, D10) for even r; then the
  three report arms. One untimed warm-up before the first sequence: 20
  frames of each detector and one `run_sequence` on 50 frames. Value per
  sequence and gated arm = median of its 3 repeats.
- OC-160 (process and host): one worker, `taskset -c 0-6,8-11`, default
  torch and OpenCV threads, `enable_deterministic()` as the cache runs,
  no other job on the host during the run. One run; a crash resumes at
  the first sequence without complete rows (rows are written per
  completed sequence) and the resume is recorded in the process log.
- OC-161 (correctness checks, before any number is used): (a) for each
  sequence the D10 and LK8 tracker rows of every repeat are byte-identical
  to runs/d20_train2/d10_A/stride12_p0 and lk8_A/stride8_p0; (b) the live
  boxes and scores of the gated arms' first repeat match the cache within
  0.01 px and 1e-4 (the cache A/B tolerance); (c) calls and light frames
  equal those of the schedule. Any failure stops the run with no result.
  Timing is not byte-reproducible, so the A == B duplicate rule applies to
  (a)–(c), not to the times; the repeats show the spread.
- OC-162 (raw file and gate mode): `results/d21_e2e_time.csv`, one row
  per (sequence, arm, repeat): seq, arm (d10_s12, lk_s8, lk_s4, lk_s12,
  lk_s1), repeat, frames, calls,
  light_frames, decode_ms, det_ms, track_ms, e2e_ms_per_frame; plus a
  `.meta.json` (commit, GPU name, driver, torch version, caches' sha256).
  `G-0049 results/d21_e2e_time.csv` in sdb/gate_stats.py: the 20 train2
  sequences of the manifest; per sequence median over repeats of D10 −
  median of LK8; 97.5th percentile of 10,000 bootstrap means (numpy
  `default_rng(20261203)`, each draw `rng.integers(0, 20, 20)`); sentinel
  +1e9 unless every sequence has exactly 3 repeats of both gated arms.
- OC-163 (harness check): `scripts/d21_e2e.sh` with `D21_SMOKE=1` runs 2
  dev sequences (dancetrack0006, 0008) of train1 with their train1
  caches, first 200 frames, output to runs/scratch/; checks (a)–(c)
  against a fresh `run_sequence` on the cache. Nothing from it is
  reported. The gate run refuses unless the Ledger has
  "Gate-committed · G-0049" and sdb/ and configs/ are clean.
- OC-164 (reported, not gated): per arm, mean over sequences of
  end-to-end, detector, decode and tracker ms per frame for all five arms,
  and the spread of the three repeats; in the outcome note after the gate
  evaluation.

## Iteration budget
None: both arms are fixed (Goals 07 and 14); no algorithm tuning (Goal
15). Only the harness is checked, on 2 dev sequences of train1.

## Proposed Gates
- G-0049 (end-to-end time, DanceTrack train2 frames, 20 sequences):
  per sequence, median over 3 repeats of end-to-end ms per frame of D10
  at stride 12 (phase 0) minus that of LK at stride 8 (phase 0); upper
  bound of the paired bootstrap 95% CI of the mean difference (seed
  20261203) < 0. Bar from the owner's Goal 15 Ruling.

## Timing and cost numbers
- End-to-end ms per frame: JPEG read and GPU decode plus detector forward
  on the frames each arm calls a detector on (D10: expensive on calls,
  light on non-call frames t ≥ 2; LK: expensive on calls), plus the whole
  `run_sequence` (CPU frame loading, LK step, association, D10's snap),
  divided by the frames of the sequence. Live, not cached; both arms time
  the same kinds of work in the same process. Unit ms per frame.
- Decode is counted twice on detector frames (OC-158), against D10.
- Detector, decode and tracker ms per frame: the parts of the above,
  reported.
- The cached detector times of the report (Section 3.4) are not used.

## Scope of claim
A pass licenses: "on the frames of the 20 DanceTrack train2 sequences, on
one RTX 4070 Ti under WSL2, batch 1, one process, phase 0, the D10 carrier
at stride 12 took less end-to-end time per frame than LK at stride 8". A
fail licenses the converse as "did not show less time". Neither licenses
claims about other hardware, batching or pipelined deployment, other
phases, strides or datasets, energy, or accuracy (Goal 14 covers
accuracy).

## Non-goals
- Speeding up either arm; a pipelined or batched implementation; other
  hardware.

## Named risk
The cached detector times (14.45 against 5.39 ms) already favour LK at
stride 8 by more than any plausible tracker difference, so the gate is
likely to fail; the answer is then negative. Seen as a positive CI lower
bound of the difference.

## Other risks
- Host load or GPU clock changes between repeats; the alternating order
  and the median of 3 limit, but do not remove, this.
- The CPU instability of this host (Ledger 2026-11-05) can crash the run;
  resume per sequence (OC-160).
- Live GPU boxes may differ from the cache beyond tolerance (cuDNN
  nondeterminism); check (b) stops the run, and the owner decides.
