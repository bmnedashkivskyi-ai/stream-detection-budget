---
title: "Detector Calls and Box Carriers in Video Multi-Object Tracking: Fifteen Research Questions with Pre-committed Gates, Mostly Negative"
author: "Bogdan Nedashkivskyi"
date: "December 2026"
---

# Abstract

When a person detector runs on every frame, it dominates the cost of
tracking-by-detection in video. Two levers can reduce it: calling the
expensive detector only when the tracker seems to need it, and carrying
boxes between calls with something better than a point tracker. We report
fifteen research questions ("Goals") on these levers, asked in sequence
under one protocol. Acceptance gates were committed to version control
before their candidate arm ran on the gate data, settings were iterated only on a development
split, and each held-out gate was evaluated once and recomputed blind by a
separate agent. Nine Goals reached a gate (eight on held-out data); six
closed on their development bars. The detector is an unfiltered COCO-person Faster R-CNN,
so on SportsMOT every arm works in a false-positive-dominated regime (HOTA
about 30, MOTA about −150). With the LK carrier on DanceTrack,
D1 and D3–D6 did not meet their development bars (a 5% relative HOTA
margin over stride 16 at 1 in 16, or HOTA not below stride 8 at 1 in 12,
on five dev sequences); D7 met its development bar on attempt 2 of 2 (after seven D6 attempts) and then failed its
held-out gate, non-inferiority to stride 8 by 1 HOTA point on DanceTrack
val (G-0015); an advantage over stride 12 at about the same calls was not
shown. A carrier that re-anchors Lucas–Kanade (LK)
tracks to a cheap detector on every non-call frame (D10) kept HOTA within
one point of LK at stride 8 on SportsMOT val with about two thirds of the
expensive calls (a single pre-pinned attempt; MOTA and DetA were worse),
and the same non-inferiority and identity-switch bars passed again on a
fresh split in another domain, DanceTrack train2 (single pre-fixed run),
but it runs the cheap detector on almost every frame; a
cheaper variant failed its development bars, and on DanceTrack val D10 did
not show a higher HOTA than LK at stride 4 while spending more cached
detector time. Timed live end to end on the DanceTrack train2 frames
(detector and tracker run serially, batch 1, one phase, one run on one
RTX 4070 Ti, torch default detector settings), D10 at
stride 12 did not show less time per frame than LK at stride 8; it took a
measured 10.4 ms per frame more, mostly detector time. The one robust positive change to the LK carrier itself is a background-motion mask
that improved plain LK at equal calls (stride 12) on SportsMOT val (HOTA
+0.63, video-clustered 95% CI [0.275, 0.952]; the configuration was the
best of two development attempts). Other carrier changes passed only
inside the noise or showed no difference. Code, gates, decision ledger and
per-sequence results are released.

**Анотація (українською).** Запуск детектора людей на кожному кадрі
визначає більшу частину вартості трекінгу «виявлення, потім
відстеження». Ми перевірили два способи її зменшити: викликати дорогий
детектор лише тоді, коли трекер цього потребує, і переносити рамки між
викликами чимось кращим за точковий трекер Лукаса–Канаде (LK). П'ятнадцять
дослідницьких питань пройшли один протокол: пороги прийняття фіксувалися
в системі контролю версій до запуску кандидата на даних порогу, налаштування підбиралися лише
на наборі для розробки, а кожен поріг на відкладених даних оцінювався
один раз і незалежно перераховувався. Дев'ять питань дійшли до порогу
(вісім — на відкладених даних), шість закрилися на порогах розробки. Детектор не фільтрує хибні
спрацьовування класу «людина», тож на SportsMOT усі варіанти працюють за
HOTA близько 30 і MOTA близько −150. Правила виклику D1 і D3–D6 (з LK на DanceTrack) не досягли
своїх порогів на розробці (відносна перевага 5% HOTA над кроком 16 при 1
виклику на 16 кадрів або HOTA не нижча за крок 8 при 1 на 12); D7 досяг
порогу на розробці з другої спроби (після семи спроб D6), але не довів не-гіршості щодо кроку 8 на DanceTrack
val, а перевага над кроком 12 за приблизно тієї ж кількості викликів не
показана. Переносник D10, який
прив'язує LK-треки до дешевого детектора на кожному кадрі без виклику,
утримав HOTA в межах одного пункту від LK з кроком 8 на SportsMOT val,
роблячи близько двох третин дорогих викликів (єдина спроба; MOTA і DetA
гірші), і ті самі пороги не-гіршості та перемикань ідентичності знову
пройдено на нових даних з іншого домену, DanceTrack train2 (один
заздалегідь зафіксований прогін), але дешевий детектор
працює майже на кожному кадрі; дешевший варіант не втримав якість, а на
DanceTrack val D10 не показав вищої HOTA, ніж LK з кроком 4, витрачаючи
більше часу детекторів. За наскрізним вимірюванням часу на кадрах
DanceTrack train2 (детектор і трекер послідовно, batch 1, одна фаза,
один прогін, одна RTX 4070 Ti, стандартні налаштування torch) D10 з кроком 12 не показав меншого часу на кадр, ніж LK з
кроком 8: виміряно на 10,4 мс на кадр більше, переважно через детектори.
Єдина надійна позитивна зміна самого LK — маска
руху фону, що покращила звичайний LK за однакових викликів (крок 12) на
SportsMOT val (HOTA +0.63; найкраща з двох спроб на розробці). Код, пороги, журнал рішень і сирі результати відкрито.

**Keywords:** multi-object tracking; adaptive detection; detection
scheduling; optical flow; negative results; pre-registration; HOTA.

# 1 Introduction

Tracking-by-detection systems run an object detector and link its boxes
over time. A two-stage detector costs tens of milliseconds per frame on a
desktop GPU, so run on every frame of a video it is the dominant cost;
once it is strided, the tracker's own CPU cost (not counted in the
cached detector times reported here; Goal 15 measures it once) can
matter as well. The obvious saving is to
call the detector only on some frames and let a cheap tracker carry the
boxes in between, as fixed-stride baselines and keyframe propagation
methods do [@zhu2017dff; @zhu2018highperf]. Two questions follow. *When*
should the expensive detector be called: on a fixed stride, or when a
signal says the tracker is drifting [@luo2019dort]? And *how* should boxes
be carried between calls: by a point tracker such as Lucas–Kanade
[@lucas1981iterative; @bouguet2000pyramidal], or by something that looks
at the image again, such as a cheap detector [@liu2019lookingfast;
@mao2019catdet] or a single-object tracker per track?

This report collects fifteen research questions on these two levers,
asked in sequence on public multi-object tracking (MOT) benchmarks. Its
value lies less in any single method than in how the answers were obtained
and in the fact that most of them are negative. Each question had its
acceptance bars written into version control before the candidate ran on
the data that would test it; settings were tuned only on a separate development
split; each held-out bar was evaluated once, with the value recomputed by
an agent that saw only the metric definition and the raw files; every gate
evaluation was read by an adversarial critic; and texts stating results
were audited claim by claim against their sources. Under these rules several results that would
usually be reported as wins became "passed, but inside the noise", and one
cost comparison was withdrawn because its two timings did not measure the
same work.

The results hold for one operating regime, which the reader should keep in
mind throughout: an off-the-shelf COCO-person detector without score
filtering or fine-tuning, whose false positives make MOTA strongly negative
on SportsMOT (Table 3).

Our contributions are:

- fifteen research questions on detector-call schedules and box carriers
  on DanceTrack, SportsMOT and MOT17, eight of them tested on held-out data
  and one timed end to end, under gates committed in advance, with all gate values, blind
  recomputations and decisions released;
- the finding that D1 and D3–D6 did not meet their development bars (a 5% relative HOTA
  margin over stride 16 at 1 in 16, or HOTA not below stride 8 at 1 in 12,
  on five dev sequences); D7 met its development bar on attempt 2 of 2 (after seven D6 attempts) and then failed its
  held-out gate, non-inferiority to stride 8 by 1 HOTA point on DanceTrack
  val (G-0015); an advantage over stride 12 at about the same calls was not
  shown;
- the finding that the D10 carrier saves expensive calls but,
  by cached timings, not detector time, and, timed live end to end with
  serial stages (batch 1, phase 0, one run, one RTX 4070 Ti, torch default
  settings) on DanceTrack train2 frames, did not show less time per frame
  than LK at stride 8; and that its non-inferiority to LK
  at stride 8 passed again on a fresh split in another domain (DanceTrack
  train2), while on DanceTrack val it had lower HOTA than LK at stride 4;
- one robust positive result: background-motion masking of LK improved
  HOTA, MOTA and identity switches at equal calls (stride 12) on SportsMOT
  val, with a configuration that was the best of two dev attempts;
- a worked example of why per-frame cost comparisons need an explicit
  account of what each timing includes.

# 2 Related work

**Scheduling detection in video.** Detecting on every *k*-th frame and
tracking in between is the standard cost-saving baseline. Luo et al.
[@luo2019dort] argue that detection frequency should depend on tracking
quality and train a scheduler that decides per frame whether to detect or
track, reporting gains over frame skipping on ImageNet VID. Our
call-trigger Goals ask the same question with hand-designed and learned
triggers on person MOT benchmarks, against fixed strides with an equal or
larger number of expensive calls.

**Heavy and light models, and propagation.** Deep Feature Flow
[@zhu2017dff] runs the expensive network on sparse keyframes and warps its
features to other frames with optical flow; Zhu et al. [@zhu2018highperf]
add sparse recursive feature aggregation and adaptive keyframes. Liu et al.
[@liu2019lookingfast] interleave heavy and very light feature extractors
with a memory, and CaTDet [@mao2019catdet] uses a tracker and a cheap
proposal network to limit where an expensive detector refines. Our D9 and
D10 carriers are a box-level relative of this idea: a cheap detector on
non-call frames re-anchors boxes carried by LK, with the expensive detector
on a fixed stride. Unlike these works, we compare arms at an equal number
of expensive calls and report detector time separately.

**Multi-object trackers.** SORT [@bewley2016sort], ByteTrack
[@zhang2022bytetrack] and OC-SORT [@cao2023ocsort] associate per-frame
detections with motion models and, in ByteTrack's case, low-score boxes.
They assume a detection on every frame; our question is what to do on the
frames without one. Our association is a simple IoU matching at call
frames, so absolute scores are not comparable with those of these trackers.

**Detectors.** The expensive detector is torchvision's Faster R-CNN
[@ren2015faster] with a ResNet-50 FPN [@lin2017fpn] backbone trained with
the recipe of Li et al. [@li2021benchmarking]; the cheap detector is Faster
R-CNN with a MobileNetV3-Large FPN backbone [@howard2019mobilenetv3]. Both
use COCO person scores. The LK implementation is OpenCV's
[@bradski2000opencv].

**Benchmarks and metrics.** We use MOT17 [@milan2016mot16;
@dendorfer2021motchallenge], DanceTrack [@sun2022dancetrack], where people
look alike and move in complex patterns, and SportsMOT [@cui2023sportsmot],
whose main difficulty is association. The primary metric is HOTA
[@luiten2021hota], computed with TrackEval; MOTA [@bernardin2008clear],
IDF1 [@ristani2016idf1], DetA, AssA and identity switches (IDSW) are
secondary.

# 3 Experimental protocol

## 3.1 Pipeline

Every arm uses the same expensive detector, whose detections are computed
once per split and cached. Each cache was computed twice and accepted only
when the copies matched within 0.01 px for boxes and 1e-4 for scores. The
base carrier is a pyramidal LK point tracker that moves each track's box
between detector calls; tracks are matched to detections by IoU at call
frames. A stride-*k* arm at phase *p* (0 ≤ *p* < *k*) calls the detector on
frame 1 and on every frame *t* ≥ 2 with (*t* − 1 − *p*) mod *k* = 0. Because
the result depends on the phase, a stride-*k* arm is run at all *k* phases.
Tracker output is scored with a vendored copy of TrackEval; each sequence's
metrics are averaged over phases, then over sequences.

## 3.2 Discipline

Each research question is a *Goal* with a fixed number of allowed
directions. Each direction is written as a design note and approved before
any run. Each gate is a single number with a threshold, written as a file
and committed to git before its candidate arm runs on the gate data (the
reference arm can come from an earlier run: in G-0017, for example, the LK
stride 8 results were committed three days before the gate); a gate file cannot be
edited afterwards, and a gate that cannot be evaluated as written can only
be withdrawn by the author's recorded decision before any of its data exists
(one gate was). Within a direction, settings are iterated only on a
development (dev) split, under an attempt budget and a pin rule; the first
attempt that meets the pin rule is pinned by a recorded decision, and only
then is the held-out gate data run, once. A direction that spends its
budget without meeting the pin rule closes negative and its gates stay
without a result.

The evaluating agent recomputes each gate value from the committed raw file;
a separate agent, given only the metric text and the raw file, writes its
own computation, and the two values must agree before the verdict is
recorded. Every gate evaluation is then read by an adversarial critic, who
checks noise, best-of-N selection, overlap of dev and gate data, confounds
and scope; every text that states a result is audited claim by claim before
it is committed. Every decision of the author is a dated entry in an
append-only ledger, together with every critique and audit verdict. Because
the host CPU produced occasional non-deterministic failures, every job whose
numbers fed a decision was run twice and accepted only when its tracker and
evaluation outputs were byte-identical (the diagnosis variants of one early
direction, D2, ran once).

## 3.3 Data use and statistics

Dev data were DanceTrack train subsets (Goals 01–06) and the 45 SportsMOT
train sequences (Goals 07–13); Goal 14 had no dev runs; Goal 15's only dev runs were two harness checks on two DanceTrack train1 sequences, with no timing value read. Gate data were
DanceTrack val (25 sequences), SportsMOT val (45 sequences), MOT17 train
(7 videos) and DanceTrack train2 (20 sequences, 20,077 frames, none shared
with the train1 dev and training sequences or with val). A
split counts as used once any gate on it has been evaluated, and reuse is
tracked by content: a comparison may not be gated on data where one of its
arms' results is already known. DanceTrack val was used three times,
SportsMOT val three times, MOT17 train once and DanceTrack train2 once
(Goal 14); Goal 15 then timed the frames of DanceTrack train2 without
reading labels, a reuse that the comparison of Goal 14 had chosen.

Confidence-interval gates use a paired bootstrap over sequences
[@efron1993bootstrap], 10,000 draws, with a seed fixed in the gate file.
The 45 SportsMOT val sequences are clips cut from 13 source videos, so
sequences are not independent. The critiques therefore also report a
*video-clustered* bootstrap that resamples the 13 source videos; we give it
next to the gated value where it was computed.

## 3.4 Cost accounting

Detector cost is reported from the per-frame timings stored with each
detection cache (RTX 4070 Ti, batch 1, the first frame of each sequence
excluded). For a run, detector time per frame is (expensive calls ×
expensive mean ms + light-detector frames × light mean ms) / frames, per
sequence. The caches were built in separate runs, so these timings are not
a controlled measurement, and the CPU time of the LK step, the box snap
and the single-object trackers is not counted.

Goal 15 measured one comparison live instead. In one process, phase 0
only, it timed per sequence a detector stage (JPEG read and GPU decode,
the expensive detector on call frames and, for D10, the light detector on
the other frames, person filter, copy to the CPU) and then a tracker stage
(the whole tracker, including its own CPU read and decode of every
frame), and divided their sum by the frames. The stages ran serially, not
pipelined, so each detector frame is decoded twice; the tracker output
had to equal the Goal 14 output byte for byte and the live boxes the
cache within 0.01 px. Detectors ran with torch's default
(non-deterministic) settings.

# 4 Results

Table 1 lists every Goal, Table 2 every evaluated gate, and Table 3 the
absolute levels of every arm run on held-out data. Numbers from dev data
are exploratory and are labelled so; only gate values are held-out tests.

Table: Table 1. Goals, directions, gate data and outcomes.

| Goal | Question (short) | Directions | Gate data | Outcome |
|---|---|---|---|---|
| 01 | Confidence trigger at 1 in 16 vs stride 16 (DanceTrack) | D1 | — | revised; dev bar not met |
| 02 | Kalman/appearance trigger vs stride 16 | D2, D3 | — | revised; D2 stopped before any attempt, D3 dev bar not met |
| 03 | Windowed appearance trigger | D4 | — | revised; dev bar not met |
| 04 | Trigger at 1 in 12 vs stride 8 | D5 | — | negative; dev bar not met |
| 05 | Learned call policy at 1 in 12 vs stride 8 | D6, D7 | DanceTrack val | negative; G-0015 failed |
| 06 | Stronger carrier at stride 12 vs LK stride 8 (DanceTrack) | D8, D9 | DanceTrack val | positive, margin inside noise |
| 07 | Robust light carrier at stride 12 vs LK stride 8 (SportsMOT) | D10, D11 | SportsMOT val | positive within scope |
| 08 | LK with motion correction vs LK stride 8 | D12, D13 | — | negative; dev pin not met |
| 09 | Background-masked LK vs plain LK, both stride 12 | D14 | SportsMOT val | positive within scope |
| 10 | Masked LK inside D10 vs D10 | D15 | SportsMOT val | negative; G-0032 failed |
| 11 | Single-object tracker per track vs D10 | D16, D17 | MOT17 train | gates passed, no difference shown |
| 12 | Cheaper D10 vs LK stride 8, quality and detector time | D18 | — | negative; dev pin not met |
| 13 | D10 at stride 12 vs LK stride 4, about equal dev detector time | D19 | DanceTrack val | negative; G-0045 failed |
| 14 | Goal 07 comparison repeated on fresh data | D20 | DanceTrack train2 | positive within scope |
| 15 | Goal 14 comparison timed end to end | D21 | DanceTrack train2 frames | negative; G-0049 failed |

Table: Table 2. Evaluated gates. "CI lower" and "CI upper" are the 2.5th and 97.5th percentiles of the paired bootstrap mean over sequences; "mean" is the plain mean of per-sequence differences. Values rounded; full precision in `research/gates/`. Each equals its blind recomputation within 2e-15.

| Gate | Goal | Comparison | Metric | Statistic | Value | Bar | Verdict |
|---|---|---|---|---|---|---|---|
| G-0015 | 05 | policy − LK stride 8 | HOTA | CI lower | −1.862 | > −1 | failed |
| G-0017 | 06 | D9 s12 − LK s8 | HOTA | CI lower | −0.969 | > −1 | passed |
| G-0018 | 07 | D10 s12 − LK s8 | HOTA | CI lower | −0.151 | > −1 | passed |
| G-0019 | 07 | same | IDSW | mean | −3.743 | ≤ 0 | passed |
| G-0029 | 09 | masked LK − LK, s12 | HOTA | CI lower | 0.355 | > 0 | passed |
| G-0030 | 09 | same | MOTA | mean | 1.374 | > 0 | passed |
| G-0031 | 09 | same | IDSW | mean | −7.359 | ≤ 0 | passed |
| G-0032 | 10 | masked D10 − D10 | HOTA | CI lower | −0.156 | > 0 | failed |
| G-0033 | 10 | same | MOTA | mean | 0.234 | > 0 | passed |
| G-0034 | 10 | same | IDSW | mean | −1.943 | ≤ 0 | passed |
| G-0038 | 11 | D17 − D10 | HOTA | mean | 0.545 | > 0 | passed |
| G-0039 | 11 | same | MOTA | mean | 0.316 | > 0 | passed |
| G-0040 | 11 | same | IDSW | mean | −5.333 | ≤ 0 | passed |
| G-0045 | 13 | D10 s12 − LK s4 | HOTA | CI lower | −2.402 | > 0 | failed |
| G-0046 | 13 | same | IDSW | mean | −31.750 | ≤ 0 | passed |
| G-0047 | 14 | D10 s12 − LK s8 | HOTA | CI lower | 1.091 | > −1 | passed |
| G-0048 | 14 | same | IDSW | mean | −16.621 | ≤ 0 | passed |
| G-0049 | 15 | D10 s12 − LK s8 | end-to-end ms/frame | CI upper | 10.758 | < 0 | failed |

Table: Table 3. Absolute levels of the arms run on held-out gate data (the learned policy of G-0015 is omitted; MOT17 has no LK arm) (per-sequence phase means, then mean over sequences; not gated) and cached detector time (Section 3.4). From `paper/make_levels.py`, output `paper/table_levels.csv`.

| Split | Arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | Calls/frame | Detector ms/frame |
|---|---|---|---|---|---|---|---|---|---|
| DanceTrack val | every frame (LK) | 33.76 | 62.15 | 19.68 | 62.85 | 30.68 | 258.88 | 1.000 | 40.19 |
| DanceTrack val | LK stride 4 | 32.88 | 58.35 | 19.83 | 61.91 | 32.26 | 157.76 | 0.251 | 10.09 |
| DanceTrack val | LK stride 8 | 30.72 | 54.27 | 18.54 | 56.65 | 31.61 | 138.25 | 0.126 | 5.07 |
| DanceTrack val | LK stride 12 | 29.42 | 51.50 | 18.01 | 51.35 | 30.87 | 128.98 | 0.085 | 3.40 |
| DanceTrack val | D9 stride 12 | 30.80 | 54.18 | 18.61 | 54.22 | 31.53 | 151.99 | 0.085 | 13.96 |
| DanceTrack val | D10 stride 12 | 31.38 | 54.02 | 19.56 | 54.49 | 32.28 | 126.01 | 0.085 | 13.96 |
| DanceTrack train2 | LK stride 8 | 27.27 | 51.88 | 15.40 | 48.57 | 27.36 | 147.50 | 0.126 | 5.39 |
| DanceTrack train2 | D10 stride 12 | 29.09 | 52.60 | 17.15 | 48.56 | 29.28 | 130.88 | 0.084 | 14.45 |
| SportsMOT val | LK stride 8 | 30.45 | 28.03 | 34.58 | −146.77 | 30.27 | 66.92 | 0.127 | 5.48 |
| SportsMOT val | LK stride 12 | 28.59 | 26.73 | 31.96 | −152.49 | 28.90 | 69.51 | 0.085 | 3.68 |
| SportsMOT val | masked LK stride 12 | 29.22 | 26.76 | 33.30 | −151.12 | 29.84 | 62.15 | 0.085 | 3.68 |
| SportsMOT val | D10 stride 12 | 30.66 | 27.73 | 35.40 | −150.03 | 30.46 | 63.17 | 0.085 | 14.96 |
| SportsMOT val | masked LK in D10 stride 12 | 30.70 | 27.71 | 35.51 | −149.79 | 30.44 | 61.23 | 0.085 | 14.96 |
| MOT17 train | D10 stride 12 | 37.95 | 39.03 | 37.78 | 24.51 | 45.70 | 96.98 | 0.085 | 14.13 |
| MOT17 train | D17 stride 12 | 38.50 | 38.83 | 38.99 | 24.82 | 47.27 | 91.64 | 0.085 | 3.52† |

† The D17 detector time excludes its per-track NanoTrack updates, which run
on the CPU; no cost comparison between D17 and D10 is made. Rows on the
same split come from different runs at different commits; within each gate
except G-0017, both arms ran at one commit.

## 4.1 When to call the detector (Goals 01–05)

Goals 01–03 asked whether a schedule that calls the detector when a signal
asks for it can beat a fixed stride with the same number of calls (1 in 16
against stride 16); Goals 04–05 asked whether a trigger at 1 in 12 could
match stride 8, which makes more calls. Signals were LK point survival,
Kalman uncertainty, the appearance consistency of a track (an ImageNet
ResNet-18 embedding), and a small model trained to predict when a call pays
off. The Kalman direction (D2) stopped before any attempt, because its
baselines were below pre-registered stop bars; none of the hand-designed
triggers that were tried met its dev bar; for example, the best appearance-trigger attempt at 1 in 12 calls
scored an exploratory −1.23 HOTA against the 8-phase stride 8 on five
DanceTrack train sequences (best of 3). The learned call-gain policy (D7)
met its dev bar on five sequences as the best of two attempts, after seven
attempts of an earlier label, and then failed G-0015 on DanceTrack val:
the policy was worse than stride 8, with a 95% CI of the mean difference of
[−1.86, −0.51], and an advantage over stride 12 at about the same call
count was not shown. The five-sequence dev proxy let a result through that
the gate did not confirm.

## 4.2 Carriers against LK at stride 8 (Goals 06–08)

The next Goals fixed the schedule and asked whether a better carrier at
stride 12 could keep the quality of LK at stride 8 with a third fewer
expensive calls. Dense RAFT-style flow (D8) did not meet its dev proxy. A
light detector that snaps existing tracks to its boxes on every non-call
frame (D9, best of 1; point estimate about +0.08 HOTA) passed G-0017 on
DanceTrack val, but the critique found the
margin inside the noise: 0.03 above the bar, not robust to a t-interval or
to removing single sequences, with MOTA worse and IDSW higher.

D10 adds an ambiguity veto to D9: a track is not snapped to a light box if
another track or another light box overlaps that pair at IoU ≥ 0.3. As a
single pre-pinned attempt, the first of ten allowed, it passed both gates
on SportsMOT val: HOTA not worse than LK stride 8 by more than one point
(point estimate +0.204, 95% CI [−0.151, +0.574]; video-clustered lower
bound −0.315), and fewer identity switches on average (G-0019). On the same
runs MOTA was worse by 3.26 (CI [−4.03, −2.51]) and DetA by 0.30. D10 made
0.67 times the expensive calls of stride 8 but runs its light detector on
every non-call frame, so no compute claim was made. A re-acquisition
extension (D11) and two LK motion corrections (D12 detector-box velocity,
D13 background-motion mask) did not meet their dev pin rules against
stride 8.

## 4.3 Improving the carrier (Goals 09–11)

D13's background mask was then tested at equal calls: masked LK against
plain LK, both at stride 12, on SportsMOT val (Goal 09, the mask being the
best of two dev attempts). All three gates passed. The HOTA difference was
+0.630 (sequence CI [0.355, 0.887], video-clustered CI [0.275, 0.952]),
positive at all 12 phases; DetA was unchanged within its CI and the gain
came from association (AssA +1.336). The mask adds a background-flow step
whose CPU cost is not counted.

Inside the D10 carrier the same mask (D15, the first of up to three dev
attempts) failed G-0032: no HOTA
difference was detected (mean +0.043; CI [−0.156, +0.232] by sequence,
[−0.248, +0.298] by video). Its MOTA and IDSW gates passed, but the
video-clustered CIs of both contain zero.

Goal 11 moved to MOT17 train and replaced D10's light detector with an
OpenCV single-object tracker per track. Plain per-track trackers (D16)
failed the dev pin rule on identity switches in all three attempts.
NanoTrack per track with an LK fallback when tracks overlap (D17, the first
D17 attempt and the fourth Goal 11 configuration on dev) passed all three
MOT17 gates against D10, but every margin lies inside a paired bootstrap
95% CI that includes zero (HOTA [−0.906, +2.137], MOTA [−1.087, +1.894],
IDSW [−13.750, +1.440]); it was better on 3 of 7 videos for HOTA and MOTA,
had more switches on 3 of 7, and the means rest on two videos. No
difference between the carriers is shown, and no cost comparison between
them is made: D17's per-track NanoTrack updates run on the CPU and are not
counted (Table 3).

## 4.4 What the carrier costs (Goals 12–13)

The D10 result is stated in calls, not time. From the cached timings on
SportsMOT train, the expensive detector takes an exploratory 61.77 ms per
frame and the light detector an exploratory 12.05 ms, so by these
exploratory timings D10 at stride 12 spends more detector time per frame
than LK at stride 8 (an exploratory 17.19 against 7.72 ms from pooled
means; the per-sequence definition of Section 3.4 gives an exploratory
8.35 ms for LK stride 8). Goal 12 asked whether running the light detector
on only one frame per 12-frame interval keeps D10's quality while costing
less than LK at stride 8. Three dev attempts (the light frame at offset 6,
9 or 4 after each call) all met the detector-time condition (an
exploratory 6.6 against 8.35 ms per frame) and all failed both quality
conditions: the HOTA CI lower bound was an exploratory −1.13 to −1.23
against a bar of −1, and IDSW rose by an exploratory +0.12 to +2.46. On
these dev sequences one light frame per interval gave HOTA between LK at
stride 12 and full D10 (exploratory).

Goal 13 asked the equal-cost question. On SportsMOT train cached timings
an exploratory diagnostic gave about the same detector time for D10 at
stride 12 and LK at stride 4, so the two were compared once on DanceTrack
val, a split on which neither had run. D10 did not show a higher HOTA
(G-0045 failed); its HOTA was lower, which we report as an observation,
not a gate result (Table 4, Figure 1). It had fewer identity switches on
all 25 sequences (G-0046 passed), with AssA and IDF1 about equal and DetA
and MOTA worse. On the DanceTrack val caches, however, D10 spent 13.959 ms
of detector time per frame against 10.086 for LK at stride 4, so the two
arms did not run at equal cost on this split, and the comparison favoured
D10 on cost. An equal-cost comparison on DanceTrack val remains open; by
the arithmetic of Section 3.4, LK at stride 3 would need about 13.4 ms per
frame there (an exploratory estimate; not run).

Table: Table 4. Goal 13 on DanceTrack val (25 sequences, single pre-fixed run): mean per-sequence difference D10 stride 12 − LK stride 4, paired bootstrap 95% CI.

| Metric | Difference | 95% CI | D10 worse on |
|---|---|---|---|
| HOTA | −1.502 | [−2.402, −0.680] | 20 of 25 |
| DetA | −4.324 | [−5.136, −3.524] | 25 of 25 |
| AssA | −0.261 | [−1.202, +0.645] | 12 of 25 |
| MOTA | −7.416 | [−9.023, −5.888] | 24 of 25 |
| IDF1 | +0.022 | [−1.095, +1.081] | 10 of 25 |
| IDSW | −31.750 | [−42.814, −21.557] | 0 of 25 |

**Figure 1.** Sorted per-sequence HOTA differences behind G-0045 (D10
stride 12 − LK stride 4, DanceTrack val), from −7.382 (dancetrack0025) to
+2.662 (dancetrack0018); 20 of 25 are negative. Data:
`paper/fig1_g0045_hota.csv`, from `paper/make_fig1.py`.

## 4.5 Repeating the D10 result on fresh data (Goal 14)

Goal 14 repeated the Goal 07 comparison, D10 at stride 12 against LK at
stride 8 with the bars of G-0018 and G-0019, on DanceTrack train2, a split
no part of the study had used: 20 sequences, dancers rather than sports,
both arms fixed in advance and run once (best of 1). Both gates passed:
the HOTA CI lower bound was 1.091 against a bar of −1 (G-0047), and D10
had fewer identity switches on average (−16.62 per sequence, G-0048),
fewer on all 20 sequences (an 11% reduction from LK's 147.5). Its mean
HOTA was higher (+1.816, CI [1.091, 2.541]; Table 5), an observation, not
the gated direction. AssA and IDF1 were higher with CIs above zero; DetA
and MOTA show no detected difference. As on SportsMOT val, D10 made about
two thirds of LK's expensive calls (ratio 0.669) and ran the light
detector on about 92% of frames; no timing of the two arms is compared.
Two facts limit the reading. The same configuration had lower HOTA than LK
at stride 4 on DanceTrack val (Goal 13), and Goal 14 used the stride-8
comparator after that result was known. And the D10 configuration was
pinned after its first attempt (1 of N = 10 allowed) on SportsMOT train
in Goal 07.

Table: Table 5. Goal 14 on DanceTrack train2 (20 sequences, single pre-fixed run): mean per-sequence difference D10 stride 12 − LK stride 8, paired bootstrap 95% CI (seed 20261202).

| Metric | Difference | 95% CI | D10 lower on |
|---|---|---|---|
| HOTA | +1.816 | [1.091, 2.541] | 3 of 20 |
| AssA | +1.742 | [1.099, 2.482] | 3 of 20 |
| IDF1 | +1.920 | [1.116, 2.758] | 3 of 20 |
| DetA | +0.717 | [−0.152, 1.575] | 7 of 20 |
| MOTA | −0.014 | [−1.973, 1.960] | 13 of 20 |
| IDSW | −16.621 | [−22.211, −11.385] | 20 of 20 |

## 4.6 Timing the D10 comparison end to end (Goal 15)

Goal 15 timed the Goal 14 pair, D10 at stride 12 against LK at stride 8,
live on the frames of the 20 DanceTrack train2 sequences (Section 3.4;
one run, phase 0, batch 1, both arms fixed, three repeats each with the
median per sequence). D10 did not show less end-to-end time per frame:
the CI upper bound of the mean per-sequence difference was 10.758 ms per
frame against a bar of 0 (G-0049 failed). In this setup D10 took 10.395
ms per frame more on average (CI [10.032, 10.758]), and more on all 20
sequences; most of the difference is detector time, because the light
detector ran on 18,391 of the 20,077 frames; Table 6 gives the parts. The double decode
on detector frames counts against D10, but without the detector-stage
decode the difference is still +8.863 ms per frame. The tracker stage took about 10 ms per frame
in every arm, a share that cached detector timings do not show; it
includes a second CPU decode of every frame, so the per-arm totals are
not deployment costs. A pipelined or decode-once system, batching and
other hardware were not tested.

Table: Table 6. Goal 15 on DanceTrack train2 frames (20 sequences, phase 0, one run): mean per-sequence difference D10 stride 12 − LK stride 8 in ms per frame, paired bootstrap 95% CI (seed 20261203). From `research/diagnostics/G-0049_critique.py`.

| Part | Difference | 95% CI |
|---|---|---|
| End to end | +10.395 | [10.032, 10.758] |
| End to end without detector-stage decode | +8.863 | [8.642, 9.114] |
| Detector forward | +8.474 | [8.320, 8.680] |
| Detector-stage decode | +1.533 | [1.297, 1.772] |
| Tracker (incl. its CPU frame decode) | +0.394 | [0.240, 0.584] |

# 5 Discussion

Within the setup of Table 3, the tests give a consistent answer. With this
detector and an LK carrier, deciding *when* to call the detector from
tracker signals did not pay off with the rules tried: D1 and D3–D6 did not meet their development bars (a 5% relative HOTA
margin over stride 16 at 1 in 16, or HOTA not below stride 8 at 1 in 12,
on five dev sequences); D7 met its development bar on attempt 2 of 2 (after seven D6 attempts) and then failed its
held-out gate, non-inferiority to stride 8 by 1 HOTA point on DanceTrack
val (G-0015); an advantage over stride 12 at about the same calls was not
shown. D10 kept HOTA within a point of LK stride 8 on SportsMOT val
with fewer expensive calls, and passed the same bars on fresh DanceTrack
train2 data, but its light detector runs on almost every frame, and timed
end to end on those frames (serial stages, batch 1, phase 0, one run, one
RTX 4070 Ti, torch default settings) it did not show less time per frame
than LK at stride 8. On the one split where D10 was compared with a denser stride chosen
for about the same development detector time (LK at stride 4 on DanceTrack
val), D10 had lower HOTA (−1.50, an ungated observation) and, on that
split's caches, spent more detector time (13.959 against 10.086 ms). The one robust
positive result is about the carrier, not the schedule: masking background
motion out of LK helped plain LK at equal calls (Goal 09; stride 12, best
of two dev attempts), but did not show
a measurable difference once the light detector was in place (Goal 10).

The protocol changed what we would otherwise have reported. Eight of the
nine critiques that followed gate evaluations blocked the wording of the
claims, and the author ruled that the critic's conditions be part of every
statement: a 0.03 margin above a bar (G-0017), three passes with every CI
containing zero (G-0038–G-0040), an identity-switch pass that came with
worse detection (G-0046). A final review found that an earlier cost ratio
compared the full step of one carrier with only the LK step of another; the
ratio was removed. D17's margins on dev were larger than its means on
MOT17, which only the gate run on held-out data showed.

Small gate sets limit what each test can show. With 7 MOT17 videos, 25
DanceTrack sequences, or 45 SportsMOT clips from 13 source videos, gates on
means pass and fail inside wide intervals; CI-bound gates are stricter but
need larger effects, and clustering by source video widens them further.
Reusing a held-out split also has a cost: by the end SportsMOT val and
DanceTrack val had each been used three times, and Goal 13 could only be
gated on DanceTrack val because D10's results on the other splits were
already known; Goal 14 needed a split downloaded for it, DanceTrack
train2.

# 6 Limitations

The detector is an off-the-shelf COCO-person Faster R-CNN without score
filtering or fine-tuning; on SportsMOT its false positives make MOTA about
−150 for every arm (Table 3), and conclusions may not transfer to filtered
or fine-tuned detectors or to trackers with appearance association. One LK
implementation and one detector family are covered. Held-out data covered
strides 1 (every frame, DanceTrack only), 4, 8 and 12; stride 16 appeared
only on dev data. Costs are cached detector timings on one GPU at batch 1, from
separate cache runs, except one end-to-end timing (Goal 15) with serial
stages, one phase and one run on the same GPU; batching and pipelined
deployment are not measured. Dev splits were reused across many directions, so the pinned
configurations are best-of-N on dev, with N stated for each result. Gate
sets are small, and SportsMOT clips share source videos. The study was
executed by language-model agents under the author's supervision; every
design decision was the author's recorded ruling and every number was
recomputed from raw files, but the agents wrote the code and ran the
experiments.

# 7 Conclusion

In fifteen research questions, eight tested on held-out data and one
timed end to end under gates committed in advance, no trigger rule tried passed a pre-registered
held-out gate against a fixed stride (the one that reached a gate, D7,
failed it), and a light-detector carrier reduced expensive calls but, by cached
timings, not detector time, and timed live end to end (serial stages, batch 1,
phase 0, one run, one RTX 4070 Ti, torch default settings) it
did not show less time per frame than LK at stride 8; its non-inferiority
to LK at stride 8 passed again on fresh DanceTrack train2 data, while on DanceTrack val it had lower
HOTA than LK at stride 4 (−1.50, an ungated observation) while spending more cached
detector time (13.959 against 10.086 ms). The one robust gain from changing the LK carrier itself was
background-motion masking of LK at equal calls (stride 12, SportsMOT val,
best of two dev attempts). These
results hold in a low-precision detection regime and on small gate sets. We
release the gates, the decision ledger and the raw results so that each
test can be repeated or extended.

# Declarations

**Data availability.** Code, gate files, decision ledger, per-sequence
results and diagnostics are in the accompanying repository. The video
datasets (DanceTrack, SportsMOT, MOT17) and model weights are not
redistributed; they must be obtained from their providers under their own
terms. Checksums of every cache and download are listed in
`data_manifest/README.md`.

**Ethics.** The study uses only public benchmark datasets of recorded
video; no new data about people were collected.

**Author contributions (CRediT).** Bogdan Nedashkivskyi: conceptualization,
methodology, supervision, validation, writing – review and editing.
Language-model agents carried out
software, investigation, formal analysis and writing – original draft under
the author's direction; they are tools, not authors.

**Conflicts of interest.** None.

**Funding.** None.

**Use of AI tools.** Code, experiment execution, analysis and the first
draft of this report were produced by language-model agents, using the
research-orchestrator plugin, under the author's
supervision. All gate values were recomputed blind by separate agents, and
all texts stating results were audited claim by claim against committed
sources before release.

# References
