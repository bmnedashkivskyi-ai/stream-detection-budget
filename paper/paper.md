---
title: "Detector Calls and Box Carriers in Video Multi-Object Tracking: Twenty-Two Research Questions with Pre-committed Gates, Mostly Negative"
author: "Bogdan Nedashkivskyi"
date: "December 2026"
---

# Abstract

When a person detector runs on every frame, it dominates the cost of
tracking-by-detection in video. Two levers can reduce it: calling the
expensive detector only when the tracker seems to need it, and carrying
boxes between calls with something better than a point tracker. We report
twenty-two research questions ("Goals") on these levers, asked in sequence
under one protocol. Acceptance gates were committed to version control
before their candidate arm ran on the gate data, settings were iterated only on a development
split, and each held-out gate was evaluated once and recomputed blind by a
separate agent. Fourteen Goals reached a gate (thirteen on held-out data); six
closed on their development bars, and two were exploratory without a
gate (a bound on development data, and a diagnosis on data already used
by gates). Except in Goals 17–21, the expensive detector is an unfiltered COCO-person Faster R-CNN,
so on SportsMOT every arm works in a false-positive-dominated regime (HOTA
about 30, MOTA about −150). With the LK carrier on DanceTrack,
D1 and D3–D6 did not meet their development bars (a 5% relative HOTA
margin over stride 16 at 1 in 16, or HOTA not below stride 8 at 1 in 12,
on five dev sequences); D7 met its development bar on attempt 2 of 2 (after seven D6 attempts) and then failed its
held-out gate, non-inferiority to stride 8 by 1 HOTA point on DanceTrack
val (G-0015); an advantage over stride 12 at about the same calls was not
shown. An oracle schedule that reads ground truth (GT), the GT-selected
best of a schedule family scored on the same GT (Goal 16; 20 DanceTrack
train1 dev sequences, no gate), beat the phase-mean stride at 1 in 12 by
an exploratory +3.12 HOTA (CI [2.16, 4.15]) but the best GT-chosen phase
only by an exploratory +1.04 (CI [0.45, 1.67]) at 1 in 8, an exploratory
+1.01 (CI [−0.004, 1.93]) at 1 in 12 and an exploratory +0.34 (CI [−0.67,
1.22]) at 1 in 16, and its call frames had lower own-detection error than
the stride's (at 1 in 12, an exploratory 0.1691 against an exploratory
0.2014), a GT-only signal whose share of the gain was not measured; by the author's
rule the call-timing line was reopened, with the exploratory oracle −
best-phase contrast at 1 in 12 (about +1 HOTA, CI lower bound about 0)
taken as the ceiling for a call policy. A carrier that re-anchors Lucas–Kanade (LK)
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
measured 10.4 ms per frame more, mostly detector time. With RT-DETR R50
(COCO-only weights) as the expensive detector at a score threshold of 0.6,
the best of 5 on train1 and not separable there from 0.5 (Goal 17), D10 at
stride 12 again passed the non-inferiority and identity-switch bars against
LK at stride 8 on DanceTrack train2 in that split's second gate use, with the
Faster R-CNN result known, and LK lost HOTA from stride 8 to stride 12
(G-0050–G-0052): fewer expensive calls, not less compute (the light detector
ran on 91.6% of sequence-phase frames), and a weak replication of Goal 14 on
the same sequences (per-sequence r = 0.835), not a gain from the stronger
detector. The same configuration, untuned, on 40 PersonPath22 videos that
no part of the study had used (Goal 18; HOTA on the annotated key frames
against amodal boxes) did not replicate: D10 at stride 12 failed the
non-inferiority bar against LK at stride 8 (HOTA CI lower bound −1.289,
bar −1; mean −0.846) and was worse than it (the CI excludes 0), though
not shown to be worse by more than one point; it had fewer counted
identity switches together with lower DetA and MOTA, and at equal
expensive calls it added no detectable HOTA over LK at stride 12; LK
again lost HOTA from stride 8 to stride 12. Pinning the light detector's
threshold on PersonPath22 development videos (0.3, the best of 5 in
0.3–0.7) and scoring against visible as well as amodal boxes did not change
this on 40 further unused videos (Goal 19): D10 at stride 12 again failed
non-inferiority to LK at stride 8 (HOTA CI lower bounds −1.500 against
amodal and −1.677 against visible boxes, bar −1) and was worse than it
(the CIs exclude 0), and the pinned threshold was not shown better than
0.5 (CI lower bound −0.030, bar 0). On 40 videos of the synthetic
MOTSynth dataset, also unused before (Goal 20; first 900 frames, every
frame scored), the same untuned configuration (RT-DETR at 0.6, the best
of 5 on DanceTrack train1; light threshold 0.5) passed all three bars: D10
at stride 12 was within one point of LK at stride 8 (HOTA CI lower bound
+0.121, bar −1; a reading of it as better rests on a lower bound just
above 0), with fewer counted identity switches but lower MOTA, and LK lost
HOTA from stride 8 to stride 12. On 40 real videos of Caltech Pedestrians,
also unused before (Goal 21; first 900 frames, every frame scored, with a
one-frame image shift in five recording sets fixed on other videos after a
failed alignment check), the same configuration failed: D10 at stride 12
was more than one point below LK at stride 8 (HOTA CI [−2.126, −1.333],
bar −1), no identity-switch difference was shown, and LK again lost HOTA
from stride 8 to stride 12. The non-inferiority bar thus passed on 1 of the
3 external datasets, the synthetic one; Caltech differs from the other two
in more than being real. A diagnosis on the same videos (Goal 22;
exploratory, the videos already used by gates) replaced D10's light boxes
by RT-DETR's: D10 was then not more than one point below LK at stride 8
on both failing datasets, but the gain was the same on MOTSynth (about +2
HOTA on each), so the light boxes do not explain the contrast; post
hoc, it follows how much LK itself loses from detection on every frame to
stride 8 (about 5 HOTA on MOTSynth, 1.2 on PersonPath22, none on Caltech).
The one robust positive change to the LK carrier itself is a background-motion mask
that improved plain LK at equal calls (stride 12) on SportsMOT val (HOTA
+0.63, video-clustered 95% CI [0.275, 0.952]; the configuration was the
best of two development attempts). Other carrier changes passed only
inside the noise or showed no difference. Code, gates, decision ledger and
per-sequence results are released.

**Анотація (українською).** Запуск детектора людей на кожному кадрі
визначає більшу частину вартості трекінгу «виявлення, потім
відстеження». Ми перевірили два способи її зменшити: викликати дорогий
детектор лише тоді, коли трекер цього потребує, і переносити рамки між
викликами чимось кращим за точковий трекер Лукаса–Канаде (LK). Двадцять два
дослідницькі питання пройшли один протокол: пороги прийняття фіксувалися
в системі контролю версій до запуску кандидата на даних порогу, налаштування підбиралися лише
на наборі для розробки, а кожен поріг на відкладених даних оцінювався
один раз і незалежно перераховувався. Чотирнадцять питань дійшли до порогу
(тринадцять — на відкладених даних), шість закрилися на порогах розробки, а
два були розвідувальними без порогу (оцінка межі на даних розробки і
діагностика на даних, уже використаних порогами). Дорогий
детектор (крім Goals 17–21) — Faster R-CNN, що не фільтрує хибні
спрацьовування класу «людина», тож на SportsMOT усі варіанти працюють за
HOTA близько 30 і MOTA близько −150. Правила виклику D1 і D3–D6 (з LK на DanceTrack) не досягли
своїх порогів на розробці (відносна перевага 5% HOTA над кроком 16 при 1
виклику на 16 кадрів або HOTA не нижча за крок 8 при 1 на 12); D7 досяг
порогу на розробці з другої спроби (після семи спроб D6), але не довів не-гіршості щодо кроку 8 на DanceTrack
val, а перевага над кроком 12 за приблизно тієї ж кількості викликів не
показана. Оракульний розклад, що читає розмітку (GT), — найкращий за GT
розклад із цілого сімейства, оцінений на тій самій GT (Goal 16; 20
послідовностей розробки DanceTrack train1, без порогу), — перевершив
середнє за фазами кроку при 1 виклику на 12 на розвідувальні +3,12 HOTA
(CI [2,16; 4,15]), але найкращу обрану за GT фазу лише на розвідувальні
+1,04 (CI [0,45; 1,67]) при 1 на 8, розвідувальні +1,01 (CI [−0,004; 1,93])
при 1 на 12 і розвідувальні +0,34 (CI [−0,67; 1,22]) при 1 на 16, а на його
кадрах виклику власна похибка детектора була нижчою, ніж на кадрах кроку
(при 1 на 12 розвідувальні 0,1691 проти розвідувальних 0,2014) — сигнал, доступний лише
з GT, частку якого у виграші не виміряно; за правилом автора лінію вибору
моменту виклику перевідкрито, а стелею для політики викликів прийнято
розвідувальну різницю між оракулом і найкращою фазою при 1 на 12 (близько
+1 HOTA, нижня межа CI близько 0). Переносник D10, який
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
З RT-DETR R50 (ваги лише з COCO) як дорогим детектором за порогу оцінки 0,6
— найкращого з 5 на train1, де його не відрізнити від 0,5 (Goal 17), — D10
з кроком 12 знову пройшов пороги не-гіршості та перемикань ідентичності
проти LK з кроком 8 на DanceTrack train2 при другому використанні цього
розбиття для порогів, коли результат Faster R-CNN уже був відомий, а LK
втратив HOTA від кроку 8 до кроку 12 (G-0050–G-0052): це менше дорогих
викликів, а не менше обчислень (легкий детектор працював на 91,6% кадрів
за всіма послідовностями й фазами), і слабке повторення Goal 14 на тих
самих послідовностях (r = 0,835 по послідовностях), а не виграш від
сильнішого детектора. Та сама конфігурація без налаштування на 40 відео
PersonPath22, яких дослідження раніше не використовувало (Goal 18; HOTA на
анотованих ключових кадрах проти amodal-рамок), не повторила результат: D10
з кроком 12 не пройшов поріг не-гіршості проти LK з кроком 8 (нижня межа CI
HOTA −1,289 при порозі −1; середнє −0,846) і був гіршим за нього (CI не
містить 0), хоча гіршість більш ніж на один пункт не показана; він мав
менше порахованих перемикань ідентичності разом із нижчими DetA і MOTA, а
за однакової кількості дорогих викликів не додав помітної HOTA до LK з
кроком 12; LK знову втратив HOTA від кроку 8 до кроку 12. Закріплення
порогу легкого детектора на відео розробки PersonPath22 (0,3, найкращий з
5 у діапазоні 0,3–0,7) і оцінка проти visible-рамок, а не лише amodal, цього
не змінили на ще 40 невикористаних відео (Goal 19): D10 з кроком 12 знову не
пройшов поріг не-гіршості проти LK з кроком 8 (нижні межі CI HOTA −1,500
проти amodal- і −1,677 проти visible-рамок при порозі −1) і був гіршим за
нього (CI не містять 0), а закріплений поріг не показав переваги над 0,5
(нижня межа CI −0,030 при порозі 0). На 40 відео синтетичного набору
MOTSynth, теж раніше не використаних (Goal 20; перші 900 кадрів, оцінка на
кожному кадрі), та сама конфігурація без налаштування (RT-DETR з порогом
0,6, найкращим з 5 на DanceTrack train1; поріг легкого детектора 0,5)
пройшла всі три пороги: D10 з кроком 12 утримав HOTA в межах одного пункту від LK з кроком 8
(нижня межа CI HOTA +0,121 при порозі −1; прочитання як «кращий» спирається
на нижню межу ледь вище 0), з меншою кількістю порахованих перемикань
ідентичності, але нижчою MOTA, а LK втратив HOTA від кроку 8 до кроку 12.
На 40 реальних відео Caltech Pedestrians, теж раніше не використаних
(Goal 21; перші 900 кадрів, оцінка на кожному кадрі, зі зсувом зображень на
один кадр у п'яти записах, визначеним на інших відео після невдалої
перевірки вирівнювання), та сама конфігурація поріг не пройшла: D10 з
кроком 12 був гіршим за LK з кроком 8 більш ніж на один пункт (CI HOTA
[−2,126; −1,333] при порозі −1), різниці в перемиканнях ідентичності не
показано, а LK знову втратив HOTA від кроку 8 до кроку 12. Отже, поріг
не-гіршості пройдено на 1 з 3 зовнішніх наборів — синтетичному; Caltech
відрізняється від двох інших не лише тим, що він реальний. Діагностика на
тих самих відео (Goal 22; розвідувальна, відео вже використані порогами)
замінила легкі рамки D10 рамками RT-DETR: тоді D10 був гіршим за LK з
кроком 8 не більш ніж на один пункт на обох наборах, де не пройшов поріг, але
виграш був таким самим і на MOTSynth (близько +2 HOTA на кожному), тож
легкі рамки різниці між наборами не пояснюють; за апостеріорним
аналізом різниця відповідає тому, скільки сам LK втрачає від детекції на
кожному кадрі до кроку 8 (близько 5 HOTA на MOTSynth, 1,2 на PersonPath22,
нічого на Caltech).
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

This report collects twenty-two research questions on these two levers,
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
on SportsMOT (Table 3). Only Goals 17–21 replace it, with RT-DETR R50 at a
score threshold chosen on development data.

Our contributions are:

- twenty-two research questions on detector-call schedules and box carriers
  on DanceTrack, SportsMOT, MOT17, PersonPath22, MOTSynth and Caltech
  Pedestrians, thirteen of them tested on held-out data
  and one timed end to end, under gates committed in advance, with all gate values, blind
  recomputations and decisions released;
- the finding that D1 and D3–D6 did not meet their development bars (a 5% relative HOTA
  margin over stride 16 at 1 in 16, or HOTA not below stride 8 at 1 in 12,
  on five dev sequences); D7 met its development bar on attempt 2 of 2 (after seven D6 attempts) and then failed its
  held-out gate, non-inferiority to stride 8 by 1 HOTA point on DanceTrack
  val (G-0015); an advantage over stride 12 at about the same calls was not
  shown;
- an exploratory bound on call timing (Goal 16, 20 DanceTrack train1 dev
  sequences, no gate): an oracle schedule, the GT-selected best of a
  schedule family scored on the same GT, beat the phase-mean stride at 1 in
  12 by an exploratory +3.12 HOTA (CI [2.16, 4.15]), but the best
  GT-chosen phase only by an exploratory +1.04 (CI [0.45, 1.67]) at 1 in 8,
  an exploratory +1.01 (CI [−0.004, 1.93]) at 1 in 12 and an exploratory
  +0.34 (CI [−0.67, 1.22]) at 1 in 16, partly through a GT-only
  detection-quality channel (at 1 in 12, own-detection error at its call
  frames an exploratory 0.1691 against an exploratory 0.2014 at stride call frames;
  its share of the gain not measured); the author's rule reopened the
  call-timing line, with the exploratory oracle − best-phase contrast at
  1 in 12 (about +1 HOTA, CI lower bound about 0) as the ceiling for a
  call policy;
- the finding that the D10 carrier saves expensive calls but,
  by cached timings, not detector time, and, timed live end to end with
  serial stages (batch 1, phase 0, one run, one RTX 4070 Ti, torch default
  settings) on DanceTrack train2 frames, did not show less time per frame
  than LK at stride 8; and that its non-inferiority to LK
  at stride 8 passed again on a fresh split in another domain (DanceTrack
  train2), while on DanceTrack val it had lower HOTA than LK at stride 4;
- with RT-DETR R50 as the expensive detector (Goal 17; threshold 0.6, the best
  of 5 on train1 (dev) and not separable there from 0.5; the result holds
  only at 0.6), passes on DanceTrack train2, in its second gate use, of
  D10's non-inferiority and identity-switch bars against LK at stride 8 and
  of LK's HOTA loss from stride 8 to stride 12: fewer expensive calls, not
  less compute, and a weak replication of Goal 14 on the same sequences
  (r = 0.835), not a gain from the stronger detector;
- a failed replication of that configuration, untuned, on 40 PersonPath22
  videos (Goal 18, key-frame HOTA, amodal boxes): D10's non-inferiority to
  LK at stride 8 was not shown (G-0053 failed) and D10 was worse than it
  (CI excludes 0), with fewer counted identity switches but lower DetA and
  MOTA, and no detectable HOTA gain over LK at equal expensive calls; LK's
  HOTA loss from stride 8 to stride 12 passed again;
- a test of two settings that Goal 18 had carried over unchecked (Goal 19):
  with the light detector's threshold pinned on PersonPath22 development
  videos (0.3, the best of 5 in 0.3–0.7), D10's non-inferiority to LK at
  stride 8 was again not shown on 40 further unused videos, against amodal
  and against visible boxes (G-0056 and G-0057 failed), and the pinned
  threshold was not shown better than 0.5 (G-0058 failed);
- a replication of the Goal 18 configuration, untuned (RT-DETR at 0.6, the
  best of 5 on DanceTrack train1; light threshold 0.5), on 40 videos of the
  synthetic MOTSynth dataset (Goal 20, first 900 frames, every frame
  scored): all three bars passed (G-0059–G-0061); fewer counted identity
  switches and higher AssA, but lower MOTA;
- a failed replication of the same configuration on 40 real videos of
  Caltech Pedestrians (Goal 21, first 900 frames, every frame scored, with
  a one-frame image shift in five recording sets): D10 at stride 12 was
  more than one point below LK at stride 8 (G-0062 failed, the whole CI
  below −1), no identity-switch difference was shown (G-0063 failed at
  noise level), and LK's loss from stride 8 to stride 12 passed again
  (G-0064); D10's non-inferiority to LK at stride 8 thus passed on 1 of the
  3 external datasets, the synthetic one;
- an exploratory diagnosis on the same 120 external videos (Goal 22, no
  gate: the videos were already used): with RT-DETR's boxes in place of
  the light detector's, D10 at stride 12 was not more than one point below
  LK at stride 8 on PersonPath22 and Caltech, but the gain from the
  substitution was the same on MOTSynth within noise, so the light boxes
  do not explain the contrast; post
  hoc, the contrast follows LK's own loss from every frame to stride 8;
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
use COCO person scores. In Goals 17–21 only, the expensive detector is RT-DETR
R50 (Hugging Face checkpoint PekingU/rtdetr_r50vd, weights trained on COCO
2017 only, person class). The LK implementation is OpenCV's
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
once per split and cached; in Goal 17 every arm uses RT-DETR R50 instead
(fp32, deterministic settings), with the light detector unchanged, and so
do Goals 18–21 (Goal 19 changed only the light detector's threshold). Each cache was computed twice and accepted only
when the copies matched within 0.01 px for boxes and 1e-4 for scores (the
two copies of each RT-DETR cache differed by 0.0 in every box and score). The
base carrier is a pyramidal LK point tracker that moves each track's box
between detector calls; tracks are matched to detections by IoU at call
frames. A stride-*k* arm at phase *p* (0 ≤ *p* < *k*) calls the detector on
frame 1 and on every frame *t* ≥ 2 with (*t* − 1 − *p*) mod *k* = 0. Because
the result depends on the phase, a stride-*k* arm is run at all *k* phases.
Tracker output is scored with a vendored copy of TrackEval; each sequence's
metrics are averaged over phases, then over sequences. PersonPath22
(Goals 18 and 19) is annotated only on key frames (about 5 per second):
trackers run on every frame at the native frame rate, and only the key
frames are scored, against the amodal boxes; in Goal 19 the same tracker
output was also rescored against the visible boxes on the same key frames.
MOTSynth (Goal 20) and Caltech Pedestrians (Goal 21) are annotated on
every frame; trackers ran on the first 900 frames of each video and every
one of them was scored.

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
without a result. Two Goals had no gate by design and were decided by an
exploratory rule the author fixed before their runs: Goal 16, whose
schedule reads ground truth, so it ran only on development data, and
Goal 22, a diagnosis on videos that earlier gates had already used, on
which no new gate may be committed.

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
train sequences (Goals 07–13); Goal 14 had no dev runs; Goal 15's only dev runs were two harness checks on two DanceTrack train1 sequences, with no timing value read; Goals 16 and 17 used all 20 DanceTrack train1 sequences (the dev and training sequences of Goals 01–05), Goal 16 for its oracle and Goal 17 to choose its detector's score threshold; Goal 18 had no dev runs and took every setting from Goal 17; Goal 19 used 20 further PersonPath22 videos to choose the light detector's threshold; Goals 20 and 21 had no dev runs and took every setting from Goal 18. Gate data were
DanceTrack val (25 sequences), SportsMOT val (45 sequences), MOT17 train
(7 videos), DanceTrack train2 (20 sequences, 20,077 frames, none shared
with the train1 dev and training sequences or with val) and PersonPath22
(40 videos, 30,258 frames, for Goal 18, and 40 further videos, 27,133
frames, for Goal 19, taken in order from one seeded sample of the 173
eligible videos drawn before any run, disjoint from each other and from
Goal 19's dev videos), and MOTSynth (40 videos, the first 900 frames of
each, 36,000 frames, for Goal 20, from a seeded sample of its 764 videos
drawn before any run), and Caltech Pedestrians (40 videos, the first 900
frames of each, 36,000 frames, for Goal 21, from a seeded sample of the 62
of its 137 videos with at least 900 pedestrian boxes from at least 2
people in those frames, drawn before any run; the frame-alignment check
used other videos). A
split counts as used once any gate on it has been evaluated, and reuse is
tracked by content: a comparison may not be gated on data where one of its
arms' results is already known. DanceTrack val was used three times,
SportsMOT val three times, MOT17 train once, DanceTrack train2 twice
(Goals 14 and 17), each of the two PersonPath22 sets once (Goals 18 and 19), MOTSynth once (Goal 20) and Caltech Pedestrians once (Goal 21); Goal 22 ran one diagnostic arm, without a gate, on the gate videos of Goals 18, 20 and 21; Goal 15 timed the frames of DanceTrack train2 without
reading labels, a reuse that the comparison of Goal 14 had chosen. Goal 17
used a new expensive detector, and no RT-DETR arm had run on any split
before it, but the Faster R-CNN result of the same D10 comparison on DanceTrack train2
was known when the split was chosen.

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
and the single-object trackers is not counted. The timings stored with the
RT-DETR caches include CPU pre- and post-processing, so they are not
comparable with the others; they are not used, and Goals 17–21 make no
cost claim.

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
| 16 | GT-reading oracle bound for call timing, LK, 1 in 8, 12, 16 | D22 | — (exploratory, dev only) | call-timing line reopened by the author's rule |
| 17 | Goal 14 comparison and LK stride 8 vs 12 with RT-DETR | D23 | DanceTrack train2 | positive within scope |
| 18 | Goal 17 repeated on unused data, no tuning | D24 | PersonPath22 (40 videos) | negative; G-0053 failed |
| 19 | Goal 18 with the light threshold pinned on PersonPath22, and visible boxes | D25 | PersonPath22 (40 further videos) | negative; G-0056–G-0058 failed |
| 20 | Goal 18 repeated on another unused dataset, no tuning | D26 | MOTSynth (40 videos, first 900 frames) | positive within scope |
| 21 | Goal 18 repeated on an unused real dataset, no tuning | D27 | Caltech Pedestrians (40 videos, first 900 frames) | negative; G-0062 and G-0063 failed |
| 22 | Is the light detector why D10 failed on PersonPath22 and Caltech? | D28 | — (exploratory, on Goals 18, 20 and 21's gate videos) | rule outcome "sufficient" on both; the same gain on the control |

Table: Table 2. Evaluated gates. "CI lower" and "CI upper" are the 2.5th and 97.5th percentiles of the paired bootstrap mean over sequences; "mean" is the plain mean of per-sequence differences. Values rounded; full precision in `research/gates/`. Each equals its blind recomputation within 4e-15.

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
| G-0050 | 17 | D10 s12 − LK s8 (RT-DETR) | HOTA | CI lower | 1.476 | > −1 | passed |
| G-0051 | 17 | same | IDSW | mean | −12.002 | ≤ 0 | passed |
| G-0052 | 17 | LK s8 − LK s12 (RT-DETR) | HOTA | CI lower | 1.382 | > 0 | passed |
| G-0053 | 18 | D10 s12 − LK s8 (RT-DETR, PersonPath22) | HOTA | CI lower | −1.289 | > −1 | failed |
| G-0054 | 18 | same | IDSW | mean | −3.694 | ≤ 0 | passed |
| G-0055 | 18 | LK s8 − LK s12 (RT-DETR, PersonPath22) | HOTA | CI lower | 0.634 | > 0 | passed |
| G-0056 | 19 | D10 s12 (light 0.3) − LK s8 (RT-DETR, PersonPath22, amodal) | HOTA | CI lower | −1.500 | > −1 | failed |
| G-0057 | 19 | same, visible boxes | HOTA | CI lower | −1.677 | > −1 | failed |
| G-0058 | 19 | D10 s12, light 0.3 − light 0.5 (amodal) | HOTA | CI lower | −0.030 | > 0 | failed |
| G-0059 | 20 | D10 s12 − LK s8 (RT-DETR, MOTSynth) | HOTA | CI lower | 0.121 | > −1 | passed |
| G-0060 | 20 | same | IDSW | mean | −17.716 | ≤ 0 | passed |
| G-0061 | 20 | LK s8 − LK s12 (RT-DETR, MOTSynth) | HOTA | CI lower | 1.175 | > 0 | passed |
| G-0062 | 21 | D10 s12 − LK s8 (RT-DETR, Caltech) | HOTA | CI lower | −2.126 | > −1 | failed |
| G-0063 | 21 | same | IDSW | mean | 0.016 | ≤ 0 | failed |
| G-0064 | 21 | LK s8 − LK s12 (RT-DETR, Caltech) | HOTA | CI lower | 0.536 | > 0 | passed |

Table: Table 3. Absolute levels of the arms run on held-out gate data (the learned policy of G-0015 is omitted; MOT17 has no LK arm) (per-sequence phase means, then mean over sequences; not gated) and cached detector time (Section 3.4; left empty for the RT-DETR rows, whose stored timings include CPU pre- and post-processing and are not comparable; PersonPath22 metrics are on key frames only, calls per frame over all frames; Goal 19's visible rows rescore the same tracker runs against the visible boxes; MOTSynth and Caltech Pedestrians metrics on every frame of the first 900). From `paper/make_levels.py`, output `paper/table_levels.csv`.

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
| DanceTrack train2 (RT-DETR) | every frame (LK) | 33.19 | 64.96 | 18.04 | 71.72 | 30.36 | 147.50 | 1.000 | — |
| DanceTrack train2 (RT-DETR) | LK stride 4 | 30.53 | 58.33 | 17.13 | 68.19 | 31.39 | 98.59 | 0.251 | — |
| DanceTrack train2 (RT-DETR) | LK stride 8 | 27.20 | 52.56 | 15.20 | 58.17 | 28.89 | 98.24 | 0.126 | — |
| DanceTrack train2 (RT-DETR) | LK stride 12 | 25.08 | 48.87 | 13.89 | 49.72 | 27.08 | 97.07 | 0.084 | — |
| DanceTrack train2 (RT-DETR) | LK stride 16 | 23.59 | 46.19 | 13.07 | 42.93 | 25.55 | 95.81 | 0.064 | — |
| DanceTrack train2 (RT-DETR) | D10 stride 12 | 29.37 | 54.07 | 17.09 | 60.09 | 31.46 | 86.24 | 0.084 | — |
| PersonPath22 (RT-DETR) | every frame (LK) | 33.18 | 32.09 | 36.63 | 32.86 | 35.88 | 83.12 | 1.000 | — |
| PersonPath22 (RT-DETR) | LK stride 4 | 33.20 | 31.43 | 37.29 | 33.04 | 37.32 | 66.08 | 0.252 | — |
| PersonPath22 (RT-DETR) | LK stride 8 | 32.02 | 30.37 | 36.04 | 31.84 | 36.80 | 62.39 | 0.127 | — |
| PersonPath22 (RT-DETR) | LK stride 12 | 31.14 | 29.47 | 35.15 | 30.39 | 36.25 | 60.89 | 0.085 | — |
| PersonPath22 (RT-DETR) | LK stride 16 | 30.35 | 28.68 | 34.34 | 28.96 | 35.63 | 60.06 | 0.064 | — |
| PersonPath22 (RT-DETR) | D10 stride 12 | 31.18 | 29.14 | 35.51 | 30.39 | 36.48 | 58.69 | 0.085 | — |
| PersonPath22, Goal 19 (RT-DETR) | LK stride 8 | 27.52 | 25.71 | 32.95 | 27.48 | 30.61 | 49.86 | 0.127 | — |
| PersonPath22, Goal 19 (RT-DETR) | LK stride 12 | 26.80 | 24.93 | 32.38 | 26.28 | 30.06 | 47.74 | 0.085 | — |
| PersonPath22, Goal 19 (RT-DETR) | D10 stride 12, light 0.3 | 26.42 | 24.60 | 31.86 | 26.39 | 30.09 | 46.44 | 0.085 | — |
| PersonPath22, Goal 19 (RT-DETR) | D10 stride 12, light 0.5 | 26.38 | 24.54 | 31.90 | 26.35 | 30.04 | 46.59 | 0.085 | — |
| PersonPath22, Goal 19, visible (RT-DETR) | LK stride 8 | 32.92 | 32.69 | 36.16 | 35.12 | 36.06 | 51.46 | 0.127 | — |
| PersonPath22, Goal 19, visible (RT-DETR) | LK stride 12 | 31.84 | 31.40 | 35.38 | 33.27 | 35.34 | 48.81 | 0.085 | — |
| PersonPath22, Goal 19, visible (RT-DETR) | D10 stride 12, light 0.3 | 31.73 | 31.22 | 35.39 | 33.66 | 35.46 | 47.03 | 0.085 | — |
| PersonPath22, Goal 19, visible (RT-DETR) | D10 stride 12, light 0.5 | 31.68 | 31.15 | 35.41 | 33.62 | 35.40 | 47.30 | 0.085 | — |
| MOTSynth (RT-DETR) | every frame (LK) | 25.64 | 32.89 | 21.38 | 34.44 | 25.91 | 257.60 | 1.000 | — |
| MOTSynth (RT-DETR) | LK stride 4 | 23.11 | 29.78 | 19.29 | 32.26 | 25.22 | 194.11 | 0.251 | — |
| MOTSynth (RT-DETR) | LK stride 8 | 20.61 | 26.57 | 17.26 | 26.61 | 23.28 | 188.12 | 0.126 | — |
| MOTSynth (RT-DETR) | LK stride 12 | 19.23 | 24.48 | 16.31 | 22.33 | 22.13 | 183.87 | 0.084 | — |
| MOTSynth (RT-DETR) | LK stride 16 | 17.93 | 22.72 | 15.31 | 18.39 | 20.74 | 181.56 | 0.064 | — |
| MOTSynth (RT-DETR) | D10 stride 12 | 21.34 | 26.41 | 18.63 | 25.80 | 23.61 | 170.41 | 0.084 | — |
| Caltech Pedestrians (RT-DETR) | every frame (LK) | 22.31 | 20.55 | 25.83 | 17.12 | 29.88 | 22.70 | 1.000 | — |
| Caltech Pedestrians (RT-DETR) | LK stride 4 | 23.29 | 20.37 | 28.28 | 17.33 | 32.01 | 9.60 | 0.251 | — |
| Caltech Pedestrians (RT-DETR) | LK stride 8 | 22.95 | 19.85 | 28.18 | 16.01 | 31.81 | 8.00 | 0.126 | — |
| Caltech Pedestrians (RT-DETR) | LK stride 12 | 22.22 | 19.21 | 27.36 | 14.17 | 30.79 | 7.79 | 0.084 | — |
| Caltech Pedestrians (RT-DETR) | LK stride 16 | 21.45 | 18.53 | 26.51 | 12.22 | 29.59 | 7.74 | 0.064 | — |
| Caltech Pedestrians (RT-DETR) | D10 stride 12 | 21.23 | 18.49 | 25.88 | 11.45 | 29.14 | 8.01 | 0.084 | — |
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

## 4.7 An oracle bound for call timing (Goal 16)

Goals 01–05 tried call rules but never measured how much well-timed calls
can gain at all. Goal 16 bounded this on development data with an oracle
that reads ground truth (GT). Per sequence and budget, a dynamic programme
chose at most as many calls as stride *k* at phase 0 (frame 1 always
called, no gap longer than 4*k* frames) with the least total box error of
the carried boxes against GT (box error: 1 − mean over GT boxes of the best
IoU with a reported box), and the unchanged LK tracker then ran that
schedule with the Faster R-CNN cache. Budgets were 1 in 8, 1 in 12 and 1 in
16, on all 20 DanceTrack train1 sequences, with one configuration fixed
before its run and no gate. The programme minimises box error and ignores
identities, so it is not the HOTA-optimal schedule. The author's rule,
fixed before the run, reopened the call-timing line if at 1 in 12 the CI
lower bound of oracle − phase-mean stride was at least +1.0 HOTA; it was an
exploratory 2.16 (mean an exploratory +3.12, CI [2.16, 4.15]), so the line
was reopened.

The oracle is the GT-selected best of a schedule family, scored on the same
GT, and most of that number is not about timing. Choosing the best of the
12 phases with GT already gives an exploratory +2.11 of the exploratory
+3.12. Over the best GT-chosen phase the oracle adds an exploratory +1.04
(CI [0.45, 1.67]) at 1 in 8, an exploratory +1.01 (CI [−0.004, 1.93]) at
1 in 12 and an exploratory +0.34 (CI [−0.67, 1.22]) at 1 in 16. Part of the
gain is a detection-quality channel that only GT reveals: at 1 in 12 the
mean own-detection error at the oracle's call frames was an exploratory
0.1691, against an exploratory 0.2014 at the call frames of stride 12 at
phase 0; how much of the gain it accounts for was not measured. The gain
of the oracle over the phase-mean stride at 1 in 12 was mostly in DetA (an
exploratory +4.93) rather than AssA (an exploratory +1.86). The author took
the exploratory oracle − best-phase contrast at 1 in 12 (about +1 HOTA, CI
lower bound about 0) as the ceiling for any future call
policy; no such Goal was opened.

## 4.8 A stronger expensive detector (Goal 17)

All earlier Goals used one expensive detector. Goal 17 replaced it with
RT-DETR R50 (COCO-only weights, person class) and asked, on DanceTrack
train2, whether LK still loses HOTA from stride 8 to stride 12 and whether
D10 at stride 12, with its configuration and light detector unchanged,
still keeps HOTA within one point of LK at stride 8. The tracker's score
threshold for RT-DETR, 0.6, was the best of 5 thresholds (0.3 to 0.7) by
the HOTA of LK with detection on every frame on the 20 train1 sequences; it
was not separable from 0.5 there (an exploratory +0.445, CI [−0.522,
1.371]), and the result holds only at 0.6. The gates were committed after
this choice and before any RT-DETR output on train2 existed, and every arm
ran once. This was the second gate use of train2: the Faster R-CNN result
of the same D10 comparison (Goal 14) was known when the split was chosen.

All three gates passed (Table 2). D10 at stride 12 against LK at stride 8
had a HOTA CI lower bound of 1.476 against a bar of −1 (G-0050; mean
+2.176, higher on 17 of 20 sequences) and 12.00 fewer identity switches per
sequence on average (G-0051); DetA, AssA and MOTA were also higher, with
CIs above zero (Table 7). LK at stride 8 against stride 12 had a HOTA CI
lower bound of 1.382 against a bar of 0 (G-0052; mean +2.121). D10 made
the same number of expensive RT-DETR calls as LK at stride 12, a third
fewer than LK at stride 8, but ran its light detector on 220,627 of 240,924
sequence-phase frames (91.6%), so the result is one of fewer expensive
calls, not of less compute or time; nothing was timed. The rest of the LK
curve is reported, not gated: HOTA 33.19 with detection on every frame,
30.53 at stride 4, 27.20 at stride 8, 25.08 at stride 12 and 23.59 at
stride 16 (Table 3).

Two facts limit the reading. On the same 20 sequences, the per-sequence
HOTA differences D10 stride 12 − LK stride 8 under the two detectors
correlate (r = 0.835), so Goal 17 is a weak replication of Goal 14, not
independent evidence. And the mean HOTA of the gated arms barely moved with
the stronger detector (D10 stride 12 29.09 → 29.37, LK stride 8 27.27 →
27.20), so the result does not show that RT-DETR raised HOTA at strides 8
to 12.

Table: Table 7. Goal 17 on DanceTrack train2 with RT-DETR R50 at threshold 0.6 (20 sequences, one run): mean per-sequence difference D10 stride 12 − LK stride 8, paired bootstrap 95% CI (seed 20261208). From `research/diagnostics/d23_reported.py`.

| Metric | Difference | 95% CI |
|---|---|---|
| HOTA | +2.176 | [1.476, 2.875] |
| DetA | +1.514 | [0.564, 2.448] |
| AssA | +1.892 | [1.326, 2.478] |
| MOTA | +1.924 | [0.192, 3.842] |
| IDSW | −12.002 | [−17.898, −6.662] |

## 4.9 Repeating Goal 17 on unused data (Goal 18)

Goal 18 asked whether the Goal 17 result holds on data that no part of the
study had used. The configuration was fixed and not tuned: RT-DETR R50 at
threshold 0.6 (the best of 5 on DanceTrack train1; neither it nor the light
detector's threshold was checked on the new data), D10 unchanged at stride
12, LK at every frame and strides 4, 8, 12 and 16, all phases. The data were
40 PersonPath22 videos [@shuai2022personpath22] at 24 to 30 fps (30,258
frames), a real-world person-tracking dataset outside the dance and sports
domains of the earlier splits, drawn by a seeded sample before any run; the three gates of Goal 17 were
committed before any detector ran on them, and every arm ran once (two
byte-identical copies). Trackers ran on every frame; HOTA was scored on the
annotated key frames only, against the amodal boxes.

The headline comparison failed (Table 2): D10 at stride 12 against LK at
stride 8 had a HOTA CI lower bound of −1.289 against a bar of −1 (G-0053;
mean −0.846, CI [−1.289, −0.341], lower on 32 of 40 videos). Non-inferiority
within one point is therefore not shown, and D10 was worse than LK at
stride 8 (the CI excludes 0); with the mean inside the margin, it is not
shown to be worse by more than one point. D10 had 3.69 fewer counted
identity switches per video (G-0054 passed), but also lower DetA and MOTA,
with CIs below zero, and AssA and IDF1 differences not separable from zero
(Table 8), so the pass reads as fewer counted switches, not better
association. At the same expensive calls, D10 at stride 12 against LK at
stride 12 differed in HOTA by +0.034 (CI [−0.553, 0.688]): the light
carrier added no detectable HOTA over LK here. LK at stride 8 against
stride 12 had a HOTA CI lower bound of 0.634 against a bar of 0 (G-0055
passed; mean +0.880, against +2.121 on DanceTrack train2). The rest of the
LK curve is reported, not gated: HOTA 33.18 with detection on every frame,
33.20 at stride 4, 32.02 at stride 8, 31.14 at stride 12 and 30.35 at
stride 16 (Table 3). As on DanceTrack, D10 made a third fewer expensive
calls than LK at stride 8 but ran its light detector on 332,398 of 363,096
video-phase frames (91.5%); nothing was timed.

The reason the result did not carry over is not known. The scene domain,
the light detector's fixed threshold, key-frame scoring and the amodal
boxes all changed at once, and one run cannot separate them.

Table: Table 8. Goal 18 on 40 PersonPath22 videos with RT-DETR R50 at threshold 0.6 (key-frame HOTA, amodal boxes, one run): mean per-video difference D10 stride 12 − LK stride 8, paired bootstrap 95% CI (seed 20261209). From `research/diagnostics/d24_reported.py`.

| Metric | Difference | 95% CI |
|---|---|---|
| HOTA | −0.846 | [−1.289, −0.341] |
| DetA | −1.223 | [−1.523, −0.947] |
| AssA | −0.530 | [−1.275, 0.395] |
| MOTA | −1.451 | [−1.884, −1.014] |
| IDF1 | −0.312 | [−0.746, 0.220] |
| IDSW | −3.694 | [−5.269, −2.275] |

## 4.10 The light detector's threshold and the box type on PersonPath22 (Goal 19)

Goal 19 asked whether two settings that Goal 18 had carried over unchecked
account for its result: the light detector's score threshold (0.5) and the
box type of the ground truth (amodal). The threshold was chosen on 20
further PersonPath22 videos used only for development: D10 at stride 12
ran at light thresholds 0.3, 0.4, 0.5, 0.6 and 0.7, all other settings
unchanged, and the highest mean key-frame HOTA chose 0.3, the best of 5
and the lowest value tried (an exploratory 26.612 against an exploratory
26.501 at 0.5). Three gates were then committed and run once on 40 more
PersonPath22 videos (27,133 frames) that no part of the study had used: D10
at stride 12 with threshold 0.3 against LK at stride 8, scored against the
amodal boxes (G-0056) and, by rescoring the same tracker output, against
the visible boxes on the same key frames (G-0057), both with Goal 18's bar
of −1; and D10 at 0.3 against D10 at 0.5 (G-0058, bar 0).

All three failed (Table 2). Against amodal boxes, D10 at stride 12 against
LK at stride 8 had a HOTA CI lower bound of −1.500 (mean −1.106, CI
[−1.500, −0.707], lower on 36 of 40 videos); against visible boxes −1.677
(mean −1.189, CI [−1.677, −0.692], lower on 33 of 40). Non-inferiority
within one point is not shown for either box type, and D10 was worse than
LK at stride 8 (both CIs exclude 0), not shown to be worse by more than one
point. The visible-box scores rescore the same tracker output and are not
independent evidence; the HOTA gap against visible boxes was no smaller
than against amodal ones, so the result does not support the idea that
D10 loses mainly on occluded people. The pinned threshold was not shown
better than 0.5: HOTA +0.039, CI [−0.030, 0.106] (Table 9); on these videos
any difference is at most about 0.1 HOTA. At the same expensive calls, D10
at 0.3 against LK at stride 12 differed in HOTA by −0.386 (CI [−0.806,
0.085]) against amodal and −0.111 (CI [−0.651, 0.479]) against visible
boxes, not separable from zero. D10 ran its light detector on 298,023 of
325,596 video-phase frames (91.5%); nothing was timed.

Within the tested range (light threshold 0.3–0.7, the other D10 settings
unchanged), neither change removed the gap seen in Goal 18. That the method
itself does not carry over to PersonPath22 is a hypothesis; other D10
settings, thresholds below 0.3 and per-frame scoring were not tested.

Table: Table 9. Goal 19 on 40 further PersonPath22 videos with RT-DETR R50 at threshold 0.6 (key-frame scoring, one run): mean per-video difference, paired bootstrap 95% CI (seed 20261210). The visible column rescores the same tracker output. From `research/diagnostics/d25_reported.py`.

| Comparison | Metric | Amodal boxes | Visible boxes |
|---|---|---|---|
| D10 s12 (0.3) − LK s8 | HOTA | −1.106 [−1.500, −0.707] | −1.189 [−1.677, −0.692] |
| D10 s12 (0.3) − LK s8 | DetA | −1.108 [−1.378, −0.851] | −1.462 [−1.808, −1.118] |
| D10 s12 (0.3) − LK s8 | AssA | −1.084 [−1.798, −0.381] | −0.770 [−1.556, 0.019] |
| D10 s12 (0.3) − LK s8 | MOTA | −1.085 [−1.393, −0.770] | −1.462 [−1.990, −0.982] |
| D10 s12 (0.3) − LK s8 | IDF1 | −0.514 [−0.857, −0.172] | −0.600 [−1.043, −0.168] |
| D10 s12 (0.3) − LK s8 | IDSW | −3.415 [−5.664, −1.484] | −4.433 [−6.513, −2.677] |
| D10 s12 (0.3) − LK s12 | HOTA | −0.386 [−0.806, 0.085] | −0.111 [−0.651, 0.479] |
| D10 s12 (0.3) − D10 s12 (0.5) | HOTA | +0.039 [−0.030, 0.106] | +0.050 [−0.020, 0.118] |

## 4.11 Another unused dataset (Goal 20)

Goal 20 asked whether the D10 result holds on another dataset that no part
of the study had used, with every setting fixed as in Goal 18: RT-DETR R50
at threshold 0.6 (the best of 5 on DanceTrack train1 dev data), D10
unchanged (light threshold 0.5), LK at every frame
and strides 4, 8, 12 and 16, all phases. The data were 40 videos of
MOTSynth [@fabbri2021motsynth], a synthetic pedestrian dataset rendered
from a video game, at 20 fps and 1920×1080, the first 40 of a seeded
sample of its 764 videos, none skipped; only the first 900 frames of each
were used (36,000 frames). MOTSynth is annotated on every frame, and every
frame was scored, against boxes not clipped to the image and without a
visibility filter. Before the gate data, the frame alignment of the ground
truth was checked on two videos outside the sample: RT-DETR's boxes matched
it best at offset 0. Goal 18's three gates were committed before any
detector ran on the 40 videos, and every arm ran once (two byte-identical
copies; the run stopped once on a host failure and was resumed).

All three passed (Table 2). D10 at stride 12 against LK at stride 8 had a
HOTA CI lower bound of 0.121 against a bar of −1 (G-0059; mean +0.736,
median +0.382, CI [0.121, 1.468], lower on 16 of 40 videos), so it kept
HOTA within one point. A reading of it as better than LK at stride 8 rests
on a lower bound just above 0; the per-video differences are skewed, larger
on videos where LK at every frame scores higher (correlation 0.42) but not
related to LK at stride 8's own HOTA (correlation −0.03). D10 had 17.716
fewer counted identity switches per video (G-0060 passed) and higher AssA,
but lower MOTA, and its DetA and IDF1 differences are not separable from
zero (Table 10); in LK, counted switches also fell as the stride grew
(257.60 per video with detection on every frame, 181.56 at stride 16), so
the pass reads as fewer counted switches and higher AssA, not better
tracking overall. At the same expensive calls, D10 at stride 12 against LK
at stride 12 differed in HOTA by +2.114 (CI [1.346, 3.012]), unlike on
PersonPath22. LK at stride 8 against stride 12 had a HOTA CI lower bound of
1.175 against a bar of 0 (G-0061 passed; mean +1.378, higher on all 40
videos). Absolute HOTA was low: 25.64 with detection on every frame, 20.61
at stride 8 (Table 3). D10 made a third fewer expensive calls than LK at
stride 8 but ran its light detector on 395,560 of 432,000 video-phase
frames (91.6%); nothing was timed.

Across the two external datasets tested with this bar up to Goal 20
(Section 4.12 adds a third), D10's
non-inferiority to LK at stride 8 passed on 1 of 2: on MOTSynth, which is
synthetic, and not on the real PersonPath22 videos (Goals 18 and 19). The
domain, the frame rate, every-frame scoring and the ground-truth
conventions all differ between the two at once, so any explanation of the
contrast is a hypothesis.

Table: Table 10. Goal 20 on 40 MOTSynth videos (first 900 frames, every frame scored) with RT-DETR R50 at threshold 0.6 (one run): mean per-video difference D10 stride 12 − LK stride 8, paired bootstrap 95% CI (seed 20261218). From `research/diagnostics/d26_reported.py`.

| Metric | Difference | 95% CI |
|---|---|---|
| HOTA | +0.736 | [0.121, 1.468] |
| DetA | −0.161 | [−0.570, 0.303] |
| AssA | +1.370 | [0.466, 2.573] |
| MOTA | −0.805 | [−1.366, −0.133] |
| IDF1 | +0.330 | [−0.157, 0.897] |
| IDSW | −17.716 | [−24.490, −12.184] |

## 4.12 An unused real dataset (Goal 21)

Goal 21 repeated Goal 20 on real video, with every setting unchanged
(RT-DETR R50 at threshold 0.6, the best of 5 on DanceTrack train1; D10 with
light threshold 0.5; LK at every frame and strides 4, 8, 12 and 16, all
phases). The data were 40 videos of Caltech Pedestrians
[@dollar2009caltech], filmed by a camera in a moving car, at 30 fps
and 640×480: the first 40 of a seeded sample of the 62 of its 137 videos
that hold, in their first 900 frames, at least 900 pedestrian boxes from at
least 2 people, none skipped; only the first 900 frames of each were used
(36,000 frames). Every frame was scored against boxes not clipped to the
image and without a height or visibility filter; boxes labelled as groups
of people or as uncertain were distractors. The alignment check fixed
before the data failed on the two videos set aside for it; the author
then had 24 informative videos outside the 40 gate videos checked, and by
the rule then fixed,
the images of five of the dataset's recording sets start one frame later
against the ground truth (21 of the 40 videos). On the 40, a post-hoc check
found the best alignment at offset 0 on only 17, often on flat curves, so
the ground truth is not shown to be aligned frame for frame; every arm was
scored against the same ground truth. Goal 20's three gates, with the
same metrics and bars, were committed before any detector ran on the 40 videos, and every arm ran once
(two byte-identical copies).

G-0062 and G-0063 failed and G-0064 passed (Table 2). D10 at stride 12
was more than one point below LK at stride 8: the whole HOTA CI lies below
−1 (mean −1.718, CI [−2.126, −1.333], lower on 38 of 40 videos; Table 11),
and the critic found the same under other bootstrap seeds, a t-interval
and a bootstrap over the 9 recording sets. No identity-switch difference
was shown: G-0063 failed by +0.016 switches per video, with a CI from
−0.49 to +0.52, which does not show that D10 has more switches. At equal
expensive calls, D10 at stride 12 was also below LK at stride 12 (HOTA
−0.989, CI [−1.416, −0.572]), so the gap is not only the sparser stride.
LK at stride 8 against stride 12 had a HOTA CI lower bound of 0.536
(G-0064; mean +0.729). Absolute HOTA was low (LK at every frame, mean
22.31, median 20.9 over videos, from 0 to 42; Table 3), and LK's HOTA was
not monotone in calls (every frame below strides 4 and 8). That RT-DETR at
0.6 misses Caltech's small pedestrians is a hypothesis, not tested (one
video has no RT-DETR box at 0.6 on its ground truth and scores 0 in every
arm). D10 ran its light detector on 395,560 of 432,000 video-phase frames
(91.6%); nothing was timed. The 40 videos come from 9 recording sets, and
videos of one set are related.

Across the external datasets tested with this bar, D10's non-inferiority
to LK at stride 8 thus passed on 1 of 3: on synthetic MOTSynth, not on
PersonPath22 (Goals 18 and 19) and not on Caltech. Caltech differs from
PersonPath22 in every-frame against key-frame scoring and from both in its
camera, in a moving car, and its resolution, and, by the Design Note's
reading of two annotation files, in pedestrian size; none of these was tested, so the
contrast is not attributed to real against synthetic video, and any
explanation is a hypothesis.

Table: Table 11. Goal 21 on 40 Caltech Pedestrians videos (first 900 frames, every frame scored) with RT-DETR R50 at threshold 0.6 (one run): mean per-video difference D10 stride 12 − LK stride 8, paired bootstrap 95% CI (seed 20261223), and the number of videos where it is negative. From `research/diagnostics/d27_reported.py`.

| Metric | Difference | 95% CI | Videos negative |
|---|---|---|---|
| HOTA | −1.718 | [−2.126, −1.333] | 38 of 40 |
| DetA | −1.362 | [−1.633, −1.102] | 39 of 40 |
| AssA | −2.298 | [−3.033, −1.612] | 35 of 40 |
| MOTA | −4.554 | [−5.750, −3.450] | 37 of 40 |
| IDF1 | −2.668 | [−3.433, −1.944] | 36 of 40 |
| IDSW | +0.016 | [−0.492, 0.518] | 25 of 40 |

## 4.13 Why the external datasets differ: a diagnosis (Goal 22)

Goal 22 asked whether the light detector's quality is why D10 failed on
PersonPath22 and Caltech but not on MOTSynth. Every video of the three
sets had already been used by a gate, so no gate could be committed; as
in Goal 16, an exploratory rule was fixed before the run. One diagnostic
arm, D10rt, is D10 at stride 12 (all phases) with the light detector's
boxes replaced by RT-DETR's at 0.6, the expensive detector's own cache;
every other setting was that of the original D10 runs, on Goal 18's
PersonPath22, Goal 20's MOTSynth and Goal 21's Caltech videos, scored as
in those Goals (two byte-identical runs). With S = D10rt − D10 and G =
D10rt − LK at stride 8 (HOTA, paired bootstrap over videos), the rule
called the light detector's quality *sufficient* on a failing dataset if
G's CI lower bound was above −1 and S's above 0.

Both failing datasets came out sufficient (Table 12): with RT-DETR's
boxes, D10 at stride 12 was not more than one point below LK at stride 8
on PersonPath22 (G +1.409, CI [0.949, 1.953]) and Caltech (G −0.055, CI
[−0.227, 0.130]). D10rt uses the expensive detector's boxes on every
frame, so it is a diagnostic arm, not a usable one, and its HOTA is close
to LK with detection on every frame (+0.251, CI [−0.526, 1.039], on
PersonPath22; +0.584, CI [0.157, 1.055], on Caltech); no cost is claimed.
The rule's outcome does not explain the contrast between the datasets:
the gain from the substitution, S, was the same on the three within noise (about +2
HOTA; PersonPath22 − MOTSynth +0.292, CI [−0.193, 0.806], Caltech −
MOTSynth −0.301, CI [−0.806, 0.197]). Post hoc, and so only as a
hypothesis on used data, the contrast follows how much LK loses from
detection on every frame to stride 8 on each dataset: 5.036 HOTA on
MOTSynth, 1.158 on PersonPath22, and −0.639 on Caltech, where LK at every
frame is below LK at stride 8. On this reading, a carrier that loses about
2 HOTA to its light boxes can beat stride 8 only where stride 8 itself
loses more.

The detector measurements do not single out the light model either.
Per-video light recall correlates with RT-DETR's recall (Spearman 0.904,
0.953 and 0.959 on PersonPath22, MOTSynth and Caltech). RT-DETR at 0.6
does not find more pedestrians than the light detector on PersonPath22
(pooled recall 0.343 against 0.403) or MOTSynth (0.329 against 0.349);
its boxes are more precise (0.929 against 0.749; 0.968 against 0.776),
and they come from the same model and threshold as the boxes on call
frames, so the substitution changes precision and consistency together;
on PersonPath22 and Caltech its gain is larger in AssA than in DetA. Below 50 px neither detector
finds pedestrians on PersonPath22 or MOTSynth (recall at most 0.009) and
both find few on Caltech (0.124 and 0.135), where precision is low for
both (0.422 and 0.686), which may reflect the ground truth as much as the
detectors; neither was examined further. The arm ran once, at one
threshold, after Goal 19's sweep of the light threshold.

Table: Table 12. Goal 22: D10rt (D10 stride 12 with RT-DETR boxes at 0.6 in place of the light detector's) against D10 stride 12 (S) and LK stride 8 (G), and LK every frame − LK stride 8 (E), HOTA, mean per video and paired bootstrap 95% CI (seed 20261225; exploratory, on videos already used by gates). From `research/diagnostics/d28_reported.py` and `d28_posthoc.py`.

| Dataset | S = D10rt − D10 | G = D10rt − LK s8 | E = LK every − LK s8 | Rule outcome |
|---|---|---|---|---|
| PersonPath22 (Goal 18's 40) | +2.256 [1.892, 2.665] | +1.409 [0.949, 1.953] | +1.158 [0.228, 2.198] | sufficient |
| Caltech Pedestrians (Goal 21's 40) | +1.663 [1.287, 2.049] | −0.055 [−0.227, 0.130] | −0.639 [−1.145, −0.170] | sufficient |
| MOTSynth (Goal 20's 40, control) | +1.964 [1.665, 2.300] | +2.700 [2.061, 3.452] | +5.036 [3.754, 6.479] | — |

# 5 Discussion

Within the setup of Table 3, the tests give a consistent answer. With this
detector and an LK carrier, deciding *when* to call the detector from
tracker signals did not pay off with the rules tried: D1 and D3–D6 did not meet their development bars (a 5% relative HOTA
margin over stride 16 at 1 in 16, or HOTA not below stride 8 at 1 in 12,
on five dev sequences); D7 met its development bar on attempt 2 of 2 (after seven D6 attempts) and then failed its
held-out gate, non-inferiority to stride 8 by 1 HOTA point on DanceTrack
val (G-0015); an advantage over stride 12 at about the same calls was not
shown. The GT-reading oracle of Goal 16 (Section 4.7; exploratory, dev
data, no gate) reopened the line by the author's rule, but most of its gain
over the phase-mean stride was the GT choice of phase, part may come from
calling where the detector happens to be right, and the author took its
smaller contrast with the best GT-chosen phase as the ceiling for a call
policy. D10 kept HOTA within a point of LK stride 8 on SportsMOT val
with fewer expensive calls, and passed the same bars on fresh DanceTrack
train2 data, and again there with RT-DETR R50 as the expensive detector
(Goal 17; a weak replication on the same sequences, at one threshold, 0.6,
the best of 5 on train1 (dev) and not separable there from 0.5; the result
holds only at 0.6), but not on 40 unused PersonPath22 videos with the same
configuration (Goal 18), where it was worse than LK at stride 8 and added no
detectable HOTA over LK at equal calls, nor there with its light threshold
pinned on PersonPath22 or against visible boxes (Goal 19), while on 40
unused MOTSynth videos, which are synthetic, the same configuration passed
all three bars (Goal 20), and on 40 unused real Caltech Pedestrians videos
it was more than one point below LK at stride 8, and below LK at stride 12
at equal calls (Goal 21); its light detector runs on almost every frame, and timed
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

The protocol changed what we would otherwise have reported. Thirteen of the
fourteen critiques that followed gate evaluations blocked the wording of the
claims, as did the critiques of Goal 16's and Goal 22's exploratory results, and the author ruled that the critic's conditions be part of every
statement: a 0.03 margin above a bar (G-0017), three passes with every CI
containing zero (G-0038–G-0040), an identity-switch pass that came with
worse detection (G-0046), an oracle gain that was mostly the GT choice of
phase (Goal 16), and passes that replicate an earlier result on the same
sequences rather than show a gain from a stronger detector (G-0050–G-0052), and
an identity-switch pass on PersonPath22 that again came with worse detection
(G-0054), a threshold comparison that failed by a margin inside the
noise (G-0058), a non-inferiority pass on MOTSynth whose reading as
better rests on a lower bound just above 0 (G-0059), and an identity-switch
fail on Caltech Pedestrians that is noise-level, not evidence of more
switches (G-0063), and a diagnosis whose rule outcome does not explain the
contrast between the datasets (Goal 22). The two passes of the D10 comparison on DanceTrack train2 shared
their sequences; the fixed configuration run on unused data tested the
result elsewhere: it did not hold on PersonPath22 (Goal 18), Goal 19's two
settings did not change this, and on MOTSynth (Goal 20), a synthetic
dataset, its non-inferiority and identity-switch bars passed, with lower
MOTA, while on Caltech Pedestrians (Goal 21), a real dataset, it failed
non-inferiority with the whole CI below −1. A diagnosis on the same
videos (Goal 22) found the same gain from replacing the light boxes on
all three, so the light boxes do not explain the contrast; post hoc, it
follows LK's own loss from every frame to stride 8. A final review found that an earlier cost ratio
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
train2, and Goal 17 used it a second time, with the Faster R-CNN result of
the same comparison known; Goal 18 then needed another new dataset,
PersonPath22, Goal 19 a further 60 of its videos, Goal 20 a third
dataset, MOTSynth, and Goal 21 a fourth, Caltech Pedestrians; Goal 22's
diagnosis could only be exploratory, since every video it needed had
already been used by a gate. Preparing an
unused dataset can also fork: on Caltech the alignment check fixed in
advance failed, and the author fixed a per-set frame shift on other videos,
in three rounds, before the gates.

# 6 Limitations

Except in Goals 17–21, the expensive detector is an off-the-shelf COCO-person Faster R-CNN without score
filtering or fine-tuning; on SportsMOT its false positives make MOTA about
−150 for every arm (Table 3), and conclusions may not transfer to filtered
or fine-tuned detectors or to trackers with appearance association. One LK
implementation and two expensive detector families are covered: Faster
R-CNN in every Goal but five, and RT-DETR R50 in Goals 17–21 only, at one score
threshold (0.6, the best of 5 on DanceTrack dev data and not separable there from
0.5, never checked on PersonPath22, MOTSynth or Caltech Pedestrians), on DanceTrack train2 in its
second gate use, on two sets of 40 PersonPath22 videos scored on key frames
against amodal boxes (and, in Goal 19, visible boxes), and on 40 synthetic
MOTSynth videos and 40 real Caltech Pedestrians videos (of the 62 with
enough pedestrians), first 900 frames only, scored on every frame against
unclipped boxes without a visibility filter; on Caltech the ground truth
is not shown to be aligned frame for frame (a per-set one-frame image
shift, best post-hoc offset 0 on 17 of the 40 videos), and HOTA is low
(median 20.9 with detection on every frame). Before Goal 19 the light
detector's threshold was changed in only one development attempt (D11
attempt 2, 0.3, on SportsMOT train), and every gated arm with the light
detector used 0.5; Goal 19 varied it from 0.3 to 0.7 on PersonPath22
development videos.
Held-out data covered
strides 1 (every frame, on DanceTrack, PersonPath22, MOTSynth and Caltech Pedestrians), 4, 8 and
12; stride 16 appeared on held-out data only in Goals 17, 18, 20 and 21,
reported but not gated. Costs are cached detector timings on one GPU at batch 1, from
separate cache runs, except one end-to-end timing (Goal 15) with serial
stages, one phase and one run on the same GPU; batching and pipelined
deployment are not measured, and Goals 17–21 have no cost measurement. Goal
16's oracle minimises a box-error proxy and ignores identities, so it is
not the HOTA-optimal schedule, and it reads the GT of the same development
sequences it is scored on. Dev splits were reused across many directions, so the pinned
configurations are best-of-N on dev, with N stated for each result. Gate
sets are small, and SportsMOT clips share source videos. Goal 22 is
exploratory, on videos already used by gates, and its explanation of the
dataset contrast (LK's own loss from every frame to stride 8) is post hoc.
The study was
executed by language-model agents under the author's supervision; every
design decision was the author's recorded ruling and every number was
recomputed from raw files, but the agents wrote the code and ran the
experiments. Goal 19's runs took place after the calendar limit in its stop
rules, without the author's prior ruling that the rules require; the author
accepted them afterwards, and its gates had been committed before any run
on its gate videos.

# 7 Conclusion

In twenty-two research questions, thirteen tested on held-out data and one
timed end to end under gates committed in advance, no trigger rule tried passed a pre-registered
held-out gate against a fixed stride (the one that reached a gate, D7,
failed it). An oracle schedule that reads GT on 20 DanceTrack train1 dev
sequences, the GT-selected best of a schedule family scored on the same
GT, beat the phase-mean stride at 1 in 12 by an exploratory +3.12 HOTA
(CI [2.16, 4.15]) but the best GT-chosen phase only by an exploratory
+1.04 (CI [0.45, 1.67]) at 1 in 8, an exploratory +1.01 (CI [−0.004,
1.93]) at 1 in 12 and an exploratory +0.34 (CI [−0.67, 1.22]) at 1 in 16,
partly through a GT-only detection-quality channel (at 1 in 12,
own-detection error at its call frames an exploratory 0.1691 against an exploratory 0.2014; its
share not measured); the author reopened the call-timing line with the exploratory
oracle − best-phase contrast at 1 in 12 (about +1 HOTA, CI lower bound about
0) as the ceiling for a call policy. A light-detector carrier reduced expensive calls but, by cached
timings, not detector time, and timed live end to end (serial stages, batch 1,
phase 0, one run, one RTX 4070 Ti, torch default settings) it
did not show less time per frame than LK at stride 8; its non-inferiority
to LK at stride 8 passed again on fresh DanceTrack train2 data, while on DanceTrack val it had lower
HOTA than LK at stride 4 (−1.50, an ungated observation) while spending more cached
detector time (13.959 against 10.086 ms). With RT-DETR R50 as the
expensive detector (threshold 0.6, the best of 5 on train1 (dev) and not
separable there from 0.5; the result holds only at 0.6), it passed the same
bars again on DanceTrack train2 in that split's second gate use, and LK
lost HOTA from stride 8 to stride 12 there: fewer expensive calls, not less
compute, and a weak replication on the same sequences (r = 0.835), not a
gain from the stronger detector; the same configuration, untuned, did not
replicate on 40 unused PersonPath22 videos (Goal 18), where D10 at stride 12
was worse than LK at stride 8 (non-inferiority within one point not shown)
and added no detectable HOTA over LK at equal calls, and pinning the light
detector's threshold on PersonPath22 (0.3, the best of 5 in 0.3–0.7) or
scoring against visible boxes did not change this on 40 further videos
(Goal 19), while on 40 unused videos of the synthetic MOTSynth dataset,
with the same threshold of 0.6, it passed all three bars (Goal 20; HOTA CI
lower bound +0.121, within one
point, with fewer counted identity switches but lower MOTA), and on 40
unused real Caltech Pedestrians videos it failed (Goal 21; HOTA CI
[−2.126, −1.333], more than one point below), so its non-inferiority to LK
at stride 8 passed on 1 of the 3 external datasets, the synthetic one. An
exploratory diagnosis on the same videos (Goal 22) found that replacing
the light detector's boxes by RT-DETR's gained D10 about 2 HOTA on all
three, so the light boxes do not explain the contrast; post hoc, it follows how much LK itself loses from
every frame to stride 8. The one robust gain from changing the LK carrier itself was
background-motion masking of LK at equal calls (stride 12, SportsMOT val,
best of two dev attempts). Except Goals 17–21, these
results hold in a low-precision detection regime; all hold on small gate sets. We
release the gates, the decision ledger and the raw results so that each
test can be repeated or extended.

# Declarations

**Data availability.** Code, gate files, decision ledger, per-sequence
results and diagnostics are in the accompanying repository. The video
datasets (DanceTrack, SportsMOT, MOT17, PersonPath22, MOTSynth, Caltech Pedestrians) and model weights are not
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
