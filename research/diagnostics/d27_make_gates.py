"""Write research/gates/G-0062..G-0064.toml from the committed texts of G-0059..G-0061 (as first committed)
with the D27 constants: Caltech Pedestrians videos of data_manifest/d27_caltech_videos.txt, every-frame scoring
through data/caltech/keyframes.json and the GT tree data/caltech (sha256 lines of
data_manifest/d27_caltech_gt.sha256), the per-set frame shift of data_manifest/d27_caltech_shifts.txt, seed
20261223, results/d27_caltech_{d10,lk}.csv, caches runs/dets_{rtdetr,light}/caltech. Fails if any substitution
does not apply exactly as expected. Run from the repo root, once, before any D27 cache or run."""
import re
import subprocess
import sys
from pathlib import Path

NEW = {"G-0059": "G-0062", "G-0060": "G-0063", "G-0061": "G-0064"}


def first_text(gid: str) -> str:
    p = f"research/gates/{gid}.toml"
    c = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", p],
                       capture_output=True, text=True, check=True).stdout.split()[-1]
    return subprocess.run(["git", "show", f"{c}:{p}"], capture_output=True, text=True, check=True).stdout


def sub(text: str, old: str, new: str, count: int | None = None) -> str:
    n = text.count(old)
    if n == 0 or (count is not None and n != count):
        sys.exit(f"substitution {old[:60]!r}: found {n}, expected {count or '>=1'}")
    return text.replace(old, new)


def main() -> int:
    vids = [v for v in Path("data_manifest/d27_caltech_videos.txt").read_text().split("\n") if v]
    assert len(vids) == 40 and len(set(vids)) == 40 and all(re.fullmatch(r"c\d{2}_V\d{3}", v) for v in vids), vids
    gt_lines = [ln for ln in Path("data_manifest/d27_caltech_gt.sha256").read_text().split("\n") if ln]
    kf = [ln.split("  ")[0] for ln in gt_lines if ln.endswith("  data/caltech/keyframes.json")]
    assert len(gt_lines) == 41 and len(kf) == 1, gt_lines
    kf_sha = kf[0]
    old_kf = "47ac8ec445e9fdedd2488d8397453d7b19f824bdcf9e2da5b9c2e328339686bf"
    ms_names = None
    for old_id, new_id in NEW.items():
        t = first_text(old_id)
        if ms_names is None:
            ms_names = re.search(r"data_manifest/d26_motsynth_videos\.txt: (ms\d{3}(?:, ms\d{3}){39})\.", t).group(1)
        t = sub(t, f'id = "{old_id}"', f'id = "{new_id}"', 1)
        t = sub(t, 'title = "D26: ', 'title = "D27: ', 1)
        t = sub(t, "on 40 MOTSynth videos (RT-DETR, every-frame", "on 40 Caltech Pedestrians videos (RT-DETR, "
                   "every-frame", 1)
        t = sub(t, "docs/superpowers/plans/2026-12-18-d26-motsynth-replication.md",
                "docs/superpowers/plans/2026-12-23-d27-caltech-replication.md", 1)
        t = sub(t, "research/designs/2026-12-18-d26-motsynth-replication.md",
                "research/designs/2026-12-23-d27-caltech-replication.md", 1)
        t = sub(t, "no dev iteration (Goal 18 configuration: RT-DETR R50 at 0.6 as pinned on DanceTrack train1, "
                   "D10 config unchanged) -> MOTSynth, 40 videos, first 900 frames each (seeded sample, first use), "
                   "one run",
                "no dev iteration (Goal 18/20 configuration: RT-DETR R50 at 0.6 as pinned on DanceTrack train1, "
                "D10 config unchanged) -> Caltech Pedestrians, 40 videos, first 900 frames each (seeded sample "
                "among the 62 eligible under OC-197, first use), one run", 1)
        if old_id != "G-0061":
            t = sub(t, "results/d26_motsynth_d10.csv", "results/d27_caltech_d10.csv")
        t = sub(t, "results/d26_motsynth_lk.csv", "results/d27_caltech_lk.csv")
        t = sub(t, ", on MOTSynth", ", on Caltech Pedestrians")
        if old_id == "G-0061":
            t = sub(t, "RT-DETR expensive caches runs/dets_rtdetr/motsynth with", "RT-DETR expensive caches "
                       "runs/dets_rtdetr/caltech with", 1)
        t = sub(t, "Scoring: TrackEval MOT17 (sdb.evaluate) on every frame 1..900 of each video, through "
                   "sdb.run_schedules --eval-frames data/motsynth/keyframes.json (frames 1..900 of every video; "
                   f"sha256 {old_kf}) --eval-gt data/motsynth (gt/gt.txt per video: MOTSynth pedestrians class 1 "
                   "conf 1 and class 8 conf 0 rows, frames 1..900, boxes unclipped; seqinfo seqLength 900; MOT17 "
                   "distractor preprocessing).",
                "Scoring: TrackEval MOT17 (sdb.evaluate) on every frame 1..900 of each video, through "
                "sdb.run_schedules --eval-frames data/caltech/keyframes.json (frames 1..900 of every video; sha256 "
                f"{kf_sha}) --eval-gt data/caltech (gt/gt.txt per video: Caltech `person` boxes class 1 conf 1 and "
                "`people`/`person?`/`person-fa` boxes class 8 conf 0, frames 1..900, boxes unclipped; seqinfo "
                "seqLength 900; MOT17 distractor preprocessing). Images of sets 00, 01, 02, 06, 08 start at the "
                "second .seq frame (data_manifest/d27_caltech_shifts.txt; owner Ruling 2026-12-23 \"D27 alignment: "
                "frame shift decided per recording set\").", 1)
        t = sub(t, f"eval_frames_sha256 {old_kf}, eval_gt_sha256 equal to the 40 gt.txt lines of "
                   "data_manifest/d26_motsynth_gt.sha256",
                f"eval_frames_sha256 {kf_sha}, eval_gt_sha256 equal to the 40 gt.txt lines of "
                "data_manifest/d27_caltech_gt.sha256", 1)
        t = sub(t, "data_manifest/d26_motsynth_rtdetr.sha256 (RT-DETR caches runs/dets_rtdetr/motsynth)",
                "data_manifest/d27_caltech_rtdetr.sha256 (RT-DETR caches runs/dets_rtdetr/caltech)", 1)
        if old_id != "G-0061":
            t = sub(t, "data_manifest/d26_motsynth_light.sha256 (light caches runs/dets_light/motsynth)",
                    "data_manifest/d27_caltech_light.sha256 (light caches runs/dets_light/caltech)", 1)
        t = sub(t, "The sequences are the 40 MOTSynth videos of data_manifest/d26_motsynth_videos.txt: " + ms_names,
                "The sequences are the 40 Caltech Pedestrians videos of data_manifest/d27_caltech_videos.txt: "
                + ", ".join(vids), 1)
        if old_id != "G-0060":
            t = sub(t, "default_rng(20261218)", "default_rng(20261223)", 1)
        t = sub(t, 'Owner Ruling 2026-12-18 "Goal 20 design: Goal 18\'s configuration on 40 MOTSynth videos (first '
                   '900 frames each), Goal 18\'s three gates".',
                'Owner Ruling 2026-12-23 "Goal 21 design: Goal 20\'s configuration on 40 Caltech Pedestrians videos '
                '(first 900 frames each), the same three gates".', 1)
        t = re.sub(r"The (G-005\d) bar \(= the (G-005\d) bar\)\.",
                   lambda m: f"The {old_id} bar (= the {m.group(1)} and {m.group(2)} bar).", t, count=1)
        t = sub(t, "with the other two of G-0059..G-0061", "with the other two of G-0062..G-0064", 1)
        t = sub(t, "report D26 (Goal 20 direction 1)", "report D27 (Goal 21 direction 1)", 1)
        t = sub(t, "close D26 (Goal 20 direction 1) negative", "close D27 (Goal 21 direction 1) negative", 1)
        m = re.search(r"MOTSynth|motsynth|\bd26_|\bD26\b|20261218|Goal 20 ", t)
        if m:
            sys.exit(f"{new_id}: leftover {m.group(0)!r}: {t[max(0, m.start() - 80):m.end() + 40]!r}")
        Path(f"research/gates/{new_id}.toml").write_text(t)
        print(f"wrote research/gates/{new_id}.toml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
