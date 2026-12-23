"""Write research/gates/G-0059..G-0061.toml from the committed texts of G-0053..G-0055 (as first committed)
with the D26 constants: MOTSynth videos of data_manifest/d26_motsynth_videos.txt, every-frame scoring through
data/motsynth/keyframes.json and the GT tree data/motsynth (sha256 lines of data_manifest/d26_motsynth_gt.sha256),
seed 20261218, results/d26_motsynth_{d10,lk}.csv, caches runs/dets_{rtdetr,light}/motsynth. Fails if any
substitution does not apply exactly as expected. Run from the repo root, once, before any D26 cache or run."""
import re
import subprocess
import sys
from pathlib import Path

NEW = {"G-0053": "G-0059", "G-0054": "G-0060", "G-0055": "G-0061"}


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
    vids = [v for v in Path("data_manifest/d26_motsynth_videos.txt").read_text().split("\n") if v]
    assert len(vids) == 40 and len(set(vids)) == 40 and all(re.fullmatch(r"ms\d{3}", v) for v in vids), vids
    gt_lines = [ln for ln in Path("data_manifest/d26_motsynth_gt.sha256").read_text().split("\n") if ln]
    kf = [ln.split("  ")[0] for ln in gt_lines if ln.endswith("  data/motsynth/keyframes.json")]
    assert len(gt_lines) == 41 and len(kf) == 1, gt_lines
    kf_sha = kf[0]
    pp_names = None
    for old_id, new_id in NEW.items():
        t = first_text(old_id)
        if pp_names is None:
            pp_names = re.search(r"data_manifest/d24_pp22_videos\.txt: (uid_vid_\d{5}(?:, uid_vid_\d{5}){39})\.", t).group(1)
        t = sub(t, f'id = "{old_id}"', f'id = "{new_id}"', 1)
        t = sub(t, 'title = "D24: ', 'title = "D26: ', 1)
        t = sub(t, "on 40 PersonPath22 videos (RT-DETR, key-frame HOTA)",
                "on 40 MOTSynth videos (RT-DETR, every-frame HOTA, first 900 frames)") if old_id != "G-0054" else \
            sub(t, "on 40 PersonPath22 videos (RT-DETR, key-frame evaluation)",
                "on 40 MOTSynth videos (RT-DETR, every-frame evaluation, first 900 frames)", 1)
        t = sub(t, "docs/superpowers/plans/2026-12-09-d24-personpath22.md",
                "docs/superpowers/plans/2026-12-18-d26-motsynth-replication.md", 1)
        t = sub(t, "research/designs/2026-12-09-d24-personpath22-replication.md",
                "research/designs/2026-12-18-d26-motsynth-replication.md", 1)
        t = sub(t, "no dev iteration (Goal 17 configuration: RT-DETR R50 threshold pinned on DanceTrack train1, "
                   "D10 config unchanged) -> PersonPath22, 40 videos (seeded sample, first use), one run",
                "no dev iteration (Goal 18 configuration: RT-DETR R50 at 0.6 as pinned on DanceTrack train1, "
                "D10 config unchanged) -> MOTSynth, 40 videos, first 900 frames each (seeded sample, first use), "
                "one run", 1)
        if old_id != "G-0055":
            t = sub(t, "results/d24_pp22_d10.csv", "results/d26_motsynth_d10.csv")
        t = sub(t, "results/d24_pp22_lk.csv", "results/d26_motsynth_lk.csv")
        t = sub(t, ", on PersonPath22", ", on MOTSynth")
        if old_id == "G-0055":
            t = sub(t, "RT-DETR expensive caches runs/dets_rtdetr/pp22 with", "RT-DETR expensive caches "
                       "runs/dets_rtdetr/motsynth with", 1)
        t = sub(t, "Scoring: TrackEval MOT17 (sdb.evaluate) on each video's annotated key frames only: tracker rows "
                   "kept on the frames of data/personpath22/keyframes.json (sha256 "
                   "bb3a1a9a070582c90d03b86039783a4b745edf0dec02866aedaa6c76ba535d68) and renumbered 1..K, against "
                   "the key-frame GT tree data/personpath22_kf (amodal boxes, classes 1/2/8/12, MOT17 distractor "
                   "preprocessing).",
                "Scoring: TrackEval MOT17 (sdb.evaluate) on every frame 1..900 of each video, through "
                "sdb.run_schedules --eval-frames data/motsynth/keyframes.json (frames 1..900 of every video; sha256 "
                f"{kf_sha}) --eval-gt data/motsynth (gt/gt.txt per video: MOTSynth pedestrians class 1 conf 1 and "
                "class 8 conf 0 rows, frames 1..900, boxes unclipped; seqinfo seqLength 900; MOT17 distractor "
                "preprocessing).", 1)
        t = sub(t, "eval_frames_sha256 bb3a1a9a070582c90d03b86039783a4b745edf0dec02866aedaa6c76ba535d68, ",
                f"eval_frames_sha256 {kf_sha}, eval_gt_sha256 equal to the 40 gt.txt lines of "
                "data_manifest/d26_motsynth_gt.sha256 (which has exactly those 40 lines and the keyframes.json line), "
                "a non-empty git_commit, ", 1)
        t = sub(t, "data_manifest/d24_pp22_rtdetr.sha256 (RT-DETR caches runs/dets_rtdetr/pp22)",
                "data_manifest/d26_motsynth_rtdetr.sha256 (RT-DETR caches runs/dets_rtdetr/motsynth)", 1)
        if old_id != "G-0055":
            t = sub(t, "data_manifest/d24_pp22_light.sha256 (light caches runs/dets_light/pp22)",
                    "data_manifest/d26_motsynth_light.sha256 (light caches runs/dets_light/motsynth)", 1)
        t = sub(t, "The sequences are the 40 PersonPath22 videos of data_manifest/d24_pp22_videos.txt: " + pp_names,
                "The sequences are the 40 MOTSynth videos of data_manifest/d26_motsynth_videos.txt: "
                + ", ".join(vids), 1)
        if old_id != "G-0054":
            t = sub(t, "default_rng(20261209)", "default_rng(20261218)", 1)
        t = sub(t, "in identity switches per video on key frames", "in identity switches per video over frames "
                   "1..900") if old_id == "G-0054" else t
        t = sub(t, 'Owner Ruling 2026-12-09 "Goal 18 design: Goal 17 configuration on 40 PersonPath22 videos, '
                   'Goal 17\'s three gates". The G-005',
                'Owner Ruling 2026-12-18 "Goal 20 design: Goal 18\'s configuration on 40 MOTSynth videos (first 900 '
                'frames each), Goal 18\'s three gates". The G-005', 1)
        bar = {"G-0053": "G-0050", "G-0054": "G-0051", "G-0055": "G-0052"}[old_id]
        t = sub(t, f"The {bar} bar.", f"The {old_id} bar (= the {bar} bar).", 1)
        t = sub(t, "with the other two of G-0053..G-0055", "with the other two of G-0059..G-0061", 1)
        t = sub(t, "report D24 (Goal 18 direction 1)", "report D26 (Goal 20 direction 1)", 1)
        t = sub(t, "close D24 (Goal 18 direction 1) negative", "close D26 (Goal 20 direction 1) negative", 1)
        m = re.search(r"PersonPath22|pp22|\bd24_|\bD24\b|20261209|key[ -]frame", t)
        if m:
            sys.exit(f"{new_id}: leftover {m.group(0)!r}: {t[max(0, m.start() - 80):m.end() + 40]!r}")
        Path(f"research/gates/{new_id}.toml").write_text(t)
        print(f"wrote research/gates/{new_id}.toml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
