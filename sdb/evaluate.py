"""Score MOT-format tracker output with the vendored TrackEval (HOTA, CLEAR, Identity).

Follows DanceTrack's own evaluation call: MotChallenge2DBox, GT folder of
sequence dirs, SKIP_SPLIT_FOL, tracker files at <trackers_folder>/<seq>.txt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# TrackEval 12c8791 uses aliases removed in numpy 1.24; restore them here
# instead of editing vendored code (third_party/TrackEval/VENDORED.md).
for _name, _type in (("float", float), ("int", int), ("bool", bool)):
    if _name not in np.__dict__:  # hasattr() would trip numpy's FutureWarning
        setattr(np, _name, _type)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "TrackEval"))
import trackeval  # noqa: E402


def evaluate(gt_folder: Path, trackers_folder: Path, seqs: dict[str, int]) -> dict:
    """Return {seq: {metric: value}} plus 'COMBINED_SEQ'. Values in percent."""
    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False,
                    TIME_PROGRESS=False, OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False,
                    PLOT_CURVES=False, DISPLAY_LESS_PROGRESS=True)
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update(GT_FOLDER=str(gt_folder), TRACKERS_FOLDER=str(trackers_folder),
                  OUTPUT_FOLDER=str(trackers_folder / "_eval"), SKIP_SPLIT_FOL=True,
                  TRACKERS_TO_EVAL=[""], TRACKER_SUB_FOLDER="", SEQ_INFO=dict(seqs),
                  BENCHMARK="MOT17", SPLIT_TO_EVAL="train", PRINT_CONFIG=False)
    evaluator = trackeval.Evaluator(eval_cfg)
    dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(),
               trackeval.metrics.Identity()]
    res, msg = evaluator.evaluate([dataset], metrics)
    status = msg["MotChallenge2DBox"][""]
    if status != "Success":
        raise RuntimeError(f"TrackEval failed: {status}")
    out = {}
    for seq, r in res["MotChallenge2DBox"][""].items():
        p = r["pedestrian"]
        out[seq] = {
            "HOTA": 100 * float(np.mean(p["HOTA"]["HOTA"])),
            "DetA": 100 * float(np.mean(p["HOTA"]["DetA"])),
            "AssA": 100 * float(np.mean(p["HOTA"]["AssA"])),
            "MOTA": 100 * float(p["CLEAR"]["MOTA"]),
            "IDF1": 100 * float(p["Identity"]["IDF1"]),
            "IDSW": int(p["CLEAR"]["IDSW"]),
        }
    return out
