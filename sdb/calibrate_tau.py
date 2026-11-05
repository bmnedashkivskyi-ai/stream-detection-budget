"""Calibrate the trigger threshold tau: the q-th percentile of tracker
confidences of reported tracks at frames >= 2 under phase-0 stride 16.
Prints tau (repr, full precision) last."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from sdb.track import run_sequence, stride_schedule


def recording(inner):
    """Wrap a schedule; collect track_confs of every FrameState it sees."""
    confs: list[float] = []

    def sch(st):
        confs.extend(st.track_confs)
        return inner(st)
    sch.confs = confs
    return sch


def resolve_embed_device(trigger_config, override):
    """Device the attempts use: from the config if given, else the override, else cuda."""
    if trigger_config is not None:
        from sdb.trigger import parse_trigger_config
        params, _ = parse_trigger_config(trigger_config, allow_null_tau=True)
        if "embed_device" not in params:
            raise ValueError("trigger config has no embed_device (not a D2/D3/D4 rule)")
        return params["embed_device"]
    return override or "cuda"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dets", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--tracker", choices=["lk", "kalman"], default="lk")
    ap.add_argument("--embed-device", choices=["cuda", "cpu"], default=None,
                    help="explicit override; only valid without --trigger-config (default cuda)")
    ap.add_argument("--trigger-config", type=Path,
                    help="take embed_device from this config (tau may be null)")
    ap.add_argument("--q", type=float, required=True, help="percentile, e.g. 20")
    a = ap.parse_args(argv)
    if a.trigger_config is not None and a.embed_device is not None:
        ap.error("--embed-device cannot be combined with --trigger-config")
    embed_device = resolve_embed_device(a.trigger_config, a.embed_device)
    import cv2
    cv2.setNumThreads(1)
    all_confs: list[float] = []
    emb = None
    app_lk = False
    if a.tracker == "lk" and a.trigger_config is not None:
        from sdb.trigger import D3_RULE, D4_RULE, parse_trigger_config_rule
        rule = parse_trigger_config_rule(a.trigger_config, allow_null_tau=True)[2]
        app_lk = rule in (D3_RULE, D4_RULE)  # tau statistic: phase-0 stride 16 either way
        if rule == "frac_low_conf_app_unc":
            ap.error("rule frac_low_conf_app_unc needs --tracker kalman")
    elif a.tracker == "kalman" and a.trigger_config is not None:
        from sdb.trigger import D2_RULE, parse_trigger_config_rule
        if parse_trigger_config_rule(a.trigger_config, allow_null_tau=True)[2] != D2_RULE:
            ap.error("--tracker kalman needs rule frac_low_conf_app_unc")
    if a.tracker == "kalman" or app_lk:
        from sdb.appearance import Embedder
        emb = Embedder(device=embed_device)
    for seq in a.seqs:
        files = sorted((a.data / seq / "img1").glob("*.jpg"))
        dets = dict(np.load(a.dets / f"{seq}.npz"))
        if int(dets["n_frames"]) != len(files):
            raise RuntimeError(f"{seq}: cached {dets['n_frames']} frames, found {len(files)}")
        sch = recording(stride_schedule(16, 0))  # fresh wrapper per sequence
        if emb is None:
            run_sequence(files, dets, sch)
        elif app_lk:  # D3: the signal supplies conf = app; tracking is unchanged
            from sdb.appearance import AppSignal
            run_sequence(files, dets, sch, signal=AppSignal(emb))
        else:  # the signal supplies conf = app * exp(-unc); tracking is unchanged
            from sdb.appearance import AppUncSignal
            from sdb.kalman import run_sequence_kf
            run_sequence_kf(files, dets, sch, signal=AppUncSignal(emb))
        all_confs.extend(sch.confs)
        print(f"{seq}: {len(sch.confs)} confidences", flush=True)
    print(f"n={len(all_confs)} q={a.q}")
    print(repr(float(np.percentile(all_confs, a.q))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
