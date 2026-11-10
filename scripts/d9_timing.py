"""D9 compute report (OC-087): mean ms per frame, frame 1 excluded, from the detection caches'
ms_per_frame (batch 1, RTX 4070 Ti). Usage: python scripts/d9_timing.py"""
import glob

import numpy as np

for split in ("train1", "val"):
    for name, d in (("light MobileNetV3-Large-FPN", f"runs/dets_light/{split}"),
                    ("R50-FPN v2", f"runs/dets/{split}")):
        ms = [x for f in sorted(glob.glob(d + "/*.npz")) for x in np.load(f)["ms_per_frame"][1:]]
        print(f"{split} {name}: {len(ms)} frames, mean {np.mean(ms):.2f} ms per frame")
