"""Verify the 2 x 2 x 2 physical transfer traces, including runs stopped at Kit shutdown."""
import argparse
import json
from pathlib import Path

import numpy as np

from openvitac_transfer import EXEC, MODES, PREFIX, REPLANS, result_metrics


def verify(folder):
    records = []
    frames = 2 * EXEC * REPLANS
    for layout in (0, 1):
        for seed in (0, 1):
            starts = []
            for mode in MODES:
                path = folder/f"layout{layout}_scene{seed}_{mode}"
                rec = json.loads((path/"result.json").read_text())
                if (rec["mode"] != mode or rec["scene_seed"] != seed or
                        rec["swapped"] != bool(layout) or rec["prefix_ticks"] != PREFIX or
                        rec["learned_ticks"] != frames or rec["weight"] != ("heavy","light")[seed] or
                        np.sign(rec["goal"][1]) != (1 if layout != seed else -1)):
                    raise ValueError("unexpected trial identity")
                with np.load(path/"trace.npz", allow_pickle=False) as z:
                    for key, shape in dict(object_xyz=(frames+1,3), ee=(frames+1,3),
                            commands=(frames,8), measured=(frames+1,8), predictions=(REPLANS,16,8),
                            state=(REPLANS,9,8), rgb=(REPLANS,4,2,256,256,3),
                            touch=(REPLANS,32,2,28,16)).items():
                        x = z[key]
                        if x.shape != shape or not np.isfinite(x).all():
                            raise ValueError(f"invalid {key} in {path}")
                    for key, v in result_metrics(z["object_xyz"], z["ee"], np.asarray(rec["goal"])).items():
                        np.testing.assert_allclose(rec[key], v, atol=1e-6)
                    block = z["predictions"][:, :EXEC].reshape(-1,8)
                    block[:,7] = np.clip(.04*block[:,7], 0, .039)
                    np.testing.assert_allclose(z["commands"], np.repeat(block,2,axis=0), atol=1e-7)
                    np.testing.assert_allclose(z["state"][:,-1], z["measured"][:-1:2*EXEC])
                    starts.append(z["measured"][0])
                records.append(rec)
            np.testing.assert_allclose(*starts, atol=1e-5)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--recover", action="store_true", help="write missing summary only")
    args = parser.parse_args()
    results = verify(args.folder)
    summary = args.folder/"summary.json"
    if summary.exists():
        if sorted(json.loads(summary.read_text()), key=str) != sorted(results, key=str):
            raise ValueError("summary differs from individual trials")
    elif args.recover:
        with summary.open("x") as f:
            json.dump(results, f, indent=2, allow_nan=False)
    print(len(results), "trials verified")
    for mode in MODES:
        print(mode, "signed object movement (mm)",
              [round(r["signed_object_y_mm"], 3) for r in results if r["mode"]==mode])
