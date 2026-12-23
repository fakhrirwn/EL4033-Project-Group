"""Confidence-masked ICP on the simulated LiDAR pairs used by run_benchmark.py.

    python -m scripts.lidar_masked_refinement [--n-pairs 30]   -> results/lidar_masked.csv
"""
import argparse
import csv
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "methods" / "deep_learning")]
from arena.dataset import Config, make_pair           # noqa: E402
from arena.metrics import rre_deg, rte_m               # noqa: E402
from metrics import icp                               # noqa: E402
from predictor import Registrator                     # noqa: E402

SETTINGS = {
    "Clean": Config(sigma=0.005, outlier_ratio=0.0, dropout=0.0, crop=0.95, max_yaw_deg=15.0),
    "Default": Config(),
    "Hard": Config(sigma=0.05, outlier_ratio=0.20, dropout=0.10, crop=0.55, max_yaw_deg=60.0),
    "Crop 1.0": Config(crop=1.0),
}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-pairs", type=int, default=30)
    a = p.parse_args()
    reg, rows = Registrator(str(ROOT / "methods" / "deep_learning" / "trained_model.pth"), device="cpu"), []
    for name, cfg in SETTINGS.items():
        for i in range(a.n_pairs):
            pair = make_pair(i, "test", cfg)
            src = pair.source.astype(np.float32)
            c = src.mean(0)
            s = float(np.linalg.norm(src - c, axis=1).max())
            x, y = reg._prepare(pair.source, c, s), reg._prepare(pair.target, c, s)
            o = reg.model(x, y)
            m = (o["conf"][0].sigmoid() > 0.5).numpy()
            R0, t0 = o["R"][0].numpy(), o["t"][0].numpy()
            x, y = x[0].numpy(), y[0].numpy()
            runs = {"wdcp": (R0, t0), "wdcp_icp": icp(x, y, R0, t0, radii=(0.2, 0.1)),
                    "wdcp_mask_icp": icp(x[m], y, R0, t0, radii=(0.2, 0.1)) if m.sum() >= 20 else (R0, t0)}
            for k, (R, t) in runs.items():
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, s * t + c - R @ c
                e, d = rre_deg(T, pair.T_gt), rte_m(T, pair.T_gt)
                rows.append(dict(setting=name, pair=i, method=k, overlap=pair.overlap, kept=float(m.mean()),
                                 rre_deg=e, rte_m=d, success=int(e < 5 and d < 0.5)))
        for k in ["wdcp", "wdcp_icp", "wdcp_mask_icp"]:
            r = [z for z in rows if z["setting"] == name and z["method"] == k]
            print(name, k, "SR %.1f" % (100 * np.mean([z["success"] for z in r])),
                  "RRE %.2f RTE %.2f kept %.2f" % tuple(np.median([z[q] for z in r]) for q in ["rre_deg", "rte_m", "kept"]), flush=True)
    with open(ROOT / "results" / "lidar_masked.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
