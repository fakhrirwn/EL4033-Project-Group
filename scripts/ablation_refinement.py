"""Ablation study on the nine frozen ModelNet40 test sets (Member 5).

    python -m scripts.ablation_refinement [--n-pairs 300] [--workers 2]

Saves one row per pair and method to results/ablation_raw.csv.
Every variant uses fixed settings; nothing is tuned on the test pairs.
"""
import argparse
import csv
import pathlib
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[1]
DL = ROOT / "methods" / "deep_learning"
sys.path[:0] = [str(ROOT), str(DL)]

from metrics import icp, rotation_error, translation_error   # noqa: E402  (methods/deep_learning)
from network import WeightedDCP                               # noqa: E402
from methods.classical import robust_gicp as rg               # noqa: E402

SCENARIOS = ["bersih", "noise_rendah", "noise_tinggi", "outlier_rendah", "outlier_tinggi",
             "overlap_75", "overlap_50", "overlap_25", "gabungan"]


class Bench:
    def __init__(self):
        self.net = WeightedDCP().eval()
        self.net.load_state_dict(torch.load(DL / "trained_model.pth", map_location="cpu", weights_only=True))
        self.multi, self.single = rg.Method(), rg.Method(multi_start=False)

    @torch.no_grad()
    def dcp(self, s, q, use_weights=True):
        o = self.net(torch.from_numpy(s)[None], torch.from_numpy(q)[None], use_weights)
        return o["R"][0].numpy(), o["t"][0].numpy(), o["conf"][0].sigmoid().numpy()

    def gicp_from(self, s, q, R, t):
        """Robust-GICP fine stage only, started from a given pose."""
        s, d_s = rg._adaptive_sor(s.astype(float))
        q, d_q = rg._adaptive_sor(q.astype(float))
        r = max(float(np.median(np.linalg.norm(q - q.mean(0), axis=1))), 1e-2)
        cs, _ = rg.estimate_plane_covariances(s, k=16, epsilon=1e-3)
        cq, _ = rg.estimate_plane_covariances(q, k=16, epsilon=1e-3)
        T0 = np.eye(4)
        T0[:3, :3], T0[:3, 3] = R, t
        T, _ = rg._robust_gicp_refine(s, q, cs, cq, cKDTree(q), max(0.5 * (d_s + d_q), 1e-3), r,
                                      T_init=rg.project_to_se3(T0))
        return T[:3, :3], T[:3, 3]

    def run(self, s, q):
        """Return {method: (R, t, milliseconds)} for one pair."""
        out = {}

        def add(name, f, base=0.0):
            t0 = time.perf_counter()
            r = f()
            out[name] = (r[0], r[1], base + 1000 * (time.perf_counter() - t0))
            return r

        def split(T):
            return T[:3, :3], T[:3, 3]

        add("icp", lambda: icp(s, q))
        add("gicp_single", lambda: split(self.single.register(s, q)))
        add("gicp_multi", lambda: split(self.multi.register(s, q)))
        add("dcp_uniform", lambda: self.dcp(s, q, False))
        R, t, w = add("wdcp", lambda: self.dcp(s, q))
        ms = out["wdcp"][2]
        add("wdcp_icp", lambda: icp(s, q, R, t, radii=(0.2, 0.1)), ms)
        add("wdcp_gicp", lambda: self.gicp_from(s, q, R, t), ms)
        m = w > 0.5                       # source points the network predicts to be in the overlap
        add("wdcp_mask_icp",
            lambda: icp(s[m], q, R, t, radii=(0.2, 0.1)) if m.sum() >= 20 else (R, t), ms)
        return out


def run_block(job):
    path, scenario, lo, hi = job
    torch.set_num_threads(1)
    d = np.load(f"{path}/{scenario}.npz")
    S, Q, Rg, tg = d["src"], d["tgt"], d["R"], d["t"]
    bench, rows = Bench(), []
    for i in range(lo, hi):
        angle = float(rotation_error(Rg[i], np.eye(3)))
        for name, (R, t, ms) in bench.run(S[i], Q[i]).items():
            rows.append(dict(scenario=scenario, pair=i, method=name, init_angle_deg=angle,
                             rre_deg=float(rotation_error(Rg[i], R)),
                             rte=float(translation_error(tg[i], t)), time_ms=ms))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--testset", default=str(DL / "testset"))
    p.add_argument("--n-pairs", type=int, default=300)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(a.testset, s, lo, min(lo + 50, a.n_pairs)) for s in SCENARIOS for lo in range(0, a.n_pairs, 50)]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for job, r in zip(jobs, ex.map(run_block, jobs)):
            rows += r
            print(job[1:], flush=True)
    out = ROOT / "results" / "ablation_raw.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", out)


if __name__ == "__main__":
    main()
