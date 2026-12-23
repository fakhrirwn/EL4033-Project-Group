"""Automated benchmarking and stress-testing suite (Member 4)."""
import argparse
import csv
import inspect
import os
import sys
from pathlib import Path
import numpy as np

# Pastikan root repo masuk sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena.dataset import Config
from arena.evaluate import evaluate
from arena.interface import Registrator
import methods.identity as identity_mod


def _load_registrators_from_module(mod):
    """Ambil semua subclass Registrator dari sebuah modul."""
    found = []
    for _, obj in inspect.getmembers(mod, inspect.isclass):
        if issubclass(obj, Registrator) and obj is not Registrator:
            found.append(obj())
    return found

class WeightedDCPWrapper(Registrator):
    """Wrapper agar predictor.py (Anggota 3) kompatibel dengan arena.interface.Registrator."""
    name = "weighted_dcp"

    def __init__(self, refine: bool = False):
        dl_dir = ROOT / "methods" / "deep_learning"
        if str(dl_dir) not in sys.path:
            sys.path.insert(0, str(dl_dir))
        from predictor import Registrator as DLRegistrator

        weights_path = dl_dir / "trained_model.pth"
        self.reg = DLRegistrator(str(weights_path))
        self.refine = refine
        if refine:
            self.name = "weighted_dcp_icp"

    def register(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        R, t = self.reg.predict(source, target, refine=self.refine, normalize=True)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = t
        return T
    
def get_methods():
    """Daftar metode yang akan diadu."""
    from methods.classical.robust_gicp import RobustGICPRegistrator

    method_list = []
    method_list.extend(_load_registrators_from_module(identity_mod))
    method_list.append(RobustGICPRegistrator())
    method_list.append(WeightedDCPWrapper(refine=False))
    method_list.append(WeightedDCPWrapper(refine=True))
    return method_list


def build_scenarios():
    """Daftar skenario eksperimen: (nama_grup, nama_param, nilai_param, Config)."""
    scenarios = []

    # 1. Kondisi Utama (untuk Tabel 1 di laporan)
    scenarios.append(("main", "regime", "Clean", Config(
        sigma=0.005, outlier_ratio=0.0, dropout=0.0, crop=0.95, max_yaw_deg=15.0
    )))
    scenarios.append(("main", "regime", "Default", Config()))
    scenarios.append(("main", "regime", "Hard", Config(
        sigma=0.05, outlier_ratio=0.20, dropout=0.10, crop=0.55, max_yaw_deg=60.0
    )))

    # 2. Basin of Convergence (Sweep Rotasi Awal)
    for yaw in [10.0, 20.0, 30.0, 45.0, 60.0]:
        scenarios.append(("yaw_sweep", "max_yaw_deg", yaw, Config(max_yaw_deg=yaw)))

    # 3. Sensitivitas Noise (Gaussian range noise)
    for sig in [0.0, 0.02, 0.05, 0.10]:
        scenarios.append(("noise_sweep", "sigma", sig, Config(sigma=sig)))

    # 4. Sensitivitas Outlier
    for out in [0.0, 0.05, 0.15, 0.30]:
        scenarios.append(("outlier_sweep", "outlier_ratio", out, Config(outlier_ratio=out)))

    # 5. Sensitivitas Partial Overlap (crop level)
    for cr in [1.0, 0.85, 0.70, 0.55]:
        scenarios.append(("overlap_sweep", "crop", cr, Config(crop=cr)))

    # 6. Skalabilitas & Runtime (Jumlah Titik N)
    for n_pts in [512, 1024, 2048, 4096]:
        scenarios.append(("scalability", "n_points", n_pts, Config(n_points=n_pts)))

    return scenarios


def summarize_extended(rows):
    """Hitung mean, std, median, dan IQR (Q75 - Q25)."""
    out = {}
    for k in ["overlap", "rre_deg", "rte_m", "success", "time_s"]:
        v = np.array([r[k] for r in rows], dtype=float)
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        out[f"{k}_mean"] = float(v.mean())
        out[f"{k}_std"] = float(v.std())
        out[f"{k}_median"] = float(q50)
        out[f"{k}_iqr"] = float(q75 - q25)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_pairs", type=int, default=30, help="Jumlah seed/pair per skenario")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = get_methods()
    scenarios = build_scenarios()
    print(f"Running {len(methods)} method(s) x {len(scenarios)} scenarios x {args.n_pairs} pairs...")

    raw_rows = []
    summary_rows = []

    for m in methods:
        for group, param_name, param_val, cfg in scenarios:
            print(f"  [{m.name}] {group} | {param_name}={param_val} ...", end=" ", flush=True)
            rows = evaluate(m, cfg=cfg, n_pairs=args.n_pairs, split=args.split)
            stats = summarize_extended(rows)
            print(f"SR={stats['success_mean']*100:.1f}% | RRE={stats['rre_deg_median']:.2f} deg | t={stats['time_s_mean']*1000:.1f} ms")

            for r in rows:
                raw_rows.append({
                    "method": m.name,
                    "group": group,
                    "param_name": param_name,
                    "param_val": param_val,
                    **r,
                })

            summary_rows.append({
                "method": m.name,
                "group": group,
                "param_name": param_name,
                "param_val": param_val,
                "n_pairs": args.n_pairs,
                **stats,
            })

    # Simpan Raw CSV
    raw_path = out_dir / "benchmark_raw.csv"
    with open(raw_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    # Simpan Summary CSV
    sum_path = out_dir / "benchmark_summary.csv"
    with open(sum_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSelesai! File tersimpan di:\n  - {raw_path}\n  - {sum_path}")


if __name__ == "__main__":
    main()