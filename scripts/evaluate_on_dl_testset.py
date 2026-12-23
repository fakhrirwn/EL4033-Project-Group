"""Evaluate Member 2's selected best classical algorithm (Multi-Start Reciprocal
Robust-GICP on SE(3)) on the EXACT 9 frozen test sets (300 pairs each = 2,700 pairs)
used by Member 3's Deep Learning (WeightedDCP) evaluation.

Outputs:
- results/comparison_classical_vs_dl.csv
- report/figures/fig_classical_vs_dl_9scenarios.png / .pdf
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DL_DIR = Path(r"c:\Stuff\Study\Robotics\registrasi_point_cloud")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(DL_DIR) not in sys.path:
    sys.path.insert(0, str(DL_DIR))

import metrics as dl_metrics
from methods.classical.robust_gicp import Method as RobustGICP

SCENARIOS = [
    "bersih",
    "noise_rendah",
    "noise_tinggi",
    "outlier_rendah",
    "outlier_tinggi",
    "overlap_75",
    "overlap_50",
    "overlap_25",
    "gabungan",
]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    }
)


def run_classical_on_dl_testsets() -> list[dict]:
    reg = RobustGICP(multi_start=True, n_refine_top=2)
    rows = []
    print("=== Evaluating Robust-GICP (Classical) on ALL 9 Member 3 Test Sets (300 pairs each) ===")
    for sc in SCENARIOS:
        npz_path = DL_DIR / "testset" / f"{sc}.npz"
        data = np.load(npz_path)
        srcs, tgts, R_gt, t_gt = data["src"], data["tgt"], data["R"], data["t"]
        n = len(srcs)

        R_pred = np.empty((n, 3, 3), dtype=np.float64)
        t_pred = np.empty((n, 3), dtype=np.float64)

        t0 = time.perf_counter()
        for i in range(n):
            T = reg.register(srcs[i], tgts[i])
            R_pred[i] = T[:3, :3]
            t_pred[i] = T[:3, 3]
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n

        summary = dl_metrics.summarize(R_gt, t_gt, R_pred, t_pred)
        row = {
            "skenario": sc,
            "metode": "Robust-GICP (Klasik)",
            "rot_median_deg": float(summary["rot_median_deg"]),
            "rot_mean_deg": float(summary["rot_mean_deg"]),
            "trans_median": float(summary["trans_median"]),
            "trans_mean": float(summary["trans_mean"]),
            "berhasil_%": float(summary["berhasil_%"]),
            "waktu_ms": float(avg_ms),
        }
        rows.append(row)
        print(
            f"  {sc:15s} (n={n}) | SR={row['berhasil_%']:5.1f}% | "
            f"rot_med={row['rot_median_deg']:5.2f} deg | rot_mean={row['rot_mean_deg']:5.2f} deg | "
            f"trans_med={row['trans_median']:.4f} | {row['waktu_ms']:.1f} ms"
        )
    return rows


def merge_and_plot(classical_rows: list[dict]) -> None:
    dl_csv = DL_DIR / "evaluation_results.csv"
    with open(dl_csv, "r", encoding="utf-8") as f:
        dl_rows = list(csv.DictReader(f))

    # Merge ordered by scenario
    by_sc = {sc: [] for sc in SCENARIOS}
    for r in dl_rows:
        if r["skenario"] in by_sc:
            by_sc[r["skenario"]].append(r)
    for r in classical_rows:
        by_sc[r["skenario"]].append(r)

    merged = []
    for sc in SCENARIOS:
        merged.extend(by_sc[sc])

    fieldnames = [
        "skenario", "metode", "rot_median_deg", "rot_mean_deg",
        "trans_median", "trans_mean", "berhasil_%", "waktu_ms",
    ]
    out_csv = ROOT / "results" / "comparison_classical_vs_dl.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(merged)
    print(f"[OK] Saved merged CSV to {out_csv}")

    # Plot head-to-head comparison across all 9 scenarios (labels harmonized with 04b Table I)
    methods_plot = [
        ("ICP", "ICP", "#4c78a8"),
        ("Robust-GICP (Klasik)", "Robust-GICP", "#2ca02c"),
        ("DCP tanpa bobot", "DCP-U", "#f58518"),
        ("DCP + bobot", "DCP-W", "#e45756"),
        ("DCP + bobot + ICP", "DCP-W + ICP", "#72b7b2"),
    ]
    sc_labels = [
        "Clean", "Noise 0.01", "Noise 0.03",
        "Outliers 5%", "Outliers 20%",
        "Overlap 75%", "Overlap 50%", "Overlap 25%", "Combined",
    ]

    lookup = {(r["skenario"], r["metode"]): r for r in merged}
    x = np.arange(len(SCENARIOS))
    w_bar = 0.16

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)

    # Top panel: Median Rotation Error (deg)
    ax = axes[0]
    for k, (m_key, m_lbl, col) in enumerate(methods_plot):
        vals = [float(lookup[(sc, m_key)]["rot_median_deg"]) for sc in SCENARIOS]
        ax.bar(x + (k - 2) * w_bar, vals, width=w_bar, color=col, label=m_lbl)
    ax.set_ylabel("Median Rotation Error [deg]")
    ax.set_title("Classical (Robust-GICP) vs. Deep Learning (DCP-W) across 9 Scenarios (n=300/scenario)")

    # Bottom panel: Success Rate (%)
    ax = axes[1]
    for k, (m_key, m_lbl, col) in enumerate(methods_plot):
        vals = [float(lookup[(sc, m_key)]["berhasil_%"]) for sc in SCENARIOS]
        ax.bar(x + (k - 2) * w_bar, vals, width=w_bar, color=col, label=m_lbl)
    ax.set_ylabel("Registration Success Rate [%]")
    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(sc_labels, rotation=20, ha="right")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04), frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    fig_dir = ROOT / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig_classical_vs_dl_9scenarios.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "fig_classical_vs_dl_9scenarios.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {fig_dir / 'fig_classical_vs_dl_9scenarios.png'} and .pdf")


def main() -> None:
    classical_rows = run_classical_on_dl_testsets()
    merge_and_plot(classical_rows)


if __name__ == "__main__":
    main()
