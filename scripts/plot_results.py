"""Generate IEEE-ready figures and LaTeX summary table from benchmark_summary.csv."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "benchmark_summary.csv"
FIG_DIR = ROOT / "report" / "figures"
TAB_DIR = ROOT / "report" / "tables"

DISPLAY_NAMES = {
    "identity": "Identity",
    "robust_gicp": "Robust-GICP",
    "weighted_dcp": "Weighted-DCP",
    "weighted_dcp_icp": "Weighted-DCP+ICP",
}

METHOD_ORDER = {
    "identity": 0,
    "robust_gicp": 1,
    "weighted_dcp": 2,
    "weighted_dcp_icp": 3,
}

REGIME_ORDER = {
    "Clean": 0,
    "Default": 1,
    "Hard": 2,
}

# Styling agar rapi di format IEEE 2-kolom
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 1.6,
    "lines.markersize": 5,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def load_summary():
    with open(CSV_PATH, "r") as f:
        return list(csv.DictReader(f))


def group_by_method(rows, group_name):
    data = defaultdict(list)
    for r in rows:
        if r["group"] == group_name:
            data[r["method"]].append(r)
    return dict(sorted(data.items(), key=lambda kv: METHOD_ORDER.get(kv[0], 99)))


def save_fig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_yaw_sweep(rows):
    data = group_by_method(rows, "yaw_sweep")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))

    for m, m_rows in data.items():
        m_rows.sort(key=lambda r: float(r["param_val"]))
        x = [float(r["param_val"]) for r in m_rows]
        sr = [float(r["success_mean"]) * 100 for r in m_rows]
        rre = [float(r["rre_deg_median"]) for r in m_rows]
        rre_iqr = [float(r["rre_deg_iqr"]) / 2 for r in m_rows]
        label = DISPLAY_NAMES.get(m, m)

        axes[0].plot(x, sr, marker="o", label=label)
        axes[1].errorbar(x, rre, yerr=rre_iqr, marker="s", capsize=3, label=label)

    axes[0].set_xlabel("Max Initial Yaw [deg]")
    axes[0].set_ylabel("Success Rate [%]")
    axes[0].set_ylim(-5, 105)
    axes[0].set_title("(a) Basin of Convergence")

    axes[1].set_xlabel("Max Initial Yaw [deg]")
    axes[1].set_ylabel("Median RRE [deg] ($\\pm$IQR/2)")
    axes[1].set_title("(b) Rotation Error vs. Initial Yaw")

    axes[0].legend(loc="best")
    fig.tight_layout()
    save_fig(fig, "fig_yaw_sweep")


def plot_stress_sweeps(rows):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.4))
    configs = [
        ("noise_sweep", "Range Noise $\\sigma$ [m]", "(a) Noise Sensitivity"),
        ("outlier_sweep", "Outlier Ratio", "(b) Outlier Sensitivity"),
        ("overlap_sweep", "Crop Level (Overlap)", "(c) Partial Overlap"),
    ]

    for ax, (gname, xlabel, title) in zip(axes, configs):
        data = group_by_method(rows, gname)
        for m, m_rows in data.items():
            m_rows.sort(key=lambda r: float(r["param_val"]))
            x = [float(r["param_val"]) for r in m_rows]
            sr = [float(r["success_mean"]) * 100 for r in m_rows]
            label = DISPLAY_NAMES.get(m, m)
            ax.plot(x, sr, marker="o", label=label)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.set_ylim(-5, 105)

    axes[0].set_ylabel("Success Rate [%]")
    axes[0].legend(loc="best")
    fig.tight_layout()
    save_fig(fig, "fig_stress_sweeps")


def plot_scalability(rows):
    data = group_by_method(rows, "scalability")
    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    for m, m_rows in data.items():
        m_rows.sort(key=lambda r: float(r["param_val"]))
        x = [int(float(r["param_val"])) for r in m_rows]
        t_ms = [float(r["time_s_mean"]) * 1000 for r in m_rows]
        t_std = [float(r["time_s_std"]) * 1000 for r in m_rows]
        label = DISPLAY_NAMES.get(m, m)
        ax.errorbar(x, t_ms, yerr=t_std, marker="o", capsize=3, label=label)

    ax.set_xlabel("Number of Points $N$")
    ax.set_ylabel("Runtime [ms] (mean $\\pm$ std)")
    ax.set_title("Computational Scalability")
    ax.legend(loc="best")
    fig.tight_layout()
    save_fig(fig, "fig_scalability")


def generate_latex_table(rows):
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    main_rows = [r for r in rows if r["group"] == "main"]
    main_rows.sort(
        key=lambda r: (
            REGIME_ORDER.get(r["param_val"], 99),
            METHOD_ORDER.get(r["method"], 99),
        )
    )

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Quantitative Benchmark across Operating Regimes (Mean $\pm$ Std).}",
        r"\label{tab:main_benchmark}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Regime & Method & RRE [$^\circ$] $\downarrow$ & RTE [m] $\downarrow$ & SR [\%] $\uparrow$ & Time [ms] $\downarrow$ \\",
        r"\midrule",
    ]

    prev_regime = None
    for r in main_rows:
        regime = r["param_val"]
        if prev_regime is not None and regime != prev_regime:
            lines.append(r"\midrule")
        regime_col = regime if regime != prev_regime else ""
        prev_regime = regime

        m_label = DISPLAY_NAMES.get(r["method"], r["method"].replace("_", r"\_"))
        rre = f"{float(r['rre_deg_mean']):.2f} $\\pm$ {float(r['rre_deg_std']):.2f}"
        rte = f"{float(r['rte_m_mean']):.2f} $\\pm$ {float(r['rte_m_std']):.2f}"
        sr = f"{float(r['success_mean'])*100:.1f}"
        tm = f"{float(r['time_s_mean'])*1000:.1f}"
        lines.append(f"{regime_col} & {m_label} & {rre} & {rte} & {sr} & {tm} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])

    tab_path = TAB_DIR / "main_benchmark.tex"
    tab_path.write_text("\n".join(lines))
    print(f"Tabel LaTeX tersimpan di: {tab_path}")


def main():
    rows = load_summary()
    plot_yaw_sweep(rows)
    plot_stress_sweeps(rows)
    plot_scalability(rows)
    generate_latex_table(rows)
    print(f"Semua grafik tersimpan di: {FIG_DIR}")


if __name__ == "__main__":
    main()