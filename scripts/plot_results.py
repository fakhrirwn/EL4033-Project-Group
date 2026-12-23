"""Generate IEEE-ready figures and LaTeX summary table from benchmark_summary.csv."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "benchmark_summary.csv"
RAW_CSV_PATH = ROOT / "results" / "benchmark_raw.csv"
FIG_DIR = ROOT / "report" / "figures"
TAB_DIR = ROOT / "report" / "tables"

DISPLAY_NAMES = {
    "identity": "Identity",
    "robust_gicp": "Robust-GICP",
    "weighted_dcp": "Weighted DCP",
    "weighted_dcp_icp": "Weighted DCP + ICP",
}

METHOD_STYLES = {
    "identity": dict(color="#1f77b4", marker="v", linestyle=":", linewidth=1.4, zorder=2),
    "robust_gicp": dict(color="#ff7f0e", marker="o", linestyle="-", linewidth=1.8, zorder=5),
    "weighted_dcp": dict(color="#2ca02c", marker="s", linestyle="--", linewidth=1.5, zorder=3),
    "weighted_dcp_icp": dict(color="#d62728", marker="D", linestyle="-.", linewidth=1.5, zorder=4),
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


def load_raw_quartiles():
    """Compute exact (Q25, Q50, Q75) of RRE from benchmark_raw.csv so whiskers stay non-negative."""
    buckets = defaultdict(list)
    with open(RAW_CSV_PATH, "r") as f:
        for r in csv.DictReader(f):
            key = (r["group"], r["param_val"], r["method"])
            buckets[key].append(float(r["rre_deg"]))
    out = {}
    for k, vals in buckets.items():
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        out[k] = (float(q25), float(q50), float(q75))
    return out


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


def plot_yaw_sweep(rows, raw_q):
    data = group_by_method(rows, "yaw_sweep")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35))
    offsets = {"identity": -0.6, "robust_gicp": -0.2, "weighted_dcp": 0.2, "weighted_dcp_icp": 0.6}

    for m, m_rows in data.items():
        m_rows.sort(key=lambda r: float(r["param_val"]))
        x = np.array([float(r["param_val"]) for r in m_rows])
        sr = [float(r["success_mean"]) * 100 for r in m_rows]
        meds, lo_err, hi_err = [], [], []
        for r in m_rows:
            q25, q50, q75 = raw_q[("yaw_sweep", r["param_val"], m)]
            meds.append(q50)
            lo_err.append(max(q50 - q25, 0.0))
            hi_err.append(max(q75 - q50, 0.0))
        label = DISPLAY_NAMES.get(m, m)
        st = METHOD_STYLES.get(m, {})

        axes[0].plot(x, sr, label=label, **st)
        axes[1].errorbar(
            x + offsets.get(m, 0.0), meds, yerr=[lo_err, hi_err],
            capsize=2.5, label=label, **st
        )

    axes[0].set_xlabel("Max Initial Yaw [deg]")
    axes[0].set_ylabel("Success Rate [%]")
    axes[0].set_ylim(-3, 55)
    axes[0].set_title("(a) Basin of Convergence")

    axes[1].set_xlabel("Max Initial Yaw [deg]")
    axes[1].set_ylabel("Median RRE [deg] (Q25–Q75)")
    axes[1].set_ylim(bottom=0)
    axes[1].set_title("(b) Rotation Error vs. Initial Yaw")

    axes[0].legend(loc="upper right", fontsize=7.5, frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig_yaw_sweep")


def plot_stress_sweeps(rows):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.15))
    configs = [
        ("noise_sweep", "Range Noise $\\sigma$ [m]", "(a) Noise Sensitivity"),
        ("outlier_sweep", "Outlier Ratio", "(b) Outlier Sensitivity"),
        ("overlap_sweep", "Crop Retention Level", "(c) Scan Cropping"),
    ]

    for ax, (gname, xlabel, title) in zip(axes, configs):
        data = group_by_method(rows, gname)
        for m, m_rows in data.items():
            m_rows.sort(key=lambda r: float(r["param_val"]))
            x = [float(r["param_val"]) for r in m_rows]
            sr = [float(r["success_mean"]) * 100 for r in m_rows]
            label = DISPLAY_NAMES.get(m, m)
            st = METHOD_STYLES.get(m, {})
            ax.plot(x, sr, label=label, **st)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.set_ylim(-3, 55)

    axes[0].set_ylabel("Success Rate [%]")
    axes[1].legend(loc="upper right", fontsize=7.0, frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig_stress_sweeps")


def plot_scalability(rows):
    data = group_by_method(rows, "scalability")
    fig, ax = plt.subplots(figsize=(3.45, 2.25))

    for m, m_rows in data.items():
        m_rows.sort(key=lambda r: float(r["param_val"]))
        x = [int(float(r["param_val"])) for r in m_rows]
        t_ms = [float(r["time_s_mean"]) * 1000 for r in m_rows]
        t_std = [float(r["time_s_std"]) * 1000 for r in m_rows]
        label = DISPLAY_NAMES.get(m, m)
        st = METHOD_STYLES.get(m, {})
        ax.errorbar(x, t_ms, yerr=t_std, capsize=2.5, label=label, **st)

    ax.set_xlabel("Number of Points $N$")
    ax.set_ylabel("Runtime [ms] (mean $\\pm$ std)")
    ax.set_ylim(-30, 1220)
    ax.set_title("Computational Scalability")
    ax.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.92)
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
        r"\caption{Simulated LiDAR Benchmark Across Operating Regimes ($N_{\text{pairs}}=30$, $N=2048$, Mean $\pm$ Std; SR: $\mathrm{RRE}<5^\circ$, $\mathrm{RTE}<0.5$\,m).}",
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
    raw_q = load_raw_quartiles()
    plot_yaw_sweep(rows, raw_q)
    plot_stress_sweeps(rows)
    plot_scalability(rows)
    generate_latex_table(rows)
    print(f"Semua grafik tersimpan di: {FIG_DIR}")


if __name__ == "__main__":
    main()