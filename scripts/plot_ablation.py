"""Draw report/figures/fig_ablation.png from results/ablation_raw.csv (Member 5).

    python -m scripts.plot_ablation
"""
import csv
import pathlib
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
STYLE = {   # label, colour, marker, line
    "gicp_single": ("Robust-GICP, single start", "#8FBCE6", "^", "--"),
    "gicp_multi": ("Robust-GICP", "#1F5FA8", "o", "-"),
    "dcp_uniform": ("DCP, uniform weights", "#E8A87C", "D", "--"),
    "wdcp": ("Weighted DCP", "#C8501E", "s", "-"),
    "wdcp_icp": ("Weighted DCP + ICP", "#6A3D9A", "X", "-."),
    "wdcp_gicp": ("Weighted DCP + GICP", "#1F5FA8", "o", "--"),
    "wdcp_mask_icp": ("Weighted DCP + masked ICP", "#1B7F5C", "P", "-"),
}
PANELS = [("(a) Components", ["gicp_single", "gicp_multi", "dcp_uniform", "wdcp"]),
          ("(b) Refinement", ["wdcp", "wdcp_icp", "wdcp_gicp", "wdcp_mask_icp"])]
OVERLAP = {100: "bersih", 75: "overlap_75", 50: "overlap_50", 25: "overlap_25"}


def wilson(ok, z=1.96):
    """Success rate and its 95% Wilson interval, in percent."""
    n, p = len(ok), np.mean(ok)
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * p, 100 * (c - h), 100 * (c + h)


def main():
    ok = defaultdict(list)
    with open(ROOT / "results" / "ablation_raw.csv", newline="") as f:
        for r in csv.DictReader(f):
            ok[r["scenario"], r["method"]].append(float(r["rre_deg"]) < 5 and float(r["rte"]) < 0.1)
    for s in dict.fromkeys(k[0] for k in ok):
        print(f"{s:15s}", *(f"{m}={100 * np.mean(v):.1f}" for (t, m), v in ok.items() if t == s))

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0), sharey=True, layout="constrained")
    for ax, (title, keys) in zip(axes, PANELS):
        for j, k in enumerate(keys):
            y, lo, hi = np.array([wilson(ok[s, k]) for s in OVERLAP.values()]).T
            lab, col, mk, ls = STYLE[k]
            ax.errorbar(np.array(list(OVERLAP)) + (j - 1.5), y, [np.maximum(y - lo, 0), np.maximum(hi - y, 0)],
                        color=col, marker=mk, ls=ls, lw=1.3, ms=4, elinewidth=0.8, capsize=1.5, label=lab)
        ax.set(title=title, xlabel="Overlap (%)", xticks=list(OVERLAP))
        ax.invert_xaxis()
    axes[0].set(ylabel="Success rate (%)", ylim=(-4, 104))
    seen = {}
    for ax in axes:
        seen.update({l: h for h, l in zip(*ax.get_legend_handles_labels())})
    fig.legend(seen.values(), seen.keys(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.02),
               columnspacing=1.0, frameon=False)
    fig.savefig(ROOT / "report" / "figures" / "fig_ablation.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
