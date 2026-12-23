"""Generate two IEEE-ready visual figures for Member 2 (Classical Approach):
1. report/figures/fig_classical_pipeline.png  — Block schematic of Multi-Start Reciprocal Robust-GICP
2. report/figures/fig_classical_mechanics.png — 3-panel mathematical mechanics:
     (a) M-estimator influence functions (L2 vs. Cauchy vs. Tukey biweight)
     (b) Real per-iteration se(3) convergence trajectory on ModelNet40 Clean pairs
     (c) Real 3D alignment visual: 20% Outliers (exact snap) vs. 75% Overlap (tangential slip)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DL_DIR = Path(r"c:\Stuff\Study\Robotics\registrasi_point_cloud")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(DL_DIR) not in sys.path:
    sys.path.insert(0, str(DL_DIR))

import metrics as dl_metrics
from methods.classical._utils import kabsch_svd, project_to_se3
from methods.classical.robust_gicp import Method as RobustGICP

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "lines.linewidth": 1.7,
        "figure.dpi": 300,
    }
)


def plot_pipeline_diagram(out_path: Path) -> None:
    """Draw a clean horizontal IEEE block diagram of Robust-GICP (mirrors 03b architecture figure)."""
    fig, ax = plt.subplots(figsize=(7.2, 2.05))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 2.75)
    ax.axis("off")

    boxes = [
        (0.15, 0.72, 1.35, 1.35, "#eef4fb", "#3b6ea5",
         "Input Scans", r"$\mathcal{P}\in\mathbb{R}^{N\times 3}$" + "\n" + r"$\mathcal{Q}\in\mathbb{R}^{M\times 3}$" + "\n(unaligned)"),
        (1.90, 0.72, 1.65, 1.35, "#edf7ed", "#2e7d32",
         "1. Adaptive SOR", r"$k=8$ KD-Tree" + "\n" + r"$d_0=\mathrm{med}(\bar{d}_k)$" + "\n" + r"reject $>2.2\,\mathrm{MAD}$"),
        (3.95, 0.72, 2.05, 1.35, "#fff4e5", "#d97706",
         "2. Coarse Screening", r"11 $SO(3)$ seeds" + "\n" + r"($t_0\!=\!\Delta\mu$ & $t_0\!=\!0$)" + "\n" + r"6 Kabsch $\to$ top-2"),
        (6.40, 0.72, 2.40, 1.35, "#f3e8ff", "#6b21a8",
         r"3. Fine $\mathfrak{se}(3)$ GICP", r"16-NN PCA $C_i$ ($\epsilon\!=\!10^{-3}$)" + "\n" + "Reciprocal NN + Gate\n" + r"Cauchy $\to$ Tukey LM"),
        (9.20, 0.72, 1.25, 1.35, "#fdecec", "#b91c1c",
         "Output Pose", r"$\hat{T}=(\hat{R},\hat{t})$" + "\n" + r"$\in SE(3)$" + "\nmax Eq. (1)"),
    ]

    for x, y, w, h, fc, ec, title, body in boxes:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.35,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                fontsize=8.3, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center",
                fontsize=7.3, color="#222222", linespacing=1.3)

    # Arrows between main blocks
    arrow_xs = [(1.56, 1.84), (3.61, 3.89), (6.06, 6.34), (8.86, 9.14)]
    for x0, x1 in arrow_xs:
        ax.annotate(
            "", xy=(x1, 1.40), xytext=(x0, 1.40),
            arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.35, mutation_scale=11),
        )

    # Bottom scale-invariance & feedback annotations
    ax.annotate(
        "", xy=(7.60, 0.64), xytext=(2.72, 0.64),
        arrowprops=dict(arrowstyle="-|>", color="#2e7d32", lw=1.0, ls="--",
                        connectionstyle="arc3,rad=0.12", mutation_scale=9),
    )
    ax.text(5.16, 0.14, r"Intrinsic scale $(d_0, s_r)$ sets all distance gates & consensus $\tau$ (scale-invariant)",
            ha="center", va="bottom", fontsize=7.2, color="#2e7d32", style="italic")

    ax.text(5.3, 2.52, "Scale-Adaptive Multi-Start Reciprocal Robust-GICP Pipeline",
            ha="center", va="top", fontsize=9.5, fontweight="bold", color="#111111")

    fig.tight_layout(pad=0.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def _run_l2_icp_history(src: np.ndarray, tgt: np.ndarray, T_init: np.ndarray, n_iters: int = 28):
    tree = cKDTree(tgt)
    T = T_init.copy()
    hist = []
    for _ in range(n_iters):
        p = src @ T[:3, :3].T + T[:3, 3]
        _, idx = tree.query(p, k=1)
        dT = kabsch_svd(p, tgt[idx])
        T = dT @ T
        hist.append(project_to_se3(T))
    return hist


def plot_mechanics_figure(out_path: Path) -> None:
    """3-panel mathematical mechanics figure from real ModelNet40 test data."""
    fig = plt.figure(figsize=(7.6, 2.65))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.15, 0.95, 0.95], wspace=0.48)

    # ------------------------------------------------------------------
    # Panel (a): M-Estimator Influence Functions psi(r)
    # ------------------------------------------------------------------
    ax0 = fig.add_subplot(gs[0, 0])
    r = np.linspace(0.0, 3.5, 300)
    c_c = 1.0
    c_t = 2.0
    psi_l2 = r
    psi_cauchy = r / (1.0 + (r / c_c) ** 2)
    psi_tukey = np.where(r < c_t, r * (1.0 - (r / c_t) ** 2) ** 2, 0.0)

    ax0.plot(r, psi_l2, "--", color="#4c78a8", label=r"$L_2$ ICP (unbounded)")
    ax0.plot(r, psi_cauchy, "-", color="#d97706", label=r"Cauchy ($k\leq 14$)")
    ax0.plot(r, psi_tukey, "-", color="#2ca02c", label=r"Tukey ($k>14$)")
    ax0.set_xlim(0, 3.5)
    ax0.set_ylim(0, 2.6)
    ax0.set_xlabel(r"Normalized residual $r / c$")
    ax0.set_ylabel(r"Influence $\psi(r)$")
    ax0.set_title("(a) M-Estimator Influence")
    ax0.grid(True, alpha=0.3, linestyle="--")
    ax0.legend(loc="upper left", fontsize=6.2, frameon=True)

    # ------------------------------------------------------------------
    # Panel (b): Real per-iteration se(3) convergence on Clean test pairs
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 1])
    d_clean = np.load(DL_DIR / "testset" / "bersih.npz")
    reg = RobustGICP(multi_start=True, n_refine_top=2)
    gicp_curves, icp_curves = [], []
    max_k = 28
    for i in range(15):
        src_i = d_clean["src"][i].astype(np.float64)
        tgt_i = d_clean["tgt"][i].astype(np.float64)
        R_gt = d_clean["R"][i].astype(np.float64)
        reg.register(src_i, tgt_i)
        hist = reg.last_history
        errs = [float(dl_metrics.rotation_error(R_gt, h["T"][:3, :3])) for h in hist]
        # Pad converged curves to max_k with final value
        if len(errs) < max_k:
            errs = errs + [errs[-1]] * (max_k - len(errs))
        gicp_curves.append(errs[:max_k])

        # Compare unweighted L2 ICP from centroid init on same pair
        T0 = np.eye(4)
        T0[:3, 3] = tgt_i.mean(0) - src_i.mean(0)
        icp_h = _run_l2_icp_history(src_i, tgt_i, T0, n_iters=max_k)
        icp_curves.append([float(dl_metrics.rotation_error(R_gt, T[:3, :3])) for T in icp_h])

    ks = np.arange(1, max_k + 1)
    med_g = np.median(gicp_curves, axis=0)
    med_i = np.median(icp_curves, axis=0)
    ax1.semilogy(ks, np.maximum(med_i, 1e-3), "--", color="#4c78a8", marker="o", markevery=4, ms=3.5, label=r"$L_2$ ICP")
    ax1.semilogy(ks, np.maximum(med_g, 1e-3), "-", color="#2ca02c", marker="^", markevery=4, ms=3.8, label=r"Robust-GICP ($\mathfrak{se}(3)$)")
    ax1.axvline(14.5, color="#888888", linestyle=":", lw=1.0)
    ax1.text(15.4, 12.0, "Tukey\nphase", fontsize=6.5, color="#555555", va="top")
    ax1.set_xlabel(r"Stage-2 iteration $k$")
    ax1.set_ylabel(r"Median $e_R$ [deg] (log)")
    ax1.set_title("(b) Local Convergence")
    ax1.grid(True, alpha=0.3, linestyle="--")
    ax1.legend(loc="lower left", fontsize=6.2, frameon=True)

    # ------------------------------------------------------------------
    # Panel (c1) & (c2): Real 3D Qualitative — Outliers 20% vs Overlap 75%
    # ------------------------------------------------------------------
    d_out = np.load(DL_DIR / "testset" / "outlier_tinggi.npz")
    # Pick a clean representative pair with sharp geometry (low error on outlier_tinggi)
    best_oi = 0
    best_o_T = np.eye(4)
    for i in range(15):
        T_o = reg.register(d_out["src"][i], d_out["tgt"][i])
        er = float(dl_metrics.rotation_error(d_out["R"][i], T_o[:3, :3]))
        et = float(dl_metrics.translation_error(d_out["t"][i], T_o[:3, 3]))
        if er < 0.25 and et < 0.005:
            best_oi, best_o_T = i, T_o
            break

    ax2 = fig.add_subplot(gs[0, 2], projection="3d")
    s_o = d_out["src"][best_oi] @ best_o_T[:3, :3].T + best_o_T[:3, 3]
    t_o = d_out["tgt"][best_oi]
    er_o = float(dl_metrics.rotation_error(d_out["R"][best_oi], best_o_T[:3, :3]))
    et_o = float(dl_metrics.translation_error(d_out["t"][best_oi], best_o_T[:3, 3]))
    ax2.scatter(t_o[:, 0], t_o[:, 1], t_o[:, 2], c="#1f77b4", s=2.2, alpha=0.45)
    ax2.scatter(s_o[:, 0], s_o[:, 1], s_o[:, 2], c="#2ca02c", s=2.5, alpha=0.65)
    ax2.set_title(f"(c) Outliers 20%\n$e_R$={er_o:.2f}°, $e_t$={et_o:.4f}", fontsize=8.0, pad=1)
    ax2.view_init(elev=22, azim=-50)
    ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_zticks([])
    lim = 1.15
    ax2.set_xlim(-lim, lim); ax2.set_ylim(-lim, lim); ax2.set_zlim(-lim, lim)

    # Pick a representative tangential-slip pair from overlap_75 (low e_R < 2 deg, e_t in [0.14, 0.25])
    d_ov = np.load(DL_DIR / "testset" / "overlap_75.npz")
    best_vi = 0
    best_v_T = np.eye(4)
    for i in range(30):
        T_v = reg.register(d_ov["src"][i], d_ov["tgt"][i])
        er = float(dl_metrics.rotation_error(d_ov["R"][i], T_v[:3, :3]))
        et = float(dl_metrics.translation_error(d_ov["t"][i], T_v[:3, 3]))
        if er < 2.2 and 0.13 <= et <= 0.26:
            best_vi, best_v_T = i, T_v
            break

    ax3 = fig.add_subplot(gs[0, 3], projection="3d")
    s_v = d_ov["src"][best_vi] @ best_v_T[:3, :3].T + best_v_T[:3, 3]
    t_v = d_ov["tgt"][best_vi]
    er_v = float(dl_metrics.rotation_error(d_ov["R"][best_vi], best_v_T[:3, :3]))
    et_v = float(dl_metrics.translation_error(d_ov["t"][best_vi], best_v_T[:3, 3]))
    ax3.scatter(t_v[:, 0], t_v[:, 1], t_v[:, 2], c="#1f77b4", s=2.2, alpha=0.45)
    ax3.scatter(s_v[:, 0], s_v[:, 1], s_v[:, 2], c="#d62728", s=2.5, alpha=0.65)
    ax3.set_title(f"(d) Overlap 75% (Slip)\n$e_R$={er_v:.2f}°, $e_t$={et_v:.3f}", fontsize=8.0, pad=1)
    ax3.view_init(elev=22, azim=-50)
    ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([])
    ax3.set_xlim(-lim, lim); ax3.set_ylim(-lim, lim); ax3.set_zlim(-lim, lim)

    handles_3d = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4", ms=4.5, label=r"Target $\mathcal{Q}$"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca02c", ms=4.5, label=r"Aligned $\mathcal{P}$ (pass)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728", ms=4.5, label=r"Aligned $\mathcal{P}$ (slip)"),
    ]
    fig.legend(handles=handles_3d, loc="lower right", ncol=3, bbox_to_anchor=(0.98, 0.01), fontsize=6.5, frameon=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.22, wspace=0.48)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def main() -> None:
    fig_dir = ROOT / "report" / "figures"
    plot_pipeline_diagram(fig_dir / "fig_classical_pipeline.png")
    plot_mechanics_figure(fig_dir / "fig_classical_mechanics.png")


if __name__ == "__main__":
    main()
