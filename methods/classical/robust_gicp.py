"""Scale-Adaptive Multi-Start Reciprocal Robust Generalized-ICP (GICP) on SE(3).

Selected primary classical 3D point cloud registration algorithm (Member 2).
Combines:
1. Scale-adaptive Statistical Outlier Removal (median/MAD k-NN spacing d_0).
2. Fast multi-start coarse screening (11 3D SO(3) starts, trimmed Cauchy-Kabsch
   on subsampled cloud) to escape local minima across large 3D rotations.
3. Analytic left-perturbation se(3) plane-to-plane Generalized-ICP (Segal et al.,
   RSS 2009) with reciprocal (mutual) nearest-neighbor overlap filtering and
   redescending Cauchy -> Tukey biweight M-estimator IRLS.

Scale-invariant: works identically on normalized 3D objects (ModelNet40) and
metric outdoor 3D LiDAR scans without dataset-specific hyperparameter tuning.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from arena.interface import Registrator
from ._utils import (
    estimate_plane_covariances,
    kabsch_svd,
    project_to_se3,
    se3_exp,
    so3_exp,
)


def _adaptive_sor(pts: np.ndarray, k: int = 8, z_thresh: float = 2.2) -> tuple[np.ndarray, float]:
    """Scale-adaptive Statistical Outlier Removal using median/MAD of k-NN distances."""
    n = len(pts)
    k_eff = min(k, max(2, n - 1))
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=k_eff + 1)
    mean_d = np.mean(dists[:, 1:], axis=1)
    med = float(np.median(mean_d))
    mad = float(np.median(np.abs(mean_d - med))) * 1.4826 + 1e-6
    keep = mean_d <= (med + z_thresh * mad)
    if int(np.sum(keep)) < max(48, int(0.50 * n)):
        return pts, med
    return pts[keep], med


def _truncated_consensus(
    src_c: np.ndarray,
    tgt_c: np.ndarray,
    tree_t: cKDTree,
    T: np.ndarray,
    tau: float,
    reciprocal: bool = True,
) -> float:
    """Truncated quadratic inlier consensus (higher = better; robust to partial overlap)."""
    p_cur = src_c @ T[:3, :3].T + T[:3, 3]
    dists, idx_t = tree_t.query(p_cur, k=1)
    if reciprocal:
        tree_s = cKDTree(p_cur)
        _, idx_back = tree_s.query(tgt_c[idx_t], k=1)
        valid = (idx_back == np.arange(len(p_cur))) & (dists < tau)
        if not np.any(valid):
            return 0.0
        return float(np.sum(1.0 - (dists[valid] / tau) ** 2))
    clipped = np.minimum(dists, tau)
    return float(np.sum(1.0 - (clipped / tau) ** 2))


def _fast_coarse_kabsch(
    src_sub: np.ndarray,
    tgt_c: np.ndarray,
    tree_t: cKDTree,
    T_init: np.ndarray,
    n_iters: int = 7,
    trim_ratio: float = 0.72,
) -> np.ndarray:
    """Fast trimmed Cauchy-Kabsch ICP coarse screening on subsampled source points."""
    T = T_init.copy()
    k_keep = max(16, int(round(len(src_sub) * trim_ratio)))
    for _ in range(n_iters):
        p_cur = src_sub @ T[:3, :3].T + T[:3, 3]
        dists, idx_t = tree_t.query(p_cur, k=1)
        if k_keep < len(dists):
            th = float(np.partition(dists, k_keep - 1)[k_keep - 1])
            mask = dists <= th
        else:
            mask = np.ones(len(dists), dtype=bool)
        d_m = dists[mask]
        scale = max(1.4826 * float(np.median(d_m)), 1e-3)
        w = 1.0 / (1.0 + (d_m / scale) ** 2)
        dT = kabsch_svd(p_cur[mask], tgt_c[idx_t[mask]], weights=w)
        T = dT @ T
    return T


def _robust_gicp_refine(
    src_c: np.ndarray,
    tgt_c: np.ndarray,
    cov_s: np.ndarray,
    cov_t: np.ndarray,
    tree_t: cKDTree,
    d0: float,
    scale_r: float,
    T_init: np.ndarray,
    max_iters: int = 28,
    use_reciprocal: bool = True,
    damping: float = 1e-3,
    tol: float = 1e-5,
) -> tuple[np.ndarray, list[dict]]:
    """Analytic se(3) plane-to-plane GICP with reciprocal overlap filter and Cauchy->Tukey IRLS."""
    T = np.array(T_init, dtype=np.float64)
    gate_start = 1.2 * scale_r
    gate_end = max(1.35 * d0, 0.055 * scale_r)
    eye3 = 1e-5 * np.eye(3, dtype=np.float64)[None]
    eye6 = damping * np.eye(6, dtype=np.float64)
    history: list[dict] = []

    for it in range(1, max_iters + 1):
        R = T[:3, :3]
        p_cur = src_c @ R.T + T[:3, 3]
        dists, idx_t = tree_t.query(p_cur, k=1)

        alpha = min(1.0, (it - 1) / max(1.0, 0.60 * max_iters))
        gate = gate_start * ((gate_end / gate_start) ** alpha)
        mask = dists <= gate

        # Mutual / reciprocal nearest-neighbor check suppresses non-overlapping crop boundaries
        if use_reciprocal and it >= 6 and (it % 2 == 0 or it == max_iters) and int(np.sum(mask)) > 20:
            tree_s = cKDTree(p_cur)
            _, idx_s_back = tree_s.query(tgt_c[idx_t], k=1)
            recip = idx_s_back == np.arange(len(p_cur))
            if int(np.sum(mask & recip)) >= 14:
                mask = mask & recip

        if int(np.sum(mask)) < 12:
            k_fb = min(20, len(dists))
            mask = np.zeros(len(dists), dtype=bool)
            mask[np.argpartition(dists, k_fb - 1)[:k_fb]] = True

        pm = p_cur[mask]
        qm = tgt_c[idx_t[mask]]
        e = pm - qm  # (M, 3)

        # BLAS-accelerated batched 3x3 combined covariance S = Cq + R Cp R^T
        Cp = cov_s[mask]
        Cq = cov_t[idx_t[mask]]
        S = Cq + (R @ Cp @ R.T) + eye3
        M = np.linalg.inv(S)  # (M, 3, 3)

        Me = (M @ e[:, :, None])[:, :, 0]  # (M, 3)
        mahal2 = np.maximum(np.sum(e * Me, axis=1), 0.0)

        # Cauchy early (wide capture) -> Tukey biweight late (hard zero on non-overlap)
        med_m2 = float(np.median(mahal2))
        if it <= max_iters // 2:
            c2 = max(2.0 * med_m2, 1e-3)
            w = 1.0 / (1.0 + mahal2 / c2)
        else:
            c2 = max(4.0 * med_m2, 1e-3)
            u2 = mahal2 / c2
            w = np.where(u2 < 1.0, (1.0 - u2) ** 2, 0.0)
            if float(np.sum(w)) < 1e-6:
                w = 1.0 / (1.0 + mahal2 / max(2.0 * med_m2, 1e-3))

        # Analytic left-perturbation 3x6 Jacobian J_i = [ -[p'_i]_x, I_3 ]
        m_cnt = len(pm)
        J = np.zeros((m_cnt, 3, 6), dtype=np.float64)
        px, py, pz = pm[:, 0], pm[:, 1], pm[:, 2]
        J[:, 0, 1] = pz
        J[:, 0, 2] = -py
        J[:, 1, 0] = -pz
        J[:, 1, 2] = px
        J[:, 2, 0] = py
        J[:, 2, 1] = -px
        J[:, 0, 3] = 1.0
        J[:, 1, 4] = 1.0
        J[:, 2, 5] = 1.0

        # BLAS normal equations: H = sum w_i J_i^T M_i J_i, g = sum w_i J_i^T M_i e_i
        wM = w[:, None, None] * M
        MJ = wM @ J  # (M, 3, 6)
        Jt = np.swapaxes(J, 1, 2)  # (M, 6, 3)
        H = np.sum(Jt @ MJ, axis=0) + eye6
        g = np.sum((Jt @ (w[:, None] * Me)[:, :, None])[:, :, 0], axis=0)

        try:
            dxi = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            dxi = -np.linalg.lstsq(H, g, rcond=None)[0]

        rot_step = float(np.linalg.norm(dxi[:3]))
        if rot_step > 0.35:
            dxi[:3] *= 0.35 / rot_step
        trans_step = float(np.linalg.norm(dxi[3:]))
        if trans_step > 0.4 * scale_r:
            dxi[3:] *= (0.4 * scale_r) / trans_step

        T = se3_exp(dxi) @ T
        step_norm = float(np.linalg.norm(dxi))
        history.append({"iter": it, "rmse": float(np.sqrt(np.mean(dists[mask] ** 2))), "step_norm": step_norm, "T": T.copy()})
        if step_norm < tol and it >= 10:
            break

    return project_to_se3(T), history


def _build_so3_restarts(angle_deg: float = 42.0) -> list[np.ndarray]:
    """Deterministic 11-hypothesis 3D SO(3) restart set covering [-45, 45]^3 deg."""
    a = np.deg2rad(angle_deg)
    rots = [np.eye(3, dtype=np.float64)]
    for axis in range(3):
        for s in (-1.0, 1.0):
            w = np.zeros(3, dtype=np.float64)
            w[axis] = s * a
            rots.append(so3_exp(w))
    d = np.deg2rad(35.0) / np.sqrt(3.0)
    for sx, sy, sz in [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]:
        rots.append(so3_exp(np.array([sx * d, sy * d, sz * d])))
    return rots


class Method(Registrator):
    name = "robust_gicp"

    def __init__(
        self,
        max_iters: int = 28,
        k_cov: int = 16,
        cov_eps: float = 1e-3,
        damping: float = 1e-3,
        use_reciprocal: bool = True,
        multi_start: bool = True,
        n_refine_top: int = 2,
    ):
        self.max_iters = max_iters
        self.k_cov = k_cov
        self.cov_eps = cov_eps
        self.damping = damping
        self.use_reciprocal = use_reciprocal
        self.multi_start = multi_start
        self.n_refine_top = n_refine_top
        self.last_history: list[dict] = []

    def register(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        src = np.asarray(source, dtype=np.float64)
        tgt = np.asarray(target, dtype=np.float64)

        src_c, d0_s = _adaptive_sor(src, k=8, z_thresh=2.2)
        tgt_c, d0_t = _adaptive_sor(tgt, k=8, z_thresh=2.2)
        d0 = max(0.5 * (d0_s + d0_t), 1e-3)
        mu_s = np.mean(src_c, axis=0)
        mu_t = np.mean(tgt_c, axis=0)
        scale_r = max(float(np.median(np.linalg.norm(tgt_c - mu_t, axis=1))), 1e-2)

        cov_s, _ = estimate_plane_covariances(src_c, k=self.k_cov, epsilon=self.cov_eps)
        cov_t, _ = estimate_plane_covariances(tgt_c, k=self.k_cov, epsilon=self.cov_eps)
        tree_t = cKDTree(tgt_c)
        tau_score = max(1.6 * d0, 0.06 * scale_r)

        # Subsample source for ultra-fast Stage 1 screening (~160 points)
        stride = max(1, len(src_c) // 160)
        src_sub = src_c[::stride]

        if self.multi_start:
            screened = []
            restarts = _build_so3_restarts(angle_deg=42.0)
            for idx_r, R0 in enumerate(restarts):
                # Centroid-aligned start (optimal for full/high overlap & large translation)
                T0 = np.eye(4, dtype=np.float64)
                T0[:3, :3] = R0
                T0[:3, 3] = mu_t - R0 @ mu_s
                T_c = _fast_coarse_kabsch(src_sub, tgt_c, tree_t, T0, n_iters=6, trim_ratio=0.72)
                sc = _truncated_consensus(src_sub, tgt_c, tree_t, T_c, tau=tau_score * 1.25, reciprocal=True)
                screened.append((sc, T_c))
                # Unshifted starts for Identity + 6 cardinal axes prevent crop-centroid bias on partial overlap
                if idx_r < 7:
                    T0_z = np.eye(4, dtype=np.float64)
                    T0_z[:3, :3] = R0
                    T_z = _fast_coarse_kabsch(src_sub, tgt_c, tree_t, T0_z, n_iters=6, trim_ratio=0.62)
                    sc_z = _truncated_consensus(src_sub, tgt_c, tree_t, T_z, tau=tau_score * 1.25, reciprocal=True)
                    screened.append((sc_z, T_z))
            screened.sort(key=lambda x: x[0], reverse=True)
            top_inits = [T_c for _, T_c in screened[: self.n_refine_top]]
        else:
            T0 = np.eye(4, dtype=np.float64)
            T0[:3, 3] = mu_t - mu_s
            top_inits = [T0]

        best_T = np.eye(4, dtype=np.float64)
        best_score = -1.0
        best_hist: list[dict] = []

        for T_init in top_inits:
            T_ref, hist = _robust_gicp_refine(
                src_c, tgt_c, cov_s, cov_t, tree_t, d0, scale_r,
                T_init=T_init, max_iters=self.max_iters,
                use_reciprocal=self.use_reciprocal, damping=self.damping,
            )
            sc = _truncated_consensus(src_c, tgt_c, tree_t, T_ref, tau=tau_score, reciprocal=True)
            if sc > best_score:
                best_score = sc
                best_T = T_ref
                best_hist = hist

        self.last_history = best_hist
        return best_T


RobustGICPRegistrator = Method
