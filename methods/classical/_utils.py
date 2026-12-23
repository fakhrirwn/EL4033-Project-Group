"""Shared SE(3)/se(3) Lie-algebra, ground-plane leveling, KD-Tree, and covariance helpers
for classical 3D LiDAR point cloud registration (Member 2).
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.spatial import cKDTree


def skew(w: np.ndarray) -> np.ndarray:
    """Map R^3 vector w to 3x3 skew-symmetric matrix [w]_x in so(3)."""
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array(
        [[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]],
        dtype=np.float64,
    )


def vee_so3(W: np.ndarray) -> np.ndarray:
    """Map 3x3 skew-symmetric matrix in so(3) to R^3."""
    return np.array([W[2, 1], W[0, 2], W[1, 0]], dtype=np.float64)


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) via Rodrigues' formula."""
    omega = np.asarray(omega, dtype=np.float64)
    theta = float(np.linalg.norm(omega))
    W = skew(omega)
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64) + W + 0.5 * (W @ W)
    A = math.sin(theta) / theta
    B = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3, dtype=np.float64) + A * W + B * (W @ W)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithmic map SO(3) -> so(3)."""
    R = np.asarray(R, dtype=np.float64)
    cos_theta = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < 1e-7:
        return 0.5 * vee_so3(R - R.T)
    if math.pi - theta < 1e-5:
        B = 0.5 * (R + np.eye(3))
        idx = int(np.argmax(np.diag(B)))
        axis = B[:, idx]
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        return theta * axis
    return (theta / (2.0 * math.sin(theta))) * vee_so3(R - R.T)


def left_jacobian_so3(omega: np.ndarray) -> np.ndarray:
    """Left Jacobian V(omega) of SO(3)."""
    theta = float(np.linalg.norm(omega))
    W = skew(omega)
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64) + 0.5 * W + (1.0 / 6.0) * (W @ W)
    B = (1.0 - math.cos(theta)) / (theta * theta)
    C = (theta - math.sin(theta)) / (theta * theta * theta)
    return np.eye(3, dtype=np.float64) + B * W + C * (W @ W)


def left_jacobian_inv_so3(omega: np.ndarray) -> np.ndarray:
    """Inverse left Jacobian V(omega)^{-1} of SO(3)."""
    theta = float(np.linalg.norm(omega))
    W = skew(omega)
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64) - 0.5 * W + (1.0 / 12.0) * (W @ W)
    half = 0.5 * theta
    cot_half = math.cos(half) / math.sin(half)
    D = (1.0 - half * cot_half) / (theta * theta)
    return np.eye(3, dtype=np.float64) - 0.5 * W + D * (W @ W)


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """Exponential map se(3) -> SE(3) for twist xi = [omega (3), v (3)]."""
    xi = np.asarray(xi, dtype=np.float64)
    omega, v = xi[:3], xi[3:6]
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = so3_exp(omega)
    T[:3, 3] = left_jacobian_so3(omega) @ v
    return T


def se3_log(T: np.ndarray) -> np.ndarray:
    """Logarithmic map SE(3) -> se(3), returning twist xi = [omega (3), v (3)]."""
    omega = so3_log(T[:3, :3])
    v = left_jacobian_inv_so3(omega) @ T[:3, 3]
    return np.concatenate([omega, v], axis=0)


def project_to_se3(T: np.ndarray) -> np.ndarray:
    """Project an approximate 4x4 transform strictly onto SE(3) via polar SVD."""
    R = np.asarray(T[:3, :3], dtype=np.float64)
    U, _, Vt = np.linalg.svd(R)
    R_proj = U @ Vt
    if np.linalg.det(R_proj) < 0:
        U[:, -1] *= -1.0
        R_proj = U @ Vt
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R_proj
    out[:3, 3] = np.asarray(T[:3, 3], dtype=np.float64)
    return out


def rotation_between_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimum-angle rotation matrix R in SO(3) mapping unit vector a -> unit vector b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    c = float(np.dot(a, b))
    if s < 1e-10:
        return np.eye(3, dtype=np.float64) if c > 0 else -np.eye(3, dtype=np.float64)
    K = skew(v)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / (s * s))


def kabsch_svd(
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Closed-form weighted orthogonal Procrustes / Kabsch update in SE(3)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if weights is None:
        w = np.ones(len(src), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum < 1e-12 or len(src) < 3:
        return np.eye(4, dtype=np.float64)
    w_norm = (w / w_sum)[:, None]

    mu_s = np.sum(w_norm * src, axis=0)
    mu_d = np.sum(w_norm * dst, axis=0)
    A = src - mu_s
    B = dst - mu_d
    H = (w_norm * A).T @ B

    U, _, Vt = np.linalg.svd(H)
    V = Vt.T
    d = 1.0 if np.linalg.det(V @ U.T) >= 0.0 else -1.0
    R = V @ np.diag([1.0, 1.0, d]) @ U.T
    t = mu_d - R @ mu_s

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def statistical_outlier_filter(
    points: np.ndarray,
    k: int = 6,
    max_mean_dist: float = 2.0,
    std_ratio: float = 2.0,
) -> np.ndarray:
    """Unsupervised k-NN outlier rejection for isolated floating range returns."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= k + 1:
        return pts
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=k + 1)
    mean_d = np.mean(dists[:, 1:], axis=1)
    med = float(np.median(mean_d))
    mad = float(np.median(np.abs(mean_d - med))) * 1.4826 + 1e-6
    thresh = min(max_mean_dist, med + std_ratio * mad)
    keep = mean_d <= thresh
    if int(np.sum(keep)) < max(64, int(0.35 * len(pts))):
        order = np.argsort(mean_d)
        keep = np.zeros(len(pts), dtype=bool)
        keep[order[: max(64, int(0.6 * len(pts)))]] = True
    return pts[keep]


def fit_ground_plane_ransac(
    points: np.ndarray,
    dist_thresh: float = 0.16,
    n_iters: int = 80,
    seed: int = 0,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Fit the dominant near-horizontal ground plane n^T p + d = 0 (n_z > 0).

    Returns:
        normal: (3,) unit upward plane normal (n_z > 0)
        d: scalar plane offset such that n^T p + d = 0
        ground_mask: (N,) boolean mask of ground inlier points
    """
    pts = np.asarray(points, dtype=np.float64)
    # Candidate pool: lower 55% of points by z (strongly enriched in ground points)
    z_cut = float(np.percentile(pts[:, 2], 55))
    cand_idx = np.flatnonzero(pts[:, 2] <= z_cut)
    if len(cand_idx) < 20:
        cand_idx = np.arange(len(pts))
    cand = pts[cand_idx]

    rng = np.random.default_rng(seed)
    best_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    best_d = -float(np.percentile(pts[:, 2], 15))
    best_cnt = -1

    # Vectorized batch RANSAC triplets (all n_iters at once!)
    idx3 = rng.integers(0, len(cand), size=(n_iters, 3))
    p0 = cand[idx3[:, 0]]
    p1 = cand[idx3[:, 1]]
    p2 = cand[idx3[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 1e-3
    if np.any(valid):
        normals = normals[valid] / norms[valid, None]
        p0_v = p0[valid]
        # Flip so n_z > 0
        flip = normals[:, 2] < 0
        normals[flip] *= -1.0
        # Keep only near-horizontal planes (tilt <= 20 deg -> n_z >= cos(20 deg) = 0.94)
        horiz = normals[:, 2] >= 0.93
        if np.any(horiz):
            normals = normals[horiz]
            p0_v = p0_v[horiz]
            ds = -np.einsum("ij,ij->i", normals, p0_v)  # (K,)
            # Score against candidate pool: |n^T p + d| < dist_thresh
            signed_d = np.abs(normals @ cand.T + ds[:, None])
            counts = np.sum(signed_d < dist_thresh, axis=1)
            best_i = int(np.argmax(counts))
            best_n = normals[best_i]
            best_d = float(ds[best_i])
            best_cnt = int(counts[best_i])

    # Refine plane via PCA on all ground inliers
    mask = np.abs(pts @ best_n + best_d) < dist_thresh
    if int(np.sum(mask)) >= 15:
        inliers = pts[mask]
        mu = np.mean(inliers, axis=0)
        centered = inliers - mu
        _, eigvecs = np.linalg.eigh(centered.T @ centered)
        n_ref = eigvecs[:, 0]
        if n_ref[2] < 0:
            n_ref = -n_ref
        if n_ref[2] >= 0.92:
            best_n = n_ref
            best_d = float(-np.dot(best_n, mu))
            mask = np.abs(pts @ best_n + best_d) < dist_thresh

    return best_n, best_d, mask


def level_transform(normal: np.ndarray, d: float) -> np.ndarray:
    """Rigid transform mapping plane n^T p + d = 0 onto the canonical plane z = 0."""
    e_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    R = rotation_between_vectors(normal, e_z)
    # Plane point closest to origin is p0 = -d * normal; R @ p0 = [0, 0, -d]^T -> shift by +d in z
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.array([0.0, 0.0, d], dtype=np.float64)
    return T


def estimate_plane_covariances(
    points: np.ndarray,
    k: int = 16,
    epsilon: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute GICP plane-regularized covariances C_i = U diag(eps, 1, 1) U^T and normals."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    k_eff = min(k, max(4, n - 1))
    tree = cKDTree(pts)
    _, idxs = tree.query(pts, k=k_eff)

    nbrs = pts[idxs]
    centered = nbrs - np.mean(nbrs, axis=1, keepdims=True)
    cov_raw = np.einsum("nki,nkj->nij", centered, centered) / float(max(1, k_eff - 1))

    _, eigvecs = np.linalg.eigh(cov_raw)
    normals = eigvecs[:, :, 0]
    flip = np.einsum("ij,ij->i", normals, pts) > 0.0
    normals = np.where(flip[:, None], -normals, normals)

    diag_reg = np.array([epsilon, 1.0, 1.0], dtype=np.float64)
    covs = np.einsum("nij,j,nkj->nik", eigvecs, diag_reg, eigvecs)
    return covs, normals
