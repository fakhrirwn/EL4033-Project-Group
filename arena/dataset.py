"""Deterministic scan pairs. Same (config, split, index) -> same pair."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree

from . import se3
from .lidar_sim import Sensor, random_scene, scan

SPLIT_OFFSET = {"train": 0, "val": 1_000_000, "test": 2_000_000}


@dataclass(frozen=True)
class Config:
    n_points: int = 2048
    sigma: float = 0.02          # range noise std [m]
    outlier_ratio: float = 0.05
    dropout: float = 0.05
    crop: float = 0.7            # crop level; NOT the true overlap (see Pair.overlap)
    max_yaw_deg: float = 45.0
    max_tilt_deg: float = 5.0    # roll and pitch
    max_trans: float = 3.0       # horizontal [m]
    max_dz: float = 0.2
    overlap_tau: float = 0.5     # [m]


@dataclass
class Pair:
    source: np.ndarray    # (N,3), source sensor frame
    target: np.ndarray    # (N,3), target sensor frame
    T_gt: np.ndarray      # 4x4, maps source into target frame
    overlap: float        # measured on noise-free inliers
    seed: int


def _sample(rng, idx, n):
    return rng.choice(idx, n, replace=len(idx) < n)


def make_pair(index, split="test", cfg=Config(), sensor=Sensor()):
    seed = SPLIT_OFFSET[split] + index
    rng = np.random.default_rng(seed)
    scene = random_scene(rng)

    h = sensor.height
    T_wt = se3.from_euler(rng.uniform(-180, 180), 0, 0, [0, 0, h])
    ang, rho = rng.uniform(-np.pi, np.pi), cfg.max_trans * np.sqrt(rng.random())
    tilt = rng.uniform(-cfg.max_tilt_deg, cfg.max_tilt_deg, 2)
    step = se3.from_euler(
        rng.uniform(-cfg.max_yaw_deg, cfg.max_yaw_deg), tilt[0], tilt[1],
        [rho * np.cos(ang), rho * np.sin(ang), rng.uniform(-cfg.max_dz, cfg.max_dz)])
    T_ws = T_wt @ step
    T_gt = se3.inv(T_wt) @ T_ws

    args = (scene, sensor, rng, cfg.sigma, cfg.outlier_ratio, cfg.dropout)
    P, P0, p_out = scan(T_ws, *args)
    Q, Q0, q_out = scan(T_wt, *args)

    # Partial overlap: crop the two scans from opposite sides of a random direction.
    a = rng.uniform(-np.pi, np.pi)
    u = np.array([np.cos(a), np.sin(a), 0.0])
    sp, sq = se3.apply(T_ws, P0) @ u, se3.apply(T_wt, Q0) @ u
    keep = 1.0 / (2.0 - cfg.crop)
    pooled = np.concatenate([sp, sq])
    ip = np.flatnonzero(sp <= np.quantile(pooled, keep))
    iq = np.flatnonzero(sq >= np.quantile(pooled, 1 - keep))

    ip, iq = _sample(rng, ip, cfg.n_points), _sample(rng, iq, cfg.n_points)

    inl_p, inl_q = P0[ip][~p_out[ip]], Q0[iq][~q_out[iq]]
    dist, _ = cKDTree(inl_q).query(se3.apply(T_gt, inl_p))
    return Pair(P[ip], Q[iq], T_gt, float((dist < cfg.overlap_tau).mean()), seed)
