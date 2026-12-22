import numpy as np

# Success thresholds: a project choice, report them with every success rate.
RRE_MAX_DEG, RTE_MAX_M = 5.0, 0.5


def rre_deg(T_est, T_gt):
    c = (np.trace(T_est[:3, :3].T @ T_gt[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def rte_m(T_est, T_gt):
    return float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))


def is_valid_T(T, tol=1e-4):
    R = T[:3, :3]
    return (T.shape == (4, 4) and np.allclose(R.T @ R, np.eye(3), atol=tol)
            and np.linalg.det(R) > 0 and np.allclose(T[3], [0, 0, 0, 1]))
