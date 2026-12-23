"""Metrik evaluasi dan ICP pembanding."""
import numpy as np

SUCCESS_DEG, SUCCESS_T = 5.0, 0.1     # ambang berhasil; sepakati dengan kelompok


def rotation_error(R_gt, R_pred):
    """Galat rotasi (derajat)."""
    c = (np.einsum("...ji,...ji->...", R_gt, R_pred) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def translation_error(t_gt, t_pred):
    return np.linalg.norm(t_gt - t_pred, axis=-1)


def summarize(R_gt, t_gt, R_pred, t_pred):
    er, et = rotation_error(R_gt, R_pred), translation_error(t_gt, t_pred)
    return {"rot_median_deg": np.median(er), "rot_mean_deg": er.mean(),
            "trans_median": np.median(et), "trans_mean": et.mean(),
            "berhasil_%": 100 * np.mean((er < SUCCESS_DEG) & (et < SUCCESS_T))}


def icp(src, tgt, R0=None, t0=None, radii=(1.0, 0.3, 0.1)):
    """ICP point-to-point Open3D, radius pencarian dari kasar ke halus."""
    import open3d as o3d
    T = np.eye(4)
    if R0 is not None:
        T[:3, :3], T[:3, 3] = R0, t0
    a, b = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
    a.points = o3d.utility.Vector3dVector(np.asarray(src, dtype=np.float64))
    b.points = o3d.utility.Vector3dVector(np.asarray(tgt, dtype=np.float64))
    reg = o3d.pipelines.registration
    for r in radii:
        T = reg.registration_icp(a, b, r, T, reg.TransformationEstimationPointToPoint(),
                                 reg.ICPConvergenceCriteria(max_iteration=50)).transformation
    return T[:3, :3].copy(), T[:3, 3].copy()
