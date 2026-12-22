"""SE(3) utilities. A pose is a 4x4 homogeneous matrix."""
import numpy as np
from scipy.spatial.transform import Rotation


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def apply(T, pts):
    """pts: (N,3) -> (N,3)."""
    return pts @ T[:3, :3].T + T[:3, 3]


def from_euler(yaw, pitch, roll, t):
    """Angles in degrees, R = Rz(yaw) Ry(pitch) Rx(roll)."""
    R = Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True).as_matrix()
    return make_T(R, t)
