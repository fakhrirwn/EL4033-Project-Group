"""Ray-cast LiDAR in a static scene: ground plane, boxes, vertical cylinders."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Sensor:
    n_beams: int = 32
    n_azimuth: int = 360
    elev_min_deg: float = -24.8
    elev_max_deg: float = 2.0
    r_min: float = 1.0
    r_max: float = 40.0
    height: float = 1.73

    def rays(self):
        """Unit ray directions (K,3) in the sensor frame."""
        el = np.radians(np.linspace(self.elev_min_deg, self.elev_max_deg, self.n_beams))
        az = np.linspace(-np.pi, np.pi, self.n_azimuth, endpoint=False)
        el, az = np.meshgrid(el, az, indexing="ij")
        d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
        return d.reshape(-1, 3)


def random_scene(rng, n_boxes=14, n_cyl=10, half=25.0, clear=4.0):
    def position():
        while True:
            p = rng.uniform(-half, half, 2)
            if np.linalg.norm(p) > clear:  # keep the sensor area free
                return p

    boxes, cyls = [], []
    for _ in range(n_boxes):
        c, s = position(), rng.uniform([1, 1, 1], [8, 8, 6])
        s[:2] = np.minimum(s[:2], 2 * (np.linalg.norm(c) - clear) + 1e-3)
        boxes.append((np.array([*(c - s[:2] / 2), 0.0]), np.array([*(c + s[:2] / 2), s[2]])))
    for _ in range(n_cyl):
        cyls.append((position(), rng.uniform(0.15, 0.6), rng.uniform(2.0, 6.0)))
    return boxes, cyls


def cast(o, d, scene):
    """Range to the first hit for rays o + r*d (world frame); inf if none."""
    boxes, cyls = scene
    best = np.full(len(d), np.inf)
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)

    # ground plane z = 0
    r = -o[2] / d[:, 2]
    best = np.where(r > 0, np.minimum(best, r), best)

    # axis-aligned boxes (slab method)
    for lo, hi in boxes:
        a, b = (lo - o) / d, (hi - o) / d
        near, far = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
        hit = (near <= far) & (near > 0)
        best = np.where(hit, np.minimum(best, near), best)

    # vertical cylinders (side surface only)
    for c, rad, h in cyls:
        oc = o[:2] - c
        A = (d[:, :2] ** 2).sum(1)
        B = 2 * d[:, :2] @ oc
        C = oc @ oc - rad**2
        disc = B**2 - 4 * A * C
        r = (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A)
        z = o[2] + r * d[:, 2]
        hit = (disc >= 0) & (r > 0) & (z >= 0) & (z <= h)
        best = np.where(hit, np.minimum(best, r), best)
    return best


def scan(T_ws, scene, sensor, rng, sigma, outlier_ratio, dropout):
    """One scan in the sensor frame.

    Returns (noisy points, noise-free points, is_outlier), all row-aligned.
    """
    d = sensor.rays()
    r = cast(T_ws[:3, 3], d @ T_ws[:3, :3].T, scene)
    keep = (r >= sensor.r_min) & (r <= sensor.r_max) & (rng.random(len(r)) >= dropout)
    d, r = d[keep], r[keep]
    out = rng.random(len(r)) < outlier_ratio
    noisy = r + rng.normal(0.0, sigma, len(r))
    noisy[out] = rng.uniform(sensor.r_min, sensor.r_max, out.sum())
    return d * noisy[:, None], d * r[:, None], out
