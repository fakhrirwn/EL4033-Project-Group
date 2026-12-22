import numpy as np
from scipy.spatial import cKDTree
from arena import se3, metrics
from arena.dataset import Config, make_pair
from arena.lidar_sim import cast


def test_inverse_and_metrics():
    T = se3.from_euler(30, 5, -2, [1, 2, 3])
    assert np.allclose(T @ se3.inv(T), np.eye(4))
    assert metrics.rre_deg(T, T) < 1e-5 and metrics.rte_m(T, T) == 0
    assert np.isclose(metrics.rre_deg(np.eye(4), se3.from_euler(10, 0, 0, [0, 0, 0])), 10)


def test_raycast_known_distances():
    o, d = np.array([0, 0, 1.0]), np.array([[1.0, 0, 0], [0, 0, -1.0]])
    scene = ([(np.array([5.0, -1, 0]), np.array([6.0, 1, 2]))], [])
    assert np.allclose(cast(o, d, scene), [5, 1])
    assert np.isclose(cast(o, d, ([], [(np.array([4.0, 0]), 0.5, 3.0)]))[0], 3.5)


def test_deterministic_and_splits_differ():
    a, b, c = make_pair(3), make_pair(3), make_pair(3, "train")
    assert np.array_equal(a.source, b.source) and np.array_equal(a.T_gt, b.T_gt)
    assert not np.allclose(a.T_gt, c.T_gt)


def test_ground_truth_direction():
    cfg = Config(sigma=0, outlier_ratio=0, crop=1.0)
    errs = []
    for i in range(10):
        p = make_pair(i, cfg=cfg)
        tree = cKDTree(p.target)
        good = np.median(tree.query(se3.apply(p.T_gt, p.source))[0])
        bad = np.median(tree.query(se3.apply(se3.inv(p.T_gt), p.source))[0])
        errs.append(good < bad)
    assert np.mean(errs) >= 0.8
