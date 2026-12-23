"""Unit tests for Member 2's selected classical algorithm (Multi-Start Reciprocal Robust-GICP)."""
from pathlib import Path
import numpy as np

from arena import metrics, se3
from arena.dataset import Config, make_pair
from methods.classical._utils import se3_exp, se3_log
from methods.classical.robust_gicp import Method as RobustGICP


def test_se3_exp_log_identity():
    rng = np.random.default_rng(123)
    for _ in range(15):
        T = se3.from_euler(
            rng.uniform(-90, 90),
            rng.uniform(-25, 25),
            rng.uniform(-25, 25),
            rng.uniform(-3.0, 3.0, size=3),
        )
        T_rec = se3_exp(se3_log(T))
        assert np.allclose(T, T_rec, atol=1e-6)


def test_robust_gicp_arena_contract():
    cfg = Config(sigma=0.005, outlier_ratio=0.0, dropout=0.0, crop=0.95, max_yaw_deg=15.0)
    pair = make_pair(0, split="val", cfg=cfg)
    reg = RobustGICP()
    T_est = reg.register(pair.source.copy(), pair.target.copy())
    assert metrics.is_valid_T(T_est), "robust_gicp returned invalid SE(3) matrix"


def test_robust_gicp_on_dl_testset_bersih_and_outliers():
    dl_test_dir = Path(r"c:\Stuff\Study\Robotics\registrasi_point_cloud\testset")
    if not dl_test_dir.is_dir():
        return
    reg = RobustGICP(multi_start=True, n_refine_top=2)
    for sc in ("bersih", "outlier_tinggi"):
        d = np.load(dl_test_dir / f"{sc}.npz")
        ok = 0
        for i in range(5):
            T = reg.register(d["src"][i], d["tgt"][i])
            assert metrics.is_valid_T(T)
            rre = metrics.rre_deg(T, se3.make_T(d["R"][i], d["t"][i]))
            rte = metrics.rte_m(T, se3.make_T(d["R"][i], d["t"][i]))
            if rre < 5.0 and rte < 0.1:
                ok += 1
        assert ok >= 4, f"robust_gicp achieved only {ok}/5 on {sc}"
