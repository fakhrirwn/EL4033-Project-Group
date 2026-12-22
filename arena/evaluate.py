import time
import numpy as np

from . import metrics
from .dataset import Config, make_pair


def evaluate(method, cfg=Config(), n_pairs=100, split="test"):
    """Run one method on a fixed set of pairs; return one dict per pair."""
    rows = []
    for i in range(n_pairs):
        pair = make_pair(i, split, cfg)
        src, tgt = pair.source.copy(), pair.target.copy()
        t0 = time.perf_counter()
        T = method.register(src, tgt)
        dt = time.perf_counter() - t0
        if not metrics.is_valid_T(T):
            raise ValueError(f"{method.name}: output is not in SE(3) (pair {i})")
        rre, rte = metrics.rre_deg(T, pair.T_gt), metrics.rte_m(T, pair.T_gt)
        rows.append(dict(seed=pair.seed, overlap=pair.overlap, rre_deg=rre, rte_m=rte,
                         success=int(rre < metrics.RRE_MAX_DEG and rte < metrics.RTE_MAX_M),
                         time_s=dt))
    return rows


def summarize(rows):
    out = {}
    for k in ["overlap", "rre_deg", "rte_m", "success", "time_s"]:
        v = np.array([r[k] for r in rows], float)
        out[k] = dict(mean=v.mean(), std=v.std(), median=float(np.median(v)))
    return out
