"""Optional: freeze pairs to .npz (e.g. for faster DL training)."""
import argparse, pathlib
import numpy as np
from arena.dataset import Config, make_pair

p = argparse.ArgumentParser()
p.add_argument("--split", default="train", choices=["train", "val", "test"])
p.add_argument("--n-pairs", type=int, default=1000)
a = p.parse_args()
pairs = [make_pair(i, a.split, Config()) for i in range(a.n_pairs)]
pathlib.Path("data").mkdir(exist_ok=True)
np.savez_compressed(f"data/{a.split}.npz",
                    **{k: np.stack([getattr(x, k) for x in pairs])
                       for k in ["source", "target", "T_gt", "overlap", "seed"]})
