"""python -m scripts.evaluate --method identity [--crop 0.5 ...]"""
import argparse, csv, importlib, pathlib
from dataclasses import asdict, replace

from arena.dataset import Config
from arena.evaluate import evaluate, summarize

p = argparse.ArgumentParser()
p.add_argument("--method", required=True, help="module name inside methods/")
p.add_argument("--n-pairs", type=int, default=100)
p.add_argument("--split", default="test", choices=["val", "test"])
for k, v in asdict(Config()).items():
    p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
a = vars(p.parse_args())

cfg = replace(Config(), **{k: a[k] for k in asdict(Config())})
method = importlib.import_module(f"methods.{a['method']}").Method()
rows = evaluate(method, cfg, a["n_pairs"], a["split"])

for k, s in summarize(rows).items():
    print(f"{k:8s} mean={s['mean']:.4f} std={s['std']:.4f} median={s['median']:.4f}")

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
tag = f"{method.name}_{a['split']}_c{cfg.crop}_s{cfg.sigma}_r{cfg.outlier_ratio}_y{cfg.max_yaw_deg}"
with open(out / f"{tag}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
