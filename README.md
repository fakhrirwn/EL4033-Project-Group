# 3D LiDAR Point Cloud Registration under Noise and Partial Overlap (EL4033)

Classical vs. deep-learning registration, evaluated on identical scan pairs.

## Setup (Python >= 3.10)
```bash
git clone <REPO_URL> && cd <REPO_DIR>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
python -m scripts.evaluate --method identity
```
Deep-learning dependencies are not listed yet; add them with pinned versions.

## Structure
| Path | Content |
|---|---|
| `arena/se3.py` | SE(3) helpers |
| `arena/lidar_sim.py` | scene and ray-cast LiDAR with noise |
| `arena/dataset.py` | `Config`, `make_pair`, train/val/test seeds |
| `arena/interface.py` | `Registrator`, the method contract |
| `arena/metrics.py`, `arena/evaluate.py` | metrics and evaluation loop |
| `methods/` | one module per method, class named `Method` |
| `scripts/` | evaluation and dataset export |
| `report/` | LaTeX sections |

## Adding a method
Copy `methods/identity.py` to `methods/<name>.py`, implement `register(source, target) -> T`
with `target ~= R source + t`, then run `python -m scripts.evaluate --method <name>`.

## Rules for a fair comparison
- Tune on `val` only; `test` is for final numbers.
- Do not change `arena/` without telling the group; results become incomparable.
- Methods receive only the two clouds (no ground truth, no outlier labels).
- Time all methods on the same machine and state CPU/GPU.

## Experiments
```bash
for c in 1.0 0.8 0.7 0.5 0.3; do python -m scripts.evaluate --method identity --crop $c; done
for y in 5 15 30 60 120; do python -m scripts.evaluate --method identity --max-yaw-deg $y; done
for r in 0 0.1 0.3 0.5; do python -m scripts.evaluate --method identity --outlier-ratio $r; done
for s in 0 0.02 0.05 0.1; do python -m scripts.evaluate --method identity --sigma $s; done
```
Per-pair results are written to `results/*.csv`. Optional frozen data: `python -m scripts.export_dataset --split train`.

`--crop` is a crop level, not the true overlap. With default settings, mean measured overlap over
100 test pairs is about 0.72, 0.66, 0.59, 0.41, 0.26 for crop 1.0, 0.8, 0.7, 0.5, 0.3.
Plot results against the measured `overlap` column.
