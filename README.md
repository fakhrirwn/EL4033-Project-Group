# 3D Point Cloud Registration under Noise and Partial Overlap (EL4033 Robotics)

Classical vs. deep-learning registration of two partially overlapping 3D scans.

| Approach | Method | Code |
|---|---|---|
| Classical | Multi-Start Robust-GICP | `methods/classical/` |
| Deep learning | Weighted DCP (DGCNN + Transformer + weighted SVD) | `methods/deep_learning/` |

Two test beds are used:

- **ModelNet40 object pairs**: 9 scenarios x 300 frozen pairs, objects scaled to unit radius.
  Success: rotation error < 5 deg and translation error < 0.1.
- **Simulated LiDAR scans** (`arena/`): 30 pairs per setting, outside the training domain of the network.
  Success: rotation error < 5 deg and translation error < 0.5 m.

## Setup (Python >= 3.10)
```bash
git clone https://github.com/fakhrirwn/EL4033-Project-Group.git
cd EL4033-Project-Group
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```
All experiments run on a CPU. A GPU is needed only to retrain the network.
The trained weights (`methods/deep_learning/trained_model.pth`) and the frozen test pairs
(`methods/deep_learning/testset/*.npz`, about 30 MB) are included.

## Reproduce the results
```bash
# 1. ModelNet40 benchmark and ablation, 8 variants (about 20 min on 2 CPU cores)
python -m scripts.ablation_refinement --workers 2    # -> results/ablation_raw.csv
python -m scripts.plot_ablation                      # -> table on screen, report/figures/fig_ablation.png

# 2. LiDAR benchmark: three regimes and five sweeps
python -m scripts.run_benchmark --n_pairs 30         # -> results/benchmark_raw.csv, benchmark_summary.csv
python -m scripts.plot_results                       # -> report/figures/, report/tables/

# 3. Masked refinement on LiDAR pairs
python -m scripts.lidar_masked_refinement            # -> results/lidar_masked.csv

# One method on one LiDAR setting
python -m scripts.evaluate --method identity --crop 0.5
```
To retrain the network, open `methods/deep_learning/registrasi_point_cloud_dcp(1).ipynb` in Google Colab
with a GPU and run every cell. The notebook downloads ModelNet40 (435 MB).

## Structure
| Path | Content |
|---|---|
| `arena/` | LiDAR simulator, pair generator, metrics, and the `Registrator` interface |
| `methods/classical/` | Robust-GICP |
| `methods/deep_learning/` | network, loss, data generator, inference wrapper, weights, test pairs, training notebook |
| `scripts/` | benchmarks, ablation, and figures |
| `results/` | raw and summarized results |
| `tests/` | unit tests |
| `report/` | LaTeX source of the report (`main.tex`) |

## Scenario names
`bersih` = clean, `noise_rendah` / `noise_tinggi` = noise 0.01 / 0.03,
`outlier_rendah` / `outlier_tinggi` = outliers 5% / 20%, `overlap_XX` = XX% overlap,
`gabungan` = 75% overlap + noise 0.01 + 5% outliers.

## Rules for a fair comparison
- Methods receive only the two clouds: no ground truth and no outlier labels.
- All methods see the same frozen pairs. Nothing is tuned on the test pairs.
- State the CPU or GPU with every runtime.
