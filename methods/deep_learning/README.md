# 3D Point Cloud Registration with DCP and Weighted SVD

This project estimates the rotation `R` and translation `t` that align two point clouds affected by noise, outliers, and partial overlap.

Transformation convention: `q = R p + t`, from source (`p`) to target (`q`).

## Method

The model is a modified version of Deep Closest Point (DCP). Standard DCP assigns a match to every source point, including points outside the overlapping area. This version adds a confidence weight for each point, so points without a match have less influence on the result.

![Model architecture](images/model_architecture.png)

1. **DGCNN** extracts local features from both point clouds.
2. **Transformer** relates the source and target features through self-attention and cross-attention.
3. **Matching** turns feature similarity into match probabilities with softmax.
4. **Confidence weights** estimate how likely each source point is to have a match.
5. **Weighted SVD** computes `R` and `t`.

The training loss is the sum of three terms: pose, correspondence, and confidence.

## Pipeline

![System pipeline](images/system_pipeline.png)

## Files

| File | Description |
|---|---|
| `registrasi_point_cloud_dcp.ipynb` | Full notebook: data preparation, training, and evaluation |
| `regdata.py` | Point cloud pair and test set generation |
| `network.py` | Model architecture and loss function |
| `metrics.py` | Evaluation metrics and the ICP baseline |
| `predictor.py` | Inference wrapper |
| `trained_model.pth` | Trained model weights |
| `requirements.txt` | Python dependencies |
| `images/` | Diagrams used in this README |
| `results/` | Evaluation table and charts |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run this from inside the project folder:

```python
import numpy as np
from predictor import Registrator

source = np.load("source.npy")   # shape (N, 3)
target = np.load("target.npy")   # shape (M, 3)

reg = Registrator("trained_model.pth")
R, t = reg.predict(source, target, normalize=True)
aligned = source @ R.T + t
```

| Option | When to use it |
|---|---|
| `normalize=True` | The data is not already scaled to a unit sphere |
| `refine=True` | The two point clouds fully overlap. It refines the result with ICP, but lowers the success rate under partial overlap |

## Dataset

The model uses [ModelNet40](https://modelnet.cs.princeton.edu/), which contains CAD objects from 40 categories with 2,048 points each. The dataset is not included in this repository. The notebook downloads it automatically (435 MB).

| Split | Objects |
|---|---|
| Train | 9,640 |
| Validation | 200 |
| Test | 2,468 (300 used for evaluation) |

Each source and target pair is generated from one object by cropping it from two opposite sides, sampling 512 points from each part, adding noise and outliers, and applying a random rotation (up to 45 degrees per axis) and translation (up to 0.5 per axis).

## Training

Open the notebook in Google Colab, enable a GPU, and run the cells from top to bottom.

| Setting | Value |
|---|---|
| Points per cloud | 512 |
| Batch size | 32 |
| Optimizer | AdamW, weight decay 0.0001 |
| Learning rate | 0.001 with cosine decay |
| Training time | 75 minutes on a T4 GPU |
| Model selection | Lowest validation loss, checked every 250 steps |

## Results

Registration success rate (%) on 300 test pairs per scenario. A registration succeeds when the rotation error is below 5 degrees and the translation error is below 0.1.

| Scenario | ICP | DCP without weights | DCP + weights | DCP + weights + ICP |
|---|---|---|---|---|
| Clean | 83.3 | 85.3 | 84.7 | **92.0** |
| Noise 0.01 | 85.3 | 84.3 | 84.3 | **91.7** |
| Noise 0.03 | 83.3 | 82.0 | 81.7 | **89.0** |
| Outliers 5% | 76.0 | 76.0 | 82.7 | **92.3** |
| Outliers 20% | 69.7 | 70.7 | 77.0 | **90.7** |
| Overlap 75% | 30.3 | 43.0 | **73.7** | 59.3 |
| Overlap 50% | 1.3 | 5.0 | **67.0** | 11.3 |
| Overlap 25% | 0.0 | 0.3 | **51.3** | 1.3 |
| Combined | 27.0 | 47.0 | **67.3** | 58.7 |

The combined scenario uses 75% overlap, 0.01 noise, and 5% outliers.

- **Full overlap:** DCP + weights followed by ICP gives the highest success rate.
- **Partial overlap:** DCP + weights performs best, and ICP refinement lowers its success rate.

The full table, including rotation error, translation error, and computation time, is in `results/evaluation_results.csv`.

## Limitations

- The data comes from CAD models, not real LiDAR scans.
- Initial rotations are limited to 45 degrees per axis.
- ICP starts from the identity pose with a single radius schedule, so other settings may perform better.
- "DCP without weights" is the same trained network with uniform weights, not a separately trained model.

## References

- Y. Wang and J. Solomon, "Deep Closest Point: Learning Representations for Point Cloud Registration," ICCV, 2019.
- Y. Wang et al., "Dynamic Graph CNN for Learning on Point Clouds," ACM Transactions on Graphics, 2019.
- Z. Wu et al., "3D ShapeNets: A Deep Representation for Volumetric Shapes," CVPR, 2015.
