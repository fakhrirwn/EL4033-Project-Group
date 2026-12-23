"""Modul inferensi untuk pipeline Member 1.

    reg = Registrator("trained_model.pth")
    R, t = reg.predict(source, target)      # q = R p + t
"""
import numpy as np
import torch

from metrics import icp
from network import WeightedDCP


class Registrator:
    def __init__(self, weights, device=None, n=512):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.n = n
        self.model = WeightedDCP().to(self.device).eval()
        self.model.load_state_dict(torch.load(weights, map_location=self.device, weights_only=True))

    def _prepare(self, x, center, scale):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 3 or len(x) == 0:
            raise ValueError("Point cloud harus berukuran (N, 3) dan tidak kosong")
        idx = np.random.default_rng(0).choice(len(x), self.n, replace=len(x) < self.n)
        return torch.from_numpy((x[idx] - center) / scale)[None].to(self.device)

    @torch.no_grad()
    def predict(self, source, target, refine=False, normalize=False):
        """source, target: (N,3). Mengembalikan R (3,3) dan t (3,).

        normalize=True untuk data yang skalanya bukan bola radius 1.
        refine=True menghaluskan hasil dengan ICP.
        """
        c, s = np.zeros(3, np.float32), 1.0
        if normalize:
            src = np.asarray(source, dtype=np.float32)
            c = src.mean(0)
            s = float(np.linalg.norm(src - c, axis=1).max())
        a, b = self._prepare(source, c, s), self._prepare(target, c, s)
        out = self.model(a, b)
        R, t = out["R"][0].cpu().numpy(), out["t"][0].cpu().numpy()
        if refine:
            R, t = icp(a[0].cpu().numpy(), b[0].cpu().numpy(), R, t, radii=(0.2, 0.1))
        return R, s * t + c - R @ c         # kembalikan ke koordinat asli
