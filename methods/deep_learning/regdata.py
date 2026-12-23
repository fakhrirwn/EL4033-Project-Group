"""Pembuatan pasangan point cloud. Konvensi: q = R p + t (source -> target)."""
import glob
import os

import h5py
import numpy as np
import torch

# overlap = porsi area source yang juga terlihat di target
# noise   = simpangan baku noise Gaussian (objek berada dalam bola radius 1)
# outlier = porsi titik yang diganti titik acak
SCENARIOS = {
    "bersih":         dict(overlap=1.00, noise=0.00, outlier=0.00),
    "noise_rendah":   dict(overlap=1.00, noise=0.01, outlier=0.00),
    "noise_tinggi":   dict(overlap=1.00, noise=0.03, outlier=0.00),
    "outlier_rendah": dict(overlap=1.00, noise=0.00, outlier=0.05),
    "outlier_tinggi": dict(overlap=1.00, noise=0.00, outlier=0.20),
    "overlap_75":     dict(overlap=0.75, noise=0.00, outlier=0.00),
    "overlap_50":     dict(overlap=0.50, noise=0.00, outlier=0.00),
    "overlap_25":     dict(overlap=0.25, noise=0.00, outlier=0.00),
    "gabungan":       dict(overlap=0.75, noise=0.01, outlier=0.05),
}


def load_modelnet(root, split):
    """Mengembalikan array (jumlah_objek, 2048, 3) yang sudah dinormalisasi."""
    files = sorted(glob.glob(os.path.join(root, f"ply_data_{split}*.h5")))
    if not files:
        raise FileNotFoundError(f"Tidak ada file {split} di {root}")
    clouds = []
    for name in files:
        with h5py.File(name, "r") as f:
            clouds.append(f["data"][:].astype(np.float32))
    pts = np.concatenate(clouds)
    pts -= pts.mean(axis=1, keepdims=True)
    pts /= np.linalg.norm(pts, axis=2).max(axis=1)[:, None, None]
    return pts


def random_rotation(b, max_deg, g, device):
    """Rotasi acak, tiap sumbu seragam di [-max_deg, max_deg]."""
    a = (torch.rand(b, 3, generator=g, device=device) * 2 - 1) * np.deg2rad(max_deg)
    c, s = a.cos(), a.sin()
    o, z = torch.ones(b, device=device), torch.zeros(b, device=device)
    rx = torch.stack([o, z, z, z, c[:, 0], -s[:, 0], z, s[:, 0], c[:, 0]], 1).view(b, 3, 3)
    ry = torch.stack([c[:, 1], z, s[:, 1], z, o, z, -s[:, 1], z, c[:, 1]], 1).view(b, 3, 3)
    rz = torch.stack([c[:, 2], -s[:, 2], z, s[:, 2], c[:, 2], z, z, z, o], 1).view(b, 3, 3)
    return rz @ ry @ rx


def _sample(pts, allowed, n, g):
    """Ambil n titik acak hanya dari titik yang diizinkan."""
    key = torch.rand(allowed.shape, generator=g, device=pts.device) + (~allowed) * 10.0
    idx = key.topk(n, dim=1, largest=False).indices
    return pts.gather(1, idx[..., None].expand(-1, -1, 3))


def _corrupt(x, noise, outlier, g):
    b, n, _ = x.shape
    x = x + torch.randn(x.shape, generator=g, device=x.device) * noise[:, None, None]
    is_out = torch.rand(b, n, generator=g, device=x.device) < outlier[:, None]
    rnd = torch.rand(x.shape, generator=g, device=x.device) * 2 - 1
    return torch.where(is_out[..., None], rnd, x)


def make_pairs(pts, overlap, noise, outlier, n=512, max_deg=45.0, max_t=0.5, g=None):
    """pts (B,M,3) -> src (B,n,3), tgt (B,n,3), R (B,3,3), t (B,3).

    Source dan target disampel terpisah, jadi titiknya tidak identik.
    """
    b, m, _ = pts.shape
    dev = pts.device
    d = torch.randn(b, 3, generator=g, device=dev)
    d = d / d.norm(dim=1, keepdim=True)
    # Urutkan titik sepanjang arah acak, lalu potong dari dua sisi berlawanan
    rank = (pts @ d[..., None]).squeeze(-1).argsort(1).argsort(1) / (m - 1)
    keep = (1.0 / (2.0 - overlap))[:, None]
    src = _sample(pts, rank <= keep, n, g)
    tgt = _sample(pts, rank >= 1 - keep, n, g)
    src, tgt = _corrupt(src, noise, outlier, g), _corrupt(tgt, noise, outlier, g)
    R = random_rotation(b, max_deg, g, dev)
    t = (torch.rand(b, 3, generator=g, device=dev) * 2 - 1) * max_t
    return src, tgt @ R.transpose(1, 2) + t[:, None], R, t


def random_training_pairs(pts, n=512, g=None):
    """Tingkat gangguan diacak per pasangan; separuhnya tanpa gangguan tertentu."""
    b, dev = len(pts), pts.device
    u = lambda: torch.rand(b, generator=g, device=dev)
    overlap = torch.where(u() < 0.3, torch.ones(b, device=dev), 0.25 + 0.75 * u())
    noise = torch.where(u() < 0.5, torch.zeros(b, device=dev), 0.03 * u())
    outlier = torch.where(u() < 0.5, torch.zeros(b, device=dev), 0.20 * u())
    return make_pairs(pts, overlap, noise, outlier, n, g=g)


def make_test_set(pts, out_dir, pairs=300, n=512, seed=2026):
    """Simpan data uji tetap (.npz), dipakai bersama oleh SEMUA metode."""
    os.makedirs(out_dir, exist_ok=True)
    pick = np.random.default_rng(seed).choice(len(pts), min(pairs, len(pts)), replace=False)
    base = torch.from_numpy(pts[pick])
    for i, (name, s) in enumerate(SCENARIOS.items()):
        g = torch.Generator().manual_seed(seed + i)
        f = lambda v: torch.full((len(base),), v)
        src, tgt, R, t = make_pairs(base, f(s["overlap"]), f(s["noise"]), f(s["outlier"]), n, g=g)
        np.savez_compressed(os.path.join(out_dir, f"{name}.npz"),
                            src=src.numpy(), tgt=tgt.numpy(), R=R.numpy(), t=t.numpy())
