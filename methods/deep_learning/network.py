"""DCP (DGCNN + Transformer + SVD) dengan bobot keyakinan per titik."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def knn_graph(x, k):
    """x (B,C,N) -> fitur tepi (B,2C,N,k)."""
    b, c, n = x.shape
    p = x.transpose(1, 2)
    idx = torch.cdist(p.detach().float(), p.detach().float()).topk(k, largest=False).indices
    nb = p.gather(1, idx.reshape(b, n * k, 1).expand(-1, -1, c)).view(b, n, k, c)
    center = p[:, :, None].expand(-1, -1, k, -1)
    return torch.cat([nb - center, center], -1).permute(0, 3, 1, 2)


class DGCNN(nn.Module):
    """Ekstraksi fitur lokal tiap titik."""
    def __init__(self, dim=256, k=20):
        super().__init__()
        self.k = k
        ch = [3, 64, 64, 128, 256]
        self.convs = nn.ModuleList(
            nn.Sequential(nn.Conv2d(2 * a, b, 1, bias=False), nn.GroupNorm(8, b), nn.LeakyReLU(0.2))
            for a, b in zip(ch[:-1], ch[1:]))
        self.out = nn.Sequential(nn.Conv1d(sum(ch[1:]), dim, 1, bias=False),
                                 nn.GroupNorm(8, dim), nn.LeakyReLU(0.2))

    def forward(self, x):                       # (B,N,3)
        x, feats = x.transpose(1, 2), []
        for conv in self.convs:
            x = conv(knn_graph(x, self.k)).max(-1).values
            feats.append(x)
        return self.out(torch.cat(feats, 1)).transpose(1, 2)   # (B,N,dim)


class CrossBlock(nn.Module):
    """Self-attention, lalu cross-attention ke point cloud lawan."""
    def __init__(self, dim, heads=4):
        super().__init__()
        self.sa = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ca = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
        self.n1, self.n2, self.n3 = (nn.LayerNorm(dim) for _ in range(3))

    def forward(self, x, y):
        h = self.n1(x)
        x = x + self.sa(h, h, h, need_weights=False)[0]
        x = x + self.ca(self.n2(x), y, y, need_weights=False)[0]
        return x + self.ff(self.n3(x))


def weighted_svd(src, matched, w):
    """Solusi tertutup R,t yang meminimalkan sum w ||R p + t - q||^2."""
    src, matched, w = src.double(), matched.double(), w.double()
    w = (w / (w.sum(1, keepdim=True) + 1e-8))[..., None]
    cs, cm = (w * src).sum(1, keepdim=True), (w * matched).sum(1, keepdim=True)
    H = (w * (src - cs)).transpose(1, 2) @ (matched - cm)
    U, _, Vh = torch.linalg.svd(H)
    V, Ut = Vh.transpose(1, 2), U.transpose(1, 2)
    d = torch.det(V @ Ut).sign().detach()       # cegah hasil berupa pencerminan
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], 1))
    R = V @ D @ Ut
    t = cm.squeeze(1) - (R @ cs.transpose(1, 2)).squeeze(-1)
    return R.float(), t.float()


class WeightedDCP(nn.Module):
    def __init__(self, dim=256, k=20, blocks=2):
        super().__init__()
        self.enc = DGCNN(dim, k)
        self.blocks = nn.ModuleList(CrossBlock(dim) for _ in range(blocks))
        self.proj = nn.Linear(dim, dim)
        self.log_scale = nn.Parameter(torch.tensor(2.5))
        self.conf = nn.Sequential(nn.Linear(2 * dim + 1, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, src, tgt, use_weights=True):
        fs, ft = self.enc(src), self.enc(tgt)
        for blk in self.blocks:
            fs, ft = blk(fs, ft), blk(ft, fs)
        a, b = F.normalize(self.proj(fs), dim=-1), F.normalize(self.proj(ft), dim=-1)
        # Bagian geometri dihitung presisi penuh (float32/64) agar R,t akurat
        with torch.autocast(src.device.type, enabled=False):
            a, b, fs, ft = a.float(), b.float(), fs.float(), ft.float()
            logits = (a @ b.transpose(1, 2)) * self.log_scale.exp().clamp(max=100)
            prob = logits.softmax(-1)           # peluang pasangan, (B,N,N)
            matched = prob @ tgt.float()        # titik pasangan "lunak"
            peak = prob.max(-1, keepdim=True).values
            conf = self.conf(torch.cat([fs, prob @ ft, peak], -1)).squeeze(-1)
            w = conf.sigmoid() if use_weights else torch.ones_like(conf)
            R, t = weighted_svd(src, matched, w)
        return dict(R=R, t=t, logits=logits, conf=conf)


def loss_fn(out, src, tgt, R, t, radius=0.1, sigma=0.05):
    """Loss = pose (DCP) + korespondensi + keyakinan overlap."""
    I = torch.eye(3, device=R.device)
    pose = (((out["R"].transpose(1, 2) @ R - I) ** 2).sum((1, 2))
            + ((out["t"] - t) ** 2).sum(1)).mean()
    with torch.no_grad():
        d = torch.cdist(src @ R.transpose(1, 2) + t[:, None], tgt)
        has_match = (d.min(-1).values < radius).float()   # 1 = punya pasangan
        soft = (-d ** 2 / (2 * sigma ** 2)).softmax(-1)
    ce = -(soft * out["logits"].log_softmax(-1)).sum(-1)
    corr = (ce * has_match).sum() / has_match.sum().clamp(min=1)
    conf = F.binary_cross_entropy_with_logits(out["conf"], has_match)
    return pose + corr + conf, dict(pose=pose.item(), corr=corr.item(), conf=conf.item())
