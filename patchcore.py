"""Backbones, patch features, coreset selection, scoring and metrics (GPU)."""
import math
import numpy as np
import torch
import torch.nn.functional as F
import os
import timm
PRETRAINED = os.environ.get("TAIMMA_NO_PRETRAINED") is None  # set only for offline smoke tests

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# name -> (timm id, input size, resize size (None: square resize), metric)
BACKBONES = {
    "wrn50": dict(timm="wide_resnet50_2.tv_in1k", res=224, metric="l2", max_d=1024),
    "mnv3": dict(timm="mobilenetv3_large_100.ra_in1k", res=224, metric="l2", max_d=152),
    "dinov2_448": dict(timm="vit_small_patch14_dinov2.lvd142m", res=448, metric="cos", max_d=384),
    "dinov2_224": dict(timm="vit_small_patch14_dinov2.lvd142m", res=224, metric="cos", max_d=384),
}


class Extractor(torch.nn.Module):
    """Returns per-image patch features (B, h*w, C_full) and the grid (h, w)."""

    def __init__(self, name):
        super().__init__()
        cfg = BACKBONES[name]
        self.name, self.cfg = name, cfg
        if name.startswith("dinov2"):
            self.m = timm.create_model(cfg["timm"], pretrained=PRETRAINED, img_size=cfg["res"], num_classes=0)
        else:
            idx = (2, 3)  # WRN: layer2/layer3; MobileNetV3-L: stride-8 (40 ch) and stride-16 (112 ch) stages
            self.m = timm.create_model(cfg["timm"], pretrained=PRETRAINED, features_only=True, out_indices=idx)
        self.m.eval().to(DEV)

    @torch.no_grad()
    def forward(self, x):
        if self.name.startswith("dinov2"):
            t = self.m.forward_features(x)[:, self.m.num_prefix_tokens:]
            g = int(math.isqrt(t.shape[1]))
            return t, (g, g)
        f2, f3 = self.m(x)
        f2 = F.avg_pool2d(f2, 3, 1, 1)                           # 3x3 local neighbourhood aggregation
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        B, _, h, w = f2.shape
        a = f2.permute(0, 2, 3, 1).reshape(B, h * w, -1)
        b = f3.permute(0, 2, 3, 1).reshape(B, h * w, -1)
        if self.name == "wrn50":                                 # PatchCore: each layer -> 1024, stacked (2048)
            a = F.adaptive_avg_pool1d(a, 1024); b = F.adaptive_avg_pool1d(b, 1024)
        return torch.cat([a, b], -1), (h, w)


def pool_dim(feat, d, name):
    """Aggregate the cached feature to dimension d (adaptive average pooling over channels)."""
    if feat.shape[-1] != d:
        shp = feat.shape
        feat = F.adaptive_avg_pool1d(feat.reshape(-1, 1, shp[-1]).float(), d).reshape(*shp[:-1], d)
    if name.startswith("dinov2"):
        feat = F.normalize(feat.float(), dim=-1)
    return feat


@torch.no_grad()
def kcenter(feat, ratio, seed, proj_dim=128):
    """Greedy k-center on a random projection. Returns (indices, coverage radius R_cov)."""
    N = feat.shape[0]
    m = max(1, int(round(ratio * N)))
    if m >= N:
        return torch.arange(N, device=feat.device), 0.0
    g = torch.Generator(device="cpu").manual_seed(seed)
    P = torch.randn(feat.shape[1], proj_dim, generator=g).to(feat.device) / math.sqrt(proj_dim)
    z = feat.float() @ P
    start = int(torch.randint(N, (1,), generator=g))
    sel = [start]
    mind = torch.linalg.vector_norm(z - z[start], dim=1)
    for _ in range(m - 1):
        i = int(torch.argmax(mind))
        sel.append(i)
        mind = torch.minimum(mind, torch.linalg.vector_norm(z - z[i], dim=1))
    return torch.tensor(sel, device=feat.device), float(mind.max())


@torch.no_grad()
def nn_score(q, bank, metric, qchunk=4096, bchunk=65536):
    """Distance of each query patch to its nearest bank patch (computed in fp32)."""
    out = torch.empty(q.shape[0], device=q.device)
    for i in range(0, q.shape[0], qchunk):
        qi = q[i:i + qchunk].float()
        best = None
        for j in range(0, bank.shape[0], bchunk):
            bj = bank[j:j + bchunk].float()
            if metric == "cos":
                dmin = 1.0 - (qi @ bj.T).max(1).values
            else:
                dmin = torch.cdist(qi, bj).min(1).values
            best = dmin if best is None else torch.minimum(best, dmin)
        out[i:i + qchunk] = best
    return out


def gaussian_blur(x, sigma=4.0):
    k = int(2 * round(4 * sigma) + 1)
    t = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    w = torch.exp(-t ** 2 / (2 * sigma ** 2)); w = w / w.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), w.view(1, 1, 1, k))
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), w.view(1, 1, k, 1))


def maps_and_scores(patch_scores, grid, metric, out_size):
    """patch_scores: (B, h*w). Returns image scores (B,) and smoothed maps (B, out, out)."""
    B = patch_scores.shape[0]
    if metric == "cos":   # AnomalyDINO: mean of the top 1% patch distances
        k = max(1, int(round(0.01 * patch_scores.shape[1])))
        img = patch_scores.topk(k, dim=1).values.mean(1)
    else:                 # PatchCore: max patch distance
        img = patch_scores.max(1).values
    m = patch_scores.view(B, 1, *grid)
    m = F.interpolate(m, size=(out_size, out_size), mode="bilinear", align_corners=False)
    return img, gaussian_blur(m)[:, 0]


# ----------------------------------------------------------------------------- metrics
def auroc_torch(scores, labels):
    """Rank-based AUROC on GPU (ties negligible for continuous maps)."""
    s = scores.flatten().float(); y = labels.flatten().bool()
    order = torch.argsort(s)
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, len(s) + 1, device=s.device, dtype=torch.float64)
    npos = y.sum().double(); nneg = len(y) - npos
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def aupro_torch(maps, regions, max_fpr=0.3, steps=301):
    """AUPRO up to max_fpr. maps: (B,H,W) float; regions: (B,H,W) int, 0 = normal, >0 = region id
    (unique across the whole test set). Thresholds are chosen at FPR = linspace(0, max_fpr, steps)
    on the normal pixels of all test images; PRO = mean over regions of the covered fraction."""
    s = maps.flatten().float(); r = regions.flatten().to(s.device)
    normal = s[r == 0]
    fprs = torch.linspace(0, max_fpr, steps, device=s.device, dtype=torch.float64)
    qs = torch.sort(normal).values
    idx = ((1 - fprs) * (len(qs) - 1)).round().long().clamp(0, len(qs) - 1)
    th = qs[idx]
    an = r > 0
    sa, ra = s[an], r[an]
    uniq, inv = torch.unique(ra, return_inverse=True)
    size = torch.bincount(inv).double()
    pro = []
    for t in th:
        cov = torch.bincount(inv, weights=(sa > t).double(), minlength=len(uniq))
        pro.append((cov / size).mean())
    pro = torch.stack(pro)
    area = torch.trapz(pro, fprs)
    return float(area / max_fpr)
