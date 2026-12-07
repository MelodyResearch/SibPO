"""Per-generation rewards of the compared methods (RLVR-World, EBFT, DiverseGRPO)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

_LPIPS = {}
_DINO = {}


def lpips_model(device):
    if str(device) not in _LPIPS:
        import lpips
        _LPIPS[str(device)] = lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)
    return _LPIPS[str(device)]


@torch.no_grad()
def l1_lpips_reward(gen: torch.Tensor, rec: torch.Tensor, device, skip_first: int = 1) -> torch.Tensor:
    m = lpips_model(device)
    g = gen[:, skip_first:].to(device).float().permute(0, 1, 4, 2, 3) / 127.5 - 1
    r = rec[skip_first:].to(device).float().permute(0, 3, 1, 2) / 127.5 - 1
    B = g.shape[0]
    l1 = (g - r[None]).abs().mean(dim=(2, 3, 4)).mean(1) / 2.0
    lp = torch.stack([m(g[b], r).flatten().mean() for b in range(B)])
    return -(l1 + lp).double().cpu()


def ebft_reward(feat_gen: torch.Tensor, feat_rec: torch.Tensor) -> torch.Tensor:
    G = feat_gen.shape[0]
    align = 2 * feat_gen @ feat_rec
    sim = feat_gen @ feat_gen.T
    div = 2 * (sim.sum(1) - sim.diagonal()) / (G - 1)
    return (align - div).double().cpu()


def dino_model(device, name: str = "facebook/dinov2-base"):
    if str(device) not in _DINO:
        from transformers import AutoImageProcessor, AutoModel
        _DINO[str(device)] = (
            AutoImageProcessor.from_pretrained(name),
            AutoModel.from_pretrained(name).to(device).eval().requires_grad_(False),
        )
    return _DINO[str(device)]


@torch.no_grad()
def video_features_dino(videos: torch.Tensor, device, n_frames: int = 4) -> torch.Tensor:
    """Batched GPU DINOv2 feature extraction (zero CPU round-trip per frame)."""
    _, model = dino_model(device)
    B, T = videos.shape[:2]
    idx = np.linspace(0, T - 1, n_frames).round().astype(int)
    # videos[:, idx]: [B, n_frames, H, W, 3] uint8 -> [B * n_frames, 3, 224, 224] normalised on GPU
    x = videos[:, idx].to(device=device, dtype=torch.float32).permute(0, 1, 4, 2, 3).reshape(B * len(idx), 3, videos.shape[2], videos.shape[3]) / 255.0
    x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = model(pixel_values=(x - mean) / std).pooler_output.view(B, len(idx), -1).mean(1)
    return F.normalize(out, dim=-1)


def spectral_cluster_bonus(feats: torch.Tensor, max_clusters: int = 4) -> torch.Tensor:
    from sklearn.cluster import SpectralClustering

    f = feats.float().cpu().numpy()
    G = len(f)
    aff = np.clip(f @ f.T, 0, None)
    d = aff.sum(1)
    L = np.eye(G) - aff / np.sqrt(np.outer(d, d) + 1e-12)
    ev = np.sort(np.linalg.eigvalsh(L))
    k = int(np.argmax(np.diff(ev[: max_clusters + 1])) + 1)
    k = max(1, min(k, max_clusters))
    if k == 1:
        labels = np.zeros(G, int)
    else:
        labels = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=0).fit_predict(aff + 1e-6)
    sizes = np.bincount(labels)
    return torch.tensor([1.0 / sizes[l] for l in labels], dtype=torch.float64)
