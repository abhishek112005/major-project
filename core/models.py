"""Model classes shared by training and backend: ImageEncoder, FusionMLP, FusionGNN.

Fusion (paper Eq. 1-3): project clinical and image embeddings to d, concatenate, phi -> h,
then per-disease node init psi_k(h), 2 GNN layers over a fixed 3x3 adjacency, per-node readout.
No graph library: plain tensor ops.
"""
import numpy as np
import torch
import torch.nn as nn

from core.graph import NODES, mean_aggregation_weights

IMAGE_EMB_DIM = 1280  # EfficientNet-B0 pooled features


class ImageEncoder(nn.Module):
    """EfficientNet-B0 for DR grade (5 classes). embed() gives the 1280-d pooled features."""

    def __init__(self, pretrained=False, num_classes=5):
        super().__init__()
        import timm  # imported here so core stays light for tabular-only use
        self.net = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.net(x)  # grade logits

    def embed(self, x):
        return self.net.forward_head(self.net.forward_features(x), pre_logits=True)


class _Fusion(nn.Module):
    """Shared front end: modality projections, placeholders, modality dropout, phi."""

    def __init__(self, clin_dim, d=64, dropout=0.2, img_dim=IMAGE_EMB_DIM):
        super().__init__()
        self.d = d
        self.proj_c = nn.Linear(clin_dim, d)
        self.proj_r = nn.Linear(img_dim, d)
        # Learned placeholders used when a modality is missing
        self.ph_c = nn.Parameter(torch.zeros(d))
        self.ph_r = nn.Parameter(torch.zeros(d))
        self.phi = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout))

    def fuse(self, h_c, h_r, has_c=None, has_r=None, p_drop_c=0.0, p_drop_r=0.0):
        """h_c: (B, clin_dim); h_r: (B, 1280) or None. has_* are bool (B,) masks (True = present)."""
        B = h_c.shape[0]
        zc = self.proj_c(h_c)
        zr = self.proj_r(h_r) if h_r is not None else self.ph_r.expand(B, -1)
        keep_c = torch.ones(B, dtype=torch.bool, device=h_c.device) if has_c is None else has_c.clone()
        keep_r = torch.zeros(B, dtype=torch.bool, device=h_c.device) if h_r is None else (
            torch.ones(B, dtype=torch.bool, device=h_c.device) if has_r is None else has_r.clone())
        if self.training and (p_drop_c > 0 or p_drop_r > 0):
            # Modality dropout, never dropping both at once
            u = torch.rand(B, device=h_c.device)
            drop_r = u < p_drop_r
            drop_c = (u >= p_drop_r) & (u < p_drop_r + p_drop_c)
            keep_r &= ~drop_r
            keep_c &= ~drop_c
        zc = torch.where(keep_c[:, None], zc, self.ph_c.expand(B, -1))
        zr = torch.where(keep_r[:, None], zr, self.ph_r.expand(B, -1))
        return self.phi(torch.cat([zc, zr], dim=1))


class FusionMLP(_Fusion):
    """V1 baseline: MLP on the fused embedding, 3 sigmoid outputs (logits returned)."""

    def __init__(self, clin_dim, d=64, dropout=0.2):
        super().__init__(clin_dim, d, dropout)
        self.out = nn.Linear(d, len(NODES))

    def forward(self, h_c, h_r=None, **kw):
        return self.out(self.fuse(h_c, h_r, **kw))  # (B, 3)


class FusionGNN(_Fusion):
    """V2-V5: node init psi_k, 2 message-passing layers, per-node readout.

    h_k' = ReLU( W_s h_k + sum_j alpha_jk * W_m h_j ),  alpha = 1/|N(k)|.
    """

    def __init__(self, clin_dim, adjacency, d=64, dropout=0.2, n_layers=2):
        super().__init__(clin_dim, d, dropout)
        n = len(NODES)
        self.register_buffer("A", torch.as_tensor(np.asarray(adjacency), dtype=torch.float32))
        self.psi = nn.ModuleList([nn.Linear(d, d) for _ in range(n)])
        self.W_s = nn.ModuleList([nn.Linear(d, d) for _ in range(n_layers)])
        self.W_m = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_layers)])
        self.readout = nn.ModuleList([nn.Linear(d, 1) for _ in range(n)])

    @staticmethod
    def _alpha(A):
        """Mean-aggregation weights as a tensor: alpha[j, k] = A[j, k] / in_degree(k)."""
        return torch.as_tensor(mean_aggregation_weights(A.detach().cpu().numpy()), dtype=A.dtype, device=A.device)

    def forward(self, h_c, h_r=None, adjacency=None, **kw):
        """Returns logits (B, 3). `adjacency` overrides the stored one (used for edge masking)."""
        A = self.A if adjacency is None else adjacency
        alpha = self._alpha(A)  # (3, 3)
        h = self.fuse(h_c, h_r, **kw)
        H = torch.stack([psi(h) for psi in self.psi], dim=1)  # (B, 3, d)
        for Ws, Wm in zip(self.W_s, self.W_m):
            msgs = torch.einsum("jk,bjd->bkd", alpha, Wm(H))  # sum over sources j
            H = torch.relu(Ws(H) + msgs)
        return torch.cat([ro(H[:, k]) for k, ro in enumerate(self.readout)], dim=1)

    @torch.no_grad()
    def edge_influence(self, h_c, h_r=None, **kw):
        """Delta_{i->j} = z_j - z_j with edge i->j zeroed at every layer. Returns {(i, j): (B,)}."""
        base = self.forward(h_c, h_r, **kw)
        out = {}
        for i in range(self.A.shape[0]):
            for j in range(self.A.shape[1]):
                if self.A[i, j] > 0:
                    A2 = self.A.clone()
                    A2[i, j] = 0
                    out[(NODES[i], NODES[j])] = base[:, j] - self.forward(h_c, h_r, adjacency=A2, **kw)[:, j]
        return out


def masked_weighted_bce(logits, y, mask, pos_weight):
    """Eq. 3: BCE with per-disease positive weight omega_k, ignoring missing labels (mask=0)."""
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, torch.nan_to_num(y), reduction="none", pos_weight=pos_weight)
    return (bce * mask).sum() / mask.sum().clamp(min=1)
