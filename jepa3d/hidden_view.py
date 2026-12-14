"""Hidden-view feature prediction (config "hidden_view: {enabled: true}", jepa3d/model.py).

A label-free objective in the encoder's own feature space. For a share of the training rows one view
(never the first, whose camera defines the frame) is taken out of the model's input; only its camera is
kept. The frozen encoder's patch features of that view, averaged over pool x pool patches, are the
targets. For `cells` of its cells the predictor gets one query token each, made of nothing but the
Plucker ray through the cell's centre (first-camera frame): "what is seen from here in this
direction?". The token's output, through a small head, must pick the cell's feature among the features
of all hidden cells of the batch (InfoNCE, cosine / temperature). To answer, the scene tokens of the
other views must hold where things are in 3D.

No object names, no 3D labels, no depth: images and cameras only.
"""

import torch
import torch.nn.functional as F
from torch import nn


def pad_camera(cams: torch.Tensor) -> torch.Tensor:
    """The camera of a padded view slot, as jepa3d.data packs it: K = 0, w2c = I."""
    pad = cams.new_zeros(cams.shape[-1])
    pad[9:] = torch.eye(4, device=cams.device, dtype=cams.dtype).flatten()
    return pad


def take_out(images: torch.Tensor, cams: torch.Tensor, counts: torch.Tensor, hidden: torch.Tensor):
    """images (B, V, 3, H, W), cams (B, V, 25), counts (B,) real views, hidden (B,) index of the view to
    take out or -1 -> images and cams without it (later views move up, the freed slot is padding)."""
    B, V = cams.shape[:2]
    slot = torch.arange(V, device=cams.device)[None].expand(B, -1)
    chosen = hidden >= 0
    order = torch.where(chosen[:, None] & (slot >= hidden[:, None]), slot + 1, slot).clamp(max=V - 1)
    rows = torch.arange(B, device=cams.device)[:, None]
    images, cams = images[rows, order], cams[rows, order]
    freed = (counts - 1)[chosen]
    images[chosen, freed] = 0
    cams[chosen, freed] = pad_camera(cams)
    return images, cams


def cell_rays(K: torch.Tensor, w2c: torch.Tensor, h: int, w: int, cell: float) -> torch.Tensor:
    """K (b, 3, 3), w2c (b, 4, 4) -> Plucker rays (b, h * w, 6) through the centres of an h x w grid of
    cells of `cell` pixels, in the frame the cameras are given in."""
    v, u = torch.meshgrid((torch.arange(h, device=K.device) + 0.5) * cell,
                          (torch.arange(w, device=K.device) + 0.5) * cell, indexing="ij")
    pixels = torch.stack([u, v, torch.ones_like(u)], dim=-1).reshape(1, -1, 3, 1).float()
    direction = F.normalize(torch.linalg.solve(K[:, None].float(), pixels).squeeze(-1), dim=-1)
    rotation_t = w2c[:, :3, :3].float().transpose(-1, -2)
    direction = (rotation_t[:, None] @ direction.unsqueeze(-1)).squeeze(-1)
    centre = -(rotation_t @ w2c[:, :3, 3:].float()).squeeze(-1)[:, None].expand_as(direction)
    return torch.cat([direction, torch.cross(centre, direction, dim=-1)], dim=-1)


class HiddenView(nn.Module):
    def __init__(self, width: int, feat_dim: int, cells: int = 48, share: float = 0.5, temperature: float = 0.07):
        super().__init__()
        self.cells, self.share, self.temperature = cells, share, temperature
        self.ray_mlp = nn.Sequential(nn.Linear(6, width), nn.GELU(), nn.Linear(width, width))
        self.type_embed = nn.Parameter(torch.randn(width) * 0.02)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, feat_dim))

    def choose(self, counts: torch.Tensor, training: bool) -> torch.Tensor:
        """counts (B,) -> the view to hide per row, -1 for none. Training: a random later view for a
        random `share` of the rows; evaluation: every row, the view changes with the row's place."""
        B, device = len(counts), counts.device
        later = (counts - 1).clamp_min(1)
        if training:
            hidden = 1 + (torch.rand(B, device=device) * later).long().clamp(max=later - 1)
            use = torch.rand(B, device=device) < self.share
        else:
            hidden = 1 + torch.arange(B, device=device) % later
            use = torch.ones(B, dtype=torch.bool, device=device)
        return torch.where(use & (counts >= 3), hidden, torch.full_like(hidden, -1))

    def queries(self, rays: torch.Tensor, training: bool):
        """rays (b, P, 6) of the hidden views -> query tokens (b, Q, width) and the cells they ask for (b, Q).
        Training asks for `cells` random cells per view, evaluation for all."""
        b, P = rays.shape[:2]
        if training and self.cells < P:
            select = torch.rand(b, P, device=rays.device).argsort(1)[:, :self.cells]
        else:
            select = torch.arange(P, device=rays.device)[None].expand(b, -1)
        picked = rays.gather(1, select[..., None].expand(-1, -1, rays.shape[-1]))
        return self.ray_mlp(picked.to(self.ray_mlp[0].weight.dtype)) + self.type_embed, select

    def zero(self) -> dict:
        """No hidden view in the batch: keep the parameters in the graph."""
        zero = sum(p.sum() for p in self.parameters()) * 0.0
        return {"loss": zero, "hits": zero.detach().new_zeros(0)}

    def terms(self, outputs: torch.Tensor, feats: torch.Tensor, select: torch.Tensor) -> dict:
        """outputs (b, Q, width) the predictor's states at the query tokens, feats (b, P, C) the hidden
        views' frozen cell features, select (b, Q) -> {"loss": InfoNCE over all hidden cells of the batch,
        "hits" (b * Q,): the best cell among the query's own view is the right one}."""
        b, Q = select.shape
        P = feats.shape[1]
        with torch.autocast(device_type=outputs.device.type, enabled=False):
            pred = F.normalize(self.head(outputs.float()), dim=-1)
            target = F.layer_norm(feats.float(), feats.shape[-1:])
            target = F.normalize(target - target.mean((0, 1), keepdim=True), dim=-1)
            logits = pred.flatten(0, 1) @ target.flatten(0, 1).T / self.temperature          # (b * Q, b * P)
            row = torch.arange(b, device=select.device)[:, None]
            loss = F.cross_entropy(logits, (row * P + select).flatten())
            own = logits.view(b, Q, b, P)[row.squeeze(1), :, row.squeeze(1)]                 # (b, Q, P)
            hits = (own.argmax(-1) == select).flatten().float()
        return {"loss": loss, "hits": hits.detach()}
