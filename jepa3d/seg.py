"""Segmentation head on the predictor's output, trained on referring expressions (EmbodiedScan).

Needs the dino.txt X-encoder (jepa3d/x_encoder_dinotxt.py): the predictor's
output at the scene tokens is laid out by view and grid cell (8 x 11 per view),
so no skip connection from the encoder is used to get a spatial map.

Input of the head, both from one predictor pass over [scene tokens | expression]:
    prediction  (B, h)      the mean of the predictor's output over the expression's tokens: the
                            vector the answer is predicted from in a question row
    cells       (B, N, h)   the predictor's output at the N = V * 8 * 11 cell tokens

Head:
    q      = Linear(prediction),  kv = Linear(cells)
    q      = q + cross-attention(q -> kv), then a feed-forward block         x `layers`
             (the attention only gathers information; its scores are not trained on)
    score  = < MLP(q), Linear(kv) > / sqrt(embed) + bias                     one logit per cell

Target, as in fusion_gv's grounding (centre Gaussian, not a strict mask): per view that shows the
object, 1 at the cell holding the centre of the object's projected 2D box, falling off with
sigma = box extent / 6 (in cells, at least 0.5); 0 in views that do not show it.
Loss: CenterNet's modified focal loss (alpha 2, beta 4) over the cells of real views, divided by
the number of centres.

Reported: "hit", the share of rows whose best cell (over all views) lies in the object's box.

Rows (jepa3d/tools/make_seg_manifest.py): images, intrinsics, c2w, query, boxes (per view
[x1, y1, x2, y2] as fractions of the image, or null).
"""

import functools
import json
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset


PATCH = 14


class Reader(nn.Module):
    """One pre-norm block: the query reads the cells (padded views masked), then a feed-forward layer."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_f = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, q, kv, padded):
        q = q + self.attention(self.norm_q(q), kv, kv, key_padding_mask=padded, need_weights=False)[0]
        return q + self.ffn(self.norm_f(q))


class SegHead(nn.Module):
    def __init__(self, dim: int, hidden: int = 512, layers: int = 2, heads: int = 8, embed: int = 256):
        super().__init__()
        self.q_in = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden))
        self.cell_in = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden))
        self.readers = nn.ModuleList(Reader(hidden, heads) for _ in range(layers))
        self.mask_vector = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(),
                                         nn.Linear(hidden, embed))
        self.cell_embed = nn.Linear(hidden, embed)
        # sigmoid(-2.19) = 0.1: the focal loss starts without the weight of all cells being "object"
        self.bias = nn.Parameter(torch.tensor(-2.19))

    def forward(self, prediction: torch.Tensor, cells: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """prediction (B, h), cells (B, N, h), valid (B, N) bool -> logits (B, N)."""
        q, kv = self.q_in(prediction.float())[:, None], self.cell_in(cells.float())
        for reader in self.readers:
            q = reader(q, kv, ~valid)
        vector = self.mask_vector(q)                                            # (B, 1, E)
        return (self.cell_embed(kv) @ vector.transpose(1, 2)).squeeze(-1) / math.sqrt(vector.shape[-1]) + self.bias


def box_targets(boxes, views: int, grid: tuple, min_sigma: float = 0.5):
    """boxes: per view [x1, y1, x2, y2] in fractions of the image, or None.
    -> heat (views, h, w) centre Gaussians with peak exactly 1, inside (views, h, w) bool: the cells
    whose middle lies in the box, and the centre cell."""
    h, w = grid
    ys = torch.arange(h, dtype=torch.float32)[:, None] + 0.5
    xs = torch.arange(w, dtype=torch.float32)[None, :] + 0.5
    heat, inside = torch.zeros(views, h, w), torch.zeros(views, h, w, dtype=torch.bool)
    for v, box in enumerate(boxes[:views]):
        if box is None:
            continue
        x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h       # in cells
        if x2 <= x1 or y2 <= y1:
            continue
        cx = min(max(int((x1 + x2) / 2), 0), w - 1)
        cy = min(max(int((y1 + y2) / 2), 0), h - 1)
        sx, sy = max((x2 - x1) / 6, min_sigma), max((y2 - y1) / 6, min_sigma)
        heat[v] = torch.exp(-((xs - cx - 0.5) ** 2 / (2 * sx ** 2) + (ys - cy - 0.5) ** 2 / (2 * sy ** 2)))
        inside[v] = (xs > x1) & (xs < x2) & (ys > y1) & (ys < y2)
        inside[v, cy, cx] = True
    return heat, inside


def focal_loss(logits, heat, valid, alpha: float = 2.0, beta: float = 4.0, eps: float = 1e-4) -> torch.Tensor:
    """fusion_gv.gvjepa_trainer.modified_focal_loss over the cells of real views.
    logits, heat (B, V, h, w); valid (B, V) bool."""
    p = torch.sigmoid(logits.float()).clamp(eps, 1 - eps)
    centre = heat.eq(1.0).float()
    real = valid[..., None, None].float()
    positive = -torch.log(p) * (1 - p).pow(alpha) * centre
    negative = -torch.log(1 - p) * p.pow(alpha) * (1 - heat).pow(beta) * (1 - centre)
    return ((positive + negative) * real).sum() / (centre * real).sum().clamp_min(1.0)


@torch.no_grad()
def hits(logits, inside, valid) -> dict:
    """Per row: "hit" the best cell over all real views lies in the object's box; "chance" the share of
    such cells; "view_hit" the best cell is in a view that shows the object. logits (B, V, h, w)."""
    B = logits.shape[0]
    real = valid[..., None, None].expand_as(logits)
    best = logits.float().masked_fill(~real, float("-inf")).flatten(1).argmax(1)
    rows = torch.arange(B, device=logits.device)
    shown = inside.flatten(2).any(-1)                                           # (B, V)
    per_view = logits.shape[2] * logits.shape[3]
    return {"hit": inside.flatten(1)[rows, best].float(),
            "chance": (inside & real).flatten(1).sum(1) / real.flatten(1).sum(1).clamp_min(1),
            "view_hit": shown[rows, best // per_view].float(),
            "has": shown.any(1)}


class SegDataset(Dataset):
    def __init__(self, manifest_path: str, max_views: int | None = None):
        self.path, self.max_views = manifest_path, max_views
        self.offsets = []
        with open(manifest_path, "rb") as f:
            position = 0
            for line in f:
                self.offsets.append(position)
                position += len(line)

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, idx: int) -> dict:
        with open(self.path, "rb") as f:
            f.seek(self.offsets[idx])
            row = json.loads(f.readline())
        n = len(row["images"]) if self.max_views is None else min(self.max_views, len(row["images"]))
        return {"image_paths": row["images"][:n], "intrinsics": row["intrinsics"][:n], "c2w": row["c2w"][:n],
                "query": row["query"], "boxes": row["boxes"][:n], "row": {k: row.get(k) for k in ("scene", "object")}}


def seg_collate(batch, image_size=(224, 308), grid=(8, 11)) -> dict:
    from jepa3d.data import load_views
    from jepa3d.x_encoder import CAM_DIM
    V = max(len(s["image_paths"]) for s in batch)
    images = torch.zeros(len(batch), V, 3, *image_size)
    cams = torch.zeros(len(batch), V, CAM_DIM)
    cams[..., 9:] = torch.eye(4).flatten()   # padded views: K = 0, w2c = I (jepa3d.data.spar3d_collate)
    heat, inside = torch.zeros(len(batch), V, *grid), torch.zeros(len(batch), V, *grid, dtype=torch.bool)
    for i, sample in enumerate(batch):
        imgs, K, w2c = load_views(sample, image_size)
        n = len(imgs)
        images[i, :n] = imgs.clamp(0, 1)
        cams[i, :n, :9] = K.flatten(1)
        cams[i, :n, 9:] = w2c.flatten(1)
        heat[i, :n], inside[i, :n] = box_targets(sample["boxes"], n, grid)
    return {"images_vggt": images, "images_jepa": cams, "query": [s["query"] for s in batch],
            "heat": heat, "inside": inside, "rows": [s["row"] for s in batch]}


def grid_of(cfg: dict) -> tuple:
    cell = PATCH * (cfg.get("rae") or {}).get("pool", 2)
    height, width = cfg["data"]["image_size"]
    return height // cell, width // cell


def build_seg_loader(manifests, cfg: dict, batch_size: int, train: bool = True, limit: int = 0) -> DataLoader:
    dcfg = cfg["data"]
    datasets = [SegDataset(p, dcfg.get("max_views")) for p in manifests]
    ds = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    if not train:   # the manifest is ordered by scene: a fixed mix, so that the first rows are not one scene's
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0)).tolist()
        ds = Subset(ds, order[:limit] if limit else order)
    elif limit:
        ds = Subset(ds, range(min(limit, len(ds))))
    workers = dcfg.get("seg_num_workers", 4) if train else dcfg.get("val_num_workers", 2)
    kwargs = {"batch_size": batch_size, "shuffle": train, "drop_last": train, "num_workers": workers,
              "pin_memory": dcfg.get("pin_memory", True),
              "collate_fn": functools.partial(seg_collate, image_size=tuple(dcfg["image_size"]), grid=grid_of(cfg))}
    if workers > 0 and train:
        kwargs["persistent_workers"] = dcfg.get("persistent_workers", True)
        kwargs["prefetch_factor"] = dcfg.get("prefetch_factor", 2)
    return DataLoader(ds, **kwargs)
