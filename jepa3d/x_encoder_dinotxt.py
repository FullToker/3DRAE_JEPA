"""dino.txt's image tower as the VL-JEPA X-encoder, in place of 3DRAE.

A baseline that asks what language-aligned patch features alone give: there is
no 3D fusion across views here, the only geometry is each token's camera ray.

Input  (as jepa3d.x_encoder.ThreeDRAEXEncoder):
    images : (B, V, 3, H, W) float [0, 1]      cams : (B, V, 25) [K | normalized w2c]
Output :
    tokens : (B, V * P + V, dim)
        P tokens per view: dino.txt's text-aligned patch features (frozen ViT-L/14),
          averaged over pool x pool patches (224 x 308, pool 2: 8 x 11 = 88 per view,
          704 for 8 views), projected, plus an embedding of the Plucker ray through
          the cell centre (first-camera frame) and of the view index;
        V view tokens as in ThreeDRAEXEncoder (mean feature + camera pose + view index).
        Tokens of padded views are a learned pad token.
Trainable: the projections and embeddings. The dino.txt model is frozen.

tune_blocks > 0 (rae.tune_blocks): a copy of the image tower's end is trained too -- its last
`tune_blocks` backbone blocks, the backbone's final norm and dino.txt's own head (2 blocks + norm).
The frozen tower still runs to the end: the scene tokens are built from the copy's features,
`last["features"]` (what jepa3d.pointer matches with the names' text vectors) stays the frozen
tower's, so the text alignment the placeholders start from is not moved. The copy is kept in
evaluation mode (the head has drop path 0.3) and its parameters are named "tuned.*"
(ThreeDRAEJEPA.parameter_groups gives them the Y-encoder's slow learning rate).
"""

import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from jepa3d.x_encoder import unpack_cams, view_counts

PATCH = 14
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class DinoTxtXEncoder(nn.Module):
    def __init__(self, dim: int = 768, pool: int = 2, max_views: int = 32, tune_blocks: int = 0):
        super().__init__()
        from jepa3d.tools.check_teacher_grounding import load_dinotxt
        self.teacher, self.tokenizer = load_dinotxt("cpu")
        self._text = {}   # name -> text vector (cpu), filled on demand
        self.last = None  # set by forward()
        self.teacher.requires_grad_(False)
        self.tuned, self._kept = None, None
        if tune_blocks:
            tower = self.teacher.visual_model
            if tower.patch_token_layer != 1:
                raise ValueError("tune_blocks needs the patch tokens to come from the backbone's last layer")
            vit = getattr(tower.backbone, "model", tower.backbone)   # DINOv2Wrapper holds the ViT in .model
            blocks = list(vit.blocks)
            if getattr(vit, "chunked_blocks", False):   # chunks are padded with nn.Identity in front
                blocks = [b for chunk in vit.blocks for b in chunk if not isinstance(b, nn.Identity)]
            last = blocks[-tune_blocks:]
            self.tuned = nn.ModuleDict({"blocks": nn.ModuleList(copy.deepcopy(b) for b in last),
                                        "norm": copy.deepcopy(vit.norm), "head": copy.deepcopy(tower.head)})
            self.tuned.requires_grad_(True)
            # the frozen tower's tokens on their way into the first copied block
            last[0].register_forward_pre_hook(self._keep)
        self.dim, self.pool, self.max_views = dim, pool, max_views
        with torch.no_grad():
            _, patches = self.teacher.get_visual_class_and_patch_tokens(torch.zeros(1, 3, 2 * PATCH, 2 * PATCH))
        feat_dim = patches.shape[-1]
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

        self.feat_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, dim))
        self.ray_mlp = nn.Sequential(nn.Linear(6, dim), nn.GELU(), nn.Linear(dim, dim))
        self.view_feat_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, dim))
        self.view_pose_mlp = nn.Sequential(nn.Linear(16, dim), nn.GELU(), nn.Linear(dim, dim))
        self.view_index_embed = nn.Embedding(max_views, dim)
        self.token_type_embed = nn.Embedding(2, dim)   # 0 = patch, 1 = view
        self.pad_token = nn.Parameter(torch.zeros(dim))
        for emb in (self.view_index_embed, self.token_type_embed):
            nn.init.normal_(emb.weight, std=0.02)

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        if self.tuned is not None:
            self.tuned.eval()   # no drop path: the same features in training and evaluation
        return self

    def _keep(self, _module, args):
        self._kept = args[0]

    @torch.no_grad()
    def text_vectors(self, names) -> torch.Tensor:
        """Object names -> (N, C) frozen text vectors, the half that is aligned with patch features."""
        new = sorted({n for n in names if n not in self._text})
        device = self.mean.device
        for start in range(0, len(new), 64):
            chunk = new[start:start + 64]
            tokens = self.tokenizer.tokenize([f"a photo of a {n}" for n in chunk]).to(device)
            features = self.teacher.encode_text(tokens).float()
            for name, vector in zip(chunk, features[:, features.shape[-1] // 2:].cpu()):
                self._text[name] = vector
        return torch.stack([self._text[n] for n in names]).to(device)

    def _pooled(self, patches, shape):
        """Patch tokens (B * V, n, C) -> (B, V, h, w, C), averaged over pool x pool patches."""
        B, V, _, height, width = shape
        grid = patches.float().unflatten(1, (height // PATCH, width // PATCH)).permute(0, 3, 1, 2)
        grid = F.avg_pool2d(grid, self.pool)
        return grid.permute(0, 2, 3, 1).unflatten(0, (B, V))

    @torch.no_grad()
    def _features(self, images):
        """(B, V, 3, H, W) -> (B, V, h, w, C) pooled text-aligned patch features of the frozen tower."""
        _, patches = self.teacher.get_visual_class_and_patch_tokens((images.flatten(0, 1) - self.mean) / self.std)
        return self._pooled(patches, images.shape)

    def _tuned_features(self, shape):
        """The same features from the trained copy, continued from the tokens _features left in self._kept."""
        x, self._kept = self._kept, None
        for block in self.tuned["blocks"]:
            # keeps one block's activations at a time: 4 blocks on 256 images would not fit beside the predictor
            x = checkpoint(block, x, use_reentrant=False) if torch.is_grad_enabled() else block(x)
        # backbone order [class, registers, patches], which is also the head's input order
        tokens = self.tuned["head"](self.tuned["norm"](x))
        return self._pooled(tokens[:, self.teacher.visual_model.num_register_tokens + 1:], shape)

    @torch.no_grad()
    def _rays(self, K, w2c, h, w):
        """K (B, V, 3, 3), w2c (B, V, 4, 4) -> Plucker rays (B, V, h * w, 6) through the cell centres."""
        cell = PATCH * self.pool
        v, u = torch.meshgrid((torch.arange(h, device=K.device) + 0.5) * cell,
                              (torch.arange(w, device=K.device) + 0.5) * cell, indexing="ij")
        pixels = torch.stack([u, v, torch.ones_like(u)], dim=-1).reshape(1, 1, -1, 3, 1).float()
        direction = F.normalize(torch.linalg.solve(K[:, :, None], pixels).squeeze(-1), dim=-1)
        rotation_t = w2c[..., :3, :3].transpose(-1, -2)
        direction = (rotation_t[:, :, None] @ direction.unsqueeze(-1)).squeeze(-1)
        centre = -(rotation_t @ w2c[..., :3, 3:]).squeeze(-1)[:, :, None].expand_as(direction)
        return torch.cat([direction, torch.cross(centre, direction, dim=-1)], dim=-1)

    def forward(self, images: torch.Tensor, cams: torch.Tensor) -> torch.Tensor:
        B, V, _, height, width = images.shape
        if V > self.max_views:
            raise ValueError(f"{V} views exceed max_views={self.max_views}")
        counts = view_counts(cams)
        valid = torch.arange(V, device=cams.device)[None] < counts[:, None]            # (B, V)
        K, w2c = (x.float() for x in unpack_cams(cams))
        K = torch.where(valid[..., None, None], K, torch.eye(3, device=K.device))       # padded views: K == 0

        feats = self._features(images)                                                  # (B, V, h, w, C)
        h, w = feats.shape[2:4]
        feats = feats.flatten(2, 3)                                                     # (B, V, P, C)
        index = self.view_index_embed.weight[:V]
        rays = self._rays(K, w2c, h, w)
        # for jepa3d.pointer: the frozen features, which views are real, the rays and the grid of this batch
        self.last = {"features": feats, "valid": valid, "rays": rays, "grid": (h, w)}
        if self.tuned is not None:   # from here on the trained copy's features
            feats = self._tuned_features(images.shape).flatten(2, 3)
        patches = self.feat_proj(feats) + self.ray_mlp(rays) + index[None, :, None]
        patches = torch.where(valid[..., None, None], patches, self.pad_token.to(patches.dtype))
        patches = patches.flatten(1, 2) + self.token_type_embed.weight[0]

        c2w = torch.linalg.inv(w2c)
        scale = K.new_tensor([width, height])
        intr = torch.cat([K[..., [0, 1], [0, 1]] / scale, K[..., [0, 1], [2, 2]] / scale], dim=-1)
        pose = torch.cat([c2w[..., :3, 3], c2w[..., :3, :3].flatten(-2), intr], dim=-1)
        views = self.view_feat_proj(feats.mean(dim=2)) + self.view_pose_mlp(pose) + index
        views = torch.where(valid[..., None], views, self.pad_token.to(views.dtype))
        views = views + self.token_type_embed.weight[1]
        return torch.cat([patches, views.to(patches.dtype)], dim=1)
