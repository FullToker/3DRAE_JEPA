"""dino.txt's patch tokens and 3DRAE's scene tokens together as the VL-JEPA X-encoder.

Why: the two encoders were only used apart, and each lacks what the other has.
    dino.txt (jepa3d/x_encoder_dinotxt.py)  tokens laid out by view and cell, aligned with text: the object
        placeholders of jepa3d/pointer.py find their objects among them (71% on unseen scenes). An
        object's depth can hardly be read from them (ray probe: 0.58 m, R2 0.22).
    3DRAE (jepa3d/x_encoder.py)             latent tokens fused over all views, no cells: nothing a
        placeholder could point at, but the object's depth is in them (ray probe: 0.41 m, R2 0.64).
    (jepa3d/tools/depth_probe_ray.py on branch tri_direction, experiments/depth_probe)

Input  (as both encoders):
    images : (B, V, 3, H, W) float [0, 1]      cams : (B, V, 25) [K | normalized w2c]
Output :
    tokens : (B, V * P + V + N + V, dim)
        first DinoTxtXEncoder's output (V * P cell tokens, V view tokens), unchanged and in its
        order, so everything that reads the cells (jepa3d/pointer.py, self.last) works as before;
        then ThreeDRAEXEncoder's output (N latent scene tokens, V view tokens), unchanged.
        8 views of 224 x 308: 704 + 8 + 1024 + 8 = 1744 tokens.
Trainable: what is trainable in the two encoders (projections and embeddings). dino.txt and 3DRAE are frozen.
"""

import torch

from jepa3d.x_encoder import ThreeDRAEXEncoder
from jepa3d.x_encoder_dinotxt import DinoTxtXEncoder


class DinoTxt3DRAEXEncoder(DinoTxtXEncoder):
    def __init__(self, dim: int = 768, pool: int = 2, max_views: int = 32,
                 feature_config: str = "configs/models/dino2_feature.yaml"):
        super().__init__(dim=dim, pool=pool, max_views=max_views)
        self.geometry = ThreeDRAEXEncoder(feature_config=feature_config, max_views=max_views)
        if self.geometry.dim != dim:
            raise ValueError(f"3DRAE's tokens have {self.geometry.dim} dimensions, dim is {dim}")

    def forward(self, images: torch.Tensor, cams: torch.Tensor) -> torch.Tensor:
        cells = super().forward(images, cams)
        return torch.cat([cells, self.geometry(images, cams).to(cells.dtype)], dim=1)
