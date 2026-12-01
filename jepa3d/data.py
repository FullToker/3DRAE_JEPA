"""Posed SPAR dataset + collate for the 3DRAE X-encoder.

Rows come from jepa3d/tools/make_spar_manifest.py (unique images with
"intrinsics" and "c2w"). Camera preprocessing follows 3DRAE's training
pipeline: world frame moved to the first view, translations rescaled so the
farthest camera centre sits at distance 1.

The batch keeps fusion_gv's key names so GVJEPATrainer runs unchanged:
    images_vggt -> images (B, V, 3, H, W) in [0, 1]
    images_jepa -> cams   (B, V, 25), see jepa3d.x_encoder
"""

import functools
import json
import zlib
import random
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Subset

from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
from fusion_gv.gvjepa_trainer import GVJEPADataset
from jepa3d.answer import short_answer
from jepa3d.balance import KINDS, answer_class, numeric_target, type_key
from jepa3d.delex import delexicalize
from jepa3d.ground import collate_ground, ground_of, load_objects
from jepa3d.oracle import oracle_slots
from jepa3d.slots import collate_slots
from jepa3d.x_encoder import CAM_DIM
from utils.camera import resize_intrinsics


class PosedSparDataset(GVJEPADataset):
    """mask_key: row field passed on as "group_id". GVJEPATrainer masks
    off-diagonal InfoNCE pairs with equal group_id, so "answer_key" keeps
    same-answer rows from being each other's negatives (manifests from
    jepa3d/tools/sample_*.py); "group_id" masks same-scene pairs instead.

    num_negatives: how many of the row's "negatives" (same-question wrong
    answers, jepa3d/tools/add_hard_negatives.py) to pass on: 0 none, k > 0 a
    random k per draw, -1 all."""

    def __init__(self, manifest_path, max_views: int | None = None, mask_key: str = "group_id",
                 num_negatives: int = 0, answer_weights: dict | None = None, delexicalize: float = 0.0,
                 fixed: bool = False, ground_objects: str | None = None, short_answers: bool = False):
        super().__init__(manifest_path, num_frames=None)
        self.max_views = max_views
        self.mask_key = mask_key
        self.num_negatives = num_negatives
        self.answer_weights = answer_weights or {}   # {type: {answer class: weight}}, jepa3d/balance.py
        self.delexicalize = delexicalize   # share of rows whose object names become "object A" (jepa3d/delex.py)
        self.fixed = fixed                 # evaluation: the same rows and letters on every pass
        # true object centres of the scenes (jepa3d/tools/build_ground_labels.py) for the rows' "ground" labels
        self.objects = load_objects(ground_objects) if ground_objects else None
        # the answer in its short form with its own wrong answers (jepa3d/answer.py), for the answer token
        self.short_answers = short_answers

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self._read_row(idx)
        weight = self.answer_weights.get(type_key(row), {}).get(answer_class(row), 1.0)   # of the original answer
        if self.delexicalize > 0:
            rng = random.Random(zlib.crc32(f"{idx}:{row.get('query')}".encode())) if self.fixed else random
            if rng.random() < self.delexicalize:
                row = delexicalize(row, rng)
        n = len(row["images"]) if self.max_views is None else self.max_views
        negatives = (row.get("negatives") or []) if self.num_negatives else []
        if 0 < self.num_negatives < len(negatives):
            negatives = random.sample(negatives, self.num_negatives)
        short, short_negatives = (short_answer(row) if self.short_answers else None) or (None, [])
        if 0 < self.num_negatives < len(short_negatives):
            short_negatives = random.sample(short_negatives, self.num_negatives)
        return {
            "short": short,
            "short_negatives": short_negatives if self.num_negatives else [],
            "image_paths": row["images"][:n],
            "intrinsics": row["intrinsics"][:n],
            "c2w": row["c2w"][:n],
            "query": row.get("query", ""),
            "target": row["target"],
            "group_id": row.get(self.mask_key),
            "negatives": negatives,
            "weight": weight,
            "row": row,
            "ground": ground_of(row, self.objects, row["c2w"][:n], self.fixed) if self.objects else None,
        }


def normalize_cameras(c2w: torch.Tensor) -> torch.Tensor:
    """c2w (S, 4, 4) -> w2c (S, 4, 4), first view = identity, max centre distance = 1."""
    w2c = torch.linalg.inv(c2w)
    w2c = w2c @ c2w[0]
    centers = torch.linalg.inv(w2c)[:, :3, 3]
    scale = centers.norm(dim=-1).max()
    if scale > 1e-6:
        w2c[:, :3, 3] /= scale
    return w2c


def load_views(sample, image_size):
    height, width = image_size
    images, Ks = [], []
    for path, K in zip(sample["image_paths"], sample["intrinsics"]):
        with Image.open(path) as image:
            source = (image.height, image.width)   # K refers to the stored resolution
            image.draft("RGB", (width, height))     # JPEG DCT downscale, never below the target size
            image = image.convert("RGB").resize((width, height), Image.BICUBIC)
        images.append(torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1))
        Ks.append(resize_intrinsics(torch.tensor(K, dtype=torch.float64), source, image_size))
    w2c = normalize_cameras(torch.tensor(sample["c2w"], dtype=torch.float64))
    return torch.stack(images), torch.stack(Ks).float(), w2c.float()


def collate_numeric(rows) -> dict:
    targets = [numeric_target(row) for row in rows]
    return {"kind": torch.tensor([KINDS.index(t[0]) if t else -1 for t in targets]),
            "value": torch.tensor([t[1] if t else 1.0 for t in targets], dtype=torch.float32)}


def spar3d_collate(batch: List[Dict[str, Any]], image_size=(224, 308), oracle: bool = False,
                   load_images: bool = True) -> Dict[str, Any]:
    """oracle: the batch's "slots" are the true positions of its labelled names (jepa3d/oracle.py).
    load_images=False: one black view per row, no file is opened (models with rae.blind)."""
    V = max(len(s["image_paths"]) for s in batch) if load_images else 1
    images = torch.zeros(len(batch), V, 3, *image_size)
    cams = torch.zeros(len(batch), V, CAM_DIM)
    cams[..., 9:] = torch.eye(4).flatten()   # padded slots: K = 0, w2c = I
    ground = collate_ground([s.get("ground") for s in batch])
    for i, sample in enumerate(batch if load_images else []):
        imgs, K, w2c = load_views(sample, image_size)
        n = len(imgs)
        images[i, :n] = imgs.clamp(0, 1)
        cams[i, :n, :9] = K.flatten(1)
        cams[i, :n, 9:] = w2c.flatten(1)
    return {
        "images_vggt": images,
        "images_jepa": cams,
        "query": [s["query"] for s in batch],
        "target": [s["target"] for s in batch],
        "boxes": [None] * len(batch),
        "group_id": [s["group_id"] for s in batch],
        "negatives": [s["negatives"] for s in batch],
        "rows": [s["row"] for s in batch],
        # short answers (jepa3d/answer.py): None for a row without one, and without data.short_answers
        "short": [s.get("short") for s in batch],
        "short_negatives": [s.get("short_negatives") or [] for s in batch],
        # inverse answer-frequency weight of each row (1 without a weight table)
        "weight": torch.tensor([s.get("weight", 1.0) for s in batch], dtype=torch.float32),
        # numeric answers (jepa3d/balance.py): kind index into KINDS (-1: not numeric) and the value
        "numeric": collate_numeric([s["row"] for s in batch]),
        # object slots of the questions (jepa3d/slots.py); None when the manifest has none
        "slots": oracle_slots(ground) if oracle else collate_slots([s["row"] for s in batch]),
        # true positions of the named objects (jepa3d/ground.py); None when no row of the batch has a label
        "ground": ground,
    }


def build_loader(manifests, cfg: dict, batch_size: int, train: bool = True, limit: int = 0) -> DataLoader:
    dcfg = cfg["data"]
    k = dcfg.get("num_negatives", 0)
    k = k if train or not k else -1   # training samples k per draw, validation scores all
    weights = None
    if train and dcfg.get("answer_weights"):   # table of jepa3d/balance.py; evaluation is never weighted
        with open(dcfg["answer_weights"]) as f:
            weights = json.load(f)["weights"]
    # data.delexicalize: share of training rows; data.delexicalize_eval: of evaluation rows (set by the tools)
    share = dcfg.get("delexicalize", 0.0) if train else dcfg.get("delexicalize_eval", 0.0)
    datasets = [PosedSparDataset(p, dcfg.get("max_views"), dcfg.get("mask_key", "group_id"), k, weights, share,
                                 fixed=not train, ground_objects=dcfg.get("ground_objects"),
                                 short_answers=dcfg.get("short_answers", False)) for p in manifests]
    ds = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    if limit:
        ds = Subset(ds, range(min(limit, len(ds))))
    num_workers = dcfg.get("num_workers" if train else "val_num_workers", 4 if train else 2)
    kwargs = {
        "batch_size": batch_size,
        "shuffle": train,
        "drop_last": train,
        "num_workers": num_workers,
        "pin_memory": dcfg.get("pin_memory", True),
        "collate_fn": functools.partial(spar3d_collate, image_size=tuple(dcfg["image_size"]),
                                        oracle=dcfg.get("oracle_slots", False),
                                        load_images=dcfg.get("load_images", True)),
    }
    if num_workers > 0 and train:
        kwargs["persistent_workers"] = dcfg.get("persistent_workers", True)
        kwargs["prefetch_factor"] = dcfg.get("prefetch_factor", 2)
    return DataLoader(ds, **kwargs)
