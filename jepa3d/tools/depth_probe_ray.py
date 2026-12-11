#!/usr/bin/env python3
"""Is an object's depth in the frozen model's scene tokens? A ray-prompted attention probe.

jepa3d/tools/depth_probe.py reads the scene token of the cell that shows the object; 3DRAE's scene
tokens have no cells (N latents shared by all views), so that probe only fits the dino.txt encoder.
This one fits every encoder: for each labelled object name that some view shows, the query is the ray
through the object's centre in its first visible view (direction and camera centre, first view's
frame), a small cross-attention probe reads the scene tokens of one predictor layer (layer 0 = the
predictor's input, i.e. the encoder's output after the projection) and predicts the distance of the
centre from that camera. The model is frozen; one probe per layer is trained on training scenes while
the model runs, and tested on the holdout scenes.

    real     the row's own scene tokens
    floor    the scene tokens of another row of the batch (another scene): what the ray alone gives
    baseline the training targets' median

Output <output>.json: {"names", "scenes", "scene_tokens", "probes": {layer: {"real" | "floor":
{"median_m", "mean_m", "r2"}, "baseline": {...}}}}. Errors in metres.

Usage (from the main checkout):
    python jepa3d/tools/depth_probe_ray.py --config jepa3d/configs/hardneg_v1.yaml \
        --checkpoint experiments/hardneg_v1/ckpt/final.pt \
        --train-manifest experiments/objptr_v1/data/train_f8.jsonl \
        --test-manifest experiments/objptr_v1/data/holdout_f8.jsonl \
        --ground-objects experiments/objptr_v1/data/scene_objects.json \
        --output experiments/depth_probe/results/ray_hardneg_v1
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

from jepa3d.tools.depth_probe import pick_rows


class RayProbe(nn.Module):
    """Scene tokens (n, T, h) + ray query (n, 6) -> distance (n,)."""

    def __init__(self, hidden: int, width: int = 256, heads: int = 4, blocks: int = 2, bands: int = 6):
        super().__init__()
        self.register_buffer("freq", 2.0 ** torch.arange(bands) * math.pi)
        self.tokens = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.query = nn.Sequential(nn.Linear(6 * (2 * bands + 1), width), nn.GELU(), nn.Linear(width, width))
        self.attn = nn.ModuleList(nn.MultiheadAttention(width, heads, batch_first=True) for _ in range(blocks))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(2 * blocks))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
                                 for _ in range(blocks))
        self.head = nn.Linear(width, 1)

    def forward(self, tokens, ray):
        angles = ray[..., None] * self.freq
        q = self.query(torch.cat([ray, angles.sin().flatten(1), angles.cos().flatten(1)], dim=-1))[:, None]
        memory = self.tokens(tokens)
        for k, (attn, mlp) in enumerate(zip(self.attn, self.mlp)):
            q = q + attn(self.norm[2 * k](q), memory, memory, need_weights=False)[0]
            q = q + mlp(self.norm[2 * k + 1](q))
        return self.head(q[:, 0]).squeeze(-1)


class SceneTaps:
    """The scene part (B, T, h) of the hidden states at the wanted predictor layers (0 = input)."""

    def __init__(self, model, layers):
        self.states, self.count = {}, None
        blocks = model.predictor.layers
        if 0 in layers:
            blocks[0].register_forward_pre_hook(
                lambda _m, args, kwargs: self._keep(0, args[0] if args else kwargs["hidden_states"]), with_kwargs=True)
        for k, block in enumerate(blocks, start=1):
            if k in layers:
                block.register_forward_hook(
                    lambda _m, _a, out, k=k: self._keep(k, out[0] if isinstance(out, tuple) else out))
        pool = model._pool_visual   # the instance's (blind_check.set_mode's wrapper)

        def counted(images, cams, batch_size):
            tokens, frames = pool(images, cams, batch_size)
            self.count = tokens.shape[1]
            return tokens, frames

        model._pool_visual = counted

    def _keep(self, layer, hidden):
        self.states[layer] = hidden[:, :self.count].detach().float()   # the scene tokens come first


def names_of(batch, cams, image_size, device):
    """The batch's labelled names with a visible view -> row (n,), ray (n, 6), depth (n,) in scene units,
    scale (n,), group [n]; None without one. Ray: unit direction through the centre's pixel in the first
    visible view, and that camera's centre, both in the first view's frame."""
    ground = batch.get("ground")
    if ground is None:
        return None
    height, width = image_size
    counts = (cams[..., 0] > 0).sum(1).tolist()
    K = cams[..., :9].float().unflatten(-1, (3, 3))
    w2c = cams[..., 9:].float().unflatten(-1, (4, 4))
    rotation = w2c[..., :3, :3]
    centres = -(rotation.transpose(-1, -2) @ w2c[..., :3, 3:]).squeeze(-1)   # (B, V, 3)
    rows, rays, depth, scale, group = [], [], [], [], []
    for g, r in enumerate(ground["row"].tolist()):
        seen = [v for v in ground["views"][g] or [] if v[3] == 1 and v[0] < counts[r]]
        if not seen:
            continue
        view, u, v, _ = seen[0]
        pixel = torch.tensor([u * width, v * height, 1.0], device=device)
        direction = rotation[r, view].T @ torch.linalg.solve(K[r, view], pixel)
        target = ground["target"][g].to(device).float()
        rows.append(r)
        rays.append(torch.cat([direction / direction.norm(), centres[r, view]]))
        depth.append((target - centres[r, view]).norm())
        scale.append(float(ground["scale"][g]))
        group.append(str(batch["rows"][r].get("group_id") or batch["rows"][r].get("scene")))
    if not rows:
        return None
    return {"row": torch.tensor(rows, device=device), "ray": torch.stack(rays), "depth": torch.stack(depth),
            "scale": torch.tensor(scale, device=device), "group": group}


def other_scene(names, batch_size):
    """For the floor: the next row of the batch whose scene is not the name's own -> row (n,), kept (n,)."""
    scene = [None] * batch_size
    for r, g in zip(names["row"].tolist(), names["group"]):
        scene[r] = g
    rows, kept = [], []
    for r, g in zip(names["row"].tolist(), names["group"]):
        choice = next(((r + step) % batch_size for step in range(1, batch_size)
                       if scene[(r + step) % batch_size] not in (None, g)), None)
        rows.append(r if choice is None else choice)
        kept.append(choice is not None)
    device = names["row"].device
    return torch.tensor(rows, device=device), torch.tensor(kept, device=device)


def batches(model, taps, loader, cfg, device):
    from jepa3d.tools.blind_check import slots_of

    with_slots = model.pointers is not None or model.object_tokens is not None
    for batch in loader:
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        names = names_of(batch, cams, cfg["data"]["image_size"], device)
        if names is None:
            continue
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch) if with_slots else None,
                                    ground=batch.get("ground") if with_slots else None)
        yield names, len(batch["rows"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--ground-objects", required=True)
    parser.add_argument("--output", required=True, help="path prefix of the result file")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 2, 4, 8])
    parser.add_argument("--train-rows", type=int, default=12000)
    parser.add_argument("--test-rows", type=int, default=0, help="0: all labelled rows")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
    from fusion_gv.infer_gvjepa import _load_checkpoint
    from jepa3d.data import build_loader
    from jepa3d.model import build_model_from_config
    from jepa3d.tools.blind_check import set_mode
    from jepa3d.train import load_config

    cfg = load_config(args.config)
    cfg["data"]["val_num_workers"] = args.num_workers
    cfg["data"]["delexicalize_eval"] = 0.0
    cfg["data"]["ground_objects"] = args.ground_objects
    device = torch.device("cuda")
    torch.manual_seed(0)
    model = build_model_from_config(cfg)
    step = _load_checkpoint(model, args.checkpoint)
    model.to(device).eval().requires_grad_(False)
    if model.pointers is not None:
        model.keep_pointer_scores = False
    set_mode(model, "real")
    taps = SceneTaps(model, set(args.layers))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    subsets = {}
    for name, path, wanted in (("train", args.train_manifest, args.train_rows), ("test", args.test_manifest, args.test_rows)):
        subsets[name] = output.with_name(f"{output.name}.{name}.rows.jsonl")
        print(f"[{name}] {pick_rows(path, wanted, subsets[name])} rows of {path}", flush=True)
    loaders = {name: build_loader([str(path)], cfg, args.batch_size, train=False) for name, path in subsets.items()}

    hidden = model.predictor.hidden_size
    probes = nn.ModuleDict({f"{kind}{layer}": RayProbe(hidden) for layer in args.layers for kind in ("real", "floor")}).to(device)
    optimizer = torch.optim.AdamW(probes.parameters(), lr=args.lr, weight_decay=1e-2)
    total = args.epochs * len(loaders["train"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=total, pct_start=0.05)

    seen, train_depth, train_groups, updates = 0, [], set(), 0
    for epoch in range(args.epochs):
        probes.train()
        running = {key: 0.0 for key in probes}
        count = 0
        for names, size in batches(model, taps, loaders["train"], cfg, device):
            other, kept = other_scene(names, size)
            loss = 0.0
            for layer in args.layers:
                states = taps.states[layer]
                real = nn.functional.smooth_l1_loss(probes[f"real{layer}"](states[names["row"]], names["ray"]), names["depth"], beta=0.1)
                loss = loss + real
                running[f"real{layer}"] += float(real)
                if kept.any():
                    floor = nn.functional.smooth_l1_loss(
                        probes[f"floor{layer}"](states[other[kept]], names["ray"][kept]), names["depth"][kept], beta=0.1)
                    loss = loss + floor
                    running[f"floor{layer}"] += float(floor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if updates < total:
                schedule.step()
            updates += 1
            count += 1
            if epoch == 0:
                train_depth.append(names["depth"].cpu())
                train_groups.update(names["group"])
                seen += len(names["group"])
            if count % 100 == 0:
                print(f"  epoch {epoch} batch {count}/{len(loaders['train'])} "
                      + " ".join(f"{k} {v / count:.4f}" for k, v in running.items()), flush=True)
        print(f"[epoch {epoch}] " + " ".join(f"{k} {v / max(count, 1):.4f}" for k, v in running.items()), flush=True)

    median = torch.cat(train_depth).median().to(device)
    probes.eval()
    preds = {key: [] for key in probes}
    truth, scales, floor_kept, test_groups = [], [], [], set()
    for names, size in batches(model, taps, loaders["test"], cfg, device):
        other, kept = other_scene(names, size)
        with torch.no_grad():
            for layer in args.layers:
                states = taps.states[layer]
                preds[f"real{layer}"].append(probes[f"real{layer}"](states[names["row"]], names["ray"]))
                preds[f"floor{layer}"].append(probes[f"floor{layer}"](states[other], names["ray"]))
        truth.append(names["depth"])
        scales.append(names["scale"])
        floor_kept.append(kept)
        test_groups.update(names["group"])
    truth, scales, floor_kept = torch.cat(truth), torch.cat(scales), torch.cat(floor_kept)

    def score(pred, keep=None):
        keep = torch.ones_like(truth, dtype=torch.bool) if keep is None else keep
        error = (pred[keep] - truth[keep]).abs() * scales[keep]
        r2 = 1 - float(((pred[keep] - truth[keep]) ** 2).sum() / ((truth[keep] - truth[keep].mean()) ** 2).sum())
        return {"median_m": round(float(error.median()), 3), "mean_m": round(float(error.mean()), 3), "r2": round(r2, 3)}

    results = {"config": args.config, "checkpoint": args.checkpoint, "step": step,
               "names": {"train": seen, "test": len(truth)},
               "scenes": {"train": len(train_groups), "test": len(test_groups)},
               "scenes_in_both": len(train_groups & test_groups), "scene_tokens": taps.count,
               "epochs": args.epochs, "probes": {}}
    for layer in args.layers:
        results["probes"][str(layer)] = {"real": score(torch.cat(preds[f"real{layer}"])),
                                         "floor": score(torch.cat(preds[f"floor{layer}"]), floor_kept),
                                         "baseline": score(median.expand_as(truth))}
        print(f"layer {layer}: {results['probes'][str(layer)]}", flush=True)
    for path in subsets.values():
        path.unlink()
    output.with_name(output.name + ".json").write_text(json.dumps(results, indent=1))
    print(f"wrote {output}.json")


if __name__ == "__main__":
    main()
