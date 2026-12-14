#!/usr/bin/env python3
"""Has a model with hidden_view (jepa3d/hidden_view.py) learned to predict a view it is not given?

On a manifest of scenes the model was not trained on, every row gets one view taken out (not the
first; which one changes with the row's place in the batch) and is asked for the frozen encoder's
feature of every cell of that view. Reported: how often the best cell among the hidden view's own
cells is the right one (chance: 1 / cells), and how often it is the right one or one of its
neighbours, with three inputs:

    real      the row's other views
    shuffled  the scene tokens of the previous row of the batch (another scene; rows whose neighbour
              is the same scene are left out): what the camera rays alone give
    zero      all-zero scene tokens

Output <output>: {"cells", "chance", mode: {"acc", "near_acc", "queries", "rows", "by_view": {index: acc}}}.

Usage (from the main checkout):
    python jepa3d/tools/eval_hidden_view.py --config jepa3d/configs/hidview_v1.yaml \
        --checkpoint experiments/hidview_v1/ckpt/final.pt \
        --manifest experiments/scneg_v1/data/holdout_f8.jsonl --output experiments/hidview_v1/results/hidden_view.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

MODES = ("real", "shuffled", "zero")


@torch.no_grad()
def run(model, loader, mode: str, device, limit: int) -> dict:
    from jepa3d.tools.blind_check import set_mode
    from jepa3d.x_encoder import view_counts

    set_mode(model, mode)
    kept = {}
    model.hidden_view.terms = lambda outputs, feats, select: kept.update(outputs=outputs, feats=feats) or {
        "loss": outputs.sum() * 0.0, "hits": outputs.new_zeros(0)}
    hits, near, by_view, rows_used = [], [], defaultdict(list), 0
    for step, batch in enumerate(loader):
        if limit and rows_used >= limit:
            break
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        hidden = model.hidden_view.choose(view_counts(cams), False)
        grid = model._cell_features(images[:1, 0])[1]
        kept.clear()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(images, cams, batch["query"], batch["target"])
        if not kept:
            continue
        rows = (hidden >= 0).nonzero().flatten()
        pred = F.normalize(model.hidden_view.head(kept["outputs"].float()), dim=-1)          # (b, P, C)
        target = F.layer_norm(kept["feats"].float(), kept["feats"].shape[-1:])
        target = F.normalize(target - target.mean((0, 1), keepdim=True), dim=-1)
        best = (pred @ target.transpose(1, 2)).argmax(-1)                                    # (b, P)
        h, w = grid
        cell = torch.arange(h * w, device=device)[None]
        close = ((best // w - cell // w).abs() <= 1) & ((best % w - cell % w).abs() <= 1)
        scenes = [str(r.get("group_id") or r.get("scene")) for r in batch["rows"]]
        for k, r in enumerate(rows.tolist()):
            if mode == "shuffled" and scenes[r] == scenes[r - 1]:
                continue
            hit = (best[k] == cell[0]).float().mean().item()
            hits.append(hit)
            near.append(close[k].float().mean().item())
            by_view[int(hidden[r])].append(hit)
            rows_used += 1
        if step % 20 == 0:
            print(f"  [{mode}] batch {step}/{len(loader)}, rows {rows_used}", flush=True)
    del model._pool_visual, model.hidden_view.terms
    mean = lambda v: round(sum(v) / max(len(v), 1), 4)
    return {"acc": mean(hits), "near_acc": mean(near), "rows": rows_used, "queries": rows_used * grid[0] * grid[1],
            "cells": grid[0] * grid[1], "by_view": {k: mean(v) for k, v in sorted(by_view.items())}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help='"none": the model as built')
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=2000, help="rows per input (0: all)")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
    from fusion_gv.infer_gvjepa import _load_checkpoint
    from jepa3d.data import build_loader
    from jepa3d.model import build_model_from_config
    from jepa3d.train import load_config

    cfg = load_config(args.config)
    cfg["data"]["delexicalize_eval"] = 0.0
    device = torch.device("cuda")
    model = build_model_from_config(cfg)
    step = None if args.checkpoint == "none" else _load_checkpoint(model, args.checkpoint)
    model.to(device).eval()
    if model.hidden_view is None:
        raise ValueError("the model has no hidden_view")
    model.hide_in_eval = True

    results = {"config": args.config, "checkpoint": args.checkpoint, "step": step, "manifest": args.manifest}
    for mode in MODES:
        loader = build_loader([args.manifest], cfg, args.batch_size, train=False)
        results[mode] = run(model, loader, mode, device, args.limit)
        results["cells"] = results[mode].pop("cells")
        results["chance"] = round(1 / results["cells"], 4)
        print(mode, json.dumps(results[mode]), flush=True)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=1))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
