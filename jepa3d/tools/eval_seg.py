#!/usr/bin/env python3
"""Does the segmentation head (jepa3d/seg.py) find the object a referring expression names?

Rows of jepa3d/tools/make_seg_manifest.py from scenes the model was not trained on. Per row the head's
best cell over all views is scored against the object's projected 2D box:

    hit        the best cell lies in the box (a cell counts if its middle is in the box; the cell
               holding the box centre always counts)
    view_hit   the best cell is in a view that shows the object
    chance     the share of the row's cells that would be a hit

Controls:
    real             the row's own expression
    other_expression the expression of the previous row of the batch, scored against this row's object
                     (rows whose neighbour names the same scene are left out): what the head finds
                     without being told what to look for, e.g. the largest or most central object

Output <output>.json: {"rows", "real": {...}, "other_expression": {...},
                       "by_views": {views showing the object: {"rows", "hit", "chance"}}}.

Usage:
    python jepa3d/tools/eval_seg.py --config jepa3d/configs/segground_v1_ans.yaml \
        --checkpoint experiments/segground_v1_ans/ckpt/final.pt \
        --manifest experiments/segground_v1/data/ground_holdout.jsonl \
        --output experiments/segground_v1_ans/results/seg_final.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
from fusion_gv.infer_gvjepa import _load_checkpoint
from jepa3d.model import build_model_from_config
from jepa3d.seg import build_seg_loader, focal_loss, hits
from jepa3d.train import load_config


def mean(values) -> float:
    return sum(values) / max(len(values), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="the first N rows")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["data"]["val_num_workers"] = args.num_workers
    device = torch.device("cuda")
    model = build_model_from_config(cfg)
    step = _load_checkpoint(model, args.checkpoint)
    model.to(device).eval()

    loader = build_seg_loader([args.manifest], cfg, args.batch_size, train=False, limit=args.limit)
    log = {"real": defaultdict(list), "other_expression": defaultdict(list)}
    by_views = defaultdict(lambda: defaultdict(list))
    for batch in loader:
        images, cams = batch["images_vggt"].to(device), batch["images_jepa"].to(device)
        heat, inside = batch["heat"].to(device), batch["inside"].to(device)
        valid = cams[..., :9].abs().sum(-1) > 0
        scenes = [row["scene"] for row in batch["rows"]]
        for mode in log:
            queries = batch["query"] if mode == "real" else batch["query"][-1:] + batch["query"][:-1]
            use = torch.ones(len(scenes), dtype=torch.bool, device=device)
            if mode != "real":
                use = torch.tensor([scenes[i] != scenes[i - 1] for i in range(len(scenes))], device=device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(images, cams, queries, mode="seg")["seg_logits"].float()
            scores = hits(logits, inside, valid)
            use &= scores["has"]
            for key in ("hit", "view_hit", "chance"):
                log[mode][key] += scores[key][use].tolist()
            if mode == "real":
                log[mode]["loss"].append(focal_loss(logits, heat, valid).item())
                shown = inside.flatten(2).any(-1).sum(1)
                for n, hit, chance in zip(shown[use].tolist(), scores["hit"][use].tolist(), scores["chance"][use].tolist()):
                    by_views[n]["hit"].append(hit)
                    by_views[n]["chance"].append(chance)

    result = {"checkpoint": args.checkpoint, "step": step, "manifest": args.manifest,
              **{mode: {"rows": len(values["hit"]), **{k: mean(v) for k, v in values.items()}} for mode, values in log.items()},
              "by_views": {str(n): {"rows": len(v["hit"]), "hit": mean(v["hit"]), "chance": mean(v["chance"])}
                           for n, v in sorted(by_views.items())}}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
