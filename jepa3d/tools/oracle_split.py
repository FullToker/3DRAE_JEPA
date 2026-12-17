#!/usr/bin/env python3
"""E1: which part of the direction has a checkpoint learned, front / back or left / right?

Several E1 runs lower their loss from 0.91 to 0.85 while the accuracy stays at the answer prior. This script
splits the answer of the 4-option questions into its two halves and reads both from the option probabilities:
    front_back_auc  P(back-left) + P(back-right) as a score for "the answer is a back one"
    left_right_auc  P(left) against P(right) as a score for "the answer is a right one" (2, 3 and 4 options)
0.5 = not known, 1 = known. front_back needs only how far the directions stand -> face and stand -> target
are apart (the same when the scene is mirrored); left_right needs the turning sense.

Usage (from the repo root):
    python jepa3d/tools/oracle_split.py --run <name>=<yaml>=<pt> [...] --holdout <jsonl> --output <json>
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
from fusion_gv.infer_gvjepa import _load_checkpoint
from jepa3d.data import build_loader
from jepa3d.model import build_model_from_config
from jepa3d.oracle import ANSWERS
from jepa3d.tools.blind_check import set_mode, slots_of
from jepa3d.train import load_config


def auc(score, label) -> float:
    score, label = torch.tensor(score).double(), torch.tensor(label).bool()
    pos, neg = score[label], score[~label]
    return ((pos[:, None] > neg).double() + 0.5 * (pos[:, None] == neg).double()).mean().item()


def summarize(rows) -> dict:
    """rows: [(options, answer, {option: probability})]"""
    out = defaultdict(dict)
    side = lambda a: "right" if a.endswith("right") else "left" if a.endswith("left") else None
    for n in (2, 3, 4):
        mine = [r for r in rows if len(r[0]) == n]
        res = out[f"options/{n}"]
        res["rows"] = len(mine)
        res["acc"] = sum(max(p, key=p.get) == a for _, a, p in mine) / len(mine)
        res["loss"] = -sum(torch.tensor(p[a]).clamp_min(1e-9).log().item() for _, a, p in mine) / len(mine)
        total = lambda p, s: sum(v for k, v in p.items() if side(k) == s)
        sided = [r for r in mine if side(r[1])]
        res["left_right_auc"] = auc([total(p, "right") / max(total(p, "right") + total(p, "left"), 1e-9)
                                     for _, _, p in sided], [side(a) == "right" for _, a, _ in sided])
        if n > 2:
            res["front_back_auc"] = auc([sum(v for k, v in p.items() if k.startswith("back")) for _, _, p in mine],
                                        [a.startswith("back") for _, a, _ in mine])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", nargs="+", required=True, help="<name>=<yaml>=<checkpoint>")
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    device, results = torch.device("cuda"), {}
    for run in args.run:
        name, config, checkpoint = run.split("=")
        cfg = load_config(config)
        cfg["data"]["delexicalize_eval"] = 1.0
        model = build_model_from_config(cfg)
        _load_checkpoint(model, checkpoint)
        model.to(device).eval()
        results[name] = {}
        for mode in ("real", "slots_none"):
            set_mode(model, mode)
            rows = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                targets = F.normalize(model.encode_target(list(ANSWERS), device).float(), dim=-1)
                for batch in build_loader([args.holdout], cfg, 32, train=False, limit=0):
                    model.predict_embedding(batch["images_vggt"].to(device), batch["images_jepa"].to(device),
                                            batch["query"], slots=slots_of(model, batch))
                    if getattr(model, "direction_head", None) is not None:
                        logits = model.direction_output.float()
                    else:   # the short answer's embedding target, as in training
                        logits = F.normalize(model.answer_output.float(), dim=-1) @ targets.T / cfg["train"]["temperature"]
                    for row, l in zip(batch["rows"], logits.cpu()):
                        options = list(dict.fromkeys(row.get("options") or []))
                        if row.get("target_short") in ANSWERS and options and all(o in ANSWERS for o in options):
                            p = l[[ANSWERS.index(o) for o in options]].softmax(0).tolist()
                            rows.append((options, row["target_short"], dict(zip(options, p))))
            del model._pool_visual
            results[name][mode] = summarize(rows)
            print(name, mode, json.dumps(results[name][mode]), flush=True)
        del model
        torch.cuda.empty_cache()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
