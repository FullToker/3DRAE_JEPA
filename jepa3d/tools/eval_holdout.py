#!/usr/bin/env python3
"""Multiple-choice accuracy on the scene holdout, with real / shuffled / zero scene tokens.

Holdout rows come from jepa3d/tools/add_hard_negatives.py. Each row is scored
in two answer formats:

    long   target sentence vs its "negatives" (same question, wrong answer)
    short  the short answer vs its wrong short answers (jepa3d/answer.py: VSI-590K options, SPAR
           orders and relation words)

A model with an answer token (jepa3d/answer.py) is scored as it was trained: "long" by the mean over
the question tokens, "short" by the answer token. "short_pooled" and "long_token" are the two other
pairings, for reference. On the --eval manifests (VSI-Bench, short options) the answer token gives
the manifest's entry and the mean over the question tokens "<manifest>_pooled".

and with three visual inputs (jepa3d/tools/blind_check.py): "real", "shuffled"
(each query sees another row's scene) and "zero". The gap real - shuffled is
what the images contribute; "chance" is the mean of 1 / candidates.
--eval manifests (VSI-Bench) are scored as in blind_check.py. A model with
object slots is also scored with swapped slots, without slots and with
nothing of the row's own images (blind_check.SLOT_MODES). A model with a
GroundHead (jepa3d/ground.py) also reports, per visual input, how well it
locates the holdout's labelled names ("ground": median error in metres and
how often it picks the right object of the scene). A model with object
pointers (jepa3d/pointer.py) reports "pointer": per supervised layer how often
the placeholder's best cell is on the object and the distance of that cell's
ray from the object, next to the untrained choice ("init"), over all labelled
names and split by whether the untrained choice was right. --checkpoint none
scores the model as built (the untrained choice needs no training).

Usage (from the repo root):
    python jepa3d/tools/eval_holdout.py --config <yaml> --checkpoint <pt> \
        --holdout experiments/hardneg_v1/data/holdout_f8.jsonl \
        --eval data/vsibench_test_posed_f8.jsonl --output <metrics.json>
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
from fusion_gv.infer_gvjepa import _load_checkpoint, _score_candidate_batch
from jepa3d.answer import short_answer
from jepa3d.balance import KINDS
from jepa3d.names import name_options, name_terms
from jepa3d.data import build_loader
from jepa3d.model import build_model_from_config
from jepa3d.oracle import ANSWERS, direction_terms
from jepa3d.tools.blind_check import accuracy, modes_of, set_mode, slots_of
from jepa3d.train import load_config
from jepa3d.trainer import mean_relative_accuracy


def candidates_of(row: dict) -> dict:
    """{format: (candidates in a fixed random order, answer)}."""
    out = {"long": ([row["target"], *row["negatives"]], row["target"])}
    short = short_answer(row)
    if short and short[1]:
        out["short"] = ([short[0], *short[1]], short[0])
    rng = random.Random(f"{row['scene']}:{row['query']}")
    for cands, _ in out.values():   # the answer must not sit at a fixed index: argmax ties go to index 0
        rng.shuffle(cands)
    return out


def name_accuracy(model, loader, device) -> dict:
    """Rows whose answer is one of several object names (jepa3d.names.name_options), answered by the
    name head in dino.txt's text space: {type: accuracy among the row's own options}."""
    stats = defaultdict(lambda: [0, 0])
    for batch in loader:
        if not any(name_options(row) for row in batch["rows"]):
            continue
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch))
        terms = name_terms(model.x_encoder, model.name_output, batch["rows"])
        for r, hit in zip(terms["rows"], terms["hits"]):
            row = batch["rows"][r]
            for key in ("all", f"type/{row.get('type') or row.get('question_type')}"):
                stats[key][0] += int(hit)
                stats[key][1] += 1
    return {k: {"acc": c / n, "rows": n} for k, (c, n) in sorted(stats.items())}


def direction_accuracy(model, loader, device) -> dict:
    """E1, arm D: the direction head's answer among the row's own options: {source / options: accuracy}."""
    stats = defaultdict(lambda: [0, 0])
    for batch in loader:
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch))
        kept = [r for r in batch["rows"] if r.get("target_short") in ANSWERS and r.get("options")
                and all(o in ANSWERS for o in r["options"])]
        for row, hit in zip(kept, direction_terms(model.direction_output, batch["rows"])["hits"]):
            for key in ("all", f"source/{row.get('source')}", f"options/{len(set(row['options']))}"):
                stats[key][0] += int(hit)
                stats[key][1] += 1
    return {k: {"acc": c / n, "rows": n} for k, (c, n) in sorted(stats.items())}


def numeric_accuracy(model, loader, device, medians: dict) -> dict:
    """Rows with a numeric answer (jepa3d.balance.numeric_target), read from the model's numeric head:
    {type: {"mra", "median_mra" (always answering the training median of the kind), "rows"}}."""
    stats = defaultdict(lambda: [0.0, 0.0, 0])
    for batch in loader:
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch))
        kind, value = batch["numeric"]["kind"].to(device), batch["numeric"]["value"].to(device)
        has = kind >= 0
        if not has.any():
            continue
        guess = model.numeric_output.float()[has, kind[has]].exp()
        base = torch.tensor([medians[KINDS[k]] for k in kind[has].tolist()], device=device)
        scores = mean_relative_accuracy(guess, value[has]).tolist()
        base_scores = mean_relative_accuracy(base, value[has]).tolist()
        for row, score, base_score in zip([r for r, h in zip(batch["rows"], has.tolist()) if h], scores, base_scores):
            for key in ("all", f"type/{row.get('type') or row.get('question_type')}"):
                stats[key][0] += score
                stats[key][1] += base_score
                stats[key][2] += 1
    return {k: {"mra": a / n, "median_mra": b / n, "rows": n} for k, (a, b, n) in sorted(stats.items())}


def ground_summary(log: dict) -> dict:
    """{group: [(error_m, hit, chance)]} -> {group: {"error_m" (median), "acc", "chance", "names", "errors" (a sample)}}"""
    out = {}
    for group, values in sorted(log.items()):
        errors, hits, chance = (torch.tensor(x) for x in zip(*values))
        sample = errors[torch.randperm(len(errors), generator=torch.Generator().manual_seed(0))[:5000]]
        out[group] = {"error_m": errors.median().item(), "acc": hits.mean().item(), "chance": chance.mean().item(),
                      "names": len(errors), "errors": [round(x, 3) for x in sample.tolist()]}
    return out


def pointer_summary(log: dict) -> dict:
    """{group: [{term: value of one name}]} -> {group: {"names", "chance", "<what>_acc", "<what>_error_m" (median)}}"""
    out = {}
    for group, names in sorted(log.items()):
        res = {"names": len(names)}
        for key in names[0]:
            values = torch.tensor([name[key] for name in names])
            if key.endswith("_hits"):
                res[f"{key[:-5]}_acc"] = values.mean().item()
            elif key.endswith("_errors"):
                res[f"{key[:-7]}_error_m"] = values.median().item()
            elif key == "chance":
                res["chance"] = values.mean().item()
        out[group] = res
    return out


def holdout_accuracy(model, loader, device, slot_log=None, ground_log=None, pointer_log=None) -> dict:
    """slot_log: a list that receives (acc, error_m) of the object tokens of every batch that has them.
    ground_log: a dict that receives, per group, (error_m, hit, chance) of every labelled name (GroundHead).
    pointer_log: a dict that receives, per group, the terms of every labelled name (object pointers)."""
    stats = defaultdict(lambda: [0, 0, 0.0])   # correct, rows, sum of 1 / candidates
    for batch in loader:
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        ground = batch.get("ground") if ground_log is not None or pointer_log is not None else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch),
                                           **({"ground": ground} if ground is not None else {}))
        if ground is not None and model.ground_metrics is not None:
            m = model.ground_metrics
            for r, error, hit, chance in zip(m["rows"].tolist(), m["errors"].tolist(), m["hits"].tolist(),
                                             m["chance"].tolist()):
                row = batch["rows"][r]
                for key in ("all", f"{row['source']}/{row['question_type']}", f"subset:{row.get('subset')}"):
                    ground_log[key].append((error, hit, chance))
        if pointer_log is not None and "rows" in (model.pointer_metrics or {}) and model._slot_mode != "mirrored":
            m = {k: v.tolist() for k, v in model.pointer_metrics.items()
                 if k.endswith(("_hits", "_errors")) or k in ("rows", "chance")}
            for n, r in enumerate(m["rows"]):
                row = batch["rows"][r]
                name = {k: v[n] for k, v in m.items() if k != "rows"}
                for key in ("all", f"{row['source']}/{row['question_type']}", f"subset:{row.get('subset')}",
                            f"untrained_choice:{'right' if name['init_hits'] else 'wrong'}"):
                    pointer_log[key].append(name)
            pointer_log["spread"].append(float(model.pointer_metrics["spread"]))
        if slot_log is not None and getattr(model, "slot_metrics", None):
            slot_log.append((float(model.slot_metrics["acc"]), float(model.slot_metrics["error_m"])))
        per_row = [candidates_of(row) for row in batch["rows"]]
        token = model.answer_output if model.answer_proj is not None else None
        readings = [("long", "long", pred), ("short", "short", pred if token is None else token)]
        if token is not None:
            readings += [("short_pooled", "short", pred), ("long_token", "long", token)]
        for name, fmt, vector in readings:
            cands = [c[fmt][0] if fmt in c else [] for c in per_row]
            scores = _score_candidate_batch(model, vector, cands, device, include_scores=False)
            for row, c, score in zip(batch["rows"], per_row, scores):
                if score is None:
                    continue
                options, answer = c[fmt]
                for key in (f"{name}/all", f"{name}/{row['source']}/{row['question_type']}",
                            f"{name}/{row['source']}"):
                    stats[key][0] += int(options[score[0]] == answer)
                    stats[key][1] += 1
                    stats[key][2] += 1 / len(options)
    return {k: {"acc": c / n, "chance": p / n, "rows": n} for k, (c, n, p) in sorted(stats.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help='"none": the model as built, without loading weights')
    parser.add_argument("--modes", nargs="*", help="only these visual inputs / slot controls (default: all)")
    parser.add_argument("--holdout", help="omit to score only the --eval manifests")
    parser.add_argument("--eval", nargs="*", default=[])
    parser.add_argument("--numeric", nargs="*", default=[],
                        help="manifests of numeric questions, for models with a numeric head")
    parser.add_argument("--delexicalize", action="store_true",
                        help='score the rows with their object names replaced by "object A", ... (jepa3d/delex.py)')
    parser.add_argument("--answer-weights", help="table of jepa3d/balance.py: its medians are the numeric baseline")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="debug: first N rows of each manifest")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["data"]["val_num_workers"] = args.num_workers
    cfg["data"]["delexicalize_eval"] = 1.0 if args.delexicalize else 0.0
    device = torch.device("cuda")
    model = build_model_from_config(cfg)
    step = None if args.checkpoint == "none" else _load_checkpoint(model, args.checkpoint)
    model.to(device).eval()

    medians = {}
    if args.answer_weights:
        with open(args.answer_weights) as f:
            medians = json.load(f)["numeric_median"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results = {"checkpoint": args.checkpoint, "step": step, "holdout": args.holdout}
    for mode in args.modes or modes_of(model):
        set_mode(model, mode)
        with torch.no_grad():
            slot_log, res = [], {}
            ground_log = defaultdict(list) if getattr(model, "ground_head", None) is not None else None
            pointer_log = defaultdict(list) if getattr(model, "pointers", None) is not None else None
            if args.holdout:
                loader = build_loader([args.holdout], cfg, args.batch_size, train=False, limit=args.limit)
                res["holdout"] = holdout_accuracy(model, loader, device, slot_log, ground_log, pointer_log)
            if pointer_log:   # object pointers: do the placeholders point at their objects
                spread = pointer_log.pop("spread")
                res["pointer"] = {**pointer_summary(pointer_log), "cells_averaged": sum(spread) / len(spread)}
            if ground_log:   # GroundHead: are the labelled names located
                res["ground"] = ground_summary(ground_log)
            if slot_log:   # object tokens: does the output at the token find the position (mean over batches)
                res["object_tokens"] = {"acc": sum(a for a, _ in slot_log) / len(slot_log),
                                        "error_m": sum(e for _, e in slot_log) / len(slot_log)}
            for path in args.eval:
                loader = build_loader([path], cfg, args.batch_size, train=False, limit=args.limit)
                res[Path(path).stem] = accuracy(model, loader, device, answer_token=model.answer_proj is not None)
                if model.answer_proj is not None:
                    loader = build_loader([path], cfg, args.batch_size, train=False, limit=args.limit)
                    res[Path(path).stem + "_pooled"] = accuracy(model, loader, device)
            for path in ([args.holdout] if args.holdout else []) + args.eval if model.name_head is not None else []:
                loader = build_loader([path], cfg, args.batch_size, train=False, limit=args.limit)
                res.setdefault("name_head", {})[Path(path).stem] = name_accuracy(model, loader, device)
            if getattr(model, "direction_head", None) is not None and args.holdout:
                loader = build_loader([args.holdout], cfg, args.batch_size, train=False, limit=args.limit)
                res["direction_head"] = direction_accuracy(model, loader, device)
            for path in args.numeric if model.numeric_head is not None else []:
                loader = build_loader([path], cfg, args.batch_size, train=False, limit=args.limit)
                res[Path(path).stem] = numeric_accuracy(model, loader, device, medians)
        del model._pool_visual
        results[mode] = res
        shown = {**res, **({"ground": {g: {k: v for k, v in m.items() if k != "errors"}
                                       for g, m in res["ground"].items()}} if "ground" in res else {})}
        print(mode, json.dumps(shown), flush=True)
        output.write_text(json.dumps(results, indent=2))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
