#!/usr/bin/env python3
"""How much of a checkpoint's score comes from the images?

Same checkpoint, three visual inputs: "real", "shuffled" (scene tokens rolled
by one row in the batch, so each query sees another row's scene) and "zero"
(all-zero tokens). Reports held-out InfoNCE, overall and per question type,
on a random sample of the val manifest (masked by answer_key as in training),
and candidate accuracy on the eval manifests. If "shuffled" scores match
"real", the score is coming from the query text alone.

Usage (from the repo root):
    python jepa3d/tools/blind_check.py --config <yaml> --checkpoint <pt> \
        --val data/spar_video_val_f8.jsonl \
        --eval data/vsibench_test_posed_f8.jsonl data/vsibench_debiased_posed_f8.jsonl \
        --output <metrics.json>
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
from fusion_gv.gvjepa_trainer import group_ids_tensor
from fusion_gv.infer_gvjepa import _candidates, _load_checkpoint, _score_candidate_batch, _target
from jepa3d.data import build_loader
from jepa3d.model import build_model_from_config
from jepa3d.oracle import flip_within_rows, permute_within_rows
from jepa3d.train import load_config

MODES = ("real", "shuffled", "zero")
# Only for models with object slots (jepa3d/slots.py). The three modes above keep the real slots.
#   slots_swapped  real scene tokens; every name gets the candidates of a slot half a batch away
#   slots_none     real scene tokens; no slots
#   all_shuffled   shuffled scene tokens and swapped slots: nothing of the row's own images is left
SLOT_MODES = ("slots_swapped", "slots_none", "all_shuffled")
# Only for models with true positions (jepa3d/oracle.py): every name gets the position of another name
# of its own question.
ORACLE_MODES = ("slots_permuted", "slots_flipped")


# Only for models with object pointers (jepa3d/pointer.py), never part of training:
#   mirrored       every image flipped left-right with its camera; left and right swap, nothing else changes,
#                  so a model that reads the side from the scene must now get left / right questions wrong
EXTRA_MODES = ("mirrored",)


def modes_of(model) -> tuple:
    oracle = getattr(model, "oracle_tokens", None) is not None
    return (MODES + (SLOT_MODES if model.uses_slots else ())
            + (EXTRA_MODES if getattr(model, "pointers", None) is not None else ())
            + (ORACLE_MODES if oracle else ()))


def mirror(images, cams):
    """images (B, V, 3, H, W), cams (B, V, 25) [K | w2c] -> the scene seen in a mirror (x -> -x)."""
    width = images.shape[-1]
    cams = cams.clone()
    real = cams[..., 0] > 0                                   # padded views have K = 0
    cams[..., 2] = torch.where(real, width - cams[..., 2], cams[..., 2])
    w2c = cams[..., 9:].unflatten(-1, (4, 4))
    flip = torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0], device=cams.device, dtype=cams.dtype))
    cams[..., 9:] = (flip @ w2c @ flip).flatten(-2)
    return images.flip(-1), cams


def set_mode(model, mode: str) -> None:
    """Replace the X-encoder's tokens, or the slots, on this model instance."""
    original = type(model)._pool_visual

    def pool(images, cams, batch_size):
        if mode == "mirrored":
            images, cams = mirror(images, cams)
        tokens, frames = original(model, images, cams, batch_size)
        if mode in ("shuffled", "all_shuffled"):
            tokens = tokens.roll(1, 0)
            last = getattr(model.x_encoder, "last", None)   # object pointers read the patch features too
            if last is not None:
                last.update({k: last[k].roll(1, 0) for k in ("features", "valid")})
        elif mode == "zero":
            tokens = torch.zeros_like(tokens)
        return tokens, tokens.unsqueeze(1)

    model._pool_visual = pool
    model._slot_mode = mode


def slots_of(model, batch):
    slots = batch.get("slots")
    if slots is None or model._slot_mode == "slots_none":
        return None
    if model._slot_mode == "slots_permuted":
        return permute_within_rows(slots)
    if model._slot_mode == "slots_flipped":
        return flip_within_rows(slots)
    if model._slot_mode in ("slots_swapped", "all_shuffled"):
        shift = max(1, len(slots["row"]) // 2)
        slots = {**slots, **{k: slots[k].roll(shift, 0) for k in ("pos", "conf", "patch", "scale") if k in slots}}
        if "names" in slots:   # dino.txt name vectors (jepa3d/names.py): another name's vector on this name's tokens
            slots["names"] = slots["names"][-shift:] + slots["names"][:-shift]
    return slots


def val_loss(model, loader, device, temperature: float) -> dict:
    """Per-row InfoNCE (query -> target direction and back), by question type."""
    stats = defaultdict(list)
    for batch in loader:
        if len(batch["query"]) < 2:
            continue
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(images, cams, batch["query"], batch["target"], slots=slots_of(model, batch))
        pred = F.normalize(out["pred"].float(), dim=-1)
        target = F.normalize(out["target"].float(), dim=-1)
        logits = pred @ target.T / temperature
        ids = group_ids_tensor(batch.get("group_id"), device)
        if ids is not None:
            same = ids[:, None] == ids[None, :]
            same = same & ~torch.eye(same.shape[0], dtype=torch.bool, device=device)
            logits = logits.masked_fill(same, float("-inf"))
        labels = torch.arange(pred.shape[0], device=device)
        per_row = 0.5 * (F.cross_entropy(logits, labels, reduction="none")
                         + F.cross_entropy(logits.T, labels, reduction="none"))
        for row, loss in zip(batch["rows"], per_row.tolist()):
            stats["all"].append(loss)
            stats[f"type/{row.get('question_type')}"].append(loss)
    return {k: sum(v) / len(v) for k, v in sorted(stats.items())}


def accuracy(model, loader, device, answer_token: bool = False) -> dict:
    """answer_token: score the output of the model's answer token (jepa3d/answer.py) instead of the
    mean over the question tokens."""
    stats = defaultdict(lambda: [0, 0])
    for batch in loader:
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch))
        if answer_token:
            pred = model.answer_output
        candidates = [_candidates(row) for row in batch["rows"]]
        scores = _score_candidate_batch(model, pred, candidates, device, include_scores=False)
        for row, cands, score in zip(batch["rows"], candidates, scores):
            target_text, _ = _target(row, cands)
            if score is None or target_text is None:
                continue
            correct = cands[score[0]] == target_text
            for key in ("all", f"type/{row.get('type')}"):
                stats[key][0] += int(correct)
                stats[key][1] += 1
    return {k: c / n for k, (c, n) in sorted(stats.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--eval", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--val-rows", type=int, default=3200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["data"]["val_num_workers"] = args.num_workers
    device = torch.device("cuda")
    model = build_model_from_config(cfg)
    step = _load_checkpoint(model, args.checkpoint)
    model.to(device).eval()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.val) as f:
        rows = f.readlines()
    random.Random(0).shuffle(rows)   # the file is ordered by scene; rows from all scenes in each batch
    sample = output.with_suffix(".val_sample.jsonl")
    sample.write_text("".join(rows[:args.val_rows]))

    results = {"checkpoint": args.checkpoint, "step": step, "val_rows": args.val_rows}
    temperature = cfg["train"].get("temperature", 0.07)
    for mode in modes_of(model):
        set_mode(model, mode)
        with torch.no_grad():
            res = {"val_infonce": val_loss(model, build_loader([str(sample)], cfg, args.batch_size, train=False),
                                           device, temperature)}
            for path in args.eval:
                loader = build_loader([path], cfg, args.batch_size, train=False)
                res[Path(path).stem] = accuracy(model, loader, device)
        del model._pool_visual
        results[mode] = res
        print(mode, json.dumps(res), flush=True)
        output.write_text(json.dumps(results, indent=2))
    sample.unlink()
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
