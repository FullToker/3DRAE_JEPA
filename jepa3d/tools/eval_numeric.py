#!/usr/bin/env python3
"""Numeric questions answered by the nearest answer text (manifests of jepa3d/tools/make_numeric_eval.py).

The model predicts one vector per question. Its answer is the text of the row's answer vocabulary (all
training answers of the question type and unit) whose Y-encoder vector is nearest (cosine); that text's
number is scored against the true number:
    mra      VSI-Bench's mean relative accuracy: the share of thresholds c in 0.5 ... 0.95 with
             |answer - truth| / truth < 1 - c
    angle    for answers in degrees instead: the error on the circle, in degrees (90 = no information)
    exact    the answer text has the true number
Baseline "median": always the training median of the vocabulary.

Readings and visual inputs as in jepa3d/tools/eval_suite.py: "pooled" (mean over the question tokens) and,
for a model with an answer token, "token" (the reading trained with short answers such as these);
"real", "shuffled" (the previous row's scene, another room by the manifest's order), "zero".

Output: {"sets": {name: {"rows": [{id, type, vocab, seen, scene, value}], "median": [...],
    mode: {reading: {"answer": [number per row]}}, "summary": {mode: {reading: {group: {...}}}}}}}

Usage (from the repo root):
    python jepa3d/tools/eval_numeric.py --config jepa3d/configs/objptr_ans_v1.yaml \
        --checkpoint experiments/objptr_ans_v1/ckpt/final.pt --vocab <numeric_vocab.json> \
        --manifests <holdout_numeric.jsonl> <vsibench_numeric.jsonl> --output <json>
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
from fusion_gv.infer_gvjepa import _load_checkpoint
from jepa3d.data import build_loader
from jepa3d.model import build_model_from_config
from jepa3d.tools.blind_check import set_mode, slots_of
from jepa3d.tools.eval_suite import MODES, encode
from jepa3d.train import load_config

THRESHOLDS = tuple(0.5 + 0.05 * i for i in range(10))


def score(answer: float, truth: float, unit: str) -> dict:
    if unit == "degrees":
        error = abs(answer - truth) % 360
        return {"angle": min(error, 360 - error), "exact": float(answer == truth)}
    error = abs(answer - truth) / truth
    return {"mra": sum(error < 1 - c for c in THRESHOLDS) / len(THRESHOLDS), "exact": float(answer == truth)}


def summarize(rows: list, answers: list, vocab: dict, same_as=None) -> dict:
    """-> {group: {"rows", "mra" | "angle", "exact", "top": most chosen answers, "same": share equal to same_as}}."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        unit = vocab[row["vocab"]]["unit"]
        for key in (row["type"], *( [f"{row['type']}/unseen"] if row.get("seen") is False else [])):
            groups[key].append((i, unit))
    out = {}
    for key, items in sorted(groups.items()):
        parts = defaultdict(list)
        for i, unit in items:
            for name, value in score(answers[i], rows[i]["value"], unit).items():
                parts[name].append(value)
        res = {"rows": len(items), **{k: sum(v) / len(v) for k, v in parts.items()},
               "top": Counter(answers[i] for i, _ in items).most_common(5)}
        if same_as is not None:
            res["same"] = sum(answers[i] == same_as[i] for i, _ in items) / len(items)
        out[key] = res
    return out


def run(model, loader, device, vocab: dict, vectors: dict) -> dict:
    """-> {reading: [answer number per row]}, rows in the manifest's order."""
    out = defaultdict(list)
    for batch in loader:
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pooled = model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch))
        readings = {"pooled": pooled}
        if getattr(model, "answer_proj", None) is not None:
            readings["token"] = model.answer_output
        for name, vector in readings.items():
            vector = F.normalize(vector.float(), dim=-1)
            for row, v in zip(batch["rows"], vector):
                key = row["numeric"]["vocab"]
                out[name].append(vocab[key]["values"][int((vectors[key] @ v).argmax())])
    return dict(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--modes", nargs="*", default=list(MODES))
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32, help="keep 32: the manifests are ordered for it")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="debug: first N rows of each manifest")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["data"]["val_num_workers"] = args.num_workers
    cfg["data"]["delexicalize_eval"] = 0.0
    device = torch.device("cuda")
    model = build_model_from_config(cfg)
    step = _load_checkpoint(model, args.checkpoint)
    model.to(device).eval()
    vocab = json.loads(Path(args.vocab).read_text())
    with torch.no_grad():
        vectors = {key: encode(model, v["texts"], device) for key, v in vocab.items()}

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results = {"config": args.config, "checkpoint": args.checkpoint, "step": step, "sets": {}}
    for path in args.manifests:
        name = Path(path).stem
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        rows = rows[:args.limit] if args.limit else rows
        meta = [{"id": r.get("id"), "type": r.get("type"), "vocab": r["numeric"]["vocab"], "seen": r.get("seen"),
                 "scene": r.get("scene"), "value": r["numeric"]["value"]} for r in rows]
        median = [vocab[m["vocab"]]["median"] for m in meta]
        res = {"rows": meta, "median": median, "summary": {"median": summarize(meta, median, vocab)}}
        for mode in args.modes:
            set_mode(model, mode)
            loader = build_loader([path], cfg, args.batch_size, train=False, limit=args.limit)
            with torch.no_grad():
                res[mode] = {k: {"answer": v} for k, v in run(model, loader, device, vocab, vectors).items()}
            del model._pool_visual
            res["summary"][mode] = {k: summarize(meta, v["answer"], vocab,
                                                 res["real"][k]["answer"] if mode != "real" and "real" in res else None)
                                    for k, v in res[mode].items()}
            for reading, groups in res["summary"][mode].items():
                print(name, mode, reading, {g: round(s.get("mra", s.get("angle")), 3) for g, s in groups.items()
                                            if not g.endswith("/unseen")}, flush=True)
        results["sets"][name] = res
        output.write_text(json.dumps(results))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
