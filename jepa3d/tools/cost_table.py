#!/usr/bin/env python3
"""What one model costs: parameters per part, and time / GPU memory per question at inference.

Parameters: each top-level part of the model, split into trainable and frozen as the model is built
for training. Inference: VSI-Bench rows (8 views) already on the GPU, so image decoding is not in the
time; "predict" is X-encoder + predictor, "score" is the Y-encoder on the row's answer options and
the choice. Measured for each --batch-sizes entry after --warmup batches; bf16 as in evaluation.

Usage (from the repo root, 1 GPU):
    python jepa3d/tools/cost_table.py --config jepa3d/configs/<run>.yaml --checkpoint <pt> \
        --manifest experiments/scneg_v1/data/vsibench_test_posed_f8.jsonl --output <json>
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
from fusion_gv.infer_gvjepa import _load_checkpoint, _score_candidate_batch
from jepa3d.data import build_loader
from jepa3d.model import build_model_from_config
from jepa3d.tools.blind_check import _candidates, set_mode, slots_of
from jepa3d.train import load_config


def parameters(model) -> dict:
    out = {}
    for name, part in model.named_children():
        total = sum(p.numel() for p in part.parameters())
        if total:
            out[name] = {"total": total, "trainable": sum(p.numel() for p in part.parameters() if p.requires_grad)}
    own = [p for name, p in model.named_parameters() if "." not in name]
    if own:
        out["(own)"] = {"total": sum(p.numel() for p in own),
                        "trainable": sum(p.numel() for p in own if p.requires_grad)}
    out["all"] = {k: sum(v[k] for v in out.values()) for k in ("total", "trainable")}
    return out


def timed(fn, device) -> float:
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize(device)
    return time.perf_counter() - start


def inference(model, cfg, manifest, batch_size, batches, warmup, device) -> dict:
    loader = build_loader([manifest], cfg, batch_size, train=False, limit=batch_size * (batches + warmup))
    answer_token = model.answer_proj is not None
    predict, score, rows, views = [], [], 0, 0
    torch.cuda.reset_peak_memory_stats(device)
    for i, batch in enumerate(loader):
        images = batch["images_vggt"].to(device)
        cams = batch["images_jepa"].to(device)
        candidates = [_candidates(row) for row in batch["rows"]]
        state = {}

        def run_predict():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                state["pred"] = model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch))
            if answer_token:
                state["pred"] = model.answer_output

        def run_score():
            _score_candidate_batch(model, state["pred"], candidates, device, include_scores=False)

        t_predict, t_score = timed(run_predict, device), timed(run_score, device)
        if i >= warmup:
            predict.append(t_predict)
            score.append(t_score)
            rows += len(batch["rows"])
            views += images.shape[1] * len(batch["rows"])
    total = sum(predict) + sum(score)
    return {"batch_size": batch_size, "rows": rows, "views_per_row": views / rows,
            "predict_ms_per_row": 1000 * sum(predict) / rows, "score_ms_per_row": 1000 * sum(score) / rows,
            "rows_per_second": rows / total,
            "peak_memory_gb": torch.cuda.max_memory_allocated(device) / 2 ** 30}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--batches", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["data"]["val_num_workers"] = 4
    device = torch.device("cuda")
    model = build_model_from_config(cfg)
    result = {"config": args.config, "checkpoint": args.checkpoint, "gpu": torch.cuda.get_device_name(0),
              "parameters": parameters(model)}   # before eval(): requires_grad as in training
    _load_checkpoint(model, args.checkpoint)
    model.to(device).eval()
    set_mode(model, "real")   # the evaluation's own path with the real scene
    result["weights_memory_gb"] = torch.cuda.memory_allocated(device) / 2 ** 30
    result["inference"] = []
    with torch.no_grad():
        for batch_size in args.batch_sizes:
            result["inference"].append(inference(model, cfg, args.manifest, batch_size, args.batches,
                                                 args.warmup, device))
            print(json.dumps(result["inference"][-1]), flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["parameters"], indent=1))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
