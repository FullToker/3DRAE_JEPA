#!/usr/bin/env python3
"""One model on several evaluation sets, one record per question, with real / other / zero scene.

How a question is answered (the model predicts one vector per question):
    multiple choice   rows with "candidates": the option whose Y-encoder vector is nearest (cosine)
                      to the prediction is the answer; correct if it is the row's "target"
    retrieval         rows with "answers" and a <manifest>.vocab.json (ScanQA, SQA3D;
                      jepa3d/tools/make_qa3d_manifest.py): the nearest of ALL the split's distinct
                      reference answers is the answer; correct if it is one of the row's accepted
                      answers ("top1"); "top10": one of the ten nearest is

Readings: "pooled" is the mean over the question tokens (every model). A model with an answer token
(jepa3d/answer.py) also has "token", the reading it was trained with for short answers; all sets here
have short answers, so "token" is that model's main reading.

Visual inputs (jepa3d/tools/blind_check.py): "real", "shuffled" (the previous row's scene; the
manifests of jepa3d/tools/prepare_eval_suite.py are ordered so that this is always another scene)
and "zero". Object slots / placeholders stay those of the row's own question in all three.

Output: <output>, {"sets": {name: {"rows": [{id, type, seen, subset, scene, options}],
    mode: {reading: {"correct": [0/1 per row], "choice": [chosen text per row], "top10": [...]}}}}}

Usage (from the repo root):
    python jepa3d/tools/eval_suite.py --config jepa3d/configs/hardneg_v1.yaml \
        --checkpoint experiments/hardneg_v1/ckpt/final.pt \
        --manifests experiments/eval_suite/data/vsibench_test.jsonl ... --output <json>
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
from fusion_gv.infer_gvjepa import _candidates, _load_checkpoint
from jepa3d.data import build_loader
from jepa3d.model import build_model_from_config
from jepa3d.tools.blind_check import set_mode, slots_of
from jepa3d.train import load_config

MODES = ("real", "shuffled", "zero")


def encode(model, texts: list, device) -> torch.Tensor:
    """Texts -> unit vectors (N, D) of the model's Y-encoder, in chunks."""
    parts = []
    for start in range(0, len(texts), 256):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            parts.append(model.encode_target(texts[start:start + 256], device).float())
    return F.normalize(torch.cat(parts), dim=-1)


def run(model, loader, device, vocabulary, vocab_vectors) -> dict:
    """-> {reading: {"correct", "choice", ("top10")}}, rows in the manifest's order."""
    out = {}
    for batch in loader:
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pooled = model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch))
        readings = {"pooled": pooled}
        if getattr(model, "answer_proj", None) is not None:
            readings["token"] = model.answer_output
        if vocabulary is None:
            options = [_candidates(row) for row in batch["rows"]]
            flat = [o for row in options for o in row]
            vectors = encode(model, flat, device).split([len(o) for o in options])
        for name, vector in readings.items():
            log = out.setdefault(name, {"correct": [], "choice": [], **({"top10": []} if vocabulary else {})})
            vector = F.normalize(vector.float(), dim=-1)
            if vocabulary is None:
                for row, opts, vecs, v in zip(batch["rows"], options, vectors, vector):
                    choice = opts[int((vecs @ v).argmax())]
                    log["choice"].append(choice)
                    log["correct"].append(int(choice == str(row["target"])))
            else:
                top = (vector @ vocab_vectors.T).topk(10, dim=1).indices.tolist()
                for row, best in zip(batch["rows"], top):
                    accepted = set(row["answers"])
                    log["choice"].append(vocabulary[best[0]])
                    log["correct"].append(int(vocabulary[best[0]] in accepted))
                    log["top10"].append(int(any(vocabulary[i] in accepted for i in best)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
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

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results = {"config": args.config, "checkpoint": args.checkpoint, "step": step, "sets": {}}
    for path in args.manifests:
        name = Path(path).stem
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        rows = rows[:args.limit] if args.limit else rows
        vocab_path = Path(path).with_suffix(".vocab.json")
        vocabulary = json.loads(vocab_path.read_text()) if vocab_path.exists() else None
        res = {"rows": [{"id": r.get("id"), "type": r.get("type"), "seen": r.get("seen"), "subset": r.get("subset"),
                         "scene": r.get("scene"), "target": r.get("target"),
                         "options": len(vocabulary) if vocabulary else len(_candidates(r))} for r in rows]}
        with torch.no_grad():
            vocab_vectors = encode(model, vocabulary, device) if vocabulary else None
            for mode in args.modes:
                set_mode(model, mode)
                loader = build_loader([path], cfg, args.batch_size, train=False, limit=args.limit)
                res[mode] = run(model, loader, device, vocabulary, vocab_vectors)
                del model._pool_visual
                print(name, mode, {k: round(sum(v["correct"]) / max(len(v["correct"]), 1), 4)
                                   for k, v in res[mode].items()}, flush=True)
        results["sets"][name] = res
        output.write_text(json.dumps(results))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
