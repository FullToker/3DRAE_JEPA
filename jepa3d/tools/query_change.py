#!/usr/bin/env python3
"""Does the question change the scene tokens where the objects it names are?

The model is not changed. Inside the predictor the scene's cell tokens (dino.txt X-encoder: 8 x 11 cells
per view) are read before the first layer and after layers 2, 4, 6, 8. Per cell the change is

    norm    | h_k - h_0 |
    cosine  1 - cos(h_k, h_0)

For every labelled object name of a question (true centre projected into the views, visible there:
jepa3d/tools/add_visibility.py) the change map of its row is scored against the cells that show the object:

    auc     chance that a cell showing the object (centre cell and the 8 around it) changed more than
            another real cell of the row; 0.5 = no relation
    hit     the most changed cell shows the object ("chance": the share of such cells)

Objects are salient, so cells that show them may change more under any question. The floor is therefore
the SAME scene and the SAME object cells with ANOTHER row's question (the scene tokens are rolled by one
row of the batch; pairs from one scene are left out):

    real well above other question   the change is where the question's objects are: an implicit grounding
    real about equal other question  the change does not depend on what the question names

Works only with models whose scene tokens are laid out by view and cell (rae.encoder: dinotxt).

Output <output>.json: {"names", "rows", "left_out", "chance", "layers": {k: {measure: {"real": {"auc",
"hit"}, "other": {...}}}}, "by_type": {question type: the same for the last layer, norm}}.

Usage (from the main checkout):
    python jepa3d/tools/query_change.py --config jepa3d/configs/dinotxt_enc_v1.yaml \
        --checkpoint experiments/dinotxt_enc_v1/ckpt/final.pt \
        --manifest experiments/objptr_v1/data/holdout_f8.jsonl \
        --objects experiments/objptr_v1/data/scene_objects.json \
        --output experiments/query_change/results/dinotxt_enc_v1
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

MEASURES = ("norm", "cosine")


class Taps:
    """The predictor's hidden states: its input (layer 0) and the output of every layer."""

    def __init__(self, model):
        self.states = {}
        layers = model.predictor.layers
        layers[0].register_forward_pre_hook(self._before, with_kwargs=True)
        for k, layer in enumerate(layers, start=1):
            layer.register_forward_hook(
                lambda _m, _a, out, k=k: self.states.__setitem__(k, (out[0] if isinstance(out, tuple) else out).detach()))

    def _before(self, _module, args, kwargs):
        self.states[0] = (args[0] if args else kwargs["hidden_states"]).detach()


def object_cells(views, count: int, total_views: int, grid: tuple) -> torch.Tensor | None:
    """One name's views [[view, u, v, state], ...] -> (total_views * h * w,) bool: the centre cell and the
    8 around it in every view that shows the object; None if no view does."""
    h, w = grid
    shown = torch.zeros(total_views * h * w, dtype=torch.bool)
    for view, u, v, state in views or []:
        if view >= count or state != 1:
            continue
        r, c = min(int(v * h), h - 1), min(int(u * w), w - 1)
        for rr in range(max(0, r - 1), min(h, r + 2)):
            for cc in range(max(0, c - 1), min(w, c + 2)):
                shown[view * h * w + rr * w + cc] = True
    return shown if shown.any() else None


def score(change: torch.Tensor, shown: torch.Tensor, real: torch.Tensor) -> tuple:
    """change (C,), shown (C,) cells of the object, real (C,) cells of real views -> (auc, hit)."""
    inside, outside = change[shown & real], change[~shown & real]
    wins = (inside[:, None] > outside[None]).float().mean() + 0.5 * (inside[:, None] == outside[None]).float().mean()
    best = change.masked_fill(~real, float("-inf")).argmax()
    return float(wins), float(shown[best])


@torch.no_grad()
def collect(model, taps, cfg, mode: str, args, device) -> dict:
    """mode "real": every row with its own question. "shuffled": the scene of row r is answered with the
    question of row r + 1; the labels stay those of row r's own question."""
    from jepa3d.data import build_loader
    from jepa3d.tools.blind_check import set_mode, slots_of
    from jepa3d.x_encoder import view_counts

    set_mode(model, mode)
    shift = 1 if mode == "shuffled" else 0
    records, left_out = [], 0
    loader = build_loader([args.manifest], cfg, args.batch_size, train=False)
    for step, batch in enumerate(loader):
        if args.max_batches and step >= args.max_batches:
            break
        ground = batch.get("ground")
        if ground is None:
            continue
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch))
        grid = model.x_encoder.last["grid"]
        B, V = cams.shape[:2]
        cells = V * grid[0] * grid[1]
        counts = view_counts(cams).tolist()
        scenes = [str(r.get("group_id") or r.get("scene")) for r in batch["rows"]]
        start = taps.states[0][:, :cells].float()
        maps = {}
        for k in args.layers:
            after = taps.states[k][:, :cells].float()
            maps[k] = {"norm": (after - start).norm(dim=-1), "cosine": 1 - F.cosine_similarity(after, start, dim=-1)}
        for row, views in zip(ground["row"].tolist(), ground["views"]):
            shown = object_cells(views, counts[row], V, grid)
            if shown is None:
                continue
            at = (row + shift) % B                    # where row's scene sits in this forward
            if shift and scenes[at] == scenes[row]:   # the other question is about the same scene
                left_out += 1
                continue
            shown = shown.to(device)
            real = (torch.arange(V, device=device) < counts[row]).repeat_interleave(grid[0] * grid[1])
            record = {"type": batch["rows"][row].get("question_type"), "chance": float(shown.sum() / real.sum())}
            for k in args.layers:
                for measure in MEASURES:
                    record[f"{k}/{measure}"] = score(maps[k][measure][at], shown, real)
            records.append(record)
        if step % 20 == 0:
            print(f"  [{mode}] batch {step}/{len(loader)}, names {len(records)}", flush=True)
    del model._pool_visual
    return {"records": records, "left_out": left_out}


def mean_of(records: list, key: str) -> dict:
    if not records:
        return {}
    auc, hit = zip(*(r[key] for r in records))
    return {"auc": round(sum(auc) / len(auc), 4), "hit": round(sum(hit) / len(hit), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--objects", required=True, help="scene_objects.json of the manifest's ground labels")
    parser.add_argument("--output", required=True, help="path prefix of the result file")
    parser.add_argument("--layers", type=int, nargs="+", default=[2, 4, 6, 8])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-batches", type=int, default=250, help="0: the whole manifest")
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
    from fusion_gv.infer_gvjepa import _load_checkpoint
    from jepa3d.model import build_model_from_config
    from jepa3d.train import load_config

    cfg = load_config(args.config)
    if cfg["rae"].get("encoder") != "dinotxt":
        raise ValueError("the scene tokens must be laid out by view and cell (rae.encoder: dinotxt)")
    cfg["data"]["val_num_workers"] = args.num_workers
    cfg["data"]["delexicalize_eval"] = 0.0
    cfg["data"]["ground_objects"] = args.objects
    device = torch.device("cuda")
    model = build_model_from_config(cfg)
    step = _load_checkpoint(model, args.checkpoint)
    model.to(device).eval()
    taps = Taps(model)
    print(f"checkpoint step {step}", flush=True)

    found = {mode: collect(model, taps, cfg, mode, args, device) for mode in ("real", "shuffled")}
    real, other = found["real"]["records"], found["shuffled"]["records"]
    out = {"checkpoint_step": step, "names": {"real": len(real), "other": len(other)},
           "left_out": found["shuffled"]["left_out"],
           "chance": round(sum(r["chance"] for r in real) / max(1, len(real)), 4), "layers": {}, "by_type": {}}
    for k in args.layers:
        out["layers"][k] = {m: {"real": mean_of(real, f"{k}/{m}"), "other": mean_of(other, f"{k}/{m}")}
                            for m in MEASURES}
    last = f"{args.layers[-1]}/norm"
    types = defaultdict(lambda: ([], []))
    for r in real:
        types[r["type"]][0].append(r)
    for r in other:
        types[r["type"]][1].append(r)
    for name, (mine, theirs) in sorted(types.items()):
        out["by_type"][name] = {"names": len(mine), "real": mean_of(mine, last), "other": mean_of(theirs, last)}

    path = Path(args.output + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
