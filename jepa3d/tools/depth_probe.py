#!/usr/bin/env python3
"""Is the depth of a question's objects in the frozen model? Probes on the predictor's hidden states.

The model is not changed. For every labelled object name that some view shows (the rows' "ground"
labels, jepa3d/ground.py) the states at predictor layer 0 (the predictor's input) to the last layer are
kept at two places, and small probes are fitted on training scenes and tested on the holdout scenes:

    placeholder -> ray depth   the name's placeholder token -> depth of the true centre along the ray
                               the model itself points to (best cell after the pointing layer): what
                               jepa3d/tools/triangulate_direction.py lacked
    placeholder -> position    the same token -> the centre in the first view's frame (3 numbers)
    cell -> depth              the scene token of the cell that shows the object (true cell of its
                               first visible view) -> distance of the centre from that view's camera

Probes: ridge regression (strength chosen on 10% of the training scenes) and a two-layer MLP; baseline:
the training set's median (ray depth, depth) or mean (position). Targets are in scene units (metres /
jepa3d.slots.scene_scale, what the model's cameras are in); errors are reported in metres.

Output <output>.json: {"names": {"train", "test"}, "probes": {probe: {layer: {"baseline", "ridge",
"mlp" (median error in metres), "*_mean", "ridge_r2", "mlp_r2"}}}, "pointing": share of test names whose
best cell lies in a view that shows the object}.

Usage (from the main checkout):
    python jepa3d/tools/depth_probe.py --config jepa3d/configs/objptr_ans_v1.yaml \
        --checkpoint experiments/objptr_ans_v1/ckpt/final.pt \
        --train-manifest experiments/objptr_v1/data/train_f8.jsonl \
        --test-manifest experiments/objptr_v1/data/holdout_f8.jsonl \
        --ground-objects experiments/objptr_v1/data/scene_objects.json \
        --output experiments/depth_probe/results/objptr_ans_v1
"""

import argparse
import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from torch import nn

RIDGE = (1e-3, 1e-2, 1e-1, 1.0, 10.0)   # times the number of rows, on standardized features


def labelled(row: dict) -> bool:
    return any(any(v[3] == 1 for v in e.get("views") or []) for e in row.get("ground") or [])


def pick_rows(path: str, wanted: int, out: Path) -> int:
    """Rows with a visible labelled name, evenly spread over the manifest (all of them if wanted is 0)."""
    with open(path) as f:
        total = sum(1 for _ in f)
    stride = max(1, total // (2 * wanted)) if wanted else 1
    kept = 0
    with open(path) as f, open(out, "w") as g:
        for i, line in enumerate(f):
            if i % stride or (wanted and kept >= wanted):
                continue
            if labelled(json.loads(line)):
                g.write(line if line.endswith("\n") else line + "\n")
                kept += 1
    return kept


class Taps:
    """Hidden states of every predictor layer: the placeholder tokens (N, h) and the whole sequence
    (B, T, h), in which the scene tokens come first (view by view, cell by cell)."""

    def __init__(self, model):
        self.model, self.tokens, self.scene = model, {}, {}
        layers = model.predictor.layers
        layers[0].register_forward_pre_hook(self._before, with_kwargs=True)
        for k, layer in enumerate(layers, start=1):
            layer.register_forward_hook(lambda _m, _a, out, k=k: self._keep(k, out[0] if isinstance(out, tuple) else out))

    def _before(self, _module, args, kwargs):
        self._keep(0, args[0] if args else kwargs["hidden_states"])

    def _keep(self, layer, hidden):
        layout = self.model._layout
        if layout is None:
            return
        rows, column, count = layout
        end = hidden.shape[1] - (self.model.answer_proj is not None)   # the answer token is last
        self.tokens[layer] = hidden[:, end - count:end][rows, column].detach()
        self.scene[layer] = hidden.detach()


@torch.no_grad()
def collect(model, taps, cfg, manifest: str, args, device) -> dict:
    from jepa3d.data import build_loader
    from jepa3d.tools.blind_check import slots_of

    pointing = model.pointers.layers[0]
    keep = {key: [] for key in ("ray_depth", "position", "depth", "scale", "group", "hit")}
    feats = {"token": {}, "cell": {}}
    loader = build_loader([manifest], cfg, args.batch_size, train=False)
    for step, batch in enumerate(loader):
        ground = batch.get("ground")
        if ground is None:
            continue
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch), ground=ground)
        sc = model.pointer_scores
        views_max = sc["valid"].shape[1]
        cells = sc["rays"].shape[1] // views_max
        h, w = sc["grid"]
        w2c = cams[..., 9:].float().unflatten(-1, (4, 4))
        centres = -(w2c[..., :3, :3].transpose(-1, -2) @ w2c[..., :3, 3:]).squeeze(-1)   # (B, V, 3)
        first = torch.searchsorted(sc["rows"], torch.arange(len(batch["rows"]), device=device))
        counts = sc["valid"].sum(1).tolist()
        token, row_of, cell_of, target, scale, shown = [], [], [], [], [], []
        for g, (r, s) in enumerate(zip(ground["row"].tolist(), ground["slot"].tolist())):
            seen = [v for v in ground["views"][g] or [] if v[3] == 1 and v[0] < counts[r]]
            if not seen:
                continue
            view, u, v, _ = seen[0]
            token.append(int(first[r]) + s)
            row_of.append(r)
            cell_of.append(view * cells + min(int(v * h), h - 1) * w + min(int(u * w), w - 1))
            target.append(ground["target"][g])
            scale.append(float(ground["scale"][g]))
            shown.append({v[0] for v in seen})
            keep["group"].append(str(batch["rows"][r].get("group_id") or batch["rows"][r].get("scene")))
        if not token:
            continue
        token = torch.tensor(token, device=device)
        row_of = torch.tensor(row_of, device=device)
        cell_of = torch.tensor(cell_of, device=device)
        target = torch.stack(target).to(device).float()                                   # (n, 3) scene units
        best = sc[pointing][token].argmax(-1)                                             # the model's best cell
        ray = sc["rays"][row_of, best]
        origin = centres[row_of, torch.div(best, cells, rounding_mode="floor")]
        keep["ray_depth"].append((((target - origin) * ray[:, :3]).sum(-1)).cpu())
        keep["position"].append(target.cpu())
        own = centres[row_of, torch.div(cell_of, cells, rounding_mode="floor")]
        keep["depth"].append((target - own).norm(dim=-1).cpu())
        keep["scale"].append(torch.tensor(scale))
        keep["hit"] += [float(b // cells in s) for b, s in zip(best.tolist(), shown)]
        for layer in taps.tokens:
            feats["token"].setdefault(layer, []).append(taps.tokens[layer][token].float().cpu().half())
            feats["cell"].setdefault(layer, []).append(taps.scene[layer][row_of, cell_of].float().cpu().half())
        if step % 50 == 0:
            print(f"  [{Path(manifest).stem}] batch {step}/{len(loader)}, names {len(keep['group'])}", flush=True)
    out = {key: torch.cat(keep[key]) for key in ("ray_depth", "position", "depth", "scale")}
    out["group"], out["hit"] = keep["group"], torch.tensor(keep["hit"])
    out["feats"] = {place: {layer: torch.cat(parts) for layer, parts in by.items()} for place, by in feats.items()}
    return out


def ridge(x, y, x_val, y_val, x_test):
    """Standardized x (n, d), y (n, k) on the GPU -> test prediction with the strength best on validation."""
    x, y = x.double(), y.double()
    gram, moment = x.T @ x, x.T @ y
    eye = torch.eye(x.shape[1], dtype=torch.float64, device=x.device)
    best = None
    for strength in RIDGE:
        weight = torch.linalg.solve(gram + strength * len(x) * eye, moment)
        error = float((x_val.double() @ weight - y_val.double()).abs().mean())
        if best is None or error < best[0]:
            best = (error, weight)
    return (x_test.double() @ best[1]).float()


def mlp(x, y, x_val, y_val, x_test, epochs: int = 40):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(x.shape[1], 512), nn.GELU(), nn.Linear(512, y.shape[1])).to(x.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=epochs * (len(x) // 512 + 1))
    best = (float("inf"), None)
    for _ in range(epochs):
        net.train()
        for index in torch.randperm(len(x), device=x.device).split(512):
            loss = nn.functional.smooth_l1_loss(net(x[index]), y[index], beta=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        net.eval()
        with torch.no_grad():
            error = float((net(x_val) - y_val).abs().mean())
            if error < best[0]:
                best = (error, net(x_test))
    return best[1]


def fit(train: dict, test: dict, place: str, key: str, device) -> dict:
    """One probe on every layer -> {layer: errors in metres}."""
    val = torch.tensor([zlib.crc32(g.encode()) % 10 == 0 for g in train["group"]], device=device)
    shape = lambda t: (t if t.dim() == 2 else t[:, None]).float().to(device)
    y, y_test, scale = shape(train[key]), shape(test[key]), test["scale"].to(device)
    centre = y[~val].mean(0, keepdim=True) if key == "position" else y[~val].median(0, keepdim=True).values
    spread = y[~val].std(0, keepdim=True).clamp_min(1e-6)

    def errors(pred):   # metres: Euclidean for the position, absolute otherwise
        return (pred - y_test).norm(dim=-1) * scale

    def r2(pred):
        return 1 - float(((pred - y_test) ** 2).sum() / ((y_test - y_test.mean(0, keepdim=True)) ** 2).sum())

    table = {}
    for layer in sorted(train["feats"][place]):
        x, x_test = train["feats"][place][layer].float().to(device), test["feats"][place][layer].float().to(device)
        mean, std = x[~val].mean(0, keepdim=True), x[~val].std(0, keepdim=True).clamp_min(1e-6)
        x, x_test = (x - mean) / std, (x_test - mean) / std
        target = (y - centre) / spread
        preds = {"baseline": centre.expand_as(y_test),
                 "ridge": ridge(x[~val], target[~val], x[val], target[val], x_test) * spread + centre,
                 "mlp": mlp(x[~val], target[~val], x[val], target[val], x_test) * spread + centre}
        cell = {}
        for name, pred in preds.items():
            e = errors(pred)
            cell[name] = round(float(e.median()), 3)
            cell[f"{name}_mean"] = round(float(e.mean()), 3)
            if name != "baseline":
                cell[f"{name}_r2"] = round(r2(pred), 3)
        table[layer] = cell
        print(f"{place} -> {key}, layer {layer}: {cell}", flush=True)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--ground-objects", required=True)
    parser.add_argument("--output", required=True, help="path prefix of the result file")
    parser.add_argument("--train-rows", type=int, default=16000)
    parser.add_argument("--test-rows", type=int, default=0, help="0: all labelled rows")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
    from fusion_gv.infer_gvjepa import _load_checkpoint
    from jepa3d.model import build_model_from_config
    from jepa3d.tools.blind_check import set_mode
    from jepa3d.train import load_config

    cfg = load_config(args.config)
    cfg["data"]["val_num_workers"] = args.num_workers
    cfg["data"]["delexicalize_eval"] = 0.0
    cfg["data"]["ground_objects"] = args.ground_objects
    device = torch.device("cuda")
    model = build_model_from_config(cfg)
    step = _load_checkpoint(model, args.checkpoint)
    model.to(device).eval()
    if model.pointers is None:
        raise ValueError("the model has no object placeholders (slots.mode: pointer)")
    model.keep_pointer_scores = True
    set_mode(model, "real")
    taps = Taps(model)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sets = {}
    for name, path, wanted in (("train", args.train_manifest, args.train_rows), ("test", args.test_manifest, args.test_rows)):
        subset = output.with_name(f"{output.name}.{name}.rows.jsonl")
        rows = pick_rows(path, wanted, subset)
        print(f"[{name}] {rows} rows of {path}", flush=True)
        sets[name] = collect(model, taps, cfg, str(subset), args, device)
        subset.unlink()
        print(f"[{name}] {len(sets[name]['group'])} names, {len(set(sets[name]['group']))} scenes", flush=True)
    del model
    torch.cuda.empty_cache()
    overlap = set(sets["train"]["group"]) & set(sets["test"]["group"])
    results = {"config": args.config, "checkpoint": args.checkpoint, "step": step,
               "names": {k: len(v["group"]) for k, v in sets.items()},
               "scenes": {k: len(set(v["group"])) for k, v in sets.items()}, "scenes_in_both": len(overlap),
               "pointing": round(float(sets["test"]["hit"].mean()), 4), "probes": {}}
    for label, place, key in (("placeholder -> ray depth", "token", "ray_depth"),
                              ("placeholder -> position", "token", "position"), ("cell -> depth", "cell", "depth")):
        results["probes"][label] = fit(sets["train"], sets["test"], place, key, device)
        output.with_name(output.name + ".json").write_text(json.dumps(results, indent=1))
    print(f"wrote {output}.json")


if __name__ == "__main__":
    main()
