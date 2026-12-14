#!/usr/bin/env python3
"""Do a frozen model's object placeholders hold the relation between the question's objects?

The model is not changed. For relative-direction questions ("standing at the A and facing the B, the C is
to my ...") the hidden states of the three names' placeholder tokens are kept at every predictor layer
(0 = the predictor's input), joined in the order (stand, face, target), and a small probe is fitted on
training scenes to give the answer among the row's options; it is tested on the holdout scenes.

The placeholders also see the question's words, so a probe can score above the majority answer without
any scene. The floor is therefore the same probe fitted and tested on states computed with ANOTHER
scene's images (the scene tokens rolled by one row in the batch; rows are ordered so that neighbours are
different scenes, the few that are not are left out):

    real well above other scene   the object states hold the relation; the model's own answer path does
                                  not use it
    real about equal other scene  the object states do not hold it: the latent lacks the information

Read places: "placeholders" (the three tokens joined, 3 h numbers) and, for models with an answer token,
"answer token" (h numbers). Probes: logistic regression and a two-layer MLP, both chosen on 10% of the
training scenes. "majority" is the most frequent answer of the training rows with the same number of
options.

Output <output>.json: {"rows", "scenes", "majority", "probes": {place: {layer: {"real": {...},
"other": {...}}}}} with accuracies overall and by number of options.

Usage (from the main checkout):
    python jepa3d/tools/latent_probe.py --config jepa3d/configs/objptr_ans_v1.yaml \
        --checkpoint experiments/objptr_ans_v1/ckpt/final.pt \
        --train-manifest experiments/objptr_v1/data/train_f8.jsonl \
        --test-manifest experiments/objptr_v1/data/holdout_f8.jsonl \
        --output experiments/latent_probe/results/objptr_ans_v1
"""

import argparse
import json
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F
from torch import nn

ANSWERS = ("left", "right", "back", "front-left", "front-right", "back-left", "back-right")
ROLES = re.compile(r"^standing at the (.+?) and facing the (.+?), the (.+?) is to my ")
KIND = "relative_direction_object"


def roles_of(row: dict):
    """-> the row's slot indices of (stand, face, target), or None if the row cannot be used."""
    if row.get("question_type") != KIND or row.get("target_short") not in ANSWERS:
        return None
    options = list(dict.fromkeys(row.get("options") or []))
    if len(options) < 2 or any(o not in ANSWERS for o in options):
        return None
    match = ROLES.match(row.get("answer_key") or "")
    names = [s.get("name") for s in row.get("slots") or []]
    if not match or len(names) != 3 or sorted(names) != sorted(match.groups()) or len(set(names)) != 3:
        return None
    return [names.index(n) for n in match.groups()]


def scene_of(row: dict) -> str:
    return str(row.get("group_id") or row.get("scene"))


def pick_rows(path: str, wanted: int, out: Path) -> int:
    """Usable direction rows, one scene after the other in turn, so that the row before is another scene."""
    by_scene = defaultdict(list)
    with open(path) as f:
        for line in f:
            if KIND not in line:
                continue
            row = json.loads(line)
            if roles_of(row) is not None:
                by_scene[scene_of(row)].append(line if line.endswith("\n") else line + "\n")
    kept, depth = 0, 0
    with open(out, "w") as g:
        while (not wanted or kept < wanted) and any(len(v) > depth for v in by_scene.values()):
            for scene in sorted(by_scene):
                if len(by_scene[scene]) > depth and (not wanted or kept < wanted):
                    g.write(by_scene[scene][depth])
                    kept += 1
            depth += 1
    return kept


class Taps:
    """Hidden states of every predictor layer: the placeholder tokens (N, h) and the answer token (B, h).
    Inside the predictor the sequence is [scene, question, placeholders, answer token]."""

    def __init__(self, model):
        self.model, self.tokens, self.answer = model, {}, {}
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
        has_answer = self.model.answer_proj is not None
        end = hidden.shape[1] - has_answer
        self.tokens[layer] = hidden[:, end - count:end][rows, column].detach()
        if has_answer:
            self.answer[layer] = hidden[:, -1].detach()


@torch.no_grad()
def collect(model, taps, cfg, manifest: str, mode: str, args, device) -> dict:
    """mode "real" or "shuffled" -> {"feats": {place: {layer: (n, d)}}, "label", "allowed", "group"}."""
    from jepa3d.data import build_loader
    from jepa3d.tools.blind_check import set_mode, slots_of

    set_mode(model, mode)
    feats = {"placeholders": defaultdict(list), "answer token": defaultdict(list)}
    labels, allowed, groups, left_out = [], [], [], 0
    loader = build_loader([manifest], cfg, args.batch_size, train=False)
    for step, batch in enumerate(loader):
        slots = batch.get("slots")
        if slots is None:
            continue
        images = batch["images_vggt"].to(device, non_blocking=True)
        cams = batch["images_jepa"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch), ground=batch.get("ground"))
        first = torch.searchsorted(slots["row"], torch.arange(len(batch["rows"])))
        scenes = [scene_of(r) for r in batch["rows"]]
        keep_rows, index = [], []
        for i, row in enumerate(batch["rows"]):
            roles = roles_of(row)
            if roles is None:
                continue
            if mode == "shuffled" and scenes[i] == scenes[i - 1]:   # the rolled scene is the row's own
                left_out += 1
                continue
            keep_rows.append(i)
            index.append([int(first[i]) + r for r in roles])
            options = row["options"]
            labels.append(ANSWERS.index(row["target_short"]))
            allowed.append([a in options for a in ANSWERS])
            groups.append(scenes[i])
        if not keep_rows:
            continue
        index = torch.tensor(index, device=device)
        keep_rows = torch.tensor(keep_rows, device=device)
        for layer in args.layers:
            feats["placeholders"][layer].append(taps.tokens[layer][index].flatten(1).float().cpu().half())
            if taps.answer:
                feats["answer token"][layer].append(taps.answer[layer][keep_rows].float().cpu().half())
        if step % 50 == 0:
            print(f"  [{Path(manifest).stem} {mode}] batch {step}/{len(loader)}, rows {len(labels)}", flush=True)
    del model._pool_visual
    out = {"label": torch.tensor(labels), "allowed": torch.tensor(allowed), "group": groups, "left_out": left_out,
           "feats": {place: {layer: torch.cat(parts) for layer, parts in by.items()} for place, by in feats.items() if by}}
    return out


def accuracy(logits, label, allowed) -> dict:
    hit = (logits.masked_fill(~allowed, float("-inf")).argmax(1) == label).float()
    out = {"all": round(float(hit.mean()), 4)}
    for count in (2, 3, 4):
        keep = allowed.sum(1) == count
        if keep.any():
            out[f"options_{count}"] = round(float(hit[keep].mean()), 4)
    return out


def fit(x, y, ok, val, x_test, hidden: int, epochs: int, seed: int = 0) -> torch.Tensor:
    """Standardized x (n, d) -> test logits (m, 7) of the epoch best on the validation scenes.
    hidden 0: logistic regression."""
    torch.manual_seed(seed)
    if hidden:
        net = nn.Sequential(nn.Dropout(0.2), nn.Linear(x.shape[1], hidden), nn.GELU(), nn.Dropout(0.2),
                            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, len(ANSWERS)))
    else:
        net = nn.Linear(x.shape[1], len(ANSWERS))
    net.to(x.device)
    tx, ty, tok = x[~val], y[~val], ok[~val]
    optimizer = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 5e-4, total_steps=epochs * (len(tx) // 256 + 1))
    best = (-1.0, None)
    for _ in range(epochs):
        net.train()
        for index in torch.randperm(len(tx), device=x.device).split(256):
            loss = F.cross_entropy(net(tx[index]).masked_fill(~tok[index], float("-inf")), ty[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        net.eval()
        with torch.no_grad():
            score = accuracy(net(x[val]), y[val], ok[val])["all"]
            if score > best[0]:
                best = (score, net(x_test))
    return best[1]


def probe(train: dict, test: dict, place: str, layer: int, device, epochs: int) -> dict:
    val = torch.tensor([zlib.crc32(g.encode()) % 10 == 0 for g in train["group"]], device=device)
    if not val.any() or val.all():   # a handful of scenes only (smoke runs)
        val = torch.arange(len(val), device=device) % 10 == 0
    x, x_test = train["feats"][place][layer].float().to(device), test["feats"][place][layer].float().to(device)
    mean, std = x[~val].mean(0, keepdim=True), x[~val].std(0, keepdim=True).clamp_min(1e-6)
    x, x_test = (x - mean) / std, (x_test - mean) / std
    y, ok = train["label"].to(device), train["allowed"].to(device)
    y_test, ok_test = test["label"].to(device), test["allowed"].to(device)
    return {"linear": accuracy(fit(x, y, ok, val, x_test, 0, epochs), y_test, ok_test),
            "mlp": accuracy(fit(x, y, ok, val, x_test, 1024, epochs), y_test, ok_test)}


def majority(train: dict, test: dict) -> dict:
    """The most frequent training answer among rows with the same number of options, scored on the test rows."""
    logits = torch.zeros(len(test["label"]), len(ANSWERS))
    for count in (2, 3, 4):
        keep = train["allowed"].sum(1) == count
        if keep.any():
            share = torch.bincount(train["label"][keep], minlength=len(ANSWERS)).float()
            logits[test["allowed"].sum(1) == count] = share
    return accuracy(logits, test["label"], test["allowed"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--output", required=True, help="path prefix of the result file")
    parser.add_argument("--train-rows", type=int, default=24000)
    parser.add_argument("--test-rows", type=int, default=0, help="0: all usable rows")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 2, 4, 6, 8])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
    from fusion_gv.infer_gvjepa import _load_checkpoint
    from jepa3d.model import build_model_from_config
    from jepa3d.train import load_config

    cfg = load_config(args.config)
    cfg["data"]["val_num_workers"] = args.num_workers
    cfg["data"]["delexicalize_eval"] = 0.0
    device = torch.device("cuda")
    model = build_model_from_config(cfg)
    step = _load_checkpoint(model, args.checkpoint)
    model.to(device).eval()
    if model.pointers is None:
        raise ValueError("the model has no object placeholders (slots.mode: pointer)")
    taps = Taps(model)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sets = {}
    for name, path, wanted in (("train", args.train_manifest, args.train_rows), ("test", args.test_manifest, args.test_rows)):
        subset = output.with_name(f"{output.name}.{name}.rows.jsonl")
        rows = pick_rows(path, wanted, subset)
        print(f"[{name}] {rows} direction rows of {path}", flush=True)
        for mode in ("real", "shuffled"):
            got = sets[name, mode] = collect(model, taps, cfg, str(subset), mode, args, device)
            print(f"[{name} {mode}] {len(got['group'])} rows, {len(set(got['group']))} scenes, "
                  f"{got['left_out']} left out (own scene)", flush=True)
        subset.unlink()
    del model
    torch.cuda.empty_cache()

    real, other = (sets["train", "real"], sets["test", "real"]), (sets["train", "shuffled"], sets["test", "shuffled"])
    results = {"config": args.config, "checkpoint": args.checkpoint, "step": step,
               "rows": {f"{n} {m}": len(v["group"]) for (n, m), v in sets.items()},
               "scenes": {n: len(set(sets[n, "real"]["group"])) for n in ("train", "test")},
               "scenes_in_both": len(set(real[0]["group"]) & set(real[1]["group"])),
               "majority": majority(*real), "probes": {}}
    print(json.dumps({k: results[k] for k in ("rows", "scenes", "scenes_in_both", "majority")}), flush=True)
    for place in real[0]["feats"]:
        results["probes"][place] = {}
        for layer in args.layers:
            cell = {"real": probe(*real, place, layer, device, args.epochs),
                    "other": probe(*other, place, layer, device, args.epochs)}
            results["probes"][place][layer] = cell
            print(f"{place}, layer {layer}: {json.dumps(cell)}", flush=True)
            output.with_name(output.name + ".json").write_text(json.dumps(results, indent=1))
    print(f"wrote {output}.json")


if __name__ == "__main__":
    main()
