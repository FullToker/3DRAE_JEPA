#!/usr/bin/env python3
"""Relative direction from where the placeholders point, with no learned relation: an upper bound.

A model with object placeholders (jepa3d/pointer.py) scores every cell of every view for each object
name of the question. Here that is all that is taken from the model. For a direction question
("standing at A and facing B, where is C"):

    1. per name: the views that hold at least `share` of the best view's probability mass, and in
       each of them the best cell -> one ray per kept view (the cameras are known)
    2. two or more rays: the point nearest to all of them (least squares) is the object's position;
       it is rejected if the rays are nearly parallel or it lies behind a camera. One ray only: no
       position; the point is put on the ray at the depth of the question's other objects (marked
       "partial": such a question is not a clean test)
       "<scores>@top2 / top3": the two / three views with the highest best cell instead, always triangulated
    3. the answer follows from the three positions with the benchmark's rule (azimuth of C seen from
       A when facing B; left / right, + back, or quadrants)

So the number says how far the present grounding goes if the relation were computed exactly.

Sources ("<scores>@<share>"): scores "init" (dino.txt's untrained match, what the placeholder starts
from) or "l<k>" (the pointing head after predictor layer k). On rows with true object centres
(holdout; jepa3d/ground.py) also "true" (the rule on the true centres: the ceiling, and a check of the
rule), "l<k>@gtviews" (the views that really show the object, the model's best cell in each) and
"l<k>@gtdepth" (the model's single best ray with the true depth along it: pointing + a perfect depth).

Rows: VSI-Bench rows of type object_rel_direction_* ("candidates") and VSI-590K rows of type
relative_direction_object ("options", "target_short"); all other rows of a manifest are skipped.

Output: <output>.json {set: {"questions", "unparsed", "acc": {group: {source: {"all", "full", "n",
"n_full"}}}, "names": {source: {"triangulated", "views", "error_m", ...}}}}, <output>.<set>.jsonl one
record per question.

Usage (from the main checkout, the code may be another worktree):
    python jepa3d/tools/triangulate_direction.py --config jepa3d/configs/objptr_ans_v1.yaml \
        --checkpoint experiments/objptr_ans_v1/ckpt/final.pt \
        --manifests experiments/eval_suite/data/vsibench_test.jsonl experiments/objptr_v1/data/holdout_f8.jsonl \
        --ground-objects experiments/objptr_v1/data/scene_objects.json \
        --output experiments/tri_direction/results/objptr_ans_v1
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

SHARES = (0.1, 0.3, 0.5)
TOPS = (2, 3)
INIT_TAU = 0.2            # jepa3d.pointer.ObjectPointers: temperature of the untrained weights at the start
MIN_SPREAD = 5e-4         # smallest eigenvalue of the rays' normal matrix / weight: about 2.5 degrees between two rays
BENCH = re.compile(r"standing by the (.+?) and facing the (.+?), is the (.+?) to ")
TRAIN = (re.compile(r"^Standing at the (.+) and facing the (.+), the (.+) is "),
         re.compile(r"^From the (.+), looking toward the (.+), the (.+) is "),
         re.compile(r"^If I stand at the (.+) facing the (.+), the (.+) is "))
BENCH_OPTIONS = {"easy": 2, "medium": 3, "hard": 4}


def azimuth(stand, face, target, up) -> float:
    """Clockwise angle (deg, seen from above) of target for "stand, face"; positive = right."""
    flat = lambda x: x - (x @ up) * up
    forward, delta = flat(face - stand), flat(target - stand)
    right = np.cross(forward, up)
    return float(np.degrees(np.arctan2(delta @ right / max(np.linalg.norm(right), 1e-9),
                                       delta @ forward / max(np.linalg.norm(forward), 1e-9))))


def direction_answer(options: int, angle: float) -> str:
    """The answer among 2 (left / right), 3 (+ back: 135 degrees or more) or 4 (quadrants) options."""
    side = "right" if angle > 0 else "left"
    if options == 2:
        return side
    if options == 3:
        return "back" if abs(angle) >= 135 else side
    return ("front-" if abs(angle) < 90 else "back-") + side


def is_direction(row: dict) -> bool:
    return (str(row.get("type", "")).startswith("object_rel_direction")
            or row.get("question_type") == "relative_direction_object")


def parse(row: dict):
    """-> (slot indices of stand, face, target; number of options; the answer; group name), or None."""
    slots = row.get("slots") or []
    index = {}
    for i, slot in enumerate(slots):
        for name in (slot.get("name"), slot.get("lookup")):
            if name:
                index.setdefault(str(name).lower(), i)
    if "candidates" in row:   # VSI-Bench
        question = row["query"].split("\n")[0].lower()
        match = BENCH.search(question)
        if not match:
            return None
        roles = []
        for g in (1, 2, 3):
            slot = index.get(match.group(g))
            if slot is None:   # the slot whose character span lies in the name's span
                start, end = match.span(g)
                inside = [i for i, s in enumerate(slots) if any(a < end and b > start for a, b in s.get("spans") or [])]
                slot = inside[0] if inside else None
            roles.append(slot)
        kind = str(row["type"])
        options, answer, group = BENCH_OPTIONS.get(kind.rsplit("_", 1)[-1]), str(row["target"]).lower(), kind
    else:                     # VSI-590K
        roles = None
        for pattern in TRAIN:
            match = pattern.match(row["target"])
            if match:
                roles = [index.get(name.lower()) for name in match.groups()]
                break
        options = len(dict.fromkeys(row.get("options") or []))
        answer, group = row.get("target_short"), f"relative_direction_object/{options}"
    if not roles or None in roles or len(set(roles)) != 3 or options not in (2, 3, 4) or not answer:
        return None
    return roles, options, answer, group


def triangulate(rays: torch.Tensor, centres: torch.Tensor, weights: torch.Tensor):
    """rays (n, 6) Plucker (unit direction, moment), centres (n, 3) of their cameras, weights (n,) ->
    (point (3,), mean distance to the rays), or None: fewer than two rays, rays nearly parallel, or the
    point behind one of the cameras."""
    if len(rays) < 2:
        return None
    rays, centres, weights = rays.double(), centres.double(), weights.double()
    d, foot = rays[:, :3], torch.cross(rays[:, :3], rays[:, 3:], dim=-1)   # the line's point nearest to the origin
    normal = torch.eye(3, dtype=torch.float64, device=rays.device)[None] - d[:, :, None] * d[:, None, :]
    A = (weights[:, None, None] * normal).sum(0)
    if torch.linalg.eigvalsh(A)[0] / weights.sum() < MIN_SPREAD:
        return None
    b = (weights[:, None] * (normal @ foot[:, :, None]).squeeze(-1)).sum(0)
    point = torch.linalg.solve(A, b)
    if (((point - centres) * d).sum(-1) <= 0).any():
        return None
    gap = (torch.cross(point.expand_as(d), d, dim=-1) - rays[:, 3:]).norm(dim=-1)
    return point, float((gap * weights).sum() / weights.sum())


def kept_views(scores: torch.Tensor, views: int, share: float):
    """scores (V * P,), -inf on padded cells -> (cell index of the best cell of each kept view, its view's mass)."""
    mass = scores.softmax(-1).view(views, -1)
    per_view = mass.sum(-1)
    keep = (per_view >= share * per_view.max()).nonzero().squeeze(-1)
    cells = mass[keep].argmax(-1) + keep * mass.shape[1]
    return cells, per_view[keep]


def locate(scores, rays, centres, views: int, share=None, use=None, top=None):
    """One name -> {"point" (3,) or None, "ray" (6,) and "centre" (3,) of the best kept view, "views" kept}.
    use: views to take instead of those chosen by `share` (the views that really show the object);
    top: the `top` views with the highest best cell instead (always two or more rays)."""
    cells_per_view = scores.shape[0] // views
    if top is not None:
        best, cell = scores.view(views, -1).max(-1)
        keep = best.topk(min(top, views)).indices
        cells, weights = cell[keep] + keep * cells_per_view, torch.ones(len(keep), device=scores.device)
    elif use is not None:
        keep = torch.tensor(sorted(set(use)), device=scores.device, dtype=torch.long)
        mass = scores.softmax(-1).view(views, -1)[keep]
        cells, weights = mass.argmax(-1) + keep * cells_per_view, torch.ones(len(keep), device=scores.device)
    else:
        cells, weights = kept_views(scores, views, share)
    if not len(cells):
        return {"point": None, "ray": None, "centre": None, "views": 0, "gap": None}
    view = torch.div(cells, cells_per_view, rounding_mode="floor")
    solved = triangulate(rays[cells], centres[view], weights)
    best = int(weights.argmax())
    return {"point": None if solved is None else solved[0], "gap": None if solved is None else solved[1],
            "ray": rays[cells[best]].double(), "centre": centres[view[best]].double(), "views": len(cells)}


def positions(found: list):
    """Three located names -> ((3, 3) float64 positions, number with a triangulated point). A name with one
    ray is put on it at the median depth of the question's triangulated names (1 scene unit without any)."""
    depths = [float((f["point"] - f["centre"]).norm()) for f in found if f["point"] is not None]
    depth = float(np.median(depths)) if depths else 1.0
    out = []
    for f in found:
        if f["point"] is not None:
            out.append(f["point"])
        elif f["ray"] is not None:
            out.append(f["centre"] + depth * f["ray"][:3])
        else:
            return None, 0
    return torch.stack(out).cpu().numpy(), len(depths)


def summarize(records: list, sources: list) -> dict:
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    names = defaultdict(lambda: defaultdict(list))
    for rec in records:
        for source in sources:
            got = rec["sources"].get(source)
            if got is None:
                continue
            hit = int(got["answer"] == rec["target"])
            for group in ("all", rec["group"]):
                cell = acc[group][source]
                cell[0] += hit
                cell[2] += 1
                if got["triangulated"] == 3:
                    cell[1] += hit
                    cell[3] += 1
            for item in got.get("names") or []:
                names[source]["triangulated"].append(float(item["triangulated"]))
                names[source]["views"].append(item["views"])
                if item.get("error_m") is not None:
                    names[source]["error_m" if item["triangulated"] else "ray_error_m"].append(item["error_m"])
    for group in {"all"} | {r["group"] for r in records}:   # always the group's most frequent answer
        mine = [r["target"] for r in records if group in ("all", r["group"])]
        acc[group]["majority"] = [max(mine.count(t) for t in set(mine)), 0, len(mine), 0]
    table = {g: {s: {"all": round(c[0] / max(c[2], 1), 4), "n": c[2], "full": round(c[1] / max(c[3], 1), 4),
                     "n_full": c[3]} for s, c in by.items()} for g, by in sorted(acc.items())}
    stats = {}
    for source, by in names.items():
        stats[source] = {"names": len(by["triangulated"]), "triangulated": round(float(np.mean(by["triangulated"])), 4),
                         "views": round(float(np.mean(by["views"])), 2)}
        for key in ("error_m", "ray_error_m"):
            if by[key]:
                stats[source][f"{key}_median"] = round(float(np.median(by[key])), 3)
                stats[source][f"{key}_n"] = len(by[key])
        if by["error_m"]:
            stats[source]["error_under_0.5m"] = round(float(np.mean(np.array(by["error_m"]) < 0.5)), 4)
    return {"acc": table, "names": stats}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--ground-objects", help="scene_objects.json: true centres for the rows with \"ground\" labels")
    parser.add_argument("--output", required=True, help="path prefix of the result files")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="debug: first N direction rows of each manifest")
    args = parser.parse_args()

    from jepa3d.paths import expand_paths  # noqa: F401  (sets sys.path for fusion_gv)
    from fusion_gv.infer_gvjepa import _load_checkpoint
    from jepa3d.data import build_loader
    from jepa3d.model import build_model_from_config
    from jepa3d.tools.blind_check import set_mode, slots_of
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
    layers = list(model.pointers.layers)
    sources = [f"{key}@{pick}" for key in ["init"] + [f"l{k}" for k in layers]
               for pick in list(SHARES) + [f"top{t}" for t in TOPS]]
    extra = ["true"] + [f"l{k}@{pick}" for k in layers for pick in ("gtviews", "gtdepth")]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results = {"config": args.config, "checkpoint": args.checkpoint, "step": step, "sets": {}}
    for path in args.manifests:
        name = Path(path).stem
        kept, unparsed, total = [], 0, 0
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                if not is_direction(row):
                    continue
                total += 1
                if parse(row) is None:
                    unparsed += 1
                elif not args.limit or len(kept) < args.limit:
                    kept.append(line if line.endswith("\n") else line + "\n")
        subset = output.with_name(f"{output.name}.{name}.rows.jsonl")
        subset.write_text("".join(kept))
        print(f"[{name}] direction rows {total}, unparsed {unparsed}, used {len(kept)}", flush=True)
        records = []
        if kept:
            loader = build_loader([str(subset)], cfg, args.batch_size, train=False)
            with torch.no_grad():
                for batch in loader:
                    images = batch["images_vggt"].to(device, non_blocking=True)
                    cams = batch["images_jepa"].to(device, non_blocking=True)
                    ground = batch.get("ground")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        model.predict_embedding(images, cams, batch["query"], slots=slots_of(model, batch), ground=ground)
                    sc = model.pointer_scores
                    w2c = cams[..., 9:].float().unflatten(-1, (4, 4))
                    centres = -(w2c[..., :3, :3].transpose(-1, -2) @ w2c[..., :3, 3:]).squeeze(-1)   # (B, V, 3)
                    first = torch.searchsorted(sc["rows"], torch.arange(len(batch["rows"]), device=device))
                    truth = {}
                    if ground is not None:
                        for g, (r, s) in enumerate(zip(ground["row"].tolist(), ground["slot"].tolist())):
                            truth[r, s] = (ground["target"][g].double(), float(ground["scale"][g]),
                                           [v[0] for v in ground["views"][g] or [] if v[3] == 1])
                    for b, row in enumerate(batch["rows"]):
                        roles, options, answer, group = parse(row)
                        views = int(sc["valid"][b].sum())
                        cells = sc["rays"].shape[1] // sc["valid"].shape[1]
                        rays, cam = sc["rays"][b, :views * cells], centres[b, :views]
                        c2w0 = np.array(row["c2w"][0], dtype=np.float64)
                        up = np.linalg.inv(c2w0)[:3, 2].copy()
                        scale = float(batch["slots"]["scale"][int(first[b])])
                        known = [truth.get((b, s)) for s in roles]
                        rec = {"id": row.get("id"), "subset": row.get("subset"), "scene": row.get("scene"),
                               "group": group, "options": options, "target": answer, "sources": {}}

                        def solve(source, scores_of, use=None, share=None, top=None, depth=False):
                            found = [locate(scores_of[int(first[b]) + s][:views * cells], rays, cam, views, share,
                                            None if use is None else use[i], top) for i, s in enumerate(roles)]
                            if depth:   # the best ray with the true depth: the point of the ray nearest to the true centre
                                found = [locate(scores_of[int(first[b]) + s][:views * cells], rays, cam, views, 1.0)
                                         for s in roles]
                                for f, k in zip(found, known):
                                    d, c = f["ray"][:3], f["centre"]
                                    f["point"] = c + ((k[0].to(c) - c) @ d) * d
                            where, count = positions(found)
                            if where is None:
                                return
                            angle = azimuth(*where, up)
                            items = []
                            for f, k in zip(found, known):
                                error = None
                                if k is not None and f["point"] is not None:
                                    error = float((f["point"].cpu() - k[0]).norm()) * k[1]
                                elif k is not None and f["ray"] is not None:   # one ray: distance of the true centre to it
                                    ray = f["ray"].cpu()
                                    error = float((torch.cross(k[0], ray[:3], dim=-1) - ray[3:]).norm()) * k[1]
                                items.append({"triangulated": f["point"] is not None, "views": f["views"],
                                              "error_m": error})
                            rec["sources"][source] = {"answer": direction_answer(options, angle),
                                                      "angle": round(angle, 1), "triangulated": count, "names": items}

                        for key in ["init"] + layers:
                            table = sc[key]
                            if key == "init":   # standardized over the row's cells, as the placeholder's own weights
                                real = ~torch.isinf(table)
                                mean = table.masked_fill(~real, 0).sum(-1, keepdim=True) / real.sum(-1, keepdim=True)
                                std = ((table - mean).masked_fill(~real, 0).square().sum(-1, keepdim=True)
                                       / real.sum(-1, keepdim=True)).sqrt()
                                table = ((table - mean) / std.clamp_min(1e-6) / INIT_TAU).masked_fill(~real, float("-inf"))
                            label = key if key == "init" else f"l{key}"
                            for share in SHARES:
                                solve(f"{label}@{share}", table, share=share)
                            for top in TOPS:
                                solve(f"{label}@top{top}", table, top=top)
                            if key != "init" and all(k is not None for k in known):
                                solve(f"{label}@gtdepth", table, depth=True)
                            if key != "init" and all(k is not None and k[2] for k in known):
                                solve(f"{label}@gtviews", table, use=[[v for v in k[2] if v < views] for k in known])
                        if all(k is not None for k in known):
                            angle = azimuth(*(k[0].numpy() for k in known), up)
                            rec["sources"]["true"] = {"answer": direction_answer(options, angle), "angle": round(angle, 1),
                                                      "triangulated": 3, "names": []}
                        rec["scale"] = scale
                        rec["visible_views"] = [None if k is None else len([v for v in k[2] if v < views]) for k in known]
                        records.append(rec)
        with open(output.with_name(f"{output.name}.{name}.jsonl"), "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        subset.unlink()
        summary = summarize(records, sources + extra)
        seen = [n for rec in records for n in rec["visible_views"] if n is not None]
        visible = {"names": len(seen), **{f"in_{k}_views": round(float(np.mean([min(n, 3) == k for n in seen])), 4)
                                          for k in (0, 1, 2, 3)}} if seen else None   # in_3_views: three or more
        print(name, "labelled names by the number of views that show them", visible, flush=True)
        results["sets"][name] = {"direction_rows": total, "unparsed": unparsed, "questions": len(records),
                                 "visible_views": visible, **summary}
        for group, by in summary["acc"].items():
            for source, cell in by.items():
                print(name, group, source, cell, flush=True)
        for source, stats in summary["names"].items():
            print(name, "names", source, stats, flush=True)
        output.with_name(output.name + ".json").write_text(json.dumps(results, indent=1))
    print(f"wrote {output}.json")


if __name__ == "__main__":
    main()
