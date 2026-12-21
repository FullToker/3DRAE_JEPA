#!/usr/bin/env python3
"""EmbodiedScan referring expressions (ScanNet) -> manifests for the segmentation head (jepa3d/seg.py).

The same source as fusion_gv's grounding data (vjepa201/dataset/convert_embodiedscan.py:
embodiedscan_infos_<split>.pkl + embodiedscan_<split>_vg.json), written again because the model now
needs each view's camera and takes the whole 1296 x 968 image (the old boxes are in a 518 x 518 centre
crop and the rows carry no camera). The source files are only read.

Per expression one row of up to --max-views views:
    the views that show the object (EmbodiedScan's visible_instance_ids; the old converter compared
    them with the bbox id, which is one off: it chose views for the neighbouring object), evenly spread;
    if there are fewer, other views of the scan fill the row (their box is null), so a row has the
    same number of views as a question row and the model must also find the right view;
    views are kept in the scan's order.
Expressions whose object is in no view are left out.

Row: {"images", "intrinsics" (3 x 3, of the stored image), "c2w" (4 x 4), "query", "target" (= query),
      "boxes" (per view [x1, y1, x2, y2] in fractions of the image, or null), "object", "scene",
      "subset": "scannet", "source": "embodiedscan"}

Rooms of the --holdout manifest (all scans of a room: scene0191_00 and scene0191_01 are one room) go to
ground_holdout.jsonl, the rest to ground_train.jsonl; counts in ground.stats.json.

Usage:
    python jepa3d/tools/make_seg_manifest.py --data-root $VJEPA_ROOT/source_data \
        --holdout experiments/objptr_v1/data/holdout_f8.jsonl --output-dir experiments/segground_v1/data
"""

import argparse
import json
import math
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)


def corners(box) -> np.ndarray:
    """[cx, cy, cz, l, w, h, alpha, beta, gamma] (Euler ZXY, EmbodiedScan) -> (8, 3) in the box's frame of reference."""
    centre, size = np.asarray(box[:3], dtype=np.float64), np.asarray(box[3:6], dtype=np.float64)
    a, b, c = (float(x) for x in box[6:9])
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    ry = np.array([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]])
    return (SIGNS * size / 2) @ (rz @ rx @ ry).T + centre


def project(points: np.ndarray, c2w: np.ndarray, K: np.ndarray, size: tuple):
    """World points -> [x1, y1, x2, y2] in fractions of the image (clipped to it), or None."""
    cam = (points - c2w[:3, 3]) @ c2w[:3, :3]
    cam = cam[cam[:, 2] > 0.05]
    if not len(cam):
        return None
    uv = cam @ K.T
    u = np.clip(uv[:, 0] / uv[:, 2] / size[0], 0, 1)
    v = np.clip(uv[:, 1] / uv[:, 2] / size[1], 0, 1)
    box = [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
    return box if box[2] - box[0] > 1e-3 and box[3] - box[1] > 1e-3 else None


def spread(items: list, k: int) -> list:
    return items if len(items) <= k else [items[int(i * len(items) / k)] for i in range(k)]


def room(scene: str) -> str:
    return scene.split("_")[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--holdout", required=True, help="manifest whose ScanNet rooms are kept out of training")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-views", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="debug: the first N expressions, prints the tally, writes nothing")
    args = parser.parse_args()

    root = Path(args.data_root)
    held = set()
    with open(args.holdout) as f:
        for line in f:
            scene = str(json.loads(line).get("scene"))
            if scene.startswith("scene"):
                held.add(room(scene))

    notes = root / "embodiedscan" / "embodiedscan"
    with open(notes / f"embodiedscan_infos_{args.split}.pkl", "rb") as f:
        scans = {s["sample_idx"]: s for s in pickle.load(f)["data_list"]
                 if s["sample_idx"].startswith("scannet/") and "cam2img" in s}
    with open(notes / f"embodiedscan_{args.split}_vg.json") as f:
        expressions = [e for e in json.load(f) if e["scan_id"].startswith("scannet/")]
    if args.limit:
        expressions = expressions[:args.limit]

    tally, views_shown, scenes = Counter(), Counter(), {"train": set(), "holdout": set()}
    rows = {"train": [], "holdout": []}
    for entry in expressions:
        scan = scans.get(entry["scan_id"])
        if scan is None:
            tally["no scan"] += 1
            continue
        target = int(entry["target_id"])
        # visible_instance_ids are positions in the scan's instance list, not bbox ids (checked on 40 scans:
        # read as positions 62% of the listed objects have their centre in the image, as bbox ids 36%)
        position = next((n for n, i in enumerate(scan["instances"]) if i["bbox_id"] == target), None)
        if position is None:
            tally["no box"] += 1
            continue
        instance = scan["instances"][position]
        # the box is in the axis-aligned frame, the camera poses in the scan's original frame
        points = corners(instance["bbox_3d"])
        unalign = np.linalg.inv(np.asarray(scan["axis_align_matrix"], dtype=np.float64))
        points = points @ unalign[:3, :3].T + unalign[:3, 3]
        K = np.asarray(scan["cam2img"], dtype=np.float64)[:3, :3]
        size = (round(2 * K[0, 2]), round(2 * K[1, 2]))   # the stored image: 1296 x 968

        shown, other = [], []
        for index, view in enumerate(scan["images"]):
            if position in view.get("visible_instance_ids", []):
                box = project(points, np.asarray(view["cam2global"], dtype=np.float64), K, size)
                (shown if box is not None else other).append((index, view, box))
            else:
                other.append((index, view, None))
        if not shown:
            tally["in no view"] += 1
            continue
        chosen = spread(shown, args.max_views)
        chosen += [(i, v, None) for i, v, _ in spread(other, args.max_views - len(chosen))]
        chosen.sort(key=lambda item: item[0])
        scene = entry["scan_id"].split("/")[1]
        part = "holdout" if room(scene) in held else "train"
        rows[part].append({
            "images": [str(root / v["img_path"]) for _, v, _ in chosen],
            "intrinsics": [K.tolist()] * len(chosen),
            "c2w": [np.asarray(v["cam2global"], dtype=np.float64).tolist() for _, v, _ in chosen],
            "query": entry["text"], "target": entry["text"], "boxes": [box for _, _, box in chosen],
            "object": entry.get("target"), "scene": scene, "subset": "scannet", "source": "embodiedscan"})
        tally[part] += 1
        scenes[part].add(scene)
        views_shown[sum(box is not None for _, _, box in chosen)] += 1

    stats = {"expressions": len(expressions), **tally, "scenes": {k: len(v) for k, v in scenes.items()},
             "held_rooms": len(held), "views_showing_the_object": dict(sorted(views_shown.items()))}
    print(json.dumps(stats, indent=1))
    if args.limit:
        print(json.dumps(rows["train"][0] if rows["train"] else rows["holdout"][0])[:1500])
        return
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for part, items in rows.items():
        with open(out / f"ground_{part}.jsonl", "w") as f:
            for row in items:
                f.write(json.dumps(row) + "\n")
    with open(out / "ground.stats.json", "w") as f:
        json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
