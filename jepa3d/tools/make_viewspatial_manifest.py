#!/usr/bin/env python3
"""ViewSpatial-Bench, the ScanNet part -> posed evaluation manifest.

Two of the benchmark's five question types use ScanNet validation frames and are kept:
    Camera perspective - Relative Direction                     1 image
    Person perspective - Scene Simulation Relative Direction    2-32 images
        ("If you stand at television facing counter, where is sink?")
The other three use MS-COCO images, which have no camera poses, and are left out.

Questions and options are the benchmark's own; only the "A. " letter prefix is removed. The images
are the benchmark's files (<scene>/original_images/<raw frame id>.jpg); the pose of each is that of
the same raw frame in source_data/scannet/posed_images (jepa3d/frame_pool.py), the intrinsics are
the scan's, scaled to the size of the benchmark's file. Rows with a frame that has no valid pose
are dropped and counted. --check N compares N of the benchmark's images with the server's frame of
the same id (mean absolute difference of the 64 x 48 grey images, 0-255).

Usage (from the repo root):
    python jepa3d/tools/make_viewspatial_manifest.py --output experiments/eval_more/data/raw/viewspatial.jsonl
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jepa3d.frame_pool import load_pool
from jepa3d.paths import VJEPA_ROOT

SOURCE = VJEPA_ROOT / "source_data"
PREFIX = re.compile(r"^\s*([A-H])\s*[.:)]\s*")
TYPES = {"Camera perspective - Relative Direction": "camera_relative_direction",
         "Person perspective - Scene Simulation Relative Direction": "scene_simulation_relative_direction"}


def small(path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((64, 48), Image.BICUBIC), dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(SOURCE / "viewspatial"),
                        help="folder with ViewSpatial-Bench.json and the unpacked scannetv2_val")
    parser.add_argument("--output", required=True)
    parser.add_argument("--check", type=int, default=200)
    args = parser.parse_args()

    root = Path(args.root)
    with open(root / "ViewSpatial-Bench.json") as f:
        rows = json.load(f)
    counts, pools, sizes, differences = Counter(), {}, {}, []
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as out:
        for index, r in enumerate(rows):
            if r["question_type"] not in TYPES:
                counts["skip_coco"] += 1
                continue
            options = [PREFIX.sub("", o).strip() for o in r["choices"].split("\n") if o.strip()]
            target = PREFIX.sub("", r["answer"]).strip()
            if target not in options:
                counts["bad_answer"] += 1
                continue
            paths = [root / p.split("/", 1)[1] for p in r["image_path"]]   # drop the leading "ViewSpatial-Bench/"
            scene = paths[0].parts[-3]
            if scene not in pools:
                pool = load_pool("scannet", scene, SOURCE / "spar", SOURCE / "scannet" / "posed_images")
                pools[scene] = (pool, {f.frame_id: f for f in pool.frames})
            pool, by_id = pools[scene]
            frames = [by_id.get(int(p.stem)) for p in paths]
            if any(f is None for f in frames) or not all(p.is_file() for p in paths):
                counts["no_pose_or_image"] += 1
                continue
            intrinsics = []
            for path, frame in zip(paths, frames):
                if path not in sizes:
                    with Image.open(path) as image, Image.open(frame.image) as ours:
                        sizes[path] = (image.size, ours.size)
                    if len(differences) < args.check:
                        differences.append(float(np.abs(small(path) - small(frame.image)).mean()))
                (width, height), (w0, h0) = sizes[path]
                K = pool.K.copy()
                K[0] *= width / w0
                K[1] *= height / h0
                intrinsics.append(K.tolist())
            out.write(json.dumps({
                "images": [str(p) for p in paths], "frame_ids": [f.frame_id for f in frames],
                "intrinsics": intrinsics, "c2w": [f.c2w.tolist() for f in frames],
                "id": index, "query": r["question"], "candidates": options, "target": target,
                "answer_raw": r["answer"], "type": TYPES[r["question_type"]], "views": len(paths),
                "subset": "scannet", "scene": scene, "group_id": f"scannet/{scene}",
            }) + "\n")
            counts["ok"] += 1
            counts[f"type/{TYPES[r['question_type']]}"] += 1
    print(json.dumps({"counts": counts, "scenes": len(pools),
                      "image_sizes": Counter(str(s[0]) for s in sizes.values()),
                      "same_frame_check": {"images": len(differences),
                                           "mean_abs_difference": float(np.mean(differences)) if differences else None,
                                           "max_abs_difference": float(np.max(differences)) if differences else None}}))


if __name__ == "__main__":
    main()
