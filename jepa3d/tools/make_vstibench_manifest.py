#!/usr/bin/env python3
"""VSTI-Bench (VLM-3R; ScanNet validation scenes) -> posed evaluation manifest.

Questions and options are the benchmark's own; only the "A. " letter prefix is removed from the
options. Only the multiple-choice rows are kept (numeric questions cannot be scored by choosing an
option).

Views. Every question names a frame ("in frame 23 of 32"): the benchmark's frames are 32 raw frames
of the scan, np.linspace(0, N - 1, 32, dtype=int) over its N raw frames (VLM-3R,
vlm_3r_data_process/.../ScanNet/preprocess/export_sampled_frames.py; an evaluated model gets 32
frames of the video sampled the same way). The server has every 10th raw frame with its pose
(jepa3d/frame_pool.py), so each of the 32 is replaced by the nearest posed frame (at most 5 raw
frames = 1/6 s away, further only where poses are missing; "frame_shift" is the distance). The
views are in the benchmark's order, so view k is "frame k".
N is the number of instance masks of the scan (scans/<scene>/instance-filt, one per raw frame).

A question written for fewer than 32 frames ("of 31": the benchmark dropped frames without a valid
pose and numbered the rest) keeps the 32 sampled frames; "frames_named" is the number it names.

Usage (from the repo root):
    python jepa3d/tools/make_vstibench_manifest.py --output experiments/eval_more/data/raw/vstibench.jsonl
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jepa3d.frame_pool import load_pool, view_fields
from jepa3d.paths import VJEPA_ROOT

SOURCE = VJEPA_ROOT / "source_data"
PREFIX = re.compile(r"^\s*([A-H])\s*[.:)]\s*")
NAMED = re.compile(r"of (\d+)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default=str(SOURCE / "vstibench" / "test.json"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-frames", type=int, default=32)
    args = parser.parse_args()

    with open(args.input) as f:
        rows = json.load(f)
    counts, types, scenes, shifts = Counter(), Counter(), {}, []
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as out:
        for r in rows:
            if not r.get("options"):
                counts["skip_numeric"] += 1
                continue
            options = {PREFIX.match(o).group(1): PREFIX.sub("", o).strip() for o in r["options"]}
            if r["mc_answer"] not in options:
                counts["bad_answer"] += 1
                continue
            scene = Path(r["video_path"]).stem
            if scene not in scenes:
                pool = load_pool("scannet", scene, SOURCE / "spar", SOURCE / "scannet" / "posed_images")
                raw = len(list((SOURCE / "scannet" / "scans" / scene / "instance-filt").glob("*.png")))
                ids = np.array([f.frame_id for f in pool.frames])
                if not raw or not len(ids):
                    scenes[scene] = None
                else:
                    wanted = np.linspace(0, raw - 1, args.num_frames, dtype=int)
                    nearest = np.abs(ids[None] - wanted[:, None]).argmin(1)
                    scenes[scene] = (pool, [pool.frames[i] for i in nearest], wanted.tolist(),
                                     np.abs(ids[nearest] - wanted).tolist())
                    shifts += scenes[scene][3]
            if scenes[scene] is None:
                counts["no_frames"] += 1
                continue
            pool, frames, wanted, shift = scenes[scene]
            named = NAMED.search(r["question"])
            out.write(json.dumps({
                **view_fields(pool, frames),
                "frames_raw": wanted, "frame_shift": max(shift),
                "frames_named": int(named.group(1)) if named else None,
                "id": int(r["id"]),
                "query": r["question"],
                "candidates": list(options.values()),
                "target": options[r["mc_answer"]],
                "answer_raw": r["mc_answer"],
                "type": r["question_type"],
                "subset": "scannet", "scene": scene, "group_id": f"scannet/{scene}",
            }) + "\n")
            counts["ok"] += 1
            counts[f"named_{named.group(1) if named else None}"] += 1
            types[r["question_type"]] += 1
    shifts = np.array(shifts)
    print(json.dumps({"input": args.input, "counts": counts, "types": types,
                      "scenes": sum(v is not None for v in scenes.values()),
                      "frame_shift": {"mean": float(shifts.mean()), "max": int(shifts.max()),
                                      "over_5": int((shifts > 5).sum()), "frames": len(shifts)}}))


if __name__ == "__main__":
    main()
