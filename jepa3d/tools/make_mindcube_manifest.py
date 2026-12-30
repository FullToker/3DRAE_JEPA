#!/usr/bin/env python3
"""MindCube (21,154 multiple-choice questions over 2-4 images of one scene) -> posed evaluation manifest.

The benchmark has no camera poses, so they are estimated with VGGT, once per distinct image list:
    1. --views <jsonl>           the distinct image lists, as input of jepa3d/tools/estimate_vggt_poses.py
    2. --poses <poses.jsonl> --output <jsonl>   the manifest with those cameras

MindCube writes the options into the question ("... what is behind me? A. Window B. Black sofa
C. Display shelves D. Plush toy"). The text from the last " A. " on is split into the options; the
query is the text before it, unchanged. Rows whose options cannot be split into A, B, ... in order,
or whose answer letter is not among them, are dropped and counted.

"type" is the benchmark's setting (among / around / rotation / translation, the image folder),
"scene" the image group, so the other-scene control gives a row the images of another group.

Usage (from the repo root):
    python jepa3d/tools/make_mindcube_manifest.py --views experiments/eval_more/data/raw/mindcube_views.jsonl
    python jepa3d/tools/make_mindcube_manifest.py --poses <dir>/poses.jsonl --output experiments/eval_more/data/raw/mindcube.jsonl
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jepa3d.paths import VJEPA_ROOT

LETTERS = "ABCDEFGH"
NEXT = re.compile(r"\s+(?=[B-H]\.\s)")


def split_question(question: str):
    """-> (query, [options]) or None."""
    start = question.rfind(" A. ")
    if start < 0:
        return None
    parts = NEXT.split(question[start + 1:].strip())
    if len(parts) < 2 or any(not p.startswith(f"{LETTERS[i]}. ") for i, p in enumerate(parts)):
        return None
    return question[:start].strip(), [p[3:].strip() for p in parts]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(VJEPA_ROOT / "source_data" / "mindcube" / "data"))
    parser.add_argument("--input", default="raw/MindCube.jsonl", help="relative to --root")
    parser.add_argument("--views", help="write the distinct image lists here and stop")
    parser.add_argument("--poses", help="poses.jsonl of estimate_vggt_poses.py for those lists")
    parser.add_argument("--output")
    args = parser.parse_args()

    root = Path(args.root)
    with open(root / args.input) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    key_of = lambda row: "|".join(row["images"])
    if args.views:
        lists = {key_of(row): [str(root / p) for p in row["images"]] for row in rows}
        Path(args.views).parent.mkdir(parents=True, exist_ok=True)
        with open(args.views, "w") as out:
            for key, images in lists.items():
                out.write(json.dumps({"id": key, "images": images}) + "\n")
        print(json.dumps({"rows": len(rows), "image_lists": len(lists),
                          "views": Counter(len(v) for v in lists.values())}))
        return

    with open(args.poses) as f:
        poses = {p["id"]: p for p in map(json.loads, f)}
    counts = Counter()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as out:
        for row in rows:
            parsed = split_question(row["question"])
            if parsed is None:
                counts["bad_options"] += 1
                continue
            query, options = parsed
            letter = str(row["gt_answer"]).strip()
            if letter not in LETTERS[:len(options)] or len(set(options)) < len(options):
                counts["bad_answer"] += 1
                continue
            pose = poses.get(key_of(row))
            if pose is None:
                counts["no_pose"] += 1
                continue
            setting, group = Path(row["images"][0]).parts[1:3]
            out.write(json.dumps({
                "images": pose["images"], "intrinsics": pose["intrinsics"], "c2w": pose["c2w"],
                "id": row["id"], "query": query, "candidates": options,
                "target": options[LETTERS.index(letter)], "answer_raw": letter,
                "type": setting, "category": row.get("category"), "views": len(row["images"]),
                "cameras": "vggt", "subset": "mindcube", "scene": f"{setting}/{group}",
                "group_id": f"mindcube/{setting}/{group}",
            }) + "\n")
            counts["ok"] += 1
            counts[f"type/{setting}"] += 1
            counts[f"options/{len(options)}"] += 1
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
