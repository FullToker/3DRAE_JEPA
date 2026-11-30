#!/usr/bin/env python3
"""The evaluation manifests of experiments/eval_suite: tagged seen / unseen, ordered for the other-scene control.

For every manifest given as <name>=<path>:
    "seen"   true if the row's scene is one of the training scenes (--train manifests), false if not,
             null if the row has no scene of ScanNet / ScanNet++ (MMSI-Bench)
    order    a seeded random order in which no row of a batch follows a row of its own scene, so that the
             "shuffled" control of jepa3d/tools/blind_check.py (each row gets the previous row's scene) is
             always another room (jepa3d/tools/reorder_manifest.py; here also for rows without a scene)
A <path>.vocab.json (answer vocabulary of a retrieval set, jepa3d/tools/make_qa3d_manifest.py) is copied along.
suite.stats.json: rows, scenes, seen rows, question types, options per row and same-scene neighbours left.

Usage (from the repo root):
    python jepa3d/tools/prepare_eval_suite.py --train experiments/hardneg_v1/data/train_f8.jsonl \
        --manifests vsibench_test=experiments/scneg_v1/data/vsibench_test_posed_f8.jsonl ... \
        --output-dir experiments/eval_suite/data
"""

import argparse
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jepa3d.tools.reorder_manifest import collisions


def scene_of(row: dict, index: int) -> str:
    if row.get("scene"):
        return f"{row.get('subset')}/{row['scene']}"
    return f"row/{row.get('id', index)}"   # MMSI-Bench: every question has its own images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--manifests", nargs="+", required=True, help="<name>=<path>")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train = set()
    for path in args.train:
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                train.add(f"{row.get('subset')}/{row.get('scene')}")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"train_scenes": len(train)}
    for item in args.manifests:
        name, path = item.split("=", 1)
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        scenes = [scene_of(row, i) for i, row in enumerate(rows)]
        for row, scene in zip(rows, scenes):
            row["seen"] = None if scene.startswith("row/") else scene in train
        before = len(collisions(scenes, args.batch_size))
        order = list(range(len(rows)))
        rng = random.Random(args.seed)
        rng.shuffle(order)
        for _ in range(1000):
            bad = collisions([scenes[i] for i in order], args.batch_size)
            if not bad:
                break
            for i in bad:
                j = rng.randrange(len(order))
                order[i], order[j] = order[j], order[i]
        left = len(collisions([scenes[i] for i in order], args.batch_size))
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for i in order:
                f.write(json.dumps(rows[i]) + "\n")
        vocab = Path(f"{path}.vocab.json")
        if vocab.exists():
            shutil.copy(vocab, out_dir / f"{name}.vocab.json")
        real = [s for s in scenes if not s.startswith("row/")]
        stats[name] = {"source": path, "rows": len(rows), "scenes": len(set(real)) or None,
                       "scenes_seen": len(set(real) & train) if real else None,
                       "rows_seen": sum(row["seen"] is True for row in rows),
                       "rows_unseen": sum(row["seen"] is False for row in rows),
                       "same_scene_neighbours": {"before": before, "after": left},
                       "views": dict(sorted(Counter(len(row["images"]) for row in rows).items())),
                       "options": dict(sorted(Counter(len(row.get("candidates") or []) for row in rows).items())),
                       "vocabulary": len(json.loads(vocab.read_text())) if vocab.exists() else None,
                       "rows_with_object_names": sum(bool(row.get("slots")) for row in rows),
                       "types": dict(sorted(Counter(str(row.get("type")) for row in rows).items()))}
        print(name, json.dumps({k: v for k, v in stats[name].items() if k != "types"}), flush=True)
    (out_dir / "suite.stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
