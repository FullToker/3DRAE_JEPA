#!/usr/bin/env python3
"""A training manifest restricted to a part of its scenes (data-scale runs).

All rows of a kept scene stay, all rows of the others go, so a smaller manifest
has fewer rooms, not fewer questions per room. The scene of a row is the folder
of its first image. Scenes are put in one fixed random order (--seed) and each
fraction takes the first part of it: the 10% scenes are among the 25% scenes,
those among the 50% scenes.

Usage (from the repo root; plain python3, no GPU):
    python3 jepa3d/tools/subsample_scenes.py --manifest experiments/objptr_v1/data/train_f8.jsonl \
        --fractions 0.1 0.25 0.5 --output-dir experiments/scale_v1/data
    -> train_f8_p10.jsonl, train_f8_p25.jsonl, train_f8_p50.jsonl and subsample_stats.json
"""

import argparse
import json
import random
import re
from pathlib import Path

SCENE = re.compile(r'"images": \["([^"]+)"')


def scene_of(line: str) -> str:
    return str(Path(SCENE.search(line).group(1)).parent)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--fractions", type=float, nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        scenes = [scene_of(line) for line in f]
    order = sorted(set(scenes))
    random.Random(args.seed).shuffle(order)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.manifest).stem
    stats = {"manifest": args.manifest, "rows": len(scenes), "scenes": len(order), "seed": args.seed, "parts": {}}
    for fraction in args.fractions:
        keep = set(order[:round(fraction * len(order))])
        path = out_dir / f"{stem}_p{round(fraction * 100)}.jsonl"
        rows = 0
        with open(args.manifest, encoding="utf-8") as src, open(path, "w", encoding="utf-8") as dst:
            for line, scene in zip(src, scenes):
                if scene in keep:
                    dst.write(line)
                    rows += 1
        stats["parts"][path.name] = {"fraction": fraction, "scenes": len(keep), "rows": rows}
        print(path, stats["parts"][path.name])
    (out_dir / "subsample_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
