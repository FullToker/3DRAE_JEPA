#!/usr/bin/env python3
"""Numeric questions as an evaluation set for models without a numeric head.

The models answer by picking the nearest answer text (jepa3d/tools/eval_numeric.py). A numeric question
has no options, so its candidates are every answer text that the training rows of the same question type
and unit have ("1.1 meters", "3", "19 square meters"): the answer vocabulary, numeric_vocab.json.

Two sets:
    holdout    the numeric rows of the held-out scenes (crc32("<subset>/<scene>") % 20 == 0, the rule of
               jepa3d/tools/add_hard_negatives.py), which the training set never had; capped per
               question type and unit. Short answers as in training (jepa3d/answer.py).
    vsibench   VSI-Bench's numeric questions (jepa3d/tools/make_vsibench_manifest.py --numeric). The
               benchmark gives plain numbers; the candidates are the training answers in the benchmark's
               unit (count, meters, centimeters, square meters).

Every output row gets "numeric": {"vocab": <key of numeric_vocab.json>, "value": <true value in the
vocabulary's unit>} and "type". Vocabulary: {key: {"unit", "texts", "values", "counts", "median"}},
counted on the training scenes only; "median" is the training median, the constant-answer baseline.

Usage (from the repo root):
    python jepa3d/tools/make_numeric_eval.py --mix data/mix_vsi_spar_train_f8.jsonl \
        --vsibench experiments/balnum_v1/data/vsibench_test_numeric_posed_f8.jsonl \
        --output-dir experiments/eval_more/numeric/raw
"""

import argparse
import json
import random
import statistics
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jepa3d.answer import short_answer
from jepa3d.balance import KIND_OF, NUMBER

KIND_OF = {**KIND_OF, "absolute_direction_object": "angle"}
# VSI-Bench type -> (unit of its plain numbers, training vocabularies with that unit)
BENCH = {"object_counting": ("", ["spar/obj_count/", "vsi590k/absolute_count/"]),
         "object_abs_distance": ("meters", ["vsi590k/absolute_distance_object/meters"]),
         "object_size_estimation": ("centimeters", ["vsi590k/absolute_size_object/centimeters"]),
         "room_size_estimation": ("square meters", ["spar/room_size/square meters",
                                                    "vsi590k/absolute_size_room/square meters"])}


def parse(row: dict):
    """-> (vocabulary key, short answer, value) of a numeric training row, or None."""
    kind = str(row.get("question_type"))
    if kind not in KIND_OF:
        return None
    short = short_answer(row)
    match = NUMBER.match(short[0].strip().lower()) if short else None
    if not match:
        return None
    return f"{row['source']}/{kind}/{match.group(2).strip()}", short[0], float(match.group(1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mix", required=True, help="the mix manifest before the scene holdout")
    parser.add_argument("--vsibench", required=True, help="numeric VSI-Bench manifest with object slots")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--holdout-mod", type=int, default=20)
    parser.add_argument("--max-per-key", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    counts, holdout, skipped = defaultdict(Counter), defaultdict(list), Counter()
    values = {}
    with open(args.mix) as f:
        for line in f:
            row = json.loads(line)
            if str(row.get("question_type")) not in KIND_OF:
                continue
            parsed = parse(row)
            if parsed is None:
                skipped[f"{row['source']}/{row['question_type']}"] += 1
                continue
            key, text, value = parsed
            if zlib.crc32(f"{row['subset']}/{row['scene']}".encode()) % args.holdout_mod == 0:
                holdout[key].append((row, value))
            else:
                counts[key][text] += 1
                values[text] = value

    vocab = {}
    for key, texts in sorted(counts.items()):
        order = sorted(texts, key=lambda t: values[t])
        spread = [values[t] for t in order for _ in range(texts[t])]
        vocab[key] = {"unit": key.rsplit("/", 1)[1], "texts": order, "values": [values[t] for t in order],
                      "counts": [texts[t] for t in order], "median": statistics.median(spread)}
    for kind, (unit, sources) in BENCH.items():
        merged = Counter()
        for source in sources:
            merged.update(dict(zip(vocab[source]["texts"], vocab[source]["counts"])))
        order = sorted(merged, key=lambda t: values[t])
        spread = [values[t] for t in order for _ in range(merged[t])]
        vocab[f"vsibench/{kind}"] = {"unit": unit, "texts": order, "values": [values[t] for t in order],
                                     "counts": [merged[t] for t in order], "median": statistics.median(spread)}

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "numeric_vocab.json").write_text(json.dumps(vocab))
    rng, kept = random.Random(args.seed), Counter()
    with open(out / "holdout_numeric.jsonl", "w") as f:
        for key in sorted(holdout):
            rows = holdout[key]
            if key not in vocab:
                skipped[f"no_vocabulary/{key}"] += len(rows)
                continue
            rows = rng.sample(rows, args.max_per_key) if len(rows) > args.max_per_key else rows
            for n, (row, value) in enumerate(rows):
                row.update({"id": f"{key}/{n}", "type": f"{row['source']}/{row['question_type']}",
                            "candidates": [], "numeric": {"vocab": key, "value": value}})
                f.write(json.dumps(row) + "\n")
            kept[key] = len(rows)
    bench = Counter()
    with open(args.vsibench) as src, open(out / "vsibench_numeric.jsonl", "w") as f:
        for line in src:
            row = json.loads(line)
            try:
                value = float(row["target"])
            except ValueError:
                value = 0.0
            if row["type"] not in BENCH or value <= 0:
                skipped[f"vsibench/{row['type']}"] += 1
                continue
            row["numeric"] = {"vocab": f"vsibench/{row['type']}", "value": value}
            f.write(json.dumps(row) + "\n")
            bench[row["type"]] += 1
    stats = {"vocabulary": {k: {"answers": len(v["texts"]), "training_rows": sum(v["counts"]),
                                "range": [v["values"][0], v["values"][-1]], "median": v["median"]}
                            for k, v in vocab.items()},
             "holdout_rows": dict(kept), "holdout_rows_available": {k: len(v) for k, v in holdout.items()},
             "vsibench_rows": dict(bench), "skipped": dict(skipped)}
    (out / "numeric.stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
