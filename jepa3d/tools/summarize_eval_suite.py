#!/usr/bin/env python3
"""Per-question records of jepa3d/tools/eval_suite.py -> one small table file for the report.

For every run, set, visual input and reading: accuracy over all rows, over the rows of seen / unseen
scenes, and per question type (and per type within seen / unseen). "top10" for the retrieval sets.
"same_choice": share of rows whose answer with another scene / no scene is the answer with the real one.

Baselines that need no model, per set (and per split, as above):
    chance      mean of 1 / options (retrieval: 1 / vocabulary)
    frequency   multiple choice: the option that is most often the right answer among the OTHER rows
                of the same question type (ties: the first option); retrieval: the type's most frequent
                first answer among the other rows. It uses the test answers themselves, so it is an
                upper bound of what answer frequencies alone give.

Usage (from the repo root):
    python jepa3d/tools/summarize_eval_suite.py --results experiments/eval_suite/results \
        --data experiments/eval_suite/data --output experiments/eval_suite/results/summary.json
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def keys_of(row: dict) -> list:
    seen = {True: "seen", False: "unseen"}.get(row.get("seen"))
    out = ["all", f"type/{row.get('type')}"]
    if seen:
        out += [seen, f"{seen}/type/{row.get('type')}"]
    return out


def table(rows: list, values: list) -> dict:
    sums = defaultdict(lambda: [0.0, 0])
    for row, value in zip(rows, values):
        for key in keys_of(row):
            sums[key][0] += value
            sums[key][1] += 1
    return {k: round(s / n, 5) for k, (s, n) in sorted(sums.items())}


def baselines(rows: list, vocabulary) -> dict:
    counts = defaultdict(Counter)
    for row in rows:
        counts[row.get("type")][str(row["target"])] += 1
    chance, frequency = [], []
    for row in rows:
        mine = counts[row.get("type")]
        target = str(row["target"])
        others = lambda text: mine[text] - (text == target)
        if vocabulary:
            chance.append(1 / len(vocabulary))
            best = max(mine, key=others)
            frequency.append(float(best in row["answers"]))
        else:
            options = [str(c) for c in row.get("candidates") or []]
            chance.append(1 / max(len(options), 1))
            frequency.append(float(bool(options) and max(options, key=others) == target))
    return {"chance": table(rows, chance), "frequency": table(rows, frequency)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    data = Path(args.data)
    summary = {"sets": {}, "runs": {}, "stats": json.loads((data / "suite.stats.json").read_text())}
    for path in sorted(data.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        vocab = path.with_suffix(".vocab.json")
        vocabulary = json.loads(vocab.read_text()) if vocab.exists() else None
        examples = {}
        for row in rows:
            examples.setdefault(str(row.get("type")), {"query": row["query"], "target": row["target"],
                                                       "candidates": row.get("candidates"),
                                                       "answers": row.get("answers"), "views": len(row["images"])})
        summary["sets"][path.stem] = {"rows": table(rows, [1.0] * len(rows)), "counts": dict(Counter(
            key for row in rows for key in keys_of(row))), **baselines(rows, vocabulary), "examples": examples}
    for path in sorted(Path(args.results).glob("*.json")):
        if path.name == Path(args.output).name or "_limit" in path.stem:
            continue
        result = json.loads(path.read_text())
        run = {}
        for name, res in result["sets"].items():
            rows = res["rows"]
            run[name] = {}
            for mode in (m for m in res if m != "rows"):
                run[name][mode] = {}
                for reading, log in res[mode].items():
                    entry = {"acc": table(rows, log["correct"])}
                    if "top10" in log:
                        entry["top10"] = table(rows, log["top10"])
                    if mode != "real":
                        real = res["real"][reading]["choice"]
                        entry["same_choice"] = table(rows, [float(a == b) for a, b in zip(log["choice"], real)])
                    else:
                        entry["top_answers"] = Counter(log["choice"]).most_common(5)
                    run[name][mode][reading] = entry
        summary["runs"][path.stem] = {"step": result.get("step"), "sets": run}
        print(path.stem, {name: {mode: {r: e["acc"]["all"] for r, e in readings.items()} for mode, readings in modes.items()}
                          for name, modes in run.items()}, flush=True)
    Path(args.output).write_text(json.dumps(summary))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
