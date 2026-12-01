#!/usr/bin/env python3
"""ScanQA (val) or SQA3D (test) -> posed 8-view eval manifest for the X-encoders.

Both ask free-form questions about a ScanNet scene and are answered with a short phrase:

    ScanQA   "What color is the chair in the kitchen?" -> ["dark brown", "brown"] (1-2 accepted answers)
    SQA3D    a situation ("I am standing by the ottoman on my right facing a couple of toolboxes.")
             + a question ("What instrument in front of me is ebony and ivory?") -> "piano"

There are no answer options. The model is scored by retrieval: its prediction is compared with every
distinct reference answer of the split (the "vocabulary", written to <output>.vocab.json) and the
nearest one is its answer (jepa3d/tools/eval_suite.py). So the rows have "answers" (all accepted ones)
instead of "candidates"; "target" is the first accepted answer.

Views: 8 frames of the scene's posed pool, same quality filter + pose FPS as the VSI-Bench manifest
(jepa3d/tools/make_vsibench_manifest.py), seeded by the question id. The annotations are those shipped
with LEO (source_data/leo_annotations), already on the server.

"type": ScanQA by the question's opening words; SQA3D by its first word, as in the SQA3D paper
(what / is / how / can / which / other).

Usage (from the repo root):
    python jepa3d/tools/make_qa3d_manifest.py --dataset scanqa --stats data/frame_stats/*.jsonl \
        --output experiments/eval_suite/data/raw/scanqa_val.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jepa3d.frame_pool import load_stats, prepare_scene, sample_views, view_fields
from jepa3d.paths import VJEPA_ROOT

SOURCE = VJEPA_ROOT / "source_data"
LEO = SOURCE / "leo_annotations" / "annotations" / "instruction"
SCANQA_TYPES = (("what color", "what color"), ("what is the color", "what color"), ("how many", "how many"),
                ("where", "where"), ("what shape", "what shape"), ("what type", "what kind"),
                ("what kind", "what kind"), ("which", "which"), ("what", "what"))
SQA3D_TYPES = ("what", "is", "how", "can", "which")


def scanqa_rows():
    with open(LEO / "scanqa" / "ScanQA_v1.0_val.json") as f:
        for r in json.load(f):
            question = r["question"].strip()
            low = question.lower()
            yield {"id": r["question_id"], "scene": r["scene_id"], "query": question, "answers": r["answers"],
                   "type": next((name for prefix, name in SCANQA_TYPES if low.startswith(prefix)), "other")}


def sqa3d_rows():
    folder = LEO / "sqa3d"
    with open(folder / "v1_balanced_questions_test_scannetv2.json") as f:
        questions = json.load(f)["questions"]
    with open(folder / "v1_balanced_sqa_annotations_test_scannetv2.json") as f:
        answers = {a["question_id"]: a for a in json.load(f)["annotations"]}
    for q in questions:
        first = q["question"].strip().split()[0].lower()
        yield {"id": q["question_id"], "scene": q["scene_id"],
               "query": f"{q['situation'].strip()} {q['question'].strip()}",
               "answers": [a["answer"] for a in answers[q["question_id"]]["answers"]],
               "type": first if first in SQA3D_TYPES else "other",
               "situation": q["situation"], "question": q["question"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, choices=("scanqa", "sqa3d"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--stats", nargs="+", required=True)
    parser.add_argument("--num-views", type=int, default=8)
    args = parser.parse_args()

    stats = load_stats(args.stats)
    thresholds = {"min_valid_frac": 0.5, "min_median_depth": 0.6, "min_rel_sharpness": 0.3}
    counts, types, scenes, vocabulary = Counter(), Counter(), {}, set()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as out:
        for r in scanqa_rows() if args.dataset == "scanqa" else sqa3d_rows():
            answers = list(dict.fromkeys(a.strip().lower() for a in r["answers"] if a.strip()))
            if not answers:
                counts["no_answer"] += 1
                continue
            scene = r["scene"]
            if scene not in scenes:
                try:
                    scenes[scene] = prepare_scene("scannet", scene, stats, SOURCE / "spar",
                                                  SOURCE / "scannet" / "posed_images", thresholds)
                except OSError:
                    scenes[scene] = None
            if scenes[scene] is None:
                counts["no_pool"] += 1
                continue
            pool, keep, dist = scenes[scene]
            frames = sample_views(pool, keep, dist, args.num_views, f"{args.dataset}:{r['id']}")
            if frames is None:
                counts["too_few_frames"] += 1
                continue
            vocabulary.update(answers)
            out.write(json.dumps({**view_fields(pool, frames), **r, "answers": answers, "target": answers[0],
                                  "source": args.dataset, "subset": "scannet", "group_id": f"scannet/{scene}"}) + "\n")
            counts["ok"] += 1
            types[r["type"]] += 1
    Path(f"{args.output}.vocab.json").write_text(json.dumps(sorted(vocabulary)))
    print(json.dumps({"dataset": args.dataset, "counts": counts, "types": types, "vocabulary": len(vocabulary),
                      "scenes_ok": sum(v is not None for v in scenes.values())}))


if __name__ == "__main__":
    main()
