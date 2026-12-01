#!/bin/bash
#SBATCH --job-name=eval_suite
#SBATCH --partition=geo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/eval_suite/logs/%x_%j.out
#SBATCH --error=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/eval_suite/logs/%x_%j.err

# experiments/eval_suite: the trained models on six evaluation sets, one record per question, with the
# real scene, another scene and no scene (jepa3d/tools/eval_suite.py).
#
#   VSI-Bench test / debiased   multiple choice, ScanNet + ScanNet++ part with poses
#   SPAR-Bench                  multiple choice, 1 / 2 / 3 / 8 views
#   MMSI-Bench                  multiple choice, cameras from VGGT
#   ScanQA val, SQA3D test      free-form short answers, scored by retrieval over the split's answers
#
# Create the log folder once: mkdir -p /glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/eval_suite/logs
#
#   MODE=data   the ScanQA / SQA3D manifests (frames + poses, object slots as in mmsibench_eval.sbatch),
#               then all six manifests tagged seen / unseen and ordered for the other-scene control
#       sbatch --job-name=suite_data --export=ALL,MODE=data jepa3d/trainbatch/eval_suite.sbatch
#   MODE=eval   RUN=<experiment> (its config jepa3d/configs/<RUN>.yaml, experiments/<RUN>/ckpt/final.pt)
#               -> experiments/eval_suite/results/<RUN>.json; LIMIT=<n>: first n rows of each set (smoke)
#       sbatch --job-name=suite_hardneg_v1 --export=ALL,MODE=eval,RUN=hardneg_v1 jepa3d/trainbatch/eval_suite.sbatch
#   MODE=summary  all results/<RUN>.json -> results/summary.json (tables for the report; CPU, a minute)
#       sbatch --gres=gpu:0 --cpus-per-task=2 --mem=16G --job-name=suite_summary --export=ALL,MODE=summary jepa3d/trainbatch/eval_suite.sbatch

set -euo pipefail
MODE=${MODE:-eval}
ROOT="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA"
VJEPA="/glob/g01-cache/pf/Yushuo/vjepa201"
CONTAINER="/glob/g01-cache/pf/Yushuo/container/vjepa21v2.sif"
EXP="experiments/eval_suite"
SRC="experiments/hardneg_v1/data"
SETS="vsibench_test vsibench_debiased sparbench mmsibench scanqa_val sqa3d_test"

cd "$ROOT"
mkdir -p "$EXP/data/raw" "$EXP/results"
PY="srun singularity exec --nv --env-file $VJEPA/.env/hf.env --env VJEPA_ROOT=$VJEPA -H $VJEPA:/home/go98qit --bind /glob/g01-cache:/glob/g01-cache $CONTAINER python3"

case "$MODE" in
data)
    for set in scanqa_val sqa3d_test; do
        if [ ! -f "$EXP/data/raw/$set.slots.jsonl" ]; then
            $PY jepa3d/tools/make_qa3d_manifest.py --dataset "${set%_*}" --stats data/frame_stats/*.jsonl \
                --output "$EXP/data/raw/$set.jsonl"
            # the vocabulary manifests of slots_data.sbatch: the same object names as in training
            $PY jepa3d/tools/precompute_slots.py --train-labels data/geo_probe/labels_train.jsonl \
                --probe experiments/point_probe_offcentre/ckpt/box05/final.pt \
                --vocab-manifests $SRC/train_f8.jsonl $SRC/holdout_f8.jsonl data/vsibench_test_posed_f8.jsonl data/vsibench_debiased_posed_f8.jsonl \
                --manifest "$EXP/data/raw/$set.jsonl" --output "$EXP/data/raw/$set.slots.jsonl"
            cp "$EXP/data/raw/$set.jsonl.vocab.json" "$EXP/data/raw/$set.slots.jsonl.vocab.json"
        fi
    done
    $PY jepa3d/tools/prepare_eval_suite.py --train $SRC/train_f8.jsonl --output-dir "$EXP/data" --manifests \
        vsibench_test=experiments/scneg_v1/data/vsibench_test_posed_f8.jsonl \
        vsibench_debiased=experiments/scneg_v1/data/vsibench_debiased_posed_f8.jsonl \
        sparbench=experiments/sparbench_eval/data/spar3d_eval9k.jsonl \
        mmsibench=experiments/mmsibench_eval/data/mmsibench_vggt.jsonl \
        scanqa_val="$EXP/data/raw/scanqa_val.slots.jsonl" \
        sqa3d_test="$EXP/data/raw/sqa3d_test.slots.jsonl"
    ;;
eval)
    echo "[$RUN] start $(date)"
    $PY jepa3d/tools/eval_suite.py --config "jepa3d/configs/$RUN.yaml" --checkpoint "experiments/$RUN/ckpt/final.pt" \
        --manifests $(for set in ${ONLY:-$SETS}; do echo "$EXP/data/$set.jsonl"; done) \
        --output "$EXP/results/$RUN${LIMIT:+_limit$LIMIT}.json" ${LIMIT:+--limit "$LIMIT"}
    ;;
summary)
    $PY jepa3d/tools/summarize_eval_suite.py --results "$EXP/results" --data "$EXP/data" --output "$EXP/results/summary.json"
    ;;
*)
    echo "unknown MODE=$MODE" >&2
    exit 1
    ;;
esac
echo "[done] $(date)"
