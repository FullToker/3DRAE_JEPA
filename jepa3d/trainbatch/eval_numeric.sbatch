#!/bin/bash
#SBATCH --job-name=eval_numeric
#SBATCH --partition=geo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/eval_more/logs/%x_%j.out
#SBATCH --error=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/eval_more/logs/%x_%j.err

# experiments/eval_more/numeric: numeric questions (counting, distance, size, room area, angle) for models
# without a numeric head. The answer is the nearest text of all training answers of the question type and
# unit (jepa3d/tools/make_numeric_eval.py, jepa3d/tools/eval_numeric.py); real / other / no scene.
#
#   holdout_numeric   numeric rows of the held-out scenes, at most 500 per question type and unit
#   vsibench_numeric  VSI-Bench's four numeric tasks on posed ScanNet / ScanNet++ scenes
#
#   MODE=data   both sets with object slots, tagged seen / unseen, ordered for the other-scene control
#       sbatch --job-name=num_data --export=ALL,MODE=data jepa3d/trainbatch/eval_numeric.sbatch
#   MODE=eval   RUN=<experiment> -> experiments/eval_more/numeric/results/<RUN>.json; LIMIT=<n> for a smoke run
#       sbatch --job-name=num_objptr_ans_v1 --export=ALL,MODE=eval,RUN=objptr_ans_v1 jepa3d/trainbatch/eval_numeric.sbatch
# CODE=<worktree>: its code and configs run; data, checkpoints and results stay those of the main checkout.

set -euo pipefail
MODE=${MODE:-eval}
ROOT="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA"
VJEPA="/glob/g01-cache/pf/Yushuo/vjepa201"
CONTAINER="/glob/g01-cache/pf/Yushuo/container/vjepa21v2.sif"
CODE=${CODE:-$ROOT}
D="$ROOT/experiments/eval_more/numeric"
SRC="$ROOT/experiments/hardneg_v1/data"

cd "$CODE"
[ -e checkpoints ] || ln -s "$ROOT/checkpoints" checkpoints   # 3DRAE and dino.txt weights, not tracked
mkdir -p "$D/raw" "$D/results"
PY="srun singularity exec --nv --env-file $VJEPA/.env/hf.env --env VJEPA_ROOT=$VJEPA --env RAE_ROOT=$ROOT -H $VJEPA:/home/go98qit --bind /glob/g01-cache:/glob/g01-cache $CONTAINER python3"

case "$MODE" in
data)
    $PY jepa3d/tools/make_numeric_eval.py --mix "$ROOT/data/mix_vsi_spar_train_f8.jsonl" \
        --vsibench "$ROOT/experiments/balnum_v1/data/vsibench_test_numeric_posed_f8.jsonl" --output-dir "$D/raw"
    # the vocabulary manifests of slots_data.sbatch: the same object names as in training
    $PY jepa3d/tools/precompute_slots.py --train-labels "$ROOT/data/geo_probe/labels_train.jsonl" \
        --probe "$ROOT/experiments/point_probe_offcentre/ckpt/box05/final.pt" \
        --vocab-manifests "$SRC/train_f8.jsonl" "$SRC/holdout_f8.jsonl" \
            "$ROOT/data/vsibench_test_posed_f8.jsonl" "$ROOT/data/vsibench_debiased_posed_f8.jsonl" \
        --manifest "$D/raw/holdout_numeric.jsonl" --output "$D/raw/holdout_numeric.slots.jsonl"
    $PY jepa3d/tools/prepare_eval_suite.py --train "$SRC/train_f8.jsonl" --output-dir "$D" \
        --manifests "holdout_numeric=$D/raw/holdout_numeric.slots.jsonl" "vsibench_numeric=$D/raw/vsibench_numeric.jsonl"
    cp "$D/raw/numeric_vocab.json" "$D/raw/numeric.stats.json" "$D/"
    ;;
eval)
    echo "[$RUN] start $(date)"
    $PY jepa3d/tools/eval_numeric.py --config "jepa3d/configs/$RUN.yaml" --checkpoint "$ROOT/experiments/$RUN/ckpt/final.pt" \
        --vocab "$D/numeric_vocab.json" --manifests "$D/holdout_numeric.jsonl" "$D/vsibench_numeric.jsonl" \
        ${LIMIT:+--limit $LIMIT} --output "$D/results/$RUN${LIMIT:+_limit$LIMIT}.json"
    ;;
*)
    echo "unknown MODE=$MODE" >&2
    exit 1
    ;;
esac
echo "[done] $(date)"
