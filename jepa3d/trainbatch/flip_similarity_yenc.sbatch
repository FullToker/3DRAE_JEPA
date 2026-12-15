#!/bin/bash
#SBATCH --job-name=flip_yenc
#SBATCH --partition=geo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/flip_similarity_yenc/logs/%x_%j.out
#SBATCH --error=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/flip_similarity_yenc/logs/%x_%j.err

# flip_similarity_yenc: how far apart do three Y-encoders put an answer and the opposite answer, for
# answer sentences and for short answers (jepa3d/tools/check_flip_similarity.py)? No training.
# Each encoder as pretrained and as trained in its run (with that run's y_proj):
#   google/embeddinggemma-300m               objptr_ans_v1
#   sentence-transformers/all-mpnet-base-v2  objptr_ans_yenc_mpnet
#   thenlper/gte-large                       objptr_ans_yenc_gte
# Code from the worktree of branch yenc; create the log folder once:
#   mkdir -p /glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/flip_similarity_yenc/logs

set -euo pipefail
ROOT="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA"
CODE="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA_yenc"
VJEPA="/glob/g01-cache/pf/Yushuo/vjepa201"
CONTAINER="/glob/g01-cache/pf/Yushuo/container/vjepa21v2.sif"
EXP="$ROOT/experiments/flip_similarity_yenc"

cd "$CODE"
mkdir -p "$EXP/results"
run() {   # <tag> <encoder name> <experiment>
    srun singularity exec --nv --env-file $VJEPA/.env/hf.env --env VJEPA_ROOT=$VJEPA -H $VJEPA:/home/go98qit \
        --bind /glob/g01-cache:/glob/g01-cache "$CONTAINER" \
        python3 jepa3d/tools/check_flip_similarity.py --name "$2" --cache-dir "$VJEPA/ckpts" \
        --manifest "$ROOT/experiments/objptr_v1/data/holdout_f8.jsonl" \
        --checkpoint "trained=$ROOT/experiments/$3/ckpt/final.pt" \
        --output "$EXP/results/$1.json" > "$EXP/logs/$1_${SLURM_JOB_ID}.txt"
}
run gemma google/embeddinggemma-300m objptr_ans_v1
run mpnet sentence-transformers/all-mpnet-base-v2 objptr_ans_yenc_mpnet
run gte thenlper/gte-large objptr_ans_yenc_gte
echo "[done] $(date)"
