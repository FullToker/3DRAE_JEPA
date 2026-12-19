#!/bin/bash
#SBATCH --job-name=cost_table
#SBATCH --partition=geo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/cost_table/logs/%x_%j.out
#SBATCH --error=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/cost_table/logs/%x_%j.err

# experiments/cost_table: parameters, inference time and GPU memory of the trained models
# (jepa3d/tools/cost_table.py) -> experiments/cost_table/results/<run>.json
# Create the log folder once: mkdir -p /glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/cost_table/logs
#
#   RUNS="<experiment> ..."  each with jepa3d/configs/<experiment>.yaml and experiments/<experiment>/ckpt/final.pt
#   CODE=<worktree>          the branch whose code and configs run (default: the main checkout)
#       sbatch --export=ALL,RUNS="hardneg_v1 objptr_ans_v1",CODE=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA_thesis \
#           jepa3d/trainbatch/cost_table.sbatch

set -euo pipefail
ROOT="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA"
VJEPA="/glob/g01-cache/pf/Yushuo/vjepa201"
CONTAINER="/glob/g01-cache/pf/Yushuo/container/vjepa21v2.sif"
CODE=${CODE:-$ROOT}
RUNS=${RUNS:-"hardneg_v1 anstok_v1 objptr_ans_v1 objptr_ans_yenc_gte"}
EXP="$ROOT/experiments/cost_table"

cd "$CODE"
[ -e checkpoints ] || ln -s "$ROOT/checkpoints" checkpoints   # 3DRAE and dino.txt weights, not tracked
mkdir -p "$EXP/results"
PY="srun singularity exec --nv --env-file $VJEPA/.env/hf.env --env VJEPA_ROOT=$VJEPA --env RAE_ROOT=$ROOT \
    -H $VJEPA:/home/go98qit --bind /glob/g01-cache:/glob/g01-cache $CONTAINER python3"

for run in $RUNS; do
    echo "[cost $run] start $(date)"
    $PY jepa3d/tools/cost_table.py --config "jepa3d/configs/$run.yaml" \
        --checkpoint "$ROOT/experiments/$run/ckpt/final.pt" \
        --manifest "$ROOT/experiments/scneg_v1/data/vsibench_test_posed_f8.jsonl" \
        --output "$EXP/results/$run.json"
done
echo "[done] $(date)"
