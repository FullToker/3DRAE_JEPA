#!/bin/bash
#SBATCH --job-name=tri_direction
#SBATCH --partition=geo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/tri_direction/logs/%x_%j.out
#SBATCH --error=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/tri_direction/logs/%x_%j.err

# experiments/tri_direction (jepa3d/tools/triangulate_direction.py): relative direction answered from
# where a trained model's placeholders point, by triangulating the rays of the views that show an
# object and applying the benchmark's rule. No training: an upper bound of the present grounding.
#
# The code runs from its own worktree (branch tri_direction); manifests, checkpoints and results are
# those of the main checkout. Create the log folder once:
#     mkdir -p /glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/tri_direction/logs
#
#   RUN=<experiment with placeholders> (default objptr_ans_v1); LIMIT=<n>: first n direction rows (smoke)
#       sbatch --job-name=tri_smoke --export=ALL,LIMIT=32 jepa3d/trainbatch/tri_direction.sbatch
#       sbatch --job-name=tri_objptr_ans_v1 --export=ALL,RUN=objptr_ans_v1 jepa3d/trainbatch/tri_direction.sbatch

set -euo pipefail
RUN=${RUN:-objptr_ans_v1}
MAIN="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA"
CODE="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA_tri"
VJEPA="/glob/g01-cache/pf/Yushuo/vjepa201"
CONTAINER="/glob/g01-cache/pf/Yushuo/container/vjepa21v2.sif"
EXP="experiments/tri_direction"

[ -e "$CODE/checkpoints" ] || ln -s "$MAIN/checkpoints" "$CODE/checkpoints"   # dino.txt weights, not tracked
cd "$MAIN"
mkdir -p "$EXP/results"
echo "[$RUN] start $(date)"
srun singularity exec --nv --env-file $VJEPA/.env/hf.env --env VJEPA_ROOT=$VJEPA --env RAE_ROOT=$MAIN \
    -H $VJEPA:/home/go98qit --bind /glob/g01-cache:/glob/g01-cache $CONTAINER \
    python3 "$CODE/jepa3d/tools/triangulate_direction.py" --config "$CODE/jepa3d/configs/$RUN.yaml" \
    --checkpoint "experiments/$RUN/ckpt/final.pt" \
    --manifests experiments/eval_suite/data/vsibench_test.jsonl experiments/eval_suite/data/vsibench_debiased.jsonl \
        experiments/objptr_v1/data/holdout_f8.jsonl \
    --ground-objects experiments/objptr_v1/data/scene_objects.json \
    --output "$EXP/results/$RUN${LIMIT:+_limit$LIMIT}" ${LIMIT:+--limit "$LIMIT"}
echo "[done] $(date)"
