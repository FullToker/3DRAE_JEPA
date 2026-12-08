#!/bin/bash
#SBATCH --job-name=depth_probe
#SBATCH --partition=geo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/depth_probe/logs/%x_%j.out
#SBATCH --error=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/depth_probe/logs/%x_%j.err

# experiments/depth_probe (jepa3d/tools/depth_probe.py): is the depth of a question's objects in a
# frozen model with placeholders? Ridge / MLP probes on the predictor's hidden states (placeholder
# tokens and the scene tokens of the cells that show the objects), fitted on training scenes, tested on
# the holdout scenes. No training of the model.
#
# The code runs from the tri_direction worktree; manifests, checkpoints and results are those of the
# main checkout. Create the log folder once:
#     mkdir -p /glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/depth_probe/logs
#
#   RUN=<experiment with placeholders> (default objptr_ans_v1); SMOKE=1: 200 + 200 rows
#       sbatch --job-name=depth_smoke --export=ALL,SMOKE=1 jepa3d/trainbatch/depth_probe.sbatch
#       sbatch --job-name=depth_objptr_ans_v1 --export=ALL,RUN=objptr_ans_v1 jepa3d/trainbatch/depth_probe.sbatch

set -euo pipefail
RUN=${RUN:-objptr_ans_v1}
MAIN="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA"
CODE="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA_tri"
VJEPA="/glob/g01-cache/pf/Yushuo/vjepa201"
CONTAINER="/glob/g01-cache/pf/Yushuo/container/vjepa21v2.sif"
EXP="experiments/depth_probe"

[ -e "$CODE/checkpoints" ] || ln -s "$MAIN/checkpoints" "$CODE/checkpoints"   # dino.txt weights, not tracked
cd "$MAIN"
mkdir -p "$EXP/results"
echo "[$RUN] start $(date)"
srun singularity exec --nv --env-file $VJEPA/.env/hf.env --env VJEPA_ROOT=$VJEPA --env RAE_ROOT=$MAIN \
    -H $VJEPA:/home/go98qit --bind /glob/g01-cache:/glob/g01-cache $CONTAINER \
    python3 "$CODE/jepa3d/tools/depth_probe.py" --config "$CODE/jepa3d/configs/$RUN.yaml" \
    --checkpoint "experiments/$RUN/ckpt/final.pt" \
    --train-manifest experiments/objptr_v1/data/train_f8.jsonl \
    --test-manifest experiments/objptr_v1/data/holdout_f8.jsonl \
    --ground-objects experiments/objptr_v1/data/scene_objects.json \
    --output "$EXP/results/$RUN${SMOKE:+_smoke}" ${SMOKE:+--train-rows 200 --test-rows 200}
echo "[done] $(date)"
