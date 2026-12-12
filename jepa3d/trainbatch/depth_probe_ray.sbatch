#!/bin/bash
#SBATCH --job-name=depth_ray
#SBATCH --partition=geo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/depth_probe/logs/%x_%j.out
#SBATCH --error=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/depth_probe/logs/%x_%j.err

# experiments/depth_probe (jepa3d/tools/depth_probe_ray.py): is an object's depth in a frozen model's
# scene tokens? A ray-prompted attention probe per predictor layer, usable with every encoder (3DRAE's
# tokens have no cells, so jepa3d/tools/depth_probe.py does not fit them). No training of the model.
#
# The code runs from the tri_direction worktree; manifests, checkpoints and results are those of the
# main checkout.
#
#   RUN=<experiment>; SMOKE=1: 200 + 200 rows, 1 epoch
#       sbatch --job-name=ray_smoke --export=ALL,RUN=hardneg_v1,SMOKE=1 jepa3d/trainbatch/depth_probe_ray.sbatch
#       sbatch --job-name=ray_hardneg_v1 --export=ALL,RUN=hardneg_v1 jepa3d/trainbatch/depth_probe_ray.sbatch

set -euo pipefail
RUN=${RUN:?give RUN=<experiment>}
MAIN="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA"
CODE=${CODE:-/glob/g01-cache/pf/Yushuo/3DRAE_JEPA_tri}   # objptr_geo_v1: CODE=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA_geo
VJEPA="/glob/g01-cache/pf/Yushuo/vjepa201"
CONTAINER="/glob/g01-cache/pf/Yushuo/container/vjepa21v2.sif"
EXP="experiments/depth_probe"

[ -e "$CODE/checkpoints" ] || ln -s "$MAIN/checkpoints" "$CODE/checkpoints"   # dino.txt weights, not tracked
cd "$MAIN"
mkdir -p "$EXP/results"
echo "[$RUN] start $(date)"
srun singularity exec --nv --env-file $VJEPA/.env/hf.env --env VJEPA_ROOT=$VJEPA --env RAE_ROOT=$MAIN \
    -H $VJEPA:/home/go98qit --bind /glob/g01-cache:/glob/g01-cache $CONTAINER \
    python3 "$CODE/jepa3d/tools/depth_probe_ray.py" --config "$CODE/jepa3d/configs/$RUN.yaml" \
    --checkpoint "experiments/$RUN/ckpt/final.pt" \
    --train-manifest experiments/objptr_v1/data/train_f8.jsonl \
    --test-manifest experiments/objptr_v1/data/holdout_f8.jsonl \
    --ground-objects experiments/objptr_v1/data/scene_objects.json \
    --output "$EXP/results/ray_$RUN${SMOKE:+_smoke}" ${SMOKE:+--train-rows 200 --test-rows 200 --epochs 1}
echo "[done] $(date)"
