#!/bin/bash
#SBATCH --job-name=query_change
#SBATCH --partition=geo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/query_change/logs/%x_%j.out
#SBATCH --error=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/query_change/logs/%x_%j.err

# experiments/query_change (jepa3d/tools/query_change.py): does the question change the scene's cell tokens
# where the objects it names are? Frozen model, holdout scenes; the floor is the same scene with another
# row's question. Only for models with the dino.txt X-encoder (cell tokens).
#
# The code runs from the query_change worktree; manifests, checkpoints and results are those of the
# main checkout.
#
#   RUN=<experiment>; SMOKE=1: 5 batches
#       sbatch --job-name=qc_smoke --export=ALL,RUN=dinotxt_enc_v1,SMOKE=1 jepa3d/trainbatch/query_change.sbatch
#       sbatch --job-name=qc_dinotxt_enc_v1 --export=ALL,RUN=dinotxt_enc_v1 jepa3d/trainbatch/query_change.sbatch

set -euo pipefail
RUN=${RUN:?give RUN=<experiment>}
MAIN="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA"
CODE="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA_qc"
VJEPA="/glob/g01-cache/pf/Yushuo/vjepa201"
CONTAINER="/glob/g01-cache/pf/Yushuo/container/vjepa21v2.sif"
EXP="experiments/query_change"

[ -e "$CODE/checkpoints" ] || ln -s "$MAIN/checkpoints" "$CODE/checkpoints"   # dino.txt weights, not tracked
cd "$MAIN"
mkdir -p "$EXP/results"
echo "[$RUN] start $(date)"
srun singularity exec --nv --env-file $VJEPA/.env/hf.env --env VJEPA_ROOT=$VJEPA --env RAE_ROOT=$MAIN \
    -H $VJEPA:/home/go98qit --bind /glob/g01-cache:/glob/g01-cache $CONTAINER \
    python3 "$CODE/jepa3d/tools/query_change.py" --config "$CODE/jepa3d/configs/$RUN.yaml" \
    --checkpoint "experiments/$RUN/ckpt/final.pt" \
    --manifest experiments/objptr_v1/data/holdout_f8.jsonl \
    --objects experiments/objptr_v1/data/scene_objects.json \
    --output "$EXP/results/$RUN${SMOKE:+_smoke}" ${SMOKE:+--max-batches 5}
echo "[done] $(date)"
