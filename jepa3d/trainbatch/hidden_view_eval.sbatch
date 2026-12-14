#!/bin/bash
#SBATCH --job-name=hidview_eval
#SBATCH --partition=geo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/hidview_v1/logs/%x_%j.out
#SBATCH --error=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/hidview_v1/logs/%x_%j.err

# jepa3d/tools/eval_hidden_view.py: how well does a model with hidden_view predict a view it is not
# given, on holdout scenes, with the real scene, another scene and no scene.
#
# The code runs from the hidden_view worktree; manifests, checkpoints and results are those of the
# main checkout.
#   NAME=<experiment> (default hidview_v1); CHECKPOINT=<pt> | none (the model as built);
#   SUFFIX=<text> appended to the result file's name; LIMIT=<rows per input>
#       sbatch jepa3d/trainbatch/hidden_view_eval.sbatch
#       sbatch --job-name=hidview_untrained --export=ALL,CHECKPOINT=none,SUFFIX=_untrained jepa3d/trainbatch/hidden_view_eval.sbatch

set -euo pipefail
NAME=${NAME:-hidview_v1}
MAIN="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA"
CODE=${CODE:-/glob/g01-cache/pf/Yushuo/3DRAE_JEPA_hv}
VJEPA="/glob/g01-cache/pf/Yushuo/vjepa201"
CONTAINER="/glob/g01-cache/pf/Yushuo/container/vjepa21v2.sif"
EXP="$MAIN/experiments/$NAME"
CHECKPOINT=${CHECKPOINT:-$EXP/ckpt/final.pt}

cd "$CODE"
[ -e checkpoints ] || ln -s "$MAIN/checkpoints" checkpoints   # 3DRAE and dino.txt weights, not tracked
mkdir -p "$EXP/results"
echo "[$NAME] start $(date)"
srun singularity exec --nv --env-file $VJEPA/.env/hf.env --env VJEPA_ROOT=$VJEPA --env RAE_ROOT=$MAIN \
    -H $VJEPA:/home/go98qit --bind /glob/g01-cache:/glob/g01-cache $CONTAINER \
    python3 jepa3d/tools/eval_hidden_view.py --config "jepa3d/configs/$NAME.yaml" --checkpoint "$CHECKPOINT" \
    --manifest "$MAIN/experiments/scneg_v1/data/holdout_f8.jsonl" \
    --output "$EXP/results/hidden_view${SUFFIX:-}.json" ${LIMIT:+--limit "$LIMIT"}
echo "[done] $(date)"
