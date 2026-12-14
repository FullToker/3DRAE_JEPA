#!/bin/bash
#SBATCH --job-name=latent_probe
#SBATCH --partition=geo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/latent_probe/logs/%x_%j.out
#SBATCH --error=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/latent_probe/logs/%x_%j.err

# experiments/latent_probe (jepa3d/tools/latent_probe.py): do a frozen model's object placeholders hold
# the relative direction of the question's objects? A probe on the three placeholder states, fitted with
# the real scene and with another scene (the floor). No training of the model.
#
# The code runs from the latent_probe worktree; manifests, checkpoints and results are those of the
# main checkout.
#
#   RUN=<experiment>; SMOKE=1: 200 + 200 rows, 2 epochs
#       sbatch --job-name=probe_smoke --export=ALL,RUN=objptr_ans_v1,SMOKE=1 jepa3d/trainbatch/latent_probe.sbatch
#       sbatch --job-name=probe_objptr_ans_v1 --export=ALL,RUN=objptr_ans_v1 jepa3d/trainbatch/latent_probe.sbatch

set -euo pipefail
RUN=${RUN:?give RUN=<experiment>}
MAIN="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA"
CODE="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA_probe"
VJEPA="/glob/g01-cache/pf/Yushuo/vjepa201"
CONTAINER="/glob/g01-cache/pf/Yushuo/container/vjepa21v2.sif"
EXP="experiments/latent_probe"

[ -e "$CODE/checkpoints" ] || ln -s "$MAIN/checkpoints" "$CODE/checkpoints"   # dino.txt weights, not tracked
cd "$MAIN"
mkdir -p "$EXP/results"
echo "[$RUN] start $(date)"
srun singularity exec --nv --env-file $VJEPA/.env/hf.env --env VJEPA_ROOT=$VJEPA --env RAE_ROOT=$MAIN \
    -H $VJEPA:/home/go98qit --bind /glob/g01-cache:/glob/g01-cache $CONTAINER \
    python3 "$CODE/jepa3d/tools/latent_probe.py" --config "$CODE/jepa3d/configs/$RUN.yaml" \
    --checkpoint "experiments/$RUN/ckpt/final.pt" \
    --train-manifest experiments/objptr_v1/data/train_f8.jsonl \
    --test-manifest experiments/objptr_v1/data/holdout_f8.jsonl \
    --output "$EXP/results/$RUN${SMOKE:+_smoke}" ${SMOKE:+--train-rows 200 --test-rows 200 --epochs 2}
echo "[done] $(date)"
