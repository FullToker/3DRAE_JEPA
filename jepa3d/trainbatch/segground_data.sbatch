#!/bin/bash
#SBATCH --job-name=segground_data
#SBATCH --partition=geo
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/segground_v1/logs/%x_%j.out
#SBATCH --error=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/segground_v1/logs/%x_%j.err

# segground_v1 data (jepa3d/tools/make_seg_manifest.py): EmbodiedScan's referring expressions on
# ScanNet with each view's camera and the object's 2D box, for the segmentation head. CPU only.
# Reads vjepa201/source_data/embodiedscan and the holdout manifest of objptr_v1; writes only
# experiments/segground_v1/data/: ground_train.jsonl  ground_holdout.jsonl  ground.stats.json
#   LIMIT=<n>  debug: the first n expressions, prints the tally and one row, writes nothing
#   CODE=<worktree of the branch>
# Create the log folder once before the first submission:
#   mkdir -p /glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/segground_v1/logs

set -euo pipefail
ROOT="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA"
VJEPA="/glob/g01-cache/pf/Yushuo/vjepa201"
CONTAINER="/glob/g01-cache/pf/Yushuo/container/vjepa21v2.sif"
CODE=${CODE:-$ROOT}

cd "$CODE"
srun singularity exec --env VJEPA_ROOT=$VJEPA --bind /glob/g01-cache:/glob/g01-cache "$CONTAINER" \
    python3 jepa3d/tools/make_seg_manifest.py --data-root "$VJEPA/source_data" \
    --holdout "$ROOT/experiments/objptr_v1/data/holdout_f8.jsonl" \
    --output-dir "$ROOT/experiments/segground_v1/data" ${LIMIT:+--limit "$LIMIT"}
echo "[done] $(date)"
