#!/bin/bash
#SBATCH --job-name=eval_more
#SBATCH --partition=geo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/eval_more/logs/%x_%j.out
#SBATCH --error=/glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/eval_more/logs/%x_%j.err

# experiments/eval_more: the trained models on three more public benchmarks, scored as in
# experiments/eval_suite (jepa3d/tools/eval_suite.py: one record per question, real / other / no scene).
#
#   vstibench    VSTI-Bench, multiple choice, 32 ScanNet frames in the benchmark's order, poses of the scans
#   viewspatial  ViewSpatial-Bench, the two ScanNet question types, 1-32 images, poses of the scans
#   mindcube     MindCube, 2-4 images without poses: cameras estimated with VGGT, stored next to the
#                dataset in vjepa201/source_data/mindcube_vggt (jepa3d/tools/estimate_vggt_poses.py)
#
# Rows have up to 32 views, so every step here uses batches of 8 (the manifests are ordered for it).
# Create the log folder once: mkdir -p /glob/g01-cache/pf/Yushuo/3DRAE_JEPA/experiments/eval_more/logs
#
#   MODE=data   SETS="<set> ..." (default all three): manifest, object slots, then all finished sets
#               tagged seen / unseen and ordered for the other-scene control; LIMIT=<n> for a smoke run
#       sbatch --job-name=more_data --export=ALL,MODE=data,SETS="vstibench viewspatial" jepa3d/trainbatch/eval_more.sbatch
#   MODE=eval   RUN=<experiment> (jepa3d/configs/<RUN>.yaml, experiments/<RUN>/ckpt/final.pt)
#               -> experiments/eval_more/results/<RUN>.json
#       sbatch --job-name=more_objptr_ans_v1 --export=ALL,MODE=eval,RUN=objptr_ans_v1 jepa3d/trainbatch/eval_more.sbatch
#   MODE=summary  all results/<RUN>.json -> results/summary.json
#       sbatch --gres=gpu:0 --cpus-per-task=2 --mem=16G --job-name=more_summary --export=ALL,MODE=summary jepa3d/trainbatch/eval_more.sbatch
# CODE=<worktree>: its code and configs run; data, checkpoints and results stay those of the main checkout.

set -euo pipefail
MODE=${MODE:-eval}
ROOT="/glob/g01-cache/pf/Yushuo/3DRAE_JEPA"
VJEPA="/glob/g01-cache/pf/Yushuo/vjepa201"
CONTAINER="/glob/g01-cache/pf/Yushuo/container/vjepa21v2.sif"
CODE=${CODE:-$ROOT}
EXP="$ROOT/experiments/eval_more"
SRC="$ROOT/experiments/hardneg_v1/data"
SETS=${SETS:-vstibench viewspatial mindcube}
BATCH=8
D="$EXP/data${LIMIT:+_limit$LIMIT}"   # a smoke run (LIMIT=<n>: the first n rows of each set) has its own folder

cd "$CODE"
[ -e checkpoints ] || ln -s "$ROOT/checkpoints" checkpoints   # 3DRAE and dino.txt weights, not tracked
mkdir -p "$D/raw" "$EXP/results"
PY="srun singularity exec --nv --env-file $VJEPA/.env/hf.env --env VJEPA_ROOT=$VJEPA --env RAE_ROOT=$ROOT -H $VJEPA:/home/go98qit --bind /glob/g01-cache:/glob/g01-cache $CONTAINER python3"

case "$MODE" in
data)
    for set in $SETS; do
        raw="$D/raw/$set.jsonl"
        [ -f "${raw%.jsonl}.slots.jsonl" ] && continue
        case "$set" in
        vstibench|viewspatial)
            $PY "jepa3d/tools/make_${set}_manifest.py" --output "$raw" ;;
        mindcube)
            poses="$VJEPA/source_data/mindcube_vggt"
            $PY jepa3d/tools/make_mindcube_manifest.py --views "$D/raw/mindcube_views.jsonl"
            [ -f "$poses/poses.jsonl" ] || $PY jepa3d/tools/estimate_vggt_poses.py \
                --manifest "$D/raw/mindcube_views.jsonl" --output "$poses"
            $PY jepa3d/tools/make_mindcube_manifest.py --poses "$poses/poses.jsonl" --output "$raw" ;;
        esac
        if [ -n "${LIMIT:-}" ]; then
            head -n "$LIMIT" "$raw" > "$raw.tmp" && mv "$raw.tmp" "$raw"
        fi
        # the vocabulary manifests of slots_data.sbatch: the same object names as in training
        $PY jepa3d/tools/precompute_slots.py --train-labels "$ROOT/data/geo_probe/labels_train.jsonl" \
            --probe "$ROOT/experiments/point_probe_offcentre/ckpt/box05/final.pt" \
            --vocab-manifests "$SRC/train_f8.jsonl" "$SRC/holdout_f8.jsonl" \
                "$ROOT/data/vsibench_test_posed_f8.jsonl" "$ROOT/data/vsibench_debiased_posed_f8.jsonl" \
            --manifest "$raw" --output "${raw%.jsonl}.slots.jsonl"
    done
    $PY jepa3d/tools/prepare_eval_suite.py --train "$SRC/train_f8.jsonl" --output-dir "$D" --batch-size $BATCH \
        --manifests $(for f in "$D"/raw/*.slots.jsonl; do n=$(basename "$f" .slots.jsonl); echo "$n=$f"; done)
    ;;
eval)
    echo "[$RUN] start $(date)"
    $PY jepa3d/tools/eval_suite.py --config "jepa3d/configs/$RUN.yaml" --checkpoint "$ROOT/experiments/$RUN/ckpt/final.pt" \
        --manifests $(for set in $SETS; do echo "$D/$set.jsonl"; done) --batch-size $BATCH \
        --output "$EXP/results/$RUN${LIMIT:+_limit$LIMIT}${SUFFIX:-}.json"
    ;;
summary)
    $PY jepa3d/tools/summarize_eval_suite.py --results "$EXP/results" --data "$EXP/data" --output "$EXP/results/summary.json"
    ;;
*)
    echo "unknown MODE=$MODE" >&2
    exit 1
    ;;
esac
echo "[done] $(date)"
