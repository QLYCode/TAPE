#!/usr/bin/env bash
# Synapse (8 organs, 2D slices, UMamba). Settings of the reported runs.
#
# Usage: bash scripts/train_synapse.sh [VARIANT] [GPU] [RATIO] [SEED]
#   VARIANT  tape | mean-teacher           (default tape)
#   RATIO    10 | 20                       (default 10; 256 or 522 of 2,211 training slices labeled)
# The reported number is the last iteration (20,000); test metrics are monitoring-only.
set -euo pipefail

VARIANT="${1:-tape}"
GPU_ID="${2:-0}"
RATIO="${3:-10}"
SEED="${4:-1337}"
: "${SYNAPSE_ROOT:?Set SYNAPSE_ROOT to the prepared Synapse dataset root}"

case "$RATIO" in
  10) SPLIT=(--labeled_num 2 --labeled_ratio 0.1 --split_seed "$SEED" --consistency_start_iter 1000) ;;
  20) SPLIT=(--labeled_num 4 --labeled_ratio 0.2 --split_seed "$SEED" --consistency_start_iter 0) ;;
  *) echo "RATIO must be 10 or 20" >&2; exit 2 ;;
esac

COMMON=(
  --root_path "$SYNAPSE_ROOT"
  --data_subdir dcmamba_h5
  --model umamba
  --num_classes 9
  --gpu_id "$GPU_ID"
  --max_iterations 20000
  --ssl_split_mode dcmamba
  --dcmamba_sampling stratified
  --seed "$SEED"
  --batch_size 24
  --labeled_bs 12
  --base_lr 0.01
  --consistency 0.1
  --consistency_rampup 200
  --pl_threshold 0.75
  --strong_student_aug 1
  --synapse_geometric_aug 1
  --supervised_dice_ratio 0.5
  --grad_clip 0.0
  --sct_max_weight 0.0
  --qpa_max_weight 0.0
  --pase_max_weight 0.0
  --use_pr 0
  --boundary_weight 0.0
  --use_freq_class_weights 0
  --umamba_mem_cap 0
  --eval_protocol final_only
  --eval_interval 500
  --test_eval_interval 500
  --num_workers 4
  --input_size 224
)

TAPE_ARGS=(
  --tape 1
  --tape_anchor_file anchors_synapse_medcpt.pt
  --tape_anchor_source text
  --tape_beta 0.1
  --tape_beta_mode const
  --tape_isolate 1
  --tape_lambda 0.1
  --tape_start_iter 3000
)

case "$VARIANT" in
  mean-teacher)
    EXTRA=(--exp "SynapsePNG/mean_teacher_${RATIO}_s${SEED}" --tape 0)
    ;;
  tape)
    EXTRA=(--exp "SynapsePNG/tape_${RATIO}_s${SEED}" "${TAPE_ARGS[@]}")
    ;;
  *)
    echo "Unknown variant: $VARIANT" >&2
    exit 2
    ;;
esac

python -u train.py "${COMMON[@]}" "${SPLIT[@]}" "${EXTRA[@]}"
