#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:-tape}"
GPU_ID="${2:-0}"
: "${SYNAPSE_ROOT:?Set SYNAPSE_ROOT to the prepared Synapse dataset root}"

COMMON=(
  --root_path "$SYNAPSE_ROOT"
  --data_subdir dcmamba_h5
  --model umamba
  --gpu_id "$GPU_ID"
  --max_iterations 20000
  --labeled_ratio 0.1
  --ssl_split_mode dcmamba
  --dcmamba_sampling stratified
  --split_seed 1337
  --seed 1337
  --batch_size 24
  --labeled_bs 12
  --base_lr 0.01
  --consistency 0.1
  --consistency_rampup 200
  --pl_threshold 0.75
  --strong_student_aug 1
  --synapse_geometric_aug 1
  --supervised_dice_ratio 0.5
  --eval_protocol validation_best
  --eval_both_student_teacher 1
  --num_workers 4
  --input_size 224
  --grad_clip 1.0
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
    EXTRA=(--exp SynapsePNG/mean_teacher --tape 0 --gap_weight 0)
    ;;
  tape)
    EXTRA=(--exp SynapsePNG/tape "${TAPE_ARGS[@]}" --gap_weight 0)
    ;;
  online-gap)
    EXTRA=(--exp SynapsePNG/tape_online_gap "${TAPE_ARGS[@]}" --gap_mode online --gap_weight 0.03)
    ;;
  gap-agent)
    EXTRA=(--exp SynapsePNG/tape_gap_agent "${TAPE_ARGS[@]}" --gap_mode agent --gap_weight 0.03)
    ;;
  *)
    echo "Unknown variant: $VARIANT" >&2
    exit 2
    ;;
esac

python -u train.py "${COMMON[@]}" "${EXTRA[@]}"

