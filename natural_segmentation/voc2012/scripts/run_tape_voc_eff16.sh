#!/usr/bin/env bash
# TAPE on Pascal VOC 2012 with the official UniMatch-V2 effective batch of 16
# (2 images per GPU x 4 GPUs x 2 gradient-accumulation steps).
#
# Usage: bash scripts/run_tape_voc_eff16.sh SPLIT [GPUS] [SEED] [extra tape_voc.py flags]
#   SPLIT in 92 183 366 732 1464
#
# Component ablations (defaults = full TAPE):
#   --tape-eta 0            no anchor-alignment loss (AL)
#   --no-text-init          visual prototypes not initialised from the anchors (TI)
#   --no-grad-isolation     unlabeled branches may update the anchors (GI)
#   --tape-start-epoch 999  TAPE never enabled, i.e. UniMatch-V2 in the same setting
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON=${PYTHON:-python}
CONFIG=${CONFIG:-configs/pascal_tape_eff16.yaml}
ANCHORS=${ANCHORS:-voc_clip_anchors.pt}

SPLIT=${1:?give a split: 92 183 366 732 1464}
GPUS=${2:-0,1,2,3}
SEED=${3:-1337}
shift $(( $# < 3 ? $# : 3 ))
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
ACCUM=$(( 8 / NGPU )); [ "$ACCUM" -ge 1 ] || ACCUM=1   # keep 2 x NGPU x ACCUM = 16

OUT=${OUT:-experiments/tape_voc/main_${SPLIT}_eff16_s${SEED}}
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES="$GPUS" "$PYTHON" -m torch.distributed.run \
  --nproc_per_node="$NGPU" --master_port="${PORT:-29630}" tape_voc.py \
  --config "$CONFIG" \
  --labeled-id-path "splits/pascal/$SPLIT/labeled.txt" \
  --unlabeled-id-path "splits/pascal/$SPLIT/unlabeled.txt" \
  --save-path "$OUT" --anchor-file "$ANCHORS" \
  --reference text --alpha-max 0.10 --teacher-momentum 0.99 \
  --seed "$SEED" --accum-steps "$ACCUM" "$@" \
  > "$OUT/train.log" 2>&1
