#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON=${PYTHON:-/ntuzfs/luyi/anaconda3/envs/umamba/bin/python}
CONFIG=${CONFIG:-configs/pascal_tape.yaml}
ANCHORS=${ANCHORS:-voc_clip_anchors.pt}
OUT=${OUT:-experiments/tape_voc}
mkdir -p "$OUT"

run_one() {
  local gpu=$1 name=$2 split=$3 reference=$4 alpha=$5 momentum=$6 port=$7
  local save="$OUT/$name"
  mkdir -p "$save"
  echo "[$(date '+%F %T')] GPU=$gpu START $name" | tee -a "$OUT/queue.log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -m torch.distributed.run \
    --nproc_per_node=1 --master_port="$port" tape_voc.py \
    --config "$CONFIG" \
    --labeled-id-path "splits/pascal/$split/labeled.txt" \
    --unlabeled-id-path "splits/pascal/$split/unlabeled.txt" \
    --save-path "$save" --anchor-file "$ANCHORS" \
    --reference "$reference" --alpha-max "$alpha" \
    --teacher-momentum "$momentum" --seed 1337 \
    > "$save/train.log" 2>&1
  echo "[$(date '+%F %T')] GPU=$gpu DONE  $name" | tee -a "$OUT/queue.log"
}

run_mt_unet() {
  local gpu=$1
  local save="$OUT/mean_teacher_unet_92"
  mkdir -p "$save"
  echo "[$(date '+%F %T')] GPU=$gpu START mean_teacher_unet_92" | tee -a "$OUT/queue.log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" mean_teacher_unet_voc.py \
    --config "$CONFIG" --labeled-id-path splits/pascal/92/labeled.txt \
    --unlabeled-id-path splits/pascal/92/unlabeled.txt --save-path "$save" \
    --momentum 0.99 --seed 1337 > "$save/train.log" 2>&1
  echo "[$(date '+%F %T')] GPU=$gpu DONE  mean_teacher_unet_92" | tee -a "$OUT/queue.log"
}

# Phase 1: the five ratios in the main table.  The 92-label run is also the
# full Textual-Anchor / zeta=.99 / alpha=.10 ablation entry and is reused.
run_one 0 main_92   92   text 0.10 0.99 29500 &
run_one 1 main_183  183  text 0.10 0.99 29501 &
run_one 2 main_366  366  text 0.10 0.99 29502 &
run_one 3 main_732  732  text 0.10 0.99 29503 &
run_one 5 main_1464 1464 text 0.10 0.99 29505 &
wait

# Phase 2: only configurations that differ from main_92.
run_one 0 ref_random       92 random   0.10 0.99 29600 &
run_one 1 ref_permuted     92 permuted 0.10 0.99 29601 &
run_one 2 ref_visual_ema   92 visual   0.00 0.99 29602 &
run_one 3 momentum_090     92 text     0.10 0.90 29603 &
run_one 5 momentum_0999    92 text     0.10 0.999 29605 &
run_one 6 alpha_005        92 text     0.05 0.99 29606 &
run_one 7 alpha_020        92 text     0.20 0.99 29607 &
wait

run_one 6 alpha_000        92 text     0.00 0.99 29706 &
run_one 7 alpha_030        92 text     0.30 0.99 29707 &
run_mt_unet 5 &
wait

echo "[$(date '+%F %T')] ALL DINOv2-B TAPE VOC JOBS DONE" | tee -a "$OUT/queue.log"
