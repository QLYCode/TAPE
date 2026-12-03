# Pascal VOC 2012 with DINOv2-B

This directory contains the natural-image extension of TAPE. It follows the
original Pascal VOC protocol used by UniMatch-V2: 92, 183, 366, 732, or 1,464
finely labeled images, a 518-pixel crop, and the fixed split files included in
`splits/pascal`.

## Data and pretrained encoder

Download and extract the official VOC 2012 train/validation archive, then add
the augmented `SegmentationClass` masks referenced by the fixed splits. Update
`data_root` in `configs/pascal_tape.yaml`.

Place the DINOv2-B checkpoint at:

```text
pretrained/dinov2_base.pth
```

The checkpoint is available from the official DINOv2 release:

```text
https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
```

## Frozen textual anchors

Generate the 21 CLIP textual anchors without updating the text encoder:

```bash
python tools/make_voc_clip_anchors.py --out voc_clip_anchors.pt
```

## Training and ablations

`tape_voc.py` provides the DINOv2-B student/EMA-teacher training path and the
textual, random, permuted, and visual-EMA reference variants. The launcher runs
the five labeled ratios first and only then runs configurations that differ
from the reused 1/16 full-TAPE setting:

```bash
bash scripts/run_tape_voc_dedup.sh
```

The 1/16 full run is reused for the textual-reference, momentum `0.99`, and
anchor-weight `0.10` entries.

### Effective batch 16

The main results use the official UniMatch-V2 effective batch of 16
(2 images per GPU, 4 GPUs, 2 gradient-accumulation steps;
`configs/pascal_tape_eff16.yaml`). Anchors and prototypes are synchronised
across GPUs.

```bash
bash scripts/run_tape_voc_eff16.sh 183 0,1,2,3
```

Component ablations add one flag to the same command: `--tape-eta 0` (no
anchor-alignment loss), `--no-text-init` (prototypes not initialised from the
anchors), `--no-grad-isolation` (unlabeled branches may update the anchors),
or `--tape-start-epoch 999` (TAPE disabled, i.e. UniMatch-V2 in the same
setting). `mean_teacher_unet_voc.py` supplies the single
UNet Mean Teacher control. Data, generated anchors, pretrained weights,
checkpoints, and logs are intentionally excluded from version control.

The DINOv2/DPT implementation and Pascal split files are adapted from
[UniMatch-V2](https://github.com/LiheYoung/UniMatch-V2) under its included
license; see `LICENSE_UNIMATCH_V2`.
