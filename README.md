# TAPE

Official implementation of **TAPE: Text-Anchored Prototype Equalization for
Semi-Supervised Medical Image Segmentation**.

TAPE addresses class-wise learning disparity in teacher--student segmentation.
Frozen text-derived references provide class guidance that is independent of
the student's predictions, while visual prototypes adapt that guidance to the
target domain. The optional online-gap controller discovers difficult classes
during training; GapAgent learns how strongly each class should be corrected.

> The repository is organized as a clean research release. Dataset assets,
> pretrained text encoders, generated anchors, logs, and checkpoints are not
> included.

## Method variants

| Variant | Text anchors | Online difficulty | Learned controller |
|---|:---:|:---:|:---:|
| Mean Teacher |  |  |  |
| TAPE | ✓ |  |  |
| TAPE + Online Gap | ✓ | ✓ |  |
| TAPE + GapAgent | ✓ | ✓ | ✓ |

## Repository layout

```text
tape/
  core.py             # anchors, prototypes, and evaluation wrapper
  data/               # Synapse loader and augmentations
  models/             # UMamba/UNet backbones
  utils/              # losses and schedules
train.py               # unified training entry point
evaluate.py            # student/teacher checkpoint evaluation
tools/                 # data preparation and anchor generation
scripts/               # reproducible Synapse commands
tests/                 # method-level smoke tests
```

## Installation

```bash
conda create -n tape python=3.10 -y
conda activate tape
pip install -r requirements.txt
```

UMamba additionally requires a CUDA-compatible installation of `mamba-ssm`
and `causal-conv1d`.

## Data and anchors

Prepare the Synapse split used by the experiments:

```bash
python tools/prepare_synapse.py --help
```

Generate frozen medical-text anchors:

```bash
python tools/make_text_anchors.py --out anchors_synapse_medcpt.pt
```

## Training

Set the dataset root and launch one of the controlled variants:

```bash
export SYNAPSE_ROOT=/path/to/synapse
bash scripts/train_synapse.sh tape 0
bash scripts/train_synapse.sh online-gap 1
bash scripts/train_synapse.sh gap-agent 2
```

All variants use the same split, seed, backbone, optimization schedule, and
evaluation protocol. Test metrics are monitoring-only and do not select the
reported checkpoint.

## Evaluation

```bash
python evaluate.py \
  --checkpoint model/SynapsePNG/tape/full_state/best_val_student.pth \
  --data-dir "$SYNAPSE_ROOT/dcmamba_h5" \
  --role ema_model \
  --device cuda:0
```

## Reproducibility

- Default split seed: `1337`
- Default labeled ratio: `10%`
- Backbone: UMamba
- Validation selects checkpoints; the independent test set is evaluated once
  for the reported result.

Additional parameter settings will be released after paper acceptance.

