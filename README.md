# TAPE

Official implementation of **Escaping Inherited Lock-in: Learner-Independent
Textual Anchors for Semi-Supervised Segmentation**.

TAPE addresses inherited lock-in in teacher--student segmentation. Because an
EMA teacher is derived from the learner, its supervision can inherit the same
class-specific mistakes. TAPE introduces frozen textual references outside this
feedback loop and uses them to anchor visual prototypes, providing guidance
that does not originate from the learner's own predictions.

The repository now includes both the Synapse medical-segmentation experiments
and a Pascal VOC 2012 extension with a DINOv2-B backbone. The latter evaluates
whether learner-independent anchors also transfer to natural-image semantic
segmentation under the original 92--1,464-label protocol.

> The repository is organized as a clean research release. Dataset assets,
> pretrained text encoders, generated anchors, logs, and checkpoints are not
> included.

## Method variants

| Variant | Learner-independent anchors | Isolated unlabeled path |
|---|:---:|:---:|
| Mean Teacher |  |  |
| TAPE | ✓ | ✓ |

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
natural_segmentation/
  voc2012/              # DINOv2-B VOC training, fixed splits, and ablations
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
bash scripts/train_synapse.sh tape 0 10          # 10% labeled
bash scripts/train_synapse.sh tape 1 20          # 20% labeled
bash scripts/train_synapse.sh mean-teacher 2 10
```

All variants use the same split, seed, backbone, optimization schedule, and
evaluation protocol. The reported result is the model at the last iteration
(20,000); test metrics logged during training are monitoring-only and do not
select the reported checkpoint.

## Evaluation

```bash
python evaluate.py \
  --checkpoint model/SynapsePNG/<exp>/<subdir>/iter_020000.pth \
  --data-dir "$SYNAPSE_ROOT/dcmamba_h5" \
  --role model \
  --device cuda:0
```

`evaluate.py` reports per-organ DSC and ASD. ASD is counted as 0 for an organ
whose prediction or ground truth is empty in a test volume.

## Reproducibility

- Split seed: `1337`
- Labeled data: 10% (256 of 2,211 training slices) or 20% (522 slices); labeled
  slices are drawn from every training case in proportion to its slice count
  (`--dcmamba_sampling stratified`)
- Backbone: UMamba
- TAPE: constant `beta = 0.1`, text-initialised prototypes, stop-gradient on
  the unlabeled paths, anchor branch enabled after 3,000 iterations
- The last iteration is reported; no checkpoint is selected on the test set.

Additional parameter settings will be released after paper acceptance.

## Pascal VOC 2012

Preparation, anchor generation, the deduplicated multi-GPU schedule, and
third-party attribution are documented in
[`natural_segmentation/voc2012/README.md`](natural_segmentation/voc2012/README.md).

