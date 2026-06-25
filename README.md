# IS-FEC Experiments

Companion experiment code for the paper on interpreting neural classifiers as forward-error-correcting decoders.

## Project Layout

```text
src/is_fec_experiments/
  synthetic/      Bernoulli-channel linear softmax experiments
  inversion/      ImageNet feature inversion and CLIP montage scoring
scripts/          Batch experiment runners
outputs/          Generated logs, reconstructions, and metrics
```

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
make install
pip install -e .
make download-models
```

`make download-models` caches the Torchvision model weights and the OpenCLIP weights. The default inversion model is `regnet_x_3_2gf`, matching the original script behavior. Available models are `regnet_x_400mf`, `regnet_y_400mf`, `regnet_x_800mf`, `regnet_y_800mf`, `regnet_x_1_6gf`, `regnet_y_1_6gf`, `regnet_x_3_2gf`, `regnet_y_3_2gf`, `regnet_x_8gf`, `regnet_y_8gf`, `regnet_x_16gf`, `regnet_y_16gf`, `regnet_x_32gf`, `regnet_y_32gf`, `resnet18`, `resnet34`, `resnet50`, `resnet101`, `resnet152`, `efficientnet_b0`, `efficientnet_b1`, `efficientnet_b2`, `convnext_tiny`, `convnext_small`, `convnext_base`, `vit_b_16`, `vit_b_32`, and `vit_l_16`. ImageNet is expected at `../data/imagenet` by default.

The pinned Torch/Torchvision versions in `requirements.txt` match the environment used for the reference scripts in `/home/iceslice/nn/gen`.

## Run Experiments

Run the full experiment pipeline:

```bash
make experiments
```

Individual experiment targets:

```bash
make experiment-synthetic
make experiment-inversion
make experiment-inversion48
make experiment-inversion-all
make experiment-inversion48-all
make experiment-inversions-all
make experiment-clip
make experiment-clip48
make experiment-clip-all
make experiment-clip48-all
make experiment-clips-all
```

Model architecture statistics can be written with:

```bash
make model-stats
```

This saves parameter, layer, and kernel-size summaries to `outputs/model_stats.json`.

## Current ImageNet48 Protocol

The current reconstruction protocol is the 48-image all-class ImageNet
inversion sweep in `outputs/inversion48/<model>/metrics.json`, followed by
CLIP montage scoring in `outputs/clip48/<model>/clip_montage_metrics.json`.
The current Make defaults are:

```text
LR=0.25
BATCH_SIZE48=48
PRELOGIT_KL_WEIGHT=0.0
LOGIT_KL_WEIGHT=1.0
CLIP_MODEL=ViT-L-14
CLIP_PRETRAINED=openai
```

The inversion target is `--class-id -1`, so candidate images are drawn from all
ImageNet-1k validation classes. After filtering to images correctly classified
by the teacher model and sorting by top-1/top-2 logit margin, the selected
inversion batch is class-capped:

```text
per_class_count <= ceil(batch_size / selected_class_count)
```

For the current ImageNet48 all-class runs this gives `ceil(48 / 1000) = 1`,
and the metrics record `observed_max_per_class=1`.

The feature objective hooks each model's last spatial feature map before the
global pooling/head path. `FEATURE_MODULE` can override that hook. ViT encoder
patch tokens are reshaped into a spatial patch grid after dropping the CLS
token. Feature KL is reported in bits after per-sample feature z-score
normalization.

The optional tail constraints are separate:

```text
PRELOGIT_KL_WEIGHT: input to the final Linear layer
LOGIT_KL_WEIGHT: final ImageNet-1k class-logit distribution
```

For ConvNeXt, `PRELOGIT_KL_WEIGHT` captures the vector after
`avgpool -> LayerNorm2d -> flatten`; `LOGIT_KL_WEIGHT` captures the full model
tail including the final linear classifier.

Useful overrides:

```bash
make experiment-inversion IMAGENET_DIR=../data/imagenet MODEL=resnet50
make experiment-inversion MODEL=convnext_tiny LR=0.1
make experiment-inversion MODEL=convnext_tiny PRELOGIT_KL_WEIGHT=1.0 LR=0.1
make experiment-inversion MODEL=convnext_tiny LOGIT_KL_WEIGHT=0.0 LR=0.1
make experiment-inversion MODEL=convnext_tiny LOGIT_KL_WEIGHT=1.0 LR=0.1
make experiment-inversion MODEL=convnext_tiny BATCH_SIZE=1 LR=0.1
make experiment-inversion MODEL=convnext_tiny FEATURE_MODULE=features.5 LR=0.1
make experiment-inversion-regnet_x_400mf
make experiment-inversion-regnet_x_8gf
make experiment-inversion-resnet18
make experiment-inversion-resnet34
make experiment-inversion-resnet50
make experiment-inversion-resnet101
make experiment-inversion-efficientnet_b0
make experiment-inversion-convnext_tiny
make experiment-inversion-vit_b_16
make experiment-inversion MODEL=resnet152
make experiment-clip-regnet_y_800mf
make experiment-clip-resnet50
make experiment-clip-convnext_small
make experiment-clip-vit_b_16
make experiment-synthetic QS="0.1 0.2" MS="1 8" BERNOULLI_ARGS="--max_epochs 5"
make experiment-clip MONTAGE=outputs/inversion/regnet_x_3_2gf/best_orig_vs_recon_0024_0079_0409_0701_0712_0850_0950_0953_0954.png
```

Each model in the Makefile `MODELS` sweep has separate `experiment-inversion-<model>`, `experiment-inversion48-<model>`, `experiment-clip-<model>`, and `experiment-clip48-<model>` targets. Registered models outside that sweep can still be run with `MODEL=<name>`.

Outputs are written under `outputs/synthetic`, model-specific `outputs/inversion/<model>`, `outputs/inversion48/<model>`, `outputs/clip/<model>`, and `outputs/clip48/<model>`. Synthetic codebooks are saved under `outputs/synthetic/codebooks` as CSV files with one row per class codeword.

Inversion runs also write final metrics, initial KL, and classification accuracy to `metrics.json` in the inversion output directory.

## Inversion Overview

The table below summarizes current 48-image all-class inversion runs from
`outputs/inversion48/<model>/metrics.json` and normalized CLIP ViT-L/14 montage
results from `outputs/clip48/<model>/clip_montage_metrics.json`. Models without
both files are omitted.

`Inv acc` is reconstructed-image top-1 classifier accuracy from the inversion
model family. With `LOGIT_KL_WEIGHT=1.0`, all current listed runs reach 100%
classifier agreement, so CLIP retrieval is the more useful cross-model proxy
for reconstruction quality. `F-KL` is feature KL in bits; `Logit KL` is final
class-distribution KL in bits. CLIP columns use the row/column-normalized
`S_norm` block.

| Model | Inv acc | F-KL before | F-KL after | Logit KL | CLIP-L top-1 | CLIP-L top-5 | CLIP-L match | CLIP-L mismatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `regnet_x_400mf` | 100.0% | 559.82 | 6.13 | 0.0026 | 50.0% | 81.2% | 0.589 | 0.551 |
| `regnet_y_400mf` | 100.0% | 289.31 | 4.03 | 0.0012 | 50.0% | 83.3% | 0.617 | 0.562 |
| `regnet_x_800mf` | 100.0% | 866.17 | 16.22 | 0.0032 | 50.0% | 72.9% | 0.606 | 0.567 |
| `regnet_y_800mf` | 100.0% | 612.02 | 14.97 | 0.0027 | 35.4% | 62.5% | 0.565 | 0.536 |
| `regnet_x_1_6gf` | 100.0% | 846.18 | 43.64 | 0.0045 | 39.6% | 70.8% | 0.603 | 0.575 |
| `regnet_y_1_6gf` | 100.0% | 651.59 | 33.68 | 0.0045 | 33.3% | 56.2% | 0.595 | 0.570 |
| `regnet_x_3_2gf` | 100.0% | 920.71 | 39.70 | 0.0018 | 45.8% | 72.9% | 0.611 | 0.576 |
| `regnet_y_3_2gf` | 100.0% | 1359.17 | 55.66 | 0.0007 | 33.3% | 54.2% | 0.566 | 0.540 |
| `regnet_x_8gf` | 100.0% | 1851.11 | 196.04 | 0.0009 | 29.2% | 47.9% | 0.566 | 0.545 |
| `resnet18` | 100.0% | 469.98 | 126.10 | 0.0048 | 8.3% | 16.7% | 0.600 | 0.597 |
| `resnet34` | 100.0% | 611.00 | 463.77 | 0.0114 | 4.2% | 22.9% | 0.588 | 0.585 |
| `resnet50` | 100.0% | 1510.59 | 139.40 | 0.0105 | 20.8% | 64.6% | 0.557 | 0.539 |
| `resnet101` | 100.0% | 1184.76 | 143.78 | 0.0044 | 20.8% | 58.3% | 0.587 | 0.565 |
| `efficientnet_b0` | 100.0% | 359.46 | 0.21 | 0.0001 | 75.0% | 93.8% | 0.660 | 0.571 |
| `efficientnet_b1` | 100.0% | 106.58 | 0.36 | 0.0003 | 70.8% | 93.8% | 0.693 | 0.581 |
| `efficientnet_b2` | 100.0% | 89.30 | 0.10 | 0.0001 | 62.5% | 91.7% | 0.674 | 0.579 |
| `convnext_tiny` | 100.0% | 90.65 | 0.50 | 0.0062 | 47.9% | 64.6% | 0.608 | 0.561 |
| `convnext_small` | 100.0% | 107.76 | 0.47 | 0.0244 | 20.8% | 39.6% | 0.569 | 0.549 |
| `convnext_base` | 100.0% | 283.41 | 0.76 | 0.0403 | 14.6% | 31.2% | 0.581 | 0.569 |
| `vit_b_16` | 100.0% | 436.77 | 4.01 | 0.0007 | 93.8% | 100.0% | 0.785 | 0.604 |
| `vit_b_32` | 100.0% | 176.91 | 1.04 | 0.0014 | 75.0% | 95.8% | 0.719 | 0.606 |

The strongest CLIP-L/14 reconstructions in this sweep are `vit_b_16`,
`efficientnet_b0`, `vit_b_32`, `efficientnet_b1`, and `efficientnet_b2`.
ConvNeXt reaches low feature/logit KL and perfect class agreement, but CLIP
retrieval falls off from tiny to base, consistent with the observed tail/texture
mismatch in visual reconstructions.

Secondary CLIP ViT-B/32 scores are stored under `outputs/clip48-B16`:

| Model | CLIP-B/32 top-1 | CLIP-B/32 top-5 |
| --- | ---: | ---: |
| `regnet_x_400mf` | 43.8% | 75.0% |
| `regnet_y_400mf` | 54.2% | 81.2% |
| `regnet_x_800mf` | 35.4% | 66.7% |
| `regnet_y_800mf` | 39.6% | 68.8% |
| `regnet_x_1_6gf` | 35.4% | 60.4% |
| `regnet_y_1_6gf` | 20.8% | 52.1% |
| `regnet_x_3_2gf` | 25.0% | 54.2% |
| `regnet_y_3_2gf` | 27.1% | 45.8% |
| `regnet_x_8gf` | 25.0% | 47.9% |
| `resnet18` | 2.1% | 25.0% |
| `resnet34` | 0.0% | 16.7% |
| `resnet50` | 29.2% | 56.2% |
| `resnet101` | 18.8% | 45.8% |
| `efficientnet_b0` | 75.0% | 91.7% |
| `efficientnet_b1` | 70.8% | 91.7% |
| `efficientnet_b2` | 60.4% | 81.2% |
| `convnext_tiny` | 29.2% | 52.1% |
| `convnext_small` | 18.8% | 41.7% |
| `convnext_base` | 20.8% | 37.5% |
| `vit_b_16` | 85.4% | 97.9% |
| `vit_b_32` | 87.5% | 93.8% |

## Smoke Check

For a fast local check that does not download models or require ImageNet:

```bash
make smoke
```

This compiles the package without downloading models or requiring ImageNet.
