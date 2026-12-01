# Industrial Defect Detection

**Industrial Surface Defect Detection & Segmentation with PyTorch**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)](#pytorch-installation)
[![PyTorch 2.9.1](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C)](#pytorch-installation)
[![MIT license](https://img.shields.io/badge/License-MIT-3A7D44)](LICENSE)
[![CPU checks](https://github.com/Adjaroud/industrial-defect-detection/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/Adjaroud/industrial-defect-detection/actions/workflows/cpu.yml)

The primary model pairs an ImageNet-pretrained ResNet18 encoder with a custom U-Net decoder. It localizes defects in production-part images and flags images for inspection. The study also evaluates a compact U-Net trained from scratch and an OpenCV baseline.

## Independent test results

**ImageNet-pretrained ResNet18 U-Net (E4b), the pre-designated detector at seed 42, achieved 86.36% recall and a 3.13% false-positive rate** on the official KolektorSDD2 test set at thresholds fixed on development validation. Its recall improved over OpenCV by **+73.64 percentage points**, calculated from 95 versus 14 detections among 110 positive images.

All checkpoints and thresholds were selected on development validation and sealed before opening the **1,004-image official test set** (110 positives, 894 negatives). Pixel AP is exact over native pixels.

| Model | Role | Image AP | Pixel AP | Recall | False-positive rate |
|---|---|---:|---:|---:|---:|
| E0 OpenCV | Classical baseline | 0.2039 | 0.1183 | 12.73% | 4.14% |
| ImageNet-pretrained ResNet18 U-Net (E4b) | Primary detector | 0.8891 | 0.6426 | **86.36%** | **3.13%** |
| Compact U-Net from scratch (E1) | Compact reference | 0.8973 | **0.6914** | 86.36% | 5.70% |
| Compact U-Net with augmentation (E5a) | Exploratory comparison | 0.8997 | 0.6063 | 89.09% | 5.48% |

The neural rows use seed 42. Compact U-Net (E1) uses **1.94M parameters** and reached the same recall as the primary model, with higher pixel AP and more false alerts (51 versus 28). This makes it a useful smaller alternative where pixel localization or model size takes priority. [Final results](docs/FINAL_EVALUATION.md) · [Metrics CSV](artifacts/final_evaluation/official_test/metrics.csv)

## Model Architecture

The primary model takes 672 × 256 padded RGB inputs and reduces the spatial grid five times to a 512 × 21 × 8 bottleneck. Its custom decoder upsamples with transposed convolutions and concatenates matching skip features, including the normalized RGB input at full resolution. A 1 × 1 convolution produces one logit per pixel. All **14,241,713 trainable parameters** are fine-tuned with masked binary cross-entropy. [Architecture and experimental setup](docs/EXPERIMENTS.md#resnet18-u-net-e4a-e4b)

![ResNet18 U-Net encoder and custom decoder with all tensor shapes and five concatenated skips](docs/figures/resnet18-unet.png)

Sigmoid converts logits to pixel scores. The pixel threshold yields a segmentation mask. The image threshold uses the maximum score over valid pixels to flag the image. Padding is excluded from loss, metrics and the image score.

![Decision pipeline with separate mask and image thresholds applied to the valid pixel scores](docs/figures/decision-pipeline.png)

## Experimental curves

![Image and pixel precision–recall curves for the three pre-designated seed-42 checkpoints on the official test set](docs/figures/official-test-pr.png)

![Image and pixel AP, recall and false-positive rate for three training seeds on development validation](docs/figures/validation-seeds.png)

The three-seed **test** image AP was 0.8908 ± 0.0096 for E1, 0.8244 ± 0.0334 for the randomly initialized ResNet18 U-Net (E4a), and 0.8966 ± 0.0123 for E4b (sample SD). The second figure shows **development validation**. [Multi-seed test results](artifacts/final_evaluation/official_test/multi_seed.csv) · [Confusion matrices](docs/figures/official-test-confusion.png)

## Dataset and protocol

KolektorSDD2 contains production-part images with pixel-level defect annotations. The official training partition was split into **1,865 training images** and **466 validation images** using a fixed manifest. The test set was audited separately. No exact decoded-image duplicates were detected within test or between development and test. Independence by physical part remains unverified. [Dataset and methodology](docs/DATASET_AND_METHODOLOGY.md) · [Dataset and terms](https://www.vicos.si/resources/kolektorsdd2/) · [Dataset paper](https://prints.vicos.si/publications/385) · [Sealed protocol](artifacts/final_evaluation/final_protocol.json)

## Robustness and errors

On **development validation**, E4b's FPR rose from 3.12% to 98.32% at Gaussian noise σ = 15 on the 8-bit scale with the validation threshold fixed. Photometric augmentation reduced that FPR to 44.60% in E5b and to 47.00% with a second noise realization. Both augmented models lost image and pixel AP on clean validation. On the official test, qualitative review found isolated false alarms, missed defects near an edge, and detections whose pixel masks covered only part of the annotation. [Robustness and augmentation](docs/ROBUSTNESS_STUDY.md) · [Test error analysis](docs/FINAL_EVALUATION.md#qualitative-error-review)

## PyTorch installation

### Quick start on CPU

Use Python 3.12 from the repository root. Create and activate a virtual environment, then install the CPU wheel pair and project dependencies.

```bash
python -m venv .venv
# Linux or macOS shell: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-unet.txt -r requirements-baseline.txt
python -m pytest -q --basetemp=./.pytest_tmp
python -m scripts.verify_public_results
```

The wheel-index command targets Windows and Linux. For macOS, use the matching versions on the default index according to the official wheel instructions. The CPU workflow tests the public files without dataset images. Export verification recalculates metrics from the published tables. Full inference needs the original dataset, matching local checkpoints and the sealed CUDA environment. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/) · [Windows CUDA and reproduction guide](docs/REPRODUCTION.md) · [CPU workflow](.github/workflows/cpu.yml)

## Repository layout

| Path | Purpose |
|---|---|
| [defectvision/](defectvision/) | Dataset, models, augmentation, losses and metrics |
| [scripts/](scripts/) | Data preparation, training, analysis and evaluation entry points |
| [tests/](tests/) | CPU regression tests with synthetic data and frozen metadata |
| [artifacts/final_evaluation/](artifacts/final_evaluation/) | Sealed protocol, official test tables and aggregate figures |
| [docs/](docs/) | [Technical report](docs/TECHNICAL_REPORT.md), methodology, experiments, evaluation and reproduction |

## Scope and licenses

This is a research study on one dataset, with few positive examples, three seeds for selected families, and synthetic acquisition perturbations. A next research step would be a part-grouped external split and a study with real acquisition shifts. The results characterize this protocol and test set.

The MIT license covers the original project code. KolektorSDD2 and applicable dataset-derived content are covered separately under CC BY-NC-SA 4.0. The repository contains numeric evidence and aggregate figures. Raw images, masks and trained weights stay local. [Code license](LICENSE) · [Attribution and release scope](NOTICE.md)
