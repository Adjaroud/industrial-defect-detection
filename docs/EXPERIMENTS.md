# Development experiments

These experiments use the frozen development split. The official test tables are reported separately. Epoch budgets, seeds, initializations, mixed-precision modes and validation-selected thresholds are listed per run in the sealed manifest. [Methodology](DATASET_AND_METHODOLOGY.md) · [Run configurations](../artifacts/final_evaluation/final_protocol.json)

## OpenCV baseline (E0)

E0 converts native RGB to grayscale. It takes the pixelwise maximum of `gray − opening(gray)` (top hat) and `closing(gray) − gray` (black hat). The square structuring element is centered and uses replicated border values. Scores are divided by 255, preserving their common 8-bit scale. The models compared kernels of 7, 15, 31 and the maximum across all three. Validation recall at the 5% FPR constraint comes first in selection, followed by image AP, mean positive Dice, and fewer/smaller kernels. The single 31 × 31 kernel ties the multi-kernel version and wins on simplicity.

| Kernel (px) | Training image / pixel AP | Validation image / pixel AP | Validation recall / FPR |
|---|---:|---:|---:|
| 7 | 0.1683 / 0.0447 | 0.1509 / 0.0271 | 4.08% / 4.56% |
| 15 | 0.2091 / 0.0980 | 0.1785 / 0.0581 | 10.20% / 4.80% |
| 31 or multi-kernel max | 0.2649 / 0.1330 | 0.2516 / 0.0747 | 14.29% / 4.56% |

The selected image and pixel thresholds are 232/255 and 54/255. The validation confusion matrix is `[[398, 19], [42, 7]]`. An isolated response near an image edge can raise the maximum even when most pixels remain below the pixel threshold. On an Intel Core i5-12450H, the median/P95 for 100 preloaded validation images was 1.20/2.48 ms, with one OpenCV thread and OpenCL disabled. This timing excludes decoding and evaluation. [Kernel study](../artifacts/e0/kernel_study.csv) · [PR figure](figures/validation-opencv-pr.png) · [Metrics](../artifacts/e0/metrics.json)

## Compact U-Net from scratch (E1)

The network has 1,942,577 trainable parameters. Its encoder widths are 16, 32, 64 and 128, each followed by a stride-two max pool. The bottleneck has 256 channels. The decoder uses stride-two transposed convolutions and concatenates encoder features before each two-convolution block. Blocks use two 3 × 3 convolutions with GroupNorm and ReLU. The 1 × 1 projection returns a single logit per pixel. Seed 42 starts with five epochs and resumes to a total of 15 using the optimizer, scaler and sampler states. The initial best checkpoint was at epoch 3. [Learning curves](figures/initial-unet-learning.png) · [Initial PR curves](figures/initial-unet-pr.png) · [Initial metrics](../artifacts/e1_run_01/metrics.json)

All neural experiments use AdamW (learning rate 0.001, weight decay 0.0001) and batch size two. E1–E3 use CUDA FP16 autocast. E1 averages BCE with logits over valid pixels. An early AMP/FP32 diagnostic on the epoch-3 checkpoint reproduced all 466 historical AMP scores and the same thresholded confusion matrix in both numerical modes. The AP difference was about 0.000022 and 141 of 67,820,035 valid pixel decisions changed. [Diagnostic](../artifacts/loss_comparison/diagnostic/diagnostic.json)

## Loss comparison (E1–E3)

E2 uses an equal mixture of masked BCE and Soft Dice. For each valid image, Dice is `(2 × sum(p y) + 1) / (sum(p) + sum(y) + 1)` in FP32, and its loss is one minus that value. An empty annotation gives a penalty of `sum(p) / (sum(p) + 1)`. E3 uses binary focal loss `BCE × (1 − p_t)^2`, with no additional alpha weighting. The implementation uses a stable expression for `1 − p_t` from BCE and averages over valid pixels. Training order, architecture and checkpoint selection criteria are matched.

| Model | Budget | Best epoch | Image AP | Pixel AP | Recall / FPR |
|---|---:|---:|---:|---:|---:|
| E1 · BCE | 5 | 3 | 0.6711 | 0.3888 | 75.51% / 3.12% |
| E1 · BCE | 15 | 15 | 0.8990 | 0.6322 | 87.76% / 3.60% |
| E2 · BCE + Dice | 5 | 3 | 0.6835 | 0.2179 | 61.22% / 3.60% |
| E2 · BCE + Dice | 15 | 15 | 0.7125 | 0.0747 | 65.31% / 3.84% |
| E3 · focal | 5 | 3 | 0.4854 | 0.3788 | 0.00% / 0.00% |
| E3 · focal | 15 | 15 | 0.7862 | 0.5046 | 85.71% / 2.16% |

E2's image ranking improved while pixel AP fell. Its final image and pixel thresholds were approximately `1.11e-6` and `4.62e-8`. At epoch budget five, E3's highest-score tie contained 37 positives and 33 negatives. Including the group breaks the budget, so the selected threshold yields no alerts. E3's 15-epoch checkpoint lowers FPR relative to E1 and misses one additional validation positive. [Loss comparison CSV](../artifacts/loss_comparison/analysis/comparison.csv) · [AP by epoch](figures/validation-losses.png) · [Recall by size](../artifacts/loss_comparison/analysis/recall_by_size.csv)

## ResNet18 U-Net (E4a, E4b)

The ResNet18 encoder excludes its classification head. E4a uses random weights. E4b initializes the encoder from TorchVision `IMAGENET1K_V1` and fine-tunes the entire network with masked BCE. Both share decoder initialization, ImageNet normalization and training order for each seed. The decoder takes five skips from the encoder and normalized RGB, then uses transposed convolutions, concatenation and double-convolution blocks. [Architecture diagram](figures/resnet18-unet.png) · [Source implementation](../defectvision/models/resnet_unet.py)

After an early E4a FP16 run encountered nonfinite decoder activations at validation batch 183, the controlled comparison used BF16 for both variants. A locked-batch replay found finite BF16 and FP32 losses. Six-image micro-overfitting checks in BF16 reached final BCE of 0.0669 for E4a and 0.0662 for E4b. The main 15-epoch fits used full fine-tuning, 14,241,713 trainable parameters, and peak allocated VRAM of 583.2 MiB. E4b's seed-42 checkpoint is at epoch 9. On validation it reached 0.9081 image AP, 0.6157 exact pixel AP, 89.80% recall and 3.12% FPR. [Precision diagnostic](../artifacts/transfer_learning/fp16_diagnostic.json) · [Validation comparison](../artifacts/transfer_learning/analysis/comparison.csv) · [AP comparison](figures/validation-transfer.png)

## Three training seeds

E1, E4a and E4b use seeds 42, 123 and 2026 on the same development split. Additional seeds use fresh initialization and their own seeded order. The ordered image hashes verify matched E4 pairs and the intended seed-42 E1 replay. E4b improves mean validation image AP by 0.0719 over E4a and exact pixel AP by 0.0786. Both AP differences are positive in all three pairs. This measures variability under repeated initializations and shuffles on one split. [Per-seed results](../artifacts/reproducibility_study/analysis/per_seed.csv) · [Paired differences](../artifacts/reproducibility_study/analysis/paired_differences.csv) · [Three-seed figure](figures/validation-seeds.png) · [Paired figure](figures/paired-transfer.png)

## Latency

The batch-one benchmark uses 32 validation images and two CPU threads. It warms each mode, synchronizes CUDA around timed blocks, and times forward separately from the full pipeline. The latter includes decoding, preprocessing, sigmoid, native-mask extraction and image decisions. Measurements are specific to the local CPU and RTX 3050 Laptop GPU. Median / P95 values are in milliseconds.

| Model and mode | Forward | Full pipeline |
|---|---:|---:|
| E1 CPU FP32 | 100.29 / 112.32 | 106.79 / 115.55 |
| E4b CPU FP32 | 148.23 / 161.30 | 150.30 / 159.25 |
| E1 GPU FP32 | 25.88 / 26.09 | 30.97 / 31.67 |
| E4b GPU FP32 | 25.77 / 26.05 | 30.57 / 31.26 |
| E1 GPU AMP FP16 | 13.94 / 14.20 | 19.47 / 21.23 |
| E4b GPU AMP BF16 | 10.87 / 12.87 | 16.24 / 18.72 |

[Latency table](../artifacts/reproducibility_study/latency/latency.csv) · [Individual timings](../artifacts/reproducibility_study/latency/latency_samples.csv) · [Latency figure](figures/validation-latency.png) · [Reproduction commands](REPRODUCTION.md)

The later CPU-only check uses the same sampling size and clean validation inputs. Median/P95 forward times were 105.40/125.96 ms for E1 and 151.19/192.04 ms for E4b. Full-pipeline times were 106.88/118.46 ms and 151.80/161.70 ms. Each model and scope has 10 warmup calls and 64 timed observations. [CPU-only export](../artifacts/robustness_study/cpu_latency/latency.csv)
