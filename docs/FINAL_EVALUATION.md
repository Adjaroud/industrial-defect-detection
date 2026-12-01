# Final evaluation on the official test set

## Seal and test audit

Before opening the official test set, the protocol designated **ImageNet-pretrained ResNet18 U-Net (E4b, seed 42)** as the primary detector, **Compact U-Net from scratch (E1, seed 42)** as the compact reference and **Compact U-Net with augmentation (E5a, seed 42)** as the exploratory variant. The seal contains checkpoints and hashes, thresholds, run configurations, partitions, versions and evaluation procedures. Validation selected the operating points and the test evaluation applied them unchanged.

The protocol was sealed on 1 December 2026 at 10:14:24 Paris time. First test access was recorded at 10:14:49 after verification. The audit found the expected 1,004 pairs, with 110 positives, 894 negatives, 146,411,528 native pixels and 486,461 annotated pixels. It found no exact duplicates within test or between development and test. All images were retained. Exact-duplicate auditing does not resolve physical-part dependence. [Sealed protocol](../artifacts/final_evaluation/final_protocol.json) · [Test audit](../artifacts/final_evaluation/official_test/test_audit.json) · [Test manifest](../artifacts/final_evaluation/official_test/test_manifest.csv)

## Individual results

Each AP cell shows image AP / exact pixel AP. Thresholded recall and FPR use the operating points selected on development validation. The complete CSV compares counts, precision, F1, Dice, IoU, intervals and size-specific recall on both partitions.

| Configuration | Validation AP | Test AP | Validation recall / FPR | Test recall / FPR |
|---|---:|---:|---:|---:|
| E0 | 0.2516 / 0.0747 | 0.2039 / 0.1183 | 14.29% / 4.56% | 12.73% / 4.14% |
| E1 · 42 | 0.8990 / 0.6322 | 0.8973 / 0.6914 | 87.76% / 3.60% | 86.36% / 5.70% |
| E1 · 123 | 0.8735 / 0.5822 | 0.8798 / 0.5956 | 83.67% / 4.80% | 85.45% / 6.04% |
| E1 · 2026 | 0.8865 / 0.6235 | 0.8954 / 0.6625 | 87.76% / 3.60% | 88.18% / 4.36% |
| E2 · 42 | 0.7125 / 0.0747 | 0.6393 / 0.0745 | 65.31% / 3.84% | 52.73% / 4.36% |
| E3 · 42 | 0.7862 / 0.5046 | 0.7645 / 0.4946 | 85.71% / 2.16% | 78.18% / 4.03% |
| E4a · 42 | 0.8491 / 0.5996 | 0.8625 / 0.6420 | 81.63% / 4.56% | 84.55% / 6.82% |
| E4a · 123 | 0.8475 / 0.4736 | 0.8099 / 0.4724 | 85.71% / 4.08% | 79.09% / 7.38% |
| E4a · 2026 | 0.8571 / 0.5367 | 0.8007 / 0.5112 | 81.63% / 4.08% | 72.73% / 5.59% |
| E4b · 42 | 0.9081 / 0.6157 | 0.8891 / 0.6426 | 89.80% / 3.12% | 86.36% / 3.13% |
| E4b · 123 | 0.9234 / 0.5757 | 0.8898 / 0.6074 | 91.84% / 3.60% | 84.55% / 5.15% |
| E4b · 2026 | 0.9381 / 0.6544 | 0.9108 / 0.6934 | 95.92% / 4.32% | 88.18% / 4.81% |
| E5a · 42 | 0.8883 / 0.5498 | 0.8997 / 0.6063 | 91.84% / 4.08% | 89.09% / 5.48% |
| E5b · 42 | 0.8782 / 0.5519 | 0.8560 / 0.6325 | 81.63% / 4.08% | 80.00% / 4.70% |

[Metrics CSV](../artifacts/final_evaluation/official_test/metrics.csv) · [Per-image predictions and pixel counts](../artifacts/final_evaluation/official_test/predictions.csv) · [Results JSON](../artifacts/final_evaluation/official_test/results.json)

### Pre-designated checkpoints

| Model | TN / FP / FN / TP | Recall, Wilson 95% CI | FPR, Wilson 95% CI | Precision / F1 | Global Dice / IoU / positive Dice |
|---|---:|---:|---:|---:|---:|
| ResNet18 U-Net · E4b | 866 / 28 / 15 / 95 | 86.36% [78.71%–91.56%] | 3.13% [2.18%–4.49%] | 77.24% / 81.55% | 0.6005 / 0.4290 / 0.5843 |
| Compact U-Net · E1 | 843 / 51 / 15 / 95 | 86.36% [78.71%–91.56%] | 5.70% [4.37%–7.42%] | 65.07% / 74.22% | 0.6386 / 0.4690 / 0.5898 |
| Augmented compact U-Net · E5a | 845 / 49 / 12 / 98 | 89.09% [81.90%–93.65%] | 5.48% [4.17%–7.17%] | 66.67% / 76.26% | 0.5754 / 0.4039 / 0.5436 |

E4b and E1 each detect 95 of 110 positives. E4b raises 28 false alarms and E1 raises 51. E1 has higher exact pixel AP and global Dice at the recorded operating point. E5a detects 98 positives and raises 49 false alarms. E4b stays below the development reference of 5% FPR, while E1 and E5a exceed it. Wilson intervals assume independent Bernoulli observations, which could be violated by repeated views of one part. [Metric conventions](DATASET_AND_METHODOLOGY.md#metrics)

![Image- and pixel-level test precision–recall curves](figures/official-test-pr.png)

![Test confusion matrices for the three pre-designated checkpoints](figures/official-test-confusion.png)

[PR points](../artifacts/final_evaluation/official_test/precision_recall.csv)

### Recall by training-defined defect size

| Checkpoint | Q1 · 24 positives | Q2 · 31 | Q3 · 27 | Q4 · 28 |
|---|---:|---:|---:|---:|
| E4b-42 | 18/24 | 28/31 | 22/27 | 27/28 |
| E1-42 | 15/24 | 29/31 | 24/27 | 27/28 |
| E5a-42 | 17/24 | 30/31 | 24/27 | 27/28 |

The smallest test quartile has the lowest recall for all three designated models. Quartile denominators are small and should be considered when interpreting the differences. [All size-group results](../artifacts/final_evaluation/official_test/recall_by_size.csv)

### Across training seeds

Means ± empirical sample SD across seeds 42, 123 and 2026. Standard deviations for rates are percentage points.

| Model | Validation image AP → test | Validation pixel AP → test | Test recall | Test FPR | Test global Dice |
|---|---:|---:|---:|---:|---:|
| E1 | 0.8863 ± 0.0127 → 0.8908 ± 0.0096 | 0.6126 ± 0.0267 → 0.6498 ± 0.0491 | 86.67 ± 1.39% | 5.37 ± 0.89% | 0.6053 ± 0.0467 |
| E4a | 0.8513 ± 0.0052 → 0.8244 ± 0.0334 | 0.5366 ± 0.0630 → 0.5419 ± 0.0889 | 78.79 ± 5.91% | 6.60 ± 0.92% | 0.5293 ± 0.0553 |
| E4b | 0.9232 ± 0.0150 → 0.8966 ± 0.0123 | 0.6152 ± 0.0394 → 0.6478 ± 0.0432 | 86.36 ± 1.82% | 4.36 ± 1.08% | 0.5980 ± 0.0369 |

The E4b–E4a mean image AP gain is about 0.072 on both partitions. The E4b–E1 gain moves from about 0.037 on validation to 0.006 on test. Their test pixel AP means are close. Three checkpoints on the same images provide descriptive run-to-run variation. [Full multi-seed table](../artifacts/final_evaluation/official_test/multi_seed.csv)

### Qualitative error review

The historical sheets selected the two highest-scored true positives, two highest-scored false positives, and two lowest-scored false negatives per designated model. E4b and E1 both raise a small, isolated response on negative image 20322 and miss a defect at the upper-left boundary of 20236. Both detect image 20117, while their predicted masks cover only one of its two annotated regions. The selection rule and IDs are reported in the results. The image-based sheets are held in the local archive. [Exported cases](../artifacts/final_evaluation/official_test/results.json) · [Release scope](../NOTICE.md#local-artifacts)

## Verification and reproduction

The 14 scoring passes totalled 5 min 43 s on the local machine, excluding audit. E0 used the CPU and neural models used the RTX 3050. A separate export check reproduced image metrics, confidence intervals, size groups and pixel results from 14,056 predictions and 28 PR curves. Before test access, 61 local tests passed. The dataset-free CPU copy passed 60 tests and skipped the real-data batch. Reproduce the numeric exports on CPU or follow the sealed inference instructions with the original private assets. [Evaluation log](../artifacts/final_evaluation/evaluation.log) · [Export check](../artifacts/final_evaluation/export_verification.log) · [Reproduction](REPRODUCTION.md#verify-exports-or-rerun-sealed-inference)
