# Industrial Defect Detection technical report

## Research question

The study asks how far supervised segmentation improves detection of surface defects over a classical vision pipeline, under a fixed false-alarm budget. It tests loss formulation, ImageNet initialization and photometric augmentation. The final evaluation keeps three roles fixed from development: E4b as the primary detector, E1 as the compact reference and E5a as an exploratory variant. The reported seed-42 results use the checkpoints chosen on development validation.

## Data and evaluation

KolektorSDD2 provides 2,331 images in its official training partition and 1,004 official test images. The project's development split used 1,865 images for training (197 positives) and 466 for validation (49 positives). Image labels are derived from the presence of positive pixels in the binary mask. The split uses seed 42 and stratifies by label. The split procedure tracks decoded-image duplicates and can use confirmed grouping information. Physical-part independence remains unverified. The test audit confirmed 110 positives, 894 negatives and no exact decoded-image matches within test or between development and test. [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/) · [Data pipeline](DATASET_AND_METHODOLOGY.md) · [Final audit](../artifacts/final_evaluation/official_test/test_audit.json)

For neural models, native RGB is scaled to `[0, 1]` and padded to `672 × 256` without resizing. Losses, pixel metrics and image scoring exclude the padded region. The maximum valid pixel score gives the image score. The best neural checkpoint maximizes image AP on clean validation, with the earliest epoch used for ties. The image threshold maximizes validation recall under the study's 5% FPR budget. The pixel threshold separately maximizes mean Dice over positive validation images. Both operating thresholds are carried to official test unchanged. The protocol records the configurations and SHA-256 values before test access. [Sealed protocol](../artifacts/final_evaluation/final_protocol.json)

Average precision (AP) groups score ties. Pixel AP uses exact ranking increments from float32 scores with temporary disk storage. Global Dice and IoU pool pixel counts. Positive Dice is the mean of per-image Dice across annotated positives. Positive images are grouped for size analysis using train-only area quartiles at 0.685835%, 1.671932% and 3.615099% of the native image area. Wilson intervals for recall and FPR describe binomial sampling uncertainty under independent observations. Images from the same part could violate that assumption. [Final evaluation](FINAL_EVALUATION.md) · [Wilson's original paper](https://www.jstor.org/stable/2276774)

## Experiments and hypotheses

| ID | Configuration | Question |
|---|---|---|
| E0 | RGB-to-gray OpenCV Top Hat and Black Hat, 31-pixel kernel | Can localized bright and dark contrast provide a practical training-free reference? |
| E1 | Compact U-Net, masked binary cross-entropy (BCE) | Can a lightweight supervised model recover more defects and produce usable masks? |
| E2 | Same U-Net with equal weights for BCE and Soft Dice loss | Does an overlap term improve localization under severe foreground imbalance? |
| E3 | Same U-Net with binary focal loss, γ = 2 and no additional α weight | Does down-weighting easy pixels help detection or segmentation? |
| E4a | ResNet18 U-Net, random encoder, BCE | How does the larger architecture perform from a random start? |
| E4b | Same architecture with an ImageNet-initialized encoder, BCE | Does ImageNet initialization improve the controlled ResNet18 comparison? |
| E5a | E1 with photometric training augmentation | Can robustness improve while preserving the compact architecture and clean validation protocol? |
| E5b | E4b with the same augmentation policy | Does augmentation address the observed sensitivity of E4b to acquisition shifts? |

E0 compared training-scale kernels of 7, 15 and 31 pixels and selected its configuration on validation. Local opening and closing produce bright and dark responses on a fixed scale. E1–E3 and E5a use a **1,942,577-parameter U-Net** with four downsampling stages, group normalization, transposed-convolution upsampling and skip connections. E4a, E4b and E5b use a **14,241,713-parameter ResNet18 U-Net**, an ImageNet normalization stage and a five-stage decoder. E4a and E4b share the decoder initialization and batch order for each seed. The comparison between E1 and E4 changes architecture, normalization and AMP dtype together. [OpenCV baseline](EXPERIMENTS.md#opencv-baseline-e0) · [Compact U-Net](EXPERIMENTS.md#compact-u-net-from-scratch-e1) · [Transfer learning](EXPERIMENTS.md#resnet18-u-net-e4a-e4b)

The final neural training budgets were 15 epochs with batch size two and AdamW (learning rate 0.001, weight decay 0.0001). E1–E3 and E5a use CUDA FP16 autocast. Both E4 variants and E5b use BF16 after an early FP16 diagnostic produced nonfinite activations. The loss is masked to native pixels. In E2, Soft Dice is computed per image with smoothing of one and averaged over valid images. E3 uses the standard focal modulation of BCE. [Loss comparison](EXPERIMENTS.md#loss-comparison-e1e3) · [U-Net paper](https://arxiv.org/abs/1505.04597) · [ResNet paper](https://arxiv.org/abs/1512.03385) · [Focal loss paper](https://arxiv.org/abs/1708.02002) · [AdamW paper](https://arxiv.org/abs/1711.05101) · [ImageNet paper](https://arxiv.org/abs/1409.0575)

## Clean validation and independent test

The table gives the seed-42 reference for each neural model. Validation was used for development decisions. The official test was opened after the configuration list, checkpoints, roles and thresholds were sealed.

| Experiment | Validation image AP / pixel AP | Test image AP / pixel AP | Test recall / FPR | Test global / positive Dice |
|---|---:|---:|---:|---:|
| E0 | 0.2516 / 0.0747 | 0.2039 / 0.1183 | 12.73% / 4.14% | 0.1138 / 0.2911 |
| E1 | 0.8990 / 0.6322 | 0.8973 / 0.6914 | 86.36% / 5.70% | 0.6386 / 0.5898 |
| E2 | 0.7125 / 0.0747 | 0.6393 / 0.0745 | 52.73% / 4.36% | 0.0749 / 0.2618 |
| E3 | 0.7862 / 0.5046 | 0.7645 / 0.4946 | 78.18% / 4.03% | 0.5160 / 0.4710 |
| E4a | 0.8491 / 0.5996 | 0.8625 / 0.6420 | 84.55% / 6.82% | 0.5886 / 0.5862 |
| E4b | 0.9081 / 0.6157 | 0.8891 / 0.6426 | 86.36% / 3.13% | 0.6005 / 0.5843 |
| E5a | 0.8883 / 0.5498 | 0.8997 / 0.6063 | 89.09% / 5.48% | 0.5754 / 0.5436 |
| E5b | 0.8782 / 0.5519 | 0.8560 / 0.6325 | 80.00% / 4.70% | 0.5756 / 0.4941 |

E0 detected 14 of 110 positives at its frozen operating point. E1 and E4b each detected 95. E4b had 28 false positives and E1 had 51, while E1 had the higher pixel AP. E4b's test recall was 86.36% (Wilson 95% CI 78.71%–91.56%) and its FPR was 3.13% (2.18%–4.49%). E5a detected 98 positives with 49 false alarms and keeps its exploratory role. [Full test and validation metrics](../artifacts/final_evaluation/official_test/metrics.csv) · [Confusion matrices](figures/official-test-confusion.png)

BCE leads the tested compact-model losses in image AP, pixel AP and recall at the selected operating points. E2's test pixel AP of 0.0745 is accompanied by a global Dice of 0.0749. Selection by validation image AP can retain a checkpoint with poor localization. E3 has fewer false alarms than E1 on the test and lower recall. These are comparisons of specific implementations and training budgets. [Loss curves and diagnostics](EXPERIMENTS.md#loss-comparison-e1e3)

### Multi-seed comparison

The following values are means ± empirical sample SD across seeds 42, 123 and 2026 on each split.

| Model | Validation image AP | Test image AP | Validation pixel AP | Test pixel AP |
|---|---:|---:|---:|---:|
| E1 | 0.8863 ± 0.0127 | 0.8908 ± 0.0096 | 0.6126 ± 0.0267 | 0.6498 ± 0.0491 |
| E4a | 0.8513 ± 0.0052 | 0.8244 ± 0.0334 | 0.5366 ± 0.0630 | 0.5419 ± 0.0889 |
| E4b | 0.9232 ± 0.0150 | 0.8966 ± 0.0123 | 0.6152 ± 0.0394 | 0.6478 ± 0.0432 |

For every matched seed, E4b exceeds E4a in image AP and exact pixel AP on both splits. The average image AP gain is about 0.072 on each split. E4b's mean image AP advantage over E1 narrows from 0.037 on validation to 0.006 on test. Their test pixel AP means are close. Three seeds on the same images provide a descriptive estimate of run-to-run variation. [Multi-seed validation study](EXPERIMENTS.md#three-training-seeds) · [Final multi-seed table](../artifacts/final_evaluation/official_test/multi_seed.csv)

## Robustness on development validation

The robustness study applied Gaussian noise (σ 5, 15, 25 on an 8-bit scale), Gaussian blur, brightness and contrast separately to native validation images. All perturbations used fixed clean-validation thresholds. E4b's FPR rose from 3.12% to 98.32% at noise σ = 15, while image AP decreased from 0.908 to 0.826. E1's FPR was 1.68% at that noise level, with recall reduced from 87.76% to 65.31%. At blur σ = 2 pixels, E0's image AP reached 0.628 and recall at its frozen threshold was zero. These cases show how ranking and fixed-threshold decisions respond differently to acquisition changes. [Robustness protocol and results](ROBUSTNESS_STUDY.md)

E5 leaves a training image clean with probability 0.5. Otherwise it draws one of the four perturbation families uniformly and samples its strength within the recorded range. The draws are reproducible by seed, image ID and epoch. Checkpoints use clean validation with the same selection criteria as their unaugmented counterparts.

- **E5a vs E1.** Across 14 perturbation conditions, mean recall rose from 77.41% to 83.82% and mean recall in the smallest size quartile rose from 66.96% to 79.46%. Conditions at or below 5% FPR fell from 12 to 9, with all three blur levels crossing the budget. Clean validation image AP and pixel AP both fell.
- **E5b vs E4b.** Mean global Dice across the 14 conditions rose from 0.260 to 0.313 and the number of conditions within budget rose from five to six. At σ = 15, FPR fell from 98.32% to 44.60% and from 98.56% to 47.00% with the second noise seed. At σ = 25, both models flagged all images for both noise seeds. Clean validation image AP, pixel AP and recall all fell.

The augmentation study used one training seed per model and tested a second realization of evaluation noise. Its gains are specific to the measured conditions. [Augmentation study](ROBUSTNESS_STUDY.md#photometric-training-augmentation) · [Second noise realization](figures/noise-seed-check.png)

## Qualitative findings and deployment considerations

The smallest test defect quartile had the lowest recall for each pre-designated model. E4b detected 18 of 24, E1 detected 15 and E5a detected 17. Example 20322 elicited a small isolated false alert for E4b and E1. Both missed an annotation at the upper-left edge of 20236. Both detected 20117 at image level, and their masks covered only one of its two annotated regions. These are observations from selected cases. [Size breakdown and qualitative review](FINAL_EVALUATION.md)

For the seed-42 checkpoints, the earlier local validation benchmark measured batch-one full-pipeline median CPU latency of 106.79 ms for E1 and 150.30 ms for E4b, with two threads. The GPU measurements were 19.47 ms and 16.24 ms in their respective historical AMP modes. These timings depend on the machine, the runtime and the numerical mode. [Latency protocol and exports](EXPERIMENTS.md#latency)

## Limits and next research questions

The study uses one industrial dataset from a controlled acquisition environment. Exact duplicate checks establish a narrower claim than part-level independence. The prevalence of defects is low, the smallest-defect cohorts are small and only three seeds were used for the multi-seed comparisons. Synthetic perturbations isolate individual acquisition changes. Real installations may combine shifts in illumination, surface finish, cameras and part mix. The conclusions support research comparison under the measured operating points. Part-grouped external evaluation, measurements under real acquisition changes and analysis of small defects would strengthen the evidence.

The six English reports consolidate the stage reports, which remain in the local development archive. The public evidence supports recomputation of the exported scores and metrics. Full inference requires the original data, checkpoints and recorded environment. [Reproduction guide](REPRODUCTION.md) · [Evidence and licensing](../NOTICE.md)
