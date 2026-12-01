# Robustness and error analysis

## Acquisition perturbations

The study evaluated E0, E1, E4a and E4b on the 466 development validation images with fixed clean-validation image and pixel thresholds. The neural runs retained their historical AMP modes (FP16 for E1, BF16 for E4a/E4b) and batch size two. Every model receives the same perturbation for a given image and level. The masks and native pixel grid stay fixed.

| Family | Transformation | Evaluation levels |
|---|---|---|
| Gaussian noise | `x + σZ`, with independent standard normal draws by pixel and channel | σ = 5, 15, 25 on the 8-bit scale |
| Gaussian blur | Normalized Gaussian kernel of radius `ceil(3σ)`, with OpenCV `BORDER_REFLECT_101` | σ = 0.5, 1, 2 px |
| Brightness | `f × x` | 0.6, 0.8, 1.2, 1.4 |
| Contrast | `127.5 + f × (x − 127.5)` | 0.5, 0.75, 1.25, 1.5 |

Intensities are clipped to `[0, 255]`, rounded with `np.rint` and converted to `uint8` before padding. PCG64 uses `SeedSequence([42, int(image_id)])` for the main noise draw. Noise levels for the same image scale the same draw. The fixed contrast midpoint can change mean brightness after clipping. Exact pixel AP is reported for clean images and for noise 15, blur 1, brightness 0.6 and contrast 0.5. Other conditions report the thresholded Dice metrics and image metrics. The evaluation verified all four sets of clean historical scores and produced 27,960 image predictions. [Per-condition CSV](../artifacts/robustness_study/evaluation/metrics.csv) · [Prediction records](../artifacts/robustness_study/evaluation/image_predictions.csv) · [Recall by size](../artifacts/robustness_study/evaluation/recall_by_size.csv)

![Acquisition perturbations on development validation](figures/validation-perturbations.png)

At noise σ = 15, E4b's image AP decreases from 0.908 to 0.826 and its FPR climbs from 3.12% to 98.32%. E4a reaches 90.41% FPR. E1 retains a low FPR of 1.68% while recall falls to 65.31%. At σ = 25, both ResNet18 U-Nets flag all images. Under blur σ = 2 px, E0's AP increases from 0.252 to 0.628 and recall at the fixed threshold falls to zero. E4b detects six of 16 smallest-quartile validation defects under that blur, compared with 14 on clean inputs. E1's AP and Dice are comparatively stable over brightness changes. E4a and E4b reach 100% FPR at brightness 1.4. At contrast factor 1.5, E1 flags every image. Ranking quality and the location of a previously selected threshold change differently under acquisition shifts.

## Photometric training augmentation

E5a starts from the same initialization as E1 (Compact U-Net, FP16). E5b starts from the same ImageNet-initialized weights as E4b (ResNet18 U-Net, BF16). Seed 42, AdamW, masked BCE, batch size, order and the 15-epoch budget are matched to the respective baselines. Half of training draws leave native images unchanged. The other half choose one perturbation uniformly and sample its strength uniformly within noise SD `[0,25]`, blur SD `[0,2]`, brightness `[0.6,1.4]`, or contrast `[0.5,1.5]`. PCG64 derives draws from training seed, epoch and a stable BLAKE2s identifier. This keeps them independent of model and sampler RNG state and replayable after resume. The audit replayed 27,975 image–epoch decisions, of which 14,030 were clean. [Policy audit](../artifacts/augmentation_study/augmentation_draw_audit.json) · [Training order](../artifacts/augmentation_study/evaluation/train_orders.csv)

The best checkpoint and thresholds are selected on clean validation, then applied to the same 14 perturbation conditions. For noise, a second realization uses evaluation seed 2026. Worst cases are minima for benefit metrics and maxima for FPR. Exact pixel AP is computed only for the four selected perturbations, with an additional result for noise 15 under seed 2026. The comparison produced 33,552 image predictions and 24 exact pixel AP results. [Metrics CSV](../artifacts/augmentation_study/evaluation/metrics.csv) · [Audit and settings](../artifacts/augmentation_study/evaluation/augmentation.json)

| Model | Clean image AP / pixel AP | Clean recall / FPR | Perturbed mean recall | Perturbed mean FPR | Within 5% FPR |
|---|---:|---:|---:|---:|---:|
| E1 | 0.8990 / 0.6322 | 87.76% / 3.60% | 77.41% | 12.49% | 12/14 |
| E5a | 0.8883 / 0.5498 | 91.84% / 4.08% | 83.82% | 11.17% | 9/14 |
| E4b | 0.9081 / 0.6157 | 89.80% / 3.12% | 86.73% | 49.49% | 5/14 |
| E5b | 0.8782 / 0.5519 | 81.63% / 4.08% | 85.13% | 41.45% | 6/14 |

E5a improves mean recall in the smallest validation quartile from 66.96% to 79.46%. At blur σ = 2 it detects 15 of 16 small defects instead of nine, while FPR rises from 3.12% to 14.15%. E5b raises mean global Dice from 0.260 to 0.313. At brightness factor 1.2 its FPR drops from 73.86% to 27.10%. At contrast 1.5, it rises from 29.02% to 95.20%. Both augmented models lose image and pixel AP on clean validation. [Mean and worst cases](../artifacts/augmentation_study/evaluation/summary.csv) · [Paired differences](../artifacts/augmentation_study/evaluation/paired_differences.csv) · [Size-specific recall](../artifacts/augmentation_study/evaluation/recall_by_size.csv)

The 15 epochs including validation took 21 min 38 s for E5a and 18 min 57 s for E5b on the RTX 3050 Laptop GPU. Peak PyTorch allocation was 560.4 MiB and 583.2 MiB, respectively. E5a selected epoch 11 with thresholds 0.150153 (image) and 0.266071 (pixel), and E5b selected epoch 10 with thresholds 0.233706 and 0.316581. [E5a metrics](../artifacts/augmentation_study/e5a/metrics.json) · [E5b metrics](../artifacts/augmentation_study/e5b/metrics.json)

![Training augmentation comparison on development validation](figures/validation-augmentation.png)

At noise SD 15, E5b reduces E4b's FPR from 98.32% to 44.60% under seed 42, and from 98.56% to 47.00% under seed 2026. At noise SD 25, both models flag every image under both draws. E1 and E5a meet the 5% budget at all three noise levels under both draws. E5a has lower image AP than E1 at every noise level for both seeds.

![Two draws of the Gaussian noise perturbation](figures/noise-seed-check.png)

## Clean-validation errors

At seed 42, E1 and E4b share three false negatives and seven false positives. Across the three training seeds, five false negatives and six false positives occur in at least two seeds of each model. Error descriptors measure native-edge distance, local grayscale contrast against a five-pixel ring, and the number and size of eight-connected predicted components. Case 10065 is missed by both models on every seed despite an annotated area of 1.72% and a 72 px distance to the image boundary. Its measured local contrast is 4.41 gray levels. Case 10071 produces a broad false response for both models on every seed. Both flag positive case 11404 but their masks miss the annotation. On 11477, 78.5% of E1's predicted pixels lie outside the annotation versus 37.1% for E4b. These cases are descriptive. [Error recurrence](../artifacts/robustness_study/evaluation/error_recurrence.csv) · [Error descriptors](../artifacts/robustness_study/evaluation/clean_error_descriptors.csv) · [Summary](../artifacts/robustness_study/evaluation/error_summary.json)

An FP32 replay with TF32 disabled on clean validation changes one positive decision per model relative to the historical AMP outputs. E1's image AP remains 0.898950, and E4b's moves from 0.908080 to 0.907971. The number of false positives stays the same. [Precision diagnostic](../artifacts/robustness_study/evaluation/precision_comparison.json) · [Score pairs](../artifacts/robustness_study/evaluation/precision_predictions.csv)

The perturbations change one factor at a time on encoded RGB. Their amplitudes and frequencies describe this experiment. Real acquisition changes may combine factors. The augmentation comparison has one training seed per model, and the alternative noise draw probes evaluation noise within that setup. [Independent test error review](FINAL_EVALUATION.md#qualitative-error-review) · [Reproduction commands](REPRODUCTION.md#auxiliary-validation-analyses)
