# Dataset and methodology

## Dataset and audit

KolektorSDD2 contains images of production parts captured in a controlled environment. The official training partition contains 2,331 RGB PNGs and matching 8-bit, single-channel binary masks. Its native heights range from 602 to 660 px and widths from 184 to 241 px. The five-digit identifiers pair `<id>.png` with `<id>_GT.png`. An image is positive if the binary mask has at least one annotated pixel. In the official training partition, 0.2843% of native pixels are annotated. The median relative annotated area among positive images is 1.5189%. [KolektorSDD2 and license](https://www.vicos.si/resources/kolektorsdd2/) · [Dataset paper](https://prints.vicos.si/publications/385) · [Development audit](../artifacts/audit/train_manifest.csv)

| Partition | Images | Positive | Negative | Use |
|---|---:|---:|---:|---|
| Development training | 1,865 | 197 | 1,668 | Fit models and compute size quartiles |
| Development validation | 466 | 49 | 417 | Select checkpoints and operating thresholds |
| Official test | 1,004 | 110 | 894 | Evaluate the sealed configurations |

Development checks found no exact duplicates. The near-duplicate inspection compared all 2,715,615 training pairs on 24 × 64 thumbnails using RGB RMSE, luminance-gradient RMSE and gradient correlation. The union of the top 100 pairs from each ranking contained 299 candidates. Visual review of the 36 top-ranked pairs found no confirmed near duplicates. The highest correlation was 0.421. The identifier sequence provided no supported grouping rule, and the weak-label split metadata contained no part identifiers. Repeated textures, a changed view or a small defect lost in a thumbnail limit the inspection. Part-level independence remains unverified. [Inspection summary](../artifacts/data/inspection/summary.json) · [Ranked candidate pairs](../artifacts/data/inspection/nearest_pairs.csv)

The split is stratified by image label with seed 42. The current manifest has one group per image. The splitter can merge verified `image_id,group_id` assignments with exact-duplicate groups when a separate grouped split is desired. The foreground fractions are 0.299914% in training and 0.221505% in validation. Median relative defect area among positives is 1.671932% and 1.227580%, respectively, from the audited integer pixel counts. Stratifying by image label leaves the distribution of defect sizes unconstrained. [Frozen split](../artifacts/data/split_manifest.csv) · [Split summary](../artifacts/data/split_summary.json)

The approved split SHA-256 is `31d51c549418c57446ba01e5bc96cf5874f199a3df0369df46dbfaab1e86037e`. `create_dataloaders` verifies the manifest and all official training pairs once before loading work begins. Image fingerprints include `HxW:RGB:` and the decoded RGB pixels. Mask fingerprints cover values 0 and 1 after binarization. Re-encoding a PNG with identical decoded content leaves its fingerprint unchanged. [Integrity code](../defectvision/integrity.py) · [Manifest reconstruction commands](REPRODUCTION.md#download-and-reconstruct-the-development-manifests)

## Tensors and valid pixels

The dataset converts native RGB to float32 `C × H × W` in `[0, 1]` and copies it into the upper left of a 672 × 256 grid. It pads only the bottom and right, without interpolation. The defect mask and `valid_mask` have independent meanings. The former marks annotation and the latter marks the entire native rectangle. For ResNet18 U-Net, ImageNet normalization runs inside the model using mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`. ImageNet normalization also applies to the padded RGB values. Padding exclusion applies to the loss, reported metrics and image score.

The training loader shuffles with a dedicated seeded generator. Validation follows manifest order. The experiments use batch size two and `num_workers=0`. E5 applies photometric augmentation to native pixels before scaling or padding. The dataset also supports joint geometric transforms of the image, mask and validity mask. Training seeds initialize Python, NumPy and PyTorch CPU/CUDA RNGs. Order and augmentation replay are checked separately. Numerical determinism across hardware, kernels or library versions is not assumed. [Data loader](../defectvision/data.py) · [Augmentation study](ROBUSTNESS_STUDY.md#photometric-training-augmentation)

## Scores and operating thresholds

Neural models produce one logit per pixel. The sigmoid is computed in FP32 after mixed-precision inference. The pixel threshold is applied to individual valid pixel scores. The image score is the maximum over valid pixels before applying a separate image threshold. The segmentation mask is independent of whether the image-level flag fires. E0 uses a native-grid contrast response instead of logits and sigmoid.

The neural checkpoint is the one with highest validation image AP, with ties resolved in favor of the earlier epoch. Image thresholds maximize validation recall with FPR at or below 5%, then prefer lower FPR and the higher threshold. Pixel thresholds maximize mean Dice on images with a positive annotation, with ties favoring the higher threshold. Both output decisions use `score >= threshold`. The 5% budget is an experimental operating point. Each threshold and checkpoint was sealed before access to official test. [Sealed protocol](../artifacts/final_evaluation/final_protocol.json)

## Metrics

| Metric | Definition or scope |
|---|---|
| Image recall, precision and FPR | `TP / (TP + FN)`, `TP / (TP + FP)`, and `FP / (FP + TN)` |
| Image F1 and confusion matrix | Harmonic mean of precision and recall. Matrix order is `[[TN, FP], [FN, TP]]`. |
| Global pixel Dice and IoU | `2TP / (2TP + FP + FN)` and `TP / (TP + FP + FN)`, using pooled native-pixel counts |
| Mean Dice on positives | Mean per-image Dice over images with nonempty ground-truth masks. Empty predictions on positives contribute zero. False pixels on negative images still affect pooled metrics. |
| Average precision (AP) | Sum of precision weighted by increments in recall, with tied scores grouped |
| Size-specific recall | Positive train quartile boundaries at 0.685835%, 1.671932% and 3.615099% of native area. Values at a boundary go into the lower group. |

Undefined scalar rates are returned as zero. AP is zero with no positives. Mean positive Dice, size-specific recall and Wilson intervals are undefined for empty eligible groups and exported as missing values. Pixel AP uses exact ranking increments from the distinct positive score levels. The implementation uses a temporary disk file for negative scores to bound memory and preserves ties. Casting E0's 256 contrast levels to float32 preserves their ordering and ties. Test scoring calls the ranking method with both decision thresholds held fixed. [Metrics implementation](../defectvision/metrics.py) · [Exact pixel ranking](../defectvision/evaluation.py) · [Final evaluation](FINAL_EVALUATION.md)
