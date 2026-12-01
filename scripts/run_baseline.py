"""Run the OpenCV E0 experiment on the frozen train and validation partitions."""

import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from PIL import Image

from defectvision.baseline import DEFAULT_KERNELS, SCORE_LEVELS, MorphologicalBaseline
from defectvision.integrity import FROZEN_MANIFEST_SHA256, manifest_pair_names, verify_data_integrity
from defectvision.metrics import binary_curve, curve_from_histograms, image_summary, pixel_summary, select_image_threshold

MAX_FALSE_POSITIVE_RATE = 0.05


def read_native_pair(train_dir, row):
    image, mask = manifest_pair_names(row)
    with Image.open(train_dir / image) as source:
        rgb = np.asarray(source.convert('RGB'))
    with Image.open(train_dir / mask) as source:
        target = np.asarray(source) > 0
    return rgb, target


class _Study:
    def __init__(self):
        self.scores = []
        self.foreground = np.zeros(256, dtype=np.int64)
        self.background = np.zeros(256, dtype=np.int64)
        self.dice_sum = np.zeros(257, dtype=float)  # Includes the threshold above all scores.
        self.positive_images = 0

    def add(self, response, target):
        # The response and mask are the native rectangle, so every counted pixel is valid.
        self.scores.append(float(SCORE_LEVELS[response.max()]))
        all_pixels = np.bincount(response.ravel(), minlength=256)
        foreground = np.bincount(response[target], minlength=256)
        self.foreground += foreground
        self.background += all_pixels - foreground
        positives = foreground.sum()
        if positives:
            self.positive_images += 1
            self.dice_sum[1:] += 2 * foreground[::-1].cumsum() / (all_pixels[::-1].cumsum() + positives)

    def curves(self, labels):
        return binary_curve(self.scores, labels), curve_from_histograms(SCORE_LEVELS, self.foreground, self.background)


def scan_partition(train_dir, rows, baseline, configurations):
    studies = {sizes: _Study() for sizes in configurations}
    for row in rows:
        rgb, target = read_native_pair(train_dir, row)
        responses = baseline.responses(rgb)
        for size, response in responses.items():
            studies[(size,)].add(response, target)
        if len(responses) > 1:
            studies[baseline.sizes].add(np.maximum.reduce(tuple(responses.values())), target)
    return studies


def _validation_metrics(study, image_curve, pixel_curve):
    image_cut = select_image_threshold(image_curve, MAX_FALSE_POSITIVE_RATE)
    best_pixel = int(np.argmax(study.dice_sum))  # First maximum gives the highest threshold.
    pixel_cut = float(pixel_curve.thresholds[best_pixel])
    mean_dice = float(study.dice_sum[best_pixel] / study.positive_images) if study.positive_images else None
    return dict(image_threshold=image_cut, pixel_threshold=pixel_cut, image=image_summary(image_curve, image_cut),
                pixel=pixel_summary(pixel_curve, pixel_cut, mean_dice))


def _benchmark(model, train_dir, rows):
    images = [read_native_pair(train_dir, row)[0] for row in rows[:100]]

    def infer(rgb):
        return model.score_map(rgb).max()

    for i in range(10):
        infer(images[i % len(images)])
    timings = []
    for rgb in images:
        start = perf_counter_ns()
        infer(rgb)
        timings.append((perf_counter_ns() - start) / 1e6)
    return dict(samples=len(images), warmup=10, mean_ms=float(np.mean(timings)),
                median_ms=float(np.median(timings)), p95_ms=float(np.percentile(timings, 95)),
                includes='RGB to grayscale, morphology, fixed scaling and native max; images preloaded',
                opencv_threads=cv2.getNumThreads(), opencl=bool(cv2.ocl.useOpenCL()))


def _write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def run_baseline(root, manifest, output, kernel_sizes=DEFAULT_KERNELS, *, expected_sha256=FROZEN_MANIFEST_SHA256):
    rows = verify_data_integrity(root, manifest, expected_sha256=expected_sha256)
    train_dir = Path(root) / 'train'
    train = [row for row in rows if row['split'] == 'train']
    validation = [row for row in rows if row['split'] == 'validation']
    train_labels = [int(row['positive']) for row in train]
    validation_labels = [int(row['positive']) for row in validation]
    if set(train_labels) != {0, 1} or set(validation_labels) != {0, 1}:
        raise ValueError('Expected both classes in each frozen partition')

    baseline = MorphologicalBaseline(tuple(sorted(kernel_sizes)))
    configurations = [(size,) for size in baseline.sizes]
    if len(baseline.sizes) > 1:
        configurations.append(baseline.sizes)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    print(f'Studying {len(configurations)} kernel configurations on {len(train)} training images.', flush=True)
    training = scan_partition(train_dir, train, baseline, configurations)
    print(f'Evaluating kernels and thresholds on {len(validation)} validation images.', flush=True)
    studies = scan_partition(train_dir, validation, baseline, configurations)

    candidates, validation_curves = {}, {}
    for sizes in configurations:
        train_image, train_pixel = training[sizes].curves(train_labels)
        image_curve, pixel_curve = studies[sizes].curves(validation_labels)
        validation_curves[sizes] = (image_curve, pixel_curve)
        candidates[sizes] = dict(kernels=list(sizes), train_image_ap=train_image.average_precision,
                                 train_pixel_ap=train_pixel.average_precision,
                                 validation=_validation_metrics(studies[sizes], image_curve, pixel_curve))

    def selection_key(sizes):
        result = candidates[sizes]['validation']
        return result['image']['recall'], result['image']['average_precision'], result['pixel']['mean_positive_dice'], -len(sizes)

    selected = max(configurations, key=selection_key)
    chosen = candidates[selected]['validation']
    model = MorphologicalBaseline(selected)
    outcomes = ('TN', 'FP', 'FN', 'TP')
    predictions = []
    for row, label, score in zip(validation, validation_labels, studies[selected].scores):
        predicted = int(score >= chosen['image_threshold'])
        predictions.append(dict(image_id=row['image_id'], target=label, score=score, predicted=predicted,
                                outcome=outcomes[2 * label + predicted]))
    report = dict(experiment='E0', manifest_sha256=expected_sha256.lower(), train_images=len(train),
                  validation_images=len(validation), false_positive_budget=MAX_FALSE_POSITIVE_RATE,
                  selected_kernels=list(selected), validation=chosen, kernel_study=list(candidates.values()),
                  latency_cpu=_benchmark(model, train_dir, validation),
                  environment=dict(python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__,
                                   platform=platform.platform(), processor=platform.processor()))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    _write_csv(output / 'kernel_study.csv', (
        dict(kernels='+'.join(map(str, sizes)), train_image_ap=candidate['train_image_ap'],
             train_pixel_ap=candidate['train_pixel_ap'], validation_image_ap=result['image']['average_precision'],
             validation_image_recall=result['image']['recall'], validation_image_fpr=result['image']['false_positive_rate'],
             validation_pixel_ap=result['pixel']['average_precision'], validation_positive_dice=result['pixel']['mean_positive_dice'],
             image_threshold=result['image_threshold'], pixel_threshold=result['pixel_threshold'], selected=sizes == selected)
        for sizes, candidate in candidates.items() for result in [candidate['validation']]
    ))
    _write_csv(output / 'validation_predictions.csv', predictions)
    curves = dict(zip(('image', 'pixel'), validation_curves[selected]))
    _write_csv(output / 'precision_recall.csv', (
        dict(level=kind, threshold=float(limit), precision=float(precision), recall=float(recall))
        for kind, curve in curves.items()
        for limit, precision, recall in zip(curve.thresholds, curve.precision, curve.recall)
    ))
    from scripts.baseline_figures import plot_examples, plot_precision_recall

    plot_precision_recall(curves, chosen, output / 'precision_recall.png')
    by_id = {row['image_id']: row for row in validation}
    examples = {}
    for outcome in ('TP', 'FP', 'FN'):
        group = sorted((row for row in predictions if row['outcome'] == outcome), key=lambda row: -row['score'])
        examples[outcome] = [(row, *read_native_pair(train_dir, by_id[row['image_id']])) for row in group[:2]]
    plot_examples(examples, model, chosen['pixel_threshold'], output / 'validation_examples.png')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/raw/KolektorSDD2'))
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/data/split_manifest.csv'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/e0'))
    parser.add_argument('--kernels', type=int, nargs='+', default=DEFAULT_KERNELS)
    args = parser.parse_args()
    result = run_baseline(args.root, args.manifest, args.output, args.kernels)
    print(json.dumps({key: result[key] for key in ('selected_kernels', 'validation', 'latency_cpu')}, indent=2))


if __name__ == '__main__':
    main()
