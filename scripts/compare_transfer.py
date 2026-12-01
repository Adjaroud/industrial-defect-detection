"""Verify and compare E0–E4b at their recorded validation decision thresholds."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix

from defectvision.integrity import FROZEN_MANIFEST_SHA256, read_verified_manifest
from defectvision.metrics import binary_curve, select_image_threshold
from defectvision.training import write_csv, write_json


def _csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _verify_exports(directory, metrics, expected):
    predictions = _csv(directory / 'validation_predictions.csv')
    if [(row['image_id'], int(row['target'])) for row in predictions] != expected:
        raise ValueError(f'{directory}: validation IDs or targets differ from the frozen split')
    labels = [label for _, label in expected]
    scores = np.array([float(row['score']) for row in predictions])
    threshold = metrics['image_threshold']
    decisions = scores >= threshold
    image = metrics['image']
    if (threshold != select_image_threshold(binary_curve(scores, labels))
            or not np.array_equal(decisions, [int(row['predicted']) for row in predictions])
            or confusion_matrix(labels, decisions, labels=[0, 1]).tolist() != image['confusion_matrix']
            or not math.isclose(average_precision_score(labels, scores), image['average_precision'], abs_tol=1e-12)):
        raise ValueError(f'{directory}: image metrics disagree with the exported predictions')
    pixels = [row for row in _csv(directory / 'precision_recall.csv') if row['level'] == 'pixel']
    recall, precision = ([float(row[key]) for row in pixels] for key in ('recall', 'precision'))
    if not math.isclose(np.dot(np.diff(recall), precision[1:]), metrics['pixel']['average_precision'], abs_tol=1e-12):
        raise ValueError(f'{directory}: pixel AP disagrees with the exported precision–recall points')
    return predictions


def _check_transfer(runs, configs, histories):
    random, pretrained = (configs[name] for name in ('E4a', 'E4b'))
    common = lambda config: {key: val for key, val in config['training'].items() if key != 'encoder_initialization'}
    if common(random) != common(pretrained):
        raise ValueError('E4 training configurations disagree outside the encoder initialization')
    a, b = random['initialization'], pretrained['initialization']
    if (a['decoder_sha256'] != b['decoder_sha256'] or a['encoder_sha256'] == b['encoder_sha256']
            or a['imagenet'] is not None or not b['imagenet']['encoder_tensors_verified']):
        raise ValueError('E4 encoder or decoder initializations do not match the study design')
    orders = {name: [row['train_order_sha256'] for row in histories[name]] for name in ('E2', 'E4a', 'E4b')}
    if orders['E4a'] != orders['E4b'] or orders['E4a'] != orders['E2'] or len(orders['E4a']) != 15:
        raise ValueError('E4 order does not match the verified seed-42 order from E2')
    signatures, bn_updates = [], {}
    for name in ('E4a', 'E4b'):
        state = torch.load(runs[name] / 'last.pt', map_location='cpu', weights_only=True)
        best = max(histories[name], key=lambda row: float(row['validation_image_ap']))
        if state['epoch'] != 15 or state['best_epoch'] != int(best['epoch']):
            raise ValueError(f'{name}: invalid last checkpoint history')
        tensors = state['model']
        signatures.append([(key, tensor.shape, tensor.dtype) for key, tensor in tensors.items()])
        counts = {int(value.item()) for key, value in tensors.items() if key.endswith('num_batches_tracked')}
        expected = sum(int(row['train_batches']) for row in histories[name])
        if counts != {expected}:
            raise ValueError(f'{name}: unexpected number of BatchNorm train updates {counts}')
        bn_updates[name] = expected
    if signatures[0] != signatures[1]:
        raise ValueError('The E4 checkpoint architectures differ')
    return dict(architecture_signatures_equal=True, training_order_verified_against_e2=True,
                decoder_sha256=a['decoder_sha256'], encoder_sha256={name: configs[name]['initialization']['encoder_sha256']
                                                                   for name in ('E4a', 'E4b')},
                trained_batchnorm_updates=bn_updates, imagenet=b['imagenet'])


def _plot(histories, results, path):
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.7), layout='constrained')
    for name, color in zip(('E1', 'E4a', 'E4b'), ('#205aa0', '#a54823', '#087a6a')):
        history = histories[name]
        epochs = [int(row['epoch']) for row in history]
        ap = [float(row['validation_image_ap']) for row in history]
        axes[0].plot(epochs, ap, 'o-', color=color, markersize=4, label=name)
        best = int(np.argmax(ap))
        axes[0].scatter(epochs[best], ap[best], color=color, marker='*', s=140, zorder=3)
    axes[0].set(title='AP image par epoch', xlabel='Epoch', ylabel='Average Precision', xticks=range(1, 16), ylim=(0, 1))
    x = np.arange(len(results))
    axes[1].bar(x - .18, [row['image_ap'] for row in results], width=.36, color='#205aa0', label='Image')
    axes[1].bar(x + .18, [row['pixel_ap_exact'] for row in results], width=.36, color='#087a6a', label='Pixel exacte')
    axes[1].set(title='AP des checkpoints retenus', xticks=x, xticklabels=[row['experiment'] for row in results], ylim=(0, 1))
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.legend(loc='lower right' if ax is axes[0] else 'upper left')
    figure.suptitle('Effet du pré-entraînement ResNet18 · validation figée')
    figure.savefig(path, dpi=160)
    plt.close(figure)


def compare(e0, loss_runs, transfer_runs, manifest, output):
    rows = read_verified_manifest(manifest)
    validation = [row for row in rows if row['split'] == 'validation']
    expected = [(row['image_id'], int(row['positive'])) for row in validation]
    areas = {row['image_id']: float(row['defect_fraction']) for row in validation if row['positive'] == '1'}
    cuts = np.quantile([float(row['defect_fraction']) for row in rows
                        if row['split'] == 'train' and row['positive'] == '1'], [.25, .5, .75])
    runs = {'E0': e0, **{name: loss_runs / name.lower() for name in ('E1', 'E2', 'E3')},
            **{name: transfer_runs / name.lower() for name in ('E4a', 'E4b')}}
    configs = {name: _json(path / 'config.json') for name, path in runs.items() if name != 'E0'}
    histories = {name: _csv(path / 'history.csv') for name, path in runs.items() if name != 'E0'}
    controls = _check_transfer(runs, configs, histories)

    results, recalls = [], []
    for name, directory in runs.items():
        report = _json(directory / 'metrics.json')
        metrics = report['validation'] if name == 'E0' else report
        history = histories.get(name, [])
        if history:
            best = max(history, key=lambda row: float(row['validation_image_ap']))
            if (len(history) != 15 or not metrics['evaluation_amp'] or metrics['best_epoch'] != int(best['epoch'])
                    or not math.isclose(float(best['validation_image_ap']), metrics['image']['average_precision'], abs_tol=1e-12)):
                raise ValueError(f'{name}: invalid epoch budget, evaluation mode or AP selection')
        if name in ('E4a', 'E4b') and metrics['evaluation_dtype'] != f"torch.{configs[name]['training']['amp_dtype']}":
            raise ValueError(f'{name}: report and config have different AMP dtypes')
        predictions = _verify_exports(directory, metrics, expected)
        image, pixel = metrics['image'], metrics['pixel']
        tn, fp = image['confusion_matrix'][0]
        fn, tp = image['confusion_matrix'][1]
        results.append(dict(experiment=name, trainable_parameters=configs[name]['trainable_parameters'] if history else 0,
                            epochs=len(history), best_epoch=metrics.get('best_epoch'),
                            evaluation_dtype=metrics.get('evaluation_dtype', 'torch.float16') if history else 'CPU OpenCV',
                            image_ap=image['average_precision'],
                            image_recall=image['recall'], image_precision=image['precision'], image_fpr=image['false_positive_rate'],
                            image_f1=image['f1'], tn=tn, fp=fp, fn=fn, tp=tp, pixel_ap_exact=pixel['average_precision'],
                            pixel_precision=pixel['precision'], pixel_recall=pixel['recall'], pixel_dice=pixel['dice'],
                            pixel_iou=pixel['iou'], pixel_positive_dice=pixel['mean_positive_dice'],
                            image_threshold=metrics['image_threshold'], pixel_threshold=metrics['pixel_threshold'],
                            mean_epoch_seconds=mean(float(row['epoch_seconds']) for row in history) if history else None,
                            total_epoch_seconds=sum(float(row['epoch_seconds']) for row in history) if history else None,
                            peak_allocated_mib=metrics.get('peak_allocated_mib'), peak_reserved_mib=metrics.get('peak_reserved_mib'),
                            cpu_median_ms=report['latency_cpu']['median_ms'] if name == 'E0' else None))
        for i, group in enumerate(('Q1', 'Q2', 'Q3', 'Q4')):
            subset = [row for row in predictions if row['target'] == '1'
                      and np.searchsorted(cuts, areas[row['image_id']], side='left') == i]
            detected = sum(row['predicted'] == '1' for row in subset)
            recalls.append(dict(experiment=name, defect_size=group, positives=len(subset), detected=detected,
                                recall=detected / len(subset) if subset else None))

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'comparison.csv', results)
    write_csv(output / 'recall_by_size.csv', recalls)
    report = dict(manifest_sha256=FROZEN_MANIFEST_SHA256, validation_images=len(expected),
                  train_positive_area_quartiles=cuts.tolist(), controls=controls, results=results, recall_by_size=recalls)
    write_json(output / 'comparison.json', report)
    _plot(histories, results, output / 'transfer_comparison.png')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--e0', type=Path, default=Path('artifacts/e0'))
    parser.add_argument('--loss-runs', type=Path, default=Path('artifacts/loss_comparison'))
    parser.add_argument('--transfer-runs', type=Path, default=Path('artifacts/transfer_learning'))
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/data/split_manifest.csv'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/transfer_learning/analysis'))
    args = parser.parse_args()
    report = compare(args.e0, args.loss_runs, args.transfer_runs, args.manifest, args.output)
    print(json.dumps(report['results'], indent=2), flush=True)


if __name__ == '__main__':
    main()
