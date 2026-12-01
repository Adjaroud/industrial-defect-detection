"""Evaluate existing seed-42 models on the frozen validation with fixed thresholds."""

import argparse
from contextlib import ExitStack
import csv
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import torch

from defectvision.baseline import MorphologicalBaseline
from defectvision.evaluation import PixelEvaluation
from defectvision.integrity import FROZEN_MANIFEST_SHA256, manifest_pair_names, read_verified_manifest
from defectvision.metrics import image_metrics
from defectvision.models.resnet_unet import ResNetUNet
from defectvision.models.unet import UNet
from defectvision.robustness import EXACT_PIXEL_AP, NEUTRAL, NOISE_SEED, SEVERITIES, FixedPixelMetrics, native_scores, perturb
from defectvision.training import write_csv, write_json
from scripts.audit_dataset import inspect_pair
from scripts.benchmark_inference import pad_rgb
from scripts.robustness_errors import MODELS as ERROR_MODELS
from scripts.robustness_errors import describe_prediction, plot_error_boards, recurring_errors, summarize_errors
from scripts.run_baseline import read_native_pair

MODELS = ('E0', 'E1', 'E4a', 'E4b')
FAMILY_NAMES = dict(noise='Bruit · σ (8 bits)', blur='Flou · σ (px)',
                    brightness='Luminosité · facteur', contrast='Contraste · facteur')
COLORS = dict(E0='#737373', E1='#1859a6', E4a='#ca6325', E4b='#008371')


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _load_models(artifacts, device, *, paths=None):
    if paths is None:
        paths = dict(E0=artifacts / 'e0', E1=artifacts / 'loss_comparison/e1',
                     E4a=artifacts / 'transfer_learning/e4a', E4b=artifacts / 'transfer_learning/e4b')
    historical, sources, models = {}, {}, {}
    for name, path in paths.items():
        report = _read_json(path / 'metrics.json')
        sources[name] = dict(metrics=str(path / 'metrics.json'), metrics_sha256=_digest(path / 'metrics.json'))
        if name == 'E0':
            if report['manifest_sha256'] != FROZEN_MANIFEST_SHA256:
                raise ValueError('E0 report is from a different split')
            models[name] = MorphologicalBaseline(report['selected_kernels'])
            sources[name]['kernels'] = report['selected_kernels']
            historical[name] = report['validation']
            continue
        checkpoint = path / 'best.pt'
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        config = _read_json(path / 'config.json')['training']
        is_unet = 'base_channels' in config
        expected_mode = 'torch.float16' if is_unet else 'torch.bfloat16'
        if (report['experiment'] != name or config['seed'] != 42 or config['batch_size'] != 2 or not report['evaluation_amp']
                or report.get('evaluation_dtype', 'torch.float16') != expected_mode
                or config['manifest_sha256'] != FROZEN_MANIFEST_SHA256 or state['best_epoch'] != report['best_epoch']):
            raise ValueError(f'{name}: unexpected historical protocol')
        model = UNet(config['base_channels']) if is_unet else ResNetUNet()
        model.load_state_dict(state['model'])
        models[name] = model.eval().to(device, memory_format=torch.channels_last)
        sources[name].update(checkpoint=str(checkpoint), checkpoint_sha256=_digest(checkpoint),
                             best_epoch=report['best_epoch'], mode=expected_mode)
        historical[name] = report
        del state
    return models, historical, sources, paths


def _read_validation(train_dir, validation):
    images = {}
    for row in validation:
        image, mask = manifest_pair_names(row)
        verified = inspect_pair(train_dir / image, train_dir / mask)
        if any(verified[key] != row[key] for key in ('image_sha256', 'mask_sha256')):
            raise ValueError(f"Data differs from the frozen manifest for {row['image_id']}")
        images[row['image_id']] = read_native_pair(train_dir, row)
    return images


def _forward(model, inputs, shapes, amp_dtype):
    with torch.autocast('cuda', dtype=amp_dtype or torch.float16, enabled=amp_dtype is not None):
        logits = model(inputs)
    return native_scores(logits.float().sigmoid().cpu().numpy(), shapes)


def _conditions():
    yield 'clean', None
    for family, levels in SEVERITIES.items():
        for level in levels:
            yield family, level


def _check_clean(name, path, reference, row, predictions):
    with (path / 'validation_predictions.csv').open(newline='', encoding='utf-8') as stream:
        historical = {item['image_id']: item for item in csv.DictReader(stream)}
    if set(historical) != {item['image_id'] for item in predictions}:
        raise ValueError(f'{name}: historical clean prediction IDs differ')
    score_deltas = []
    for item in predictions:
        old = historical[item['image_id']]
        if int(old['target']) != item['target'] or int(old['predicted']) != item['predicted']:
            raise ValueError(f'{name}: historical clean decision differs for {item["image_id"]}')
        score_deltas.append(abs(float(old['score']) - item['score']))
    for actual, expected in ((row['image_ap'], reference['image']['average_precision']),
                             (row['pixel_ap_exact'], reference['pixel']['average_precision']),
                             (row['dice'], reference['pixel']['dice']),
                             (row['positive_dice'], reference['pixel']['mean_positive_dice'])):
        if not np.isclose(actual, expected, rtol=0, atol=1e-10):
            raise ValueError(f'{name}: clean metric {actual} differs from historical {expected}')
    return dict(decisions_equal=len(predictions), scores_equal=score_deltas.count(0.0),
                max_absolute_score_difference=max(score_deltas))


def _plot_robustness(output, metrics, *, colors=COLORS):
    plots = (('image_ap', 'AP image'), ('image_recall', 'Rappel image'), ('image_fpr', 'FPR image'),
             ('dice', 'Dice global'), ('positive_dice', 'Dice positif moyen'))
    clean = {row['model']: row for row in metrics if row['family'] == 'clean'}
    figure, axes = plt.subplots(len(plots), 4, figsize=(13.5, 12), layout='constrained', sharey='row')
    for row_axes, (metric, label) in zip(axes, plots):
        for ax, family in zip(row_axes, SEVERITIES):
            levels = sorted((*SEVERITIES[family], NEUTRAL[family]))
            for model, color in colors.items():
                measured = {r['level']: r[metric] for r in metrics if r['family'] == family and r['model'] == model}
                measured[NEUTRAL[family]] = clean[model][metric]
                ax.plot(levels, [measured[level] for level in levels], 'o-', ms=3,
                        color=color, label=model)
            ax.axvline(NEUTRAL[family], color='#404040', lw=.8, ls=':')
            if metric == 'image_fpr':
                ax.axhline(.05, color='#7a7a7a', lw=.8, ls='--')
            ax.set(ylim=(-.025, 1.025), xticks=levels, xticklabels=[str(n) for n in levels])
            ax.grid(axis='y', alpha=.2)
        row_axes[0].set_ylabel(label)
    for ax, family in zip(axes[0], SEVERITIES):
        ax.set_title(FAMILY_NAMES[family])
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncols=4, frameon=False)
    figure.savefig(output / 'robustness_curves.png', dpi=155)
    plt.close(figure)


def _decision(score, threshold, target):
    predicted = int(score >= threshold)
    return predicted, ('TP' if predicted else 'FN') if target else ('FP' if predicted else 'TN')


def _condition_predictions(variants, models, historical, images, validation, family, level, output, device,
                           details=None, packed_masks=None, precision_rows=None, *, noise_seed=NOISE_SEED):
    exact = family == 'clean' or EXACT_PIXEL_AP.get(family) == level
    scores = {name: [] for name in models}
    fixed = {name: FixedPixelMetrics(historical[name]['pixel_threshold']) for name in models}
    with ExitStack() as stack:
        pixels = {name: stack.enter_context(PixelEvaluation(output)) for name in models} if exact else {}
        for start in range(0, len(validation), 2):
            rows = validation[start:start + 2]
            pairs = [images[row['image_id']] for row in rows]
            changed = [perturb(rgb, family, level, row['image_id'], seed=noise_seed) for row, (rgb, _) in zip(rows, pairs)]
            shapes = [target.shape for _, target in pairs]
            inputs = torch.cat([pad_rgb(rgb)[0] for rgb in changed]).to(device, memory_format=torch.channels_last)
            for name, model in models.items():
                dtype = variants[name]
                maps = [model.score_map(rgb) for rgb in changed] if name == 'E0' else _forward(model, inputs, shapes, dtype)
                compare = details is not None and family == 'clean' and name in ERROR_MODELS
                if compare:
                    fp32_maps = _forward(model, inputs, shapes, None)
                for i, (row, (rgb, target), score_map) in enumerate(zip(rows, pairs, maps)):
                    image_id, label = row['image_id'], int(row['positive'])
                    score = float(score_map.max())
                    threshold = historical[name]['image_threshold']
                    predicted, outcome = _decision(score, threshold, label)
                    prediction = dict(model=name, family=family, level=level, image_id=image_id, target=label,
                                      score=score, predicted=predicted, outcome=outcome)
                    scores[name].append(prediction)
                    mask, counts = fixed[name].add(score_map, target)
                    if exact:
                        pixels[name].add(score_map[None], target[None], np.ones_like(target[None]))
                    if compare:
                        details.append(dict(**prediction, **describe_prediction(rgb, target, score_map, mask, counts)))
                        packed_masks[image_id, name] = np.packbits(mask)
                        fp32 = float(fp32_maps[i].max())
                        fp32_pred, fp32_outcome = _decision(fp32, threshold, label)
                        precision_rows.append(dict(model=name, image_id=image_id, target=label, image_threshold=threshold,
                                                   amp_score=score, fp32_score=fp32, amp_predicted=predicted,
                                                   fp32_predicted=fp32_pred, amp_outcome=outcome,
                                                   fp32_outcome=fp32_outcome))
        segmentations = {name: dict(**fixed[name].summarize(),
                                    average_precision=pixels[name].average_precision() if exact else None)
                         for name in models}
    return scores, segmentations


def _describe_condition(common, predictions, pixel, thresholds, groups):
    image_cut, pixel_cut = (thresholds[f'{key}_threshold'] for key in ('image', 'pixel'))
    image = image_metrics([r['score'] for r in predictions], [r['target'] for r in predictions], image_cut)
    (tn, fp), (fn, tp) = image['confusion_matrix']
    row = dict(**common, image_threshold=image_cut, pixel_threshold=pixel_cut, image_ap=image['average_precision'],
               image_recall=image['recall'], image_fpr=image['false_positive_rate'], image_precision=image['precision'],
               tn=tn, fp=fp, fn=fn, tp=tp, dice=pixel['dice'], positive_dice=pixel['mean_positive_dice'],
               iou=pixel['iou'], pixel_ap_exact=pixel['average_precision'],
               median_positive_score=float(np.median([r['score'] for r in predictions if r['target']])),
               median_negative_score=float(np.median([r['score'] for r in predictions if not r['target']])))
    sizes = []
    for quartile in range(1, 5):
        group = [r for r in predictions if groups.get(r['image_id']) == quartile]
        detected = sum(r['predicted'] for r in group)
        sizes.append(dict(**common, group=f'Q{quartile}', positives=len(group), detected=detected,
                          recall=detected / len(group)))
    return row, sizes


def _summarize_precision(rows, historical):
    result = []
    for name in ERROR_MODELS:
        subset = [row for row in rows if row['model'] == name]
        labels = [row['target'] for row in subset]
        threshold = historical[name]['image_threshold']
        amp = image_metrics([row['amp_score'] for row in subset], labels, threshold)
        fp32 = image_metrics([row['fp32_score'] for row in subset], labels, threshold)
        differences = [row for row in subset if row['amp_predicted'] != row['fp32_predicted']]
        result.append(dict(model=name, amp_mode='FP16' if name == 'E1' else 'BF16', image_threshold=threshold,
                           amp_image_ap=amp['average_precision'], fp32_image_ap=fp32['average_precision'],
                           fp32_minus_amp_ap=fp32['average_precision'] - amp['average_precision'],
                           different_decisions=len(differences),
                           amp_to_fp32_negative=sum(row['amp_predicted'] == 1 for row in differences),
                           amp_to_fp32_positive=sum(row['amp_predicted'] == 0 for row in differences),
                           changed_ids=[row['image_id'] for row in differences],
                           amp_confusion=amp['confusion_matrix'], fp32_confusion=fp32['confusion_matrix']))
    return result


@torch.inference_mode()
def evaluate(root, manifest, artifacts, output):
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('The robustness evaluation uses the historical CUDA FP16/BF16 modes')
    started = perf_counter()
    device = torch.device('cuda')
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = read_verified_manifest(manifest)
    validation = [row for row in rows if row['split'] == 'validation']
    cuts = np.quantile([float(row['defect_fraction']) for row in rows
                        if row['split'] == 'train' and row['positive'] == '1'], [.25, .5, .75])
    groups = {row['image_id']: 1 + np.searchsorted(cuts, float(row['defect_fraction']), side='left')
              for row in validation if row['positive'] == '1'}
    images = _read_validation(root / 'train', validation)
    models, historical, sources, paths = _load_models(artifacts, device)
    expected = [(row['image_id'], int(row['positive'])) for row in validation]
    recurring = recurring_errors(paths, artifacts / 'reproducibility_study', expected)
    variants = dict(E0=None, E1=torch.float16, E4a=torch.bfloat16, E4b=torch.bfloat16)
    output.mkdir(parents=True, exist_ok=False)

    metrics, per_image, by_size, details, precision_rows = [], [], [], [], []
    packed_masks, clean_checks, clean_lookup, elapsed_by_condition = {}, {}, {}, []
    for family, level in _conditions():
        tick = perf_counter()
        scores, segmentations = _condition_predictions(variants, models, historical, images, validation, family, level,
                                                       output, device, details, packed_masks, precision_rows)
        for name, predictions in scores.items():
            common = dict(model=name, family=family, level=level)
            row, sizes = _describe_condition(common, predictions, segmentations[name], historical[name], groups)
            by_size.extend(sizes)
            if family == 'clean':
                clean_checks[name] = _check_clean(name, paths[name], historical[name], row, predictions)
                clean_lookup[name] = row
            clean = clean_lookup[name]
            for key in ('image_ap', 'image_recall', 'image_fpr', 'dice', 'positive_dice', 'pixel_ap_exact',
                        'median_positive_score', 'median_negative_score'):
                row[f'delta_{key}'] = row[key] - clean[key] if row[key] is not None else None
            metrics.append(row)
            per_image.extend(predictions)
        seconds = perf_counter() - tick
        elapsed_by_condition.append(dict(family=family, level=level, seconds=seconds))
        print(f'{family} {level}: {seconds:.1f} s', flush=True)

    precision = _summarize_precision(precision_rows, historical)
    errors = summarize_errors(details, recurring)
    for filename, records in (('metrics.csv', metrics), ('recall_by_size.csv', by_size), ('image_predictions.csv', per_image),
                              ('clean_error_descriptors.csv', details), ('error_recurrence.csv', recurring),
                              ('precision_comparison.csv', precision), ('precision_predictions.csv', precision_rows)):
        write_csv(output / filename, records)
    write_json(output / 'error_summary.json', errors)
    write_json(output / 'precision_comparison.json', precision)
    for name, source in sources.items():
        for kind in ('metrics', 'checkpoint'):
            if kind in source and _digest(Path(source[kind])) != source[f'{kind}_sha256']:
                raise ValueError(f'{name}: historical file changed during evaluation')
    read_verified_manifest(manifest)
    report = dict(manifest_sha256=FROZEN_MANIFEST_SHA256, validation_images=len(validation), batch_size=2,
                  torch=str(torch.__version__), opencv=cv2.__version__, numpy=np.__version__,
                  gpu=torch.cuda.get_device_name(device), tf32=False, sources=sources,
                  clean_reproduction=clean_checks, train_positive_area_quartiles=cuts.tolist(), noise_seed=NOISE_SEED,
                  severities=SEVERITIES, exact_pixel_ap=EXACT_PIXEL_AP, elapsed_by_condition=elapsed_by_condition,
                  total_elapsed_seconds=perf_counter() - started, metrics=metrics, recall_by_size=by_size)
    write_json(output / 'robustness.json', report)
    _plot_robustness(output, metrics)
    plot_error_boards(output, images, details, packed_masks, errors, recurring)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/raw/KolektorSDD2'))
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/data/split_manifest.csv'))
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/robustness_study/evaluation'))
    args = parser.parse_args()
    evaluate(args.root, args.manifest, args.artifacts, args.output)


if __name__ == '__main__':
    main()
