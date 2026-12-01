"""Verify the E5 training controls and compare paired fixed-threshold robustness."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from defectvision.augmentation import PhotometricAugmentation
from defectvision.integrity import FROZEN_MANIFEST_SHA256, read_verified_manifest
from defectvision.robustness import EXACT_PIXEL_AP, NOISE_SEED, SEVERITIES
from defectvision.training import write_csv, write_json
from scripts.evaluate_robustness import (
    _check_clean, _condition_predictions, _conditions, _describe_condition, _digest, _load_models,
    _plot_robustness, _read_json, _read_validation,
)

PAIRS = (('E1', 'E5a'), ('E4b', 'E5b'))
COLORS = {'E1': '#1859a6', 'E5a': '#28a3bb', 'E4b': '#bd5722', 'E5b': '#008371'}
FPR_BUDGET = .05
OTHER_NOISE_SEED = 2026
METRICS = ('image_ap', 'pixel_ap_exact', 'image_recall', 'image_fpr', 'dice', 'positive_dice', 'recall_q1')


def _read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def verify_training(paths, train_ids, original_e1):
    config = {name: _read_json(path / 'config.json') for name, path in paths.items()}
    histories = {name: _read_csv(path / 'history.csv') for name, path in paths.items()}
    if any([int(r['epoch']) for r in history] != list(range(1, 16)) for history in histories.values()):
        raise ValueError('Each run must have 15 ordered epochs')
    controls = {}
    for (reference, augmented), initialization in zip(PAIRS, ('seeded_model_sha256', 'initialization')):
        before, after = config[reference], config[augmented]
        if (after['experiment'] != augmented or after['resumed_from'] is not None
                or after['training'] != dict(before['training'], augmentations=PhotometricAugmentation().config())
                or before[initialization] != after[initialization]):
            raise ValueError(f'{augmented}: initialization or controlled training configuration differs')
        controls[augmented] = dict(reference=reference, initialization=after[initialization],
                                   augmentations=after['training']['augmentations'],
                                   epoch_seconds=sum(float(r['epoch_seconds']) for r in histories[augmented]),
                                   peak_allocated_mib=max(float(r['peak_allocated_mib']) for r in histories[augmented]))

    original = torch.load(original_e1, map_location='cpu', weights_only=True)
    if original['epoch'] != 5:
        raise ValueError('E1 original checkpoint must terminate at epoch 5')
    historical_e1_state = original['rng']['loaders']['train']
    del original
    replay = DataLoader(train_ids, batch_size=2, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(42))
    orders = []
    historical_orders_on_disk = dict(E1=0, E4b=0)
    for epoch in range(1, 16):
        order = sha256('\n'.join(image_id for batch in replay for image_id in batch).encode('utf-8')).hexdigest()
        if epoch == 5 and not torch.equal(replay.generator.get_state(), historical_e1_state):
            raise ValueError('E1 epoch-5 sampler state disagrees with the shuffle replay')
        for name, history in histories.items():
            saved = history[epoch - 1].get('train_order_sha256')
            if name == 'E1' and epoch <= 5 and not saved:
                continue
            if saved != order:
                raise ValueError(f'{name}: train order mismatch at epoch {epoch}')
            if name in historical_orders_on_disk:
                historical_orders_on_disk[name] += 1
        orders.append(dict(epoch=epoch, train_order_sha256=order))
    return dict(models=controls, order=orders, historical_orders_on_disk=historical_orders_on_disk,
                original_e1_epoch5_sampler_matches=True)


def summarize_regimes(metrics):
    """Keep distinct denominators for the full sweep and the second noise seed."""
    summaries = []
    for model in COLORS:
        model_rows = [r for r in metrics if r['model'] == model]
        clean = next(r for r in model_rows if r['family'] == 'clean')
        regimes = dict(primary_perturbed=[r for r in model_rows if r['family'] != 'clean'
                                         and r['noise_seed'] != OTHER_NOISE_SEED],
                       alternate_noise=[r for r in model_rows if r['noise_seed'] == OTHER_NOISE_SEED])
        for scope, selected in regimes.items():
            statistics = []
            for name in METRICS:
                measured = [r for r in selected if r[name] is not None]
                rank = max if name == 'image_fpr' else min
                worst = rank(measured, key=lambda r: r[name])
                statistics.append(dict(metric=name, count=len(measured),
                                       mean=float(np.mean([r[name] for r in measured])),
                                       worst=worst[name], worst_family=worst['family'], worst_level=worst['level']))
            within = sum(r['image_fpr'] <= FPR_BUDGET for r in selected)
            summaries.append(dict(model=model, scope=scope, conditions=len(selected), within_fpr_budget=within,
                                  clean_within_fpr_budget=clean['image_fpr'] <= FPR_BUDGET,
                                  within_fpr_budget_including_clean=within + int(clean['image_fpr'] <= FPR_BUDGET)
                                  if scope == 'primary_perturbed' else None, statistics=statistics))
    return summaries


def paired_results(metrics):
    index = {(r['model'], r['family'], r['level'], r['noise_seed']): r for r in metrics}
    pairs = []
    for baseline, augmented in PAIRS:
        for row in (r for r in metrics if r['model'] == augmented):
            old = index[baseline, row['family'], row['level'], row['noise_seed']]
            pairs.append(dict(baseline=baseline, augmented=augmented, family=row['family'], level=row['level'],
                              noise_seed=row['noise_seed'], baseline_within_fpr_budget=old['image_fpr'] <= FPR_BUDGET,
                              augmented_within_fpr_budget=row['image_fpr'] <= FPR_BUDGET,
                              **{f'delta_{metric}': row[metric] - old[metric] if row[metric] is not None else None
                                 for metric in METRICS}))
    return pairs


def _plot_noise(output, metrics):
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout='constrained')
    for ax, (metric, label) in zip(axes, (('image_ap', 'AP image'), ('image_recall', 'Rappel'), ('image_fpr', 'FPR'))):
        for model, color in COLORS.items():
            for seed, line in ((NOISE_SEED, '-'), (OTHER_NOISE_SEED, '--')):
                rows = [r for r in metrics if r['model'] == model and r['noise_seed'] == seed]
                ax.plot([r['level'] for r in rows], [r[metric] for r in rows], marker='o', ls=line, ms=3, color=color,
                        label=f'{model} · {seed}')
        if metric == 'image_fpr':
            ax.axhline(.05, color='#7a7a7a', lw=.8, ls=':')
        ax.set(xlabel='Bruit gaussien · σ (8 bits)', ylabel=label, ylim=(-.025, 1.025), xticks=SEVERITIES['noise'])
        ax.grid(axis='y', alpha=.2)
    figure.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncols=4, frameon=False, fontsize=8)
    figure.savefig(output / 'noise_seed_comparison.png', dpi=160)
    plt.close(figure)


@torch.inference_mode()
def evaluate(root, manifest, artifacts, runs, output):
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('E5 evaluation uses historical CUDA FP16/BF16')
    started = perf_counter()
    device = torch.device('cuda')
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    rows = read_verified_manifest(manifest)
    train = [row for row in rows if row['split'] == 'train']
    validation = [row for row in rows if row['split'] == 'validation']
    cuts = np.quantile([float(r['defect_fraction']) for r in train if r['positive'] == '1'], [.25, .5, .75])
    groups = {r['image_id']: 1 + np.searchsorted(cuts, float(r['defect_fraction']), side='left')
              for r in validation if r['positive'] == '1'}
    paths = dict(E1=artifacts / 'loss_comparison/e1', E5a=runs / 'e5a',
                 E4b=artifacts / 'transfer_learning/e4b', E5b=runs / 'e5b')
    training = verify_training(paths, [r['image_id'] for r in train], artifacts / 'e1_run_01/last.pt')
    models, historical, sources, _ = _load_models(artifacts, device, paths=paths)
    variants = dict(E1=torch.float16, E5a=torch.float16, E4b=torch.bfloat16, E5b=torch.bfloat16)
    previous_path = artifacts / 'robustness_study/evaluation/robustness.json'
    previous_digest = _digest(previous_path)
    previous = _read_json(previous_path)
    if (previous['manifest_sha256'] != FROZEN_MANIFEST_SHA256 or previous['noise_seed'] != NOISE_SEED
            or previous['severities'] != {name: list(levels) for name, levels in SEVERITIES.items()}):
        raise ValueError('Reference robustness protocol differs')
    prior = {(r['model'], r['family'], r['level']): r for r in previous['metrics']}
    images = _read_validation(root / 'train', validation)
    output.mkdir(parents=True, exist_ok=False)

    conditions = [(family, level, NOISE_SEED if family == 'noise' else None) for family, level in _conditions()]
    conditions.extend(('noise', level, OTHER_NOISE_SEED) for level in SEVERITIES['noise'])
    metrics, per_image, by_size, timings, checks = [], [], [], [], {}
    historical_rows_verified = 0
    for family, level, seed in conditions:
        tick = perf_counter()
        scores, segmentations = _condition_predictions(variants, models, historical, images, validation,
                                                       family, level, output, device, noise_seed=seed or NOISE_SEED)
        for model, predictions in scores.items():
            common = dict(model=model, family=family, level=level, noise_seed=seed)
            result, sizes = _describe_condition(common, predictions, segmentations[model], historical[model], groups)
            result['recall_q1'] = sizes[0]['recall']
            result['within_fpr_budget'] = result['image_fpr'] <= FPR_BUDGET
            if family == 'clean':
                checks[model] = _check_clean(model, paths[model], historical[model], result, predictions)
            if model in ('E1', 'E4b') and seed != OTHER_NOISE_SEED:
                old = prior[model, family, level]
                for key in ('tn', 'fp', 'fn', 'tp', *METRICS[:-1]):
                    value, expected = result[key], old[key]
                    if value != expected and (value is None or expected is None
                                              or not np.isclose(value, expected, rtol=0, atol=1e-10)):
                        raise ValueError(f'{model}, {family} {level}: historical robustness differs for {key}')
                historical_rows_verified += 1
            metrics.append(result)
            by_size.extend(sizes)
            per_image.extend(dict(**r, noise_seed=seed) for r in predictions)
        elapsed = perf_counter() - tick
        timings.append(dict(family=family, level=level, noise_seed=seed, seconds=elapsed))
        print(f'{family} {level} seed={seed}: {elapsed:.1f} s', flush=True)

    summaries = summarize_regimes(metrics)
    paired = paired_results(metrics)
    flat = [dict(model=r['model'], scope=r['scope'], conditions=r['conditions'], within_fpr_budget=r['within_fpr_budget'],
                 clean_within_fpr_budget=r['clean_within_fpr_budget'],
                 within_fpr_budget_including_clean=r['within_fpr_budget_including_clean'], **s)
            for r in summaries for s in r['statistics']]
    for name, records in (('metrics', metrics), ('recall_by_size', by_size), ('image_predictions', per_image),
                          ('summary', flat), ('paired_differences', paired), ('train_orders', training['order'])):
        write_csv(output / f'{name}.csv', records)
    if _digest(previous_path) != previous_digest or any(
        _digest(Path(source[kind])) != source[f'{kind}_sha256']
        for source in sources.values() for kind in ('metrics', 'checkpoint')
    ):
        raise ValueError('A source artifact changed during evaluation')
    read_verified_manifest(manifest)
    report = dict(manifest_sha256=FROZEN_MANIFEST_SHA256, validation_images=len(validation), batch_size=2,
                  torch=str(torch.__version__), opencv=cv2.__version__, numpy=np.__version__,
                  gpu=torch.cuda.get_device_name(device), tf32=False, sources=sources,
                  clean_reproduction=checks, historical_robustness_rows_verified=historical_rows_verified,
                  historical_robustness_sha256=previous_digest, train_positive_area_quartiles=cuts.tolist(),
                  training_controls=training, exact_pixel_ap=EXACT_PIXEL_AP, noise_seeds=[NOISE_SEED, OTHER_NOISE_SEED],
                  fpr_budget=FPR_BUDGET, elapsed_by_condition=timings, elapsed_seconds=perf_counter() - started,
                  metrics=metrics, summary=summaries, paired_differences=paired, recall_by_size=by_size)
    write_json(output / 'augmentation.json', report)
    _plot_robustness(output, [r for r in metrics if r['noise_seed'] != OTHER_NOISE_SEED], colors=COLORS)
    _plot_noise(output, metrics)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/raw/KolektorSDD2'))
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/data/split_manifest.csv'))
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts'))
    parser.add_argument('--runs', type=Path, default=Path('artifacts/augmentation_study'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/augmentation_study/evaluation'))
    args = parser.parse_args()
    evaluate(args.root, args.manifest, args.artifacts, args.runs, args.output)


if __name__ == '__main__':
    main()
