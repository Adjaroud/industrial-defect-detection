"""Summarize paired E1/E4 runs over three seeds on the frozen validation split."""

import argparse
import math
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from defectvision.integrity import FROZEN_MANIFEST_SHA256, read_verified_manifest
from defectvision.training import write_csv, write_json
from scripts.compare_transfer import _csv, _json, _verify_exports

MODELS = ('E1', 'E4a', 'E4b')
SEEDS = (42, 123, 2026)
QUARTILES = ('Q1', 'Q2', 'Q3', 'Q4')
METRICS = ('image_ap', 'pixel_ap_exact', 'image_recall', 'image_fpr', 'image_precision',
           'pixel_dice', 'positive_dice', *(f'recall_{group.lower()}' for group in QUARTILES))


def sample_summary(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Sample deviation requires at least two finite observations')
    return dict(mean=float(values.mean()), std=float(values.std(ddof=1)), n=len(values))


def _check_orders(ids, histories, original_e1):
    for seed in SEEDS:
        loader = DataLoader(ids, batch_size=2, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
        for epoch in range(1, 16):
            sequence = [image_id for batch in loader for image_id in batch]
            expected = sha256('\n'.join(sequence).encode('utf-8')).hexdigest()
            if seed == 42 and epoch == 5:
                original = torch.load(original_e1 / 'last.pt', weights_only=True, map_location='cpu')
                if original['epoch'] != 5 or not torch.equal(original['rng']['loaders']['train'], loader.generator.get_state()):
                    raise ValueError('The historical E1 sampler state does not match the seed-42 replay')
            for model in MODELS:
                row = histories[model, seed][epoch - 1]
                if int(row['epoch']) != epoch:
                    raise ValueError(f'{model}, seed {seed}: unexpected epoch order')
                if (model, seed) == ('E1', 42) and epoch <= 5:
                    continue
                if row['train_order_sha256'] != expected:
                    raise ValueError(f'{model}, seed {seed}, epoch {epoch}: sampler order differs')


def _plots(per_seed, summary, output):
    colors = ('#205aa0', '#a54823', '#087a6a')
    figure, axes = plt.subplots(2, 2, figsize=(10, 7.7), layout='constrained')
    views = (('image_ap', 'AP image'), ('pixel_ap_exact', 'AP pixel exacte'),
             ('image_recall', 'Rappel image'), ('image_fpr', 'Taux de fausses alertes'))
    lookup = {(row['experiment'], row['seed']): row for row in per_seed}
    stats = {(row['experiment'], row['metric']): row for row in summary}
    for ax, (metric, label) in zip(axes.flat, views):
        for j, (seed, color) in enumerate(zip(SEEDS, colors)):
            ax.scatter(np.arange(len(MODELS)) + (j - 1) * .10, [lookup[model, seed][metric] for model in MODELS],
                       color=color, label=f'Seed {seed}', zorder=3)
        ax.errorbar(np.arange(len(MODELS)), [stats[model, metric]['mean'] for model in MODELS],
                    yerr=[stats[model, metric]['std'] for model in MODELS], fmt='_', color='#272c36',
                    markersize=16, capsize=4, label='Moyenne ± écart-type')
        ax.set(title=label, xticks=range(len(MODELS)), xticklabels=MODELS, xlim=(-.28, 2.28))
        ax.grid(axis='y', alpha=.2)
        if metric == 'image_fpr':
            ax.axhline(.05, linestyle='--', color='#646d79', label='Budget 5 %')
            ax.set(ylim=(0, .055))
            ax.legend(loc='lower left', fontsize=9)
    axes[0, 0].legend(loc='lower left', fontsize=9)
    figure.suptitle('Robustesse sur trois seeds · validation figée')
    figure.savefig(output / 'seed_comparison.png', dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(8.8, 4), layout='constrained')
    for ax, (metric, label) in zip(axes, views[:2]):
        for seed, color in zip(SEEDS, colors):
            ax.plot([0, 1], [lookup[model, seed][metric] for model in ('E4a', 'E4b')], 'o-',
                    color=color, label=f'Seed {seed}')
        ax.set(title=label, xticks=[0, 1], xticklabels=['E4a · Aléatoire', 'E4b · ImageNet'], xlim=(-.12, 1.12))
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(loc='best')
    figure.suptitle('Effet apparié du pré-entraînement')
    figure.savefig(output / 'paired_ap.png', dpi=160)
    plt.close(figure)


def analyze(root, e1_42, transfer_42, manifest, output, original_e1):
    rows = read_verified_manifest(manifest)
    training = [row for row in rows if row['split'] == 'train']
    validation = [row for row in rows if row['split'] == 'validation']
    expected = [(row['image_id'], int(row['positive'])) for row in validation]
    areas = {row['image_id']: float(row['defect_fraction']) for row in validation if row['positive'] == '1'}
    cuts = np.quantile([float(row['defect_fraction']) for row in training if row['positive'] == '1'], [.25, .5, .75])
    groups = {image_id: QUARTILES[np.searchsorted(cuts, area, side='left')] for image_id, area in areas.items()}
    paths = {('E1', 42): e1_42, ('E4a', 42): transfer_42 / 'e4a', ('E4b', 42): transfer_42 / 'e4b'}
    paths.update({(model, seed): root / f'seed_{seed}' / model.lower() for model in MODELS for seed in SEEDS[1:]})
    configs = {key: _json(path / 'config.json') for key, path in paths.items()}
    histories = {key: _csv(path / 'history.csv') for key, path in paths.items()}

    individual, by_size = [], []
    for model in MODELS:
        reference = configs[model, 42]['training']
        for seed in SEEDS:
            path, config, history = paths[model, seed], configs[model, seed], histories[model, seed]
            if (config['training'] != dict(reference, seed=seed) or config['epochs'] != 15 or len(history) != 15
                    or (seed != 42 and config['resumed_from'] is not None)):
                raise ValueError(f'{model}, seed {seed}: training protocol differs from its reference')
            report = _json(path / 'metrics.json')
            precision = 'torch.float16' if model == 'E1' else 'torch.bfloat16'
            best = max(history, key=lambda row: float(row['validation_image_ap']))
            if (not report['evaluation_amp'] or report.get('evaluation_dtype', 'torch.float16') != precision
                    or report['best_epoch'] != int(best['epoch'])
                    or not math.isclose(report['image']['average_precision'], float(best['validation_image_ap']), abs_tol=1e-12)):
                raise ValueError(f'{model}, seed {seed}: evaluation precision or checkpoint selection differs')
            predictions = _verify_exports(path, report, expected)
            image, pixel = report['image'], report['pixel']
            tn, fp = image['confusion_matrix'][0]
            fn, tp = image['confusion_matrix'][1]
            item = dict(experiment=model, seed=seed, best_epoch=report['best_epoch'], image_ap=image['average_precision'],
                        pixel_ap_exact=pixel['average_precision'], image_recall=image['recall'], image_fpr=image['false_positive_rate'],
                        image_precision=image['precision'], pixel_dice=pixel['dice'], positive_dice=pixel['mean_positive_dice'],
                        tn=tn, fp=fp, fn=fn, tp=tp, image_threshold=report['image_threshold'], pixel_threshold=report['pixel_threshold'],
                        epoch_seconds=sum(float(row['epoch_seconds']) for row in history), peak_allocated_mib=report['peak_allocated_mib'])
            for group in QUARTILES:
                subset = [row for row in predictions if groups.get(row['image_id']) == group]
                detected = sum(row['predicted'] == '1' for row in subset)
                recall = detected / len(subset)
                item[f'recall_{group.lower()}'] = recall
                by_size.append(dict(experiment=model, seed=seed, group=group, positives=len(subset), detected=detected, recall=recall))
            individual.append(item)

    decoder_hashes = {}
    for seed in SEEDS:
        random, pretrained = (configs[model, seed]['initialization'] for model in ('E4a', 'E4b'))
        if (random['decoder_sha256'] != pretrained['decoder_sha256'] or random['encoder_sha256'] == pretrained['encoder_sha256']
                or not pretrained['imagenet']['encoder_tensors_verified']):
            raise ValueError(f'Seed {seed}: E4 initialization mismatch')
        decoder_hashes[str(seed)] = random['decoder_sha256']
    if len(set(decoder_hashes.values())) != len(SEEDS):
        raise ValueError('Initial decoder weights did not vary across seeds')
    _check_orders([row['image_id'] for row in training], histories, original_e1)

    lookup = {(row['experiment'], row['seed']): row for row in individual}
    summary = [dict(experiment=model, metric=metric, **sample_summary([lookup[model, seed][metric] for seed in SEEDS]))
               for model in MODELS for metric in METRICS]
    paired = [dict(seed=seed, **{metric: lookup['E4b', seed][metric] - lookup['E4a', seed][metric] for metric in METRICS})
              for seed in SEEDS]
    paired_summary = [dict(metric=metric, **sample_summary([row[metric] for row in paired])) for metric in METRICS]

    output.mkdir(parents=True, exist_ok=False)
    for filename, records in (('per_seed.csv', individual), ('summary.csv', summary), ('recall_by_size.csv', by_size),
                              ('paired_differences.csv', paired), ('paired_summary.csv', paired_summary)):
        write_csv(output / filename, records)
    report = dict(seeds=list(SEEDS), ddof=1, manifest_sha256=FROZEN_MANIFEST_SHA256, validation_images=len(expected),
                  paired_difference='E4b minus E4a', order_replay_verified=True, decoder_sha256=decoder_hashes,
                  train_positive_area_quartiles=cuts.tolist(), individual=individual, summary=summary,
                  recall_by_size=by_size, paired_differences=paired, paired_summary=paired_summary)
    write_json(output / 'study.json', report)
    _plots(individual, summary, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('artifacts/reproducibility_study'))
    parser.add_argument('--e1-42', type=Path, default=Path('artifacts/loss_comparison/e1'))
    parser.add_argument('--transfer-42', type=Path, default=Path('artifacts/transfer_learning'))
    parser.add_argument('--original-e1', type=Path, default=Path('artifacts/e1_run_01'))
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/data/split_manifest.csv'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/reproducibility_study/analysis'))
    args = parser.parse_args()
    report = analyze(args.runs, args.e1_42, args.transfer_42, args.manifest, args.output, args.original_e1)
    print(f"Verified {len(report['individual'])} runs and three matched E4 pairs.", flush=True)


if __name__ == '__main__':
    main()
