"""Compare finished E1/E2/E3 runs on the same frozen validation images."""

import argparse
import csv
import json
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

EXPERIMENTS = ('E1', 'E2', 'E3')
SIZE_GROUPS = ('Q1', 'Q2', 'Q3', 'Q4')


def _csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _order_checks(train_ids, histories, original):
    loader = DataLoader(train_ids, batch_size=2, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(42))
    for epoch in range(1, 16):
        ids = [image_id for batch in loader for image_id in batch]
        expected = sha256('\n'.join(ids).encode('utf-8')).hexdigest()
        for name in EXPERIMENTS:
            item = histories[name][epoch - 1]
            if int(item['epoch']) != epoch:
                raise ValueError(f'{name}: missing epoch {epoch}')
            if name != 'E1' or epoch > 5:
                if item['train_order_sha256'] != expected:
                    raise ValueError(f'{name}: batch order differs at epoch {epoch}')
        if epoch == 5:
            saved = torch.load(original / 'last.pt', weights_only=True, map_location='cpu')
            if saved['epoch'] != 5 or not torch.equal(saved['rng']['loaders']['train'], loader.generator.get_state()):
                raise ValueError('Historical E1 sampler state differs from the seed-42 replay')


def _ap_plot(histories, path):
    figure, ax = plt.subplots(figsize=(9.3, 4.7), layout='constrained')
    for (name, rows), color, label in zip(histories.items(), ('#205aa0', '#a54823', '#087a6a'),
                                         ('E1 · BCE', 'E2 · BCE + Dice', 'E3 · Focal')):
        epochs = [int(row['epoch']) for row in rows]
        ap = [float(row['validation_image_ap']) for row in rows]
        ax.plot(epochs, ap, 'o-', label=label, color=color, markersize=4, linewidth=1.8)
        best = int(np.argmax(ap))
        ax.scatter(epochs[best], ap[best], color=color, marker='*', s=140, zorder=4)
    ax.axvline(5, color='#646d79', linestyle='--', label='Budget 5 epochs')
    ax.set(title='AP image de validation · comparaison des pertes', xlabel='Epoch', ylabel='Average Precision',
           xticks=range(1, 16), ylim=(0, 1))
    ax.grid(alpha=.2)
    ax.legend(loc='lower right', ncols=2)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def compare(runs_root, original, manifest, output):
    manifests = read_verified_manifest(manifest)
    training = [row for row in manifests if row['split'] == 'train']
    validation = [row for row in manifests if row['split'] == 'validation']
    train_areas = [float(row['defect_fraction']) for row in training if row['positive'] == '1']
    cuts = np.quantile(train_areas, [.25, .5, .75])
    val_areas = {row['image_id']: float(row['defect_fraction']) for row in validation if row['positive'] == '1'}
    directories = {name: runs_root / name.lower() for name in EXPERIMENTS}
    configs = {name: _json(directory / 'config.json') for name, directory in directories.items()}
    histories = {name: _csv(directory / 'history.csv') for name, directory in directories.items()}
    original_config = _json(original / 'config.json')
    if any(len(rows) != 15 for rows in histories.values()) or any(not cfg['amp'] for cfg in configs.values()):
        raise ValueError('Expected three completed 15-epoch AMP experiments')
    shared = {key: value for key, value in original_config['training'].items() if key != 'loss'}
    if any({key: value for key, value in cfg['training'].items() if key != 'loss'} != shared for cfg in configs.values()):
        raise ValueError('Training parameters differ outside the loss definition')
    seeded_hashes = {cfg['seeded_model_sha256'] for cfg in configs.values()}
    if len(seeded_hashes) != 1:
        raise ValueError('Different weights from the common seeded initializer')
    _order_checks([row['image_id'] for row in training], histories, original)

    comparison, recalls, final_rows = [], [], {}
    expected = [(row['image_id'], int(row['positive'])) for row in validation]
    for name in EXPERIMENTS:
        directory, history = directories[name], histories[name]
        for budget, experiment_dir in ((5, original if name == 'E1' else directory / 'at_05'), (15, directory)):
            metrics = _json(experiment_dir / 'metrics.json')
            if not metrics.get('evaluation_amp', original_config['amp'] if experiment_dir == original else False):
                raise ValueError(f'{name}: evaluation is not AMP')
            prefix = history[:budget]
            best = max(prefix, key=lambda row: float(row['validation_image_ap']))
            if metrics['best_epoch'] != int(best['epoch']) or not np.isclose(metrics['image']['average_precision'], float(best['validation_image_ap'])):
                raise ValueError(f'{name}: exported checkpoint does not match the history at {budget} epochs')
            rows = _csv(experiment_dir / 'validation_predictions.csv')
            if [(row['image_id'], int(row['target'])) for row in rows] != expected:
                raise ValueError(f'{name}: prediction IDs or targets differ from the frozen validation split')

            image, pixel = metrics['image'], metrics['pixel']
            tn, fp = image['confusion_matrix'][0]
            fn, tp = image['confusion_matrix'][1]
            comparison.append(dict(experiment=name, epoch_budget=budget, best_epoch=metrics['best_epoch'],
                                   image_ap=image['average_precision'], image_recall=image['recall'],
                                   image_fpr=image['false_positive_rate'], image_precision=image['precision'], image_f1=image['f1'],
                                   tn=tn, fp=fp, fn=fn, tp=tp, pixel_ap_exact=pixel['average_precision'],
                                   pixel_dice=pixel['dice'], pixel_iou=pixel['iou'], pixel_positive_dice=pixel['mean_positive_dice'],
                                   image_threshold=metrics['image_threshold'], pixel_threshold=metrics['pixel_threshold'],
                                   epoch_seconds=sum(float(row['epoch_seconds']) for row in prefix),
                                   new_epoch_seconds=sum(float(row['epoch_seconds']) for row in (prefix[5:] if name == 'E1' else prefix)),
                                   evaluation_seconds=metrics['evaluation_seconds'],
                                   peak_allocated_mib=metrics['peak_allocated_mib'], peak_reserved_mib=metrics['peak_reserved_mib']))
            for i, group in enumerate(SIZE_GROUPS):
                same_size = [row for row in rows if row['target'] == '1' and np.searchsorted(cuts, val_areas[row['image_id']], side='left') == i]
                found = sum(row['predicted'] == '1' for row in same_size)
                recalls.append(dict(experiment=name, epoch_budget=budget, defect_size=group, positives=len(same_size),
                                    detected=found, missed=len(same_size) - found, recall=found / len(same_size) if same_size else None))
            if budget == 15:
                final_rows[name] = rows

    cases = []
    for triple in zip(*final_rows.values()):
        if not any(row['outcome'] in {'FP', 'FN'} for row in triple):
            continue
        image_id = triple[0]['image_id']
        cases.append(dict(image_id=image_id, target=int(triple[0]['target']), relative_defect_area=val_areas.get(image_id, 0.),
                          **{f'{name.lower()}_{key}': row[key] for name, row in zip(EXPERIMENTS, triple) for key in ('score', 'outcome')}))
    shared_fn = [row['image_id'] for row in cases if all(row[f'{name.lower()}_outcome'] == 'FN' for name in EXPERIMENTS)]
    shared_fp = [row['image_id'] for row in cases if all(row[f'{name.lower()}_outcome'] == 'FP' for name in EXPERIMENTS)]

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'comparison.csv', comparison)
    write_csv(output / 'recall_by_size.csv', recalls)
    if cases:
        write_csv(output / 'errors_at_15.csv', cases)
    report = dict(manifest_sha256=FROZEN_MANIFEST_SHA256, evaluation_amp=True, seeded_model_sha256=next(iter(seeded_hashes)),
                  train_batch_order_replay_verified=True, same_validation_ids=True, train_positive_area_quartiles=cuts.tolist(),
                  shared_false_negative_ids=shared_fn, shared_false_positive_ids=shared_fp, results=comparison, recall_by_size=recalls)
    write_json(output / 'comparison.json', report)
    _ap_plot(histories, output / 'image_ap_comparison.png')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('artifacts/loss_comparison'))
    parser.add_argument('--original-run', type=Path, default=Path('artifacts/e1_run_01'))
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/data/split_manifest.csv'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/loss_comparison/analysis'))
    args = parser.parse_args()
    result = compare(args.runs, args.original_run, args.manifest, args.output)
    print(json.dumps(result['results'], indent=2), flush=True)


if __name__ == '__main__':
    main()
