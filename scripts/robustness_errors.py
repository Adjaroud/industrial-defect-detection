"""Descriptive analysis and review sheets for clean E1/E4b validation errors."""

import csv
import json

import cv2
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

MODELS = ('E1', 'E4b')
SEEDS = (42, 123, 2026)
DESCRIPTORS = ('defect_fraction', 'gt_border_px', 'gt_local_contrast', 'peak_border_px',
               'peak_local_contrast', 'components', 'isolated_components_le9', 'largest_component_fraction',
               'gt_missed_fraction', 'pred_outside_gt_fraction', 'pixel_dice')


def describe_prediction(rgb, gt, scores, pred, counts):
    height, width = gt.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    y, x = np.unravel_index(scores.argmax(), gt.shape)
    peak_context = gray[max(0, y - 7):y + 8, max(0, x - 7):x + 8]
    patch = np.zeros(peak_context.shape, dtype=bool)
    patch[max(0, y - 2) - max(0, y - 7):y + 3 - max(0, y - 7),
          max(0, x - 2) - max(0, x - 7):x + 3 - max(0, x - 7)] = True
    ring = peak_context[~patch]
    peak_contrast = abs(float(peak_context[patch].mean()) - float(ring.mean())) if ring.size else None
    foreground = counts.tp + counts.fn
    predicted = counts.tp + counts.fp
    gt_border, gt_contrast = None, None
    if foreground:
        ys, xs = np.nonzero(gt)
        gt_border = int(min(ys.min(), xs.min(), height - 1 - ys.max(), width - 1 - xs.max()))
        neighborhood = cv2.dilate(gt.astype(np.uint8), np.ones((11, 11), dtype=np.uint8)).astype(bool) & ~gt
        if neighborhood.any():
            gt_contrast = abs(float(gray[gt].mean()) - float(gray[neighborhood].mean()))
    areas = np.array([], dtype=int)
    if predicted:
        _, _, stats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA]
    return dict(defect_fraction=foreground / gt.size, gt_border_px=gt_border, gt_local_contrast=gt_contrast,
                peak_y=int(y), peak_x=int(x), peak_border_px=int(min(y, x, height - 1 - y, width - 1 - x)),
                peak_local_contrast=peak_contrast, components=len(areas),
                isolated_components_le9=int(np.count_nonzero(areas <= 9)),
                largest_component_fraction=float(areas.max() / predicted) if predicted else None,
                pixel_tp=counts.tp, pixel_fp=counts.fp, pixel_fn=counts.fn,
                gt_missed_fraction=counts.fn / foreground if foreground else None,
                pred_outside_gt_fraction=counts.fp / predicted if predicted else None, pixel_dice=counts.dice)


def recurring_errors(clean_runs, seed_root, expected):
    outcomes = {}
    for model in MODELS:
        for seed in SEEDS:
            path = clean_runs[model] if seed == 42 else seed_root / f'seed_{seed}' / model.lower()
            threshold = json.loads((path / 'metrics.json').read_text(encoding='utf-8'))['image_threshold']
            with (path / 'validation_predictions.csv').open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            if [(row['image_id'], int(row['target'])) for row in rows] != expected:
                raise ValueError(f'{path}: clean predictions do not match frozen validation')
            for row in rows:
                truth = row['target'] == '1'
                predicted = float(row['score']) >= threshold
                outcome = ('TP' if predicted else 'FN') if truth else ('FP' if predicted else 'TN')
                if outcome != row['outcome'] or int(predicted) != int(row['predicted']):
                    raise ValueError(f'{path}: clean prediction differs at {row["image_id"]}')
                outcomes.setdefault(row['image_id'], {})[model, seed] = outcome
    records = []
    for image_id, label in expected:
        error = 'FN' if label else 'FP'
        row = dict(image_id=image_id, target=label, error_type=error)
        for model in MODELS:
            row.update({f'{model}_seed{seed}': outcomes[image_id][model, seed] for seed in SEEDS})
            row[f'{model}_error_seeds'] = sum(outcomes[image_id][model, seed] == error for seed in SEEDS)
        if any(row[f'{model}_error_seeds'] for model in MODELS):
            records.append(row)
    return records


def summarize_errors(details, recurrent):
    by_outcome = {}
    for model in MODELS:
        for outcome in ('TP', 'FN', 'FP', 'TN'):
            group = [row for row in details if row['model'] == model and row['outcome'] == outcome]
            statistics = {}
            for key in DESCRIPTORS:
                values = [row[key] for row in group if row[key] is not None]
                statistics[key] = dict(n=len(values), median=float(np.median(values)) if values else None)
            by_outcome[f'{model}_{outcome}'] = dict(n=len(group), descriptors=statistics)
    comparison = {}
    repeated = {}
    for error in ('FN', 'FP'):
        e1, e4b = ({row['image_id'] for row in details if row['model'] == model and row['outcome'] == error}
                    for model in MODELS)
        comparison[error] = dict(shared=sorted(e1 & e4b), e1_only=sorted(e1 - e4b), e4b_only=sorted(e4b - e1))
        groups = [row for row in recurrent if row['error_type'] == error]
        repeated[error] = {model: {f'{n}_or_more': [row['image_id'] for row in groups
                                                   if row[f'{model}_error_seeds'] >= n]
                                   for n in (2, 3)} for model in MODELS}
        repeated[error]['both_at_least_two'] = [row['image_id'] for row in groups
                                                if all(row[f'{model}_error_seeds'] >= 2 for model in MODELS)]
    return dict(seed42_comparison=comparison, recurrence=repeated, by_model_outcome=by_outcome)


def plot_error_boards(output, images, details, packed_masks, summary, recurring):
    by_prediction = {(row['image_id'], row['model']): row for row in details}
    by_recurrence = {row['image_id']: row for row in recurring}
    colors = dict(tp='#38b78b', fp='#f7a436', fn='#c785f7')
    color_rgb = {k: np.array([int(value[1 + i:3 + i], 16) for i in (0, 2, 4)])
                 for k, value in colors.items()}

    def board(items, filename, title):
        if not items:
            return
        fig, axes = plt.subplots(len(items), 3, figsize=(7.8, 2.45 * len(items) + 1), squeeze=False,
                                 layout='constrained')
        for (caption, image_id), row_axes in zip(items, axes):
            rgb, gt = images[image_id]
            reference = rgb.copy()
            reference[gt] = np.rint(.4 * rgb[gt] + .6 * color_rgb['tp']).astype(np.uint8)
            row_axes[0].imshow(reference)
            row_axes[0].set_title(f'{image_id} · {caption}\nGT : {100 * gt.mean():.2f} %', fontsize=9)
            for model, ax in zip(MODELS, row_axes[1:]):
                pred = np.unpackbits(packed_masks[image_id, model], count=gt.size).reshape(gt.shape).astype(bool)
                painted = rgb.copy()
                for code, region in (('tp', gt & pred), ('fp', ~gt & pred), ('fn', gt & ~pred)):
                    painted[region] = np.rint(.34 * rgb[region] + .66 * color_rgb[code]).astype(np.uint8)
                row = by_prediction[image_id, model]
                ax.imshow(painted)
                if row['outcome'] == 'FP':
                    ax.scatter(row['peak_x'], row['peak_y'], s=35, marker='+', linewidth=.9, c='white')
                ax.set_title(f'{model} · {row["outcome"]} · Dice {row["pixel_dice"]:.2f}', fontsize=9)
            for ax in row_axes:
                ax.set_axis_off()
        fig.suptitle(title, fontsize=12)
        fig.legend(handles=[Patch(color=colors[k], label=label) for k, label in
                            (('tp', 'Recouvrement / GT'), ('fp', 'Excès'), ('fn', 'Manque'))],
                   loc='outside lower center', ncols=3, frameon=False, fontsize=9)
        fig.savefig(output / filename, dpi=165)
        plt.close(fig)

    for error, title, filename in (('FN', 'Faux négatifs sur les images propres', 'false_negatives.png'),
                                   ('FP', 'Fausses alertes sur les images propres', 'false_positives.png')):
        choices = []
        for kind, caption in (('shared', 'Commun'), ('e1_only', 'E1 seul'), ('e4b_only', 'E4b seul')):
            ids = summary['seed42_comparison'][error][kind]
            if ids:
                image_id = min(ids, key=lambda i: (-sum(by_recurrence[i][f'{model}_error_seeds']
                                                        for model in MODELS), i))
                choices.append((caption, image_id))
        board(choices, filename, title)

    choices, shown = [], set()
    for model in MODELS:
        correctly_detected = [row for row in details if row['model'] == model and row['outcome'] == 'TP']
        for key, caption in (('gt_missed_fraction', 'Manque'), ('pred_outside_gt_fraction', 'Excès')):
            ranked = sorted((row for row in correctly_detected if row[key] is not None),
                            key=lambda row: (-row[key], row['image_id']))
            image_id = next((row['image_id'] for row in ranked if row['image_id'] not in shown), None)
            if image_id is not None:
                shown.add(image_id)
                choices.append((f'{caption} · {model}', image_id))
    board(choices, 'segmentation_errors.png', 'Erreurs de segmentation malgré une détection image juste')
