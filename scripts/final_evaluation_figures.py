"""Plots for the predesignated seed-42 final evaluation references."""

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np


def overview(output, results, curves):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, kind, title in zip(axes, ('image', 'pixel'), ('Image', 'Pixel')):
        for key, levels in curves.items():
            curve = levels[kind]
            ax.step(curve.recall, curve.precision, where='pre',
                    label=f'{key} · AP {curve.average_precision:.3f}')
        ax.set(title=title, xlabel='Rappel', ylabel='Précision', xlim=(-.01, 1.01), ylim=(0, 1.02))
        ax.legend(fontsize=8, loc='lower left')
        ax.grid(alpha=.2)
    figure.suptitle('Précision-rappel · test officiel')
    figure.savefig(output / 'precision_recall.png', dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, len(curves), figsize=(10, 3.4), layout='constrained')
    for ax, key in zip(axes, curves):
        test = results[key]['test']
        counts = np.array([[test['tn'], test['fp']], [test['fn'], test['tp']]])
        rates = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(rates, vmin=0, vmax=1, cmap='Blues')
        for label, prediction in np.ndindex(2, 2):
            ratio = rates[label, prediction]
            ax.text(prediction, label, f'{counts[label, prediction]}\n{ratio:.1%}', ha='center',
                    va='center', color='white' if ratio > .5 else '#152336')
        ax.set(title=key, xlabel='Prédiction', ylabel='Vérité terrain',
               xticks=[0, 1], xticklabels=['Négatif', 'Positif'],
               yticks=[0, 1], yticklabels=['Négatif', 'Positif'])
    figure.suptitle('Matrices de confusion aux seuils historiques')
    figure.savefig(output / 'confusion_matrices.png', dpi=160)
    plt.close(figure)


def examples(output, key, records, samples, predictions, score_batch, thresholds, *, batch_size=2):
    """Choose two strongest FP/TP and two lowest-scored FN by a frozen rule."""
    figure, axes = plt.subplots(3, 6, figsize=(10, 9.5), layout='constrained')
    for ax in axes.flat:
        ax.set_axis_off()
    chosen = {}
    for row_axes, label in zip(axes, ('TP', 'FP', 'FN')):
        indices = sorted((i for i, pred in enumerate(predictions) if pred['outcome'] == label),
                         key=lambda i: (predictions[i]['score'] * (1 if label == 'FN' else -1),
                                        predictions[i]['image_id']))[:2]
        chosen[label] = [predictions[i]['image_id'] for i in indices]
        if not indices:
            row_axes[0].text(.1, .5, f'{label} · aucun cas', transform=row_axes[0].transAxes)
        for start_axis, i in zip((0, 3), indices):
            pred = predictions[i]
            rgb, gt = samples[pred['image_id']]
            start = i // batch_size * batch_size
            scores = score_batch([samples[r['image_id']][0] for r in records[start:start + batch_size]])[i - start]
            if float(scores.max()) != pred['score']:
                raise ValueError(f'Could not reproduce the score for {key} {pred["image_id"]}')
            native_mask = scores >= thresholds['pixel']
            row_axes[start_axis].imshow(rgb)
            row_axes[start_axis].set_title(f'{label} · {pred["image_id"]}\nScore {pred["score"]:.3f}', fontsize=9)
            row_axes[start_axis + 1].imshow(gt, cmap='gray', vmin=0, vmax=1)
            row_axes[start_axis + 1].set_title('Annotation', fontsize=9)
            row_axes[start_axis + 2].imshow(native_mask, cmap='gray', vmin=0, vmax=1)
            row_axes[start_axis + 2].set_title('Masque prédit', fontsize=9)
    figure.suptitle(f'{key} · exemples du test officiel')
    figure.savefig(output / f'errors_{key}.png', dpi=150)
    plt.close(figure)
    return chosen
