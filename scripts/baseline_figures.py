"""Static diagnostic figures for the E0 experiment."""

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt


def plot_precision_recall(curves, selected, path):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout='constrained')
    for ax, kind, title in zip(axes, ('image', 'pixel'), ('Par image', 'Par pixel')):
        curve = curves[kind]
        ap = curve.average_precision
        ax.step(curve.recall, curve.precision, where='pre', color='#205aa0', linewidth=2, label=f'E0 · AP {ap:.4f}')
        prevalence = curve.positives / (curve.positives + curve.negatives)
        ax.axhline(prevalence, linestyle='--', color='#616c77', label=f'Prévalence {prevalence:.2%}')
        metrics = selected[kind]
        ax.scatter(metrics['recall'], metrics['precision'], zorder=3, color='#b13c25', label='Seuil retenu')
        ax.set(title=title, xlabel='Rappel', ylabel='Précision', xlim=(-.01, 1.01), ylim=(-.01, 1.02))
        ax.grid(alpha=.2)
        ax.legend(loc='upper right', fontsize=9)
    figure.suptitle('E0 · Précision-rappel sur la validation')
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_examples(examples, model, threshold, path):
    figure, axes = plt.subplots(3, 8, figsize=(13, 11), layout='constrained')
    labels = {'TP': 'Vrai positif', 'FP': 'Faux positif', 'FN': 'Faux négatif'}
    score_artist = None
    for axis_row, (outcome, entries) in zip(axes, examples.items()):
        for ax in axis_row:
            ax.set_axis_off()
        if not entries:
            axis_row[0].text(.05, .5, f'{labels[outcome]}\nAucun cas', transform=axis_row[0].transAxes)
        for position, (prediction, rgb, target) in enumerate(entries):
            image_ax, target_ax, score_ax, mask_ax = axis_row[4 * position:4 * position + 4]
            scores = model.score_map(rgb)
            image_ax.imshow(rgb, interpolation='nearest')
            image_ax.set_title(f"{labels[outcome]} {prediction['image_id']}\nScore image {prediction['score']:.3f}", fontsize=9)
            target_ax.imshow(target, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            target_ax.set_title('Annotation', fontsize=9)
            score_artist = score_ax.imshow(scores, cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
            score_ax.set_title('Score pixel', fontsize=9)
            mask_ax.imshow(scores >= threshold, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            mask_ax.set_title('Masque prédit', fontsize=9)
    if score_artist is not None:
        figure.colorbar(score_artist, ax=axes, shrink=.4, label='Contraste normalisé')
    figure.suptitle(f'E0 · Validation · Masques au seuil pixel {threshold:.3f}', fontsize=15)
    figure.savefig(path, dpi=150)
    plt.close(figure)
