"""Evaluate selected U-Net checkpoints and write validation diagnostics."""

import math
from time import perf_counter

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import default_collate

from defectvision.evaluation import PixelEvaluation
from defectvision.metrics import binary_curve, image_summary, select_image_threshold
from defectvision.training import forward_batch, run_epoch, write_csv, write_json


def _learning_curves(history, best_epoch, path, experiment):
    figure, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    epochs = [row['epoch'] for row in history]
    axes[0].plot(epochs, [row['train_loss'] for row in history], 'o-', label='Train')
    axes[0].plot(epochs, [row['validation_loss'] for row in history], 'o-', label='Validation')
    axes[0].set(ylabel='Perte sur pixels valides', xticks=epochs)
    axes[1].plot(epochs, [row['validation_image_ap'] for row in history], 'o-', label='Validation')
    axes[1].set(ylabel='AP image', ylim=(0, 1), xticks=epochs)
    for ax in axes:
        ax.axvline(best_epoch, linestyle='--', color='#646d79', label='Checkpoint retenu')
        ax.grid(alpha=.2)
        ax.set_xlabel('Epoch')
        ax.legend()
    figure.suptitle(f'{experiment} · Courbes d’apprentissage')
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _pr_curves(curves, summaries, path, experiment):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout='constrained')
    for ax, kind, title in zip(axes, ('image', 'pixel'), ('Par image', 'Par pixel')):
        curve, summary = curves[kind], summaries[kind]
        ax.step(curve.recall, curve.precision, where='pre', color='#205aa0', label=f'AP {curve.average_precision:.4f}')
        ax.scatter(summary['recall'], summary['precision'], zorder=3, color='#b13c25', label='Seuil retenu')
        prevalence = curve.positives / (curve.positives + curve.negatives)
        ax.axhline(prevalence, linestyle='--', color='#646d79', label=f'Prévalence {prevalence:.2%}')
        ax.set(title=title, xlabel='Rappel', ylabel='Précision', xlim=(-.01, 1.01), ylim=(-.01, 1.02))
        ax.grid(alpha=.2)
        ax.legend(loc='upper right')
    figure.suptitle(f'{experiment} · Précision-rappel sur la validation')
    figure.savefig(path, dpi=150)
    plt.close(figure)


@torch.inference_mode()
def _examples(model, loader, predictions, pixel_threshold, device, amp, path, experiment):
    figure, axes = plt.subplots(3, 8, figsize=(13, 11), layout='constrained')
    labels = dict(TP='Vrai positif', FP='Faux positif', FN='Faux négatif')
    artist = None
    mask_colors = ListedColormap(['#151b28', '#f6d56d'])
    selected = {}
    for row, (outcome, label) in zip(axes, labels.items()):
        examples = sorted((i for i, item in enumerate(predictions) if item['outcome'] == outcome),
                          key=lambda i: -predictions[i]['score'])[:2]
        selected[outcome] = [predictions[i]['image_id'] for i in examples]
        for ax in row:
            ax.set_axis_off()
        if not examples:
            row[0].text(.05, .5, f'{label}\nAucun cas', transform=row[0].transAxes)
        for position, index in enumerate(examples):
            # Recreate the original batch to keep the same inference shape and kernel path.
            start = index // loader.batch_size * loader.batch_size
            batch = [loader.dataset[i] for i in range(start, min(start + loader.batch_size, len(loader.dataset)))]
            sample = batch[index - start]
            prediction = predictions[index]
            if sample['image_id'] != prediction['image_id']:
                raise ValueError('Validation example order differs from the validation loader')
            logits, _, _ = forward_batch(model, default_collate(batch), device, amp)
            scores = logits.float().sigmoid().cpu().numpy()[index - start, 0]
            valid = sample['valid_mask'][0].numpy().astype(bool)
            height, width = valid.any(axis=1).sum(), valid.any(axis=0).sum()
            crop = (slice(0, height), slice(0, width))
            rgb = sample['image'].permute(1, 2, 0).numpy()[crop]
            target = sample['mask'][0].numpy()[crop]
            image_ax, annotation_ax, score_ax, mask_ax = row[4 * position:4 * position + 4]
            image_ax.imshow(rgb, interpolation='nearest')
            image_ax.set_title(f'{label} {prediction["image_id"]}\nScore image {prediction["score"]:.4g}', fontsize=9)
            annotation_ax.imshow(target, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            annotation_ax.set_title('Annotation', fontsize=9)
            artist = score_ax.imshow(scores[crop], cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
            score_ax.set_title('Score pixel', fontsize=9)
            decision = (scores.astype(np.float64) >= pixel_threshold) & valid
            mask_ax.imshow(decision[crop], cmap=mask_colors, vmin=0, vmax=1, interpolation='nearest')
            mask_ax.set_title('Masque prédit', fontsize=9)
    if artist is not None:
        figure.colorbar(artist, ax=axes, shrink=.4, label='Score après sigmoid')
    figure.suptitle(f'{experiment} · Validation · Seuil pixel {pixel_threshold:.4g} · Prédiction positive en jaune', fontsize=15)
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return selected


def evaluate_best(output, model, validation, criterion, device, amp, history, best_epoch, best_ap,
                  *, experiment='E1', loss_name='masked_BCEWithLogits'):
    checkpoint = torch.load(output / 'best.pt', weights_only=True, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    started = perf_counter()
    with PixelEvaluation(output) as pixels:
        result = run_epoch(model, validation, criterion, device, amp, pixel_evaluation=pixels)
        pixel_threshold, pixel, pixel_curve = pixels.summarize()
    scores, labels = result['image_scores'], result['image_labels']
    image_curve = binary_curve(scores, labels)
    image_threshold = select_image_threshold(image_curve, max_false_positive_rate=.05)
    image = image_summary(image_curve, image_threshold)
    predicted = np.asarray(scores, dtype=np.float64) >= image_threshold
    if (not math.isclose(image['average_precision'], result['image_ap'], rel_tol=1e-12, abs_tol=1e-12)
            or image['confusion_matrix'] != confusion_matrix(labels, predicted, labels=[0, 1]).tolist()):
        raise RuntimeError('Image metrics disagree with scikit-learn')

    outcomes = ('TN', 'FP', 'FN', 'TP')
    predictions = [dict(image_id=image_id, target=label, score=score, predicted=int(decision),
                        outcome=outcomes[2 * label + int(decision)])
                   for image_id, label, score, decision in zip(result['image_ids'], labels, scores, predicted)]
    curves, summaries = dict(image=image_curve, pixel=pixel_curve), dict(image=image, pixel=pixel)
    write_csv(output / 'validation_predictions.csv', predictions)
    write_csv(output / 'precision_recall.csv', [
        dict(level=kind, threshold=threshold, precision=precision, recall=recall)
        for kind, curve in curves.items()
        for threshold, precision, recall in zip(curve.thresholds, curve.precision, curve.recall)
    ])
    _learning_curves(history, best_epoch, output / 'learning_curves.png', experiment)
    _pr_curves(curves, summaries, output / 'precision_recall.png', experiment)
    selection = _examples(model, validation, predictions, pixel_threshold, device, amp,
                          output / 'validation_examples.png', experiment)
    report = dict(experiment=experiment, loss_name=loss_name, evaluation_amp=amp, epoch_budget=len(history),
                  evaluation_dtype=str(getattr(model, 'amp_dtype', torch.float16)) if amp else 'torch.float32',
                  checkpoint='best.pt', best_epoch=best_epoch, best_history_image_ap=best_ap,
                  validation_images=len(labels), validation_valid_pixels=pixel_curve.positives + pixel_curve.negatives,
                  validation_positive_pixels=pixel_curve.positives, validation_loss=result['loss'],
                  image_threshold=image_threshold, pixel_threshold=pixel_threshold, false_positive_budget=.05,
                  pixel_ap_method='exact float32 sigmoid scores; negative counts at distinct positive thresholds',
                  image=image, pixel=pixel, examples=selection, evaluation_seconds=perf_counter() - started,
                  total_epoch_seconds=sum(entry['epoch_seconds'] for entry in history),
                  peak_allocated_mib=max(entry['peak_allocated_mib'] for entry in history),
                  peak_reserved_mib=max(entry['peak_reserved_mib'] for entry in history))
    write_json(output / 'metrics.json', report)
    print(f'Best epoch {best_epoch} | AP image {image["average_precision"]:.6f} | AP pixel {pixel["average_precision"]:.6f}',
          flush=True)
    return report
