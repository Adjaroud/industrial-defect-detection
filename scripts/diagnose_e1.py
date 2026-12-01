"""Compare AMP and FP32 inference using the original E1 checkpoint and validation split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from defectvision.data import create_dataloaders
from defectvision.evaluation import PixelEvaluation
from defectvision.metrics import binary_curve, image_summary, select_image_threshold
from defectvision.models.unet import UNet
from defectvision.reproducibility import seed_everything
from defectvision.training import forward_batch, write_csv, write_json


def _at_maximum(probability, valid, features, weights, *, amp=False):
    maximum = probability[valid].max()
    positions = valid & (probability == maximum)
    vectors = features[:, positions]
    zero = (vectors == 0).all(dim=0)
    convolution_input = vectors.half() if amp else vectors
    contribution = (convolution_input.float() * weights[:, None]).sum(dim=0)
    return positions, dict(score=float(maximum.item()), max_pixels=int(zero.numel()),
                           zero_relu=int(zero.sum().item()),
                           min_projection=float(contribution.min().item()), max_projection=float(contribution.max().item()))


def _score_statistics(rows, mode, reference_bias, historical_threshold):
    values = np.array([row[f'{mode}_score'] for row in rows])
    labels = [row['target'] for row in rows]
    curve = binary_curve(values, labels)
    selected = select_image_threshold(curve)
    unique, counts = np.unique(values, return_counts=True)
    tied_at_bias = [row for row in rows if row[f'{mode}_score'] == reference_bias]
    return dict(distinct_image_scores=len(unique), tied_score_groups=int(np.count_nonzero(counts > 1)),
                images_in_ties=int(counts[counts > 1].sum()), max_score=float(unique[-1]), images_at_max=int(counts[-1]),
                bias_sigmoid=reference_bias, images_equal_to_bias=len(tied_at_bias),
                bias_images_at_max=int(sum(row[f'{mode}_score'] == unique[-1] for row in tied_at_bias)),
                max_pixels_in_bias_images=sum(row[f'{mode}_max_pixels'] for row in tied_at_bias),
                zero_relu_at_max_in_bias_images=sum(row[f'{mode}_zero_relu'] for row in tied_at_bias),
                at_original_threshold=image_summary(curve, historical_threshold),
                reselected_threshold=selected, at_reselected_threshold=image_summary(curve, selected))


@torch.inference_mode()
def diagnose(root, manifest, original_run, output):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    seed_everything(42)
    device = torch.device('cuda')
    _, loader = create_dataloaders(root, manifest, batch_size=2, seed=42)
    checkpoint = torch.load(original_run / 'best.pt', weights_only=True, map_location='cpu')
    original = json.loads((original_run / 'metrics.json').read_text(encoding='utf-8'))
    with (original_run / 'validation_predictions.csv').open(newline='', encoding='utf-8') as source:
        original_scores = {row['image_id']: float(row['score']) for row in csv.DictReader(source)}
    model = UNet(checkpoint['config']['training']['base_channels']).to(device, memory_format=torch.channels_last).eval()
    model.load_state_dict(checkpoint['model'])
    activations = {}
    handle = model.decoder[-1].register_forward_hook(lambda module, args, out: activations.update(last=out))
    bias = model.output.bias.detach()[0]
    biases = dict(amp=float(bias.half().item()), fp32=float(bias.item()))
    references = dict(amp=float(bias.half().float().sigmoid().item()), fp32=float(bias.float().sigmoid().item()))
    weights = model.output.weight.detach().reshape(-1)
    mode_weights = dict(amp=weights.half().float(), fp32=weights.float())
    image_threshold, pixel_threshold = original['image_threshold'], original['pixel_threshold']
    output.mkdir(parents=True, exist_ok=False)
    rows, total_abs, total_squared, max_abs, pixel_changes, pixel_count = [], 0., 0., 0., 0, 0
    original_tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    try:
        with PixelEvaluation(output) as amp_pixels, PixelEvaluation(output) as fp32_pixels:
            for batch in loader:
                logits, _, valid = forward_batch(model, batch, device, True)
                amp_prob, amp_features = logits.float().sigmoid(), activations['last']
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cuda.matmul.allow_tf32 = False
                logits, _, _ = forward_batch(model, batch, device, False)
                torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = original_tf32
                fp32_prob, fp32_features = logits.float().sigmoid(), activations['last']
                for evaluation, probabilities in ((amp_pixels, amp_prob), (fp32_pixels, fp32_prob)):
                    evaluation.add(probabilities.cpu().numpy(), batch['mask'].numpy(), batch['valid_mask'].numpy())
                difference = (amp_prob[valid] - fp32_prob[valid]).abs()
                total_abs += difference.sum(dtype=torch.float64).item()
                total_squared += difference.square().sum(dtype=torch.float64).item()
                max_abs = max(max_abs, difference.max().item())
                pixel_changes += int(((amp_prob[valid] >= pixel_threshold) != (fp32_prob[valid] >= pixel_threshold)).sum().item())
                pixel_count += difference.numel()
                for i, image_id in enumerate(batch['image_id']):
                    area, amp_map, fp32_map = valid[i, 0], amp_prob[i, 0], fp32_prob[i, 0]
                    a, amp_stats = _at_maximum(amp_map, area, amp_features[i], mode_weights['amp'], amp=True)
                    b, fp32_stats = _at_maximum(fp32_map, area, fp32_features[i], mode_weights['fp32'])
                    row = dict(image_id=image_id, target=int(batch['positive'][i]), historical_score=original_scores[image_id])
                    row.update({f'amp_{key}': value for key, value in amp_stats.items()})
                    row.update({f'fp32_{key}': value for key, value in fp32_stats.items()})
                    row.update(overlapping_max_pixels=int((a & b).sum().item()),
                               fp32_zero_relu_at_amp_max=int((fp32_features[i][:, a] == 0).all(dim=0).sum().item()),
                               fp32_min_at_amp_max=float(fp32_map[a].min().item()),
                               fp32_max_at_amp_max=float(fp32_map[a].max().item()))
                    rows.append(row)
            amp_ap = amp_pixels.summarize()[1]['average_precision']
            fp32_ap = fp32_pixels.summarize()[1]['average_precision']
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = original_tf32
        handle.remove()

    top = [row for row in rows if row['historical_score'] == max(original_scores.values())]
    changes = sum((row['amp_score'] >= image_threshold) != (row['fp32_score'] >= image_threshold) for row in rows)
    report = dict(checkpoint=str(original_run / 'best.pt'), epoch=checkpoint['epoch'], output_bias=biases,
                  validation_images=len(rows), valid_pixels=pixel_count, fp32_tf32=False,
                  last_relu_dtypes=dict(amp=str(amp_features.dtype), fp32=str(fp32_features.dtype)),
                  amp_historical_scores_matching=sum(row['amp_score'] == row['historical_score'] for row in rows),
                  image_decisions_changed_at_original_threshold=changes,
                  pixel_decisions_changed_at_original_threshold=pixel_changes,
                  pixel_mean_abs_difference=total_abs / pixel_count, pixel_rmse=(total_squared / pixel_count)**.5,
                  pixel_max_abs_difference=max_abs,
                  historical_max_group=dict(images=len(top), positives=sum(row['target'] for row in top),
                                            identical_fp32_scores=len({row['fp32_score'] for row in top}) == 1,
                                            fp32_min_score=min(row['fp32_score'] for row in top),
                                            fp32_max_score=max(row['fp32_score'] for row in top),
                                            amp_max_pixels=sum(row['amp_max_pixels'] for row in top),
                                            amp_zero_relu=sum(row['amp_zero_relu'] for row in top),
                                            fp32_zero_relu_at_amp_max=sum(row['fp32_zero_relu_at_amp_max'] for row in top),
                                            min_amp_projection=min(row['amp_min_projection'] for row in top),
                                            max_amp_projection=max(row['amp_max_projection'] for row in top)),
                  amp=_score_statistics(rows, 'amp', references['amp'], image_threshold),
                  fp32=_score_statistics(rows, 'fp32', references['fp32'], image_threshold))
    report['amp']['pixel_ap_exact'], report['fp32']['pixel_ap_exact'] = amp_ap, fp32_ap
    write_csv(output / 'image_diagnostics.csv', rows)
    write_json(output / 'diagnostic.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/raw/KolektorSDD2'))
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/data/split_manifest.csv'))
    parser.add_argument('--original-run', type=Path, default=Path('artifacts/e1_run_01'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.root, args.manifest, args.original_run, args.output), indent=2), flush=True)


if __name__ == '__main__':
    main()
