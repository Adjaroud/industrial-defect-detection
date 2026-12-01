"""Measure synchronized batch-one inference for the fixed seed-42 E1 and E4b checkpoints."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import torch
from PIL import Image

from defectvision.data import PADDED_SIZE
from defectvision.integrity import FROZEN_MANIFEST_SHA256, manifest_pair_names, read_verified_manifest
from defectvision.models.resnet_unet import ResNetUNet
from defectvision.models.unet import UNet
from defectvision.training import write_csv, write_json


def prepare_rgb(path, height, width):
    with Image.open(path) as source:
        pixels = np.asarray(source.convert('RGB'))
    if pixels.shape[:2] != (height, width):
        raise ValueError(f'{path}: PNG shape differs from the frozen manifest')
    return pad_rgb(pixels)


def pad_rgb(pixels):
    height, width, channels = pixels.shape
    if channels != 3 or not (0 < height <= PADDED_SIZE[0] and 0 < width <= PADDED_SIZE[1]):
        raise ValueError('Expected native RGB within the padded dimensions')
    image = np.zeros((1, 3, *PADDED_SIZE), dtype=np.float32)
    valid = np.zeros((1, 1, *PADDED_SIZE), dtype=bool)
    np.divide(pixels.transpose(2, 0, 1), np.float32(255), out=image[0, :, :height, :width])
    valid[:, :, :height, :width] = True
    return torch.from_numpy(image), torch.from_numpy(valid)


def _timings(function, items, device, warmup, repeats):
    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    for i in range(warmup):
        function(items[i % len(items)])
    synchronize()
    records = []
    for repeat in range(1, repeats + 1):
        for i, item in enumerate(items):
            synchronize()
            start = perf_counter_ns()
            function(item)
            synchronize()
            records.append((repeat, i, (perf_counter_ns() - start) / 1e6))
    return records


def _plot(rows, output):
    devices = tuple(dict.fromkeys(row['device'] for row in rows))
    figure, axes = plt.subplots(1, len(devices), figsize=(5.25 * len(devices), 4.7), squeeze=False, layout='constrained')
    for ax, device in zip(axes[0], devices):
        pairs = [(r['experiment'], r['precision']) for r in rows if r['device'] == device and r['stage'] == 'forward']
        positions = np.arange(len(pairs))
        for offset, stage, color, label in ((-.18, 'forward', '#205aa0', 'Forward seul'),
                                            (.18, 'pipeline', '#087a6a', 'Pipeline complet')):
            scores = {(r['experiment'], r['precision']): r['median_ms'] for r in rows
                      if r['device'] == device and r['stage'] == stage}
            ax.bar(positions + offset, [scores[pair] for pair in pairs], width=.36, color=color, label=label)
        ax.set(title='CPU · 2 threads' if device == 'cpu' else 'GPU CUDA',
               xticks=positions, xticklabels=[f'{model}\n{dtype}' for model, dtype in pairs], ylabel='Médiane (ms)')
        ax.grid(axis='y', alpha=.2)
        ax.legend()
    figure.suptitle('Inférence batch 1 · checkpoints seed 42')
    figure.savefig(output, dpi=160)
    plt.close(figure)


@torch.inference_mode()
def benchmark(root, manifest, e1_run, e4b_run, output, samples, warmup, repeats, *,
              e1_weights=None, e4b_weights=None, cpu_only=False):
    if output.exists():
        raise FileExistsError(output)
    if not cpu_only and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('CUDA FP16 and BF16 are required for GPU timing. Use --cpu-only for CPU FP32.')
    torch.set_num_threads(2)
    if not cpu_only:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    candidates = [row for row in read_verified_manifest(manifest) if row['split'] == 'validation']
    if not 1 <= samples <= len(candidates) or warmup < 1 or repeats < 1:
        raise ValueError('Expected positive sample count, warm-up and repeats')
    selected = [candidates[i] for i in np.linspace(0, len(candidates) - 1, samples, dtype=int)]
    sources = []
    for row in selected:
        image, _ = manifest_pair_names(row)
        sources.append((Path(root) / 'train' / image, int(row['height']), int(row['width'])))
    padded = [prepare_rgb(*source)[0] for source in sources]

    timings, summaries, checkpoints = [], [], {}
    for name, run, weights, build, dtype, label in (
        ('E1', e1_run, e1_weights, UNet, torch.float16, 'AMP FP16'),
        ('E4b', e4b_run, e4b_weights, ResNetUNet, torch.bfloat16, 'AMP BF16'),
    ):
        metrics = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
        path = weights or run / 'best.pt'
        state = torch.load(path, weights_only=True, map_location='cpu')
        model = build().eval()
        model.load_state_dict(state.get('model', state))
        del state
        checkpoints[name] = dict(seed=42, best_epoch=metrics['best_epoch'], weights=str(path))

        modes = [('cpu', False, 'FP32')]
        if not cpu_only:
            modes.extend((('cuda', False, 'FP32'), ('cuda', True, label)))
        for dev, amp, precision in modes:
            device = torch.device(dev)
            model.to(device, memory_format=torch.channels_last)
            resident = [image.to(device, memory_format=torch.channels_last) for image in padded]

            def forward(image):
                with torch.autocast(device.type, dtype=dtype, enabled=amp):
                    return model(image)

            def pipeline(source):
                image, valid = prepare_rgb(*source)
                logits = forward(image.to(device, memory_format=torch.channels_last))
                valid = valid.to(device)
                scores = logits.float().sigmoid()
                score = scores.masked_fill(~valid, -torch.inf).amax().item()
                mask = (scores >= metrics['pixel_threshold']) & valid
                _, height, width = source
                return score >= metrics['image_threshold'], mask[0, 0, :height, :width].cpu()

            for stage, function, items in (('forward', forward, resident), ('pipeline', pipeline, sources)):
                records = _timings(function, items, device, warmup, repeats)
                elapsed = [ms for _, _, ms in records]
                identifiers = dict(experiment=name, device=dev, precision=precision, stage=stage)
                summaries.append(dict(**identifiers, n=len(elapsed), median_ms=float(np.median(elapsed)),
                                      p95_ms=float(np.percentile(elapsed, 95))))
                timings.extend(dict(**identifiers, repeat=repeat, image_id=selected[i]['image_id'], ms=ms)
                               for repeat, i, ms in records)
            del resident
        del model

    output.mkdir(parents=True, exist_ok=False)
    report = dict(manifest_sha256=FROZEN_MANIFEST_SHA256, checkpoints=checkpoints, batch_size=1, warmup=warmup, repeats=repeats,
                  image_ids=[row['image_id'] for row in selected], cpu_threads=2, cpu_only=cpu_only,
                  tf32=None if cpu_only else False, cudnn_deterministic=None if cpu_only else True,
                  synchronized_cuda=not cpu_only, forward_scope='device-resident padded RGB to logits',
                  pipeline_scope='PNG decode, padding, transfer, forward, sigmoid, thresholds, native binary mask to CPU',
                  platform=platform.platform(), processor=platform.processor(),
                  gpu=None if cpu_only else torch.cuda.get_device_name(),
                  torch=str(torch.__version__), measurements=summaries)
    write_csv(output / 'latency.csv', summaries)
    write_csv(output / 'latency_samples.csv', timings)
    write_json(output / 'latency.json', report)
    _plot(summaries, output / 'latency.png')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/raw/KolektorSDD2'))
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/data/split_manifest.csv'))
    parser.add_argument('--e1-run', type=Path, default=Path('artifacts/loss_comparison/e1'))
    parser.add_argument('--e4b-run', type=Path, default=Path('artifacts/transfer_learning/e4b'))
    parser.add_argument('--e1-weights', type=Path)
    parser.add_argument('--e4b-weights', type=Path)
    parser.add_argument('--output', type=Path, default=Path('artifacts/reproducibility_study/latency'))
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--cpu-only', action='store_true', help='Run CPU FP32 without probing or using CUDA.')
    args = parser.parse_args()
    report = benchmark(args.root, args.manifest, args.e1_run, args.e4b_run, args.output, args.samples, args.warmup, args.repeats,
                       e1_weights=args.e1_weights, e4b_weights=args.e4b_weights, cpu_only=args.cpu_only)
    print(json.dumps(report['measurements'], indent=2), flush=True)


if __name__ == '__main__':
    main()
