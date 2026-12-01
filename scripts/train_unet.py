"""Train the U-Net with a configured loss on the frozen KolektorSDD2 split."""

import argparse
import json
import platform
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from defectvision.augmentation import add_photometric_arguments, photometric_from_args
from defectvision.data import create_dataloaders
from defectvision.evaluation import PixelEvaluation
from defectvision.integrity import FROZEN_MANIFEST_SHA256
from defectvision.losses import LOSS_NAMES
from defectvision.reproducibility import seed_everything
from defectvision.training import load_checkpoint, make_training_objects, model_sha256, run_epoch, save_checkpoint, write_csv, write_json


def normalize_history(history):
    rows = []
    for entry in history:
        row = dict(entry)
        if 'train_bce' in row:
            row['train_loss'] = row.pop('train_bce')
            row['validation_loss'] = row.pop('validation_bce')
        row.setdefault('train_order_sha256', None)
        rows.append(row)
    return rows


def fit(output, loaders, model, optimizer, scaler, criterion, device, config, *, resume=None, milestones=()):
    history, best_epoch, best_ap = [], 0, -1.0
    amp = config['amp']
    if resume is not None:
        checkpoint = load_checkpoint(resume, model=model, optimizer=optimizer, scaler=scaler, loaders=loaders, device=device)
        if checkpoint['config']['training'] != config['training']:
            raise ValueError('Resume requires the same training configuration and device')
        history, best_epoch, best_ap = normalize_history(checkpoint['history']), checkpoint['best_epoch'], checkpoint['best_ap']
        if config['epochs'] <= checkpoint['epoch']:
            raise ValueError('--epochs is the total target and must exceed the completed epoch')
        best_source = resume if checkpoint['epoch'] == best_epoch else resume.with_name('best.pt')
        best = torch.load(best_source, weights_only=True, map_location='cpu')
        if best['epoch'] != best_epoch or best['best_ap'] != best_ap or best['config']['training'] != config['training']:
            raise ValueError('The sibling best.pt does not match the resumption checkpoint')
        shutil.copyfile(best_source, output / 'best.pt')
        for milestone in milestones:
            if milestone <= checkpoint['epoch']:
                source = resume.parent / f'at_{milestone:02d}' / 'best.pt'
                target = output / source.parent.name
                target.mkdir()
                shutil.copyfile(source, target / 'best.pt')

    for epoch in range(len(history) + 1, config['epochs'] + 1):
        print(f'Epoch {epoch}/{config["epochs"]}', flush=True)
        if config['training'].get('augmentations'):
            loaders['train'].dataset.set_epoch(epoch)
        started = perf_counter()
        train = run_epoch(model, loaders['train'], criterion, device, amp,
                          optimizer=optimizer, scaler=scaler, progress_every=100)
        validation = run_epoch(model, loaders['validation'], criterion, device, amp)
        is_best = validation['image_ap'] > best_ap
        if is_best:
            best_epoch, best_ap = epoch, validation['image_ap']
        row = dict(epoch=epoch, train_loss=train['loss'], validation_loss=validation['loss'],
                   validation_image_ap=validation['image_ap'], train_batches=train['batches'],
                   train_seconds=train['seconds'], validation_seconds=validation['seconds'],
                   epoch_seconds=perf_counter() - started, train_mean_batch_ms=train['mean_batch_ms'],
                   train_median_batch_ms=train['median_batch_ms'], train_p95_batch_ms=train['p95_batch_ms'],
                   peak_allocated_mib=max(train.get('peak_allocated_mib', 0), validation.get('peak_allocated_mib', 0)),
                   peak_reserved_mib=max(train.get('peak_reserved_mib', 0), validation.get('peak_reserved_mib', 0)),
                   grad_scale=scaler.get_scale(), train_order_sha256=train['order_sha256'])
        history.append(row)
        states = dict(model=model, optimizer=optimizer, scaler=scaler, loaders=loaders, device=device,
                      config=config, history=history, best_epoch=best_epoch, best_ap=best_ap)
        if is_best:
            save_checkpoint(output / 'best.pt', **states)
        save_checkpoint(output / 'last.pt', **states)
        if epoch in milestones:
            target = output / f'at_{epoch:02d}'
            target.mkdir()
            shutil.copyfile(output / 'best.pt', target / 'best.pt')
        write_csv(output / 'history.csv', history)
        print(f'  train loss {row["train_loss"]:.6f} | val loss {row["validation_loss"]:.6f} | '
              f'val AP image {row["validation_image_ap"]:.6f} | {row["epoch_seconds"]:.1f} s | '
              f'peak {row["peak_allocated_mib"]:.1f} MiB', flush=True)
    return history, best_epoch, best_ap


def micro_overfit(output, dataset, model, optimizer, scaler, criterion, device, config):
    positive = sorted((i for i, row in enumerate(dataset.records) if row.positive),
                      key=lambda i: dataset.records[i].defect_fraction)
    negative = [i for i, row in enumerate(dataset.records) if not row.positive]
    indices = [positive[round(q * (len(positive) - 1))] for q in (.15, .35, .65, .85)] + negative[:2]
    subset = Subset(dataset, indices)
    batch_size, amp = config['training']['batch_size'], config['amp']
    seed = config['training']['seed']
    train = DataLoader(subset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    evaluation = DataLoader(subset, batch_size=batch_size, shuffle=False, generator=torch.Generator().manual_seed(seed))
    image_ids = [dataset.records[i].image_id for i in indices]
    print(f'Micro-overfit on the same six train images: {", ".join(image_ids)}', flush=True)
    history = []
    training_times = []
    for epoch in range(config['epochs'] + 1):
        if epoch:
            step = run_epoch(model, train, criterion, device, amp, optimizer=optimizer, scaler=scaler)
            training_times.append(step)
        if epoch == 0 or epoch == config['epochs'] or epoch % 10 == 0:
            with PixelEvaluation(output) as pixels:
                result = run_epoch(model, evaluation, criterion, device, amp, pixel_evaluation=pixels)
                threshold, pixel, _ = pixels.summarize()
            row = dict(epoch=epoch, bce=result['loss'], image_ap=result['image_ap'], pixel_ap=pixel['average_precision'],
                       mean_positive_dice=pixel['mean_positive_dice'], pixel_threshold=threshold)
            history.append(row)
            write_csv(output / 'history.csv', history)
            print(json.dumps(row), flush=True)

    first, last = history[0], history[-1]
    passed = last['bce'] < first['bce'] and last['mean_positive_dice'] > first['mean_positive_dice']
    timings = training_times[1:] or training_times
    summary = dict(passed=passed, images=image_ids, positives=4, initial=first, final=last,
                   batch_ms_mean_after_first_epoch=float(np.mean([entry['mean_batch_ms'] for entry in timings])),
                   peak_allocated_mib=max(entry.get('peak_allocated_mib', 0) for entry in training_times),
                   peak_reserved_mib=max(entry.get('peak_reserved_mib', 0) for entry in training_times))
    write_json(output / 'summary.json', summary)
    if not passed:
        raise RuntimeError('Micro-overfit did not improve both BCE and positive Dice')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('micro', 'train'))
    parser.add_argument('--root', type=Path, default=Path('data/raw/KolektorSDD2'))
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/data/split_manifest.csv'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--base-channels', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42, help='Initialization and data-loader seed (split stays frozen)')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--loss', choices=tuple(LOSS_NAMES), default='bce')
    parser.add_argument('--milestone', type=int, action='append', default=[], help='Keep the best checkpoint up to this epoch')
    add_photometric_arguments(parser)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be in [0, 2**32)')
    epochs = args.epochs if args.epochs is not None else (50 if args.phase == 'micro' else 5)
    if min(epochs, args.batch_size, args.base_channels) < 1 or (args.phase == 'micro' and args.resume):
        parser.error('Epochs, batch size and channels must be positive. Resume is available for train only.')
    milestones = sorted(set(args.milestone))
    if any(epoch < 1 or epoch >= epochs for epoch in milestones) or (args.phase == 'micro' and (milestones or args.loss != 'bce')):
        parser.error('Milestones must precede the last epoch. Micro-overfit uses BCE only.')
    if args.photometric_augmentation and (args.phase != 'train' or args.loss != 'bce'):
        parser.error('E5a uses photometric augmentation with BCE training')
    try:
        augmentation = photometric_from_args(args)
    except ValueError as error:
        parser.error(str(error))
    if args.output.exists():
        parser.error(f'Run directory already exists: {args.output}')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Use a CUDA-enabled PyTorch environment or explicitly choose --device cpu.')

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    seed_everything(args.seed)
    amp = device.type == 'cuda' and not args.no_amp
    print('Verifying the frozen manifest and official train pairs.', flush=True)
    start = perf_counter()
    train, validation = create_dataloaders(args.root, args.manifest, batch_size=args.batch_size, num_workers=0, seed=args.seed,
                                           train_native_transform=augmentation)
    integrity_seconds = perf_counter() - start
    model, optimizer, scaler, criterion = make_training_objects(device, args.base_channels, amp, loss=args.loss)
    experiment = {'bce': 'E1', 'bce_dice': 'E2', 'focal': 'E3'}[args.loss]
    if augmentation is not None:
        experiment = 'E5a'
    config = dict(phase=args.phase, epochs=epochs, amp=amp, resumed_from=str(args.resume) if args.resume else None,
                  experiment=experiment, milestone_epochs=milestones, seeded_model_sha256=model_sha256(model),
                  loss_parameters={'bce': {}, 'bce_dice': {'bce_weight': .5, 'dice_weight': .5, 'dice_smooth': 1.0},
                                   'focal': {'gamma': 2.0, 'alpha': None}}[args.loss],
                  root=str(args.root), manifest=str(args.manifest), integrity_seconds=integrity_seconds,
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  environment=dict(python=platform.python_version(), platform=platform.platform(),
                                   torch=str(torch.__version__), cuda=torch.version.cuda,
                                   gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None),
                  training=dict(seed=args.seed, base_channels=args.base_channels, batch_size=args.batch_size, device=args.device,
                                amp=amp, num_workers=0, augmentations=augmentation.config() if augmentation else False,
                                optimizer='AdamW', loss=LOSS_NAMES[args.loss],
                                lr=1e-3, weight_decay=1e-4, cpu_threads=2, memory_format='channels_last',
                                cudnn_deterministic=True, cudnn_benchmark=False, manifest_sha256=FROZEN_MANIFEST_SHA256))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'config.json', config)
    if args.phase == 'micro':
        micro_overfit(args.output, train.dataset, model, optimizer, scaler, criterion, device, config)
        return

    loaders = {'train': train, 'validation': validation}
    history, best_epoch, best_ap = fit(args.output, loaders, model, optimizer, scaler, criterion, device, config,
                                     resume=args.resume, milestones=milestones)
    from scripts.unet_reporting import evaluate_best

    evaluate_best(args.output, model, validation, criterion, device, amp, history, best_epoch, best_ap,
                  experiment=experiment, loss_name=LOSS_NAMES[args.loss])
    for epoch in milestones:
        prefix = history[:epoch]
        best = max(prefix, key=lambda row: row['validation_image_ap'])
        evaluate_best(args.output / f'at_{epoch:02d}', model, validation, criterion, device, amp, prefix,
                      best['epoch'], best['validation_image_ap'], experiment=experiment, loss_name=LOSS_NAMES[args.loss])


if __name__ == '__main__':
    main()
