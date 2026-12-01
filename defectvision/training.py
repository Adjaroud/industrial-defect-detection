"""Shared E1 epoch loop, optimizer setup and restart state."""

import csv
import json
import math
import random
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from defectvision.losses import make_loss
from defectvision.models.unet import UNet


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def make_training_objects(device, base_channels, amp, lr=1e-3, weight_decay=1e-4, *, loss='bce'):
    return prepare_training(UNet(base_channels), device, amp, lr, weight_decay, loss=loss)


def prepare_training(model, device, amp, lr=1e-3, weight_decay=1e-4, *, loss='bce'):
    model = model.to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    return model, optimizer, scaler, make_loss(loss)


def model_sha256(model):
    digest = sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode('utf-8'))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def forward_batch(model, batch, device, amp):
    image = batch['image'].to(device, memory_format=torch.channels_last)
    target = batch['mask'].to(device)
    valid = batch['valid_mask'].to(device=device, dtype=torch.bool)
    with torch.autocast(device.type, dtype=getattr(model, 'amp_dtype', torch.float16), enabled=amp):
        logits = model(image)
    return logits, target, valid


def run_epoch(model, loader, criterion, device, amp, *, optimizer=None, scaler=None, pixel_evaluation=None, progress_every=0):
    training = optimizer is not None
    model.train(training)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    weighted_loss = 0.0
    pixel_count = 0
    ids, scores, labels, timings = [], [], [], []
    started = tick = perf_counter()
    with (torch.enable_grad() if training else torch.inference_mode()):
        for step, batch in enumerate(loader, 1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, target, valid = forward_batch(model, batch, device, amp)
            # Loss operations run in float32 even when the model ran under AMP.
            loss = criterion(logits.float(), target, valid)
            ids.extend(batch['image_id'])
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                probabilities = logits.float().sigmoid()
                image_scores = probabilities.masked_fill(~valid, -torch.inf).flatten(1).amax(dim=1)
                scores.extend(image_scores.cpu().tolist())
                labels.extend(batch['positive'].tolist())
                if pixel_evaluation is not None:
                    pixel_evaluation.add(probabilities.cpu().numpy(), batch['mask'].numpy(), batch['valid_mask'].numpy())

            count = int(torch.count_nonzero(batch['valid_mask']))
            batch_loss = float(loss.item())
            if not math.isfinite(batch_loss):
                raise FloatingPointError(f'Non-finite loss at batch {step}')
            weighted_loss += batch_loss * count
            pixel_count += count
            now = perf_counter()
            timings.append((now - tick) * 1000)
            tick = now
            if progress_every and step % progress_every == 0:
                print(f'  batch {step}/{len(loader)} | loss {weighted_loss / pixel_count:.6f} | {now-started:.1f} s', flush=True)

    if not pixel_count:
        raise ValueError('Epoch requires at least one valid pixel')
    result = dict(loss=weighted_loss / pixel_count, seconds=perf_counter() - started,
                  batches=len(timings), mean_batch_ms=float(np.mean(timings)),
                  median_batch_ms=float(np.median(timings)), p95_batch_ms=float(np.percentile(timings, 95)))
    if device.type == 'cuda':
        result.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
    if training:
        result['order_sha256'] = sha256('\n'.join(ids).encode('utf-8')).hexdigest()
    else:
        ap = float(average_precision_score(labels, scores)) if any(labels) else 0.0
        result.update(image_ap=ap, image_ids=ids, image_scores=scores, image_labels=labels)
    return result


def rng_state(loaders, device):
    algorithm, keys, index, has_gauss, cached_gaussian = np.random.get_state()
    return dict(python=random.getstate(), numpy=(algorithm, keys.tolist(), index, has_gauss, cached_gaussian),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                loaders={key: loader.generator.get_state() for key, loader in loaders.items()})


def restore_rng(state, loaders, device):
    random.setstate(state['python'])
    algorithm, keys, index, has_gauss, cached_gaussian = state['numpy']
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), index, has_gauss, cached_gaussian))
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all(state['cuda'])
    for key, loader in loaders.items():
        loader.generator.set_state(state['loaders'][key])


def save_checkpoint(path, *, model, optimizer, scaler, loaders, device, config, history, best_epoch, best_ap):
    checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                      rng=rng_state(loaders, device), config=config, history=history, epoch=history[-1]['epoch'],
                      best_epoch=best_epoch, best_ap=best_ap)
    temp = Path(path).with_suffix('.partial')
    torch.save(checkpoint, temp)
    temp.replace(path)


def load_checkpoint(path, *, model, optimizer, scaler, loaders, device):
    checkpoint = torch.load(path, weights_only=True, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    scaler.load_state_dict(checkpoint['scaler'])
    restore_rng(checkpoint['rng'], loaders, device)
    return checkpoint
