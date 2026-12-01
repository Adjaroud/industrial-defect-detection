import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from defectvision.data import create_dataloaders
from defectvision.evaluation import PixelEvaluation
from defectvision.losses import masked_bce
from defectvision.metrics import pixel_metrics
from defectvision.models.unet import UNet
from defectvision.reproducibility import seed_everything
from defectvision.training import make_training_objects
from scripts import train_unet
from scripts.audit_dataset import inspect_pair


@pytest.fixture(scope='module', autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_default_unet_shapes_and_parameter_count():
    model = UNet().eval()
    shapes = {}

    def register(name, module):
        module.register_forward_hook(lambda _module, args, result: shapes.update({name: (args[0].shape, result.shape)}))

    for i, block in enumerate(model.encoder):
        register(f'encoder{i}', block)
    register('bottleneck', model.bottleneck)
    for i, (up, block) in enumerate(zip(model.upconvs, model.decoder)):
        register(f'up{i}', up)
        register(f'decoder{i}', block)
    sizes = [(672, 256), (336, 128), (168, 64), (84, 32), (42, 16)]
    widths = [16, 32, 64, 128, 256]
    with torch.inference_mode():
        logits = model(torch.zeros(2, 3, 672, 256))
    assert logits.shape == (2, 1, 672, 256)
    assert sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) == 1_942_577
    for i, (channels, size) in enumerate(zip(widths[:4], sizes)):
        assert shapes[f'encoder{i}'][1] == (2, channels, *size)
    assert shapes['bottleneck'][1] == (2, 256, 42, 16)
    for i, (channels, size) in enumerate(zip(reversed(widths[:4]), reversed(sizes[:4]))):
        assert shapes[f'up{i}'][1] == (2, channels, *size)
        assert shapes[f'decoder{i}'] == ((2, 2 * channels, *size), (2, channels, *size))


def test_masked_bce_has_manual_value_and_zero_padding_gradient():
    logits = torch.tensor([0.0, math.log(3), float('nan')], requires_grad=True)
    targets, valid = torch.tensor([0.0, 1.0, float('inf')]), torch.tensor([1, 1, 0])
    criterion = masked_bce()
    loss = criterion(logits, targets, valid)
    assert loss.item() == pytest.approx((math.log(2) + math.log(4 / 3)) / 2)
    assert loss.item() == criterion(logits[:2], targets[:2], valid[:2]).item()
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([.25, -.125, 0.0]))
    blank = torch.rand(3, requires_grad=True)
    empty = criterion(blank, targets, torch.zeros_like(valid))
    empty.backward()
    assert empty.item() == 0 and torch.count_nonzero(blank.grad) == 0


def test_exact_pixel_metrics_match_e0_and_sklearn_at_all_candidate_thresholds(tmp_path):
    scores = np.array([[[[.8, .6, 1], [.4, .2, .9]]],
                       [[[.8, .6, 1], [.5, .1, .9]]],
                       [[[.8, .4, 1], [.6, .1, .9]]]], dtype=np.float32)
    targets = np.array([[[[1, 0, 1], [0, 0, 1]]], [[[0, 1, 1], [1, 0, 1]]], [[[0, 0, 1], [0, 0, 1]]]])
    valid = np.ones_like(targets, dtype=bool)
    valid[..., -1] = False
    with PixelEvaluation(tmp_path) as evaluation:
        evaluation.add(scores, targets, valid)
        threshold, result, curve = evaluation.summarize()
    expected_dice, expected_threshold = max(
        (pixel_metrics(scores, targets, valid, float(level))['mean_positive_dice'], float(level))
        for level in np.unique(scores[valid])
    )
    assert (result['mean_positive_dice'], threshold) == (expected_dice, expected_threshold)
    assert result == pytest.approx(pixel_metrics(scores, targets, valid, threshold))
    assert result['average_precision'] == pytest.approx(average_precision_score(targets[valid], scores[valid]))
    assert curve.positives + curve.negatives == valid.sum()


def _synthetic_objects():
    seed_everything(42)
    data = []
    for i in range(4):
        target = torch.zeros(1, 32, 32)
        if i % 2:
            target[:, 10:18, 10:18] = 1
        valid = torch.ones_like(target)
        valid[:, :, -4:] = 0
        data.append(dict(image=torch.rand(3, 32, 32), mask=target, valid_mask=valid, positive=i % 2, image_id=str(i)))
    loaders = {split: DataLoader(data, batch_size=2, shuffle=split == 'train', generator=torch.Generator().manual_seed(42))
               for split in ('train', 'validation')}
    device = torch.device('cpu')
    model, optimizer, scaler, criterion = make_training_objects(device, 4, amp=False)
    return loaders, model, optimizer, scaler, criterion, device


def test_synthetic_training_gradients_and_epoch_resume_match_uninterrupted(tmp_path):
    paths = {name: tmp_path / name for name in ('first', 'resumed', 'complete')}
    for path in paths.values():
        path.mkdir()
    one = dict(epochs=1, amp=False, training={'device': 'cpu'})
    two = dict(one, epochs=2)
    initial = _synthetic_objects()
    train_unet.fit(paths['first'], *initial, one)
    gradients = [p.grad for p in initial[1].parameters()]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient) for gradient in gradients)
    legacy = paths['first'] / 'last.pt'
    checkpoint = torch.load(legacy, weights_only=True)
    for entry in checkpoint['history']:
        entry['train_bce'] = entry.pop('train_loss')
        entry['validation_bce'] = entry.pop('validation_loss')
        entry.pop('train_order_sha256')
    torch.save(checkpoint, legacy)
    train_unet.fit(paths['resumed'], *_synthetic_objects(), two, resume=legacy)
    train_unet.fit(paths['complete'], *_synthetic_objects(), two)
    resumed, complete = [torch.load(paths[name] / 'last.pt', weights_only=True) for name in ('resumed', 'complete')]
    for name, tensor in complete['model'].items():
        torch.testing.assert_close(tensor, resumed['model'][name], rtol=0, atol=0)
    for split in ('train', 'validation'):
        assert torch.equal(complete['rng']['loaders'][split], resumed['rng']['loaders'][split])
    assert complete['rng']['python'] == resumed['rng']['python']
    assert complete['rng']['numpy'] == resumed['rng']['numpy']
    assert torch.equal(complete['rng']['torch'], resumed['rng']['torch'])
    assert resumed['epoch'] == complete['epoch'] == 2
    assert 'train_bce' not in resumed['history'][0]
    assert resumed['history'][0]['train_loss'] == checkpoint['history'][0]['train_bce']
    assert resumed['history'][1]['train_order_sha256'] == complete['history'][1]['train_order_sha256']


def test_train_entrypoint_verifies_once_and_stays_outside_official_test(tmp_path, monkeypatch):
    root = tmp_path / 'dataset'
    train, forbidden = root / 'train', root / 'test'
    train.mkdir(parents=True)
    forbidden.mkdir()
    (forbidden / 'trap.png').write_bytes(b'forbidden')
    rows = []
    for i in range(4):
        image, mask = train / f'{i}.png', train / f'{i}_GT.png'
        Image.new('RGB', (24, 32), (3, 40, 100 + i)).save(image)
        target = np.zeros((32, 24), dtype=np.uint8)
        if i % 2:
            target[8:12, 8:12] = 255
        Image.fromarray(target).save(mask)
        rows.append(dict(image_id=str(i), group_id=str(i), split='train' if i < 2 else 'validation',
                         **inspect_pair(image, mask)))
    manifest = tmp_path / 'split.csv'
    with manifest.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()

    original_open, original_iterdir = Image.open, Path.iterdir

    def guarded_open(file, *args, **kwargs):
        if isinstance(file, (Path, str)):
            assert not Path(file).is_relative_to(forbidden)
        return original_open(file, *args, **kwargs)

    def guarded_iterdir(path):
        assert not path.is_relative_to(forbidden)
        return original_iterdir(path)

    checked = []

    def make_loaders(*args, **kwargs):
        checked.append(digest)
        return create_dataloaders(*args, **kwargs, manifest_sha256=digest)

    monkeypatch.setattr(Image, 'open', guarded_open)
    monkeypatch.setattr(Path, 'iterdir', guarded_iterdir)
    monkeypatch.setattr(train_unet, 'create_dataloaders', make_loaders)
    output = tmp_path / 'run'
    monkeypatch.setattr(sys, 'argv', ['train_unet', 'train', '--root', str(root), '--manifest', str(manifest),
                                     '--output', str(output), '--device', 'cpu', '--base-channels', '2', '--epochs', '1'])
    train_unet.main()
    assert checked == [digest]
    metrics = json.loads((output / 'metrics.json').read_text(encoding='utf-8'))
    assert metrics['validation_valid_pixels'] == 2 * 32 * 24
    assert (output / 'best.pt').exists() and (output / 'last.pt').exists()
    with pytest.raises(SystemExit) as error:
        train_unet.main()
    assert error.value.code == 2
    assert checked == [digest]
