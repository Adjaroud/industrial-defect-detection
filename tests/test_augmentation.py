import csv
from hashlib import sha256

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from defectvision.augmentation import PhotometricAugmentation
from defectvision.data import KolektorDataset, create_dataloaders
from defectvision.training import prepare_training
from scripts.audit_dataset import inspect_pair
from scripts.train_unet import fit


@pytest.fixture
def photo_data(tmp_path):
    train = tmp_path / 'train'
    train.mkdir()
    rows = []
    for i, image_id in enumerate(('a', 'b', 'c', 'd')):
        positive = i % 2 == 0
        pixels = np.full((29, 27, 3), 100 + 10 * i, dtype=np.uint8)
        mask = np.zeros(pixels.shape[:2], dtype=np.uint8)
        if positive:
            mask[8:12, 4:8] = 255
        image, target = train / f'{image_id}.png', train / f'{image_id}_GT.png'
        Image.fromarray(pixels).save(image)
        Image.fromarray(mask).save(target)
        rows.append(dict(split='train' if i < 2 else 'validation', image_id=image_id, group_id=image_id,
                         **inspect_pair(image, target)))
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path, manifest


def test_seeded_noise_replays_and_changes_between_epochs_at_identical_sigma():
    policy = PhotometricAugmentation(clean_probability=0, noise=(15, 15), blur=(0, 0),
                                     brightness=(1, 1), contrast=(1, 1))
    pixels = np.full((29, 27, 3), 127, dtype=np.uint8)
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    samples = [policy(pixels, 'a', epoch) for epoch in range(1, 21)]
    noisy = [sample for sample in samples if not np.array_equal(sample, pixels)]
    assert len(noisy) >= 2 and not np.array_equal(noisy[0], noisy[1])
    for epoch in reversed(range(1, 21)):
        np.testing.assert_array_equal(policy(pixels, 'a', epoch), samples[epoch - 1])
    after = np.random.get_state()
    np.testing.assert_array_equal(after[1], np_state[1])
    assert after[2:] == np_state[2:] and torch.equal(torch.get_rng_state(), torch_state)
    np.testing.assert_array_equal(pixels, np.full_like(pixels, 127))


def test_loader_augments_only_native_train_pixels_without_changing_shuffle(photo_data):
    root, manifest = photo_data
    digest = sha256(manifest.read_bytes()).hexdigest()

    def darken(pixels, image_id, epoch):
        assert pixels.shape == (29, 27, 3) and pixels.dtype == np.uint8 and image_id in ('a', 'b')
        assert epoch == 3
        return pixels // 2

    clean, clean_validation = create_dataloaders(root, manifest, batch_size=1, manifest_sha256=digest)
    augmented, validation = create_dataloaders(root, manifest, batch_size=1, manifest_sha256=digest,
                                              train_native_transform=darken)
    augmented.dataset.set_epoch(3)
    for plain, changed in zip(clean, augmented, strict=True):
        assert plain['image_id'] == changed['image_id']
        for key in ('mask', 'positive', 'valid_mask'):
            assert torch.equal(plain[key], changed[key])
        torch.testing.assert_close(changed['image'], plain['image'] / 2)
        assert not changed['image'].masked_select(~changed['valid_mask'].bool()).any()
    for plain, unchanged in zip(clean_validation, validation, strict=True):
        assert torch.equal(plain['image'], unchanged['image'])
    with pytest.raises(ValueError, match='training only'):
        KolektorDataset(root, manifest, 'validation', native_transform=darken)


def test_augmented_resume_replays_epoch_sampling_and_model_updates(photo_data, tmp_path):
    root, manifest = photo_data
    policy = PhotometricAugmentation(clean_probability=0.)
    device = torch.device('cpu')

    def objects(seen):
        torch.manual_seed(42)

        def remember(pixels, image_id, epoch):
            image = policy(pixels, image_id, epoch)
            seen.append((epoch, image_id, sha256(image.tobytes()).hexdigest()))
            return image

        train = KolektorDataset(root, manifest, 'train', padded_size=(32, 32), native_transform=remember)
        val = KolektorDataset(root, manifest, 'validation', padded_size=(32, 32))
        loaders = dict(train=DataLoader(train, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(42)),
                       validation=DataLoader(val, batch_size=2, generator=torch.Generator().manual_seed(42)))
        return loaders, *prepare_training(torch.nn.Conv2d(3, 1, 1), device, False), device

    first, resumed, full = [tmp_path / name for name in ('first', 'resumed', 'full')]
    for path in (first, resumed, full):
        path.mkdir()
    config = dict(epochs=1, amp=False, training=dict(device='cpu', augmentations=policy.config()))
    threads = torch.get_num_threads()
    initial_seen, resumed_seen, full_seen = [], [], []
    try:
        torch.set_num_threads(2)
        fit(first, *objects(initial_seen), config)
        config = dict(config, epochs=3)
        fit(resumed, *objects(resumed_seen), config, resume=first / 'last.pt')
        fit(full, *objects(full_seen), config)
    finally:
        torch.set_num_threads(threads)
    assert [entry[0] for entry in full_seen] == [1, 1, 2, 2, 3, 3]
    assert initial_seen + resumed_seen == full_seen
    actual, expected = [torch.load(path / 'last.pt', weights_only=True) for path in (resumed, full)]
    assert actual['epoch'] == expected['epoch'] == 3
    for key in ('train_order_sha256', 'train_loss', 'validation_image_ap'):
        assert [r[key] for r in actual['history']] == [r[key] for r in expected['history']]
    for key, tensor in expected['model'].items():
        assert torch.equal(actual['model'][key], tensor)
    for split in ('train', 'validation'):
        assert torch.equal(actual['rng']['loaders'][split], expected['rng']['loaders'][split])
