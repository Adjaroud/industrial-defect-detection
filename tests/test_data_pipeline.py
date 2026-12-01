import csv
import hashlib
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import RandomSampler, SequentialSampler

from defectvision import integrity
from defectvision.data import PADDED_SIZE, KolektorDataset, RandomHorizontalFlip, create_dataloaders
from defectvision.reproducibility import seed_everything
from defectvision.split import connected_groups, stratified_split
from scripts.audit_dataset import inspect_pair


@pytest.fixture
def tiny_dataset(tmp_path):
    train = tmp_path / 'train'
    train.mkdir()
    rgb = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3) * 7
    gray = rgb[:, :, 1].copy()
    mask = np.zeros((3, 4), dtype=np.uint8)
    mask[0, 1] = 255
    rows = []
    for image_id, split, pixels, annotation in (
        ('a', 'train', rgb, mask), ('b', 'validation', gray, mask // 255),
        ('c', 'train', rgb + 1, mask), ('d', 'train', rgb + 2, mask), ('e', 'train', rgb + 3, mask),
    ):
        image, annotation_name = f'{image_id}.png', f'{image_id}_GT.png'
        Image.fromarray(pixels).save(train / image)
        Image.fromarray(annotation).save(train / annotation_name)
        rows.append(dict(split=split, group_id=image_id, image_id=image_id,
                         **inspect_pair(train / image, train / annotation_name)))
    manifest = tmp_path / 'split.csv'
    with manifest.open('w', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path, manifest, rgb, gray, mask


def test_grouped_split_is_disjoint_stratified_and_reproducible():
    labels = {f'{group}-{i}': int(i == 0) for group in 'abc' for i in range(3)}
    groups = {image_id: image_id[0] for image_id in labels}
    first = stratified_split(labels, groups, seed=42, validation_fraction=1 / 3)
    reversed_labels = dict(reversed(list(labels.items())))
    assert first == stratified_split(reversed_labels, groups, seed=42, validation_fraction=1 / 3)
    train, validation = first
    assert len(validation) == 3
    assert sum(labels[image_id] for image_id in validation) == 1
    assert set(train).isdisjoint(validation)
    assert set(train) | set(validation) == set(labels)
    assert {groups[i] for i in train}.isdisjoint(groups[i] for i in validation)


def test_grouped_split_keeps_groups_when_target_is_unattainable():
    labels = dict(a=1, b=0, c=1, d=0)
    groups = dict(a='ab', b='ab', c='cd', d='cd')
    train, validation = stratified_split(labels, groups)
    assert len(train) == len(validation) == 2
    assert {groups[i] for i in train}.isdisjoint(groups[i] for i in validation)


def test_duplicate_and_supplied_groups_merge_transitively():
    rows = [dict(image_id=i, image_sha256=digest) for i, digest in [('a', 'x'), ('b', 'x'), ('c', 'y'), ('d', 'z')]]
    assert connected_groups(rows, {'b': 'item', 'c': 'item'}) == dict(a='a', b='a', c='a', d='d')


@pytest.mark.parametrize('split,channels', [('train', 3), ('validation', 1)])
def test_native_channels_binary_mask_and_padding(tiny_dataset, split, channels):
    root, manifest, rgb, gray, mask = tiny_dataset
    dataset = KolektorDataset(root, manifest, split, padded_size=(5, 7))
    sample = dataset[0]
    native = rgb.transpose(2, 0, 1) if channels == 3 else gray[None]
    assert sample['image'].shape == (channels, 5, 7)
    assert sample['mask'].shape == sample['valid_mask'].shape == (1, 5, 7)
    assert all(sample[key].dtype == torch.float32 for key in ('image', 'mask', 'valid_mask'))
    torch.testing.assert_close(sample['image'][:, :3, :4], torch.tensor(native, dtype=torch.float32) / 255)
    assert torch.equal(sample['mask'][0, :3, :4], torch.tensor(mask != 0, dtype=torch.float32))
    assert set(sample['mask'].unique().tolist()) == {0, 1}
    valid = torch.zeros(1, 5, 7)
    valid[:, :3, :4] = 1
    assert torch.equal(sample['valid_mask'], valid)
    assert not sample['image'][:, valid[0] == 0].any()
    assert not sample['mask'][valid == 0].any()
    assert sample['positive'] == 1


def test_horizontal_flip_uses_one_decision_for_the_triplet(tiny_dataset):
    root, manifest, *_ = tiny_dataset
    original = KolektorDataset(root, manifest, 'train', padded_size=(5, 7))[0]
    for probability in (0, 1):
        dataset = KolektorDataset(root, manifest, 'train', padded_size=(5, 7),
                                  transform=RandomHorizontalFlip(probability))
        transformed = dataset[0]
        for key in ('image', 'mask', 'valid_mask'):
            expected = original[key].flip(-1) if probability else original[key]
            assert torch.equal(transformed[key], expected)
        assert torch.all(transformed['mask'] <= transformed['valid_mask'])


def test_rejects_nonbinary_mask_and_image_larger_than_target(tiny_dataset):
    root, manifest, _, _, mask = tiny_dataset
    with pytest.raises(ValueError, match='cannot be padded'):
        KolektorDataset(root, manifest, 'train', padded_size=(2, 4))
    mask[0, 0] = 128
    Image.fromarray(mask).save(root / 'train' / 'a_GT.png')
    with pytest.raises(ValueError, match='expected a binary mask'):
        KolektorDataset(root, manifest, 'train')[0]


def test_preflight_rejects_image_edit_with_same_dimensions(tiny_dataset):
    root, manifest, rgb, *_ = tiny_dataset
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    rgb[0, 0, 0] += 1
    Image.fromarray(rgb).save(root / 'train' / 'a.png')
    with pytest.raises(ValueError, match=r'Image SHA-256 mismatch .*a\.png'):
        create_dataloaders(root, manifest, manifest_sha256=digest)


def test_preflight_rejects_mask_edit_with_same_positive_label_and_area(tiny_dataset):
    root, manifest, _, _, mask = tiny_dataset
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    shifted_mask = np.roll(mask // 255, 1, axis=1)
    Image.fromarray(shifted_mask).save(root / 'train' / 'b_GT.png')
    with pytest.raises(ValueError, match=r'Mask SHA-256 mismatch .*b_GT\.png'):
        create_dataloaders(root, manifest, manifest_sha256=digest)


def test_preflight_accepts_alternate_binary_mask_encoding(tiny_dataset):
    root, manifest, _, _, mask = tiny_dataset
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    Image.fromarray(mask // 255).save(root / 'train' / 'a_GT.png')
    assert len(integrity.verify_data_integrity(root, manifest, expected_sha256=digest)) == 5


def test_seed_everything_replays_python_numpy_and_torch():
    def sample_rngs(seed):
        seed_everything(seed)
        samples = (random.random(), np.random.rand(), torch.rand(3).tolist())
        if torch.cuda.is_available():
            samples += (torch.rand(3, device='cuda').tolist(),)
        return samples

    assert sample_rngs(42) == sample_rngs(42)
    assert sample_rngs(42) != sample_rngs(43)


def test_shuffle_and_augmentations_replay_without_rehashing(tiny_dataset, monkeypatch):
    root, manifest, *_ = tiny_dataset
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    checked_pairs = []

    def record_check(image, mask):
        checked_pairs.append(image.name)
        return inspect_pair(image, mask)

    monkeypatch.setattr(integrity, 'inspect_pair', record_check)

    def run(seed):
        seed_everything(seed)
        train, _ = create_dataloaders(
            root, manifest, seed=seed, manifest_sha256=digest,
            train_transform=RandomHorizontalFlip(0.5), num_workers=0,
        )
        # A horizontal flip moves the left edge of the valid rectangle into the padding.
        return [
            [(image_id, not bool(valid[0, 0, 0])) for batch in train
             for image_id, valid in zip(batch['image_id'], batch['valid_mask'])]
            for _ in range(2)
        ]

    first = run(42)
    assert first == run(42)
    assert [image_id for image_id, _ in first[0]] != ['a', 'c', 'd', 'e']
    assert {flipped for epoch in first for _, flipped in epoch} == {False, True}
    assert checked_pairs == ['a.png', 'b.png', 'c.png', 'd.png', 'e.png'] * 2


@pytest.fixture(scope='module')
def real_paths():
    workspace = Path(__file__).resolve().parents[1]
    root = workspace / 'data' / 'raw' / 'KolektorSDD2'
    manifest = workspace / 'artifacts' / 'data' / 'split_manifest.csv'
    if not (root / 'train').is_dir():
        pytest.skip('Official KolektorSDD2 train is required for the real-data checks')
    assert manifest.exists(), 'Run python -m scripts.prepare_kolektor before the real-data checks'
    return root, manifest


def test_real_batch_from_each_loader(real_paths):
    train, validation = create_dataloaders(*real_paths)
    assert isinstance(train.sampler, RandomSampler)
    assert isinstance(validation.sampler, SequentialSampler)
    assert train.dataset.transform is validation.dataset.transform is None
    for loader in (train, validation):
        assert loader.batch_size == 2 and loader.num_workers == 0
        batch = next(iter(loader))
        assert batch['image'].shape == (2, 3, *PADDED_SIZE)
        assert batch['mask'].shape == batch['valid_mask'].shape == (2, 1, *PADDED_SIZE)
        for key in ('image', 'mask', 'valid_mask'):
            assert batch[key].dtype == torch.float32
        assert torch.all((0 <= batch['image']) & (batch['image'] <= 1))
        for key in ('mask', 'valid_mask'):
            assert torch.all((batch[key] == 0) | (batch[key] == 1))
        assert torch.all(batch['mask'] <= batch['valid_mask'])
        assert torch.equal(batch['mask'].flatten(1).any(dim=1), batch['positive'].bool())
    assert batch['image_id'] == [record.image_id for record in validation.dataset.records[:2]]
