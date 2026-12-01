"""PyTorch input pipeline for the frozen KolektorSDD2 train/validation split."""

import csv
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from defectvision.integrity import FROZEN_MANIFEST_SHA256, manifest_pair_names, verify_data_integrity

PADDED_SIZE = (672, 256)  # (height, width)
JointTransform = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]
NativeTransform = Callable[[np.ndarray, str, int], np.ndarray]


@dataclass(frozen=True)
class _Record:
    image_id: str
    image: str
    mask: str
    height: int
    width: int
    positive: int
    defect_fraction: float


class RandomHorizontalFlip:
    """Draw one flip decision and apply it to every aligned tensor."""

    def __init__(self, probability: float = 0.5):
        if not 0 <= probability <= 1:
            raise ValueError('Flip probability must be in [0, 1]')
        self.probability = probability

    def __call__(self, image, mask, valid_mask):
        if torch.rand(()).item() < self.probability:
            return image.flip(-1), mask.flip(-1), valid_mask.flip(-1)
        return image, mask, valid_mask


class KolektorDataset(Dataset):
    """Read a manifest partition from the official train folder and pad each sample."""

    def __init__(
        self,
        root: str | Path,
        manifest: str | Path | Sequence[dict[str, str]],
        split: str,
        *,
        transform: JointTransform | None = None,
        native_transform: NativeTransform | None = None,
        padded_size: tuple[int, int] = PADDED_SIZE,
    ):
        if split not in {'train', 'validation'}:
            raise ValueError('Choose train or validation from the frozen official-train manifest')
        if len(padded_size) != 2 or min(padded_size) <= 0:
            raise ValueError('padded_size must contain a positive height and width')
        if native_transform is not None and split != 'train':
            raise ValueError('Native augmentation is available for training only')
        self.train_dir = Path(root) / 'train'
        self.transform = transform
        self.native_transform = native_transform
        self.epoch = 1
        self.padded_size = padded_size
        if isinstance(manifest, (str, Path)):
            with Path(manifest).open(newline='', encoding='utf-8') as source:
                self.records = self._read_records(csv.DictReader(source), split)
        else:
            self.records = self._read_records(manifest, split)

    def _read_records(self, rows, split):
        records, seen, group_splits = [], set(), {}
        for row in rows:
            image_id, partition, group_id = row['image_id'], row['split'], row['group_id']
            if not image_id or image_id in seen or partition not in {'train', 'validation'}:
                raise ValueError(f'Invalid split or repeated image_id: {image_id!r}')
            if not group_id or group_splits.setdefault(group_id, partition) != partition:
                raise ValueError(f'Missing group ID or group spans both splits: {group_id!r}')
            seen.add(image_id)
            if partition != split:
                continue

            image, mask = manifest_pair_names(row)
            height, width = int(row['height']), int(row['width'])
            if not (0 < height <= self.padded_size[0] and 0 < width <= self.padded_size[1]):
                raise ValueError(f'{image_id}: {(height, width)} cannot be padded to {self.padded_size}')
            positive = int(row['positive'])
            if positive not in (0, 1):
                raise ValueError(f'{image_id}: expected a binary label')
            records.append(_Record(image_id, image, mask, height, width, positive, float(row['defect_fraction'])))
        if not records:
            raise ValueError(f'No images for split {split!r} in the manifest')
        return tuple(records)

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        if epoch < 1:
            raise ValueError('Epoch numbers start at 1')
        self.epoch = epoch

    def __getitem__(self, index):
        record = self.records[index]
        height, width = record.height, record.width
        with Image.open(self.train_dir / record.image) as source:
            if source.mode not in {'RGB', 'L'}:
                raise ValueError(f'{record.image}: unsupported native image mode {source.mode}')
            pixels = np.asarray(source)
        with Image.open(self.train_dir / record.mask) as source:
            raw_mask = np.asarray(source)

        if pixels.shape[:2] != (height, width) or raw_mask.shape != (height, width):
            raise ValueError(f'{record.image_id}: image or mask dimensions differ from the manifest')
        values = set(np.unique(raw_mask).tolist())
        if not (values <= {0, 1} or values <= {0, 255}):
            raise ValueError(f'{record.mask}: expected a binary mask, got {sorted(values)[:20]}')
        foreground = raw_mask != 0
        if bool(foreground.any()) != bool(record.positive):
            raise ValueError(f'{record.mask}: foreground does not match the manifest label')

        if self.native_transform is not None:
            augmented = self.native_transform(pixels, record.image_id, self.epoch)
            if augmented.dtype != pixels.dtype or augmented.shape != pixels.shape:
                raise ValueError('Native augmentation must preserve image shape and dtype')
            pixels = augmented
        channels = pixels[None, ...] if pixels.ndim == 2 else pixels.transpose(2, 0, 1)
        image = np.zeros((len(channels), *self.padded_size), dtype=np.float32)
        mask = np.zeros((1, *self.padded_size), dtype=np.float32)
        valid = np.zeros_like(mask)
        # Place the native pixels in the top-left rectangle. The remaining pixels stay zero.
        np.divide(channels, np.float32(255), out=image[:, :height, :width])
        mask[0, :height, :width] = foreground
        valid[0, :height, :width] = 1

        image, mask, valid = map(torch.from_numpy, (image, mask, valid))
        positive = record.positive
        if self.transform is not None:
            image, mask, valid = self.transform(image, mask, valid)
            positive = int(mask.any().item())
        return dict(image_id=record.image_id, image=image, mask=mask, valid_mask=valid, positive=positive)


def create_dataloaders(
    root: str | Path,
    manifest: str | Path,
    *,
    train_transform: JointTransform | None = None,
    train_native_transform: NativeTransform | None = None,
    batch_size: int = 2,
    num_workers: int = 0,
    seed: int = 42,
    manifest_sha256: str = FROZEN_MANIFEST_SHA256,
) -> tuple[DataLoader, DataLoader]:
    """Verify data once, then create shuffled training and ordered validation loaders."""
    rows = verify_data_integrity(root, manifest, expected_sha256=manifest_sha256)
    train = KolektorDataset(root, rows, 'train', transform=train_transform, native_transform=train_native_transform)
    validation = KolektorDataset(root, rows, 'validation')
    training_loader = DataLoader(
        train, batch_size=batch_size, num_workers=num_workers, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(
        validation, batch_size=batch_size, num_workers=num_workers, shuffle=False,
        generator=torch.Generator().manual_seed(seed),
    )
    return training_loader, validation_loader
