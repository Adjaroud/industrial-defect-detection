"""Check the frozen split and decoded training data before creating loaders."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

from scripts.audit_dataset import inspect_pair

# Keep the approved checksum independent of the local CSV and summary.
FROZEN_MANIFEST_SHA256 = '31d51c549418c57446ba01e5bc96cf5874f199a3df0369df46dbfaab1e86037e'


def read_verified_manifest(
    manifest: str | Path, *, expected_sha256: str = FROZEN_MANIFEST_SHA256,
) -> tuple[dict[str, str], ...]:
    """Check the exact CSV bytes, then parse those same bytes."""
    payload = Path(manifest).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected_sha256.lower():
        raise ValueError(f'Manifest SHA-256 mismatch for {manifest}: expected {expected_sha256}, got {digest}')
    return tuple(csv.DictReader(io.StringIO(payload.decode('utf-8'), newline='')))


def manifest_pair_names(row):
    image_id, image, mask = row['image_id'], row['image'], row['mask']
    if (any('/' in name or '\\' in name or Path(name).name != name or Path(name).suffix.lower() != '.png'
            for name in (image, mask))
            or Path(image).stem != image_id or Path(mask).stem.casefold() != f'{image_id}_gt'.casefold()):
        raise ValueError(f'Invalid PNG pair for {image_id}: {image!r}, {mask!r}')
    return image, mask


def verify_data_integrity(
    root: str | Path, manifest: str | Path, *, expected_sha256: str = FROZEN_MANIFEST_SHA256,
) -> tuple[dict[str, str], ...]:
    """Verify each listed pair under official train and return the checked CSV rows."""
    rows = read_verified_manifest(manifest, expected_sha256=expected_sha256)
    if not rows:
        raise ValueError(f'Manifest contains no records: {manifest}')
    train_dir = Path(root) / 'train'
    for row in rows:
        image, mask = manifest_pair_names(row)
        try:
            observed = inspect_pair(train_dir / image, train_dir / mask)
        except (OSError, ValueError) as error:
            raise ValueError(f"Integrity check failed for {row['image_id']} ({image}, {mask}): {error}") from error
        for kind, name in (('image', image), ('mask', mask)):
            key = f'{kind}_sha256'
            if observed[key] != row[key]:
                raise ValueError(f'{kind.capitalize()} SHA-256 mismatch for {train_dir / name}')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/raw/KolektorSDD2'))
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/data/split_manifest.csv'))
    parser.add_argument('--expected-sha256', default=FROZEN_MANIFEST_SHA256)
    args = parser.parse_args()
    try:
        rows = verify_data_integrity(args.root, args.manifest, expected_sha256=args.expected_sha256)
    except (OSError, ValueError) as error:
        parser.exit(1, f'Integrity check failed: {error}\n')
    print(f'Verified manifest and {len(rows)} image/mask pairs from the official train directory.')


if __name__ == '__main__':
    main()
