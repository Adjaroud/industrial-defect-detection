"""Read and validate the official training split only; never infer missing masks."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

EXPECTED = (2331, 246, 2085)


def decode_pair(image_path: Path, mask_path: Path):
    """Decode a native RGB image and validate its binary annotation."""
    with Image.open(image_path) as image:
        pixels = np.asarray(image.convert('RGB'))
    with Image.open(mask_path) as annotation:
        mask = np.asarray(annotation)
    if mask.ndim != 2 or mask.shape != pixels.shape[:2]:
        raise ValueError(f'Unexpected mask format or dimensions: {mask_path.name}, {mask.shape}, image={pixels.shape}')
    values = set(np.unique(mask).tolist())
    if not (values <= {0, 1} or values <= {0, 255}):
        raise ValueError(f'Nonbinary mask {mask_path.name}: {sorted(values)[:20]}')
    return pixels, mask > 0


def describe_pair(image_path: Path, mask_path: Path, pixels, mask) -> dict:
    """Fingerprint the same decoded RGB and binary pixels that will be evaluated."""
    height, width = mask.shape
    count = int(np.count_nonzero(mask))
    return dict(
        image=image_path.name, mask=mask_path.name, height=height, width=width,
        positive=int(count > 0), defect_pixels=count, defect_fraction=count / (height * width),
        image_sha256=hashlib.sha256(f'{height}x{width}:RGB:'.encode() + pixels.tobytes()).hexdigest(),
        mask_sha256=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
    )


def inspect_pair(image_path: Path, mask_path: Path) -> dict:
    """Validate a PNG pair and fingerprint its decoded RGB and binary pixels."""
    return describe_pair(image_path, mask_path, *decode_pair(image_path, mask_path))


def audit(train: Path, expected=EXPECTED):
    if not train.is_dir():
        raise ValueError(f"Missing training directory: {train}")
    paths = sorted(p for p in train.iterdir() if p.is_file() and p.suffix.lower() == '.png')
    images = [p for p in paths if not p.stem.lower().endswith('_gt')]
    masks = {p.stem[:-3].casefold(): p for p in paths if p.stem.lower().endswith('_gt')}
    image_keys = {p.stem.casefold() for p in images}
    if len(image_keys) != len(images) or len(masks) != len(paths)-len(images):
        raise ValueError('Ambiguous image or mask names')
    missing = image_keys - masks.keys()
    orphan = masks.keys() - image_keys
    if missing or orphan:
        raise ValueError(f'Missing masks: {sorted(missing)[:10]}; orphan masks: {sorted(orphan)[:10]}')
    if not images:
        raise ValueError('No paired PNG images found; verify original archive layout')
    rows = []
    hashes = defaultdict(list)
    for image in images:
        row = inspect_pair(image, masks[image.stem.casefold()])
        hashes[row['image_sha256']].append((row['image'], row['mask_sha256']))
        rows.append(row)
    positive = sum(r['positive'] for r in rows)
    counts = (len(rows), positive, len(rows)-positive)
    if expected is not None and counts != expected:
        raise ValueError(f'Observed (total, positive, negative)={counts}; expected={expected}. Investigate before splitting.')
    duplicates = [entries for entries in hashes.values() if len(entries)>1]
    conflicts = [entries for entries in duplicates if len({x[1] for x in entries})>1]
    if conflicts:
        raise ValueError(f'Identical decoded images have conflicting masks: {conflicts[:3]}')
    fractions = [r['defect_fraction'] for r in rows if r['positive']]
    summary = dict(total=counts[0], positive=counts[1], negative=counts[2], positive_fraction=positive/len(rows), foreground_fraction=sum(r['defect_pixels'] for r in rows)/sum(r['height']*r['width'] for r in rows), sizes={f'{h}x{w}':n for (h,w),n in Counter((r['height'],r['width']) for r in rows).items()}, positive_area_fraction_quantiles=dict(zip(['min','q25','median','q75','max'],np.quantile(fractions,[0,.25,.5,.75,1]).tolist())) if fractions else None, exact_duplicate_groups=[[x[0] for x in group] for group in duplicates], note='Official training split only. No claim of independence by physical item. Inspect near-duplicates and available group IDs before splitting.')
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('artifacts/audit'))
    args = parser.parse_args()
    try:
        rows, summary = audit(args.root / 'train')
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Audit failed: {exc}\n')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'train_manifest.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
