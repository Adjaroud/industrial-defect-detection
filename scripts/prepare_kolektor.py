"""Freeze a stratified train/validation manifest from the official training directory."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from defectvision.split import connected_groups, stratified_split
from scripts.audit_dataset import audit


def make_manifest(root, output, groups_file=None):
    audited, _ = audit(root / 'train')
    rows = [dict(image_id=Path(row['image']).stem, **row) for row in audited]
    labels = {row['image_id']: row['positive'] for row in rows}
    explicit_groups = {}
    groups_sha256 = None
    if groups_file is not None:
        raw_groups = groups_file.read_bytes()
        groups_sha256 = hashlib.sha256(raw_groups).hexdigest()
        reader = csv.DictReader(io.StringIO(raw_groups.decode('utf-8-sig')))
        if not {'image_id', 'group_id'} <= set(reader.fieldnames or []):
            raise ValueError(f'Expected image_id and group_id columns in {groups_file}')
        for row in reader:
            image_id = (row['image_id'] or '').strip()
            group_id = (row['group_id'] or '').strip()
            if image_id not in labels or image_id in explicit_groups or not group_id:
                raise ValueError(f'Invalid or repeated image/group in {groups_file}: {image_id!r}')
            explicit_groups[image_id] = group_id

    group_ids = connected_groups(rows, explicit_groups)
    seed, validation_fraction = 42, 0.2
    train, validation = stratified_split(labels, group_ids, seed=seed, validation_fraction=validation_fraction)
    validation_ids = set(validation)
    manifest_rows = [
        dict(split='validation' if row['image_id'] in validation_ids else 'train',
             group_id=group_ids[row['image_id']], **row)
        for row in rows
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(manifest_rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(manifest_rows)
    payload = buffer.getvalue().encode('utf-8')

    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'split_manifest.csv'
    if manifest_path.exists():
        if manifest_path.read_bytes() != payload:
            raise ValueError(f'Existing manifest differs: {manifest_path}. Choose a new output directory.')
    else:
        manifest_path.write_bytes(payload)

    counts = Counter(group_ids.values())
    summary = dict(
        source='official train only', seed=seed, requested_validation_fraction=validation_fraction,
        manifest_sha256=hashlib.sha256(payload).hexdigest(), supplied_groups_sha256=groups_sha256,
        groups=len(counts), groups_with_multiple_images=sum(n > 1 for n in counts.values()),
    )
    for name, ids in [('train', train), ('validation', validation)]:
        positive = sum(labels[image_id] for image_id in ids)
        summary[name] = dict(total=len(ids), positive=positive, negative=len(ids) - positive)
    (output / 'split_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/raw/KolektorSDD2'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/data'))
    parser.add_argument('--groups', type=Path, help='Optional CSV with image_id and group_id columns')
    args = parser.parse_args()
    print(json.dumps(make_manifest(args.root, args.output, args.groups), indent=2))


if __name__ == '__main__':
    main()
