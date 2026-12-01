"""Checks the frozen metadata without opening KolektorSDD2 images or masks."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

from defectvision.integrity import FROZEN_MANIFEST_SHA256, read_verified_manifest, verify_data_integrity
from defectvision.split import stratified_split

ARTIFACTS = Path(__file__).resolve().parents[1] / 'artifacts'


def test_frozen_manifest_has_no_overlap_and_reproduces_seed_42():
    manifest = ARTIFACTS / 'data' / 'split_manifest.csv'
    rows = read_verified_manifest(manifest)
    with (ARTIFACTS / 'audit' / 'train_manifest.csv').open(newline='', encoding='utf-8') as source:
        audited = list(csv.DictReader(source))
    assert [{key: row[key] for key in audited[0]} for row in rows] == audited

    labels = {row['image_id']: int(row['positive']) for row in rows}
    groups = {row['image_id']: row['group_id'] for row in rows}
    train = [row for row in rows if row['split'] == 'train']
    validation = [row for row in rows if row['split'] == 'validation']
    assert len(labels) == len(rows) == 2331
    assert (len(train), len(validation)) == (1865, 466)
    assert sum(int(row['positive']) for row in train) == 197
    assert sum(int(row['positive']) for row in validation) == 49
    for key in ('image_id', 'group_id', 'image_sha256'):
        assert {row[key] for row in train}.isdisjoint(row[key] for row in validation)
    assert stratified_split(labels, groups, seed=42) == tuple(
        sorted(row['image_id'] for row in partition) for partition in (train, validation)
    )
    summary = json.loads(manifest.with_name('split_summary.json').read_text(encoding='utf-8'))
    assert summary['manifest_sha256'] == FROZEN_MANIFEST_SHA256


def test_preflight_rejects_edited_manifest_even_if_local_summary_was_updated(tmp_path):
    original = (ARTIFACTS / 'data' / 'split_manifest.csv').read_bytes()
    edited = original.replace(b'\ntrain,', b'\nvalidation,', 1)
    assert edited != original
    manifest = tmp_path / 'split_manifest.csv'
    manifest.write_bytes(edited)
    manifest.with_name('split_summary.json').write_text(
        json.dumps({'manifest_sha256': hashlib.sha256(edited).hexdigest()}), encoding='utf-8',
    )
    with pytest.raises(ValueError, match='Manifest SHA-256 mismatch'):
        verify_data_integrity(tmp_path / 'no_raw_data', manifest)
