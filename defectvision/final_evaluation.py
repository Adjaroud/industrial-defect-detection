"""Audit and score the official holdout through an explicit, fixed-threshold pipeline."""

from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from defectvision.data import PADDED_SIZE
from defectvision.evaluation import PixelEvaluation
from defectvision.metrics import binary_curve, image_summary
from defectvision.robustness import FixedPixelMetrics
from scripts.audit_dataset import decode_pair, describe_pair

EXPECTED_TEST = (1004, 110, 894)
WILSON_Z = NormalDist().inv_cdf(.975)


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read_sealed_protocol(path, expected_sha256):
    from hashlib import sha256

    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != expected_sha256.lower():
        raise ValueError('Final protocol SHA-256 mismatch')
    return json.loads(payload)


def verify_artifacts(project, sources):
    for source in sources:
        path = project / source['path']
        if sha256_file(path) != source['sha256']:
            raise ValueError(f'Frozen artifact SHA-256 mismatch: {path}')


def wilson(successes, total):
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    if not 0 <= successes <= total:
        raise ValueError('Expected 0 <= successes <= total')
    if total == 0:
        return None, None
    proportion = successes / total
    variance = WILSON_Z**2 / total
    center = (proportion + variance / 2) / (1 + variance)
    radius = WILSON_Z * ((proportion * (1 - proportion) + variance / 4) / total)**.5 / (1 + variance)
    return 0.0 if successes == 0 else center - radius, 1.0 if successes == total else center + radius


def audit_official_test(root, development, *, expected=EXPECTED_TEST):
    """Read the explicit official test folder and retain every structurally valid pair."""
    directory = Path(root).resolve() / 'test'
    if not directory.is_dir() or directory.resolve() != directory:
        raise ValueError(f'Expected the official flat test directory at {directory}')
    entries = sorted(directory.iterdir(), key=lambda p: p.name.casefold())
    images, masks, ignored = {}, {}, []
    for path in entries:
        if path.suffix.casefold() != '.png':
            ignored.append(path.name)
            continue
        if not path.is_file() or path.resolve().parent != directory:
            raise ValueError(f'Invalid test PNG path: {path}')
        stem = path.stem.casefold()
        is_mask = stem.endswith('_gt')
        index, key = (masks, stem[:-3]) if is_mask else (images, stem)
        if not key or key in index:
            raise ValueError(f'Ambiguous test PNG pair: {path.name}')
        index[key] = path
    missing, orphan = sorted(images.keys() - masks.keys()), sorted(masks.keys() - images.keys())
    if missing or orphan:
        raise ValueError(f'Missing test masks: {missing[:10]}; orphan masks: {orphan[:10]}')

    records, samples = [], {}
    test_hashes, development_hashes = defaultdict(list), defaultdict(list)
    for key, path in images.items():
        rgb, target = decode_pair(path, masks[key])
        h, w = target.shape
        if not (0 < h <= PADDED_SIZE[0] and 0 < w <= PADDED_SIZE[1]):
            raise ValueError(f'{path.name}: native size {(h, w)} exceeds the frozen padding')
        row = dict(image_id=path.stem, **describe_pair(path, masks[key], rgb, target))
        target.setflags(write=False)
        records.append(row)
        samples[row['image_id']] = rgb, target
        test_hashes[row['image_sha256']].append(row)
    positive = sum(row['positive'] for row in records)
    counts = len(records), positive, len(records) - positive
    if counts != expected:
        raise ValueError(f'Official test counts (total, positive, negative)={counts}; expected={expected}')
    for row in development:
        development_hashes[row['image_sha256']].append(row)

    within, cross = [], []
    for digest, group in test_hashes.items():
        match = development_hashes.get(digest, [])
        if len(group) > 1:
            within.append(dict(image_sha256=digest, test_ids=[r['image_id'] for r in group],
                               distinct_masks=len({r['mask_sha256'] for r in group})))
        if match:
            cross.append(dict(image_sha256=digest, test_ids=[r['image_id'] for r in group],
                              development=[dict(image_id=r['image_id'], split=r['split']) for r in match],
                              distinct_masks=len({r['mask_sha256'] for r in group + match})))
    size_counts = Counter(f'{row["height"]}x{row["width"]}' for row in records)
    summary = dict(total=counts[0], positive=counts[1], negative=counts[2], sizes=dict(sorted(size_counts.items())),
                   valid_pixels=sum(row['height'] * row['width'] for row in records),
                   foreground_pixels=sum(row['defect_pixels'] for row in records),
                   within_test_duplicate_groups=within, cross_development_duplicate_groups=cross,
                   non_png_entries=ignored, excluded_images=0)
    return records, samples, summary


def size_group(area, cuts):
    return f'Q{1 + np.searchsorted(cuts, area, side="left")}'


def describe_image_predictions(predictions, image_threshold, cuts):
    curve = binary_curve([r['score'] for r in predictions], [r['target'] for r in predictions])
    image = image_summary(curve, image_threshold)
    (tn, fp), (fn, tp) = image['confusion_matrix']
    recall_ci = wilson(tp, tp + fn)
    fpr_ci = wilson(fp, fp + tn)
    detail = dict(image_ap=image['average_precision'], tn=tn, fp=fp, fn=fn, tp=tp, recall=image['recall'],
                  precision=image['precision'], f1=image['f1'], fpr=image['false_positive_rate'],
                  recall_ci_low=recall_ci[0], recall_ci_high=recall_ci[1], fpr_ci_low=fpr_ci[0], fpr_ci_high=fpr_ci[1])
    sizes = []
    for group in ('Q1', 'Q2', 'Q3', 'Q4'):
        selected = [r for r in predictions if r['target'] and size_group(r['defect_fraction'], cuts) == group]
        detected = sum(r['predicted'] for r in selected)
        sizes.append(dict(group=group, positives=len(selected), detected=detected,
                          recall=detected / len(selected) if selected else None))
    return detail, sizes, curve


def evaluate_fixed(records, samples, score_batch, thresholds, cuts, spool_dir, *, batch_size=2):
    """Score only the audited native rectangles at the pre-registered operating points."""
    results = []
    fixed = FixedPixelMetrics(thresholds['pixel'])
    with PixelEvaluation(spool_dir) as pixels:
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            pairs = [samples[row['image_id']] for row in batch]
            score_maps = score_batch([rgb for rgb, _ in pairs])
            for record, (_, target), scores in zip(batch, pairs, score_maps, strict=True):
                maximum = float(scores.max())
                predicted = int(maximum >= thresholds['image'])
                label = record['positive']
                _, counts = fixed.add(scores, target)
                pixels.add(scores[None], target[None], np.ones_like(target[None]))
                results.append(dict(image_id=record['image_id'], target=label, score=maximum, predicted=predicted,
                                    outcome=('TN', 'FP', 'FN', 'TP')[2 * label + predicted],
                                    defect_pixels=record['defect_pixels'], defect_fraction=record['defect_fraction'],
                                    size_group=size_group(record['defect_fraction'], cuts) if label else None,
                                    pixel_tn=counts.tn, pixel_fp=counts.fp, pixel_fn=counts.fn, pixel_tp=counts.tp))
        pixel_curve = pixels.ranking_curve()
    image, sizes, image_curve = describe_image_predictions(results, thresholds['image'], cuts)
    pixel = fixed.summarize()
    detail = dict(**image, pixel_ap_exact=pixel_curve.average_precision, dice=pixel['dice'], iou=pixel['iou'],
                  positive_dice=pixel['mean_positive_dice'])
    return detail, sizes, results, {'image': image_curve, 'pixel': pixel_curve}
