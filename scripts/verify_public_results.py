"""Recompute the official evaluation summaries from the public tables on CPU."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

from defectvision.final_evaluation import read_sealed_protocol, sha256_file, size_group, verify_artifacts, wilson

PROTOCOL_SHA256 = '0f88f7c1f4b4040c7b7d99d2ed71f54449056308ca1ea1f5e2ec6a142f913249'
EVIDENCE = Path('artifacts/final_evaluation')


def _csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _same(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def _decisions(predictions, threshold, expected_labels):
    ids = [row['image_id'] for row in predictions]
    _require(len(ids) == len(expected_labels) and set(ids) == expected_labels.keys(), 'Image IDs differ')
    labels = [expected_labels[image_id] for image_id in ids]
    scores = [float(row['score']) for row in predictions]
    chosen = [score >= threshold for score in scores]
    _require(labels == [int(row['target']) for row in predictions], 'Image labels differ')
    _require(chosen == [bool(int(row['predicted'])) for row in predictions], 'Fixed-threshold decisions differ')
    return labels, scores, chosen


def _verify_image(report, labels, scores, chosen):
    tn, fp, fn, tp = confusion_matrix(labels, chosen, labels=[0, 1]).ravel()
    _same([tn, fp, fn, tp], [report[k] for k in ('tn', 'fp', 'fn', 'tp')])
    _same([report[k] for k in ('image_ap', 'recall', 'precision', 'f1', 'fpr')],
          [average_precision_score(labels, scores), recall_score(labels, chosen),
           precision_score(labels, chosen, zero_division=0), f1_score(labels, chosen, zero_division=0), fp / (fp + tn)])
    for metric, successes, total in (('recall', tp, tp + fn), ('fpr', fp, fp + tn)):
        _same([report[f'{metric}_ci_low'], report[f'{metric}_ci_high']], wilson(int(successes), int(total)))


def _verify_pixels(predictions, manifest, cuts, report):
    dice, quartiles = [], defaultdict(list)
    totals = np.zeros(3, dtype=np.int64)
    for row in predictions:
        source = manifest[row['image_id']]
        tp, fp, fn, tn = (int(row[f'pixel_{kind}']) for kind in ('tp', 'fp', 'fn', 'tn'))
        _require(tp + fn == int(source['defect_pixels']), 'Foreground count differs from audit')
        _require(tp + fp + fn + tn == int(source['height']) * int(source['width']), 'Native pixel count differs')
        totals += tp, fp, fn
        if int(row['target']):
            group = size_group(float(source['defect_fraction']), cuts)
            _require(group == row['size_group'], 'Test size quartile differs')
            quartiles[group].append(int(row['predicted']))
            dice.append(2 * tp / (2 * tp + fp + fn))
    tp, fp, fn = totals
    _same([report[k] for k in ('dice', 'iou', 'positive_dice')],
          [2 * tp / (2 * tp + fp + fn), tp / (tp + fp + fn), np.mean(dice)])
    for group, decisions in quartiles.items():
        _same(report[f'recall_{group.lower()}'], np.mean(decisions))


def verify(project, *, require_checkpoints=False):
    evidence = project / EVIDENCE
    protocol = read_sealed_protocol(evidence / 'final_protocol.json', PROTOCOL_SHA256)
    sources = protocol['code'] + [protocol['development']]
    sources += [source for run in protocol['runs'] for source in run['sources'].values()]
    verify_artifacts(project, sources)
    checkpoints = [run['checkpoint'] for run in protocol['runs'] if run['checkpoint']]
    present = [c for c in checkpoints if (project / c['path']).is_file()]
    _require(not require_checkpoints or len(present) == len(checkpoints), 'Original checkpoints are missing')
    verify_artifacts(project, present)

    official = evidence / 'official_test'
    test = _json(official / 'results.json')
    audit = _json(official / 'test_audit.json')
    _require(test['protocol_sha256'] == audit['protocol_sha256'] == PROTOCOL_SHA256, 'Protocol references differ')
    _require(datetime.fromisoformat(protocol['sealed_utc']) < datetime.fromisoformat(audit['first_access_utc']),
             'Test access predates the seal')
    _require(sha256_file(official / 'test_manifest.csv') == test['official_test_manifest_sha256'],
             'Test manifest SHA-256 differs')
    manifest = {row['image_id']: row for row in _csv(official / 'test_manifest.csv')}
    test_labels = {key: int(row['positive']) for key, row in manifest.items()}
    validation_labels = {row['image_id']: int(row['positive'])
                         for row in _csv(project / protocol['development']['path']) if row['split'] == 'validation'}
    _require((len(test_labels), sum(test_labels.values())) == (1004, 110), 'Test cohort differs')
    predictions, curves = defaultdict(list), defaultdict(list)
    for row in _csv(official / 'predictions.csv'):
        predictions[row['run_id']].append(row)
    for row in _csv(official / 'precision_recall.csv'):
        curves[row['run_id'], row['level']].append(row)
    _require(set(predictions) == {r['run_id'] for r in protocol['runs']}, 'Run IDs differ')
    table = {row['run_id']: row for row in _csv(official / 'metrics.csv')}
    _require(set(table) == set(predictions), 'Metrics CSV run IDs differ')
    _require(set(curves) == {(key, level) for key in predictions for level in ('image', 'pixel')},
             'PR curve keys differ')

    for run in protocol['runs']:
        key, threshold = run['run_id'], run['thresholds']['image']
        result = test['results'][key]
        _require(result['thresholds'] == run['thresholds'], f'Thresholds differ for {key}')
        for kind, value in run['thresholds'].items():
            _same(float(table[key][f'{kind}_threshold']), value)
        for partition in ('validation', 'test'):
            for name, value in result[partition].items():
                if value is None:
                    _require(table[key][f'{partition}_{name}'] == '', f'Missing {partition} metric convention differs')
                else:
                    _same(float(table[key][f'{partition}_{name}']), value)
        validation = _csv(project / run['sources']['validation_predictions']['path'])
        _verify_image(result['validation'], *_decisions(validation, threshold, validation_labels))
        for metric, value in run['validation']['metrics'].items():
            _same(result['validation'][metric], value)
        subset = predictions[key]
        _verify_image(result['test'], *_decisions(subset, threshold, test_labels))
        _verify_pixels(subset, manifest, protocol['train_positive_area_quartiles'], result['test'])
        for level, metric in (('image', 'image_ap'), ('pixel', 'pixel_ap_exact')):
            curve = curves[key, level]
            recall, precision = [[float(row[name]) for row in curve] for name in ('recall', 'precision')]
            _same(result['test'][metric], np.dot(np.diff(recall), precision[1:]))
    for summary in test['multi_seed']:
        values = [r[summary['split']][summary['metric']] for r in test['results'].values()
                  if r['model'] == summary['model']]
        _same([summary['n'], summary['mean'], summary['std']], [len(values), np.mean(values), np.std(values, ddof=1)])
    print(f'Verified {len(sources)} sealed source hashes, {sum(map(len, predictions.values()))} test predictions, '
          f'{len(curves)} PR curves and multi-seed summaries.')
    print(f'Original checkpoints verified locally: {len(present)}/{len(checkpoints)}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-checkpoints', action='store_true', help='Also require the private original checkpoints')
    args = parser.parse_args()
    verify(Path('.'), require_checkpoints=args.require_checkpoints)


if __name__ == '__main__':
    main()
