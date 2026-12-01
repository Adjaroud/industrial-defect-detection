import json

import numpy as np
from PIL import Image
import pytest
import torch

from defectvision.data import KolektorDataset
from defectvision.evaluation import PixelEvaluation
from defectvision.final_evaluation import audit_official_test, evaluate_fixed, sha256_file, wilson
from defectvision.robustness import native_scores
from scripts import evaluate_final
from scripts.audit_dataset import inspect_pair


def _pair(directory, image_id, brightness, positive):
    source, target = directory / f'{image_id}.png', directory / f'{image_id}_GT.png'
    Image.new('RGB', (2, 1), (brightness, 0, 0)).save(source)
    Image.fromarray(np.array([[255 if positive else 0, 0]], dtype=np.uint8)).save(target)
    return inspect_pair(source, target)


def test_official_audit_reports_exact_matches_and_retains_all_pairs(tmp_path):
    test, train = tmp_path / 'test', tmp_path / 'train'
    test.mkdir()
    train.mkdir()
    reference = dict(image_id='old', split='train', **_pair(train, 'old', 100, True))
    _pair(test, 'a', 100, True)
    _pair(test, 'b', 100, False)
    _pair(test, 'c', 120, False)
    (test / 'README.txt').write_text('Synthetic')
    records, samples, report = audit_official_test(tmp_path, [reference], expected=(3, 1, 2))
    assert [r['image_id'] for r in records] == list(samples) == ['a', 'b', 'c']
    assert report['excluded_images'] == 0 and report['non_png_entries'] == ['README.txt']
    within, = report['within_test_duplicate_groups']
    cross, = report['cross_development_duplicate_groups']
    assert within['test_ids'] == cross['test_ids'] == ['a', 'b']
    assert within['distinct_masks'] == cross['distinct_masks'] == 2
    with pytest.raises(ValueError, match='counts'):
        audit_official_test(tmp_path, [reference], expected=(3, 2, 1))
    (test / 'a_GT.png').unlink()
    with pytest.raises(ValueError, match='Missing test masks'):
        audit_official_test(tmp_path, [reference], expected=(3, 1, 2))
    with pytest.raises(ValueError, match='frozen official-train'):
        KolektorDataset(tmp_path, [], 'test')


def test_fixed_evaluation_excludes_padding_and_never_uses_threshold_search(monkeypatch, tmp_path):
    def forbid(*args, **kwargs):
        pytest.fail('A threshold selector ran on test scores')

    monkeypatch.setattr(PixelEvaluation, 'summarize', forbid)
    monkeypatch.setattr('defectvision.metrics.select_image_threshold', forbid)
    test = tmp_path / 'test'
    test.mkdir()
    for level, label in ((1, True), (2, False), (3, True)):
        _pair(test, str(level), level, label)
    records, samples, _ = audit_official_test(tmp_path, [], expected=(3, 2, 1))

    def predict(images):
        maps = np.ones((len(images), 1, 3, 4), dtype=np.float32)
        native = {1: [.75, .25], 2: [.5, .25], 3: [.25, .125]}
        for i, image in enumerate(images):
            maps[i, 0, 0, :2] = native[image[0, 0, 0]]
        return native_scores(maps, [image.shape[:2] for image in images])

    thresholds = {'image': .5, 'pixel': .75}
    result, groups, predictions, curves = evaluate_fixed(records, samples, predict, thresholds,
                                                        [.2, .5, .75], tmp_path)
    assert thresholds == {'image': .5, 'pixel': .75}
    assert [r['outcome'] for r in predictions] == ['TP', 'FP', 'FN']
    assert (result['tn'], result['fp'], result['fn'], result['tp']) == (0, 1, 1, 1)
    assert result['image_ap'] == pytest.approx(5 / 6)
    assert result['dice'] == pytest.approx(2 / 3)
    assert result['positive_dice'] == .5
    assert result['pixel_ap_exact'] == pytest.approx(.7)
    assert curves['pixel'].positives + curves['pixel'].negatives == 6
    assert groups[1] == dict(group='Q2', positives=2, detected=1, recall=.5)


def test_wilson_95_score_intervals_and_empty_denominator():
    assert wilson(5, 10) == pytest.approx((.23659309, .76340691))
    assert wilson(0, 10) == pytest.approx((0, .27753280))
    assert wilson(10, 10) == pytest.approx((.72246720, 1))
    assert wilson(0, 0) == (None, None)
    with pytest.raises(ValueError):
        wilson(6, 5)


def test_seal_and_checkpoint_are_verified_before_test_access(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail('Test data opened before approval of the frozen files')

    checkpoint = tmp_path / 'best.pt'
    torch.save({'model': dict(weight=torch.ones(2))}, checkpoint)
    development = tmp_path / 'split.csv'
    development.write_bytes(b'historical development content')
    snapshot = development.read_bytes()
    protocol = tmp_path / 'protocol.json'
    payload = dict(schema=1, roles=evaluate_final.ROLES, versions={}, code=[],
                   development=dict(path=development.name, sha256=sha256_file(development)),
                   runs=[dict(model='E1', seed=42, sources={},
                              checkpoint=dict(path=checkpoint.name, sha256=sha256_file(checkpoint)))])
    protocol.write_text(json.dumps(payload), encoding='utf-8')
    seal = sha256_file(protocol)
    monkeypatch.setattr(evaluate_final, 'MODELS', {'E1': (42,)})
    monkeypatch.setattr(evaluate_final, '_versions', lambda: {})
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda: True)
    monkeypatch.setattr(evaluate_final, 'audit_official_test', forbidden)
    output = tmp_path / 'out'

    with pytest.raises(ValueError, match='protocol SHA-256'):
        evaluate_final.evaluate(tmp_path, tmp_path, protocol, '0' * 64, output)
    torch.save({'model': dict(weight=torch.zeros(2))}, checkpoint)
    with pytest.raises(ValueError, match=r'artifact SHA-256 mismatch.*best\.pt'):
        evaluate_final.evaluate(tmp_path, tmp_path, protocol, seal, output)
    assert not output.exists()
    assert development.read_bytes() == snapshot and sha256_file(protocol) == seal
