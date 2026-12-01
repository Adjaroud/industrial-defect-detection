import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from defectvision.baseline import MorphologicalBaseline
from defectvision.metrics import (
    binary_curve, curve_from_histograms, image_metrics, image_scores, pixel_metrics, select_image_threshold,
)
from scripts.audit_dataset import inspect_pair
from scripts.run_baseline import run_baseline


def test_image_metrics_and_threshold_handle_tied_scores():
    scores, targets = [.9, .8, .8, .1], [1, 0, 1, 0]
    result = image_metrics(scores, targets, threshold=.8)
    assert result.pop('confusion_matrix') == [[1, 1], [0, 2]]
    assert result == pytest.approx(dict(precision=2/3, recall=1, f1=.8, false_positive_rate=.5, average_precision=5/6))
    curve = binary_curve(scores, targets)
    assert select_image_threshold(curve, .05) == .9
    assert select_image_threshold(binary_curve([.8, .7], [0, 1]), .05) > .8


def test_pixel_metrics_and_image_max_ignore_all_padding():
    scores = np.array([[[.9, .8], [.2, .1]], [[.7, .6], [.5, .4]]])
    targets = np.array([[[1, 0], [0, 0]], [[0, 1], [1, 0]]])
    valid = np.ones_like(targets, dtype=bool)
    native = pixel_metrics(scores, targets, valid, threshold=.6)
    assert native == pytest.approx(dict(precision=.5, recall=2/3, dice=4/7, iou=2/5,
                                       average_precision=.7, mean_positive_dice=7/12))

    pad = ((0, 0), (0, 1), (0, 1))
    padded_scores = np.pad(scores, pad, constant_values=10)[:, None]
    padded_targets = np.pad(targets, pad, constant_values=1)[:, None]
    valid = np.pad(valid, pad)[:, None]
    assert pixel_metrics(padded_scores, padded_targets, valid, threshold=.6) == native
    np.testing.assert_allclose(image_scores(padded_scores, valid), [.9, .7])


def test_empty_masks_and_divisions_by_zero_have_defined_conventions():
    scores, target, valid = np.zeros((2, 3)), np.zeros((2, 3)), np.ones((2, 3))
    assert pixel_metrics(scores, target, valid, threshold=.5) == dict(
        precision=0, recall=0, dice=0, iou=0, average_precision=0, mean_positive_dice=None,
    )
    target[0, 0] = 1
    assert pixel_metrics(scores, target, valid, threshold=.5)['mean_positive_dice'] == 0
    assert image_metrics([.1], [1], threshold=.5)['false_positive_rate'] == 0


def test_pixel_histograms_match_exact_average_precision_with_ties():
    scores = [0, .5, .5, .5, 1, 1]
    targets = [1, 1, 0, 0, 0, 1]
    samples = binary_curve(scores, targets)
    histogram = curve_from_histograms([0, .25, .5, 1], [1, 0, 1, 1], [0, 0, 2, 1])
    assert histogram.average_precision == pytest.approx(samples.average_precision)
    assert histogram.confusion(.5) == samples.confusion(.5)


def test_top_and_black_hat_detect_bright_and_dark_spots_on_fixed_scale():
    model = MorphologicalBaseline((7, 15))
    rgb = np.full((35, 35, 3), 120, dtype=np.uint8)
    rgb[8:11, 8:11] = 220
    rgb[24:27, 24:27] = 60
    scores = model.score_map(rgb)
    assert scores.shape == rgb.shape[:2]
    assert scores[9, 9] == pytest.approx(100/255)
    assert scores[25, 25] == pytest.approx(60/255)
    assert scores[0, 0] == 0
    uniform = np.full_like(rgb, 120)
    uniform[17, 17] = (255, 0, 0)
    assert model.score_map(uniform)[17, 17] == pytest.approx(44/255)
    assert not model.score_map(np.full_like(rgb, 120)).any()


def test_experiment_reads_only_official_train(tmp_path, monkeypatch):
    root = tmp_path / 'dataset'
    train, forbidden = root / 'train', root / 'test'
    train.mkdir(parents=True)
    forbidden.mkdir()
    (forbidden / 'trap.png').write_bytes(b'unreadable')
    rows = []
    for image_id, split, positive, shade in (('a', 'train', 1, 200), ('b', 'train', 0, 60),
                                             ('c', 'validation', 1, 90), ('d', 'validation', 0, 120)):
        rgb = np.full((21, 21, 3), 100, dtype=np.uint8)
        rgb[8:11, 8:11] = shade
        target = np.zeros((21, 21), dtype=np.uint8)
        target[8:11, 8:11] = 255 * positive
        image, mask = train / f'{image_id}.png', train / f'{image_id}_GT.png'
        Image.fromarray(rgb).save(image)
        Image.fromarray(target).save(mask)
        rows.append(dict(split=split, group_id=image_id, image_id=image_id, **inspect_pair(image, mask)))
    manifest = tmp_path / 'split.csv'
    with manifest.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    original_open, original_iterdir = Image.open, Path.iterdir

    def guarded_open(file, *args, **kwargs):
        if isinstance(file, (Path, str)):
            assert not Path(file).is_relative_to(forbidden)
        return original_open(file, *args, **kwargs)

    def guarded_iterdir(path):
        assert not path.is_relative_to(forbidden)
        return original_iterdir(path)

    monkeypatch.setattr(Image, 'open', guarded_open)
    monkeypatch.setattr(Path, 'iterdir', guarded_iterdir)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    output = tmp_path / 'out'
    report = run_baseline(root, manifest, output, (7,), expected_sha256=digest)
    assert report['validation']['image']['confusion_matrix'] == [[1, 0], [1, 0]]
    assert (output / 'validation_examples.png').exists()
