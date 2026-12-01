import json

import numpy as np
from PIL import Image
import pytest
import torch
from sklearn.metrics import average_precision_score

from defectvision.evaluation import PixelEvaluation
from defectvision.robustness import NEUTRAL, perturb
from scripts import benchmark_inference
from scripts.evaluate_robustness import MODELS, _condition_predictions


@pytest.mark.parametrize('family, level', [('noise', 0), ('blur', 0), ('brightness', 1), ('contrast', 1)])
def test_neutral_perturbations_preserve_native_pixels(family, level):
    source = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    assert NEUTRAL[family] == level
    result = perturb(source, family, level, '10001')
    np.testing.assert_array_equal(result, source)
    assert not np.shares_memory(result, source)


def test_noise_uses_a_stable_image_seed_and_preserves_input():
    source = np.full((16, 16, 3), 127, dtype=np.uint8)
    expected = perturb(source, 'noise', 15, '10001')
    other = perturb(source, 'noise', 15, '10002')
    np.testing.assert_array_equal(perturb(source, 'noise', 15, '10001'), expected)
    assert not np.array_equal(expected, other)
    assert not np.array_equal(expected, perturb(source, 'noise', 15, '10001', seed=43))
    np.testing.assert_array_equal(source, np.full_like(source, 127))


def test_condition_keeps_ground_truth_and_thresholds_and_excludes_padding(tmp_path):
    source = np.full((2, 3, 3), 100, dtype=np.uint8)
    mask = np.array([[True, False, False], [False, False, False]])
    original = mask.copy()
    negative = np.zeros_like(mask)
    validation = [dict(image_id='10001', positive='1'), dict(image_id='10002', positive='0')]
    images = {'10001': (source, mask), '10002': (source, negative)}
    thresholds = {name: dict(image_threshold=.65, pixel_threshold=.55) for name in MODELS}

    class Baseline:
        def score_map(self, rgb):
            np.testing.assert_array_equal(rgb, np.full_like(source, 60))
            return np.full(mask.shape, .6)

    class Network(torch.nn.Module):
        def forward(self, inputs):
            torch.testing.assert_close(inputs[0, :, :2, :3], torch.full((3, 2, 3), 60 / 255))
            assert not torch.count_nonzero(inputs[:, :, 2:, :])
            assert not torch.count_nonzero(inputs[:, :, :, 3:])
            logits = torch.full_like(inputs[:, :1], 40)
            logits[:, :, :2, :3] = torch.logit(torch.tensor(.6))
            return logits

    models = dict(E0=Baseline(), E1=Network(), E4a=Network(), E4b=Network())
    with torch.inference_mode():
        scores, metrics = _condition_predictions(dict.fromkeys(MODELS), models, thresholds, images, validation,
                                                'brightness', .6, tmp_path, torch.device('cpu'), [], {}, [])
    for model in MODELS:
        assert [row['outcome'] for row in scores[model]] == ['FN', 'TN']
        assert [row['score'] for row in scores[model]] == pytest.approx([.6, .6])
        assert metrics[model]['dice'] == pytest.approx(2 / 13)
        assert metrics[model]['mean_positive_dice'] == pytest.approx(2 / 7)
        assert metrics[model]['average_precision'] == pytest.approx(1 / 12)
        assert thresholds[model] == dict(image_threshold=.65, pixel_threshold=.55)
    np.testing.assert_array_equal(mask, original)
    assert not negative.any()


def test_exact_pixel_ap_without_threshold_search_matches_reference(tmp_path):
    scores = np.array([[[.2, .8, 1.], [.6, .2, 1.]], [[.2, .8, .2], [.4, .4, .4]]], dtype=np.float32)
    target = np.array([[[0, 1, 0], [1, 0, 0]], [[0, 0, 1], [1, 0, 0]]], dtype=bool)
    valid = np.array([[[1, 1, 0], [1, 1, 0]], [[1, 1, 1], [1, 1, 1]]], dtype=bool)
    with PixelEvaluation(tmp_path) as pixels:
        pixels.add(scores, target, valid)
        expected = average_precision_score(target[valid], scores[valid])
        assert pixels.average_precision() == pytest.approx(expected)
        assert pixels.summarize()[1]['average_precision'] == pytest.approx(expected)


def test_cpu_only_benchmark_does_not_probe_cuda(monkeypatch, tmp_path):
    def forbid(*args, **kwargs):
        pytest.fail('A CPU-only benchmark called CUDA')

    for method in ('is_available', 'is_bf16_supported', 'get_device_name', 'synchronize'):
        monkeypatch.setattr(torch.cuda, method, forbid)
    for model in ('UNet', 'ResNetUNet'):
        monkeypatch.setattr(benchmark_inference, model, lambda: torch.nn.Conv2d(3, 1, 1))
    monkeypatch.setattr(benchmark_inference.torch, 'load', lambda *args, **kwargs: torch.nn.Conv2d(3, 1, 1).state_dict())
    monkeypatch.setattr(benchmark_inference, 'read_verified_manifest',
                        lambda _: [dict(split='validation', image_id='10001', image='10001.png',
                                        mask='10001_GT.png', height='3', width='4')])
    train = tmp_path / 'train'
    train.mkdir()
    Image.new('RGB', (4, 3)).save(train / '10001.png')
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'metrics.json').write_text(json.dumps(dict(best_epoch=1, image_threshold=.6, pixel_threshold=.5)))
    threads = torch.get_num_threads()
    try:
        report = benchmark_inference.benchmark(tmp_path, None, run, run, tmp_path / 'result', 1, 1, 1, cpu_only=True)
    finally:
        torch.set_num_threads(threads)
    assert report['gpu'] is None and not report['synchronized_cuda']
    assert {(row['device'], row['precision']) for row in report['measurements']} == {('cpu', 'FP32')}
