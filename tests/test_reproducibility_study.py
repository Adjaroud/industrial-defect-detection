import sys

import pytest
import torch
from PIL import Image

from defectvision.data import PADDED_SIZE
from scripts import train_transfer, train_unet
from scripts.analyze_seed_study import sample_summary
from scripts.benchmark_inference import prepare_rgb


@pytest.mark.parametrize('script, variant', [(train_unet, []), (train_transfer, ['--variant', 'e4a'])])
def test_training_cli_passes_default_and_explicit_seed_to_loaders(monkeypatch, tmp_path, script, variant):
    calls = []

    class BeforeDataAccess(Exception):
        pass

    def fake_loaders(root, manifest, *, seed, **kwargs):
        calls.append(('loader', seed))
        assert manifest.as_posix() == 'artifacts/data/split_manifest.csv'
        raise BeforeDataAccess

    monkeypatch.setattr(script, 'seed_everything', lambda seed: calls.append(('initialize', seed)))
    monkeypatch.setattr(script, 'create_dataloaders', fake_loaders)
    threads = torch.get_num_threads()
    try:
        for flags, expected in (([], 42), (['--seed', '2026'], 2026)):
            calls.clear()
            monkeypatch.setattr(sys, 'argv', [script.__name__, 'train', *variant, *flags, '--device', 'cpu',
                                             '--output', str(tmp_path / 'unused')])
            with pytest.raises(BeforeDataAccess):
                script.main()
            assert calls == [('initialize', expected), ('loader', expected)]
    finally:
        torch.set_num_threads(threads)


def test_sample_summary_uses_empirical_deviation():
    summary = sample_summary([.2, .4, .6])
    assert summary == pytest.approx(dict(mean=.4, std=.2, n=3))
    with pytest.raises(ValueError):
        sample_summary([.1])


def test_benchmark_prepares_black_padding_and_native_validity(tmp_path):
    path = tmp_path / 'image.png'
    Image.new('RGB', (4, 3), (255, 128, 0)).save(path)
    image, valid = prepare_rgb(path, 3, 4)
    assert image.shape == (1, 3, *PADDED_SIZE) and image.dtype == torch.float32
    assert valid.shape == (1, 1, *PADDED_SIZE) and valid.dtype == torch.bool
    torch.testing.assert_close(image[0, :, 0, 0], torch.tensor([1., 128 / 255, 0.]))
    assert valid.sum().item() == 12
    assert torch.count_nonzero(image.masked_select(~valid)) == 0
