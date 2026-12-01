import json
import math

import pytest
import torch

from defectvision.losses import BCEDiceLoss, SoftDiceLoss, masked_bce, masked_focal
from defectvision.reproducibility import seed_everything
from defectvision.training import make_training_objects, model_sha256
from scripts.diagnose_e1 import _score_statistics


def test_bce_dice_matches_manual_weighting_and_per_image_reduction():
    logits = torch.tensor([[0., math.log(3)], [-math.log(3), 99.]])
    targets = torch.tensor([[0., 1.], [0., 1.]])
    valid = torch.tensor([[1, 1], [1, 0]])
    dice = ((1 - 2.5 / 3.25) + (1 - 1 / 1.25)) / 2
    bce = (math.log(2) + 2 * math.log(4 / 3)) / 3
    assert SoftDiceLoss()(logits, targets, valid).item() == pytest.approx(dice)
    assert BCEDiceLoss()(logits, targets, valid).item() == pytest.approx(.5 * (bce + dice))
    assert SoftDiceLoss()(torch.zeros(1, 2), torch.zeros(1, 2), torch.ones(1, 2)).item() == .5
    assert SoftDiceLoss()(torch.full((1, 2), -100.), torch.zeros(1, 2), torch.ones(1, 2)).item() == 0


def test_focal_matches_manual_values_and_gamma_zero_matches_bce_gradients():
    logits = torch.tensor([[0., math.log(3), 100., -100.]], requires_grad=True)
    targets = torch.tensor([[0., 1., 1., 0.]])
    valid = torch.tensor([[1, 1, 0, 0]])
    expected = (.5**2 * math.log(2) + .25**2 * math.log(4 / 3)) / 2
    assert masked_focal()(logits, targets, valid).item() == pytest.approx(expected)
    focal, bce = masked_focal(0)(logits, targets, valid), masked_bce()(logits, targets, valid)
    assert torch.equal(focal, bce)
    assert torch.equal(torch.autograd.grad(focal, logits)[0], torch.autograd.grad(bce, logits)[0])


@pytest.mark.parametrize('make_criterion', [BCEDiceLoss, masked_focal])
def test_new_losses_exclude_padding_and_have_finite_gradients_even_on_empty_masks(make_criterion):
    criterion = make_criterion()
    logits = torch.tensor([[80., -80., float('nan')], [-1., 1., float('inf')]], requires_grad=True)
    target = torch.tensor([[0., 0., float('nan')], [0., 1., float('inf')]])
    valid = torch.tensor([[1, 1, 0], [1, 1, 0]])
    full = criterion(logits, target, valid)
    small = criterion(logits[:, :2], target[:, :2], valid[:, :2])
    assert full.item() == pytest.approx(small.item())
    gradient = torch.autograd.grad(full, logits)[0]
    assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient[:, 2]) == 0
    empty = criterion(logits, target, torch.zeros_like(valid))
    assert empty.item() == 0
    assert torch.count_nonzero(torch.autograd.grad(empty, logits)[0]) == 0


def test_loss_selection_does_not_change_seeded_model_weights():
    hashes = []
    for name in ('bce', 'bce_dice', 'focal'):
        seed_everything(42)
        model, _, _, _ = make_training_objects(torch.device('cpu'), 16, False, loss=name)
        hashes.append(model_sha256(model))
    assert len(set(hashes)) == 1


def test_diagnostic_score_tie_counts_export_to_json():
    rows = [dict(target=target, amp_score=score, amp_max_pixels=2, amp_zero_relu=1)
            for target, score in [(1, .4), (0, .4), (0, .2)]]
    report = json.loads(json.dumps(_score_statistics(rows, 'amp', .4, .3), allow_nan=False))
    assert report['distinct_image_scores'] == 2
    assert report['bias_images_at_max'] == report['images_at_max'] == 2
    assert report['zero_relu_at_max_in_bias_images'] == 2
