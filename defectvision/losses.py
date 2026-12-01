"""Loss functions taking logits, binary targets and a spatial validity mask."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class MaskedPixelLoss(nn.Module):
    """Reduce an elementwise criterion over valid pixels only."""

    def __init__(self, elementwise):
        super().__init__()
        self.elementwise = elementwise

    def forward(self, logits, target, valid_mask):
        if logits.shape != target.shape or logits.shape != valid_mask.shape:
            raise ValueError('Logits, target and valid_mask must have the same shape')
        padding = ~valid_mask.bool()
        # Remove invalid inputs before applying the criterion, including non-finite padding.
        terms = self.elementwise(logits.masked_fill(padding, 0), target.masked_fill(padding, 0))
        if terms.shape != logits.shape:
            raise ValueError('Expected an unreduced elementwise loss')
        return terms.masked_fill(padding, 0).sum() / (~padding).sum().clamp_min(1)


def masked_bce():
    return MaskedPixelLoss(nn.BCEWithLogitsLoss(reduction='none'))


class SoftDiceLoss(nn.Module):
    """Mean smoothed Dice loss over images with at least one valid pixel."""

    def __init__(self, smooth=1.0):
        super().__init__()
        if not math.isfinite(smooth) or smooth <= 0:
            raise ValueError('Dice smoothing must be finite and positive')
        self.smooth = smooth

    def forward(self, logits, target, valid_mask):
        if logits.shape != target.shape or logits.shape != valid_mask.shape or logits.ndim < 2:
            raise ValueError('Expected aligned logits, targets and masks with a batch dimension')
        valid = valid_mask.bool().flatten(1)
        probabilities = logits.float().flatten(1).masked_fill(~valid, 0).sigmoid().masked_fill(~valid, 0)
        truth = target.float().flatten(1).masked_fill(~valid, 0)
        intersection = (probabilities * truth).sum(dim=1)
        denominator = probabilities.sum(dim=1) + truth.sum(dim=1)
        per_image = 1 - (2 * intersection + self.smooth) / (denominator + self.smooth)
        return per_image.sum() / valid.any(dim=1).sum().clamp_min(1)


class BCEDiceLoss(nn.Module):
    """Equal-weight masked BCE and per-image Soft Dice."""

    def __init__(self):
        super().__init__()
        self.bce = masked_bce()
        self.dice = SoftDiceLoss()

    def forward(self, logits, target, valid_mask):
        return .5 * (self.bce(logits, target, valid_mask) + self.dice(logits, target, valid_mask))


class _FocalTerms(nn.Module):
    def __init__(self, gamma):
        super().__init__()
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError('Focal gamma must be finite and nonnegative')
        self.gamma = gamma

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        if self.gamma == 0:
            return bce
        # With binary targets BCE = -log(p_t); expm1 keeps 1 - p_t accurate near zero loss.
        return bce * (-torch.expm1(-bce)).pow(self.gamma)


def masked_focal(gamma=2.0):
    return MaskedPixelLoss(_FocalTerms(gamma))


# The BCE identifier is part of the original E1 checkpoint configuration.
LOSS_NAMES = dict(bce='masked_BCEWithLogits', bce_dice='masked_BCE_Dice', focal='masked_BinaryFocal')


def make_loss(name):
    return {'bce': masked_bce, 'bce_dice': BCEDiceLoss, 'focal': masked_focal}[name]()
