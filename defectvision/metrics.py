"""Binary segmentation and image metrics for NumPy arrays or CPU tensors."""

from dataclasses import dataclass

import numpy as np


def _ratio(numerator, denominator, *, empty=0.0):
    return np.divide(numerator, denominator, out=np.full(np.shape(denominator), empty, dtype=float),
                     where=np.asarray(denominator) != 0)


@dataclass(frozen=True)
class Confusion:
    tn: int
    fp: int
    fn: int
    tp: int

    @property
    def precision(self):
        return float(_ratio(self.tp, self.tp + self.fp))

    @property
    def recall(self):
        return float(_ratio(self.tp, self.tp + self.fn))

    @property
    def dice(self):
        return float(_ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn))

    @property
    def iou(self):
        return float(_ratio(self.tp, self.tp + self.fp + self.fn))


@dataclass(frozen=True)
class ThresholdCurve:
    """Cumulative counts at decreasing thresholds for the rule score >= threshold."""

    thresholds: np.ndarray
    tp: np.ndarray
    fp: np.ndarray
    positives: int
    negatives: int

    @property
    def precision(self):
        return _ratio(self.tp, self.tp + self.fp, empty=1.0)

    @property
    def recall(self):
        return _ratio(self.tp, np.full_like(self.tp, self.positives))

    @property
    def false_positive_rate(self):
        return _ratio(self.fp, np.full_like(self.fp, self.negatives))

    @property
    def average_precision(self):
        return float(np.dot(np.diff(self.recall), self.precision[1:]))

    def confusion(self, threshold):
        index = np.searchsorted(-self.thresholds, -float(threshold), side='right') - 1
        if index < 0:
            return Confusion(self.negatives, 0, self.positives, 0)
        tp, fp = int(self.tp[index]), int(self.fp[index])
        return Confusion(self.negatives - fp, fp, self.positives - tp, tp)


def _binary(array):
    array = np.asarray(array)
    if array.dtype != np.bool_ and not np.all((array == 0) | (array == 1)):
        raise ValueError('Targets and valid masks must be binary')
    return array.astype(bool, copy=False)


def binary_curve(scores, targets):
    """Compute an exact ranking curve for arbitrary finite scores, grouping ties."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    targets = _binary(targets).ravel()
    if scores.shape != targets.shape or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Expected matching, non-empty binary targets and finite scores')
    order = np.argsort(-scores, kind='stable')
    ordered = scores[order]
    ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), len(ordered) - 1]
    tp = np.cumsum(targets[order], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    above_max = np.nextafter(ordered[0], np.inf)
    return ThresholdCurve(np.r_[above_max, ordered[ends]], np.r_[0, tp], np.r_[0, fp], int(tp[-1]), int(fp[-1]))


def curve_from_histograms(levels, positive, negative):
    """Exact curve for known discrete score levels in ascending order."""
    levels = np.asarray(levels, dtype=np.float64)
    positive = np.asarray(positive, dtype=np.int64)
    negative = np.asarray(negative, dtype=np.int64)
    if (levels.ndim != 1 or not len(levels) or levels.shape != positive.shape or levels.shape != negative.shape
            or not np.isfinite(levels).all() or np.any(np.diff(levels) <= 0)
            or np.any(positive < 0) or np.any(negative < 0)):
        raise ValueError('Expected increasing score levels with aligned nonnegative pixel counts')
    tp, fp = positive[::-1].cumsum(), negative[::-1].cumsum()
    return ThresholdCurve(np.r_[np.nextafter(levels[-1], np.inf), levels[::-1]], np.r_[0, tp], np.r_[0, fp],
                          int(tp[-1]), int(fp[-1]))


def select_image_threshold(curve, max_false_positive_rate=0.05):
    """Maximize recall under the false-positive budget, preferring higher thresholds on ties."""
    if not 0 <= max_false_positive_rate <= 1:
        raise ValueError('False-positive budget must be in [0, 1]')
    eligible = np.flatnonzero(curve.false_positive_rate <= max_false_positive_rate)
    best = max(eligible, key=lambda i: (curve.tp[i], -curve.fp[i], curve.thresholds[i]))
    return float(curve.thresholds[best])


def image_summary(curve, threshold):
    counts = curve.confusion(threshold)
    return dict(confusion_matrix=[[counts.tn, counts.fp], [counts.fn, counts.tp]],
                precision=counts.precision, recall=counts.recall, f1=counts.dice,
                false_positive_rate=float(_ratio(counts.fp, counts.fp + counts.tn)),
                average_precision=curve.average_precision)


def image_metrics(scores, targets, threshold):
    """Compute image classification metrics from one score and label per image."""
    return image_summary(binary_curve(scores, targets), threshold)


def _maps(array):
    array = np.asarray(array)
    if array.ndim == 2:
        return array[None, ...]
    if array.ndim == 3:
        return array
    if array.ndim == 4 and array.shape[1] == 1:
        return array[:, 0]
    raise ValueError('Expected score maps shaped HxW, NxHxW or Nx1xHxW')


def _valid_maps(scores, valid_mask):
    scores, valid = _maps(scores), _binary(_maps(valid_mask))
    if (scores.shape != valid.shape or not len(scores) or not valid.any(axis=(1, 2)).all()
            or not np.isfinite(scores[valid]).all()):
        raise ValueError('Each image must have an aligned mask and finite scores on valid pixels')
    return scores, valid


def image_scores(score_maps, valid_mask):
    """Return the maximum over valid pixels of each image."""
    scores, valid = _valid_maps(score_maps, valid_mask)
    return np.array([score[area].max() for score, area in zip(scores, valid)])


def pixel_summary(curve, threshold, mean_positive_dice):
    counts = curve.confusion(threshold)
    return dict(precision=counts.precision, recall=counts.recall, dice=counts.dice, iou=counts.iou,
                average_precision=curve.average_precision, mean_positive_dice=mean_positive_dice)


def pixel_metrics(score_maps, target_masks, valid_mask, threshold):
    """Pool valid pixels globally, and average Dice over ground-truth positives separately."""
    scores, valid = _valid_maps(score_maps, valid_mask)
    targets = _maps(target_masks)
    if targets.shape != scores.shape:
        raise ValueError('Target and score maps must have matching shapes')
    curve = binary_curve(scores[valid], targets[valid])
    positive_dice = []
    for score, target, area in zip(scores, targets, valid):
        truth = _binary(target[area])
        if truth.any():
            predicted = np.asarray(score[area], dtype=np.float64) >= threshold
            positive_dice.append(2 * np.count_nonzero(predicted & truth) / (predicted.sum() + truth.sum()))
    return pixel_summary(curve, threshold, float(np.mean(positive_dice)) if positive_dice else None)
