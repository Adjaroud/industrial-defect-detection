"""Exact pixel evaluation of large validation sets with bounded RAM use."""

from tempfile import TemporaryFile

import numpy as np

from defectvision.metrics import curve_from_histograms, pixel_summary


class PixelEvaluation:
    """Spool negative float32 scores to disk and keep the much rarer positives in RAM."""

    def __init__(self, directory):
        self._file = TemporaryFile(dir=directory)
        self._images = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._file.close()

    def add(self, scores, targets, valid_mask):
        for score, target, valid in zip(scores, targets, valid_mask):
            valid = valid.astype(bool, copy=False)
            truth = target[valid].astype(bool, copy=False)
            values = score[valid].astype(np.float32, copy=False)
            if not len(values) or not np.isfinite(values).all():
                raise ValueError('Each image requires finite scores on valid pixels')
            positive = values[truth]
            negative = values[~truth]
            self._images.append((positive, len(negative)))
            negative.tofile(self._file)

    def _score_curve(self, *, positive_dice):
        positives = [values for values, _ in self._images if len(values)]
        if not positives:
            curve = curve_from_histograms([0.0], [0], [sum(count for _, count in self._images)])
            return curve, None, 0

        # Dice can increase only when the threshold admits at least one true-positive pixel.
        # Only those same thresholds contribute a recall increment to exact Average Precision.
        levels = np.unique(np.concatenate(positives)).astype(np.float64)
        foreground = np.zeros(len(levels), dtype=np.int64)
        background = np.zeros(len(levels) + 1, dtype=np.int64)
        dice_sum = np.zeros(len(levels), dtype=np.float64) if positive_dice else None
        self._file.seek(0)
        for positive, n_negative in self._images:
            negative = np.fromfile(self._file, dtype=np.float32, count=n_negative)
            if len(negative) != n_negative:
                raise OSError('The temporary pixel score file is incomplete')
            bins = np.searchsorted(levels, negative, side='right')
            local_background = np.bincount(bins, minlength=len(levels) + 1)
            background += local_background
            if len(positive):
                local_foreground = np.bincount(np.searchsorted(levels, positive), minlength=len(levels))
                foreground += local_foreground
                if dice_sum is not None:
                    tp = local_foreground[::-1].cumsum()[::-1]
                    fp = local_background[:0:-1].cumsum()[::-1]
                    dice_sum += 2 * tp / (tp + fp + len(positive))

        # Include the negatives below the last positive for the final PR point at recall 1.
        below_min = np.nextafter(levels[0], -np.inf)
        curve = curve_from_histograms(np.r_[below_min, levels], np.r_[0, foreground], background)
        return curve, dice_sum, len(positives)

    def ranking_curve(self):
        """Return an exact pixel AP curve without optimizing any operating threshold."""
        curve, _, _ = self._score_curve(positive_dice=False)
        return curve

    def average_precision(self):
        """Return exact pixel AP without selecting any segmentation threshold."""
        return self.ranking_curve().average_precision

    def summarize(self):
        curve, dice_sum, count = self._score_curve(positive_dice=True)
        if dice_sum is None:
            return 1.0, pixel_summary(curve, 1.0, None), curve
        index = len(dice_sum) - 1 - int(np.argmax(dice_sum[::-1]))
        threshold = float(curve.thresholds[len(dice_sum) - index])
        return threshold, pixel_summary(curve, threshold, float(dice_sum[index] / count)), curve
