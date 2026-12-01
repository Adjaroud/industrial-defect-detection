"""Native-image corruptions and fixed-threshold measurements for DefectVision."""

import cv2
import numpy as np

from defectvision.metrics import Confusion

NOISE_SEED = 42
SEVERITIES = {
    'noise': (5, 15, 25),
    'blur': (0.5, 1, 2),
    'brightness': (0.6, 0.8, 1.2, 1.4),
    'contrast': (0.5, 0.75, 1.25, 1.5),
}
NEUTRAL = dict(noise=0, blur=0, brightness=1, contrast=1)
EXACT_PIXEL_AP = dict(noise=15, blur=1, brightness=0.6, contrast=0.5)


def perturb(rgb, family, level, image_id, *, seed=NOISE_SEED, rng=None):
    """Transform native uint8 intensities without mutating the source."""
    if rgb.dtype != np.uint8 or not (rgb.ndim == 2 or (rgb.ndim == 3 and rgb.shape[2] == 3)):
        raise ValueError('Expected native grayscale or RGB uint8')
    if family == 'clean' or level == NEUTRAL[family]:
        return rgb.copy()
    if not np.isfinite(level) or level < 0:
        raise ValueError('Perturbation levels must be finite and nonnegative')

    pixels = rgb.astype(np.float32)
    if family == 'noise':
        if rng is None:
            rng = np.random.default_rng(np.random.SeedSequence([seed, int(image_id)]))
        changed = pixels + level * rng.standard_normal(rgb.shape, dtype=np.float32)
    elif family == 'blur':
        radius = int(np.ceil(3 * level))
        changed = cv2.GaussianBlur(pixels, (2 * radius + 1,) * 2, sigmaX=level,
                                  sigmaY=level, borderType=cv2.BORDER_REFLECT_101)
    elif family == 'brightness':
        changed = level * pixels
    elif family == 'contrast':
        changed = 127.5 + level * (pixels - 127.5)
    return np.rint(np.clip(changed, 0, 255)).astype(np.uint8)


def native_scores(score_maps, shapes):
    """Crop BCHW network output to the valid top-left rectangle of each image."""
    if score_maps.ndim != 4 or score_maps.shape[:2] != (len(shapes), 1):
        raise ValueError('Expected one padded score map per native shape')
    h, w = score_maps.shape[-2:]
    if any(not (0 < height <= h and 0 < width <= w) for height, width in shapes):
        raise ValueError('A native shape exceeds the score map')
    return [score[:height, :width] for score, (height, width) in zip(score_maps[:, 0], shapes)]


class FixedPixelMetrics:
    """Accumulate Dice and IoU on native maps using one predetermined threshold."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.counts = np.zeros(4, dtype=np.int64)
        self.positive_dice = []

    def add(self, scores, target):
        if scores.shape != target.shape or target.dtype != np.bool_:
            raise ValueError('Expected aligned native scores and binary ground truth')
        predicted = scores >= self.threshold
        tp = int(np.count_nonzero(predicted & target))
        fp = int(np.count_nonzero(predicted)) - tp
        fn = int(np.count_nonzero(target)) - tp
        counts = Confusion(target.size - tp - fp - fn, fp, fn, tp)
        self.counts += (counts.tn, counts.fp, counts.fn, counts.tp)
        if tp + fn:
            self.positive_dice.append(counts.dice)
        return predicted, counts

    def summarize(self):
        counts = Confusion(*map(int, self.counts))
        return dict(dice=counts.dice, iou=counts.iou, precision=counts.precision, recall=counts.recall,
                    mean_positive_dice=float(np.mean(self.positive_dice)) if self.positive_dice else None,
                    tn=counts.tn, fp=counts.fp, fn=counts.fn, tp=counts.tp)
