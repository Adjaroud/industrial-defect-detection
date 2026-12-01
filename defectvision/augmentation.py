"""Reproducible, image-only photometric augmentation on native uint8 pixels."""

from dataclasses import dataclass
from hashlib import blake2s

import numpy as np

DEFAULT_RANGES = {
    'noise': (0., 25.),
    'blur': (0., 2.),
    'brightness': (.6, 1.4),
    'contrast': (.5, 1.5),
}


@dataclass(frozen=True)
class PhotometricAugmentation:
    seed: int = 42
    clean_probability: float = .5
    noise: tuple[float, float] = DEFAULT_RANGES['noise']
    blur: tuple[float, float] = DEFAULT_RANGES['blur']
    brightness: tuple[float, float] = DEFAULT_RANGES['brightness']
    contrast: tuple[float, float] = DEFAULT_RANGES['contrast']

    def __post_init__(self):
        if not 0 <= self.clean_probability <= 1 or not 0 <= self.seed < 2**32:
            raise ValueError('Expected a clean probability in [0,1] and a uint32 seed')
        for family in DEFAULT_RANGES:
            low, high = getattr(self, family)
            if not (0 <= low <= high and np.isfinite(high)):
                raise ValueError(f'Invalid augmentation range for {family}')

    def config(self):
        return dict(method='native_photometric_pcg64_v1', seed=self.seed, clean_probability=self.clean_probability,
                    ranges={family: list(getattr(self, family)) for family in DEFAULT_RANGES})

    def __call__(self, pixels, image_id, epoch):
        from defectvision.robustness import perturb

        digest = blake2s(image_id.encode('utf-8'), digest_size=8).digest()
        identity = int.from_bytes(digest, 'little')
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, identity]))
        if rng.random() < self.clean_probability:
            return pixels
        family = tuple(DEFAULT_RANGES)[rng.integers(len(DEFAULT_RANGES))]
        level = rng.uniform(*getattr(self, family))
        return perturb(pixels, family, level, image_id, rng=rng)


def add_photometric_arguments(parser):
    parser.add_argument('--photometric-augmentation', action='store_true')
    parser.add_argument('--augmentation-clean-probability', type=float, default=.5)
    for family, bounds in DEFAULT_RANGES.items():
        parser.add_argument(f'--augmentation-{family}', type=float, nargs=2, metavar=('MIN', 'MAX'), default=bounds)


def photometric_from_args(args):
    if not args.photometric_augmentation:
        return None
    return PhotometricAugmentation(args.seed, args.augmentation_clean_probability,
                                   **{family: tuple(getattr(args, f'augmentation_{family}')) for family in DEFAULT_RANGES})
