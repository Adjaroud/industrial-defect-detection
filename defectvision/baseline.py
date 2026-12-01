"""Top Hat / Black Hat scoring on native RGB images."""

import cv2
import numpy as np

DEFAULT_KERNELS = (7, 15, 31)
SCORE_LEVELS = np.arange(256, dtype=np.float64) / 255


class MorphologicalBaseline:
    """Compute native-resolution score maps using centered square kernels."""

    def __init__(self, kernel_sizes=DEFAULT_KERNELS):
        self.sizes = tuple(kernel_sizes)
        if (not self.sizes or any(not isinstance(size, int) or size < 3 or size % 2 == 0 for size in self.sizes)
                or len(set(self.sizes)) != len(self.sizes)):
            raise ValueError('Kernel sizes must be distinct odd integers of at least 3 pixels')
        self.kernels = {size: cv2.getStructuringElement(cv2.MORPH_RECT, (size, size)) for size in self.sizes}

    def responses(self, rgb):
        """Return the unsigned 8-bit contrast response for each configured size."""
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError('Expected a non-empty native RGB uint8 image shaped HxWx3')
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        responses = {}
        for size, kernel in self.kernels.items():
            bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel, borderType=cv2.BORDER_REPLICATE)
            dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel, borderType=cv2.BORDER_REPLICATE)
            responses[size] = cv2.max(bright, dark)
        return responses

    def score_map(self, rgb):
        """Return the unthresholded response on the fixed [0, 1] contrast scale."""
        responses = iter(self.responses(rgb).values())
        combined = next(responses)
        for response in responses:
            combined = cv2.max(combined, response)
        return SCORE_LEVELS[combined]
