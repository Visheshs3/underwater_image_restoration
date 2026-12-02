"""Our addition (not in the original proposal): bright-region transmission correction.

Where the green and blue channels are both bright, UDCP under-estimates t, so
(I - B)/t blows those pixels out to white. We add a term to t that is 0 for dark
pixels and grows smoothly for bright ones, before the radiance is recovered:
    c(x)   = exp(-1 / (tan(pi * min(I_g, I_b) / 2.75) / 0.5))
    t'(x)  = clip(t(x) + c(x), 0, 1)
"""
import numpy as np


def bright_region_correction(img, eps=1e-6):
    m = img[..., 1:3].min(axis=-1)               # min(I_g, I_b) per pixel
    x = np.tan(np.pi * m / 2.75)
    return np.exp(-1.25 / np.maximum(x, eps))     # eps avoids 1/0 when m = 0


def apply_bright_region_correction(t, img):
    c = bright_region_correction(img)
    return np.clip(t + c, 0.0, 1.0), c

