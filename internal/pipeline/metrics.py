"""Full-reference quality metrics (compare a restored image against a reference)."""
import cv2
import numpy as np


def match_size(ref: np.ndarray, like: np.ndarray) -> np.ndarray:
    """Resize the reference to the processed image's resolution."""
    h, w = like.shape[:2]
    if ref.shape[:2] == (h, w):
        return ref
    return cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA)


def snr_db(ref: np.ndarray, out: np.ndarray) -> float:
    """Signal-to-noise ratio in dB, treating (ref - out) as noise:

        SNR = 10 log10( sum(ref^2) / sum((ref - out)^2) )

    Higher is better (the output is closer to the reference).
    """
    noise = float(np.sum((ref - out) ** 2))
    if noise == 0:
        return float("inf")
    return 10.0 * np.log10(float(np.sum(ref ** 2)) / noise)
