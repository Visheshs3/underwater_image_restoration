"""Shared low-level helpers (loading, colour conversions, filters)."""
import cv2
import numpy as np
from skimage.morphology import reconstruction


def decode_rgb01(data: bytes) -> np.ndarray:
    """Decode raw file bytes into a float64 RGB image in [0, 1]."""
    buf = np.frombuffer(data, np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
    if im is None:
        raise ValueError("Could not decode the uploaded file as an image.")
    maxval = np.iinfo(im.dtype).max if np.issubdtype(im.dtype, np.integer) else 1.0
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float64) / maxval


def load_rgb01(path) -> np.ndarray:
    with open(path, "rb") as f:
        return decode_rgb01(f.read())


def limit_size(img: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale so the longest side is at most max_side (0 = no limit)."""
    h, w = img.shape[:2]
    if not max_side or max(h, w) <= max_side:
        return img
    s = max_side / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def rgb2gray(img):
    """MATLAB rgb2gray coefficients."""
    return (0.298936021293775 * img[..., 0] + 0.587043074451121 * img[..., 1]
            + 0.114020904255103 * img[..., 2])


def rgb2y(img):
    """Luma (Y of YCbCr), MATLAB's formula."""
    return (16.0 + 65.481 * img[..., 0] + 128.553 * img[..., 1] + 24.966 * img[..., 2]) / 255.0


def sigmf(x, a, c):
    return 1.0 / (1.0 + np.exp(-a * (x - c)))


def fill_holes(img):
    """Morphological hole filling by reconstruction (erosion)."""
    seed = img.copy()
    seed[1:-1, 1:-1] = img.max()
    return reconstruction(seed, img, method="erosion")


def guided_filter_color(I, p, r=3, eps=0.01):
    """Colour-guided filter (He et al.).

    Finds a local linear model q = a*I + b that reproduces p while snapping its
    edges to the edges of the guide image I.
    """
    ksize = (2 * r + 1, 2 * r + 1)

    def box(x):
        return cv2.boxFilter(x, -1, ksize, normalize=True, borderType=cv2.BORDER_REPLICATE)

    mean_I = np.stack([box(I[..., c]) for c in range(3)], axis=-1)
    mean_p = box(p)
    cov_Ip = np.stack([box(I[..., c] * p) for c in range(3)], axis=-1) \
        - mean_I * mean_p[..., None]

    sigma = np.empty(I.shape[:2] + (3, 3))
    for i in range(3):
        for j in range(i, 3):
            v = box(I[..., i] * I[..., j]) - mean_I[..., i] * mean_I[..., j]
            sigma[..., i, j] = sigma[..., j, i] = v
    sigma += eps * np.eye(3)

    a = np.linalg.solve(sigma, cov_Ip[..., None])[..., 0]   # HxWx3
    b = mean_p - (a * mean_I).sum(axis=-1)
    mean_a = np.stack([box(a[..., c]) for c in range(3)], axis=-1)
    return (mean_a * I).sum(axis=-1) + box(b)


def min_filter(x, patch=7):
    """Minimum over a patch x patch window (grey erosion with a flat kernel)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return cv2.erode(x, kernel, borderType=cv2.BORDER_REPLICATE)


def dark_channel(img, channels=(0, 1, 2), patch=15):
    """channels=(0,1,2) -> DCP (He et al.);  channels=(1,2) -> UDCP (Drews et al.)."""
    return min_filter(img[..., list(channels)].min(axis=-1), patch)
