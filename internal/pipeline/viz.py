"""Turn arrays into displayable, browser-ready images (all RGB internally)."""
import base64

import cv2
import numpy as np

_CMAPS = {
    "jet": cv2.COLORMAP_JET,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "hot": cv2.COLORMAP_HOT,
    "inferno": cv2.COLORMAP_INFERNO,
}


def to_u8(x):
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


def photo(img):
    return to_u8(img)


def gray(m, vmin=0.0, vmax=1.0):
    n = (m - vmin) / max(vmax - vmin, 1e-12)
    g = to_u8(n)
    return np.repeat(g[..., None], 3, axis=-1)


def autogray(m, pct=99.0):
    """Grey map scaled to [min, pct-percentile], for maps with small values."""
    return gray(m, float(m.min()), float(np.percentile(m, pct)))


def colormap(m, name="viridis", vmin=0.0, vmax=1.0):
    n = to_u8((m - vmin) / max(vmax - vmin, 1e-12))
    bgr = cv2.applyColorMap(n, _CMAPS[name])
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def channel(img, c):
    """Show a single channel in its own colour (e.g. red channel as shades of red)."""
    out = np.zeros_like(img)
    out[..., c] = img[..., c]
    return to_u8(out)


def encode(rgb_u8, fmt=".jpg", quality=92):
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if fmt == ".jpg" else []
    ok, buf = cv2.imencode(fmt, bgr, params)
    if not ok:
        raise RuntimeError("image encoding failed")
    mime = "image/jpeg" if fmt == ".jpg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def encode_png(rgb_u8):
    return encode(rgb_u8, ".png")
