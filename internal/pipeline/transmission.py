"""Step 3 - Transmission estimation with the Underwater Dark Channel Prior
(UDCP, Drews et al. 2016), which only uses the green and blue channels.

    t_raw = 1 - omega * min_{y in patch} min_{c in {g,b}} I^c(y) / B^c
    t     = guided_filter(I, t_raw)
"""
import numpy as np

from .utils import dark_channel, guided_filter_color


def estimate_transmission_udcp(img, B, patch=15, omega=1.0, t_min=0.0,
                               gf_r=30, gf_eps=1e-3):
    B = np.maximum(np.asarray(B, dtype=np.float64), 1e-6)
    norm = img / B[None, None, :]
    udcp = dark_channel(norm, channels=(1, 2), patch=patch)
    t_raw = np.clip(1.0 - omega * udcp, t_min, 1.0)
    t = np.clip(guided_filter_color(img, t_raw, r=gf_r, eps=gf_eps), 0.0, 1.0)
    return dict(t=t, t_raw=t_raw, udcp=udcp)


def relative_depth(t, eps=1e-3):
    """Beer-Lambert: t = exp(-beta d)  ->  beta*d = -ln t, normalised to [0,1]."""
    d = -np.log(np.maximum(t, eps))
    return (d - d.min()) / (d.max() - d.min() + 1e-12)
