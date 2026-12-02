"""Step 4 - Scene radiance recovery by inverting the image formation model.

    I = J t + B (1 - t)   ->   J = (I - B) / max(t, t0) + B
"""
import numpy as np


def recover_scene_radiance(img, B, t, t0=0.1, clip=True):
    B = np.asarray(B, dtype=np.float64)[None, None, :]
    J = (img - B) / np.maximum(t, t0)[..., None] + B
    return np.clip(J, 0.0, 1.0) if clip else J


def clipping_stats(J_unclipped):
    """Fraction of pixels that left the displayable range (any channel)."""
    over = (J_unclipped > 1.0).any(-1)
    under = (J_unclipped < 0.0).any(-1)
    return dict(over=over, under=under,
                over_pct=100.0 * over.mean(), under_pct=100.0 * under.mean())
