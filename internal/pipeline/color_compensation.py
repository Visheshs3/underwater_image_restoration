"""Step 2 - Red channel compensation.

Red is absorbed within a few metres of water. The well-preserved green channel
is used to put red back, proportional to the global energy gap between them.
"""
import numpy as np


def compensate_red(img, alpha=1.0):
    R, G = img[..., 0], img[..., 1]
    gap = max(G.mean() - R.mean(), 0.0)          # how much red is missing overall
    out = img.copy()
    out[..., 0] = R + alpha * gap * (1 - R) * G
    return out, gap
