"""Step 1 - Background (ambient) light estimation, after Peng & Cosman (2017).

The background light B is estimated from three candidates:
  B1  mean colour of the lowest-variance quadtree leaf (flat region)
  B2  mean colour of the lowest-blurriness quadtree leaf (far / hazy region)
  B3  mean colour of the 0.1 % blurriest pixels (no quadtree)
and fused per channel with a sigmoid weight driven by how bright the image is.
"""
import cv2
import numpy as np

from .utils import fill_holes, guided_filter_color, rgb2gray, rgb2y, sigmf

BLUR_RADII = (9, 17, 33, 65)


def blur_map_stages(img, win=7, radii=BLUR_RADII):
    """Blurriness map, returning every intermediate.

    Sharp areas change a lot when blurred, already-blurry (far) areas change
    little, so |Y - Gaussian(Y)| averaged over several scales measures sharpness.
    """
    Y = rgb2y(img)
    diffs = []
    for r in radii:
        g = cv2.GaussianBlur(Y, (r, r), sigmaX=r, sigmaY=r, borderType=cv2.BORDER_REPLICATE)
        diffs.append(np.abs(Y - g))
    rough = np.mean(diffs, axis=0)
    dilated = cv2.dilate(rough, np.ones((win, win), np.uint8))
    filled = fill_holes(dilated)
    refined = guided_filter_color(img, filled, r=3, eps=0.01)
    return dict(Y=Y, diffs=diffs, rough=rough, dilated=dilated,
                filled=filled, refined=refined)


def quadtree_min(score_fn, h, w):
    """Recursively keep the quadrant with the lowest score."""
    lef, rig, top, bot = 0, w - 1, 0, h - 1
    thr_s = (h * w) // 1024
    ss = float("inf")
    path = [(lef, rig, top, bot)]
    while ss > thr_s:
        r1 = lef + (rig - lef + 1) // 2
        b1 = top + (bot - top + 1) // 2
        subs = [(lef, r1, top, b1), (r1 + 1, rig, top, b1),
                (lef, r1, b1 + 1, bot), (r1 + 1, rig, b1 + 1, bot)]
        scores = [score_fn(*s) if (s[1] >= s[0] and s[3] >= s[2]) else np.inf
                  for s in subs]
        new = subs[int(np.argmin(scores))]          # first minimum, as in MATLAB
        if new == (lef, rig, top, bot):             # guard for tiny images
            break
        lef, rig, top, bot = new
        path.append(new)
        ss = abs(rig - lef) * abs(bot - top)
    return (lef, rig, top, bot), path


def region_mean_color(img, box):
    l, r, t, b = box
    return img[t:b + 1, l:r + 1].reshape(-1, 3).mean(axis=0)


def estimate_background_light(img, blur):
    """img: float64 RGB in [0,1]; blur: (refined) blurriness map."""
    h, w = img.shape[:2]
    gray = rgb2gray(img)

    box_var, path_var = quadtree_min(
        lambda l, r, t, b: np.var(gray[t:b + 1, l:r + 1]), h, w)
    box_blur, path_blur = quadtree_min(
        lambda l, r, t, b: np.mean(blur[t:b + 1, l:r + 1]), h, w)
    B1 = region_mean_color(img, box_var)
    B2 = region_mean_color(img, box_blur)

    numpx = max(1, (h * w) // 1000)
    order = np.argsort(1.0 - blur.ravel(), kind="stable")
    idx = order[-numpx:]
    B3 = img.reshape(-1, 3)[idx].mean(axis=0)

    cands = np.stack([B1, B2, B3])
    frac_bright = (img > 0.5).reshape(-1, 3).mean(axis=0)
    theta = sigmf(frac_bright, 32.0, 0.2)
    B = cands.min(axis=0) * (1 - theta) + cands.max(axis=0) * theta

    return dict(B=B, B_var=B1, B_blur=B2, B_px=B3, theta=theta,
                box_var=box_var, path_var=path_var,
                box_blur=box_blur, path_blur=path_blur, px_idx=idx)


def draw_quadtree(img_u8, res):
    """Overlay both quadtree searches and the blurriest pixels on the photo (RGB)."""
    h, w = img_u8.shape[:2]
    t = max(1, round(max(h, w) / 400))
    vis = img_u8.copy()

    def draw(path, color):
        for (l, r, tp, b) in path[1:-1]:
            cv2.rectangle(vis, (l, tp), (r, b), color, 1)
        l, r, tp, b = path[-1]
        cv2.rectangle(vis, (l, tp), (r, b), color, 2 * t)

    draw(res["path_var"], (0, 140, 255))      # blue: lowest-variance quadtree
    draw(res["path_blur"], (255, 50, 50))     # red: lowest-blurriness quadtree
    ys, xs = np.unravel_index(res["px_idx"], (h, w))
    step = max(1, len(ys) // 400)
    for y, x in zip(ys[::step], xs[::step]):  # yellow: 0.1 % blurriest pixels
        cv2.circle(vis, (int(x), int(y)), t, (255, 230, 0), -1)
    return vis
