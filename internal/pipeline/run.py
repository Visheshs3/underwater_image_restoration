"""End-to-end pipeline that records every intermediate result for the UI."""
import time
from dataclasses import dataclass

import numpy as np

from . import viz
from .background_light import (BLUR_RADII, blur_map_stages, draw_quadtree,
                               estimate_background_light)
from .color_compensation import compensate_red
from .corrections import apply_bright_region_correction
from .metrics import match_size, snr_db
from .recovery import clipping_stats, recover_scene_radiance
from .transmission import estimate_transmission_udcp, relative_depth
from .utils import limit_size


@dataclass
class Params:
    max_side: int = 1024       # downscale large uploads for speed
    red_compensation: bool = True
    patch: int = 15            # UDCP patch size
    t0: float = 0.1            # lower bound on t during recovery

    @classmethod
    def from_form(cls, form):
        p = cls()
        def num(key, cast, lo, hi):
            v = form.get(key)
            if v in (None, ""):
                return getattr(p, key)
            return min(max(cast(v), lo), hi)
        p.max_side = num("max_side", int, 0, 4096)
        p.patch = num("patch", int, 3, 61) | 1          # odd
        p.t0 = num("t0", float, 0.01, 0.9)
        rc = form.get("red_compensation")
        if rc is not None:
            p.red_compensation = str(rc).lower() in ("1", "true", "on", "yes")
        return p


def _img(src, label, caption=None):
    return {"src": src, "label": label, "caption": caption}


def _rgb(v):
    return [int(round(float(x) * 255)) for x in np.clip(v, 0, 1)]


def _fmt3(v):
    return "(" + ", ".join(f"{x:.3f}" for x in v) + ")"


def run_pipeline(original, params: Params | None = None, reference=None):
    """`reference` (optional, RGB in [0, 1]) enables the SNR comparison on the final step."""
    p = params or Params()
    timings = {}
    clock = time.perf_counter

    img = limit_size(original, p.max_side)
    h, w = img.shape[:2]
    E = viz.encode
    steps = []

    # 0 - input -------------------------------------------------------------
    means = img.reshape(-1, 3).mean(0)
    steps.append(dict(
        id="input", title="Input image",
        layout="hero",
        images=[_img(E(viz.photo(img)), "Input I")],
        stats=[{"label": "Resolution", "value": f"{w} × {h}"
                + ("" if img.shape == original.shape else
                   f"  (resized from {original.shape[1]} × {original.shape[0]})")},
               {"label": "Mean R, G, B", "value": _fmt3(means)}],
    ))

    # 1 - red compensation --------------------------------------------------
    t_ = clock()
    if p.red_compensation:
        comp, gap = compensate_red(img)
    else:
        comp, gap = img.copy(), 0.0
    timings["red_compensation"] = clock() - t_
    steps.append(dict(
        id="red", title="Red channel compensation",
        layout="grid",
        images=[_img(E(viz.photo(img)), "Before"),
                _img(E(viz.photo(comp)), "After compensation"),
                _img(E(viz.channel(img, 0)), "Red channel before"),
                _img(E(viz.channel(comp, 0)), "Red channel after")],
        stats=[{"label": "Green − red gap", "value": f"{gap:.3f}"},
               {"label": "Mean RGB before", "value": _fmt3(img.reshape(-1, 3).mean(0))},
               {"label": "Mean RGB after", "value": _fmt3(comp.reshape(-1, 3).mean(0))}],
    ))

    # 2 - blurriness map: multi-scale differences ---------------------------
    t_ = clock()
    bm = blur_map_stages(comp)
    timings["blurriness_map"] = clock() - t_
    vmax = float(np.percentile(bm["filled"], 99))
    steps.append(dict(
        id="blur-scales", title="Blurriness map: multi-scale differences",
        layout="grid",
        images=[_img(E(viz.gray(bm["Y"])), "Luminance Y")]
        + [_img(E(viz.gray(d, 0, vmax)), f"|Y − G{r}(Y)|") for d, r in zip(bm["diffs"], BLUR_RADII)]
        + [_img(E(viz.gray(bm["rough"], 0, vmax)), "Average of the four")],
    ))

    # 3 - blurriness map: refinement ----------------------------------------
    change = np.abs(bm["refined"] - bm["filled"])
    steps.append(dict(
        id="blur-refine", title="Blurriness map: refinement",
        layout="grid",
        images=[_img(E(viz.gray(bm["rough"], 0, vmax)), "Rough map"),
                _img(E(viz.gray(bm["dilated"], 0, vmax)), "After dilation"),
                _img(E(viz.gray(bm["filled"], 0, vmax)), "After hole filling"),
                _img(E(viz.gray(bm["refined"], 0, vmax)), "After guided filter"),
                _img(E(viz.colormap(change, "hot", 0, max(float(change.max()), 1e-6))),
                     "What the guided filter changed")],
    ))

    # 4 - background light ---------------------------------------------------
    t_ = clock()
    bl = estimate_background_light(comp, bm["refined"])
    timings["background_light"] = clock() - t_
    B = bl["B"]
    blur_vis = viz.colormap(bm["refined"], "viridis",
                            float(bm["refined"].min()), float(bm["refined"].max()) + 1e-12)
    steps.append(dict(
        id="background", title="Background light estimation",
        layout="grid",
        images=[_img(E(draw_quadtree(viz.photo(comp), bl)), "Quadtree searches"),
                _img(E(blur_vis), "Refined blurriness map (dark = far)")],
        legend=[{"label": "Lowest-variance quadtree (B₁)", "rgb": [0, 140, 255]},
                {"label": "Lowest-blurriness quadtree (B₂)", "rgb": [255, 50, 50]},
                {"label": "0.1 % blurriest pixels (B₃)", "rgb": [255, 230, 0]}],
        swatches=[{"label": "B₁ variance quadtree", "rgb": _rgb(bl["B_var"])},
                  {"label": "B₂ blurriness quadtree", "rgb": _rgb(bl["B_blur"])},
                  {"label": "B₃ blurriest 0.1 %", "rgb": _rgb(bl["B_px"])},
                  {"label": "Final B", "rgb": _rgb(B), "final": True}],
        stats=[{"label": "θ (R, G, B)", "value": _fmt3(bl["theta"])},
               {"label": "B (R, G, B)", "value": _fmt3(B)}],
    ))

    # 5 - transmission -------------------------------------------------------
    t_ = clock()
    tr = estimate_transmission_udcp(comp, B, patch=p.patch)
    t = tr["t"]
    depth = relative_depth(t)
    timings["transmission"] = clock() - t_
    steps.append(dict(
        id="transmission", title="Transmission map (UDCP)",
        layout="grid",
        images=[_img(E(viz.gray(tr["udcp"])), "UDCP dark channel (G, B)"),
                _img(E(viz.gray(tr["t_raw"])), "Raw transmission (blocky)"),
                _img(E(viz.gray(t)), "Refined transmission t"),
                _img(E(viz.colormap(depth, "jet")), "Relative depth (red = far)")],
        stats=[{"label": "t range", "value": f"[{t.min():.3f}, {t.max():.3f}]"},
               {"label": "Mean t", "value": f"{t.mean():.3f}"}],
    ))

    # 6 - baseline radiance recovery ----------------------------------------
    t_ = clock()
    J_base_raw = recover_scene_radiance(comp, B, t, p.t0, clip=False)
    J_base = np.clip(J_base_raw, 0, 1)
    cs_base = clipping_stats(J_base_raw)
    timings["recovery_baseline"] = clock() - t_
    steps.append(dict(
        id="recovery", title="Scene radiance recovery (proposal pipeline)",
        layout="hero",
        images=[_img(E(viz.photo(J_base)), "Restored J (proposal)")],
        stats=[{"label": "Pixels clipped at 1", "value": f"{cs_base['over_pct']:.1f} %"},
               {"label": "Pixels clipped at 0", "value": f"{cs_base['under_pct']:.1f} %"},
               {"label": "Mean RGB", "value": _fmt3(J_base.reshape(-1, 3).mean(0))}],
    ))

    # 7 - OUR ADDITION: bright-region correction ------------------------------
    t_ = clock()
    t_corr, c = apply_bright_region_correction(t, img)
    J_final_raw = recover_scene_radiance(comp, B, t_corr, p.t0, clip=False)
    J_final = np.clip(J_final_raw, 0, 1)
    cs_corr = clipping_stats(J_final_raw)
    timings["bright_region_correction"] = clock() - t_
    steps.append(dict(
        id="bright-correction", title="Bright-region transmission correction", novel=True,
        layout="grid",
        images=[_img(E(viz.gray(c)), "Correction term"),
                _img(E(viz.gray(t)), "t before"),
                _img(E(viz.gray(t_corr)), "t after correction")],
        compare={"left": _img(E(viz.photo(J_base)), "Without correction"),
                 "right": _img(E(viz.photo(J_final)), "With bright-region correction")},
        stats=[{"label": "Clipped at 1", "value": f"{cs_base['over_pct']:.1f} % → {cs_corr['over_pct']:.1f} %"},
               {"label": "Clipped at 0", "value": f"{cs_base['under_pct']:.1f} % → {cs_corr['under_pct']:.1f} %"},
               {"label": "Max correction", "value": f"{c.max():.3f}"}],
    ))

    # 8 - final ---------------------------------------------------------------
    metrics = None
    if reference is not None:
        ref = match_size(reference, img)
        snr_in, snr_base, snr_ours = (snr_db(ref, x) for x in (img, J_base, J_final))
        metrics = dict(
            title="SNR against the reference image",
            unit="dB",
            items=[{"label": "Input", "value": round(snr_in, 2)},
                   {"label": "Original method", "value": round(snr_base, 2)},
                   {"label": "Our method", "value": round(snr_ours, 2), "ours": True}],
            delta=round(snr_ours - snr_base, 2),
            note="SNR = 10·log₁₀(Σ ref² / Σ (ref − out)²). Higher means closer to the reference.",
        )
    final_src = E(viz.photo(J_final), quality=95)
    steps.append(dict(
        id="final", title="Final restored image",
        layout="final",
        images=[_img(final_src, "Final result")],
        compare={"left": _img(E(viz.photo(img)), "Input"),
                 "right": _img(final_src, "Final result")},
        compare_alt={"left": _img(E(viz.photo(J_base)), "Proposal pipeline"),
                     "right": _img(final_src, "With our correction")},
        download=viz.encode_png(viz.photo(J_final)),
        metrics=metrics,
        stats=[{"label": "Mean RGB in", "value": _fmt3(means)},
               {"label": "Mean RGB out", "value": _fmt3(J_final.reshape(-1, 3).mean(0))}],
    ))

    for i, s in enumerate(steps):
        s["number"] = i
        s.setdefault("novel", False)
    return dict(steps=steps, timings={k: round(v, 3) for k, v in timings.items()},
                total_time=round(sum(timings.values()), 3), size=[w, h])
