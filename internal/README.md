# Underwater Image Restoration: interactive demo

A Flask app that runs our shallow-water restoration pipeline on an uploaded image and shows
every intermediate result as a scrolling walkthrough, ending with the final restored image.

## Setup

```bash
# Debian/Ubuntu only, if venv is missing:  sudo apt install python3-venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.

The sample strip on the landing page reads from `../datasets/underwater/raw-890`. Point it elsewhere with
`SAMPLES_DIR=/path/to/underwater python app.py`.

## Using it

- Drag and drop an image anywhere on the page, click the drop zone to browse, or pick a sample.
- Scroll through the steps, or use **← / →** (or **PgUp / PgDn**, which presentation clickers send) to move between them.
- Click any image to see it full screen.
- **Parameters** (top right) changes the image size limit, red compensation, patch size and t₀, then re-runs on the same image.
- Comparisons can be viewed **side by side** or with a draggable **slider**.

## Pipeline

| # | Step | Source | Code |
|---|------|--------|------|
| 1 | Red channel compensation | Proposal | `pipeline/color_compensation.py` |
| 2–3 | Blurriness map (multi-scale, dilation, hole filling, guided filter) | Peng & Cosman 2017 | `pipeline/background_light.py` |
| 4 | Background light (quadtree candidates + sigmoid fusion) | Peng & Cosman 2017 | `pipeline/background_light.py` |
| 5 | Transmission with UDCP + guided-filter refinement | Drews et al. 2016 | `pipeline/transmission.py` |
| 6 | Scene radiance recovery | Image formation model | `pipeline/recovery.py` |
| 7 | **Bright-region transmission correction** | Our addition | `pipeline/corrections.py` |
| 8 | Final result (vs. input, vs. proposal pipeline) | | `pipeline/run.py` |

`pipeline/run.py` wires the steps together and records every intermediate for the UI;
`app.py` is the HTTP layer. The original exploration notebook is kept as
`first_phase_backup.ipynb`.
