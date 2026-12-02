"""Flask backend for the underwater image restoration demo.

Run:  python app.py      then open http://127.0.0.1:5000
"""
import os
import traceback
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import cv2
from flask import Flask, abort, jsonify, render_template, request, send_file
from werkzeug.exceptions import HTTPException

from pipeline import Params, run_pipeline
from pipeline.utils import decode_rgb01

BASE = Path(__file__).resolve().parent
# Sample images (UIEB subset). Override with the SAMPLES_DIR environment variable.
SAMPLES_DIR = Path(os.environ.get("SAMPLES_DIR", BASE.parent / "datasets" / "underwater"))
RAW_DIR = SAMPLES_DIR / "raw-890"
REF_DIR = SAMPLES_DIR / "reference-890"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024


def _sample_names():
    if not RAW_DIR.is_dir():
        return []
    return sorted((f.name for f in RAW_DIR.iterdir() if f.suffix.lower() in IMAGE_EXT),
                  key=lambda n: (len(n), n))


def _sample_path(directory: Path, name: str) -> Path:
    if name not in _sample_names():
        abort(404)
    return directory / name


def _reference_for(name: str):
    """Reference image for a sample (or an upload with the same file name), if one exists."""
    path = REF_DIR / Path(name).name
    if not name or not path.is_file():
        return None
    try:
        return decode_rgb01(path.read_bytes())
    except ValueError:
        return None


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/samples")
def samples():
    return jsonify([{"name": n, "thumb": f"/api/samples/{n}/thumb"} for n in _sample_names()])


@lru_cache(maxsize=64)
def _thumb_bytes(name: str) -> bytes:
    img = cv2.imread(str(RAW_DIR / name), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = 240 / max(h, w)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


@app.get("/api/samples/<name>/thumb")
def sample_thumb(name):
    _sample_path(RAW_DIR, name)
    return send_file(BytesIO(_thumb_bytes(name)), mimetype="image/jpeg", max_age=3600)


@app.post("/api/process")
def process():
    try:
        params = Params.from_form(request.form)
        if "image" in request.files and request.files["image"].filename:
            data = request.files["image"].read()
            name = request.files["image"].filename
        elif request.form.get("sample"):
            name = request.form["sample"]
            data = _sample_path(RAW_DIR, name).read_bytes()
        else:
            return jsonify(error="No image was provided."), 400

        img = decode_rgb01(data)
        return jsonify(run_pipeline(img, params, reference=_reference_for(name)))
    except HTTPException:
        raise
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:  # surface pipeline errors in the UI during demos
        traceback.print_exc()
        return jsonify(error=f"Pipeline failed: {e}"), 500


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File is too large (limit 40 MB)."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
