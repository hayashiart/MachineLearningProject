"""LeafScan local inference server.

    python -m server.main

Endpoints
    GET  /health    server status, model name, device
    POST /predict   multipart form with the photo in the field "image"

Environment variables
    LEAFSCAN_WEIGHTS   comma-separated best.pt paths, all loaded and averaged
                       (default: runs/efficientnet_b0/best.pt,runs/effb0_field/best.pt)
    LEAFSCAN_PORT      port (default: 8000)

The /predict form field "model" picks which checkpoints vote: a run name
such as "effb0_field", or "all" (default) to average every loaded model.
"""
import base64
import io
import json
import os
import re
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request
from PIL import Image, ImageOps, UnidentifiedImageError

from ml import config
from ml.dataset import eval_transform
from ml.gradcam import overlay, predict_with_cam
from ml.model import load_checkpoint

DEFAULT_WEIGHTS = ",".join(str(config.RUNS_DIR / run / "best.pt") for run in ("efficientnet_b0", "effb0_field"))
WEIGHTS = [Path(p.strip()) for p in os.environ.get("LEAFSCAN_WEIGHTS", DEFAULT_WEIGHTS).split(",") if p.strip()]
PORT = int(os.environ.get("LEAFSCAN_PORT", 8000))
INFO_FILE = Path(__file__).resolve().parent / "disease_info.json"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024       # reject uploads over 12 MB

# Loaded once at start-up, never per request. MODELS maps run name -> (model, transform).
MODELS = {}
classes = None
for path in WEIGHTS:
    if not path.exists():
        raise SystemExit(f"Model weights not found at {path}. Train first: python -m ml.train")
    model, model_classes, ckpt = load_checkpoint(path, config.DEVICE)
    if classes is not None and model_classes != classes:
        raise SystemExit(f"{path} has different classes than the other checkpoints; they cannot be averaged.")
    classes = model_classes
    MODELS[path.parent.name] = (model, eval_transform(ckpt["img_size"]))
if not MODELS:
    raise SystemExit("LEAFSCAN_WEIGHTS is empty.")
with open(INFO_FILE, encoding="utf-8") as f:
    DISEASE_INFO = json.load(f)
model_lock = threading.Lock()                              # one prediction at a time


def split_label(label):
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight', False)."""
    crop, _, disease = label.partition("___")
    crop = crop.replace("_", " ").strip()
    disease = disease.replace("_", " ").strip() or "Unknown"
    return crop, disease, disease.lower() == "healthy"


def lookup_info(disease):
    """Find the description and advice for a disease name by keyword."""
    key = re.sub(r"[^a-z]", "", disease.lower())
    for name in sorted(DISEASE_INFO["diseases"], key=len, reverse=True):   # longest keyword first
        if name in key:
            return DISEASE_INFO["diseases"][name]
    return DISEASE_INFO["default"]


def image_to_base64_png(image, max_side=512):
    image = image.copy()
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@app.get("/health")
def health():
    return jsonify(status="ok", models=list(MODELS), device=str(config.DEVICE),
                   classes=len(classes), threshold=config.CONFIDENCE_THRESHOLD)


def run_models(image, names):
    """Average the probabilities of the named models. The CAM comes from the last one."""
    total, cam = None, None
    for name in names:
        model, transform = MODELS[name]
        x = transform(image).unsqueeze(0).to(config.DEVICE)
        probs, cam = predict_with_cam(model, x)
        total = probs if total is None else total + probs
    return total / len(names), cam


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="Send the photo as multipart form data in the field 'image'."), 400
    try:
        image = Image.open(file.stream)
        image = ImageOps.exif_transpose(image).convert("RGB")   # respect phone camera rotation
    except (UnidentifiedImageError, OSError):
        return jsonify(error="The uploaded file is not a readable image."), 400

    want_heatmap = request.values.get("heatmap", "1") != "0"
    choice = request.values.get("model", "all")
    names = list(MODELS) if choice == "all" else [choice]
    if choice != "all" and choice not in MODELS:
        return jsonify(error=f"Unknown model '{choice}'. Loaded: {', '.join(MODELS)} or 'all'."), 400

    started = time.perf_counter()
    with model_lock:
        probs, cam = run_models(image, names)
    inference_ms = round((time.perf_counter() - started) * 1000, 1)

    conf, idx = probs.topk(min(3, len(classes)))
    top3 = [{"label": classes[i], "confidence": round(c, 4)} for c, i in zip(conf.tolist(), idx.tolist())]
    label, confidence = top3[0]["label"], top3[0]["confidence"]
    crop, disease, healthy = split_label(label)
    info = lookup_info(disease)

    return jsonify(
        models=names,
        label=label,
        crop=crop,
        disease=disease,
        healthy=healthy,
        confidence=confidence,
        uncertain=confidence < config.CONFIDENCE_THRESHOLD,
        top3=top3,
        description=info["description"],
        advice=info["advice"],
        heatmap=image_to_base64_png(overlay(image, cam)) if want_heatmap else None,
        inference_ms=inference_ms,
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="The image is too large. Resize it before uploading."), 413


if __name__ == "__main__":
    print(f"LeafScan server: models {', '.join(MODELS)} on {config.DEVICE}, {len(classes)} classes")
    # 0.0.0.0 makes the server reachable from a phone on the same Wi-Fi.
    app.run(host="0.0.0.0", port=PORT, debug=False)
