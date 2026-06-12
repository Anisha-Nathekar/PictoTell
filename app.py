"""
app.py
======
Flask web application for the Image Caption Generator.

All paths and settings come from config.py.
The model must be trained before the app can generate captions.

Routes
------
GET  /               — Home page (upload form)
POST /generate       — Process uploaded image → caption
GET  /result/<id>    — Show a specific result
GET  /history        — All past captions
GET  /performance    — Model metrics & graphs
GET  /delete/<id>    — Delete a history record
GET  /api/status     — JSON health-check

Run
---
    python app.py
"""

import os
import sys
import json
import uuid
import pickle
import traceback
from datetime import datetime

import numpy as np
from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, jsonify, send_from_directory,
)
from werkzeug.utils import secure_filename

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import config
from database.db import (
    init_db, insert_caption, get_all_captions,
    get_caption_by_id, delete_caption, get_stats,
)


# ──────────────────────────────────────────────────────────────────────────────
# FLASK SETUP
# ──────────────────────────────────────────────────────────────────────────────

app = Flask(
    __name__,
    template_folder=os.path.join("app", "templates"),
    static_folder="static",
)
app.secret_key = "caption_generator_msc_2024"
app.config["UPLOAD_FOLDER"]        = config.UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"]   = config.MAX_UPLOAD_MB * 1024 * 1024

os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)
init_db(config.DB_PATH)


# ──────────────────────────────────────────────────────────────────────────────
# MODEL LOADING  (once, on first request)
# ──────────────────────────────────────────────────────────────────────────────

_model     = None
_tokenizer = None
_extractor = None
_model_cfg = None


def load_model():
    """
    Load the trained model, tokeniser, and feature extractor into memory.
    Returns True on success, raises RuntimeError if any artefact is missing.
    """
    global _model, _tokenizer, _extractor, _model_cfg

    if _model is not None:
        return True

    # Check all required artefacts exist
    missing = []
    for path, label in [
        (config.MODEL_BEST_PATH,   "caption_model_best.keras"),
        (config.TOKENIZER_PATH,    "tokenizer.pkl"),
        (config.MODEL_CONFIG_PATH, "model_config.json"),
    ]:
        if not os.path.isfile(path):
            missing.append(f"  • {label}  ({path})")

    if missing:
        raise RuntimeError(
            "Model artefacts not found. Train the model first:\n\n"
            "    python training/train.py\n\n"
            "Missing files:\n" + "\n".join(missing)
        )

    import tensorflow as tf
    from models.attention import BahdanauAttention
    from utils.feature_extraction import build_feature_extractor

    with open(config.MODEL_CONFIG_PATH) as f:
        _model_cfg = json.load(f)

    with open(config.TOKENIZER_PATH, "rb") as f:
        _tokenizer = pickle.load(f)

    _model = tf.keras.models.load_model(
        config.MODEL_BEST_PATH,
        custom_objects={"BahdanauAttention": BahdanauAttention},
    )

    _extractor = build_feature_extractor()

    app.logger.info("[App] Model loaded successfully.")
    return True


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in config.ALLOWED_EXT
    )


def unique_filename(original: str) -> str:
    ext = original.rsplit(".", 1)[-1].lower()
    return f"{uuid.uuid4().hex}.{ext}"


def run_inference(image_path: str,
                  search_type: str = "beam",
                  beam_width: int  = 5,
                  length_mode: str = "medium") -> dict:
    """
    Run full inference on a saved image file.
    Assumes load_model() has already been called successfully.

    Returns dict: caption, all_captions, search_type, length_mode
    """
    from utils.feature_extraction import extract_single_feature
    from utils.caption_generator  import generate_caption_greedy, generate_top3_captions

    max_length = _model_cfg["max_length"]
    feature    = extract_single_feature(image_path, _extractor)  # (1, 49, 2048)

    if search_type == "greedy":
        caption      = generate_caption_greedy(
            _model, _tokenizer, feature, max_length, length_mode
        )
        all_captions = [caption]
    else:
        all_captions = generate_top3_captions(
            _model, _tokenizer, feature, max_length,
            beam_width=beam_width, length_control=length_mode,
        )
        caption = all_captions[0]

    return {
        "caption"     : caption,
        "all_captions": all_captions,
        "search_type" : search_type,
        "length_mode" : length_mode,
    }


# ──────────────────────────────────────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    stats        = get_stats(config.DB_PATH)
    model_ready  = _model is not None
    # Check whether artefacts exist even if not yet loaded
    artefacts_ok = all(
        os.path.isfile(p) for p in [
            config.MODEL_BEST_PATH,
            config.TOKENIZER_PATH,
            config.MODEL_CONFIG_PATH,
        ]
    )
    return render_template(
        "index.html",
        stats       = stats,
        model_ready = model_ready,
        artefacts_ok= artefacts_ok,
    )


@app.route("/generate", methods=["POST"])
def generate():
    """Handle image upload and caption generation."""
    # Ensure model is loaded
    try:
        load_model()
    except RuntimeError as e:
        flash(str(e), "danger")
        return redirect(url_for("index"))

    if "image" not in request.files:
        flash("No image selected.", "warning")
        return redirect(url_for("index"))

    file = request.files["image"]
    if not file or file.filename == "":
        flash("No file selected.", "warning")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash(
            f"Invalid file type '{file.filename.rsplit('.',1)[-1]}'. "
            "Please upload JPG, PNG, GIF, or WEBP.",
            "danger",
        )
        return redirect(url_for("index"))

    # Save uploaded image
    safe_name   = secure_filename(file.filename)
    uniq_name   = unique_filename(safe_name)
    save_path   = os.path.join(app.config["UPLOAD_FOLDER"], uniq_name)
    file.save(save_path)

    search_type = request.form.get("search_type",  "beam")
    length_mode = request.form.get("length_mode",  "medium")
    beam_width  = int(request.form.get("beam_width", 5))

    try:
        result = run_inference(save_path, search_type, beam_width, length_mode)
    except Exception as exc:
        app.logger.error(f"Inference error: {exc}")
        traceback.print_exc()
        flash(f"Caption generation failed: {exc}", "danger")
        return redirect(url_for("index"))

    record_id = insert_caption(
        image_name   = safe_name,
        image_path   = uniq_name,
        caption      = result["caption"],
        all_captions = result["all_captions"],
        search_type  = result["search_type"],
        length_mode  = result["length_mode"],
        db_path      = config.DB_PATH,
    )

    return redirect(url_for("result", record_id=record_id))


@app.route("/result/<int:record_id>")
def result(record_id: int):
    record = get_caption_by_id(record_id, config.DB_PATH)
    if not record:
        flash("Caption record not found.", "danger")
        return redirect(url_for("index"))
    return render_template("result.html", record=record)


@app.route("/history")
def history():
    records = get_all_captions(limit=200, db_path=config.DB_PATH)
    stats   = get_stats(config.DB_PATH)
    return render_template("history.html", records=records, stats=stats)


@app.route("/performance")
def performance():
    """Model performance page — only shows real results."""
    # Training history
    training_history = {}
    if os.path.isfile(config.TRAINING_HIST_PATH):
        with open(config.TRAINING_HIST_PATH) as f:
            training_history = json.load(f)

    # Evaluation scores — only from real evaluation run
    eval_scores = {}
    if os.path.isfile(config.EVAL_SCORES_PATH):
        with open(config.EVAL_SCORES_PATH) as f:
            eval_scores = json.load(f)

    evaluated = bool(eval_scores)
    trained   = bool(training_history)

    epochs    = list(range(1, len(training_history.get("loss", [])) + 1))
    loss_data = training_history.get("loss",     [])
    acc_data  = training_history.get("accuracy", [])

    return render_template(
        "performance.html",
        eval_scores      = eval_scores,
        evaluated        = evaluated,
        trained          = trained,
        epochs           = epochs,
        loss_data        = loss_data,
        acc_data         = acc_data,
    )


@app.route("/delete/<int:record_id>")
def delete(record_id: int):
    record = get_caption_by_id(record_id, config.DB_PATH)
    if record:
        img_path = os.path.join(app.config["UPLOAD_FOLDER"], record.get("image_path", ""))
        if os.path.isfile(img_path):
            try:
                os.remove(img_path)
            except OSError:
                pass
        delete_caption(record_id, config.DB_PATH)
        flash("Record deleted.", "success")
    else:
        flash("Record not found.", "warning")
    return redirect(url_for("history"))


@app.route("/api/status")
def api_status():
    return jsonify({
        "status"      : "ok",
        "model_loaded": _model is not None,
        "timestamp"   : datetime.utcnow().isoformat(),
        "db_stats"    : get_stats(config.DB_PATH),
        "artefacts"   : {
            "model"    : os.path.isfile(config.MODEL_BEST_PATH),
            "tokenizer": os.path.isfile(config.TOKENIZER_PATH),
            "features" : os.path.isfile(config.FEATURES_PATH),
            "scores"   : os.path.isfile(config.EVAL_SCORES_PATH),
        },
    })


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Image Caption Generator — Flask App")
    print(f"  Dataset : {config.DATASET_DIR}")
    print(f"  Models  : {config.MODEL_SAVE_DIR}")
    print("  URL     : http://localhost:5000")
    print("=" * 60 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
