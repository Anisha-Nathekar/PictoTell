"""
training/evaluate.py
====================
Post-training evaluation on the test split.

Reads all paths from config.py. Run after training is complete.

Usage
-----
    python training/evaluate.py
"""

import os
import sys
import json
import pickle
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from models.attention import BahdanauAttention
from utils.data_preprocessing import (
    load_captions, clean_captions,
    load_image_ids, filter_captions_by_ids,
)
from utils.feature_extraction import load_features
from utils.evaluation import evaluate_model, print_evaluation_report


# ── How many test images to evaluate and at what beam width ──────────────────
# 200 images + beam_width=3 → ~5-10 min on GPU,  ~15-20 min on CPU
# 1000 images + beam_width=5 → 60-90 min on CPU  (original slow setting)
EVAL_IMAGES = 200
EVAL_BW     = 3


def plot_bleu_bars(scores: dict) -> None:
    """Save a BLEU/METEOR/CIDEr bar chart to plots dir."""
    os.makedirs(config.PLOTS_DIR, exist_ok=True)

    labels = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "CIDEr/10"]
    values = [
        scores.get("bleu_1", 0),
        scores.get("bleu_2", 0),
        scores.get("bleu_3", 0),
        scores.get("bleu_4", 0),
        scores.get("meteor", 0),
        scores.get("cider",  0) / 10,
    ]
    colors = ["#4F46E5", "#7C3AED", "#0891B2", "#16A34A", "#D97706", "#DC2626"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Evaluation Metrics — CNN-LSTM-Attention (Flickr8k)", fontsize=13,
                 fontweight="bold")
    ax.set_ylim(0, max(values) * 1.25 + 0.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(config.PLOTS_DIR, "bleu_scores.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Eval] BLEU bar chart saved → {path}")


def plot_model_comparison(our_bleu4: float) -> None:
    """Save a model comparison bar chart."""
    os.makedirs(config.PLOTS_DIR, exist_ok=True)

    model_names  = [
        "VGG16+LSTM\n(Baseline)",
        "ResNet50+LSTM\n(No Attn)",
        "ResNet50+LSTM\n+Attention\n(Ours)",
        "EfficientNetB0\n+Transformer",
    ]
    bleu4_scores = [0.156, 0.180, round(our_bleu4, 3), 0.241]
    colors       = ["#94A3B8", "#64748B", "#4F46E5", "#94A3B8"]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(model_names, bleu4_scores, color=colors,
                  edgecolor="white", linewidth=1.5, width=0.5)
    for bar, val in zip(bars, bleu4_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"{val:.3f}", ha="center", fontsize=11, fontweight="bold")
    bars[2].set_edgecolor("#1E1B4B")
    bars[2].set_linewidth(2)
    ax.set_ylabel("BLEU-4 Score", fontsize=12)
    ax.set_title("Model Comparison — BLEU-4 on Flickr8k", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 0.32)
    ax.grid(axis="y", alpha=0.3)
    ax.annotate("← Our Model",
                xy=(2, our_bleu4), xytext=(2.5, our_bleu4 + 0.02),
                arrowprops=dict(arrowstyle="->", color="#DC2626"),
                color="#DC2626", fontweight="bold")
    plt.tight_layout()
    path = os.path.join(config.PLOTS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Eval] Comparison chart saved → {path}")


def main():
    print("\n" + "=" * 60)
    print("  IMAGE CAPTION GENERATOR — EVALUATION")
    print("=" * 60)

    # ── Check model artefacts exist ───────────────────────────────────────
    for path, label in [
        (config.MODEL_BEST_PATH,   "Trained model"),
        (config.TOKENIZER_PATH,    "Tokeniser"),
        (config.MODEL_CONFIG_PATH, "Model config"),
        (config.FEATURES_PATH,     "Features cache"),
        (config.TEST_SPLIT,        "Test split"),
    ]:
        if not os.path.isfile(path):
            print(f"\n[ERROR] {label} not found:\n        {path}")
            if label in ("Trained model", "Tokeniser"):
                print("        Run  python training/train.py  first.")
            elif label == "Test split":
                print("        Run  python dataset/prepare_dataset.py  first.")
            sys.exit(1)

    # ── Load model ────────────────────────────────────────────────────────
    print("\n[Eval] Loading model …")
    model = tf.keras.models.load_model(
        config.MODEL_BEST_PATH,
        custom_objects={"BahdanauAttention": BahdanauAttention},
    )

    with open(config.TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    with open(config.MODEL_CONFIG_PATH) as f:
        model_cfg = json.load(f)
    max_length = model_cfg["max_length"]

    # ── Load captions + features ──────────────────────────────────────────
    print("[Eval] Loading test captions …")
    raw_caps   = load_captions(config.CAPTIONS_FILE)
    clean_caps = clean_captions(raw_caps)

    test_ids      = load_image_ids(config.TEST_SPLIT)
    test_caps     = filter_captions_by_ids(clean_caps, test_ids)

    print("[Eval] Loading features …")
    features      = load_features(config.FEATURES_PATH)
    test_features = {k: v for k, v in features.items() if k in set(test_ids)}
    print(f"[Eval] Test images available: {len(test_features):,}")

    # ── Run evaluation ────────────────────────────────────────────────────
    n_eval = min(EVAL_IMAGES, len(test_features))
    print(f"\n[Eval] Evaluating {n_eval} images  |  beam_width={EVAL_BW}")
    print("[Eval] Progress will be shown below — please wait …\n")

    scores = evaluate_model(
        model           = model,
        tokenizer       = tokenizer,
        features        = test_features,
        captions        = test_caps,
        max_length      = max_length,
        beam_width      = EVAL_BW,
        max_eval_images = n_eval,
    )

    print_evaluation_report(scores)

    # ── Save results ──────────────────────────────────────────────────────
    # Cast to plain Python float — numpy float32 is not JSON serialisable.
    serialisable_scores = {k: round(float(v), 6) for k, v in scores.items()}
    with open(config.EVAL_SCORES_PATH, "w") as f:
        json.dump(serialisable_scores, f, indent=2)
    print(f"[Eval] Scores saved → {config.EVAL_SCORES_PATH}")

    # ── Save plots ────────────────────────────────────────────────────────
    plot_bleu_bars(scores)
    plot_model_comparison(scores.get("bleu_4", 0.0))

    print("\n" + "=" * 60)
    print("  ✅  EVALUATION COMPLETE")
    print("=" * 60)
    print("\nNext step — launch the web app:")
    print("    python app.py\n")


if __name__ == "__main__":
    main()
