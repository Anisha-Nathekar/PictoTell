"""
training/train.py
=================
Full training pipeline for the CNN-LSTM Attention caption model.

All paths and hyper-parameters are read from config.py.
No command-line arguments are required.

Steps
-----
1. Validate dataset (config.validate_dataset)
2. Load & clean captions
3. Build vocabulary + tokeniser
4. Extract ResNet50 spatial features (or load from cache)
5. Build the Keras model with Bahdanau Attention
6. Train with callbacks
7. Save model, tokeniser, config, and training history
8. Plot and save training curves

Usage
-----
    python training/train.py
"""

import os
import sys
import json
import pickle
import gc
import numpy as np

# Allow imports from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
)

from utils.data_preprocessing import (
    load_captions, clean_captions, build_vocabulary,
    create_tokenizer, save_tokenizer, compute_max_length,
    load_image_ids, filter_captions_by_ids, data_generator,
    count_sequence_samples,
)
from utils.feature_extraction import (
    build_feature_extractor, extract_features, load_features
)
from models.caption_model import build_caption_model


# ──────────────────────────────────────────────────────────────────────────────
# TRAINING CURVES
# ──────────────────────────────────────────────────────────────────────────────

def plot_training_history(history: dict) -> None:
    """Save loss and accuracy plots to config.PLOTS_DIR."""
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)

    # Loss
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["loss"], color="#4F46E5", linewidth=2.5,
             marker="o", markersize=4, label="Training Loss")
    if "val_loss" in history:
        plt.plot(epochs, history["val_loss"], color="#DC2626", linewidth=2.5,
                 linestyle="--", marker="o", markersize=4, label="Validation Loss")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss",  fontsize=12)
    plt.title("CNN-LSTM-Attention: Training Loss", fontsize=13, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.PLOTS_DIR, "loss_curve.png"), dpi=150)
    plt.close()

    # Accuracy
    if "accuracy" in history:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history["accuracy"], color="#16A34A", linewidth=2.5,
                 marker="o", markersize=4, label="Training Accuracy")
        if "val_accuracy" in history:
            plt.plot(epochs, history["val_accuracy"], color="#EA580C", linewidth=2.5,
                     linestyle="--", marker="o", markersize=4, label="Validation Accuracy")
        plt.xlabel("Epoch",    fontsize=12)
        plt.ylabel("Accuracy", fontsize=12)
        plt.title("CNN-LSTM-Attention: Training Accuracy", fontsize=13, fontweight="bold")
        plt.legend(fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(config.PLOTS_DIR, "accuracy_curve.png"), dpi=150)
        plt.close()

    print(f"[Train] Plots saved → {config.PLOTS_DIR}")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def train():
    print("\n" + "=" * 60)
    print("  IMAGE CAPTION GENERATOR — TRAINING")
    print("=" * 60)

    # ── 0. Validate dataset ───────────────────────────────────────────────
    try:
        config.validate_dataset()
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    # Make sure split files exist
    if not os.path.isfile(config.TRAIN_SPLIT):
        print(
            "\n[ERROR] Train split file not found.\n"
            "        Run  python dataset/prepare_dataset.py  first.\n"
        )
        sys.exit(1)

    os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)

    # ── 1. Load & clean captions ──────────────────────────────────────────
    print("\n[Train] Step 1/6 — Loading captions …")
    raw_captions     = load_captions(config.CAPTIONS_FILE)
    cleaned_captions = clean_captions(raw_captions)

    # Filter to training/validation images only
    train_ids    = load_image_ids(config.TRAIN_SPLIT)
    val_ids      = load_image_ids(config.VAL_SPLIT)
    train_caps   = filter_captions_by_ids(cleaned_captions, train_ids)
    val_caps     = filter_captions_by_ids(cleaned_captions, val_ids)

    # ── 2. Vocabulary + tokeniser ─────────────────────────────────────────
    print("\n[Train] Step 2/6 — Building vocabulary …")
    vocab      = build_vocabulary(train_caps, config.MIN_WORD_FREQ)
    tokenizer  = create_tokenizer(train_caps, vocab)
    vocab_size = len(tokenizer.word_index) + 1
    max_length = compute_max_length(cleaned_captions)   # use full set for max_length

    save_tokenizer(tokenizer, config.TOKENIZER_PATH)

    model_cfg = {
        "vocab_size"      : vocab_size,
        "max_length"      : max_length,
        "embedding_dim"   : config.EMBEDDING_DIM,
        "lstm_units"      : config.LSTM_UNITS,
        "attention_units" : config.ATTENTION_UNITS,
    }
    with open(config.MODEL_CONFIG_PATH, "w") as f:
        json.dump(model_cfg, f, indent=2)
    print(f"[Train] Vocab: {vocab_size:,}   Max length: {max_length}")

    # ── 3. Extract / load features ────────────────────────────────────────
    print("\n[Train] Step 3/6 — CNN feature extraction …")
    if os.path.isfile(config.FEATURES_PATH):
        print(f"[Train] Loading cached features from {config.FEATURES_PATH}")
        features = load_features(config.FEATURES_PATH)
    else:
        extractor = build_feature_extractor()
        features  = extract_features(
            config.IMAGES_DIR, extractor,
            save_path=config.FEATURES_PATH,
        )

    # Keep only training/validation-set features in memory during training
    train_features = {k: v for k, v in features.items() if k in set(train_ids)}
    val_features   = {k: v for k, v in features.items() if k in set(val_ids)}
    del features
    gc.collect()
    print(f"[Train] Training features loaded: {len(train_features):,}")
    print(f"[Train] Validation features loaded: {len(val_features):,}")

    # ── 4. Build model ────────────────────────────────────────────────────
    print("\n[Train] Step 4/6 — Building model …")
    model = build_caption_model(
        vocab_size      = vocab_size,
        max_length      = max_length,
        embedding_dim   = config.EMBEDDING_DIM,
        lstm_units      = config.LSTM_UNITS,
        attention_units = config.ATTENTION_UNITS,
        dense_units     = config.DENSE_UNITS,
        dropout_rate    = config.DROPOUT_RATE,
    )

    # ── 5. Callbacks ──────────────────────────────────────────────────────
    callbacks = [
        ModelCheckpoint(
            filepath          = config.MODEL_BEST_PATH,
            monitor           = "val_loss",
            save_best_only    = True,
            save_weights_only = False,
            verbose           = 1,
        ),
        EarlyStopping(
            monitor              = "val_loss",
            patience             = 5,
            restore_best_weights = True,
            verbose              = 1,
        ),
        ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.5,
            patience = 3,
            min_lr   = 1e-6,
            verbose  = 1,
        ),
        CSVLogger(config.TRAINING_LOG_PATH),
    ]

    # ── 6. Train ──────────────────────────────────────────────────────────
    print("\n[Train] Step 5/6 — Training …")
    train_samples   = count_sequence_samples(train_caps, tokenizer)
    val_samples     = count_sequence_samples(val_caps, tokenizer)
    steps_per_epoch = max(int(np.ceil(train_samples / config.BATCH_SIZE)), 1)
    validation_steps = max(int(np.ceil(val_samples / config.BATCH_SIZE)), 1)

    print(f"[Train] Training samples:   {train_samples:,}")
    print(f"[Train] Validation samples: {val_samples:,}")
    print(f"[Train] Steps/epoch:        {steps_per_epoch:,}")
    print(f"[Train] Validation steps:   {validation_steps:,}")

    gen = data_generator(
        captions   = train_caps,
        features   = train_features,
        tokenizer  = tokenizer,
        max_length = max_length,
        vocab_size = vocab_size,
        batch_size = config.BATCH_SIZE,
    )
    val_gen = data_generator(
        captions   = val_caps,
        features   = val_features,
        tokenizer  = tokenizer,
        max_length = max_length,
        vocab_size = vocab_size,
        batch_size = config.BATCH_SIZE,
    )

    history = model.fit(
        gen,
        epochs           = config.EPOCHS,
        steps_per_epoch  = steps_per_epoch,
        validation_data  = val_gen,
        validation_steps = validation_steps,
        callbacks        = callbacks,
        verbose          = 1,
    )

    # ── 7. Save artefacts ─────────────────────────────────────────────────
    print("\n[Train] Step 6/6 — Saving artefacts …")
    model.save(config.MODEL_FINAL_PATH)
    print(f"[Train] Final model saved → {config.MODEL_FINAL_PATH}")

    hist_dict = history.history
    # Cast every value to plain Python float — Keras returns numpy float32
    # which is NOT JSON serialisable and causes TypeError.
    serialisable_hist = {
        k: [round(float(v), 6) for v in vals]
        for k, vals in hist_dict.items()
    }
    with open(config.TRAINING_HIST_PATH, "w") as f:
        json.dump(serialisable_hist, f, indent=2)
    print(f"[Train] History saved   → {config.TRAINING_HIST_PATH}")

    plot_training_history(serialisable_hist)

    print("\n" + "=" * 60)
    print("  ✅  TRAINING COMPLETE")
    print("=" * 60)
    print(f"\n  Best model  → {config.MODEL_BEST_PATH}")
    print(f"  Tokeniser   → {config.TOKENIZER_PATH}")
    print(f"  Plots       → {config.PLOTS_DIR}")
    print("\nNext step:")
    print("    python training/evaluate.py\n")


if __name__ == "__main__":
    train()
