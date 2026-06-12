"""
caption_model.py
================
Complete CNN-LSTM encoder-decoder with Bahdanau Attention.

Full architecture flow
----------------------

  ┌──────────────────────────────────────────────────────────────────────┐
  │  IMAGE  →  ResNet50  →  (49, 2048)  ─────────────┐                  │
  │                                                   │  Attention       │
  │  TEXT SEQUENCE  →  Embedding  →  LSTM  ───────────┤  (BahdanauAttn)  │
  │                                                   │                  │
  │                      Context vector  ←────────────┘                  │
  │                           +  LSTM output                             │
  │                           →  Dense(512)  →  Dense(vocab_size)        │
  │                           →  Softmax  →  NEXT WORD                   │
  └──────────────────────────────────────────────────────────────────────┘

Two model variants are provided
--------------------------------
1. `build_caption_model()`  — functional Keras model for training with
                               teacher-forcing and sparse categorical cross-entropy.
2. `CaptionModelWithAttention` — subclassed model used at inference time;
                                  exposes attention weights for visualisation.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model

from models.attention import BahdanauAttention


# ──────────────────────────────────────────────────────────────────────────────
# HYPER-PARAMETERS (defaults — can be overridden at construction)
# ──────────────────────────────────────────────────────────────────────────────
EMBEDDING_DIM  = 256
LSTM_UNITS     = 512
ATTENTION_UNITS = 512
DENSE_UNITS    = 512
DROPOUT_RATE   = 0.5


# ──────────────────────────────────────────────────────────────────────────────
# 1.  FUNCTIONAL MODEL (training)
# ──────────────────────────────────────────────────────────────────────────────

def build_caption_model(vocab_size: int,
                        max_length: int,
                        embedding_dim: int = EMBEDDING_DIM,
                        lstm_units: int    = LSTM_UNITS,
                        attention_units: int = ATTENTION_UNITS,
                        dense_units: int   = DENSE_UNITS,
                        dropout_rate: float = DROPOUT_RATE,
                        feature_dim: int   = 2048,
                        num_patches: int   = 49) -> Model:
    """
    Build the Keras functional model for training with teacher-forcing.

    Inputs
    ------
    • image_features : (batch, 49, 2048)   — pre-extracted spatial features
    • partial_caption: (batch, max_length)  — token indices (0-padded)

    Output
    ------
    • next_word_probs: (batch, vocab_size)  — softmax distribution

    Parameters
    ----------
    vocab_size      : int   total vocabulary size (including padding index 0)
    max_length      : int   maximum caption length
    embedding_dim   : int   word embedding dimension
    lstm_units      : int   LSTM hidden units
    attention_units : int   internal dimension of the Bahdanau alignment space
    dense_units     : int   penultimate Dense layer width
    dropout_rate    : float dropout fraction applied after LSTM
    feature_dim     : int   CNN feature depth (2048 for ResNet50)
    num_patches     : int   spatial patches per image (7×7 = 49)
    """

    # ── IMAGE ENCODER branch ──────────────────────────────────────────────────
    # Input: pre-computed spatial features from ResNet50
    image_input = layers.Input(
        shape=(num_patches, feature_dim), name="image_features"
    )
    # Project features into a common embedding space
    img_projected = layers.Dense(
        embedding_dim, activation="relu", name="img_projection"
    )(image_input)                                  # (batch, 49, embedding_dim)

    # ── TEXT DECODER branch ───────────────────────────────────────────────────
    text_input = layers.Input(
        shape=(max_length,), name="partial_caption"
    )
    word_emb = layers.Embedding(
        input_dim  = vocab_size,
        output_dim = embedding_dim,
        mask_zero  = True,
        name       = "word_embedding",
    )(text_input)                                    # (batch, max_length, emb_dim)

    word_emb = layers.Dropout(dropout_rate)(word_emb)

    # LSTM encodes the partial caption
    lstm_out, state_h, state_c = layers.LSTM(
        lstm_units,
        return_state      = True,
        return_sequences  = False,
        name              = "caption_lstm",
    )(word_emb)                                      # lstm_out: (batch, lstm_units)

    # ── ATTENTION ─────────────────────────────────────────────────────────────
    # Custom Bahdanau attention uses the LSTM hidden state to attend over
    # the 49 image patches.
    attn_layer = BahdanauAttention(attention_units, name="bahdanau_attention")
    context_vec, _attn_weights = attn_layer(img_projected, lstm_out)
    # context_vec : (batch, embedding_dim)

    # ── MERGE & DECODE ────────────────────────────────────────────────────────
    merged = layers.Concatenate(name="merge_context_lstm")(
        [context_vec, lstm_out]
    )                                                # (batch, emb_dim + lstm_units)

    merged = layers.Dropout(dropout_rate)(merged)

    dense1  = layers.Dense(
        dense_units, activation="relu", name="dense_1"
    )(merged)                                        # (batch, dense_units)

    output  = layers.Dense(
        vocab_size, activation="softmax", name="word_output"
    )(dense1)                                        # (batch, vocab_size)

    # ── ASSEMBLE ─────────────────────────────────────────────────────────────
    model = Model(
        inputs  = [image_input, text_input],
        outputs = output,
        name    = "CNN_LSTM_Attention_CaptionModel",
    )

    model.compile(
        loss      = "sparse_categorical_crossentropy",
        optimizer = keras.optimizers.Adam(learning_rate=1e-3),
        metrics   = ["accuracy"],
    )

    print("[Model] Built CNN-LSTM-Attention model.")
    model.summary()
    return model


# ──────────────────────────────────────────────────────────────────────────────
# 2.  INFERENCE-TIME SUBCLASSED MODEL (exposes attention weights)
# ──────────────────────────────────────────────────────────────────────────────

class CaptionDecoder(tf.keras.Model):
    """
    Subclassed decoder used during inference.  Unlike the functional model,
    this version returns attention weights at every step so we can build
    attention visualisation overlays.

    Usage
    -----
    decoder = CaptionDecoder(vocab_size, embedding_dim, lstm_units, attention_units, dense_units)
    pred_id, hidden, cell, attn_weights = decoder(word_input, features, hidden, cell)
    """

    def __init__(self,
                 vocab_size: int,
                 embedding_dim: int   = EMBEDDING_DIM,
                 lstm_units: int      = LSTM_UNITS,
                 attention_units: int = ATTENTION_UNITS,
                 dense_units: int     = DENSE_UNITS,
                 dropout_rate: float  = DROPOUT_RATE,
                 **kwargs):
        super().__init__(**kwargs)

        self.embedding    = layers.Embedding(vocab_size, embedding_dim, mask_zero=True)
        self.attention    = BahdanauAttention(attention_units)
        self.lstm         = layers.LSTM(lstm_units, return_state=True, return_sequences=False)
        self.dense1       = layers.Dense(dense_units, activation="relu")
        self.output_layer = layers.Dense(vocab_size, activation="softmax")
        self.dropout      = layers.Dropout(dropout_rate)
        self.img_proj     = layers.Dense(embedding_dim, activation="relu")

    def call(self,
             word_input:  tf.Tensor,
             features:    tf.Tensor,
             hidden:      tf.Tensor,
             cell:        tf.Tensor,
             training:    bool = False) -> tuple:
        """
        Single decoder step.

        Parameters
        ----------
        word_input : (batch, 1)         — current word token index
        features   : (batch, 49, 2048)  — image spatial features
        hidden     : (batch, lstm_units) — previous LSTM h state
        cell       : (batch, lstm_units) — previous LSTM c state

        Returns
        -------
        predictions    : (batch, vocab_size)
        new_hidden     : (batch, lstm_units)
        new_cell       : (batch, lstm_units)
        attn_weights   : (batch, 49, 1)
        """
        img_proj = self.img_proj(features)           # (batch, 49, emb_dim)

        # Attention using previous hidden state
        context_vec, attn_weights = self.attention(img_proj, hidden)
        # context_vec : (batch, emb_dim)

        # Word embedding
        word_emb = self.embedding(word_input)        # (batch, 1, emb_dim)
        word_emb = self.dropout(word_emb, training=training)

        # Concatenate context with word embedding for LSTM input
        lstm_input = tf.concat(
            [tf.expand_dims(context_vec, 1), word_emb], axis=-1
        )                                            # (batch, 1, emb_dim*2)

        lstm_out, new_hidden, new_cell = self.lstm(
            lstm_input,
            initial_state=[hidden, cell],
        )

        merged = tf.concat([context_vec, lstm_out], axis=-1)
        merged = self.dropout(merged, training=training)
        dense_out = self.dense1(merged)

        predictions = self.output_layer(dense_out)   # (batch, vocab_size)
        return predictions, new_hidden, new_cell, attn_weights


# ──────────────────────────────────────────────────────────────────────────────
# 3.  MODEL SUMMARY HELPER
# ──────────────────────────────────────────────────────────────────────────────

def print_model_architecture(vocab_size: int = 8000, max_length: int = 40) -> None:
    """Print a clean summary of the training model."""
    model = build_caption_model(vocab_size=vocab_size, max_length=max_length)
    print("\n" + "="*70)
    print(" CNN-LSTM with Bahdanau Attention — Model Summary")
    print("="*70)
    model.summary(line_length=70)
