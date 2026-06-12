"""
attention.py
============
Bahdanau (Additive) Attention Mechanism for image captioning.

Mathematical Background
-----------------------
Given:
  • encoder hidden states  H = {h_1, …, h_L}   (image spatial patches, L=49)
  • decoder hidden state   s_t                  (LSTM state at time-step t)

The attention weight for patch i at step t is:

    e_{t,i}  = v^T · tanh(W_h · h_i  +  W_s · s_t  +  b)   ← alignment score
    α_{t,i}  = softmax(e_{t,i})                                ← attention weight
    context_t = Σ_i  α_{t,i} · h_i                            ← context vector

The context vector concentrates information from the most relevant
image patches at each decoder step, dramatically improving caption quality.

Reference
---------
Bahdanau et al., "Neural Machine Translation by Jointly Learning to Align
and Translate", ICLR 2015. (arXiv:1409.0473)
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense


# ──────────────────────────────────────────────────────────────────────────────
# BAHDANAU ATTENTION LAYER
# ──────────────────────────────────────────────────────────────────────────────

class BahdanauAttention(Layer):
    """
    Bahdanau (additive) attention layer.

    Parameters
    ----------
    units : int
        Dimensionality of the internal alignment space.

    Call signature
    --------------
    context_vector, attention_weights = attention(
        features,       # (batch, L, feature_dim)  — image patch features
        hidden_state,   # (batch, decoder_units)   — LSTM hidden state at t
    )

    Returns
    -------
    context_vector    : Tensor (batch, feature_dim)
    attention_weights : Tensor (batch, L, 1)   — for optional visualisation
    """

    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.units = units

        # W_h · h_i  — projects each image patch feature
        self.W_features = Dense(units, use_bias=False, name="attn_W_features")

        # W_s · s_t  — projects the LSTM hidden state
        self.W_hidden = Dense(units, use_bias=False, name="attn_W_hidden")

        # bias + v^T  — final alignment score
        self.V = Dense(1, name="attn_V")

    # ── forward pass ──────────────────────────────────────────────────────────

    def call(self,
             features: tf.Tensor,
             hidden_state: tf.Tensor) -> tuple:
        """
        Compute context vector and attention weights.

        Parameters
        ----------
        features    : (batch, L, feature_dim)
        hidden_state: (batch, decoder_units)

        Returns
        -------
        context_vector    : (batch, feature_dim)
        attention_weights : (batch, L, 1)
        """
        # Expand hidden state for broadcasting over L patches
        # (batch, decoder_units) → (batch, 1, decoder_units)
        hidden_expanded = tf.expand_dims(hidden_state, axis=1)

        # Alignment scores:  (batch, L, units)
        score = self.V(
            tf.nn.tanh(
                self.W_features(features) +     # (batch, L, units)
                self.W_hidden(hidden_expanded)   # (batch, 1, units) — broadcasts
            )
        )  # → (batch, L, 1)

        # Normalise across spatial patches
        attention_weights = tf.nn.softmax(score, axis=1)   # (batch, L, 1)

        # Weighted sum of image features
        context_vector = attention_weights * features       # (batch, L, feature_dim)
        context_vector = tf.reduce_sum(context_vector, axis=1)  # (batch, feature_dim)

        return context_vector, attention_weights

    # ── serialisation ─────────────────────────────────────────────────────────

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"units": self.units})
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


# ──────────────────────────────────────────────────────────────────────────────
# ATTENTION VISUALISATION HELPER
# ──────────────────────────────────────────────────────────────────────────────

def visualize_attention(image_path: str,
                        caption_tokens: list,
                        attention_weights_list: list,
                        save_path: str = None) -> None:
    """
    Overlay attention weight heat-maps on the original image for each
    generated word.

    Parameters
    ----------
    image_path          : str
        Path to the original image.
    caption_tokens      : list[str]
        List of generated words (excluding <start>/<end> tokens).
    attention_weights_list : list[np.ndarray]
        Each element has shape (49,) — one attention map per word.
    save_path           : str, optional
        If given, save the plot to this file.
    """
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))

    n_words = len(caption_tokens)
    cols = min(n_words, 5)
    rows = (n_words + cols - 1) // cols + 1

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()

    # First subplot — original image
    axes[0].imshow(img)
    axes[0].set_title("Original Image", fontsize=9, fontweight="bold")
    axes[0].axis("off")

    for idx, (word, attn) in enumerate(
        zip(caption_tokens, attention_weights_list), start=1
    ):
        # Reshape attention (49,) → (7, 7) and resize to (224, 224)
        attn_map = attn.reshape(7, 7)
        attn_img = Image.fromarray(
            (attn_map / attn_map.max() * 255).astype(np.uint8)
        ).resize((224, 224), Image.LANCZOS)

        axes[idx].imshow(img)
        axes[idx].imshow(np.array(attn_img), alpha=0.5, cmap="jet")
        axes[idx].set_title(word, fontsize=9, fontweight="bold")
        axes[idx].axis("off")

    # Hide any unused subplots
    for i in range(idx + 1, len(axes)):
        axes[i].axis("off")

    plt.suptitle("Attention Visualisation", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=120)
        plt.close()
        print(f"[Attention] Visualisation saved → {save_path}")
    else:
        plt.show()
