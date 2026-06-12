"""
caption_generator.py
====================
Caption generation via Greedy Search and Beam Search.

Both strategies use the trained Keras functional model and a pre-extracted
feature vector for a query image.

Greedy Search
    At every time step, pick the single word with the highest probability.
    Fast but suboptimal — often produces repetitive captions.

Beam Search  (beam_width = 3 or 5)
    Maintain a set of the *beam_width* most probable partial sequences.
    At each step, expand every candidate and keep the top-*beam_width*
    overall sequences.  Better diversity and grammaticality.

Caption Length Control
    Pass `max_tokens` to control how many words can be generated:
        • 'short'  → ~15 tokens
        • 'medium' → ~30 tokens  (default)
        • 'long'   → ~45 tokens
"""

import heapq
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


# ──────────────────────────────────────────────────────────────────────────────
# CAPTION LENGTH PRESETS
# ──────────────────────────────────────────────────────────────────────────────
LENGTH_PRESETS = {
    "short":  15,
    "medium": 30,
    "long":   45,
}


# ──────────────────────────────────────────────────────────────────────────────
# HELPER — map word ↔ index
# ──────────────────────────────────────────────────────────────────────────────

def _build_index_to_word(tokenizer: Tokenizer) -> dict:
    return {v: k for k, v in tokenizer.word_index.items()}


def _length_penalty(length: int, alpha: float = 0.7) -> float:
    """GNMT-style length penalty; larger alpha favors longer captions."""
    return ((5.0 + max(length, 1)) / 6.0) ** alpha


def _has_repeated_bigram(token_list: list, next_idx: int) -> bool:
    """Avoid degenerate loops such as repeating the same bigram many times."""
    if len(token_list) < 2:
        return False
    next_bigram = (token_list[-1], next_idx)
    seen_bigrams = {
        (token_list[i], token_list[i + 1])
        for i in range(len(token_list) - 1)
    }
    return next_bigram in seen_bigrams


def _decode_tokens(token_list: list,
                   index_to_word: dict,
                   start_idx: int,
                   end_idx: int) -> str:
    """Convert a token list back to a plain caption string."""
    words = []
    for idx in token_list:
        if idx == start_idx:
            continue
        if idx == end_idx:
            break
        word = index_to_word.get(idx, "")
        if word:
            words.append(word)
    return " ".join(words).strip()


# ──────────────────────────────────────────────────────────────────────────────
# 1.  GREEDY SEARCH
# ──────────────────────────────────────────────────────────────────────────────

def generate_caption_greedy(model: Model,
                             tokenizer: Tokenizer,
                             feature: np.ndarray,
                             max_length: int,
                             length_control: str = "medium") -> str:
    """
    Generate a single caption using greedy (argmax) decoding.

    Parameters
    ----------
    model          : trained Keras Model
    tokenizer      : fitted Keras Tokenizer
    feature        : np.ndarray of shape (1, 49, 2048)
    max_length     : int — maximum padded sequence length used in training
    length_control : 'short' | 'medium' | 'long'

    Returns
    -------
    str — generated caption (without startseq / endseq tokens)
    """
    max_tokens = LENGTH_PRESETS.get(length_control, 30)
    index_to_word = _build_index_to_word(tokenizer)

    # Start with the <start> token
    in_text = "startseq"

    for _ in range(min(max_tokens, max_length)):
        # Encode the current partial caption as a padded integer sequence
        seq = tokenizer.texts_to_sequences([in_text])[0]
        seq = pad_sequences([seq], maxlen=max_length)         # (1, max_length)

        # Predict the next word distribution
        pred = model.predict(
            [feature, seq], verbose=0
        )                                                     # (1, vocab_size)

        # Greedy pick
        word_idx = np.argmax(pred[0])
        word = index_to_word.get(word_idx)

        if word is None or word == "endseq":
            break

        in_text += " " + word

    # Strip sentinel tokens and return clean string
    caption = in_text.replace("startseq", "").replace("endseq", "").strip()
    return caption


# ──────────────────────────────────────────────────────────────────────────────
# 2.  BEAM SEARCH
# ──────────────────────────────────────────────────────────────────────────────

def generate_caption_beam(model: Model,
                          tokenizer: Tokenizer,
                          feature: np.ndarray,
                          max_length: int,
                          beam_width: int = 3,
                          length_control: str = "medium",
                          n_best: int = 1) -> list:
    """
    Generate captions using beam search.

    Parameters
    ----------
    model          : trained Keras Model
    tokenizer      : fitted Keras Tokenizer
    feature        : np.ndarray shape (1, 49, 2048)
    max_length     : int
    beam_width     : int — number of hypotheses to maintain
    length_control : 'short' | 'medium' | 'long'
    n_best         : int — how many final captions to return

    Returns
    -------
    list[str] — top-n captions, best first
    """
    max_tokens     = LENGTH_PRESETS.get(length_control, 30)
    index_to_word  = _build_index_to_word(tokenizer)
    start_idx      = tokenizer.word_index.get("startseq", 1)
    end_idx        = tokenizer.word_index.get("endseq", 2)

    min_length = 3
    expand_width = max(beam_width * 2, beam_width)

    # Each beam entry stores (cumulative_neg_log_prob, token_list).
    beams = [(0.0, [start_idx])]
    completed = []

    for _ in range(min(max_tokens, max_length)):
        candidates = []

        for neg_log_p, token_list in beams:
            # Convert current token list to padded sequence
            seq = pad_sequences([token_list], maxlen=max_length)    # (1, max_length)

            # Predict next-word distribution
            pred = model.predict([feature, seq], verbose=0)[0]     # (vocab_size,)

            # Explore a slightly wider set, then rerank with penalties.
            top_indices = np.argsort(pred)[-expand_width:]

            for idx in top_indices:
                current_length = len(token_list) - 1
                if idx == end_idx and current_length < min_length:
                    continue

                token_penalty = 0.0
                if idx in token_list[1:]:
                    token_penalty += 0.35
                if _has_repeated_bigram(token_list, idx):
                    token_penalty += 0.75

                new_log_p = neg_log_p - np.log(pred[idx] + 1e-10) + token_penalty
                candidates.append((new_log_p, token_list + [idx]))

        # Keep only the best length-normalized candidates.
        candidates = heapq.nsmallest(
            beam_width,
            candidates,
            key=lambda item: item[0] / _length_penalty(len(item[1]) - 1),
        )
        beams = []

        for neg_log_p, token_list in candidates:
            last_idx = token_list[-1]
            if last_idx == end_idx or len(token_list) >= max_tokens:
                completed.append((neg_log_p, token_list))
            else:
                beams.append((neg_log_p, token_list))

        if not beams:
            break

    # If no sequence completed, use remaining beams
    if not completed:
        completed = beams

    # Sort by length-normalised score
    def score(item):
        neg_log_p, tokens = item
        caption_len = max(len(tokens) - 1, 1)
        return neg_log_p / _length_penalty(caption_len)

    completed.sort(key=score)

    # Decode token lists to strings
    results = []
    seen = set()
    for neg_log_p, token_list in completed:
        caption = _decode_tokens(token_list, index_to_word, start_idx, end_idx)
        if caption and caption not in seen:
            seen.add(caption)
            results.append(caption)
        if len(results) >= n_best:
            break

    return results if results else [""]


# ──────────────────────────────────────────────────────────────────────────────
# 3.  TOP-3 CAPTIONS (convenience wrapper)
# ──────────────────────────────────────────────────────────────────────────────

def generate_top3_captions(model: Model,
                            tokenizer: Tokenizer,
                            feature: np.ndarray,
                            max_length: int,
                            beam_width: int = 5,
                            length_control: str = "medium") -> list:
    """
    Return the top-3 captions produced by beam search with beam_width=5.

    Returns
    -------
    list[str]  — 3 candidate captions
    """
    captions = generate_caption_beam(
        model          = model,
        tokenizer      = tokenizer,
        feature        = feature,
        max_length     = max_length,
        beam_width     = beam_width,
        length_control = length_control,
        n_best         = 3,
    )
    # Pad to exactly 3 entries in case fewer completed
    while len(captions) < 3:
        captions.append(captions[0] if captions else "")
    return captions[:3]


# ──────────────────────────────────────────────────────────────────────────────
# 4.  ATTENTION-RETURNING GREEDY (uses CaptionDecoder subclass)
# ──────────────────────────────────────────────────────────────────────────────

def generate_caption_with_attention(decoder,
                                    tokenizer: Tokenizer,
                                    feature: np.ndarray,
                                    max_length: int,
                                    lstm_units: int = 512,
                                    length_control: str = "medium"):
    """
    Generate a caption step-by-step using the CaptionDecoder subclass
    and collect per-step attention weight maps.

    Parameters
    ----------
    decoder        : CaptionDecoder instance (from models/caption_model.py)
    tokenizer      : fitted Keras Tokenizer
    feature        : np.ndarray (1, 49, 2048)
    max_length     : int
    lstm_units     : int — must match decoder's lstm_units
    length_control : 'short' | 'medium' | 'long'

    Returns
    -------
    caption           : str
    attention_weights : list[np.ndarray]  — one (49,) array per output word
    """
    max_tokens      = LENGTH_PRESETS.get(length_control, 30)
    index_to_word   = _build_index_to_word(tokenizer)
    start_idx       = tokenizer.word_index.get("startseq", 1)
    end_idx         = tokenizer.word_index.get("endseq", 2)

    # Initialise LSTM states to zeros
    hidden = tf.zeros((1, lstm_units))
    cell   = tf.zeros((1, lstm_units))

    word_input = tf.expand_dims([start_idx], 0)   # (1, 1)

    words            = []
    attention_weights_all = []

    for _ in range(min(max_tokens, max_length)):
        preds, hidden, cell, attn_w = decoder(
            word_input, feature, hidden, cell, training=False
        )

        # Greedy pick
        predicted_id = tf.argmax(preds[0]).numpy()

        if predicted_id == end_idx:
            break

        word = index_to_word.get(predicted_id, "")
        if word:
            words.append(word)

        # Store attention map for this word: squeeze to (49,)
        attention_weights_all.append(attn_w.numpy()[0, :, 0])

        word_input = tf.expand_dims([predicted_id], 0)

    caption = " ".join(words)
    return caption, attention_weights_all
