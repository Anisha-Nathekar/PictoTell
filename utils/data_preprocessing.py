"""
data_preprocessing.py
=====================
Handles all data loading, cleaning, tokenisation, and vocabulary
construction for the Flickr8k dataset.

Flickr8k Kaggle variant ships with a 3-column TSV:
    image_name | caption_number | caption
Image filenames are SHORT IDs (e.g. 1000268201_693b08cb0e.jpg),
while the Images/ folder may contain the same short ID filenames.
"""

import os
import re
import pickle
import string
import numpy as np
from collections import Counter

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ──────────────────────────────────────────────────────────────────────────────
# 1.  CAPTION LOADING
# ──────────────────────────────────────────────────────────────────────────────

def load_captions(captions_file: str) -> dict:
    """
    Load raw captions from the Flickr8k captions file.

    Supports two common formats:
        • 2-column TSV  – "image_name#N<TAB>caption"   (original distribution)
        • 3-column TSV  – "image_name<TAB>caption_num<TAB>caption"  (Kaggle)
        • CSV           – "image_name,caption"          (some mirrors)

    Returns
    -------
    dict  {image_filename: [caption1, caption2, ...]}
    """
    captions = {}

    with open(captions_file, "r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line or line_no == 0:          # skip blank / header lines
                continue

            # ── detect delimiter ──────────────────────────────────────────────
            if "\t" in line:
                parts = line.split("\t")
                if len(parts) == 3:
                    # Kaggle 3-column format
                    image_name, _cap_num, caption = parts
                elif len(parts) == 2:
                    # Original 2-column format:  "img.jpg#0  <TAB>  caption"
                    token, caption = parts
                    image_name = token.split("#")[0]
                else:
                    continue
            elif "," in line:
                # CSV – split on FIRST comma only
                idx = line.index(",")
                image_name = line[:idx]
                caption = line[idx + 1:]
            else:
                continue

            image_name = image_name.strip()
            caption    = caption.strip()

            if not image_name or not caption:
                continue

            captions.setdefault(image_name, []).append(caption)

    print(f"[DataPrep] Loaded captions for {len(captions):,} images.")
    return captions


# ──────────────────────────────────────────────────────────────────────────────
# 2.  CAPTION CLEANING
# ──────────────────────────────────────────────────────────────────────────────

def clean_caption(caption: str) -> str:
    """
    Apply a consistent cleaning pipeline to a single caption string.

    Steps
    -----
    1. Lower-case
    2. Remove digits
    3. Remove punctuation (translate table)
    4. Collapse extra whitespace
    5. Drop single-character 'words' (usually stray punctuation artefacts)
    6. Wrap with <start> / <end> tokens
    """
    caption = caption.lower()
    caption = re.sub(r"\d+", "", caption)                     # remove digits
    caption = caption.translate(
        str.maketrans("", "", string.punctuation)
    )
    caption = re.sub(r"\s+", " ", caption).strip()            # collapse spaces
    tokens  = [w for w in caption.split() if len(w) > 1]      # drop 1-char words
    caption = "startseq " + " ".join(tokens) + " endseq"
    return caption


def clean_captions(captions: dict) -> dict:
    """Apply clean_caption() to every entry in the captions dictionary."""
    cleaned = {}
    for image_name, cap_list in captions.items():
        cleaned[image_name] = [clean_caption(c) for c in cap_list]
    return cleaned


# ──────────────────────────────────────────────────────────────────────────────
# 3.  VOCABULARY BUILDING
# ──────────────────────────────────────────────────────────────────────────────

def build_vocabulary(captions: dict, min_word_freq: int = 5) -> set:
    """
    Build a vocabulary from all captions, retaining only words that appear
    at least *min_word_freq* times.

    Returns a plain Python set of word strings.
    """
    counter: Counter = Counter()
    for cap_list in captions.values():
        for cap in cap_list:
            counter.update(cap.split())

    vocab = {word for word, freq in counter.items() if freq >= min_word_freq}
    vocab.update({"startseq", "endseq"})     # always keep sentinel tokens
    print(f"[DataPrep] Vocabulary size: {len(vocab):,} words "
          f"(min_freq={min_word_freq})")
    return vocab


# ──────────────────────────────────────────────────────────────────────────────
# 4.  TOKENISER
# ──────────────────────────────────────────────────────────────────────────────

def create_tokenizer(captions: dict, vocab: set) -> Tokenizer:
    """
    Fit a Keras Tokenizer on all cleaned captions, restricting to vocab words.

    Returns a fitted Tokenizer instance.
    """
    all_captions = []
    for cap_list in captions.values():
        for cap in cap_list:
            # Only keep words that are in the vocabulary
            filtered = " ".join(
                w for w in cap.split() if w in vocab
            )
            all_captions.append(filtered)

    tokenizer = Tokenizer(oov_token="<unk>")
    tokenizer.fit_on_texts(all_captions)

    # Ensure sentinel tokens are in the index
    for tok in ("startseq", "endseq", "<unk>"):
        if tok not in tokenizer.word_index:
            raise ValueError(f"Token '{tok}' missing from tokeniser — "
                             "check vocabulary construction.")

    vocab_size = len(tokenizer.word_index) + 1   # +1 for index-0 padding
    print(f"[DataPrep] Tokeniser fitted.  Vocab size: {vocab_size:,}")
    return tokenizer


def save_tokenizer(tokenizer: Tokenizer, path: str) -> None:
    """Persist tokenizer to disk with pickle."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(tokenizer, f)
    print(f"[DataPrep] Tokeniser saved → {path}")


def load_tokenizer(path: str) -> Tokenizer:
    """Load tokenizer from disk."""
    with open(path, "rb") as f:
        tok = pickle.load(f)
    print(f"[DataPrep] Tokeniser loaded ← {path}")
    return tok


# ──────────────────────────────────────────────────────────────────────────────
# 5.  MAX CAPTION LENGTH
# ──────────────────────────────────────────────────────────────────────────────

def compute_max_length(captions: dict) -> int:
    """Return the length of the longest tokenised caption."""
    max_len = max(
        len(cap.split())
        for cap_list in captions.values()
        for cap in cap_list
    )
    print(f"[DataPrep] Max caption length: {max_len}")
    return max_len


# ──────────────────────────────────────────────────────────────────────────────
# 6.  DATASET SPLITS
# ──────────────────────────────────────────────────────────────────────────────

def load_image_ids(split_file: str) -> list:
    """
    Load image IDs from a Flickr8k split file (one filename per line).
    Returns a list of image filenames.
    """
    with open(split_file, "r", encoding="utf-8") as f:
        ids = [line.strip() for line in f if line.strip()]
    print(f"[DataPrep] Loaded {len(ids):,} IDs from {split_file}")
    return ids


def filter_captions_by_ids(captions: dict, image_ids: list) -> dict:
    """Keep only captions whose key is in *image_ids*."""
    id_set = set(image_ids)
    filtered = {k: v for k, v in captions.items() if k in id_set}
    print(f"[DataPrep] Captions after split filter: {len(filtered):,}")
    return filtered


# ──────────────────────────────────────────────────────────────────────────────
# 7.  DATA GENERATOR (tf.data compatible)
# ──────────────────────────────────────────────────────────────────────────────

def create_sequences(tokenizer: Tokenizer,
                     max_length: int,
                     captions: dict,
                     features: dict,
                     vocab_size: int):
    """
    Yield (X1_image_feature, X2_partial_sequence, y_next_word_id)
    triples for every word step in every caption.

    This generator is used by the Keras model's fit() via
    tf.data.Dataset.from_generator().
    """
    for image_name, cap_list in captions.items():
        if image_name not in features:
            continue
        feature = features[image_name]          # shape: (49, 2048)

        for cap in cap_list:
            seq = tokenizer.texts_to_sequences([cap])[0]
            for i in range(1, len(seq)):
                in_seq  = pad_sequences([seq[:i]], maxlen=max_length)[0]
                out_word = seq[i]
                yield feature, in_seq, out_word


def data_generator(captions: dict,
                   features: dict,
                   tokenizer: Tokenizer,
                   max_length: int,
                   vocab_size: int,
                   batch_size: int = 64):
    """
    Infinite Keras-compatible generator that yields batches of
    ([image_features, partial_captions], next_word_id).
    """
    image_names = list(captions.keys())
    while True:
        np.random.shuffle(image_names)
        X1_batch, X2_batch, y_batch = [], [], []

        for image_name in image_names:
            if image_name not in features:
                continue
            feature = features[image_name]   # (49, 2048)

            for cap in captions[image_name]:
                seq = tokenizer.texts_to_sequences([cap])[0]
                for i in range(1, len(seq)):
                    in_seq  = pad_sequences([seq[:i]], maxlen=max_length)[0]
                    out_word = seq[i]
                    X1_batch.append(feature)
                    X2_batch.append(in_seq)
                    y_batch.append(out_word)

                    if len(X1_batch) == batch_size:
                        yield (
                            [
                                np.asarray(X1_batch, dtype=np.float16),
                                np.asarray(X2_batch, dtype=np.int32),
                            ],
                            np.asarray(y_batch, dtype=np.int32),
                        )
                        X1_batch, X2_batch, y_batch = [], [], []


def count_sequence_samples(captions: dict, tokenizer: Tokenizer) -> int:
    """
    Count the number of next-word training samples implied by a caption set.

    Each caption of length N contributes N-1 supervised examples because the
    model learns to predict each next token from the growing prefix.
    """
    total = 0
    for cap_list in captions.values():
        for cap in cap_list:
            seq = tokenizer.texts_to_sequences([cap])[0]
            if len(seq) > 1:
                total += len(seq) - 1
    return total
