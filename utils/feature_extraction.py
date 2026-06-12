"""
feature_extractor.py
====================
Extracts spatial CNN feature maps from images using a pretrained
ResNet50 (ImageNet weights).

Key design decision
-------------------
We remove ResNet50's final average-pooling + dense layer and instead
expose the output of the last convolutional block -> shape (7, 7, 2048).
We then reshape to (49, 2048) so every image becomes a sequence of
49 spatial "patches" -> exactly what Bahdanau attention needs to attend over.
"""

import os
import pickle
import numpy as np
from tqdm import tqdm
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
IMG_SIZE = (224, 224)        # ResNet50 expected input
FEATURE_DIM = 2048           # Number of channels in last ResNet50 conv block
NUM_PATCHES = 49             # 7x7 spatial grid
FEATURE_DTYPE = np.float16   # Halves cached feature memory with minimal quality loss


# ---------------------------------------------------------------------------
# 1. BUILD THE FEATURE EXTRACTOR
# ---------------------------------------------------------------------------

def build_feature_extractor() -> Model:
    """
    Build and return a Keras Model that outputs spatial feature maps.

    Architecture path
    -----------------
    Input (224x224x3)
        -> ResNet50 backbone (all conv blocks, no top)
        -> Output of 'conv5_block3_out' layer -> (7, 7, 2048)
        -> Reshape to (49, 2048)

    The 49x2048 tensor gives the attention mechanism 49 spatial locations
    to distribute focus over when generating each output word.
    """
    base = ResNet50(
        weights="imagenet",
        include_top=False,          # strip FC layers
        input_shape=(*IMG_SIZE, 3),
    )

    # Freeze all backbone weights - we only use it for feature extraction
    base.trainable = False

    # Grab the last conv block output -> (batch, 7, 7, 2048)
    conv_output = base.get_layer("conv5_block3_out").output

    # Flatten spatial dims: (batch, 7, 7, 2048) -> (batch, 49, 2048)
    spatial_features = tf.keras.layers.Reshape(
        target_shape=(NUM_PATCHES, FEATURE_DIM),
        name="spatial_features",
    )(conv_output)

    model = Model(inputs=base.input, outputs=spatial_features, name="ResNet50_FeatureExtractor")
    print(f"[FeatureExtractor] Built.  Output shape: (batch, {NUM_PATCHES}, {FEATURE_DIM})")
    return model


# ---------------------------------------------------------------------------
# 2. IMAGE PREPROCESSING
# ---------------------------------------------------------------------------

def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load an image file, resize to 224x224, and apply ResNet50 preprocessing.

    Returns
    -------
    np.ndarray of shape (1, 224, 224, 3) -> ready to pass through the model.
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)           # (1, 224, 224, 3)
    arr = preprocess_input(arr)                 # ResNet50-specific normalisation
    return arr


# ---------------------------------------------------------------------------
# 3. BATCH FEATURE EXTRACTION
# ---------------------------------------------------------------------------

def extract_features(images_dir: str,
                     model: Model,
                     save_path: str = None) -> dict:
    """
    Extract features for every image in *images_dir*.

    Parameters
    ----------
    images_dir : str
        Path to the folder containing Flickr8k image files (.jpg).
    model : Keras Model
        The feature-extractor model returned by build_feature_extractor().
    save_path : str, optional
        If provided, serialise the feature dict to this path with pickle.

    Returns
    -------
    dict  {image_filename: np.ndarray of shape (49, 2048)}
    """
    features = {}
    image_files = [
        f for f in os.listdir(images_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print(f"[FeatureExtractor] Extracting features from {len(image_files):,} images ...")

    for fname in tqdm(image_files, desc="Extracting"):
        fpath = os.path.join(images_dir, fname)
        try:
            img_array = preprocess_image(fpath)
            feat = model.predict(img_array, verbose=0)   # (1, 49, 2048)
            features[fname] = feat[0].astype(FEATURE_DTYPE, copy=False)
        except Exception as exc:
            print(f"  [WARN] Skipping {fname}: {exc}")

    print(f"[FeatureExtractor] Done.  {len(features):,} features extracted.")

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(features, f)
        print(f"[FeatureExtractor] Features saved -> {save_path}")

    return features


def load_features(path: str) -> dict:
    """Load a previously serialised feature dict."""
    with open(path, "rb") as f:
        features = pickle.load(f)
    for name, feature in list(features.items()):
        if isinstance(feature, np.ndarray) and feature.dtype != FEATURE_DTYPE:
            features[name] = feature.astype(FEATURE_DTYPE, copy=False)
    print(f"[FeatureExtractor] Features loaded <- {path}  ({len(features):,} entries)")
    return features


# ---------------------------------------------------------------------------
# 4. SINGLE-IMAGE FEATURE EXTRACTION (inference)
# ---------------------------------------------------------------------------

def extract_single_feature(image_path: str, model: Model) -> np.ndarray:
    """
    Extract the spatial feature tensor for a single image.

    Returns
    -------
    np.ndarray of shape (1, 49, 2048) -> keeps the batch dimension so it
    can be directly passed into the Keras decoder.
    """
    img_array = preprocess_image(image_path)
    feat = model.predict(img_array, verbose=0)   # (1, 49, 2048)
    return feat.astype(FEATURE_DTYPE, copy=False)
