"""
dataset/prepare_dataset.py
===========================
Validates the Flickr8k dataset and creates train / val / test splits.

Run once after placing dataset files in dataset/Images/ and dataset/captions.txt

    python dataset/prepare_dataset.py

What it does
------------
1. Validates Images/ and captions.txt exist and are non-empty
2. Prints dataset statistics
3. Matches caption IDs to image files on disk
4. Writes:
     dataset/train_images.txt  — 6,000 images
     dataset/val_images.txt    — 1,000 images
     dataset/test_images.txt   — 1,000 images
"""

import os
import sys
import json
import random
import string
import re
from collections import Counter

# Allow imports from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config


def load_captions_raw(captions_file: str):
    """Load all (image_name, caption) pairs from captions.txt."""
    pairs = []
    with open(captions_file, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line or i == 0:
                continue
            if "\t" in line:
                parts = line.split("\t")
                if len(parts) == 3:
                    image_name, _, caption = parts
                elif len(parts) == 2:
                    image_name = parts[0].split("#")[0]
                    caption    = parts[1]
                else:
                    continue
            elif "," in line:
                idx = line.index(",")
                image_name, caption = line[:idx], line[idx + 1:]
            else:
                continue
            pairs.append((image_name.strip(), caption.strip()))
    return pairs


def write_split(image_list: list, path: str):
    with open(path, "w", encoding="utf-8") as f:
        for img in image_list:
            f.write(img + "\n")
    print(f"  ✓  {os.path.basename(path):25s}  {len(image_list):,} images")


def main():
    print("\n" + "=" * 60)
    print("  FLICKR8K DATASET PREPARATION")
    print("=" * 60)

    # 1. Validate paths
    try:
        config.validate_dataset()
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    # 2. Load captions
    print(f"\n[Prep] Loading captions from:\n       {config.CAPTIONS_FILE}")
    pairs = load_captions_raw(config.CAPTIONS_FILE)

    if not pairs:
        print("[ERROR] captions.txt appears empty or unreadable.")
        sys.exit(1)

    caption_imgs = sorted(set(img for img, _ in pairs))
    img_count    = Counter(img for img, _ in pairs)
    avg_caps     = sum(img_count.values()) / max(len(img_count), 1)

    print(f"\n[Prep] Caption entries      : {len(pairs):,}")
    print(f"[Prep] Unique images        : {len(caption_imgs):,}")
    print(f"[Prep] Avg captions/image   : {avg_caps:.1f}")

    # 3. Match against images on disk
    images_on_disk = set(os.listdir(config.IMAGES_DIR))
    matched = [img for img in caption_imgs if img in images_on_disk]
    missing = [img for img in caption_imgs if img not in images_on_disk]

    print(f"[Prep] Images on disk       : {len(images_on_disk):,}")
    print(f"[Prep] Caption↔File matches : {len(matched):,}")

    if missing:
        print(f"[Prep] ⚠  {len(missing):,} caption IDs have no matching image file.")
        print(f"          First 5 missing: {missing[:5]}")

    if len(matched) < 100:
        print(
            "\n[ERROR] Too few matched images.\n"
            "        Check that filenames in captions.txt match files in:\n"
            f"        {config.IMAGES_DIR}\n"
            f"        Example caption ID  : {caption_imgs[0] if caption_imgs else 'N/A'}\n"
            f"        Example file on disk: {next(iter(images_on_disk), 'N/A')}"
        )
        sys.exit(1)

    # 4. Vocabulary snapshot
    word_freq: Counter = Counter()
    for _, cap in pairs:
        cap = cap.lower()
        cap = re.sub(r"\d+", "", cap)
        cap = cap.translate(str.maketrans("", "", string.punctuation))
        word_freq.update(cap.split())
    vocab5 = {w for w, f in word_freq.items() if f >= config.MIN_WORD_FREQ}
    print(f"[Prep] Vocabulary (freq≥{config.MIN_WORD_FREQ}) : {len(vocab5):,} words")

    # 5. Create splits
    random.seed(42)
    random.shuffle(matched)

    n_train = min(6000, len(matched) - 2000)
    n_val   = min(1000, (len(matched) - n_train) // 2)
    n_test  = len(matched) - n_train - n_val

    train_imgs = matched[:n_train]
    val_imgs   = matched[n_train : n_train + n_val]
    test_imgs  = matched[n_train + n_val : n_train + n_val + n_test]

    print(f"\n[Prep] Writing split files → {config.DATASET_DIR}:")
    write_split(train_imgs, config.TRAIN_SPLIT)
    write_split(val_imgs,   config.VAL_SPLIT)
    write_split(test_imgs,  config.TEST_SPLIT)

    # 6. Save dataset info JSON
    dataset_info = {
        "images_dir"              : config.IMAGES_DIR,
        "captions_file"           : config.CAPTIONS_FILE,
        "n_train"                 : len(train_imgs),
        "n_val"                   : len(val_imgs),
        "n_test"                  : len(test_imgs),
        "total_matched"           : len(matched),
        "vocab_size_min5"         : len(vocab5),
        "avg_captions_per_image"  : round(avg_caps, 2),
    }
    info_path = os.path.join(config.DATASET_DIR, "dataset_info.json")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, indent=2)

    print(f"\n[Prep] Dataset info saved → {info_path}")
    print("\n" + "=" * 60)
    print("  ✅  DATASET PREPARATION COMPLETE")
    print("=" * 60)
    print("\nNext step:")
    print("    python training/train.py\n")


if __name__ == "__main__":
    main()
