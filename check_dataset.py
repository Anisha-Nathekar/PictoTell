"""
check_dataset.py
================
Quick standalone script to verify your Flickr8k dataset is correctly
placed before running the full training pipeline.

Usage
-----
    python check_dataset.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import config


def main():
    print("\n" + "=" * 60)
    print("  FLICKR8K DATASET VALIDATOR")
    print("=" * 60)
    print(f"\n  Looking for files in:\n  {config.DATASET_DIR}\n")

    errors = []

    # Check Images/ folder
    if not os.path.isdir(config.IMAGES_DIR):
        errors.append(
            f"  ✗  dataset/Images/  NOT FOUND\n"
            f"     Create this folder and paste all Flickr8k .jpg files into it.\n"
            f"     Expected path: {config.IMAGES_DIR}"
        )
    else:
        all_files = os.listdir(config.IMAGES_DIR)
        jpgs      = [f for f in all_files if f.lower().endswith(".jpg")]
        others    = [f for f in all_files if not f.lower().endswith((".jpg",".gitkeep"))]
        print(f"  ✓  dataset/Images/")
        print(f"       .jpg files  : {len(jpgs):,}")
        if others:
            print(f"       Other files : {len(others)}  (will be ignored)")
        if len(jpgs) == 0:
            errors.append(
                "  ✗  dataset/Images/ is empty.\n"
                "     Paste all Flickr8k .jpg images into it."
            )
        elif len(jpgs) < 8000:
            print(f"  ⚠   Only {len(jpgs):,} images found — Flickr8k should have ~8,091.")

    # Check captions.txt
    if not os.path.isfile(config.CAPTIONS_FILE):
        errors.append(
            f"  ✗  dataset/captions.txt  NOT FOUND\n"
            f"     Copy captions.txt from the Flickr8k download.\n"
            f"     Expected path: {config.CAPTIONS_FILE}"
        )
    else:
        with open(config.CAPTIONS_FILE, "r", encoding="utf-8", errors="replace") as f:
            lines = [l for l in f if l.strip()]
        print(f"  ✓  dataset/captions.txt")
        print(f"       Lines (incl. header) : {len(lines):,}")

        # Detect format
        sample = lines[1] if len(lines) > 1 else ""
        if "\t" in sample:
            parts = sample.split("\t")
            if len(parts) == 3:
                print(f"       Format detected     : 3-column TSV (Kaggle format ✓)")
            elif len(parts) == 2:
                print(f"       Format detected     : 2-column TSV (original format ✓)")
        elif "," in sample:
            print(f"       Format detected     : CSV")
        else:
            print(f"       Format detected     : unknown — may cause issues")

        if len(lines) < 40000:
            print(f"  ⚠   Expected ~40,000+ lines (5 captions × 8,091 images).")

    # Check split files
    print()
    for label, path in [
        ("train_images.txt", config.TRAIN_SPLIT),
        ("val_images.txt",   config.VAL_SPLIT),
        ("test_images.txt",  config.TEST_SPLIT),
    ]:
        if os.path.isfile(path):
            with open(path) as f:
                n = sum(1 for l in f if l.strip())
            print(f"  ✓  dataset/{label}  ({n:,} images)")
        else:
            print(f"  ·  dataset/{label}  not created yet")

    # Result
    print("\n" + "-" * 60)
    if errors:
        print("\n  Issues found:\n")
        for e in errors:
            print(e)
        print(
            "\n  Fix the issues above, then run:\n"
            "      python dataset/prepare_dataset.py\n"
        )
        sys.exit(1)
    else:
        print(
            "\n  ✅  Dataset looks good!\n\n"
            "  If splits don't exist yet, run:\n"
            "      python dataset/prepare_dataset.py\n\n"
            "  Then start training:\n"
            "      python training/train.py\n"
        )


if __name__ == "__main__":
    main()
