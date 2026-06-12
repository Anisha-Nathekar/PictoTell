"""
run.py
======
Convenience launcher with pre-flight checks.

Usage
-----
    python run.py          # starts Flask on http://localhost:5000
    python run.py --check  # run checks only, do not start server
"""

import os
import sys
import argparse


def check_environment():
    """Run all pre-flight checks and print a clear status report."""
    print("\n" + "=" * 60)
    print("  IMAGE CAPTION GENERATOR — PRE-FLIGHT CHECKS")
    print("=" * 60)

    all_ok   = True
    warnings = []

    # ── Python version ────────────────────────────────────────────────────
    major, minor = sys.version_info[:2]
    if major < 3 or (major == 3 and minor < 8):
        print(f"  ✗  Python {major}.{minor} — requires 3.8+")
        all_ok = False
    else:
        print(f"  ✓  Python {major}.{minor}")

    # ── Required packages ─────────────────────────────────────────────────
    packages = [
        ("tensorflow", "tensorflow"),
        ("flask",      "Flask"),
        ("PIL",        "Pillow"),
        ("nltk",       "nltk"),
        ("numpy",      "numpy"),
        ("tqdm",       "tqdm"),
    ]
    for module, display in packages:
        try:
            __import__(module)
            print(f"  ✓  {display}")
        except ImportError:
            print(f"  ✗  {display} not installed  →  pip install {display.lower()}")
            all_ok = False

    # ── Dataset ───────────────────────────────────────────────────────────
    import config

    images_ok   = os.path.isdir(config.IMAGES_DIR)
    captions_ok = os.path.isfile(config.CAPTIONS_FILE)
    splits_ok   = all(os.path.isfile(p) for p in [
        config.TRAIN_SPLIT, config.VAL_SPLIT, config.TEST_SPLIT
    ])

    print("\n  — Dataset —")
    if images_ok:
        n = len([f for f in os.listdir(config.IMAGES_DIR)
                 if f.lower().endswith(".jpg")])
        print(f"  ✓  dataset/Images/         ({n:,} .jpg files)")
    else:
        print("  ✗  dataset/Images/          MISSING")
        print("     → Paste Flickr8k images into dataset/Images/")
        all_ok = False

    if captions_ok:
        print("  ✓  dataset/captions.txt")
    else:
        print("  ✗  dataset/captions.txt     MISSING")
        print("     → Paste Flickr8k captions.txt into dataset/")
        all_ok = False

    if splits_ok:
        print("  ✓  Train / Val / Test split files")
    else:
        msg = "  ✗  Split files missing"
        if images_ok and captions_ok:
            msg += "     → Run: python dataset/prepare_dataset.py"
        print(msg)
        warnings.append("Run  python dataset/prepare_dataset.py  to create splits.")

    # ── Model artefacts ───────────────────────────────────────────────────
    print("\n  — Model Artefacts —")
    artefacts = [
        (config.MODEL_BEST_PATH,   "caption_model_best.keras"),
        (config.TOKENIZER_PATH,    "tokenizer.pkl"),
        (config.MODEL_CONFIG_PATH, "model_config.json"),
    ]
    model_ready = True
    for path, name in artefacts:
        if os.path.isfile(path):
            size = os.path.getsize(path) / (1024 * 1024)
            print(f"  ✓  {name}  ({size:.1f} MB)")
        else:
            print(f"  ✗  {name}  MISSING")
            model_ready = False

    if not model_ready:
        warnings.append("Run  python training/train.py  to train the model.")

    # ── Features cache ────────────────────────────────────────────────────
    if os.path.isfile(config.FEATURES_PATH):
        size = os.path.getsize(config.FEATURES_PATH) / (1024 * 1024)
        print(f"  ✓  features.pkl  ({size:.1f} MB)  — CNN features cached")
    else:
        print("  ·  features.pkl  not found  — will be created during training")

    # ── Evaluation scores ─────────────────────────────────────────────────
    print("\n  — Evaluation —")
    if os.path.isfile(config.EVAL_SCORES_PATH):
        import json
        with open(config.EVAL_SCORES_PATH) as f:
            scores = json.load(f)
        print(f"  ✓  eval_scores.json  "
              f"(BLEU-4={scores.get('bleu_4',0):.3f}  "
              f"METEOR={scores.get('meteor',0):.3f})")
    else:
        print("  ·  eval_scores.json  not found")
        warnings.append("Run  python training/evaluate.py  after training.")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "-" * 60)
    if warnings:
        print("\n  Next steps:")
        for i, w in enumerate(warnings, 1):
            print(f"    {i}. {w}")

    if all_ok and model_ready:
        print("\n  ✅  All checks passed. Ready to serve captions.")
    elif all_ok:
        print("\n  ⚠   Dependencies OK, but model not trained yet.")
    else:
        print("\n  ✗   Some checks failed. Fix the issues above first.")
    print()

    return all_ok, model_ready


def main():
    parser = argparse.ArgumentParser(description="CaptionAI launcher")
    parser.add_argument("--check",  action="store_true",
                        help="Run pre-flight checks only, do not start server")
    parser.add_argument("--host",   default="0.0.0.0")
    parser.add_argument("--port",   type=int, default=5000)
    parser.add_argument("--debug",  action="store_true", default=True)
    args = parser.parse_args()

    all_ok, model_ready = check_environment()

    if args.check:
        sys.exit(0 if (all_ok and model_ready) else 1)

    if not all_ok:
        print("Fix the errors above before starting the server.\n")
        sys.exit(1)

    # Start Flask
    from app import app
    print(f"  Starting Flask on http://{args.host}:{args.port}\n")
    app.run(debug=args.debug, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
