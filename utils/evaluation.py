"""
evaluation.py
=============
Caption quality evaluation using:
    • BLEU-1 … BLEU-4   (nltk corpus_bleu)
    • METEOR             (nltk meteor_score)
    • CIDEr              (custom lightweight implementation)

All metrics follow the MS-COCO evaluation convention:
    • One image may have 5 reference captions.
    • The hypothesis is compared against all references simultaneously.

Usage
-----
    scores = evaluate_model(model, tokenizer, features, test_captions, max_length)
    print_evaluation_report(scores)
"""

import math
import numpy as np
from collections import Counter, defaultdict

import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score

# Download required NLTK data on first run
for resource in ("wordnet", "omw-1.4", "punkt"):
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


# ──────────────────────────────────────────────────────────────────────────────
# 1.  BLEU SCORES
# ──────────────────────────────────────────────────────────────────────────────

def compute_bleu(references: list, hypotheses: list) -> dict:
    """
    Compute corpus-level BLEU-1 through BLEU-4.

    Parameters
    ----------
    references  : list[list[list[str]]]
        Outer list = images; inner list = reference captions;
        innermost list = token list.
        Example: [[["a","dog","runs"],["dog","in","park"]], ...]
    hypotheses  : list[list[str]]
        One tokenised hypothesis per image.

    Returns
    -------
    dict  {"bleu_1": float, "bleu_2": float, "bleu_3": float, "bleu_4": float}
    """
    smoothing = SmoothingFunction().method4

    bleu_1 = corpus_bleu(references, hypotheses,
                          weights=(1, 0, 0, 0), smoothing_function=smoothing)
    bleu_2 = corpus_bleu(references, hypotheses,
                          weights=(0.5, 0.5, 0, 0), smoothing_function=smoothing)
    bleu_3 = corpus_bleu(references, hypotheses,
                          weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothing)
    bleu_4 = corpus_bleu(references, hypotheses,
                          weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothing)

    return {
        "bleu_1": round(float(bleu_1), 4),
        "bleu_2": round(float(bleu_2), 4),
        "bleu_3": round(float(bleu_3), 4),
        "bleu_4": round(float(bleu_4), 4),
    }


# ──────────────────────────────────────────────────────────────────────────────
# 2.  METEOR SCORE
# ──────────────────────────────────────────────────────────────────────────────

def compute_meteor(references: list, hypotheses: list) -> float:
    """
    Compute average METEOR score across the corpus.

    Parameters
    ----------
    references  : list[list[list[str]]]
        Outer = images, inner = reference captions, innermost = token list.
    hypotheses  : list[list[str]]
        One tokenised hypothesis per image.

    Returns
    -------
    float — average METEOR score

    Note
    ----
    nltk.translate.meteor_score.meteor_score() requires BOTH references and
    hypothesis to be pre-tokenised lists of strings, NOT raw sentences.
    Passing a plain string causes:
        TypeError: "hypothesis" expects pre-tokenized hypothesis (Iterable[str])
    """
    scores = []
    for refs, hyp in zip(references, hypotheses):
        # Ensure hypothesis is a list of tokens
        if isinstance(hyp, str):
            hyp_tokens = hyp.split()
        else:
            hyp_tokens = list(hyp)

        # Ensure each reference is a list of tokens (not a joined string)
        ref_token_lists = []
        for r in refs:
            if isinstance(r, str):
                ref_token_lists.append(r.split())
            else:
                ref_token_lists.append(list(r))

        # meteor_score(references, hypothesis) — both tokenised
        score = meteor_score(ref_token_lists, hyp_tokens)
        scores.append(score)
    return round(float(np.mean(scores)), 4) if scores else 0.0


# ──────────────────────────────────────────────────────────────────────────────
# 3.  LIGHTWEIGHT CIDEr
# ──────────────────────────────────────────────────────────────────────────────

def _compute_ngrams(tokens: list, n: int) -> Counter:
    """Return n-gram counts for a token list."""
    return Counter(
        tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)
    )


def compute_cider(references: list, hypotheses: list, n: int = 4) -> float:
    """
    Lightweight TF-IDF-weighted CIDEr-D implementation.

    Parameters
    ----------
    references  : list[list[list[str]]]
    hypotheses  : list[list[str]]
    n           : max n-gram order (default 4)

    Returns
    -------
    float — average CIDEr score (× 10 to match MS-COCO scale)
    """
    # Build IDF across the reference corpus
    num_images = len(references)
    doc_freq: defaultdict = defaultdict(int)

    for ref_list in references:
        ngrams_in_image = set()
        for ref in ref_list:
            for k in range(1, n + 1):
                for ng in _compute_ngrams(ref, k):
                    ngrams_in_image.add(ng)
        for ng in ngrams_in_image:
            doc_freq[ng] += 1

    def idf(ng):
        return math.log(num_images / (doc_freq[ng] + 1.0))

    scores = []
    for ref_list, hyp in zip(references, hypotheses):
        hyp_score = 0.0
        for k in range(1, n + 1):
            hyp_ng   = _compute_ngrams(hyp, k)
            hyp_len  = max(sum(hyp_ng.values()), 1)

            ref_combined: Counter = Counter()
            for ref in ref_list:
                ref_combined += _compute_ngrams(ref, k)
            ref_len = max(sum(ref_combined.values()), 1)

            # TF-IDF weighted overlap
            numerator   = sum(
                min(hyp_ng.get(ng, 0), ref_combined.get(ng, 0)) * idf(ng)
                for ng in (set(hyp_ng) | set(ref_combined))
            )
            denominator = (
                sum(hyp_ng[ng] * idf(ng) for ng in hyp_ng) *
                sum(ref_combined[ng] * idf(ng) for ng in ref_combined)
            ) ** 0.5 + 1e-10

            hyp_score += numerator / denominator

        scores.append(hyp_score / n)

    cider = float(np.mean(scores)) * 10   # MS-COCO scale
    return round(float(cider), 4)


# ──────────────────────────────────────────────────────────────────────────────
# 4.  FULL EVALUATION PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_model(model,
                   tokenizer,
                   features: dict,
                   captions: dict,
                   max_length: int,
                   beam_width: int = 3,
                   max_eval_images: int = 500) -> dict:
    """
    Run end-to-end evaluation on the test set.

    For each test image:
        1. Generate a beam-search caption.
        2. Collect reference captions.
        3. Accumulate BLEU / METEOR / CIDEr inputs.

    Returns
    -------
    dict with keys: bleu_1 … bleu_4, meteor, cider
    """
    from utils.caption_generator import generate_caption_beam
    from tqdm import tqdm

    all_refs  = []
    all_hyps  = []

    image_names = list(captions.keys())[:max_eval_images]

    for image_name in tqdm(image_names, desc="Evaluating", unit="img"):
        if image_name not in features:
            continue

        feature = features[image_name]
        feature = np.expand_dims(feature, axis=0)   # (1, 49, 2048)

        # Generate one caption (greedy for speed during eval)
        hyp_str = generate_caption_beam(
            model          = model,
            tokenizer      = tokenizer,
            feature        = feature,
            max_length     = max_length,
            beam_width     = beam_width,
            n_best         = 1,
        )[0]

        hyp_tokens = hyp_str.split()

        # Collect references — strip sentinel tokens
        refs = []
        for cap in captions[image_name]:
            tokens = [w for w in cap.split()
                      if w not in ("startseq", "endseq")]
            refs.append(tokens)

        all_refs.append(refs)
        all_hyps.append(hyp_tokens)

    print(f"[Eval] Evaluated on {len(all_hyps):,} images.")

    bleu_scores = compute_bleu(all_refs, all_hyps)
    meteor      = compute_meteor(all_refs, all_hyps)
    cider       = compute_cider(all_refs, all_hyps)

    scores = {**bleu_scores, "meteor": meteor, "cider": cider}
    return scores


# ──────────────────────────────────────────────────────────────────────────────
# 5.  PRETTY PRINT
# ──────────────────────────────────────────────────────────────────────────────

def print_evaluation_report(scores: dict) -> None:
    """Print a formatted evaluation report."""
    print("\n" + "="*55)
    print("   IMAGE CAPTIONING — EVALUATION RESULTS")
    print("="*55)
    print(f"  BLEU-1  : {scores.get('bleu_1', 0):.4f}")
    print(f"  BLEU-2  : {scores.get('bleu_2', 0):.4f}")
    print(f"  BLEU-3  : {scores.get('bleu_3', 0):.4f}")
    print(f"  BLEU-4  : {scores.get('bleu_4', 0):.4f}")
    print(f"  METEOR  : {scores.get('meteor', 0):.4f}")
    print(f"  CIDEr   : {scores.get('cider', 0):.4f}")
    print("="*55 + "\n")
