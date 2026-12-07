"""Shared utilities for seeding, tokenization helpers, metrics, and Colab T4 hardware checks."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from src.config import ID2LABEL, LABEL2ID, LABELS, LENGTH_BINS, RANDOM_SEED


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except (ImportError, OSError):
        pass


def ensure_dirs(paths: Sequence[Path]) -> None:
    """Create directories if they do not exist."""
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def save_json(data: Any, path: Path) -> None:
    """Write JSON cleanly with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# Regex that captures placeholders, word tokens, text emoticons, and individual Unicode emojis/symbols
TOKEN_REGEX = re.compile(
    r"\[[A-Z_]+\]|[:;=xX][-~]?[)D(pP]+|[\w]+|[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]",
    flags=re.UNICODE,
)


def tokenize_social_text(text: str) -> List[str]:
    """Tokenize comment preserving placeholders ([USER]), words, and individual emojis."""
    if not isinstance(text, str):
        return []
    return TOKEN_REGEX.findall(text)


def count_words_and_tokens(text: str) -> Tuple[int, int]:
    """Return (whitespace_word_count, social_token_count)."""
    if not isinstance(text, str) or not text.strip():
        return 0, 0
    ws_words = len(text.strip().split())
    social_tokens = len(tokenize_social_text(text))
    return ws_words, social_tokens


def is_emoji_only_text(text: str) -> bool:
    """Return True if text has no alphanumeric characters and at least one non-whitespace char."""
    if not isinstance(text, str) or not text.strip():
        return False
    # Strip placeholders like [USER] before checking alphanumeric content
    stripped = re.sub(r"\[[A-Z_]+\]", "", text).strip()
    if not stripped:
        return False
    return not any(ch.isalnum() for ch in stripped)


def get_length_bin(word_count: int) -> str:
    """Map word/token count to VerbaGuard length bin."""
    for name, low, high in LENGTH_BINS:
        if low <= word_count <= high:
            return name
    return ">50"


def word_segment_vietnamese(texts: Sequence[str]) -> List[str]:
    """Segment Vietnamese words (e.g. 'tôi là' -> 'tôi_là') for PhoBERT.

    Uses pyvi if available, falling back to underthesea, and preserving [USER]/[PERSON]/[ORG].
    """
    segmenter = None
    try:
        from pyvi import ViTokenizer

        segmenter = lambda s: ViTokenizer.tokenize(s)
    except ImportError:
        try:
            from underthesea import word_tokenize

            segmenter = lambda s: word_tokenize(s, format="text")
        except ImportError as exc:
            raise ImportError(
                "PhoBERT requires Vietnamese word segmentation. Install `pyvi` or `underthesea`."
            ) from exc

    placeholder_re = re.compile(r"(\[[A-Z_]+\])")
    outputs: List[str] = []
    for t in texts:
        t_str = str(t) if t is not None else ""
        # Protect bracketed placeholders so pyvi does not split `[ USER ]`
        parts = placeholder_re.split(t_str)
        seg_parts = [
            p if placeholder_re.fullmatch(p) else segmenter(p)
            for p in parts
            if p != ""
        ]
        outputs.append(" ".join(seg_parts).strip())
    return outputs


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute VerbaGuard benchmark metrics: Accuracy, Macro-P/R/F1, ROC-AUC, PR-AUC, and per-class P/R/F1."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    labels_idx = list(range(len(LABELS)))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels_idx, zero_division=0
    )

    metrics: Dict[str, Any] = {
        "accuracy": acc,
        "macro_precision": float(np.mean(p_cls)),
        "macro_recall": float(np.mean(r_cls)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, labels=labels_idx, average="macro", zero_division=0)),
        "per_class": {},
    }

    for idx, name in ID2LABEL.items():
        metrics["per_class"][name] = {
            "precision": float(p_cls[idx]),
            "recall": float(r_cls[idx]),
            "f1": float(f1_cls[idx]),
            "support": int(sup_cls[idx]),
        }

    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob, dtype=float)
        y_bin = label_binarize(y_true_arr, classes=labels_idx)
        try:
            # Handle case where a small test subset misses one class
            present_classes = [i for i in labels_idx if y_bin[:, i].sum() > 0]
            if len(present_classes) == len(labels_idx):
                metrics["macro_roc_auc"] = float(
                    roc_auc_score(y_bin, y_prob_arr, average="macro", multi_class="ovr")
                )
                metrics["macro_pr_auc"] = float(
                    average_precision_score(y_bin, y_prob_arr, average="macro")
                )
            elif len(present_classes) >= 2:
                metrics["macro_roc_auc"] = float(
                    np.mean([roc_auc_score(y_bin[:, i], y_prob_arr[:, i]) for i in present_classes])
                )
                metrics["macro_pr_auc"] = float(
                    np.mean([average_precision_score(y_bin[:, i], y_prob_arr[:, i]) for i in present_classes])
                )
            else:
                metrics["macro_roc_auc"] = None
                metrics["macro_pr_auc"] = None
        except ValueError:
            metrics["macro_roc_auc"] = None
            metrics["macro_pr_auc"] = None
    else:
        metrics["macro_roc_auc"] = None
        metrics["macro_pr_auc"] = None

    return metrics


def compute_length_binned_macro_f1(
    texts: Sequence[str],
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> Dict[str, Optional[float]]:
    """Compute Macro-F1 across VerbaGuard word-count bins plus emoji-only slice."""
    df_tmp = pd.DataFrame(
        {
            "text": list(texts),
            "y_true": list(y_true),
            "y_pred": list(y_pred),
        }
    )
    df_tmp["word_count"] = df_tmp["text"].apply(lambda s: count_words_and_tokens(str(s))[0])
    df_tmp["bin"] = df_tmp["word_count"].apply(get_length_bin)
    df_tmp["is_emoji_only"] = df_tmp["text"].apply(is_emoji_only_text)

    results: Dict[str, Optional[float]] = {}
    for bin_name, _, _ in LENGTH_BINS:
        sub = df_tmp[df_tmp["bin"] == bin_name]
        if len(sub) == 0:
            results[bin_name] = None
        else:
            present = sorted(set(sub["y_true"]).union(set(sub["y_pred"])))
            results[bin_name] = float(
                f1_score(sub["y_true"], sub["y_pred"], labels=present, average="macro", zero_division=0)
            )

    emoji_sub = df_tmp[df_tmp["is_emoji_only"]]
    if len(emoji_sub) > 0:
        present = sorted(set(emoji_sub["y_true"]).union(set(emoji_sub["y_pred"])))
        results["emoji_only"] = float(
            f1_score(emoji_sub["y_true"], emoji_sub["y_pred"], labels=present, average="macro", zero_division=0)
        )
    else:
        results["emoji_only"] = None
    return results


def encode_labels(series: pd.Series) -> np.ndarray:
    """Convert string labels ('Positive'/'Neutral'/'Negative', 'pos'/'neu'/'neg', or '0'/'1'/'2') to integer IDs."""
    alias_map = {
        "positive": 0, "pos": 0, "0": 0, "0.0": 0,
        "neutral": 1, "neu": 1, "1": 1, "1.0": 1,
        "negative": 2, "neg": 2, "2": 2, "2.0": 2,
    }
    normalized = series.astype(str).str.strip().str.lower()
    unknown = set(normalized.unique()) - set(alias_map.keys())
    if unknown:
        raise ValueError(f"Found invalid labels: {unknown}. Expected {LABELS} or 0/1/2.")
    return normalized.map(alias_map).to_numpy(dtype=int)


def get_torch_precision_flags() -> Tuple[bool, bool]:
    """Return (use_fp16, use_bf16) safely for Colab T4 (Turing) and newer GPUs."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False, False
        bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        if bf16_ok:
            return False, True
        return True, False
    except ImportError:
        return False, False
