"""Stage 3 Analysis & Splitting: Corpus Statistics (Table 3, Table 4, Figure 2) & Stratified 5-Fold Splits.

Computes:
- Table 3: Label distribution across LLM-Annotated, Gold-Standard, and Full datasets.
- Table 4: Corpus-level token statistics (SoMaJo if available + social/emoji-aware tokenizer).
- Figure 2: (a) Overall word-length distribution and (b) per-class word-length composition.
- Stratified 5-Fold CV splits (72% train / 8% val / 20% test per fold) saved deterministically.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (
    CORPUS_STATS_PATH,
    FIGURES_DIR,
    FOLDS_PATH,
    FULL_DATASET_PATH,
    GOLD_STANDARD_PATH,
    LABELS,
    LENGTH_BINS,
    LLM_ANNOTATED_PATH,
    N_FOLDS,
    RANDOM_SEED,
    TABLES_DIR,
    VAL_RATIO_FROM_DEV,
)
from src.utils import (
    count_words_and_tokens,
    get_length_bin,
    is_emoji_only_text,
    save_json,
    set_seed,
)


def compute_somajo_or_social_tokens(texts: List[str]) -> Tuple[List[int], str]:
    """Use SoMaJo (as in VerbaGuard Table 4) if installed; fallback to social emoji-aware tokenizer."""
    try:
        from somajo import SoMaJo

        tokenizer = SoMaJo("en_PTB", split_camel_case=False)
        token_counts = [sum(len(sent) for sent in tokenizer.tokenize_text([str(t)])) for t in texts]
        return token_counts, "SoMaJo"
    except ImportError:
        counts = [count_words_and_tokens(str(t))[1] for t in texts]
        return counts, "SocialEmojiTokenizer"


def build_table3_distribution(
    llm_df: pd.DataFrame,
    gold_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Create VerbaGuard Table 3 label distribution table."""
    rows: List[Dict[str, Any]] = []

    def _summarize(name: str, df: pd.DataFrame) -> Dict[str, Any]:
        counts = df["label"].value_counts().to_dict()
        total = len(df)
        rec: Dict[str, Any] = {"Dataset": name}
        for lbl in LABELS:
            c = int(counts.get(lbl, 0))
            pct = (100.0 * c / total) if total else 0.0
            rec[lbl] = c
            rec[f"{lbl}_%"] = round(pct, 2)
        rec["Total"] = int(total)
        return rec

    rows.append(_summarize("LLM-Annotated Dataset", llm_df))
    if gold_df is not None and len(gold_df) > 0:
        rows.append(_summarize("Gold-Standard Annotation Set", gold_df))
        combined = pd.concat(
            [llm_df[["comment_id", "text", "label"]], gold_df[["comment_id", "text", "label"]]],
            ignore_index=True,
        )
        rows.append(_summarize("Full TikTok Sentiment Dataset", combined))

    return pd.DataFrame(rows)


def plot_figure2_length_distribution(full_df: pd.DataFrame, out_path: Path) -> None:
    """Plot VerbaGuard Figure 2: (a) Overall comment length & (b) Per-class length composition."""
    bins_order = [b[0] for b in LENGTH_BINS]
    df = full_df.copy()
    df["length_bin"] = df["word_count"].apply(get_length_bin)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Figure 2(a): Overall distribution
    overall_pct = df["length_bin"].value_counts(normalize=True).reindex(bins_order, fill_value=0.0) * 100.0
    axes[0].bar(bins_order, overall_pct.values, color="#3b82f6", edgecolor="black", alpha=0.85)
    axes[0].set_title("(a) Overall Comment-Length Distribution")
    axes[0].set_xlabel("Word Count Bin")
    axes[0].set_ylabel("Percentage of Comments (%)")
    for idx, val in enumerate(overall_pct.values):
        axes[0].text(idx, val + 0.8, f"{val:.1f}%", ha="center", fontsize=9)
    axes[0].set_ylim(0, max(overall_pct.values.max() * 1.15, 10))

    # Figure 2(b): Per-class composition
    x = np.arange(len(bins_order))
    width = 0.25
    colors = {"Positive": "#10b981", "Neutral": "#64748b", "Negative": "#ef4444"}
    for i, lbl in enumerate(LABELS):
        sub = df[df["label"] == lbl]
        pct = sub["length_bin"].value_counts(normalize=True).reindex(bins_order, fill_value=0.0) * 100.0
        axes[1].bar(x + (i - 1) * width, pct.values, width=width, label=lbl, color=colors[lbl], alpha=0.85)

    axes[1].set_title("(b) Comment-Length Composition by Class")
    axes[1].set_xlabel("Word Count Bin")
    axes[1].set_ylabel("Percentage within Class (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bins_order)
    axes[1].legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_stratified_5fold_splits(
    llm_df: pd.DataFrame,
    folds_path: Path = FOLDS_PATH,
    n_folds: int = N_FOLDS,
    val_ratio: float = VAL_RATIO_FROM_DEV,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Create VerbaGuard Stratified 5-Fold CV splits (72% train / 8% val / 20% test per fold)."""
    set_seed(seed)
    df = llm_df[["comment_id", "text", "label"]].copy().reset_index(drop=True)
    y = df["label"].to_numpy()

    min_class_count = int(pd.Series(y).value_counts().min())
    effective_folds = min(n_folds, min_class_count)
    if effective_folds < n_folds:
        print(f"[WARN] Smallest class has {min_class_count} samples; reducing folds to {effective_folds}.")

    skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=seed)
    split_records: List[Dict[str, Any]] = []

    for fold_idx, (dev_idx, test_idx) in enumerate(skf.split(df, y)):
        dev_df = df.iloc[dev_idx]
        test_df = df.iloc[test_idx]

        try:
            train_idx_rel, val_idx_rel = train_test_split(
                np.arange(len(dev_df)),
                test_size=val_ratio,
                stratify=dev_df["label"],
                random_state=seed + fold_idx,
            )
        except ValueError:
            train_idx_rel, val_idx_rel = train_test_split(
                np.arange(len(dev_df)),
                test_size=val_ratio,
                random_state=seed + fold_idx,
            )

        train_ids = dev_df.iloc[train_idx_rel]["comment_id"].tolist()
        val_ids = dev_df.iloc[val_idx_rel]["comment_id"].tolist()
        test_ids = test_df["comment_id"].tolist()

        for cid in train_ids:
            split_records.append({"fold": fold_idx, "comment_id": cid, "split": "train"})
        for cid in val_ids:
            split_records.append({"fold": fold_idx, "comment_id": cid, "split": "val"})
        for cid in test_ids:
            split_records.append({"fold": fold_idx, "comment_id": cid, "split": "test"})

    folds_df = pd.DataFrame(split_records)
    folds_path.parent.mkdir(parents=True, exist_ok=True)
    folds_df.to_csv(folds_path, index=False, encoding="utf-8-sig")
    print(f"[Stage 3 Splits] Saved {effective_folds}-fold splits ({len(folds_df)} entries) to {folds_path}")
    return folds_df


def run_analysis(
    llm_path: Path = LLM_ANNOTATED_PATH,
    gold_path: Path = GOLD_STANDARD_PATH,
    folds_path: Path = FOLDS_PATH,
) -> None:
    llm_df = pd.read_csv(llm_path, dtype={"comment_id": str}, encoding="utf-8-sig")
    llm_df["source_split"] = "llm_annotated"

    gold_df = None
    if gold_path.exists():
        gold_df = pd.read_csv(gold_path, dtype={"comment_id": str}, encoding="utf-8-sig")
        gold_df["source_split"] = "gold_standard"
        full_df = pd.concat(
            [
                llm_df[["comment_id", "text", "label", "source_split"]],
                gold_df[["comment_id", "text", "label", "source_split"]],
            ],
            ignore_index=True,
        )
    else:
        full_df = llm_df[["comment_id", "text", "label", "source_split"]].copy()

    # Compute token & word counts
    wt = full_df["text"].apply(count_words_and_tokens)
    full_df["word_count"] = [x[0] for x in wt]
    full_df["social_token_count"] = [x[1] for x in wt]
    full_df["is_emoji_only"] = full_df["text"].apply(is_emoji_only_text)

    somajo_counts, tok_name = compute_somajo_or_social_tokens(full_df["text"].tolist())
    full_df["corpus_token_count"] = somajo_counts

    FULL_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(FULL_DATASET_PATH, index=False, encoding="utf-8-sig")

    # Table 3
    table3 = build_table3_distribution(llm_df, gold_df)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table3.to_csv(TABLES_DIR / "table3_label_distribution.csv", index=False, encoding="utf-8-sig")

    # Table 4
    tok_arr = full_df["corpus_token_count"].to_numpy(dtype=float)
    table4_stats = {
        "Tokenizer": tok_name,
        "Total_Comments": int(len(full_df)),
        "Emoji_Only_Comments": int(full_df["is_emoji_only"].sum()),
        "Emoji_Only_Pct": round(100.0 * float(full_df["is_emoji_only"].mean()), 2),
        "Total_Tokens": int(tok_arr.sum()),
        "Mean_Tokens_Per_Comment": round(float(np.mean(tok_arr)), 2),
        "Median_Tokens_Per_Comment": round(float(np.median(tok_arr)), 2),
        "Min_Tokens": int(tok_arr.min()),
        "Max_Tokens": int(tok_arr.max()),
        "Std_Tokens": round(float(np.std(tok_arr, ddof=1)) if len(tok_arr) > 1 else 0.0, 2),
    }
    pd.DataFrame([table4_stats]).to_csv(
        TABLES_DIR / "table4_corpus_token_stats.csv", index=False, encoding="utf-8-sig"
    )
    save_json(table4_stats, CORPUS_STATS_PATH)

    # Figure 2
    plot_figure2_length_distribution(full_df, FIGURES_DIR / "figure2_length_distribution.png")

    # 5-fold stratified split on LLM-Annotated Dataset
    create_stratified_5fold_splits(llm_df, folds_path=folds_path)

    print("\n--- Table 3: Label Distribution ---")
    print(table3.to_string(index=False))
    print("\n--- Table 4: Corpus-Level Token Statistics ---")
    print(pd.DataFrame([table4_stats]).to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3: Corpus statistics and Stratified 5-Fold splits.")
    parser.add_argument("--llm_path", type=Path, default=LLM_ANNOTATED_PATH)
    parser.add_argument("--gold_path", type=Path, default=GOLD_STANDARD_PATH)
    parser.add_argument("--folds_path", type=Path, default=FOLDS_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    run_analysis(llm_path=cli_args.llm_path, gold_path=cli_args.gold_path, folds_path=cli_args.folds_path)
