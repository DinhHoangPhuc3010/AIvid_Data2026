"""Stage 2A: Stratified Sampling (2,000 -> 5x400 Blinded Rounds), IAA Metrics, & Gold-Standard Resolution.

Implements VerbaGuard Stage 2:
- `--mode sample`: Stratified sampling of N=2,000 comments split into 5 non-overlapping rounds (400/round),
  generating blinded annotation sheets for A1, A2, A3.
- `--mode iaa`: Merges blinded A1/A2/A3 sheets per round, computes Overall Krippendorff's alpha,
  One-vs-Rest class-specific alpha (Positive, Neutral, Negative), Pairwise Cohen's kappa (A1-A2,
  A1-A3, A2-A3, Average), exports Table 2 CSV and per-round disagreement files.
- `--mode resolve`: Applies majority vote across rounds + optional consensus overrides to build
  data/annotation/gold_standard_2000.csv.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

from src.config import (
    CLEAN_COMMENTS_PATH,
    GOLD_SAMPLE_SIZE,
    GOLD_STANDARD_PATH,
    LABEL2ID,
    LABELS,
    NUM_ROUNDS,
    RANDOM_SEED,
    ROUNDS_DIR,
    TABLES_DIR,
)
from src.utils import get_length_bin, set_seed


def nominal_krippendorff_alpha(reliability_matrix: np.ndarray) -> float:
    """Compute nominal Krippendorff's alpha for an (n_annotators, n_items) integer matrix.

    Uses the `krippendorff` package if installed; otherwise uses an exact closed-form nominal
    coincidence matrix implementation (matching Krippendorff 2011).
    Missing entries should be encoded as -1 or np.nan.
    """
    try:
        import krippendorff

        mat = reliability_matrix.astype(float)
        mat[mat < 0] = np.nan
        val = krippendorff.alpha(reliability_data=mat, level_of_measurement="nominal")
        if not np.isnan(val):
            return float(val)
    except (ImportError, ValueError):
        pass

    # Exact fallback for nominal Krippendorff's alpha
    n_items = reliability_matrix.shape[1]
    coincidence_counts: Dict[Tuple[int, int], float] = {}
    marginal_counts: Counter = Counter()
    total_pairable_n = 0.0

    for j in range(n_items):
        vals = [int(v) for v in reliability_matrix[:, j] if v >= 0]
        m_u = len(vals)
        if m_u < 2:
            continue
        for c in vals:
            marginal_counts[c] += 1
        total_pairable_n += m_u
        weight = 1.0 / (m_u - 1)
        for a_idx in range(m_u):
            for b_idx in range(m_u):
                if a_idx == b_idx:
                    continue
                pair = (vals[a_idx], vals[b_idx])
                coincidence_counts[pair] = coincidence_counts.get(pair, 0.0) + weight

    if total_pairable_n <= 1:
        return 0.0

    # Observed disagreement Do and expected disagreement De
    do_num = sum(val for (c, k), val in coincidence_counts.items() if c != k)
    de_num = 0.0
    categories = list(marginal_counts.keys())
    for c in categories:
        for k in categories:
            if c != k:
                de_num += marginal_counts[c] * marginal_counts[k]

    if de_num == 0:
        return 1.0 if do_num == 0 else 0.0

    do = do_num / total_pairable_n
    de = de_num / (total_pairable_n * (total_pairable_n - 1))
    return float(1.0 - (do / de))


def create_stratified_rounds(
    clean_path: Path = CLEAN_COMMENTS_PATH,
    rounds_dir: Path = ROUNDS_DIR,
    sample_size: int = GOLD_SAMPLE_SIZE,
    num_rounds: int = NUM_ROUNDS,
    seed: int = RANDOM_SEED,
) -> None:
    """Stratified-sample N comments and split into non-overlapping blinded annotator sheets."""
    set_seed(seed)
    df = pd.read_csv(clean_path, dtype={"comment_id": str}, encoding="utf-8-sig")
    if len(df) == 0:
        raise ValueError(f"Empty clean dataset at {clean_path}")

    actual_n = min(sample_size, len(df))
    if actual_n < sample_size:
        print(
            f"[WARN] Dataset has only {len(df)} rows (< {sample_size}). "
            f"Sampling {actual_n} rows for testing/prototyping."
        )

    # Construct structural strata (emoji-only vs word-length bin)
    df["stratum"] = np.where(
        df["is_emoji_only"].astype(bool),
        "emoji_only",
        df["word_count"].astype(int).apply(get_length_bin),
    )
    # Collapse rare strata (< num_rounds * 2) so stratified splitting never fails
    counts = df["stratum"].value_counts()
    rare = counts[counts < max(num_rounds, 5)].index
    if len(rare) > 0:
        df.loc[df["stratum"].isin(rare), "stratum"] = "other"

    if actual_n == len(df):
        sampled_df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    else:
        try:
            sampled_df, _ = train_test_split(
                df,
                train_size=actual_n,
                stratify=df["stratum"],
                random_state=seed,
            )
            sampled_df = sampled_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        except ValueError:
            sampled_df = df.sample(n=actual_n, random_state=seed).reset_index(drop=True)

    rounds_dir.mkdir(parents=True, exist_ok=True)
    # Assign rounds balanced across strata
    sampled_df = sampled_df.sort_values("stratum").reset_index(drop=True)
    sampled_df["round"] = [(i % num_rounds) + 1 for i in range(len(sampled_df))]
    sampled_df = sampled_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Save index manifest
    sampled_df[["comment_id", "text", "stratum", "round"]].to_csv(
        rounds_dir / "sampled_manifest.csv", index=False, encoding="utf-8-sig"
    )

    for r in range(1, num_rounds + 1):
        sub = sampled_df[sampled_df["round"] == r][["comment_id", "text"]].reset_index(drop=True)
        for ann in ("A1", "A2", "A3"):
            ann_df = sub.copy()
            ann_df["label"] = ""
            ann_df["notes"] = ""
            ann_df.to_csv(rounds_dir / f"round_{r}_{ann}.csv", index=False, encoding="utf-8-sig")

    print(
        f"[Stage 2A Sample] Created {num_rounds} blinded rounds (total={len(sampled_df)} rows) in {rounds_dir}"
    )


LABEL_ALIASES = {
    "positive": "Positive",
    "pos": "Positive",
    "0": "Positive",
    "0.0": "Positive",
    "neutral": "Neutral",
    "neu": "Neutral",
    "1": "Neutral",
    "1.0": "Neutral",
    "negative": "Negative",
    "neg": "Negative",
    "2": "Negative",
    "2.0": "Negative",
}


def _normalize_label(val: object) -> Optional[str]:
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if s in LABEL_ALIASES:
        return LABEL_ALIASES[s]
    return None


def _read_csv_safe(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, dtype={"comment_id": str}, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Unable to decode {path}")


def load_round_annotations(rounds_dir: Path, round_idx: int) -> pd.DataFrame:
    """Load and merge A1, A2, A3 blinded CSVs for a given round (or merged round_{r}_merged.csv)."""
    merged_path = rounds_dir / f"round_{round_idx}_merged.csv"
    if merged_path.exists():
        df = _read_csv_safe(merged_path)
    else:
        a1 = _read_csv_safe(rounds_dir / f"round_{round_idx}_A1.csv")
        a2 = _read_csv_safe(rounds_dir / f"round_{round_idx}_A2.csv")
        a3 = _read_csv_safe(rounds_dir / f"round_{round_idx}_A3.csv")
        df = a1[["comment_id", "text"]].copy()
        df["A1_label"] = a1["label"]
        df["A2_label"] = a2["label"]
        df["A3_label"] = a3["label"]

    for col in ("A1_label", "A2_label", "A3_label"):
        df[col] = df[col].apply(_normalize_label)
    return df


def compute_iaa_across_rounds(
    rounds_dir: Path = ROUNDS_DIR,
    num_rounds: int = NUM_ROUNDS,
    output_table: Path = TABLES_DIR / "table2_iaa_metrics.csv",
) -> pd.DataFrame:
    """Compute Table 2 metrics (Krippendorff's alpha, One-vs-Rest alpha, Pairwise Cohen's kappa)."""
    rows: List[Dict] = []
    for r in range(1, num_rounds + 1):
        try:
            df = load_round_annotations(rounds_dir, r)
        except FileNotFoundError:
            print(f"[INFO] Round {r} files not found; skipping.")
            continue

        valid = df.dropna(subset=["A1_label", "A2_label", "A3_label"]).copy()
        if len(valid) == 0:
            print(f"[WARN] Round {r} has 0 fully labeled rows across A1/A2/A3; skipping.")
            continue

        a1 = valid["A1_label"].map(LABEL2ID).to_numpy()
        a2 = valid["A2_label"].map(LABEL2ID).to_numpy()
        a3 = valid["A3_label"].map(LABEL2ID).to_numpy()
        mat = np.vstack([a1, a2, a3])

        overall_alpha = nominal_krippendorff_alpha(mat)
        ovr_alphas = {}
        for lbl in LABELS:
            lid = LABEL2ID[lbl]
            bin_mat = (mat == lid).astype(int)
            ovr_alphas[lbl] = nominal_krippendorff_alpha(bin_mat)

        k12 = float(cohen_kappa_score(a1, a2))
        k13 = float(cohen_kappa_score(a1, a3))
        k23 = float(cohen_kappa_score(a2, a3))
        k_avg = float(np.mean([k12, k13, k23]))

        # Export disagreements for guideline refinement
        disagreements = valid[
            (valid["A1_label"] != valid["A2_label"])
            | (valid["A2_label"] != valid["A3_label"])
            | (valid["A1_label"] != valid["A3_label"])
        ]
        disagreements.to_csv(rounds_dir / f"round_{r}_disagreements.csv", index=False, encoding="utf-8-sig")

        rows.append(
            {
                "Round": f"Round {r}",
                "N_Evaluated": int(len(valid)),
                "N_Disagreements": int(len(disagreements)),
                "Krippendorff_alpha": round(overall_alpha, 4),
                "Positive_alpha": round(ovr_alphas["Positive"], 4),
                "Neutral_alpha": round(ovr_alphas["Neutral"], 4),
                "Negative_alpha": round(ovr_alphas["Negative"], 4),
                "Kappa_A1_A2": round(k12, 4),
                "Kappa_A1_A3": round(k13, 4),
                "Kappa_A2_A3": round(k23, 4),
                "Kappa_Average": round(k_avg, 4),
            }
        )

    res_df = pd.DataFrame(rows)
    output_table.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(output_table, index=False, encoding="utf-8-sig")
    print(f"[Stage 2A IAA] Saved Table 2 IAA metrics to {output_table}")
    if len(res_df) > 0:
        print(res_df.to_string(index=False))
    return res_df


def resolve_gold_standard(
    rounds_dir: Path = ROUNDS_DIR,
    num_rounds: int = NUM_ROUNDS,
    output_path: Path = GOLD_STANDARD_PATH,
    consensus_overrides: Optional[Path] = None,
) -> pd.DataFrame:
    """Resolve final Gold-Standard labels via Majority Vote + consensus overrides."""
    override_map: Dict[str, str] = {}
    if consensus_overrides is not None and consensus_overrides.exists():
        ov_df = _read_csv_safe(consensus_overrides)
        for _, row in ov_df.iterrows():
            lbl = _normalize_label(row.get("final_label"))
            if lbl is not None:
                override_map[str(row["comment_id"])] = lbl

    all_rounds: List[pd.DataFrame] = []
    for r in range(1, num_rounds + 1):
        try:
            df = load_round_annotations(rounds_dir, r)
            df["round"] = r
            all_rounds.append(df)
        except FileNotFoundError:
            continue

    if not all_rounds:
        raise FileNotFoundError(f"No annotated round files found in {rounds_dir}")

    combined = pd.concat(all_rounds, ignore_index=True)
    resolved_labels: List[Optional[str]] = []
    resolution_types: List[str] = []
    needs_consensus_rows: List[Dict] = []

    for _, row in combined.iterrows():
        cid = str(row["comment_id"])
        if cid in override_map:
            resolved_labels.append(override_map[cid])
            resolution_types.append("consensus_override")
            continue

        votes = [v for v in (row["A1_label"], row["A2_label"], row["A3_label"]) if v is not None]
        if len(votes) < 3:
            resolved_labels.append(None)
            resolution_types.append("incomplete")
            continue

        counts = Counter(votes)
        top_label, top_count = counts.most_common(1)[0]
        if top_count == 3:
            resolved_labels.append(top_label)
            resolution_types.append("unanimous")
        elif top_count == 2:
            resolved_labels.append(top_label)
            resolution_types.append("majority_vote")
        else:
            # 1-1-1 tie requires collective consensus discussion
            resolved_labels.append(None)
            resolution_types.append("tie_needs_consensus")
            needs_consensus_rows.append(
                {
                    "comment_id": cid,
                    "round": row["round"],
                    "text": row["text"],
                    "A1_label": row["A1_label"],
                    "A2_label": row["A2_label"],
                    "A3_label": row["A3_label"],
                    "final_label": "",
                }
            )

    combined["label"] = resolved_labels
    combined["resolution_type"] = resolution_types

    if needs_consensus_rows:
        queue_path = rounds_dir / "consensus_queue.csv"
        pd.DataFrame(needs_consensus_rows).to_csv(queue_path, index=False, encoding="utf-8-sig")
        print(
            f"[ACTION REQUIRED] {len(needs_consensus_rows)} tied (1-1-1) cases exported to {queue_path}. "
            f"Fill 'final_label' and re-run with `--consensus_overrides {queue_path}`."
        )

    gold_df = combined.dropna(subset=["label"]).copy()
    gold_df = gold_df[["comment_id", "text", "label", "round", "resolution_type"]].reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gold_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[Stage 2A Resolve] Saved {len(gold_df)} Gold-Standard comments to {output_path}")
    return gold_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2A: Stratified sampling, IAA metrics, and resolution.")
    parser.add_argument("--mode", choices=["sample", "iaa", "resolve"], required=True)
    parser.add_argument("--clean_path", type=Path, default=CLEAN_COMMENTS_PATH)
    parser.add_argument("--rounds_dir", type=Path, default=ROUNDS_DIR)
    parser.add_argument("--sample_size", type=int, default=GOLD_SAMPLE_SIZE)
    parser.add_argument("--num_rounds", type=int, default=NUM_ROUNDS)
    parser.add_argument("--gold_output", type=Path, default=GOLD_STANDARD_PATH)
    parser.add_argument("--consensus_overrides", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "sample":
        create_stratified_rounds(
            clean_path=args.clean_path,
            rounds_dir=args.rounds_dir,
            sample_size=args.sample_size,
            num_rounds=args.num_rounds,
        )
    elif args.mode == "iaa":
        compute_iaa_across_rounds(
            rounds_dir=args.rounds_dir,
            num_rounds=args.num_rounds,
        )
    elif args.mode == "resolve":
        resolve_gold_standard(
            rounds_dir=args.rounds_dir,
            num_rounds=args.num_rounds,
            output_path=args.gold_output,
            consensus_overrides=args.consensus_overrides,
        )
