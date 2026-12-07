"""Stage 4 (Part D): Aggregate Benchmark Tables (Tables 5-7, A.1-A.2) & Error Analysis Plots (Fig 3, A.1).

Reads all summary_*.json and oof_*.csv files from results/predictions/ and builds:
- results/tables/table5_main_benchmark.csv
- results/tables/table6_llm_efficiency.csv
- results/tables/table7_gold_efficiency.csv
- results/tables/tableA1_per_class_metrics.csv
- results/tables/tableA2_length_binned_f1.csv
- results/figures/figure3_confusion_matrix.png (abs counts & row-normalized %)
- results/figures/figureA1_5fold_consistency.png (best model across 5 folds)
- results/tables/top_misclassified_examples.csv (for qualitative error analysis)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.config import FIGURES_DIR, LABELS, LENGTH_BINS, PREDICTIONS_DIR, TABLES_DIR


def load_all_summaries(pred_dir: Path) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    for path in sorted(pred_dir.glob("summary_*.json")):
        with open(path, "r", encoding="utf-8") as f:
            summaries.append(json.load(f))
    return summaries


def build_table5(summaries: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for s in summaries:
        llm = s.get("llm_annotated")
        gold = s.get("gold_standard")
        lm = llm["metrics"] if llm else {}
        gm = gold["metrics"] if gold else {}
        rows.append(
            {
                "Model": s["model_name"],
                "Family": s["family"],
                "LLM_Acc": round(lm["accuracy"], 4) if lm else None,
                "LLM_Macro_P": round(lm["macro_precision"], 4) if lm else None,
                "LLM_Macro_R": round(lm["macro_recall"], 4) if lm else None,
                "LLM_Macro_F1": round(lm["macro_f1"], 4) if lm else None,
                "LLM_ROC_AUC": round(lm["macro_roc_auc"], 4) if lm and lm.get("macro_roc_auc") is not None else None,
                "LLM_PR_AUC": round(lm["macro_pr_auc"], 4) if lm and lm.get("macro_pr_auc") is not None else None,
                "Gold_Acc": round(gm["accuracy"], 4) if gm else None,
                "Gold_Macro_P": round(gm["macro_precision"], 4) if gm else None,
                "Gold_Macro_R": round(gm["macro_recall"], 4) if gm else None,
                "Gold_Macro_F1": round(gm["macro_f1"], 4) if gm else None,
            }
        )
    return pd.DataFrame(rows)


def build_table6_llm_efficiency(summaries: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for s in summaries:
        llm = s.get("llm_annotated")
        if not llm:
            continue
        rows.append(
            {
                "Model": s["model_name"],
                "Avg_Train_Time_s": llm["avg_train_time_s"],
                "Test_Pred_Time_s": llm["total_test_pred_time_s"],
                "Inference_ms_per_sample": llm["ms_per_sample"],
                "Single_Comment_Latency_ms": llm["single_comment_latency_ms"],
                "Latency_Std_ms": llm["latency_std_ms"],
            }
        )
    return pd.DataFrame(rows)


def build_table7_gold_efficiency(summaries: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for s in summaries:
        gold = s.get("gold_standard")
        if not gold:
            continue
        rows.append(
            {
                "Model": s["model_name"],
                "Model_Load_Time_s": gold["load_time_s"],
                "Inference_Time_s": gold["inference_time_s"],
                "Inference_ms_per_sample": gold["ms_per_sample"],
                "Single_Comment_Latency_ms": gold["single_comment_latency_ms"],
                "Latency_Std_ms": gold["latency_std_ms"],
            }
        )
    return pd.DataFrame(rows)


def build_table_a1_per_class(summaries: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for split_name, split_key in (("LLM-Annotated Dataset", "llm_annotated"), ("Gold-Standard Annotation Set", "gold_standard")):
        for s in summaries:
            blk = s.get(split_key)
            if not blk:
                continue
            pc = blk["metrics"]["per_class"]
            row: Dict[str, Any] = {"Dataset": split_name, "Model": s["model_name"]}
            for lbl in LABELS:
                row[f"{lbl}_P"] = round(pc[lbl]["precision"], 4)
                row[f"{lbl}_R"] = round(pc[lbl]["recall"], 4)
                row[f"{lbl}_F1"] = round(pc[lbl]["f1"], 4)
            rows.append(row)
    return pd.DataFrame(rows)


def build_table_a2_length(summaries: List[Dict[str, Any]]) -> pd.DataFrame:
    bins = [b[0] for b in LENGTH_BINS] + ["emoji_only"]
    rows: List[Dict[str, Any]] = []
    for s in summaries:
        row: Dict[str, Any] = {"Model": s["model_name"]}
        llm = s.get("llm_annotated")
        gold = s.get("gold_standard")
        for b in bins:
            val_l = llm["length_macro_f1"].get(b) if llm else None
            row[f"LLM_{b}"] = round(val_l, 4) if val_l is not None else None
        for b in bins:
            val_g = gold["length_macro_f1"].get(b) if gold else None
            row[f"Gold_{b}"] = round(val_g, 4) if val_g is not None else None
        rows.append(row)
    return pd.DataFrame(rows)


def plot_figure3_confusion_matrix(oof_path: Path, model_name: str, out_path: Path) -> None:
    df = pd.read_csv(oof_path, encoding="utf-8-sig")
    y_true = df["y_true"].to_numpy()
    y_pred = df["y_pred"].to_numpy()
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        ax=axes[0],
    )
    axes[0].set_title(f"(a) Absolute Counts — {model_name}")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        ax=axes[1],
    )
    axes[1].set_title(f"(b) Row-Normalized — {model_name}")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Export misclassified cases for qualitative error analysis
    errors = df[df["y_true"] != df["y_pred"]].copy()
    errors.to_csv(TABLES_DIR / "top_misclassified_examples.csv", index=False, encoding="utf-8-sig")


def plot_figure_a1_fold_consistency(best_summary: Dict[str, Any], out_path: Path) -> None:
    fold_list = best_summary.get("fold_metrics", [])
    if not fold_list:
        return
    folds = [f"Fold {m['fold']}" for m in fold_list]
    macro_p = [m["macro_precision"] for m in fold_list]
    macro_r = [m["macro_recall"] for m in fold_list]
    macro_f1 = [m["macro_f1"] for m in fold_list]
    roc_auc = [m["macro_roc_auc"] or 0.0 for m in fold_list]
    pr_auc = [m["macro_pr_auc"] or 0.0 for m in fold_list]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(folds, macro_p, marker="o", label="Macro-Precision")
    ax.plot(folds, macro_r, marker="s", label="Macro-Recall")
    ax.plot(folds, macro_f1, marker="^", linewidth=2.2, label="Macro-F1")
    ax.plot(folds, roc_auc, marker="d", linestyle="--", label="Macro ROC-AUC")
    ax.plot(folds, pr_auc, marker="x", linestyle="--", label="Macro PR-AUC")
    ax.set_title(f"5-Fold Cross-Validation Consistency — {best_summary['model_name']}")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_aggregation(pred_dir: Path = PREDICTIONS_DIR, best_model_key: Optional[str] = None) -> None:
    summaries = load_all_summaries(pred_dir)
    if not summaries:
        raise FileNotFoundError(f"No summary_*.json files found in {pred_dir}")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    t5 = build_table5(summaries)
    t6 = build_table6_llm_efficiency(summaries)
    t7 = build_table7_gold_efficiency(summaries)
    ta1 = build_table_a1_per_class(summaries)
    ta2 = build_table_a2_length(summaries)

    t5.to_csv(TABLES_DIR / "table5_main_benchmark.csv", index=False, encoding="utf-8-sig")
    t6.to_csv(TABLES_DIR / "table6_llm_efficiency.csv", index=False, encoding="utf-8-sig")
    t7.to_csv(TABLES_DIR / "table7_gold_efficiency.csv", index=False, encoding="utf-8-sig")
    ta1.to_csv(TABLES_DIR / "tableA1_per_class_metrics.csv", index=False, encoding="utf-8-sig")
    ta2.to_csv(TABLES_DIR / "tableA2_length_binned_f1.csv", index=False, encoding="utf-8-sig")

    # Select best model on LLM-Annotated Macro-F1 unless explicitly specified
    supervised = [s for s in summaries if s.get("llm_annotated") is not None]
    if best_model_key:
        best_s = next((s for s in summaries if s["model_key"] == best_model_key), supervised[0])
    elif supervised:
        best_s = max(supervised, key=lambda s: s["llm_annotated"]["metrics"]["macro_f1"])
    else:
        best_s = None

    if best_s is not None:
        oof_path = pred_dir / f"oof_{best_s['model_key']}.csv"
        if oof_path.exists():
            plot_figure3_confusion_matrix(
                oof_path, best_s["model_name"], FIGURES_DIR / "figure3_confusion_matrix.png"
            )
        plot_figure_a1_fold_consistency(best_s, FIGURES_DIR / "figureA1_5fold_consistency.png")

    print("\n=== Table 5: Main Model Benchmark ===")
    print(t5.to_string(index=False))
    print(f"\nAll tables saved to {TABLES_DIR} and figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 4D: Generate VerbaGuard Tables & Error Analysis Plots.")
    parser.add_argument("--pred_dir", type=Path, default=PREDICTIONS_DIR)
    parser.add_argument("--best_model", type=str, default=None)
    args = parser.parse_args()
    run_aggregation(pred_dir=args.pred_dir, best_model_key=args.best_model)
