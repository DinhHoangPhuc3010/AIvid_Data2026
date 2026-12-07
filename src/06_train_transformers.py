"""Stage 4 (Part B): Fine-tune & Evaluate Vietnamese + Multilingual Transformer Encoders on Colab T4.

Models supported (configured in src/config.py):
- visobert (uitnlp/visobert)
- phobert-v2 (vinai/phobert-base-v2 — automatic Vietnamese word segmentation + max_len <= 256)
- mdeberta-v3 (microsoft/mdeberta-v3-base — fp32 safe on T4, use_fast=False)
- xlm-roberta (xlm-roberta-base)
- mbert (bert-base-multilingual-cased)
- mdistilbert (distilbert-base-multilingual-cased)

Uses VerbaGuard hyperparameters: 3 epochs, train_bs=16, eval_bs=32, lr=2e-5, wd=0.01,
warmup_ratio=0.1, AdamW, early stopping, best checkpoint by Validation Macro-F1.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.config import (
    CHECKPOINTS_DIR,
    FOLDS_PATH,
    GOLD_STANDARD_PATH,
    ID2LABEL,
    LABELS,
    LLM_ANNOTATED_PATH,
    PREDICTIONS_DIR,
    RANDOM_SEED,
    TRANSFORMER_HYPERPARAMS,
    TRANSFORMER_MODELS,
)
from src.utils import (
    compute_classification_metrics,
    compute_length_binned_macro_f1,
    encode_labels,
    get_torch_precision_flags,
    save_json,
    set_seed,
    word_segment_vietnamese,
)


class HFTextDataset(Dataset):
    def __init__(self, encodings: Dict[str, List[List[int]]], labels: Optional[np.ndarray] = None) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Dict[str, Any] = {k: list(v[idx]) for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def _build_training_args(
    output_dir: Path,
    epochs: int,
    train_bs: int,
    eval_bs: int,
    lr: float,
    wd: float,
    warmup_ratio: float,
    fp16: bool,
    bf16: bool,
    seed: int,
) -> TrainingArguments:
    """Create TrainingArguments compatible across transformers v4.x/v5.x on Colab."""
    sig = inspect.signature(TrainingArguments.__init__).parameters
    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": train_bs,
        "per_device_eval_batch_size": eval_bs,
        "learning_rate": lr,
        "weight_decay": wd,
        "warmup_ratio": warmup_ratio,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "save_total_limit": 1,
        "logging_strategy": "epoch",
        "report_to": "none",
        "seed": seed,
        "fp16": fp16,
        "bf16": bf16,
        "dataloader_num_workers": 2 if torch.cuda.is_available() else 0,
    }
    if "eval_strategy" in sig:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
    if "optim" in sig:
        kwargs["optim"] = "adamw_torch"
    return TrainingArguments(**kwargs)


def _compute_hf_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    probs = softmax(logits, axis=-1)
    m = compute_classification_metrics(labels, preds, probs)
    return {
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "macro_precision": m["macro_precision"],
        "macro_recall": m["macro_recall"],
    }


def _measure_single_latency_hf(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    texts: List[str],
    device: torch.device,
    max_length: int,
    n_samples: int = 200,
) -> Tuple[float, float]:
    sample_texts = texts[: min(n_samples, len(texts))]
    model.eval()
    latencies: List[float] = []
    with torch.no_grad():
        for txt in sample_texts[:10]:
            inp = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
            _ = model(**inp)
        if device.type == "cuda":
            torch.cuda.synchronize()

        for txt in sample_texts:
            t0 = time.perf_counter()
            inp = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
            _ = model(**inp)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(latencies)), float(np.std(latencies, ddof=1) if len(latencies) > 1 else 0.0)


def run_transformer(
    model_key: str,
    llm_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    gold_df: Optional[pd.DataFrame],
    epochs: int = TRANSFORMER_HYPERPARAMS["epochs"],
    train_bs: int = TRANSFORMER_HYPERPARAMS["train_batch_size"],
    eval_bs: int = TRANSFORMER_HYPERPARAMS["eval_batch_size"],
    lr: float = TRANSFORMER_HYPERPARAMS["learning_rate"],
    wd: float = TRANSFORMER_HYPERPARAMS["weight_decay"],
    warmup_ratio: float = TRANSFORMER_HYPERPARAMS["warmup_ratio"],
    seed: int = RANDOM_SEED,
    keep_checkpoints: bool = False,
) -> Dict[str, Any]:
    spec = TRANSFORMER_MODELS[model_key]
    hf_name = spec["hf_name"]
    needs_ws = spec["needs_word_seg"]
    max_length = min(int(spec["max_length"]), 256 if "phobert" in model_key else 512)

    fp16_flag, bf16_flag = get_torch_precision_flags()
    if spec.get("force_fp32", False):
        fp16_flag, bf16_flag = False, False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Training Transformer [{model_key}] ({hf_name}) | device={device} fp16={fp16_flag} bf16={bf16_flag} ===")

    tokenizer = AutoTokenizer.from_pretrained(hf_name, use_fast=spec.get("use_fast", True))
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Pre-segment Vietnamese text once if model is PhoBERT
    llm_texts_map: Dict[str, str]
    if needs_ws:
        seg_llm = word_segment_vietnamese(llm_df["text"].astype(str).tolist())
        llm_texts_map = dict(zip(llm_df["comment_id"], seg_llm))
    else:
        llm_texts_map = dict(zip(llm_df["comment_id"], llm_df["text"].astype(str).tolist()))

    gold_enc_ds = None
    if gold_df is not None and len(gold_df) > 0:
        gold_texts = (
            word_segment_vietnamese(gold_df["text"].astype(str).tolist())
            if needs_ws
            else gold_df["text"].astype(str).tolist()
        )
        gold_enc = tokenizer(gold_texts, truncation=True, max_length=max_length)
        gold_enc_ds = HFTextDataset(gold_enc, encode_labels(gold_df["label"]))

    unique_folds = sorted(folds_df["fold"].unique())
    oof_rows: List[pd.DataFrame] = []
    fold_metrics_list: List[Dict[str, Any]] = []
    train_times: List[float] = []
    test_times: List[float] = []
    gold_probs_folds: List[np.ndarray] = []
    gold_pred_times: List[float] = []
    best_fold_dir: Optional[Path] = None
    best_fold_val_f1 = -1.0

    for fold in unique_folds:
        set_seed(seed + fold)
        f_sub = folds_df[folds_df["fold"] == fold]
        train_ids = set(f_sub[f_sub["split"] == "train"]["comment_id"])
        val_ids = set(f_sub[f_sub["split"] == "val"]["comment_id"])
        test_ids = set(f_sub[f_sub["split"] == "test"]["comment_id"])

        tr_df = llm_df[llm_df["comment_id"].isin(train_ids)]
        va_df = llm_df[llm_df["comment_id"].isin(val_ids)]
        te_df = llm_df[llm_df["comment_id"].isin(test_ids)]

        y_tr = encode_labels(tr_df["label"])
        y_va = encode_labels(va_df["label"])
        y_te = encode_labels(te_df["label"])

        tr_enc = tokenizer([llm_texts_map[c] for c in tr_df["comment_id"]], truncation=True, max_length=max_length)
        va_enc = tokenizer([llm_texts_map[c] for c in va_df["comment_id"]], truncation=True, max_length=max_length)
        te_enc = tokenizer([llm_texts_map[c] for c in te_df["comment_id"]], truncation=True, max_length=max_length)

        tr_ds = HFTextDataset(tr_enc, y_tr)
        va_ds = HFTextDataset(va_enc, y_va)
        te_ds = HFTextDataset(te_enc, y_te)

        fold_ckpt_dir = CHECKPOINTS_DIR / model_key / f"fold_{fold}"
        fold_ckpt_dir.mkdir(parents=True, exist_ok=True)

        model = AutoModelForSequenceClassification.from_pretrained(
            hf_name,
            num_labels=len(LABELS),
            id2label=ID2LABEL,
            label2id={v: k for k, v in ID2LABEL.items()},
        )

        t_args = _build_training_args(
            output_dir=fold_ckpt_dir,
            epochs=epochs,
            train_bs=train_bs,
            eval_bs=eval_bs,
            lr=lr,
            wd=wd,
            warmup_ratio=warmup_ratio,
            fp16=fp16_flag,
            bf16=bf16_flag,
            seed=seed + fold,
        )

        trainer = Trainer(
            model=model,
            args=t_args,
            train_dataset=tr_ds,
            eval_dataset=va_ds,
            data_collator=collator,
            compute_metrics=_compute_hf_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        t0 = time.perf_counter()
        trainer.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_times.append(time.perf_counter() - t0)

        val_res = trainer.evaluate(va_ds)
        val_f1 = float(val_res.get("eval_macro_f1", 0.0))

        t_inf0 = time.perf_counter()
        te_out = trainer.predict(te_ds)
        if device.type == "cuda":
            torch.cuda.synchronize()
        test_times.append(time.perf_counter() - t_inf0)

        te_probs = softmax(te_out.predictions, axis=-1)
        te_preds = np.argmax(te_probs, axis=-1)
        fold_m = compute_classification_metrics(y_te, te_preds, te_probs)
        fold_m["fold"] = int(fold)
        fold_metrics_list.append(fold_m)

        fold_oof = te_df[["comment_id", "text", "label"]].copy()
        fold_oof["fold"] = fold
        fold_oof["y_true"] = y_te
        fold_oof["y_pred"] = te_preds
        fold_oof["pred_label"] = [ID2LABEL[int(p)] for p in te_preds]
        fold_oof["prob_pos"] = te_probs[:, 0]
        fold_oof["prob_neu"] = te_probs[:, 1]
        fold_oof["prob_neg"] = te_probs[:, 2]
        oof_rows.append(fold_oof)

        if gold_enc_ds is not None:
            tg0 = time.perf_counter()
            g_out = trainer.predict(gold_enc_ds)
            if device.type == "cuda":
                torch.cuda.synchronize()
            gold_pred_times.append(time.perf_counter() - tg0)
            gold_probs_folds.append(softmax(g_out.predictions, axis=-1))

        # Save best fold checkpoint temporarily for latency check
        best_save_path = fold_ckpt_dir / "best_model"
        if val_f1 > best_fold_val_f1:
            if best_fold_dir is not None and not keep_checkpoints and best_fold_dir.exists():
                shutil.rmtree(best_fold_dir, ignore_errors=True)
            best_fold_val_f1 = val_f1
            trainer.save_model(str(best_save_path))
            tokenizer.save_pretrained(str(best_save_path))
            best_fold_dir = best_save_path

        # Clean trainer subfolder checkpoints immediately to save Colab disk space
        for sub in fold_ckpt_dir.glob("checkpoint-*"):
            shutil.rmtree(sub, ignore_errors=True)

        del trainer, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oof_df = pd.concat(oof_rows, ignore_index=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    oof_df.to_csv(PREDICTIONS_DIR / f"oof_{model_key}.csv", index=False, encoding="utf-8-sig")

    llm_metrics = compute_classification_metrics(
        oof_df["y_true"].to_numpy(),
        oof_df["y_pred"].to_numpy(),
        oof_df[["prob_pos", "prob_neu", "prob_neg"]].to_numpy(),
    )
    llm_len_f1 = compute_length_binned_macro_f1(
        oof_df["text"].tolist(), oof_df["y_true"].tolist(), oof_df["y_pred"].tolist()
    )

    # Single-comment latency using best fold model
    lat_model = AutoModelForSequenceClassification.from_pretrained(str(best_fold_dir)).to(device)
    lat_texts = [llm_texts_map[c] for c in oof_df["comment_id"].tolist()[:200]]
    lat_mean, lat_std = _measure_single_latency_hf(
        lat_model, tokenizer, lat_texts, device, max_length=max_length
    )
    del lat_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not keep_checkpoints:
        shutil.rmtree(CHECKPOINTS_DIR / model_key, ignore_errors=True)

    total_test_time = float(np.sum(test_times))
    result: Dict[str, Any] = {
        "model_key": model_key,
        "model_name": hf_name,
        "family": "Transformer Encoder",
        "fold_metrics": fold_metrics_list,
        "llm_annotated": {
            "metrics": llm_metrics,
            "length_macro_f1": llm_len_f1,
            "avg_train_time_s": round(float(np.mean(train_times)), 4),
            "total_test_pred_time_s": round(total_test_time, 4),
            "ms_per_sample": round((total_test_time * 1000.0) / max(len(oof_df), 1), 4),
            "single_comment_latency_ms": round(lat_mean, 4),
            "latency_std_ms": round(lat_std, 4),
        },
        "gold_standard": None,
    }

    if gold_df is not None and len(gold_df) > 0:
        avg_g_probs = np.mean(gold_probs_folds, axis=0)
        g_preds = np.argmax(avg_g_probs, axis=1)
        y_gold = encode_labels(gold_df["label"])
        g_metrics = compute_classification_metrics(y_gold, g_preds, avg_g_probs)
        g_len_f1 = compute_length_binned_macro_f1(gold_df["text"].tolist(), y_gold.tolist(), g_preds.tolist())

        gold_pred_df = gold_df[["comment_id", "text", "label"]].copy()
        gold_pred_df["y_true"] = y_gold
        gold_pred_df["y_pred"] = g_preds
        gold_pred_df["pred_label"] = [ID2LABEL[int(p)] for p in g_preds]
        gold_pred_df.to_csv(PREDICTIONS_DIR / f"gold_{model_key}.csv", index=False, encoding="utf-8-sig")

        avg_g_time = float(np.mean(gold_pred_times))
        result["gold_standard"] = {
            "metrics": g_metrics,
            "length_macro_f1": g_len_f1,
            "load_time_s": 0.0,
            "inference_time_s": round(avg_g_time, 4),
            "ms_per_sample": round((avg_g_time * 1000.0) / max(len(gold_df), 1), 4),
            "single_comment_latency_ms": round(lat_mean, 4),
            "latency_std_ms": round(lat_std, 4),
        }

    save_json(result, PREDICTIONS_DIR / f"summary_{model_key}.json")
    print(
        f"[{model_key}] LLM Macro-F1={llm_metrics['macro_f1']:.4f} | "
        f"Gold Macro-F1={(result['gold_standard']['metrics']['macro_f1'] if result['gold_standard'] else 0):.4f}"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4B: Train & evaluate Transformer encoders on Colab T4.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["visobert"],
        choices=["all"] + list(TRANSFORMER_MODELS.keys()),
    )
    parser.add_argument("--llm_path", type=Path, default=LLM_ANNOTATED_PATH)
    parser.add_argument("--folds_path", type=Path, default=FOLDS_PATH)
    parser.add_argument("--gold_path", type=Path, default=GOLD_STANDARD_PATH)
    parser.add_argument("--epochs", type=int, default=TRANSFORMER_HYPERPARAMS["epochs"])
    parser.add_argument("--train_bs", type=int, default=TRANSFORMER_HYPERPARAMS["train_batch_size"])
    parser.add_argument("--eval_bs", type=int, default=TRANSFORMER_HYPERPARAMS["eval_batch_size"])
    parser.add_argument("--lr", type=float, default=TRANSFORMER_HYPERPARAMS["learning_rate"])
    parser.add_argument("--keep_checkpoints", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_seed(RANDOM_SEED)
    llm_df = pd.read_csv(args.llm_path, dtype={"comment_id": str}, encoding="utf-8-sig")
    folds_df = pd.read_csv(args.folds_path, dtype={"comment_id": str}, encoding="utf-8-sig")
    gold_df = (
        pd.read_csv(args.gold_path, dtype={"comment_id": str}, encoding="utf-8-sig")
        if args.gold_path.exists()
        else None
    )

    targets = list(TRANSFORMER_MODELS.keys()) if "all" in args.models else args.models
    for key in targets:
        run_transformer(
            model_key=key,
            llm_df=llm_df,
            folds_df=folds_df,
            gold_df=gold_df,
            epochs=args.epochs,
            train_bs=args.train_bs,
            eval_bs=args.eval_bs,
            lr=args.lr,
            keep_checkpoints=args.keep_checkpoints,
        )
