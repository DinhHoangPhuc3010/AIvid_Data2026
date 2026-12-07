"""Stage 4 (Part A): Traditional ML (TF-IDF) & PyTorch Deep Learning (BiLSTM, TextCNN, CNN-BiLSTM).

Evaluates across Stratified 5-Fold CV on LLM-Annotated Dataset (72/8/20) and on the
Gold-Standard Annotation Set (N=2,000), recording classification metrics, length-binned
Macro-F1, training/inference time, and single-comment latency.
"""

from __future__ import annotations

import argparse
import gc
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from src.config import (
    FOLDS_PATH,
    GOLD_STANDARD_PATH,
    ID2LABEL,
    LABELS,
    LLM_ANNOTATED_PATH,
    PREDICTIONS_DIR,
    RANDOM_SEED,
)
from src.utils import (
    compute_classification_metrics,
    compute_length_binned_macro_f1,
    encode_labels,
    save_json,
    set_seed,
    tokenize_social_text,
)

TFIDF_TOKEN_PATTERN = (
    r"(?u)\[[A-Z_]+\]|[:;=xX][-~]?[)D(pP]+|\b\w+\b|"
    r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]"
)


# ---------------------------------------------------------------------------
# PyTorch Deep Learning Models (BiLSTM, TextCNN, CNN-BiLSTM)
# ---------------------------------------------------------------------------
def _import_torch():
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    return torch, nn, DataLoader, Dataset


class Vocab:
    """Simple emoji-aware token vocabulary built strictly on training fold text."""

    PAD_IDX = 0
    UNK_IDX = 1

    def __init__(self, texts: List[str], min_freq: int = 2, max_size: int = 30000) -> None:
        counter: Counter = Counter()
        for t in texts:
            counter.update(tok.lower() for tok in tokenize_social_text(str(t)))
        self.itos = ["<PAD>", "<UNK>"]
        for tok, freq in counter.most_common(max_size):
            if freq >= min_freq:
                self.itos.append(tok)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    def encode(self, text: str, max_len: int = 128) -> List[int]:
        ids = [self.stoi.get(tok.lower(), self.UNK_IDX) for tok in tokenize_social_text(str(text))[:max_len]]
        if not ids:
            ids = [self.UNK_IDX]
        return ids


def _build_dl_classes():
    torch, nn, _, Dataset = _import_torch()

    class SequenceDataset(Dataset):
        def __init__(self, encoded_seqs: List[List[int]], labels: np.ndarray, max_len: int = 128) -> None:
            self.seqs = encoded_seqs
            self.labels = labels
            self.max_len = max_len

        def __len__(self) -> int:
            return len(self.seqs)

        def __getitem__(self, idx: int) -> Tuple[Any, Any]:
            seq = self.seqs[idx][: self.max_len]
            padded = seq + [Vocab.PAD_IDX] * (self.max_len - len(seq))
            return torch.tensor(padded, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)

    class BiLSTMClassifier(nn.Module):
        def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128, num_classes: int = 3) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=Vocab.PAD_IDX)
            self.dropout = nn.Dropout(0.3)
            self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
            self.fc = nn.Linear(hidden_dim * 2, num_classes)

        def forward(self, x: Any) -> Any:
            e = self.dropout(self.emb(x))
            out, _ = self.lstm(e)
            mask = (x != Vocab.PAD_IDX).unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return self.fc(self.dropout(pooled))

    class TextCNNClassifier(nn.Module):
        def __init__(
            self,
            vocab_size: int,
            embed_dim: int = 128,
            num_filters: int = 100,
            kernel_sizes: Tuple[int, ...] = (2, 3, 4),
            num_classes: int = 3,
        ) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=Vocab.PAD_IDX)
            self.convs = nn.ModuleList(
                [nn.Conv1d(embed_dim, num_filters, kernel_size=k, padding=k // 2) for k in kernel_sizes]
            )
            self.dropout = nn.Dropout(0.3)
            self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

        def forward(self, x: Any) -> Any:
            e = self.emb(x).transpose(1, 2)
            pooled = [torch.relu(conv(e)).max(dim=2).values for conv in self.convs]
            cat = torch.cat(pooled, dim=1)
            return self.fc(self.dropout(cat))

    class CNNBiLSTMClassifier(nn.Module):
        def __init__(
            self,
            vocab_size: int,
            embed_dim: int = 128,
            num_filters: int = 128,
            hidden_dim: int = 128,
            num_classes: int = 3,
        ) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=Vocab.PAD_IDX)
            self.conv = nn.Conv1d(embed_dim, num_filters, kernel_size=3, padding=1)
            self.dropout = nn.Dropout(0.3)
            self.lstm = nn.LSTM(num_filters, hidden_dim, batch_first=True, bidirectional=True)
            self.fc = nn.Linear(hidden_dim * 2, num_classes)

        def forward(self, x: Any) -> Any:
            e = self.dropout(self.emb(x)).transpose(1, 2)
            c = torch.relu(self.conv(e)).transpose(1, 2)
            out, _ = self.lstm(c)
            mask = (x != Vocab.PAD_IDX).unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return self.fc(self.dropout(pooled))

    return SequenceDataset, BiLSTMClassifier, TextCNNClassifier, CNNBiLSTMClassifier


def _build_dl_model(arch: str, vocab_size: int) -> Any:
    _, BiLSTMClassifier, TextCNNClassifier, CNNBiLSTMClassifier = _build_dl_classes()
    if arch == "bilstm":
        return BiLSTMClassifier(vocab_size=vocab_size, num_classes=len(LABELS))
    if arch == "textcnn":
        return TextCNNClassifier(vocab_size=vocab_size, num_classes=len(LABELS))
    if arch == "cnn-bilstm":
        return CNNBiLSTMClassifier(vocab_size=vocab_size, num_classes=len(LABELS))
    raise ValueError(f"Unknown DL architecture: {arch}")


def _predict_dl(
    model: Any,
    loader: Any,
    device: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    torch, _, _, _ = _import_torch()
    model.eval()
    probs_list: List[np.ndarray] = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_list.append(probs)
    all_probs = np.vstack(probs_list)
    preds = np.argmax(all_probs, axis=-1)
    return preds, all_probs


def _measure_single_latency_dl(
    model: Any,
    vocab: Vocab,
    texts: List[str],
    device: Any,
    max_len: int = 128,
    n_samples: int = 200,
) -> Tuple[float, float]:
    torch, _, _, _ = _import_torch()
    sample_texts = texts[: min(n_samples, len(texts))]
    model.eval()
    latencies_ms: List[float] = []
    with torch.no_grad():
        # Warmup
        for t in sample_texts[:10]:
            ids = vocab.encode(t, max_len=max_len)
            padded = ids + [Vocab.PAD_IDX] * (max_len - len(ids))
            xt = torch.tensor([padded], dtype=torch.long, device=device)
            _ = model(xt)
        if device.type == "cuda":
            torch.cuda.synchronize()

        for t in sample_texts:
            t0 = time.perf_counter()
            ids = vocab.encode(t, max_len=max_len)
            padded = ids + [Vocab.PAD_IDX] * (max_len - len(ids))
            xt = torch.tensor([padded], dtype=torch.long, device=device)
            _ = model(xt)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(latencies_ms)), float(np.std(latencies_ms, ddof=1) if len(latencies_ms) > 1 else 0.0)


# ---------------------------------------------------------------------------
# Traditional ML Runner
# ---------------------------------------------------------------------------
def _make_ml_clf(name: str, seed: int) -> Any:
    if name == "cnb":
        return ComplementNB()
    if name == "lr":
        return LogisticRegression(max_iter=1000, random_state=seed)
    if name == "svm":
        return LinearSVC(random_state=seed)
    raise ValueError(f"Unknown ML model: {name}")


def _ml_predict_with_probs(clf: Any, x_mat: Any, num_classes: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    preds = clf.predict(x_mat)
    if hasattr(clf, "predict_proba"):
        raw_probs = clf.predict_proba(x_mat)
    else:
        scores = clf.decision_function(x_mat)
        if scores.ndim == 1:
            scores = np.vstack([-scores, scores]).T
        raw_probs = softmax(scores, axis=1)

    if raw_probs.shape[1] == num_classes and list(clf.classes_) == list(range(num_classes)):
        return preds, raw_probs

    aligned = np.zeros((raw_probs.shape[0], num_classes), dtype=float)
    for col_idx, cls_id in enumerate(clf.classes_):
        aligned[:, int(cls_id)] = raw_probs[:, col_idx]
    return preds, aligned


def run_traditional_ml(
    model_key: str,
    llm_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    gold_df: Optional[pd.DataFrame],
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    display_names = {
        "cnb": "Complement Naive Bayes",
        "lr": "Logistic Regression",
        "svm": "Linear SVM",
    }
    display_name = display_names[model_key]
    unique_folds = sorted(folds_df["fold"].unique())

    oof_rows: List[pd.DataFrame] = []
    train_times: List[float] = []
    test_times: List[float] = []
    gold_probs_folds: List[np.ndarray] = []
    gold_pred_times: List[float] = []
    best_model_bundle = None
    best_val_f1 = -1.0

    for fold in unique_folds:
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

        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=30000,
            token_pattern=TFIDF_TOKEN_PATTERN,
            lowercase=True,
        )
        clf = _make_ml_clf(model_key, seed)

        t0 = time.perf_counter()
        x_tr = vec.fit_transform(tr_df["text"].astype(str))
        clf.fit(x_tr, y_tr)
        train_times.append(time.perf_counter() - t0)

        x_va = vec.transform(va_df["text"].astype(str))
        va_preds, va_probs = _ml_predict_with_probs(clf, x_va)
        val_f1 = compute_classification_metrics(y_va, va_preds, va_probs)["macro_f1"]

        t_inf0 = time.perf_counter()
        x_te = vec.transform(te_df["text"].astype(str))
        te_preds, te_probs = _ml_predict_with_probs(clf, x_te)
        test_times.append(time.perf_counter() - t_inf0)

        fold_oof = te_df[["comment_id", "text", "label"]].copy()
        fold_oof["fold"] = fold
        fold_oof["y_true"] = y_te
        fold_oof["y_pred"] = te_preds
        fold_oof["pred_label"] = [ID2LABEL[int(p)] for p in te_preds]
        fold_oof["prob_pos"] = te_probs[:, 0]
        fold_oof["prob_neu"] = te_probs[:, 1]
        fold_oof["prob_neg"] = te_probs[:, 2]
        oof_rows.append(fold_oof)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_bundle = (vec, clf)

        if gold_df is not None and len(gold_df) > 0:
            tg0 = time.perf_counter()
            x_gold = vec.transform(gold_df["text"].astype(str))
            _, g_probs = _ml_predict_with_probs(clf, x_gold)
            gold_pred_times.append(time.perf_counter() - tg0)
            gold_probs_folds.append(g_probs)

    oof_df = pd.concat(oof_rows, ignore_index=True)
    oof_path = PREDICTIONS_DIR / f"oof_{model_key}.csv"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_csv(oof_path, index=False, encoding="utf-8-sig")

    llm_metrics = compute_classification_metrics(
        oof_df["y_true"].to_numpy(),
        oof_df["y_pred"].to_numpy(),
        oof_df[["prob_pos", "prob_neu", "prob_neg"]].to_numpy(),
    )
    llm_len_f1 = compute_length_binned_macro_f1(
        oof_df["text"].tolist(), oof_df["y_true"].tolist(), oof_df["y_pred"].tolist()
    )

    # Single-comment latency on best model
    vec_best, clf_best = best_model_bundle
    sample_texts = oof_df["text"].astype(str).tolist()[:200]
    latencies: List[float] = []
    for txt in sample_texts:
        t0 = time.perf_counter()
        _ = _ml_predict_with_probs(clf_best, vec_best.transform([txt]))
        latencies.append((time.perf_counter() - t0) * 1000.0)

    total_test_n = len(oof_df)
    avg_test_time = float(np.sum(test_times))
    result: Dict[str, Any] = {
        "model_key": model_key,
        "model_name": display_name,
        "family": "Traditional ML",
        "llm_annotated": {
            "metrics": llm_metrics,
            "length_macro_f1": llm_len_f1,
            "avg_train_time_s": round(float(np.mean(train_times)), 4),
            "total_test_pred_time_s": round(avg_test_time, 4),
            "ms_per_sample": round((avg_test_time * 1000.0) / max(total_test_n, 1), 4),
            "single_comment_latency_ms": round(float(np.mean(latencies)), 4),
            "latency_std_ms": round(float(np.std(latencies, ddof=1)) if len(latencies) > 1 else 0.0, 4),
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
            "single_comment_latency_ms": round(float(np.mean(latencies)), 4),
            "latency_std_ms": round(float(np.std(latencies, ddof=1)) if len(latencies) > 1 else 0.0, 4),
        }

    save_json(result, PREDICTIONS_DIR / f"summary_{model_key}.json")
    print(
        f"[{display_name}] LLM Macro-F1={llm_metrics['macro_f1']:.4f} | "
        f"Gold Macro-F1={(result['gold_standard']['metrics']['macro_f1'] if result['gold_standard'] else 0):.4f}"
    )
    return result


# ---------------------------------------------------------------------------
# Deep Learning Runner
# ---------------------------------------------------------------------------
def run_deep_learning(
    arch: str,
    llm_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    gold_df: Optional[pd.DataFrame],
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    max_len: int = 128,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    torch, nn, DataLoader, _ = _import_torch()
    SequenceDataset, _, _, _ = _build_dl_classes()
    display_names = {"bilstm": "BiLSTM", "textcnn": "TextCNN", "cnn-bilstm": "CNN-BiLSTM"}
    display_name = display_names[arch]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    unique_folds = sorted(folds_df["fold"].unique())
    oof_rows: List[pd.DataFrame] = []
    train_times: List[float] = []
    test_times: List[float] = []
    gold_probs_folds: List[np.ndarray] = []
    gold_pred_times: List[float] = []
    best_overall_state = None
    best_overall_vocab = None
    best_overall_val_f1 = -1.0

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

        vocab = Vocab(tr_df["text"].astype(str).tolist(), min_freq=1 if len(tr_df) < 500 else 2)
        tr_ds = SequenceDataset([vocab.encode(t, max_len) for t in tr_df["text"]], y_tr, max_len)
        va_ds = SequenceDataset([vocab.encode(t, max_len) for t in va_df["text"]], y_va, max_len)
        te_ds = SequenceDataset([vocab.encode(t, max_len) for t in te_df["text"]], y_te, max_len)

        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False)
        te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False)

        model = _build_dl_model(arch, vocab_size=len(vocab.itos)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()

        best_val_f1 = -1.0
        best_state = None
        patience = 3
        no_improve = 0

        t0 = time.perf_counter()
        for _ in range(epochs):
            model.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

            va_preds, va_probs = _predict_dl(model, va_loader, device)
            val_f1 = compute_classification_metrics(y_va, va_preds, va_probs)["macro_f1"]
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break
        train_times.append(time.perf_counter() - t0)

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        t_inf0 = time.perf_counter()
        te_preds, te_probs = _predict_dl(model, te_loader, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        test_times.append(time.perf_counter() - t_inf0)

        fold_oof = te_df[["comment_id", "text", "label"]].copy()
        fold_oof["fold"] = fold
        fold_oof["y_true"] = y_te
        fold_oof["y_pred"] = te_preds
        fold_oof["pred_label"] = [ID2LABEL[int(p)] for p in te_preds]
        fold_oof["prob_pos"] = te_probs[:, 0]
        fold_oof["prob_neu"] = te_probs[:, 1]
        fold_oof["prob_neg"] = te_probs[:, 2]
        oof_rows.append(fold_oof)

        if best_val_f1 > best_overall_val_f1:
            best_overall_val_f1 = best_val_f1
            best_overall_state = best_state
            best_overall_vocab = vocab

        if gold_df is not None and len(gold_df) > 0:
            y_gold = encode_labels(gold_df["label"])
            g_ds = SequenceDataset([vocab.encode(t, max_len) for t in gold_df["text"]], y_gold, max_len)
            g_loader = DataLoader(g_ds, batch_size=batch_size * 2, shuffle=False)
            tg0 = time.perf_counter()
            _, g_probs = _predict_dl(model, g_loader, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            gold_pred_times.append(time.perf_counter() - tg0)
            gold_probs_folds.append(g_probs)

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oof_df = pd.concat(oof_rows, ignore_index=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    oof_df.to_csv(PREDICTIONS_DIR / f"oof_{arch}.csv", index=False, encoding="utf-8-sig")

    llm_metrics = compute_classification_metrics(
        oof_df["y_true"].to_numpy(),
        oof_df["y_pred"].to_numpy(),
        oof_df[["prob_pos", "prob_neu", "prob_neg"]].to_numpy(),
    )
    llm_len_f1 = compute_length_binned_macro_f1(
        oof_df["text"].tolist(), oof_df["y_true"].tolist(), oof_df["y_pred"].tolist()
    )

    # Single-comment latency on best model
    lat_model = _build_dl_model(arch, vocab_size=len(best_overall_vocab.itos)).to(device)
    lat_model.load_state_dict({k: v.to(device) for k, v in best_overall_state.items()})
    lat_mean, lat_std = _measure_single_latency_dl(
        lat_model, best_overall_vocab, oof_df["text"].astype(str).tolist(), device, max_len=max_len
    )
    del lat_model

    total_test_time = float(np.sum(test_times))
    result: Dict[str, Any] = {
        "model_key": arch,
        "model_name": display_name,
        "family": "Deep Learning",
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
        gold_pred_df.to_csv(PREDICTIONS_DIR / f"gold_{arch}.csv", index=False, encoding="utf-8-sig")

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

    save_json(result, PREDICTIONS_DIR / f"summary_{arch}.json")
    print(
        f"[{display_name}] LLM Macro-F1={llm_metrics['macro_f1']:.4f} | "
        f"Gold Macro-F1={(result['gold_standard']['metrics']['macro_f1'] if result['gold_standard'] else 0):.4f}"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4A: Train & evaluate Traditional ML and Deep Learning models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=["all", "cnb", "lr", "svm", "bilstm", "textcnn", "cnn-bilstm"],
    )
    parser.add_argument("--llm_path", type=Path, default=LLM_ANNOTATED_PATH)
    parser.add_argument("--folds_path", type=Path, default=FOLDS_PATH)
    parser.add_argument("--gold_path", type=Path, default=GOLD_STANDARD_PATH)
    parser.add_argument("--dl_epochs", type=int, default=10)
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

    targets = (
        ["cnb", "lr", "svm", "bilstm", "textcnn", "cnn-bilstm"]
        if "all" in args.models
        else args.models
    )

    for m in targets:
        if m in ("cnb", "lr", "svm"):
            run_traditional_ml(m, llm_df, folds_df, gold_df)
        else:
            run_deep_learning(m, llm_df, folds_df, gold_df, epochs=args.dl_epochs)
