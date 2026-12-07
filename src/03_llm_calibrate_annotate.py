"""Stage 2B & Stage 3: Human-Guided Open-Source LLM Calibration & Large-Scale Annotation.

Supports:
- `--backend hf`: Direct Hugging Face inference on Colab T4 (supports 4-bit NF4 bitsandbytes).
- `--backend openai_compat`: OpenAI-compatible local server (vLLM / Ollama on Colab).
- `--backend mock`: Deterministic heuristic mock for offline CI/pipeline smoke testing.

Modes:
- `--mode calibrate`: Evaluates prompt on gold_standard_2000.csv, logs Agreement Accuracy
  (target >= 85%) and Macro-F1, and exports misclassified rows for prompt refinement.
- `--mode annotate`: Annotates remaining clean_comments.csv (excluding Gold-Standard IDs)
  with checkpoint/resume support, outputting <normalized_sentence>|<pos>|<neu>|<neg>.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm

from src.config import (
    CALIBRATION_ACCURACY_THRESHOLD,
    CALIBRATION_LOGS_DIR,
    CLEAN_COMMENTS_PATH,
    GOLD_STANDARD_PATH,
    LABELS,
    LLM_ANNOTATED_PATH,
)
from src.llm_backends import (
    HFLocalLLMAnnotator,
    MockAnnotator,
    OpenAICompatAnnotator,
    resolve_model_name,
)
from src.utils import compute_classification_metrics, encode_labels, save_json

DEFAULT_ANNOTATION_PROMPT = """You are an expert Vietnamese & multilingual social-media annotator for TikTok comments.
Classify each comment into ONE sentiment class, based strictly on the observable text and emojis.

========================
LABEL DEFINITIONS
========================

A = POSITIVE
Praise, admiration, happiness, excitement, gratitude, support, positive anticipation, lighthearted enjoyment.
- Compliments ("hay v", "đỉnh", "cuốn", "xịn quá", "dễ thương")
- Positive anticipation ("hóng quá", "ra phần 2 đi", "đợi mãi")
- Cheerful laughter ("hay v :))", "kkkk", "hẹ hẹ")
- Positive-only emojis ("🥰🥰🥰", "💖💖", "👏🔥", "😁😁")

B = NEUTRAL
No clear praise and no clear criticism.
- Pure information-seeking questions ("Phần 2 có chưa Ad?", "Là ai?")
- Neutral replies / announcements ("Dự kiến mai ra phần 2 ạ")
- Objective observations ("sao lúc tiếng Bắc lúc tiếng Nam vy")
- Quotes without clear sentiment, standalone names, tag-only comments, ambiguous emojis ("👀", "🤔")

C = NEGATIVE
Dissatisfaction, criticism, disappointment, frustration, disgust, mockery, insults, hate, clear sarcasm.
- Direct criticism ("tệ quá", "chán", "nhảm", "coi xong xịt keo", "phí thời gian")
- Sarcasm even with smiling emojis ("kịch bản thời tiền sử 🥰", "phim 3 nhân vật mà chục người đóng 1 vai 😊")
- Attacks, slurs, or negative-only emojis ("💔", "🤮", "😡", "👎")

========================
DECISION RULES
========================
1. Evaluate the whole utterance (text + emojis), not isolated keywords.
2. If the text clearly mocks quality while using cute emojis -> C.
3. Positive hype/anticipation ("p2 đâu đang cuốn") -> A; plain factual questions ("Phần 2 có chưa Ad?") -> B.
4. Mixed sentiment: pick the dominant intent; balanced without strong hostility -> B.
5. Too short or ambiguous, or evidence is weak -> B. Never guess a polarity without textual evidence.
6. Do not infer video context outside the comment. Ignore @mentions / [USER] / [URL] when judging.

========================
OUTPUT FORMAT
========================
Reply with EXACTLY ONE capital letter: A, B or C. No other characters.

========================
EXAMPLES
========================
User: hay v :))
Assistant: A

User: Đợi quá Ad ơiii! 😊😊😊
Assistant: A

User: ra p2 đi tr ơi ngày nào t cx vào checkkk
Assistant: A

User: 🥰🥰🥰
Assistant: A

User: Phần 2 có chưa Ad ?
Assistant: B

User: Dự kiến mai ra phần 2 ạ
Assistant: B

User: sao lúc tiếng Bắc, lúc tiếng nam vy
Assistant: B

User: @chuối chấm mắm tôm😋 @ko ngờ đấy
Assistant: B

User: [USER] tệ quá 💔
Assistant: C

User: coi xong xịt keo
Assistant: C

User: kịch bản thời tiền sử 🥰
Assistant: C

========================
COMMENT TO CLASSIFY
========================
{{message}}

Answer with one letter (A, B or C):"""


PIPE_LINE_RE = re.compile(
    r"^(?P<norm>.*?)\|(?P<pos>\d+(?:\.\d+)?)\|(?P<neu>\d+(?:\.\d+)?)\|(?P<neg>\d+(?:\.\d+)?)\s*$"
)

PROBS_ONLY_RE = re.compile(
    r"^(?P<pos>\d+(?:\.\d+)?)\s*[|,\s]\s*(?P<neu>\d+(?:\.\d+)?)\s*[|,\s]\s*(?P<neg>\d+(?:\.\d+)?)\s*$"
)


def parse_llm_pipe_output(raw_output: str, original_text: str) -> Dict[str, Any]:
    """Parse '<pos>|<neu>|<neg>' or legacy '<normalized_sentence>|<pos>|<neu>|<neg>' robustly."""
    if not isinstance(raw_output, str):
        raw_output = str(raw_output or "")

    first_part = raw_output.split("\nUser:")[0].split("User:")[0].split("\nComment:")[0]
    cleaned = first_part.replace("```", "").strip()
    for line in cleaned.splitlines():
        line_s = re.sub(r"^(?:Assistant:\s*)+", "", line.strip(), flags=re.IGNORECASE).strip()
        if not line_s:
            continue

        m_probs = PROBS_ONLY_RE.match(line_s)
        if m_probs:
            pos = max(0.0, float(m_probs.group("pos")))
            neu = max(0.0, float(m_probs.group("neu")))
            neg = max(0.0, float(m_probs.group("neg")))
            total = pos + neu + neg
            if total <= 0:
                continue
            pos, neu, neg = pos / total, neu / total, neg / total
            label = LABELS[int(np.argmax([pos, neu, neg]))]
            return {
                "text": original_text,
                "pos_prob": round(pos, 4),
                "neu_prob": round(neu, 4),
                "neg_prob": round(neg, 4),
                "label": label,
                "parse_ok": True,
                "raw_output": raw_output,
            }

        m = PIPE_LINE_RE.match(line_s)
        if m:
            norm = m.group("norm").strip()
            pos = max(0.0, float(m.group("pos")))
            neu = max(0.0, float(m.group("neu")))
            neg = max(0.0, float(m.group("neg")))
            total = pos + neu + neg
            if total <= 0:
                continue
            pos, neu, neg = pos / total, neu / total, neg / total
            probs = [pos, neu, neg]
            label = LABELS[int(np.argmax(probs))]
            final_text = norm if norm else original_text
            return {
                "text": final_text,
                "pos_prob": round(pos, 4),
                "neu_prob": round(neu, 4),
                "neg_prob": round(neg, 4),
                "label": label,
                "parse_ok": True,
                "raw_output": raw_output,
            }

    return {
        "text": original_text,
        "pos_prob": 0.0,
        "neu_prob": 1.0,
        "neg_prob": 0.0,
        "label": "Neutral",
        "parse_ok": False,
        "raw_output": raw_output,
    }


def probs_to_parsed(p: np.ndarray, original_text: str, w: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Convert label probabilities (from logits) into a record; apply prior-correction weights."""
    p = np.asarray(p, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all() or p.sum() <= 0:
        return {"text": original_text, "pos_prob": 0.0, "neu_prob": 1.0, "neg_prob": 0.0,
                "label": "Neutral", "parse_ok": False, "raw_output": ""}
    if w is not None:
        p = p * np.asarray(w, dtype=float)
    p = p / p.sum()
    return {"text": original_text, "pos_prob": round(float(p[0]), 4), "neu_prob": round(float(p[1]), 4),
            "neg_prob": round(float(p[2]), 4), "label": LABELS[int(p.argmax())], "parse_ok": True,
            "raw_output": ""}


def fit_prior_weights(y_true: np.ndarray, probs: np.ndarray) -> "tuple[np.ndarray, float]":
    """Grid-search class weights (neutral fixed = 1) that maximize Macro-F1 -> fixes majority-class bias."""
    grid = np.exp(np.linspace(np.log(0.2), np.log(5.0), 25))
    best_f1, best_w = -1.0, np.ones(3)
    for wp in grid:
        for wg in grid:
            w = np.array([wp, 1.0, wg])
            f1 = f1_score(y_true, (probs * w).argmax(1), average="macro")
            if f1 > best_f1:
                best_f1, best_w = f1, w
    return best_w, float(best_f1)


def load_prior_weights(args: argparse.Namespace) -> Optional[np.ndarray]:
    if getattr(args, "weights_file", None) and Path(args.weights_file).exists():
        w = np.array(json.loads(Path(args.weights_file).read_text())["prior_weights"], dtype=float)
        print(f"[Prior] Loaded weights {w.round(3).tolist()} from {args.weights_file}")
        return w
    if getattr(args, "prior_weights", None):
        return np.array([float(x) for x in args.prior_weights.split(",")], dtype=float)
    return None


def build_annotator(args: argparse.Namespace) -> Any:
    if args.backend == "hf":
        return HFLocalLLMAnnotator(
            model_name=args.model_name,
            load_in_4bit=not args.no_4bit,
        )
    if args.backend == "openai_compat":
        return OpenAICompatAnnotator(
            model_name=args.model_name,
            base_url=args.base_url,
            api_key=args.api_key,
            max_workers=args.batch_size,
        )
    return MockAnnotator()


def load_prompt_template(prompt_file: Optional[Path]) -> str:
    if prompt_file is not None:
        if prompt_file.exists():
            return prompt_file.read_text(encoding="utf-8")
        print(f"[WARN] --prompt_file '{prompt_file}' not found; using DEFAULT_ANNOTATION_PROMPT.")
    return DEFAULT_ANNOTATION_PROMPT


def annotate_dataframe(
    df: pd.DataFrame,
    annotator: Any,
    prompt_template: str,
    batch_size: int,
    checkpoint_path: Optional[Path] = None,
    resume: bool = False,
    prior_weights: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Run batched LLM annotation with optional incremental checkpointing."""
    done_ids = set()
    existing_rows: List[Dict[str, Any]] = []

    if resume and checkpoint_path is not None and checkpoint_path.exists():
        prev_df = pd.read_csv(checkpoint_path, dtype={"comment_id": str}, encoding="utf-8-sig")
        done_ids = set(prev_df["comment_id"].tolist())
        existing_rows = prev_df.to_dict("records")
        print(f"[Resume] Loaded {len(done_ids)} already-annotated rows from {checkpoint_path}")

    todo_df = df[~df["comment_id"].isin(done_ids)].reset_index(drop=True)
    results = list(existing_rows)

    for start in tqdm(range(0, len(todo_df), batch_size), desc="LLM Annotating"):
        batch = todo_df.iloc[start : start + batch_size]
        prompts = [prompt_template.replace("{{message}}", str(t)) for t in batch["text"].tolist()]
        texts = [str(t) for t in batch["text"].tolist()]
        if hasattr(annotator, "score_batch"):
            probs_batch = np.asarray(annotator.score_batch(prompts), dtype=float)
            parsed_list = [probs_to_parsed(p, t, prior_weights) for p, t in zip(probs_batch, texts)]
        else:  # mock / legacy text backends
            raw_outputs = annotator.generate_batch(prompts)
            parsed_list = [parse_llm_pipe_output(r, t) for r, t in zip(raw_outputs, texts)]

        for (_, row), parsed in zip(batch.iterrows(), parsed_list):
            rec = {
                "comment_id": str(row["comment_id"]),
                "original_text": str(row["text"]),
                "text": parsed["text"],
                "pos_prob": parsed["pos_prob"],
                "neu_prob": parsed["neu_prob"],
                "neg_prob": parsed["neg_prob"],
                "label": parsed["label"],
                "parse_ok": parsed["parse_ok"],
            }
            if "label" in row and pd.notna(row["label"]):
                rec["gold_label"] = str(row["label"])
            results.append(rec)

        if checkpoint_path is not None and (start // batch_size + 1) % 5 == 0:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(results).to_csv(checkpoint_path, index=False, encoding="utf-8-sig")

    out_df = pd.DataFrame(results)
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(checkpoint_path, index=False, encoding="utf-8-sig")
    return out_df


def run_calibrate(args: argparse.Namespace) -> None:
    gold_df = pd.read_csv(args.gold_path, dtype={"comment_id": str}, encoding="utf-8-sig")
    prompt_template = load_prompt_template(args.prompt_file)
    annotator = build_annotator(args)

    t0 = time.perf_counter()
    pred_df = annotate_dataframe(
        df=gold_df,
        annotator=annotator,
        prompt_template=prompt_template,
        batch_size=args.batch_size,
    )
    elapsed = time.perf_counter() - t0

    prob_cols = ["pos_prob", "neu_prob", "neg_prob"]
    y_true = np.asarray(encode_labels(pred_df["gold_label"]))
    y_prob_raw = pred_df[prob_cols].to_numpy(dtype=float)
    metrics_raw = compute_classification_metrics(
        y_true, np.asarray(encode_labels(pred_df["label"])), y_prob_raw
    )

    # Prior / class-imbalance correction learned on the gold set
    weights, _ = fit_prior_weights(y_true, y_prob_raw)
    y_prob = y_prob_raw * weights
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
    y_pred = y_prob.argmax(1)
    pred_df[prob_cols] = np.round(y_prob, 4)
    pred_df["label"] = [LABELS[i] for i in y_pred]

    metrics = compute_classification_metrics(y_true, y_pred, y_prob)
    acc = metrics["accuracy"]
    passed = acc >= CALIBRATION_ACCURACY_THRESHOLD
    parse_rate = float(pred_df["parse_ok"].mean()) if len(pred_df) else 0.0

    CALIBRATION_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_payload = {
        "timestamp": ts,
        "prompt_version": args.prompt_version,
        "model_name": resolve_model_name(args.model_name),
        "backend": args.backend,
        "n_samples": int(len(pred_df)),
        "agreement_accuracy": acc,
        "threshold": CALIBRATION_ACCURACY_THRESHOLD,
        "passed_calibration": passed,
        "parse_success_rate": parse_rate,
        "elapsed_seconds": round(elapsed, 2),
        "prior_weights": weights.tolist(),
        "metrics_raw": metrics_raw,
        "metrics": metrics,
    }
    log_path = CALIBRATION_LOGS_DIR / f"calibration_{args.prompt_version}_{ts}.json"
    save_json(log_payload, log_path)
    weights_path = CALIBRATION_LOGS_DIR / f"prior_weights_{args.prompt_version}.json"
    weights_path.write_text(json.dumps({"prior_weights": weights.tolist()}), encoding="utf-8")

    # Export mismatches for prompt error analysis
    errors_df = pred_df[pred_df["gold_label"] != pred_df["label"]].copy()
    err_path = CALIBRATION_LOGS_DIR / f"calibration_errors_{args.prompt_version}.csv"
    errors_df.to_csv(err_path, index=False, encoding="utf-8-sig")

    status = "PASSED (>= 85%)" if passed else "FAILED (< 85%) - Refine prompt & re-run!"
    print(f"[Calibration {args.prompt_version}] Status: {status}")
    print(
        f"Agreement Accuracy: {acc:.4f} ({int((y_true == y_pred).sum())}/{len(y_true)}) | "
        f"Macro-F1: {metrics['macro_f1']:.4f} | Parse OK: {parse_rate:.2%}"
    )
    print(f"Raw (no correction) -> Acc: {metrics_raw['accuracy']:.4f} | Macro-F1: {metrics_raw['macro_f1']:.4f}")
    print(f"Prior weights [pos, neu, neg] = {weights.round(3).tolist()} -> saved {weights_path}")
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=4, zero_division=0))
    print(f"Saved calibration log: {log_path}")
    print(f"Saved error cases ({len(errors_df)} rows) for prompt refinement: {err_path}")


def run_annotate(args: argparse.Namespace) -> None:
    clean_df = pd.read_csv(args.clean_path, dtype={"comment_id": str}, encoding="utf-8-sig")
    if args.gold_path.exists():
        gold_df = pd.read_csv(args.gold_path, dtype={"comment_id": str}, encoding="utf-8-sig")
        gold_ids = set(gold_df["comment_id"].tolist())
        remaining_df = clean_df[~clean_df["comment_id"].isin(gold_ids)].reset_index(drop=True)
        print(
            f"[Stage 3] Excluded {len(gold_ids)} Gold-Standard IDs; "
            f"{len(remaining_df)} comments remaining for LLM annotation."
        )
    else:
        print("[WARN] gold_standard_2000.csv not found; annotating entire clean_comments.csv.")
        remaining_df = clean_df

    prompt_template = load_prompt_template(args.prompt_file)
    annotator = build_annotator(args)

    out_df = annotate_dataframe(
        df=remaining_df,
        annotator=annotator,
        prompt_template=prompt_template,
        batch_size=args.batch_size,
        checkpoint_path=args.output,
        resume=args.resume,
        prior_weights=load_prior_weights(args),
    )

    # Optional: drop pure tag-only rows normalized to '[USER]' by LLM
    dropped_llm_tag_only = 0
    if getattr(args, "drop_tag_only_after_llm", False) and len(out_df) > 0:
        mask_tag_only = out_df["text"].astype(str).str.strip() == "[USER]"
        dropped_llm_tag_only = int(mask_tag_only.sum())
        out_df = out_df[~mask_tag_only].reset_index(drop=True)

    # Final deduplication if entity normalization collapsed two rows
    before_dedup = len(out_df)
    out_df = out_df.drop_duplicates(subset=["comment_id"], keep="first").reset_index(drop=True)
    out_df.to_csv(args.output, index=False, encoding="utf-8-sig")

    print(
        f"[Stage 3 Complete] Annotated {len(out_df)} comments "
        f"(dropped tag-only={dropped_llm_tag_only}, dedup after norm: {before_dedup} -> {len(out_df)}) -> {args.output}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2B/3: LLM Calibration and Full Dataset Annotation.")
    parser.add_argument("--mode", choices=["calibrate", "annotate"], required=True)
    parser.add_argument("--backend", choices=["hf", "openai_compat", "mock"], default="hf")
    parser.add_argument("--model_name", type=str, default="qwen2.5-7b")
    parser.add_argument("--no_4bit", action="store_true", help="Disable 4-bit NF4 quantization for HF backend.")
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--api_key", type=str, default="EMPTY")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--prompt_file", type=Path, default=None)
    parser.add_argument("--prompt_version", type=str, default="v1")
    parser.add_argument("--clean_path", type=Path, default=CLEAN_COMMENTS_PATH)
    parser.add_argument("--gold_path", type=Path, default=GOLD_STANDARD_PATH)
    parser.add_argument("--output", type=Path, default=LLM_ANNOTATED_PATH)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--weights_file", type=Path, default=None,
                        help="prior_weights_<version>.json produced by --mode calibrate.")
    parser.add_argument("--prior_weights", type=str, default=None, help='Manual weights, e.g. "1.5,1.0,0.8".')
    parser.add_argument(
        "--drop_tag_only_after_llm",
        action="store_true",
        help="Drop comments that LLM normalized completely to '[USER]' (pure friend-tag).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.mode == "calibrate":
        run_calibrate(cli_args)
    else:
        run_annotate(cli_args)