"""Stage 4 (Part C): Zero-shot & Few-shot Open-Source LLM Benchmark on Gold-Standard (N=2,000).

Evaluates free open-source LLMs (e.g. Qwen2.5-3B-Instruct, Phi-3.5-mini-instruct,
Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct) on Colab T4 (4-bit NF4 or FP16),
measuring model load time, batch inference time, ms/sample, and single-comment latency.
Note: Exclude whichever LLM was used as the dataset Annotator in Stage 2/3.
"""

from __future__ import annotations

import argparse
import gc
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import (
    GOLD_STANDARD_PATH,
    ID2LABEL,
    LABEL2ID,
    LABELS,
    OPENSOURCE_LLM_REGISTRY,
    PREDICTIONS_DIR,
)
from src.utils import (
    compute_classification_metrics,
    compute_length_binned_macro_f1,
    encode_labels,
    save_json,
)

ZERO_SHOT_TEMPLATE = """Classify the sentiment of the following Vietnamese/code-mixed TikTok comment into EXACTLY ONE label: Positive, Neutral, or Negative.
Output ONLY the single label word (Positive, Neutral, or Negative), with no explanation.

Comment: {text}
Label:"""

FEW_SHOT_TEMPLATE = """Classify the sentiment of the following Vietnamese/code-mixed TikTok comment into EXACTLY ONE label: Positive, Neutral, or Negative.
Consider both text and emojis. For sarcasm mocking quality with smiling emojis, prioritize the textual criticism as Negative.
Output ONLY the single label word (Positive, Neutral, or Negative), with no explanation.

Examples:
Comment: hay v :))
Label: Positive

Comment: Đợi quá Ad ơiii! 😊😊😊
Label: Positive

Comment: Phần 2 có chưa Ad ?
Label: Neutral

Comment: Dự kiến mai ra phần 2 ạ
Label: Neutral

Comment: [USER] tệ quá 💔
Label: Negative

Comment: kịch bản thời tiền sử 🥰
Label: Negative

Comment: {text}
Label:"""


LABEL_PARSE_RE = re.compile(r"\b(positive|neutral|negative)\b", flags=re.IGNORECASE)


def parse_llm_label(raw_output: str) -> str:
    m = LABEL_PARSE_RE.search(str(raw_output))
    if m:
        return m.group(1).capitalize()
    return "Neutral"


def evaluate_llm_setting(
    model_key: str,
    setting: str,
    gold_df: pd.DataFrame,
    backend: str = "hf",
    base_url: str = "http://localhost:8000/v1",
    batch_size: int = 8,
    load_in_4bit: bool = True,
) -> Dict[str, Any]:
    from src.llm_backends import (
        HFLocalLLMAnnotator,
        MockAnnotator,
        OpenAICompatAnnotator,
        resolve_model_name,
    )

    hf_name = resolve_model_name(model_key)
    template = ZERO_SHOT_TEMPLATE if setting == "zero-shot" else FEW_SHOT_TEMPLATE

    t_load0 = time.perf_counter()
    if backend == "hf":
        runner = HFLocalLLMAnnotator(hf_name, load_in_4bit=load_in_4bit, max_new_tokens=16)
    elif backend == "openai_compat":
        runner = OpenAICompatAnnotator(hf_name, base_url=base_url, max_workers=batch_size)
    else:
        runner = MockAnnotator()
    load_time_s = time.perf_counter() - t_load0

    texts = gold_df["text"].astype(str).tolist()
    preds: List[str] = []

    t_inf0 = time.perf_counter()
    for start in tqdm(range(0, len(texts), batch_size), desc=f"{model_key} ({setting})"):
        batch_texts = texts[start : start + batch_size]
        prompts = [template.format(text=t) for t in batch_texts]
        raw_outs = runner.generate_batch(prompts)
        preds.extend(parse_llm_label(o) for o in raw_outs)
    inference_time_s = time.perf_counter() - t_inf0

    # Measure single-comment latency on first 30 comments (LLMs are slow single-threaded)
    lat_texts = texts[: min(30, len(texts))]
    latencies_ms: List[float] = []
    for txt in lat_texts:
        t0 = time.perf_counter()
        _ = runner.generate_batch([template.format(text=txt)])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    del runner
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except (ImportError, OSError):
        pass

    y_true = encode_labels(gold_df["label"])
    y_pred = np.array([LABEL2ID[p] for p in preds], dtype=int)
    # One-hot probability proxy for discrete zero/few-shot output
    y_prob = np.zeros((len(y_pred), len(LABELS)), dtype=float)
    y_prob[np.arange(len(y_pred)), y_pred] = 1.0

    metrics = compute_classification_metrics(y_true, y_pred, y_prob)
    len_f1 = compute_length_binned_macro_f1(texts, y_true.tolist(), y_pred.tolist())

    safe_key = f"{model_key}_{setting}".replace("/", "_").replace("-", "_")
    pred_df = gold_df[["comment_id", "text", "label"]].copy()
    pred_df["y_true"] = y_true
    pred_df["y_pred"] = y_pred
    pred_df["pred_label"] = [ID2LABEL[int(p)] for p in y_pred]
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(PREDICTIONS_DIR / f"gold_llm_{safe_key}.csv", index=False, encoding="utf-8-sig")

    result = {
        "model_key": f"llm_{safe_key}",
        "model_name": f"{hf_name} ({setting.capitalize()})",
        "family": "Open-Source LLM",
        "llm_annotated": None,
        "gold_standard": {
            "metrics": metrics,
            "length_macro_f1": len_f1,
            "load_time_s": round(load_time_s, 4),
            "inference_time_s": round(inference_time_s, 4),
            "ms_per_sample": round((inference_time_s * 1000.0) / max(len(gold_df), 1), 4),
            "single_comment_latency_ms": round(float(np.mean(latencies_ms)), 4),
            "latency_std_ms": round(
                float(np.std(latencies_ms, ddof=1)) if len(latencies_ms) > 1 else 0.0, 4
            ),
        },
    }
    save_json(result, PREDICTIONS_DIR / f"summary_llm_{safe_key}.json")
    print(
        f"[{hf_name} | {setting}] Gold Macro-F1={metrics['macro_f1']:.4f} | "
        f"Acc={metrics['accuracy']:.4f} | Inf={inference_time_s:.1f}s"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4C: Evaluate Open-Source LLMs on Gold-Standard.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen2.5-3b", "phi-3.5-mini"],
        help=f"Model aliases ({list(OPENSOURCE_LLM_REGISTRY.keys())}) or HF repo IDs.",
    )
    parser.add_argument("--settings", nargs="+", default=["zero-shot", "few-shot"], choices=["zero-shot", "few-shot"])
    parser.add_argument("--backend", choices=["hf", "openai_compat", "mock"], default="hf")
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--no_4bit", action="store_true")
    parser.add_argument("--gold_path", type=Path, default=GOLD_STANDARD_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    gold_df = pd.read_csv(args.gold_path, dtype={"comment_id": str}, encoding="utf-8-sig")
    for m in args.models:
        for s in args.settings:
            evaluate_llm_setting(
                model_key=m,
                setting=s,
                gold_df=gold_df,
                backend=args.backend,
                base_url=args.base_url,
                batch_size=args.batch_size,
                load_in_4bit=not args.no_4bit,
            )
