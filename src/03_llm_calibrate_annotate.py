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
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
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

DEFAULT_ANNOTATION_PROMPT = """You are an expert Vietnamese & multilingual social-media annotation assistant for classifying TikTok comments.
Your task is to normalize named entities (if any) and classify each comment into ONE of three sentiment categories: POSITIVE, NEUTRAL, or NEGATIVE, based strictly on the observable text and emojis.

========================
LABEL DEFINITIONS
========================

POSITIVE
Comments expressing praise, admiration, happiness, excitement, gratitude, support, positive anticipation, or lighthearted enjoyment toward the content, creator, product, or topic.
Typical characteristics:
- Compliments ("hay v", "đỉnh", "cuốn", "xịn quá", "dễ thương")
- Positive anticipation ("hóng quá", "ra phần 2 đi", "đợi mãi")
- Cheerful laughter / positive reactions ("hay v :))", "kkkk", "hẹ hẹ")
- Positive-only emojis clearly showing love, joy, praise ("🥰🥰🥰", "💖💖", "👏🔥", "😁😁")

NEUTRAL
Comments that do NOT express clear positive praise or negative criticism.
Typical characteristics:
- Pure information-seeking questions ("Phần 2 có chưa Ad?", "Là ai?")
- Neutral replies / announcements ("Dự kiến mai ra phần 2 ạ", "Team đang sản xuất")
- Objective observations or neutral discussions ("sao lúc tiếng Bắc lúc tiếng Nam vy")
- Quotes from the video without clear sentiment
- Extremely short/ambiguous comments, standalone names, or ambiguous emojis ("👀", "🤔") without sufficient evidence of praise or criticism.

NEGATIVE
Comments expressing dissatisfaction, criticism, disappointment, frustration, disgust, mockery, personal insults, hate speech, or clear negative sarcasm.
Typical characteristics:
- Direct criticism or disappointment ("tệ quá", "chán", "nhảm", "coi xong xịt keo", "phí thời gian")
- Negative sarcasm/irony clearly implied by the text even if paired with smiling emojis ("kịch bản thời tiền sử 🥰", "phim 3 nhân vật mà chục người đóng 1 vai 😊")
- Personal attacks, slurs, harassment, or negative-only emojis ("💔", "🤮", "😡", "👎")

========================
DECISION RULES
========================
Rule 1: Evaluate the entire utterance (text + emojis together), not isolated keywords.
Rule 2: For sarcasm where the text clearly mocks/criticizes quality while using cute/smiling emojis (e.g., "kịch bản thời tiền sử 🥰"), prioritize the textual criticism -> NEGATIVE.
Rule 3: Distinguish positive hype/anticipation ("p2 đâu đang cuốn", "ra p2 đi tr ơi") -> POSITIVE, from plain factual questions ("Phần 2 có chưa Ad?") -> NEUTRAL.
Rule 4: Mixed sentiment: select the dominant communicative intent; if praise and criticism are balanced objectively without strong hostility -> NEUTRAL.
Rule 5: If textual evidence is too short or ambiguous -> default to NEUTRAL.
Rule 6: Do not infer unseen video context outside the comment itself.

========================
ENTITY NORMALIZATION
========================
- Keep existing [USER] and [URL] placeholders unchanged.
- Replace any remaining @mention (including multi-word or emoji TikTok display names such as "@chuối chấm mắm tôm😋", "@Ng Minh Tiến", or "@SCULY") with: [USER]
- If the ENTIRE comment is only friend tag(s) with no sentiment text or standalone reaction emojis (e.g., "@Ng Minh Tiến" or "@chuối chấm mắm tôm😋 @ko ngờ đấy"), normalize the sentence to "[USER]" and classify as NEUTRAL (0.00|1.00|0.00).
- Do NOT replace general proper nouns or names with [PERSON] or [ORG]; preserve original wording.
- If no additional normalization is needed, leave the normalized sentence empty (start directly with "|").

========================
OUTPUT FORMAT
========================
Return EXACTLY four fields separated by "|" on a single line:
<normalized_sentence>|<positive_probability>|<neutral_probability>|<negative_probability>

Rules:
- If the sentence is unchanged, start directly with "|" (e.g. |0.90|0.10|0.00).
- If normalization is applied (e.g. @mention -> [USER]), put the normalized text before the first "|" (e.g. [USER] h phải xem phim AI làm|0.05|0.90|0.05).
- Probabilities must be decimals between 0 and 1, have 2 decimal places, and sum to exactly 1.00.
- Do NOT output explanations, markdown, or extra text.

========================
EXAMPLES
========================
User: hay v :))
Assistant: |0.95|0.05|0.00

User: Đợi quá Ad ơiii! 😊😊😊
Assistant: |0.95|0.05|0.00

User: ra p2 đi tr ơi ngày nào t cx vào checkkk
Assistant: |0.90|0.10|0.00

User: 🥰🥰🥰
Assistant: |0.95|0.05|0.00

User: Phần 2 có chưa Ad ?
Assistant: |0.05|0.95|0.00

User: Dự kiến mai ra phần 2 ạ
Assistant: |0.05|0.95|0.00

User: sao lúc tiếng Bắc, lúc tiếng nam vy
Assistant: |0.00|0.95|0.05

User: [USER] tệ quá 💔
Assistant: |0.00|0.05|0.95

User: coi xong xịt keo
Assistant: |0.05|0.10|0.85

User: kịch bản thời tiền sử 🥰
Assistant: |0.00|0.10|0.90

User: @SCULY h phải xem phim AI làm
Assistant: [USER] h phải xem phim AI làm|0.05|0.90|0.05

User: @chuối chấm mắm tôm😋 @ko ngờ đấy
Assistant: [USER]|0.00|1.00|0.00

========================
COMMENT TO CLASSIFY
========================
{{message}}"""


PIPE_LINE_RE = re.compile(
    r"^(?P<norm>.*?)\|(?P<pos>\d+(?:\.\d+)?)\|(?P<neu>\d+(?:\.\d+)?)\|(?P<neg>\d+(?:\.\d+)?)\s*$"
)


def parse_llm_pipe_output(raw_output: str, original_text: str) -> Dict[str, Any]:
    """Parse '<normalized_sentence>|<pos>|<neu>|<neg>' robustly."""
    if not isinstance(raw_output, str):
        raw_output = str(raw_output or "")

    # Strip markdown fences or assistant prefixes if model emits them
    cleaned = raw_output.replace("```", "").strip()
    for line in cleaned.splitlines():
        line_s = re.sub(r"^(?:Assistant:\s*)", "", line.strip(), flags=re.IGNORECASE)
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
    if prompt_file is not None and prompt_file.exists():
        return prompt_file.read_text(encoding="utf-8")
    return DEFAULT_ANNOTATION_PROMPT


def annotate_dataframe(
    df: pd.DataFrame,
    annotator: Any,
    prompt_template: str,
    batch_size: int,
    checkpoint_path: Optional[Path] = None,
    resume: bool = False,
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
        raw_outputs = annotator.generate_batch(prompts)

        for (_, row), raw_out in zip(batch.iterrows(), raw_outputs):
            parsed = parse_llm_pipe_output(raw_out, str(row["text"]))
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

    y_true = encode_labels(pred_df["gold_label"])
    y_pred = encode_labels(pred_df["label"])
    y_prob = pred_df[["pos_prob", "neu_prob", "neg_prob"]].to_numpy(dtype=float)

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
        "metrics": metrics,
    }
    log_path = CALIBRATION_LOGS_DIR / f"calibration_{args.prompt_version}_{ts}.json"
    save_json(log_payload, log_path)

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
    )

    # Optional: drop pure tag-only rows normalized to '[USER]' by LLM
    dropped_llm_tag_only = 0
    if getattr(args, "drop_tag_only_after_llm", False) and len(out_df) > 0:
        mask_tag_only = out_df["text"].astype(str).str.strip() == "[USER]"
        dropped_llm_tag_only = int(mask_tag_only.sum())
        out_df = out_df[~mask_tag_only].reset_index(drop=True)

    # Final deduplication if entity normalization collapsed two rows
    before_dedup = len(out_df)
    out_df = out_df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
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
