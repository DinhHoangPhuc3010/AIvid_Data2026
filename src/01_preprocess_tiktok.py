"""Stage 1: Multi-CSV TikTok Raw Comment Ingestion, Cleaning & Deduplication.

Reads all raw *.csv files in data/raw/, removes TikTok scraper prefixes (<nick>'s comment:),
normalizes @mentions cleanly according to tag_policy, preserves emojis and social-media cues
(teencode, caps, repetition), strips PII columns, and deduplicates by cid and clean_text.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

from src.config import (
    CLEAN_COMMENTS_PATH,
    PREPROCESSING_AUDIT_PATH,
    RAW_DIR,
)
from src.utils import (
    count_words_and_tokens,
    is_emoji_only_text,
    save_json,
)

# Regex patterns
PREFIX_FALLBACK_RE = re.compile(r"^.+?[\u2019']s comment:\s*", flags=re.DOTALL)
LEADING_COLON_MENTION_RE = re.compile(r"^@[^:\n]{1,50}:\s*")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
EMOJI_CHAR_CLASS = (
    r"\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\U0000FE0F\U0000200D\U0001F3FB-\U0001F3FF"
)
TRAILING_EMOJI_CLUSTER_RE = re.compile(rf"^(?P<head>.+?)\s+(?P<tail>[{EMOJI_CHAR_CLASS}\s]+)$")
SINGLE_AT_MENTION_RE = re.compile(r"@[^\s@]+")
MULTI_USER_RE = re.compile(r"(?:\[USER\]\s*){2,}")

# Common Vietnamese sentiment/sentence words that distinguish "@Name + comment" from "@Name With Spaces"
SENTENCE_CUE_WORDS = {
    "hay", "tệ", "xấu", "đẹp", "quá", "lắm", "vãi", "vl", "vkl", "đỉnh", "cuốn",
    "chán", "rác", "nhảm", "ngu", "điên", "khùng", "hóng", "đợi", "xem", "coi",
    "làm", "nói", "phim", "tập", "phần", "p2", "p1", "ad", "ơi", "ơiii", "ạ",
    "nha", "nhé", "vậy", "vy", "v", "h", "cx", "cũng", "ko", "k", "hok", "không",
    "được", "đc", "dc", "rồi", "r", "quên", "cười", "khóc", "thích", "ghét", "yêu",
    "thương", "tội", "xịn", "rẻ", "đắt", "ngon", "dở", "ổn", "ok", "oke",
}


def normalize_math_fonts_and_nfc(text: str) -> str:
    """Convert Mathematical Alphanumeric Symbols (U+1D400..U+1D7FF) to standard chars, keep emojis, and apply NFC."""
    if not isinstance(text, str):
        return ""
    chars: List[str] = []
    for ch in text:
        code = ord(ch)
        if 0x1D400 <= code <= 0x1D7FF:
            chars.append(unicodedata.normalize("NFKC", ch))
        else:
            chars.append(ch)
    normalized = unicodedata.normalize("NFC", "".join(chars))
    return WHITESPACE_RE.sub(" ", normalized).strip()


def strip_comment_prefix(text: str, user_nickname: Optional[str]) -> str:
    """Strip TikTok scraper '<user_nickname>’s comment: ' prefix cleanly."""
    if not isinstance(text, str):
        return ""
    t = text.strip()
    if isinstance(user_nickname, str) and user_nickname.strip():
        nick = user_nickname.strip()
        for sep in ("\u2019s comment:", "'s comment:"):
            prefix = f"{nick}{sep}"
            if t.startswith(prefix):
                return t[len(prefix) :].lstrip()
    m = PREFIX_FALLBACK_RE.match(t)
    if m:
        return t[m.end() :].lstrip()
    return t


def is_all_single_chars_after_at(segment: str) -> bool:
    """Detect spaced handles like '@o l i v e 1'."""
    body = segment.lstrip("@").strip()
    tokens = body.split()
    return len(tokens) >= 2 and all(len(tok) == 1 for tok in tokens)


def is_titlecase_name_tag(segment: str) -> bool:
    """Detect multi-word proper-name or classifier-noun tags like '@Ng Minh Tiến' or '@người xấu'."""
    body = segment.lstrip("@").strip()
    if not body or any(p in body for p in ".?!,:;()[]{}"):
        return False
    words = body.split()
    if not (2 <= len(words) <= 5):
        return False
    # Classifier + descriptor nicknames (e.g. '@người xấu', '@bé na')
    vn_person_nouns = {"người", "con", "thằng", "bé", "anh", "chị", "em", "bạn", "cô", "chú", "ông", "bà"}
    if len(words) == 2 and words[0].lower() in vn_person_nouns:
        return True
    lowered = {w.lower() for w in words}
    if lowered & SENTENCE_CUE_WORDS:
        return False
    return all(w[0].isupper() for w in words if w[0].isalpha())


def process_mentions(
    text: str,
    known_names_sorted: List[str],
    tag_policy: str = "safe",
) -> Tuple[str, bool]:
    """Handle @mentions cleanly according to `tag_policy` ('safe', 'keep_all', or 'aggressive').

    - 'keep_all': Leave all @mentions untouched (only drops empty text).
    - 'safe' (recommended): Only replace 100%-certain mentions (`@name:` reply prefixes and exact
      `user_nickname`/`reply_to_username` matches from metadata) with `[USER]`. Unknown `@...`
      mentions are preserved intact so Stage 2/3 humans & LLM handle multi-word/emoji TikTok
      nicknames semantically without text corruption.
    - 'aggressive': Also applies heuristics to strip unknown single/multi-word mention-only tags.

    Returns (processed_text, is_mention_only).
    """
    t = text.strip()
    if not t or "@" not in t or tag_policy == "keep_all":
        return t, False

    # 1. Replace leading '@Username: ...' (unambiguous colon delimiter)
    t = LEADING_COLON_MENTION_RE.sub("[USER] ", t).strip()

    # 2. Replace exact known nicknames/usernames from raw CSV metadata (with boundary check!)
    for name in known_names_sorted:
        if len(name) < 2:
            continue
        target = f"@{name}"
        if target in t:
            pattern = re.compile(rf"(?<!\w)@{re.escape(name)}(?=$|[\s.,:;!?()\[\]@])")
            t = pattern.sub("[USER]", t)

    if tag_policy == "aggressive":
        # Optional heuristic mode for unknown @mentions
        emoji_tail = ""
        if t.startswith("@"):
            m_tail = TRAILING_EMOJI_CLUSTER_RE.match(t)
            if m_tail:
                head_candidate = m_tail.group("head").strip()
                tail_candidate = m_tail.group("tail").strip()
                if "@" in head_candidate and tail_candidate:
                    t = head_candidate
                    emoji_tail = tail_candidate

        if t.startswith("@"):
            at_chunks = [c.strip() for c in t.split("@") if c.strip()]
            if len(at_chunks) == 1 and (
                is_all_single_chars_after_at("@" + at_chunks[0])
                or is_titlecase_name_tag("@" + at_chunks[0])
            ):
                if emoji_tail:
                    return f"[USER] {emoji_tail}", False
                return "[USER]", True

            if len(at_chunks) >= 2 and all(
                len(ch.split()) <= 5 and not any(p in ch for p in ".?!,")
                for ch in at_chunks
            ):
                if emoji_tail:
                    return f"[USER] {emoji_tail}", False
                return "[USER]", True

        t = SINGLE_AT_MENTION_RE.sub("[USER]", t)
        if emoji_tail:
            t = f"{t} {emoji_tail}".strip()

    # Collapse consecutive [USER] placeholders and trim whitespace
    t = MULTI_USER_RE.sub("[USER] ", t)
    t = WHITESPACE_RE.sub(" ", t).strip()

    # Drop only if nothing remains except [USER] (and optional punctuation)
    residual = re.sub(r"\[USER\]", "", t)
    residual = re.sub(r"[\s.,:;!?-]+", "", residual)
    if not residual:
        return "[USER]", True

    return t, False


def load_all_raw_csvs(raw_dir: Path) -> Tuple[pd.DataFrame, List[Dict]]:
    """Load and concatenate all *.csv files inside data/raw/."""
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No raw .csv files found in {raw_dir}")

    frames: List[pd.DataFrame] = []
    file_stats: List[Dict] = []

    for csv_path in csv_files:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if "text" not in df.columns:
            raise ValueError(f"Missing required 'text' column in {csv_path.name}")
        df["source_file"] = csv_path.name
        frames.append(df)
        file_stats.append({"file": csv_path.name, "raw_rows": int(len(df))})

    combined = pd.concat(frames, ignore_index=True)
    return combined, file_stats


def make_comment_id(row: pd.Series, idx: int) -> str:
    """Create anonymized internal comment_id from cid hash (no raw user IDs retained)."""
    raw_cid = str(row.get("cid", "")).strip()
    seed_str = raw_cid if raw_cid else f"row_{idx}_{row.get('text', '')}"
    return hashlib.sha256(seed_str.encode("utf-8")).hexdigest()[:16]


def run_preprocessing(
    raw_dir: Path = RAW_DIR,
    output_path: Path = CLEAN_COMMENTS_PATH,
    audit_path: Path = PREPROCESSING_AUDIT_PATH,
    tag_policy: str = "keep_all",
) -> pd.DataFrame:
    """Execute full Stage 1 preprocessing pipeline across all raw CSVs."""
    raw_df, file_stats = load_all_raw_csvs(raw_dir)
    total_raw = len(raw_df)

    # Deduplicate by cid if present
    if "cid" in raw_df.columns:
        non_empty_cid = raw_df["cid"].str.strip() != ""
        df_with_cid = raw_df[non_empty_cid].drop_duplicates(subset=["cid"], keep="first")
        df_no_cid = raw_df[~non_empty_cid]
        raw_df = pd.concat([df_with_cid, df_no_cid], ignore_index=True)
    after_cid_dedup = len(raw_df)

    # Build known nickname/username dictionary from raw metadata before dropping PII
    known_names_set: Set[str] = set()
    for col in ("user_nickname", "reply_to_username"):
        if col in raw_df.columns:
            for val in raw_df[col].tolist():
                v = normalize_math_fonts_and_nfc(str(val))
                if v:
                    known_names_set.add(v)
                raw_v = str(val).strip()
                if raw_v:
                    known_names_set.add(raw_v)
    known_names_sorted = sorted(known_names_set, key=len, reverse=True)

    cleaned_records: List[Dict] = []
    dropped_empty = 0
    dropped_mention_only = 0

    for idx, row in raw_df.iterrows():
        raw_text = str(row.get("text", ""))
        nick = str(row.get("user_nickname", "")) if "user_nickname" in raw_df.columns else ""

        # Step 1.2: Strip '<nickname>’s comment: '
        stripped = strip_comment_prefix(raw_text, nick)
        if not stripped.strip():
            dropped_empty += 1
            continue

        # Step 1.3: Selective math-font normalization + NFC + whitespace normalization
        norm_text = normalize_math_fonts_and_nfc(stripped)
        if not norm_text:
            dropped_empty += 1
            continue

        # Step 1.6 (early URL replacement)
        norm_text = URL_RE.sub("[URL]", norm_text)

        # Step 1.4: @mention -> [USER] according to tag_policy
        mention_text, is_mention_only = process_mentions(norm_text, known_names_sorted, tag_policy=tag_policy)
        if is_mention_only or not mention_text.strip():
            dropped_mention_only += 1
            continue

        cleaned_records.append(
            {
                "comment_id": make_comment_id(row, idx),
                "source_file": row.get("source_file", ""),
                "text": mention_text,
            }
        )

    clean_df = pd.DataFrame(cleaned_records)
    before_text_dedup = len(clean_df)

    if len(clean_df) > 0:
        # Step 1.8: Post-cleaning text deduplication
        clean_df = clean_df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)

        # Compute descriptive flags (non-PII)
        counts = clean_df["text"].apply(count_words_and_tokens)
        clean_df["word_count"] = [c[0] for c in counts]
        clean_df["token_count"] = [c[1] for c in counts]
        clean_df["is_emoji_only"] = clean_df["text"].apply(is_emoji_only_text)
    else:
        clean_df = pd.DataFrame(
            columns=["comment_id", "source_file", "text", "word_count", "token_count", "is_emoji_only"]
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    audit = {
        "raw_files": file_stats,
        "total_raw_rows": int(total_raw),
        "after_cid_dedup": int(after_cid_dedup),
        "dropped_empty_after_prefix": int(dropped_empty),
        "dropped_mention_only": int(dropped_mention_only),
        "before_text_dedup": int(before_text_dedup),
        "final_clean_rows": int(len(clean_df)),
        "emoji_only_rows": int(clean_df["is_emoji_only"].sum()) if len(clean_df) else 0,
        "tag_policy": tag_policy,
        "pii_columns_removed": True,
    }
    save_json(audit, audit_path)
    return clean_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1: Preprocess raw TikTok CSV comments.")
    parser.add_argument("--raw_dir", type=Path, default=RAW_DIR, help="Directory with raw .csv files.")
    parser.add_argument("--output", type=Path, default=CLEAN_COMMENTS_PATH, help="Output clean CSV path.")
    parser.add_argument("--audit", type=Path, default=PREPROCESSING_AUDIT_PATH, help="Output audit JSON path.")
    parser.add_argument(
        "--tag_policy",
        choices=["keep_all", "safe", "aggressive"],
        default="keep_all",
        help="How to handle @mentions in Stage 1 ('keep_all' preserves all @mentions intact; 'safe' replaces only metadata/: tags).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df_out = run_preprocessing(
        raw_dir=args.raw_dir,
        output_path=args.output,
        audit_path=args.audit,
        tag_policy=args.tag_policy,
    )
    print(f"[Stage 1 Complete] Saved {len(df_out)} clean comments to {args.output}")
