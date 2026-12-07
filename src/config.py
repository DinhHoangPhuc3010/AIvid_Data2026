"""Central configuration for the TikTok Sentiment Pipeline (Positive / Neutral / Negative)."""

from pathlib import Path

# Root directory resolved dynamically so it works identically locally and on Google Colab
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ANNOTATION_DIR = DATA_DIR / "annotation"
ROUNDS_DIR = ANNOTATION_DIR / "sample_2000_rounds"
CALIBRATION_LOGS_DIR = ANNOTATION_DIR / "calibration_logs"
SPLITS_DIR = DATA_DIR / "splits"

RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Core dataset file paths
CLEAN_COMMENTS_PATH = PROCESSED_DIR / "clean_comments.csv"
PREPROCESSING_AUDIT_PATH = PROCESSED_DIR / "preprocessing_audit.json"
CORPUS_STATS_PATH = PROCESSED_DIR / "corpus_stats.json"
GOLD_STANDARD_PATH = ANNOTATION_DIR / "gold_standard_2000.csv"
LLM_ANNOTATED_PATH = ANNOTATION_DIR / "llm_annotated_dataset.csv"
FULL_DATASET_PATH = PROCESSED_DIR / "tiktok_sentiment_full.csv"
FOLDS_PATH = SPLITS_DIR / "folds_5_stratified.csv"

# Label schema (3 classes)
LABELS = ["Positive", "Neutral", "Negative"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}

# Annotation & Calibration settings (VerbaGuard protocol)
GOLD_SAMPLE_SIZE = 2000
NUM_ROUNDS = 5
ROUND_SIZE = 400
CALIBRATION_ACCURACY_THRESHOLD = 0.85

# Experimental settings (VerbaGuard protocol + Colab T4 safe defaults)
RANDOM_SEED = 42
N_FOLDS = 5
VAL_RATIO_FROM_DEV = 0.10  # 10% of 80% dev = 8% of full data -> 72% train / 8% val / 20% test

TRANSFORMER_HYPERPARAMS = {
    "epochs": 3,
    "train_batch_size": 16,
    "eval_batch_size": 32,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_length": 128,
}

# Transformer encoder registry optimized for Vietnamese + code-mix on Colab T4 (16GB VRAM)
TRANSFORMER_MODELS = {
    "visobert": {
        "hf_name": "uitnlp/visobert",
        "needs_word_seg": False,
        "max_length": 128,
        "force_fp32": False,
        "use_fast": True,
    },
    "phobert-v2": {
        "hf_name": "vinai/phobert-base-v2",
        "needs_word_seg": True,
        "max_length": 128,  # PhoBERT max_position_embeddings=258 (hard cap <= 256)
        "force_fp32": False,
        "use_fast": True,
    },
    "mdeberta-v3": {
        "hf_name": "microsoft/mdeberta-v3-base",
        "needs_word_seg": False,
        "max_length": 128,
        "force_fp32": True,  # Prevents classic fp16 NaN loss on T4
        "use_fast": False,
    },
    "xlm-roberta": {
        "hf_name": "xlm-roberta-base",
        "needs_word_seg": False,
        "max_length": 128,
        "force_fp32": False,
        "use_fast": True,
    },
    "mbert": {
        "hf_name": "bert-base-multilingual-cased",
        "needs_word_seg": False,
        "max_length": 128,
        "force_fp32": False,
        "use_fast": True,
    },
    "mdistilbert": {
        "hf_name": "distilbert-base-multilingual-cased",
        "needs_word_seg": False,
        "max_length": 128,
        "force_fp32": False,
        "use_fast": True,
    },
}

# Open-source free LLMs that run comfortably on Colab T4 (16GB VRAM, 4-bit NF4 or 3B FP16)
OPENSOURCE_LLM_REGISTRY = {
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "phi-3.5-mini": "microsoft/Phi-3.5-mini-instruct",
    "mistral-7b-v0.3": "mistralai/Mistral-7B-Instruct-v0.3",
    "seallm-7b-v3": "SeaLLMs/SeaLLMs-v3-7B-Chat",
}

LENGTH_BINS = [
    ("<10", 0, 9),
    ("10-20", 10, 20),
    ("21-30", 21, 30),
    ("31-50", 31, 50),
    (">50", 51, 10**9),
]
