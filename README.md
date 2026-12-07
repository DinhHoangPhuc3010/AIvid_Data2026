# TikTok Sentiment Pipeline (VerbaGuard-Adapted, 3 Nhãn: Positive / Neutral / Negative)

Bộ mã nguồn thực thi đầy đủ **4 giai đoạn** xây dựng bộ dữ liệu & chạy thực nghiệm benchmark phân loại cảm xúc bình luận TikTok tiếng Việt (kèm teencode, emoji, code-mix Anh–Việt), bám sát bài báo **VerbaGuard** và tài liệu hướng dẫn chi tiết [TIKTOK_SENTIMENT_PIPELINE.md](TIKTOK_SENTIMENT_PIPELINE.md).

Mã nguồn được thiết kế để **push lên Git và clone chạy trực tiếp trên Google Colab T4 (16GB VRAM)**.

---

## 1. Cấu Trúc Thư Mục

```text
├── data/
│   ├── raw/                         # Đặt TẤT CẢ các file .csv data thô TikTok vào đây
│   ├── processed/                   # clean_comments.csv, preprocessing_audit.json, corpus_stats.json, tiktok_sentiment_full.csv
│   ├── annotation/
│   │   ├── sample_2000_rounds/      # 5 vòng x 400 mẫu (A1, A2, A3 blinded) + disagreement/consensus files
│   │   ├── calibration_logs/        # Log Accuracy & file lỗi sai để tinh chỉnh prompt (>= 85%)
│   │   ├── gold_standard_2000.csv   # Tập Gold-Standard chuẩn con người (N = 2,000)
│   │   └── llm_annotated_dataset.csv# Tập dữ liệu gán nhãn tự động bởi Open-Source LLM
│   └── splits/                      # folds_5_stratified.csv (chia 72% train / 8% val / 20% test mỗi fold)
├── src/
│   ├── config.py                    # Cấu hình đường dẫn, 3 nhãn, model registry, hyperparameters
│   ├── utils.py                     # Metrics (Macro-F1, ROC-AUC, PR-AUC), tokenizer emoji, PhoBERT word-seg
│   ├── llm_backends.py              # Backend suy luận LLM (HF 4-bit T4, vLLM/Ollama, Mock)
│   ├── 01_preprocess_tiktok.py      # Stage 1: Gộp đa file CSV, gỡ prefix, @mention, giữ emoji, xóa PII, dedup
│   ├── 02_sample_and_iaa.py         # Stage 2A: Lấy mẫu 2,000, tính Krippendorff alpha & Cohen kappa, resolve
│   ├── 03_llm_calibrate_annotate.py # Stage 2B & 3: Calibration (>=85%) & gán nhãn toàn bộ corpus còn lại
│   ├── 04_corpus_analysis.py        # Stage 3: Table 3, Table 4, Figure 2 & Stratified 5-Fold Splits
│   ├── 05_train_ml_dl.py            # Stage 4A: Traditional ML (CNB, LR, Linear SVM) & PyTorch DL (BiLSTM, TextCNN, CNN-BiLSTM)
│   ├── 06_train_transformers.py     # Stage 4B: ViSoBERT, PhoBERT-v2, mDeBERTa-v3, XLM-R, mBERT, mDistilBERT
│   ├── 07_eval_opensource_llms.py   # Stage 4C: Zero-shot & Few-shot Open-Source LLM benchmark trên Gold-Standard
│   └── 08_error_analysis_plots.py   # Stage 4D: Tổng hợp Tables 5–7, A.1–A.2 & Figures 3, A.1
├── checkpoints/                     # Thư mục tạm lưu model từng fold (tự dọn sau khi chạy xong)
└── results/
    ├── predictions/                 # File dự đoán OOF, Gold-Standard và summary_*.json của từng model
    ├── tables/                      # Các bảng kết quả CSV (Table 2..7, A.1..A.2)
    └── figures/                     # Các biểu đồ PNG 300dpi (Figure 2, Figure 3, Figure A.1)
```

---

## 2. Thiết Lập Ban Đầu Trên Google Colab (GPU T4)

### Bước 0.1 — Chọn GPU T4 & Mount Google Drive (Khuyên dùng để không mất dữ liệu)
Trên Google Colab: `Runtime` $\rightarrow$ `Change runtime type` $\rightarrow$ **`T4 GPU`**.

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Bước 0.2 — Clone Repo & Cài Thư Viện
```bash
!git clone <YOUR_GIT_REPO_URL> tiktok-sentiment
%cd tiktok-sentiment
!pip install -q -r requirements.txt
```

### Bước 0.3 — Đưa Toàn Bộ Data Thô Vào `data/raw/`
Copy tất cả các file `.csv` thô TikTok của bạn vào `data/raw/` (hoặc symlink từ Google Drive):
```bash
!cp /content/drive/MyDrive/tiktok_raw/*.csv data/raw/
!ls -lh data/raw/
```
> **Yêu cầu cột CSV đầu vào**: Bắt buộc có cột `text`. Các cột tùy chọn `cid`, `user_nickname`, `reply_to_username` (nếu có) sẽ được Stage 1 tận dụng để khử trùng lặp ID và thay chính xác `@nickname` thành `[USER]`, sau đó **xóa toàn bộ cột PII** trước khi lưu file sạch.

---

## 3. Hướng Dẫn Chạy Pipeline Từng Giai Đoạn (End-to-End)

### Tóm Tắt Luồng Chạy

| Giai đoạn | Lệnh chính | Đầu vào | Đầu ra quan trọng |
| :--- | :--- | :--- | :--- |
| **Stage 1** | `python -m src.01_preprocess_tiktok` | `data/raw/*.csv` | `data/processed/clean_comments.csv` |
| **Stage 2A (Sample)** | `python -m src.02_sample_and_iaa --mode sample` | `clean_comments.csv` | `sample_2000_rounds/round_{1..5}_A{1..3}.csv` |
| **Stage 2A (IAA)** | `python -m src.02_sample_and_iaa --mode iaa` | Các file vòng đã gán nhãn | `results/tables/table2_iaa_metrics.csv` |
| **Stage 2A (Resolve)** | `python -m src.02_sample_and_iaa --mode resolve` | Các file vòng (+ overrides) | `data/annotation/gold_standard_2000.csv` |
| **Stage 2B (Calibrate)** | `python -m src.03_llm_calibrate_annotate --mode calibrate ...` | `gold_standard_2000.csv` | `calibration_logs/` (mục tiêu Accuracy $\ge 85\%$) |
| **Stage 3 (Annotate)** | `python -m src.03_llm_calibrate_annotate --mode annotate ...` | `clean_comments.csv` \ `gold` | `data/annotation/llm_annotated_dataset.csv` |
| **Stage 3 (Analysis)** | `python -m src.04_corpus_analysis` | `llm_annotated` + `gold` | `Table 3`, `Table 4`, `Figure 2`, `folds_5_stratified.csv` |
| **Stage 4A (ML/DL)** | `python -m src.05_train_ml_dl --models all` | `llm_annotated` + `folds` + `gold` | `results/predictions/summary_*.json` |
| **Stage 4B (Transformers)** | `python -m src.06_train_transformers --models ...` | `llm_annotated` + `folds` + `gold` | `results/predictions/summary_*.json` |
| **Stage 4C (LLMs)** | `python -m src.07_eval_opensource_llms --models ...` | `gold_standard_2000.csv` | `results/predictions/summary_llm_*.json` |
| **Stage 4D (Report)** | `python -m src.08_error_analysis_plots` | `results/predictions/*.json` | `Tables 5–7, A.1–A.2`, `Figures 3, A.1` |

---

### Stage 1: Tiền Xử Lý Dữ Liệu Thô TikTok
```bash
# Mặc định (--tag_policy keep_all):
# Giữ nguyên 100% các @mention để tránh cắt nhầm tên hiển thị TikTok;
# chỉ gỡ <nickname>’s comment:, chuẩn hóa Unicode/khoảng trắng, bỏ dòng rỗng, xóa PII và khử trùng lặp.
!python -m src.01_preprocess_tiktok

# Tùy chọn thay @<Tên>: và @<nickname> khớp metadata thành [USER]:
# !python -m src.01_preprocess_tiktok --tag_policy safe
```
- **Kiểm tra sau Stage 1**: Mở `data/processed/preprocessing_audit.json` và xem mẫu vài chục dòng trong `data/processed/clean_comments.csv` để chắc chắn đã sạch `<nickname>’s comment:`, không còn cột PII, và emoji/teencode vẫn nguyên vẹn.

---

### Stage 2A: Xây Dựng Tập Gold-Standard ($N = 2,000$) Với 3 Annotator
```bash
# Bước 1: Lấy mẫu phân tầng 2,000 bình luận -> chia thành 5 vòng x 400 bình luận (A1, A2, A3 làm độc lập)
!python -m src.02_sample_and_iaa --mode sample
```
- **Bước 2 (Gán nhãn thủ công theo vòng)**:
  - Gửi `round_1_A1.csv`, `round_1_A2.csv`, `round_1_A3.csv` cho 3 người gán nhãn độc lập (không cho xem nhãn của nhau và không dùng LLM gợi ý). Điền cột `label` bằng đúng 1 trong 3 giá trị: `Positive`, `Neutral`, `Negative` theo hướng dẫn ở Mục 2 trong [TIKTOK_SENTIMENT_PIPELINE.md](TIKTOK_SENTIMENT_PIPELINE.md).
  - Sau mỗi vòng (`Round 1` $\rightarrow$ `Round 5`), chạy kiểm tra độ đồng thuận:
```bash
!python -m src.02_sample_and_iaa --mode iaa
```
  - Kiểm tra kết quả tại `results/tables/table2_iaa_metrics.csv` (Krippendorff's $\alpha$ tổng thể, One-vs-Rest $\alpha$ từng lớp, Pairwise Cohen's $\kappa$) và đọc `data/annotation/sample_2000_rounds/round_{r}_disagreements.csv` để họp tinh chỉnh Guideline trước khi gán nhãn vòng kế tiếp.

- **Bước 3 (Chốt nhãn chuẩn Gold-Standard)**:
```bash
!python -m src.02_sample_and_iaa --mode resolve
```
  - Nếu có các ca hòa 3 phiếu khác nhau (`1-1-1`), script sẽ xuất file `data/annotation/sample_2000_rounds/consensus_queue.csv`. Cả nhóm thảo luận chốt cột `final_label` trong file đó rồi chạy lại:
```bash
!python -m src.02_sample_and_iaa --mode resolve --consensus_overrides data/annotation/sample_2000_rounds/consensus_queue.csv
```
  - Đầu ra cuối cùng: `data/annotation/gold_standard_2000.csv`.

---

### Stage 2B & Stage 3: Hiệu Chuẩn & Gán Nhãn Quy Mô Lớn Bằng Open-Source LLM
Model khuyên dùng chạy tốt trên **Colab T4 (16GB VRAM)**:
- **`qwen2.5-7b`** (`Qwen/Qwen2.5-7B-Instruct` ở 4-bit NF4, tốn ~5.5 GB VRAM — mạnh tiếng Việt + code-mix + tuân thủ format `|`).
- Hoặc **`qwen2.5-3b`** (`Qwen/Qwen2.5-3B-Instruct`, nhẹ và nhanh hơn nếu dữ liệu rất lớn).

```bash
# 1. Chạy Calibration trên 2,000 mẫu Gold-Standard (mục tiêu Agreement Accuracy >= 85%)
!python -m src.03_llm_calibrate_annotate \
  --mode calibrate \
  --backend hf \
  --model_name qwen2.5-7b \
  --batch_size 8 \
  --prompt_version v1
```
- **Nếu Accuracy < 85%**: Mở file `data/annotation/calibration_logs/calibration_errors_v1.csv`, xem các lỗi sai điển hình (ví dụ: mỉa mai tiếng Việt, teencode mới), copy prompt mặc định trong `src/03_llm_calibrate_annotate.py` ra file `my_prompt_v2.txt` để chỉnh sửa luật/ví dụ và chạy lại với `--prompt_file my_prompt_v2.txt --prompt_version v2` cho tới khi đạt **$\ge 85\%$**.

```bash
# 2. Khi Calibration đã đạt >= 85%, chạy gán nhãn phần dữ liệu còn lại:
# (Có cơ chế tự lưu checkpoint và --resume nếu Colab bị ngắt kết nối)
!python -m src.03_llm_calibrate_annotate \
  --mode annotate \
  --backend hf \
  --model_name qwen2.5-7b \
  --batch_size 8 \
  --resume
```
- *Tùy chọn 1*: Nếu muốn loại bỏ các comment mà LLM nhận diện là thuần tag bạn bè (chuẩn hóa hoàn toàn thành `[USER]`), thêm cờ `--drop_tag_only_after_llm`.
- *Tùy chọn 2 (Tăng tốc với vLLM)*: Nếu bạn dựng server `vLLM` trên Colab (`vllm serve Qwen/Qwen2.5-7B-Instruct --quantization bitsandbytes ...`), chạy với `--backend openai_compat --base_url http://localhost:8000/v1 --batch_size 16`.

---

### Stage 3 (Phần 2): Thống Kê Corpus & Chia 5-Fold Stratified CV (`72% / 8% / 20%`)
```bash
!python -m src.04_corpus_analysis
```
- Xuất ra: `results/tables/table3_label_distribution.csv`, `results/tables/table4_corpus_token_stats.csv`, `results/figures/figure2_length_distribution.png`, `data/processed/tiktok_sentiment_full.csv`, và file chia fold cố định `data/splits/folds_5_stratified.csv`.

---

### Stage 4: Chạy Thực Nghiệm & Xuất Toàn Bộ Báo Cáo

#### 4A. Traditional ML & Deep Learning (BiLSTM, TextCNN, CNN-BiLSTM)
```bash
!python -m src.05_train_ml_dl --models all
```

#### 4B. Pre-trained Transformer Encoders (Tối ưu Tiếng Việt + Code-Mix trên T4)
Có thể chạy từng model hoặc gộp nhóm để tránh giới hạn thời gian phiên Colab miễn phí:
```bash
# Nhóm ưu tiên cao nhất cho TikTok Tiếng Việt + Mix:
!python -m src.06_train_transformers --models visobert phobert-v2 mdeberta-v3

# Nhóm đối chiếu đa ngôn ngữ theo VerbaGuard:
!python -m src.06_train_transformers --models xlm-roberta mbert mdistilbert
```

#### 4C. Đánh Giá Open-Source LLM (Zero-shot & Few-shot) trên Gold-Standard
> **Nguyên tắc công bằng theo VerbaGuard**: Không đưa chính model LLM đã dùng để gán nhãn ở Stage 2B/3 vào bảng benchmark Stage 4C. Ví dụ: nếu Stage 3 dùng `qwen2.5-7b` để gán nhãn, Stage 4C hãy benchmark `qwen2.5-3b`, `phi-3.5-mini`, `mistral-7b-v0.3`, hoặc `seallm-7b-v3`.
```bash
!python -m src.07_eval_opensource_llms \
  --models qwen2.5-3b phi-3.5-mini \
  --settings zero-shot few-shot \
  --backend hf \
  --batch_size 8
```

#### 4D. Tổng Hợp Toàn Bộ Bảng Biểu & Phân Tích Lỗi
```bash
!python -m src.08_error_analysis_plots
```
- Xuất toàn bộ bảng vào `results/tables/`:
  - `table5_main_benchmark.csv` (Accuracy, Macro-P/R/F1, ROC-AUC, PR-AUC trên cả 2 tập)
  - `table6_llm_efficiency.csv` & `table7_gold_efficiency.csv` (Training time, Prediction time, `ms/sample`, Single-comment latency)
  - `tableA1_per_class_metrics.csv` & `tableA2_length_binned_f1.csv`
  - `top_misclassified_examples.csv` (phục vụ phân tích lỗi định tính)
- Xuất biểu đồ 300dpi vào `results/figures/`:
  - `figure3_confusion_matrix.png` (số lượng tuyệt đối & chuẩn hóa theo hàng)
  - `figureA1_5fold_consistency.png` (độ ổn định qua 5 folds của mô hình tốt nhất)

#### Bước Cuối: Lưu Kết Quả Về Google Drive (Tránh Mất Khi Tắt Colab)
```bash
!cp -r data/processed data/annotation data/splits results /content/drive/MyDrive/tiktok_sentiment_backup/
```

---

## 4. Lưu Ý Tối Ưu & Xử Lý Lỗi Thường Gặp Trên Colab T4

1. **Tương thích GPU T4 (`sm_75`)**: T4 không hỗ trợ `bfloat16`; code tự động dùng `fp16` cho hầu hết model và tự ép `fp32` riêng cho `mdeberta-v3` để tránh lỗi `NaN` loss.
2. **PhoBERT-v2**: Tự động tách từ tiếng Việt (`pyvi`/`underthesea`) mà vẫn bảo vệ nguyên các thẻ `[USER]`, `[PERSON]`, `[ORG]`, và giới hạn `max_length <= 256` (tránh lỗi `index out of range` vì PhoBERT chỉ có 258 positional embeddings).
3. **Tránh OOM (Out of Memory) trên T4 16GB**:
   - Nếu chạy `03_llm_calibrate_annotate.py` hoặc `07_eval_opensource_llms.py` bị tràn VRAM với `--batch_size 8`, giảm xuống `--batch_size 4`.
   - Nếu chạy `06_train_transformers.py` với `mdeberta-v3` (chạy `fp32`) bị gần đầy VRAM, giảm `--train_bs 8` (hoặc giữ `16` với `max_length=128` đã tối ưu sẵn).
4. **Hết dung lượng ổ cứng Colab**: Code tự động xóa `checkpoint-*` trung gian và gọi `torch.cuda.empty_cache()` sau mỗi fold (trừ khi bạn bật `--keep_checkpoints`).
