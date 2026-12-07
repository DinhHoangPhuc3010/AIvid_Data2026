# TIKTOK SENTIMENT PIPELINE: Quy Trình Xây Dựng Bộ Dữ Liệu & Thực Nghiệm Phân Loại Cảm Xúc Bình Luận TikTok (3 Nhãn: Positive / Neutral / Negative)

> **Tài liệu định hướng thực thi (Master Playbook / Skill)** — Được thiết kế bám sát hoàn toàn phương pháp luận và quy trình thực nghiệm của bài báo **VerbaGuard** (`VERBAGUARD manu without au 1210 final.docx` & `APPENDIX 1210.docx`), chuyển dịch và chuẩn hóa cho bài toán **phân loại cảm xúc bình luận TikTok tiếng Việt (kèm code-mix Anh–Việt, teencode, emoji)** theo hệ **3 nhãn: `Positive`, `Neutral`, `Negative`**.

---

## 0. Tổng Quan Kiến Trúc & Nguyên Tắc Bất Biến

### 0.1. Sơ Đồ Quy Trình Tổng Thể (Tương đương Figure 1 trong VerbaGuard)

```mermaid
flowchart TD
    A["Raw TikTok Comments CSV<br/>(11 cột thô, chưa xử lý)"] --> B["STAGE 1: Tiền xử lý & Loại bỏ PII<br/>- Gỡ prefix &lt;nick&gt;’s comment:<br/>- Chuẩn hóa @mention -> [USER] (2 tầng an toàn)<br/>- Giữ lại Emoji, teencode, viết hoa, lặp chữ<br/>- Xóa cột PII & chuẩn hóa Unicode NFC<br/>- Khử trùng lặp (cid + normalized text)"]
    B --> C["Corpus Sạch Đã Tiền Xử Lý<br/>(Text-only + internal comment_id)"]
    
    C --> D["Lấy mẫu phân tầng ngẫu nhiên<br/>N = 2,000 bình luận"]
    D --> E["Chia 5 vòng không trùng lặp<br/>(5 rounds x 400 bình luận)"]
    E --> F["3 Annotator độc lập (Blinded)<br/>gán nhãn theo Annotation Guideline"]
    F --> G["Đánh giá đồng thuận sau mỗi vòng<br/>- Overall Krippendorff's alpha<br/>- One-vs-Rest alpha từng nhãn<br/>- Pairwise Cohen's kappa"]
    G --> H{"Phân tích bất đồng &<br/>Cập nhật Guideline?"}
    H -- "Vòng 1..4" --> E
    H -- "Sau vòng 5" --> I["Agreement Resolution<br/>(Majority Vote + Thảo luận đồng thuận)"]
    I --> J["Gold-Standard Annotation Set<br/>(N = 2,000, nhãn chuẩn con người)"]
    
    C --> K["Phần dữ liệu còn lại<br/>(N_total - 2,000)"]
    J --> L["STAGE 2B: Human-Guided LLM Calibration<br/>Chạy Open-Source LLM trên 2,000 mẫu chuẩn"]
    L --> M{"Accuracy >= 85%?"}
    M -- "Chưa đạt" --> N["Phân tích lỗi sai & Tinh chỉnh Prompt<br/>(Định nghĩa, luật biên, ví dụ, NER)"]
    N --> L
    M -- "Đạt (>= 85%)" --> O["Calibrated Annotation Prompt"]
    
    O --> P["STAGE 3: Gán nhãn quy mô lớn<br/>Output: &lt;norm_text&gt;|&lt;pos&gt;|&lt;neu&gt;|&lt;neg&gt;"]
    K --> P
    P --> Q["LLM-Annotated Dataset<br/>(Tách biệt hoàn toàn với Gold-Standard)"]
    
    Q --> R["STAGE 4: Thống kê & Thực nghiệm Benchmark<br/>- Stratified 5-Fold CV (72% train / 8% val / 20% test)<br/>- 4 nhóm mô hình: ML, DL, Transformer, LLM<br/>- Đánh giá trên cả LLM-Annotated & Gold-Standard<br/>- Đo Efficiency/Latency & Confusion Matrix"]
    J --> R
```

### 0.2. Các Nguyên Tắc Cốt Lõi Phải Tuân Thủ (Không Được Vi Phạm)
1. **Text-Only Classification (Phân loại chỉ dựa trên văn bản đơn lẻ)**: Tuyệt đối không đưa metadata người dùng (`user_id`, `user_nickname`, `digg_count`, `create_time`) hoặc lịch sử hội thoại (`reply_id`) vào đầu vào mô hình ở Stage 2–4. Nhãn phải được quyết định **chỉ dựa trên nội dung văn bản hiển thị trong từng bình luận**.
2. **Tách Biệt Nghiêm Ngặt Gold-Standard và LLM-Annotated**: Tập `Gold-Standard` ($N = 2,000$) dùng để hiệu chuẩn LLM và làm tập kiểm chứng chuẩn con người độc lập. **Không** gộp nhãn LLM vào đè lên tập Gold-Standard.
3. **Không Dùng LLM Gán Nhãn Làm Mô Hình So Sánh Công Bằng Ở Stage 4**: Mô hình LLM nào được dùng ở Stage 2–3 để gán nhãn (`Annotator LLM`) thì không được đưa vào bảng so sánh công bằng như một mô hình độc lập ở Stage 4 (giống nguyên tắc VerbaGuard loại `GPT-4o-mini` khỏi Stage 4).
4. **Bảo Toàn Tín Hiệu Cảm Xúc Tự Nhiên**: Không xóa emoji, không sửa lỗi chính tả teencode/slang, không chuyển toàn bộ sang chữ thường (`lowercase`) ở bước lưu corpus sạch (chỉ chuẩn hóa chữ thường khi chạy TF-IDF nếu cần), vì viết hoa (`QUÁ ĐỈNH`), lặp chữ (`hónggg`, `checkkk`), dấu câu (`!!!`, `:))`), và emoji (`😂😂😂`, `💔`) là tín hiệu phân biệt cảm xúc quan trọng.
5. **Thích Ứng Thực Tế Tiếng Việt + Mix**: Dữ liệu TikTok Việt Nam chứa tiếng Việt có dấu/không dấu, teencode, từ lóng Gen Z, emoji, và từ tiếng Anh xen kẽ (code-mix). Mọi bước tokenize, chuẩn hóa Unicode và chọn mô hình phải xử lý tốt đặc thù này.

---

## 1. STAGE 1: Thu Thập & Tiền Xử Lý Dữ Liệu Thô TikTok

### 1.1. Kết Quả Kiểm Kê Dữ Liệu Thô (`tiktok_comments3.csv`)
Qua khảo sát trực tiếp 66 dòng mẫu trong `tiktok_comments3.csv`, cấu trúc raw CSV gồm 11 cột:
`cid, text, create_time, digg_count, reply_id, reply_to_reply_id, reply_to_userid, reply_to_username, user_nickname, user_id, user_sec_uid`

Các dạng nhiễu đặc thù của TikTok đã phát hiện và cần xử lý triệt để:

| STT | Hiện tượng trong dữ liệu thô | Tần suất ở mẫu 66 dòng | Ví dụ thực tế từ `tiktok_comments3.csv` | Rủi ro nếu không xử lý |
| :-: | :--- | :---: | :--- | :--- |
| 1 | **Tiền tố `<user_nickname>’s comment:`** | 35/66 (53%) | `𝘕𝘨𝘰𝘤 𝘏𝘶𝘺𝘦𝘯𝘯’s comment: sao lúc tiếng Bắc...`<br>`Martin's wife’s comment: mũ kiểu gì đây` | Tên người dùng lọt vào nội dung bình luận, làm sai lệch độ dài, TF-IDF và rò rỉ PII. |
| 2 | **Bình luận rỗng sau khi bỏ tiền tố** | 1/66 | `Bảo Khanh☀️’s comment: ` (dòng 61) | Tạo dòng rỗng (`""`) gây lỗi tokenizer và nhiễu nhãn. |
| 3 | **Tag `@mention` chứa dấu cách, tiếng Việt, emoji** | 8/66 | `@chuối chấm mắm tôm😋 @ko ngờ đấy`<br>`@o l i v e 1`<br>`@Xibatcheo: Sắp có rồi ạ...`<br>`@Ah tệ quá 💔` | Regex thông thường (`@\w+`) sẽ cắt cụt, để lại rác tên như `[USER] chấm mắm tôm😋 @ko ngờ đấy`. |
| 4 | **Bình luận chỉ chứa `@tag` (Mention-only)** | 4/66 | `@người xấu` (dòng 3)<br>`@o l i v e 1` (dòng 44)<br>`@Ng Minh Tiến` (dòng 46)<br>`@chuối chấm mắm tôm😋 @ko ngờ đấy` (dòng 45) | Chỉ là hành động tag bạn bè vào xem video, không chứa nội dung biểu đạt cảm xúc (ngoại trừ trường hợp tag + chuỗi emoji cảm xúc như dòng 64). |
| 5 | **Bình luận chỉ có Emoji (Emoji-only)** | 21/66 (~31.8%) | `😂😂😂`, `🥰🥰🥰`, `😁😁😁`, `💖💖💖`, `💪💪💪` | Chiếm tỷ trọng rất lớn trên TikTok; nếu xóa emoji sẽ mất ~1/3 dữ liệu biểu đạt cảm xúc trực tiếp. |
| 6 | **Phông chữ Unicode cách điệu (Fancy Math Fonts)** | 3/66 | `𝘕𝘨𝘰𝘤 𝘏𝘶𝘺𝘦𝘯𝘯`, `𝓌𝒾𝓈𝒽`, `「𝘛𝘺𝘯𝘦𝘋」` | Nếu xuất hiện trong thân bình luận, tokenizer (như PhoBERT/XLM-R) sẽ tách thành `<unk>` nếu không chuẩn hóa ký tự toán học về ASCII/chữ thường. |
| 7 | **Trùng lặp spam / trả lời hàng loạt** | Nhiều | `Sắp có rồi ạ. Team đang sản xuất` (3 lần)<br>`😂😂😂` (5 lần), `hay v :))` (2 lần) | Làm phồng kích thước giả tạo và gây rò rỉ dữ liệu (data leakage) giữa train/val/test khi chia fold. |
| 8 | **Teencode, lặp âm, emoticon, code-mix** | Phổ biến | `vy`, `bây`, `tr ơi`, `ad`, `v`, `cx`, `h`, `t`, `xịt keo`, `hẹ hẹ hẹ`, `:))`, `kkkk`, `checkkk`, `cgi`, `AI` | Nếu dùng bộ sửa chính tả cứng nhắc sẽ làm mất sắc thái cảm xúc tự nhiên. |

### 1.2. Quy Trình Tiền Xử Lý Bắt Buộc (Theo Đúng Thứ Tự 8 Bước)

#### Bước 1.1 — Đọc dữ liệu & Khử trùng lặp theo ID (`cid`)
- Đọc CSV bằng encoding `utf-8-sig`.
- Ép `cid` về kiểu chuỗi (`str`) để tránh sai số làm tròn số nguyên 64-bit.
- Loại bỏ các dòng trùng `cid` (giữ bản ghi đầu tiên) và loại bỏ dòng có `text` bị `NaN`/rỗng.

#### Bước 1.2 — Gỡ Tiền Tố `<nickname>’s comment:`
- Lưu ý: Trên thực tế `user_nickname` có thể chứa dấu nháy đơn `'s` (ví dụ: `Martin's wife’s comment: mũ kiểu gì đây`), emoji, ký tự đặc biệt, hoặc dấu nháy cong `\u2019` (`’`) lẫn dấu nháy thẳng `'`.
- Quy tắc tách theo thứ tự ưu tiên:
  1. **Ưu tiên 1 (khớp cột `user_nickname`)**: Nếu `user_nickname` không rỗng và `text` bắt đầu bằng `f"{user_nickname}’s comment:"` hoặc `f"{user_nickname}'s comment:"`, cắt bỏ đúng tiền tố đó và `.lstrip()`.
  2. **Ưu tiên 2 (Regex fallback khi `user_nickname` lệch ký tự)**: Áp dụng regex không tham lam (non-greedy) ở đầu chuỗi:
     `^.+?[\u2019']s comment:\s*`
  3. Kiểm tra nếu `text` sau khi cắt bị rỗng $\rightarrow$ **Loại bỏ ngay**.

#### Bước 1.3 — Chuẩn Hóa Unicode Có Chọn Lọc
- **Không** dùng `NFKD` thô bạo lên toàn bộ văn bản nếu làm hỏng một số ký tự ghép, mà dùng **2 tầng**:
  1. **Chuyển đổi Mathematical Alphanumeric Symbols (`U+1D400`–`U+1D7FF`)**: Nếu trong phần nội dung bình luận có chữ kiểu (`𝒶𝒷𝒸`, `𝘕𝘨𝘰𝘤`, ...), ánh xạ từng ký tự trong dải này về ký tự Latin tương ứng (hoặc dùng `unicodedata.normalize('NFKC', ch)` chỉ cho các ký tự thuộc khối `Mathematical Alphanumeric Symbols`), **giữ nguyên emoji nguyên gốc**.
  2. **Chuẩn hóa `NFC`** (`unicodedata.normalize('NFC', text)`): Đảm bảo dấu tiếng Việt (dựng sẵn) đồng nhất giữa các thiết bị iOS/Android/Web.
- Chuẩn hóa khoảng trắng và xuống dòng: thay `\r\n`, `\n`, `\t` thành khoảng trắng đơn `" "`, thu gọn nhiều khoảng trắng liên tiếp thành 1 khoảng trắng, `.strip()`.

#### Bước 1.4 — Chính Sách Xử Lý `@mention` 2 Tầng (Chống Cắt Sai Tên TikTok)
> **Tại sao không dùng Regex/Heuristic đoán mù ở Stage 1?** Tên hiển thị TikTok (`nickname`) có thể chứa khoảng trắng, emoji và cả các cụm từ tiếng Việt thông thường (ví dụ `@chuối chấm mắm tôm😋 @ko ngờ đấy`, `@người xấu`, `@o l i v e 1`). Nếu cắt theo `@\w+` hoặc đoán theo quy luật chữ hoa ở Stage 1 rất dễ cắt cụt tên (tạo câu rác như `[USER] chấm mắm tôm😋`) hoặc xóa nhầm bình luận thật (`@ad ơi hay quá`).

Do đó, pipeline áp dụng chiến lược **2 tầng chính xác cao** (kèm tùy chọn `--tag_policy` trong code):
1. **Tầng 1 — Xử lý tất định ở Stage 1 (`--tag_policy safe`, mặc định)**:
   - **Thay thế chắc chắn 100%**: Thay cụm mở đầu `@<Tên>:` (có dấu hai chấm phân cách rõ, ví dụ `@Xibatcheo: Sắp có rồi ạ`) thành `[USER] `, và thay mọi `@<nickname>` / `@<username>` khớp chính xác với từ điển `user_nickname` & `reply_to_username` thu được từ metadata của toàn bộ các file raw CSV thành `[USER]`.
   - **Giữ nguyên các `@mention` chưa biết ranh giới**: Nếu không có trong từ điển metadata và không có dấu `:`, **giữ nguyên hoàn toàn** trong Stage 1 để không làm hỏng ngữ nghĩa câu. (Tùy chọn `--tag_policy keep_all` nếu muốn giữ nguyên 100% mọi `@`, hoặc `--tag_policy aggressive` nếu muốn lọc heuristic).
   - Chỉ loại bỏ ngay nếu sau khi thay các mention chắc chắn mà câu chỉ còn `[USER]` và dấu câu.
2. **Tầng 2 — Chuẩn hóa ngữ nghĩa ở Stage 2/3 (Con người & Calibrated LLM)**:
   - Annotator và LLM đọc toàn bộ câu chứa `@mention` còn lại, hiểu ngữ cảnh để phân biệt đâu là tên nick TikTok và đâu là nội dung bình luận (ví dụ `@SCULY h phải xem phim AI làm` $\rightarrow$ `[USER] h phải xem phim AI làm`).
   - Các bình luận chỉ thuần tag tên bạn bè không mang cảm xúc/emoji độc lập (ví dụ `@Ng Minh Tiến`, `@chuối chấm mắm tôm😋 @ko ngờ đấy`) được LLM chuẩn hóa về `[USER]` và gán nhãn **`Neutral`** (giống Rule 7 của VerbaGuard cho comment chỉ gồm tên riêng), hoặc tùy chọn lọc bỏ sau Stage 3 bằng cờ `--drop_tag_only_after_llm`.

#### Bước 1.5 — Chính Sách Giữ Emoji & Biểu Tượng Cảm Xúc
- **Giữ nguyên hoàn toàn Emoji** (ví dụ `😂`, `🥰`, `💔`, `😭`, `😡`) và Text Emoticons (`:))`, `:((`, `=))`, `:<`, `^^`).
- **Xử lý bình luận chỉ có Emoji (Emoji-only)**:
  - Theo yêu cầu: **GIỮ LẠI** bình luận emoji-only trong dataset (vì trên TikTok ~30% phản hồi là emoji mang cảm xúc `Positive` hoặc `Negative`/`Neutral` rõ rệt).
  - *Lưu ý cho bước thống kê & mô hình*: Cần tách riêng thống kê tỷ lệ `emoji-only` trong báo cáo mô tả dữ liệu (Dataset Analysis), vì độ dài theo "số từ chữ cái" của các dòng này có thể bằng 0 nếu không tính mỗi emoji là 1 token! Do đó khi đếm token bằng tokenizer xã hội (như `SoMaJo` hoặc tokenizer giữ emoji), mỗi emoji được tính là 1 token hợp lệ.

#### Bước 1.6 — Chuẩn Hóa URL, Hashtag & Ký Tự Rác
- Nếu xuất hiện URL (`http://...`, `https://...`, `www...`) $\rightarrow$ thay bằng `[URL]` hoặc xóa (khuyến nghị `[URL]` để giữ cấu trúc câu).
- Giữ nguyên hashtag (bỏ dấu `#` hoặc giữ nguyên `#keyword` nếu là từ mang nghĩa trong câu, không cắt mất nội dung).
- **Bảo toàn đặc trưng ngôn ngữ mạng xã hội** (theo đúng Section Stage 1 của VerbaGuard):
  - **GIỮ NGUYÊN**: teencode (`ko`, `k`, `đc`, `hok`, `cx`, `tr ơi`, `ad`, `vy`, `v`, `h`, `t`), từ lóng (`xịt keo`, `hẹ hẹ hẹ`, `over hợp`), từ chửi thề/cảm thán, chữ viết hoa (`QUÁ HAY`), lặp ký tự (`ơiii`, `checkkk`, `kkkk`), dấu câu lặp (`!!!`, `???`).

#### Bước 1.7 — Loại Bỏ Hoàn Toàn Các Cột PII
- **Xóa toàn bộ cột định danh cá nhân (PII)**: Loại bỏ `user_nickname`, `user_id`, `user_sec_uid`, `reply_to_userid`, `reply_to_username`, `reply_id`, `reply_to_reply_id`, `create_time`, `digg_count` khỏi file dữ liệu huấn luyện/gán nhãn. Chỉ giữ cột mã băm nội bộ `comment_id` (hash từ `cid`) để đối chiếu khi chia fold và phân tích lỗi.
- **Không chạy NER ẩn danh hóa thực thể (`[PERSON]`, `[ORG]`)**: Do dữ liệu bình luận TikTok tiếng Việt ngắn, nhiều teencode và viết hoa ngẫu hứng khiến bộ NER dễ nhận nhầm từ thông dụng thành tên riêng; vì vậy văn bản bình luận được giữ nguyên tự nhiên (ngoại trừ `[USER]` và `[URL]`).

#### Bước 1.8 — Khử Trùng Lặp Sau Chuẩn Hóa (Post-Cleaning Deduplication)
- Khử trùng lặp theo `clean_text` (giống VerbaGuard giảm `53,411 -> 35,684` sau khi loại trùng lặp crawl định kỳ và tin nhắn lặp lại của user).
- *Lưu ý thực tế với `emoji-only`*: Khi khử trùng lặp tuyệt đối theo `clean_text`, `😂😂😂` xuất hiện 5 lần sẽ rút còn 1 đại diện duy nhất — điều này **bảo vệ chặt chẽ chống data leakage** giữa train/val/test trong 5-fold CV và tránh làm lệch phân bố Gold-Standard!
- Tạo cột thống kê phụ (không đưa vào input model): `word_count`, `token_count`, `is_emoji_only`, `has_user_tag`.

---

## 2. STAGE 2: Định Nghĩa Nhãn, Xây Dựng Tập Gold-Standard & Hiệu Chuẩn LLM

### 2.1. Định Nghĩa Vận Hành 3 Nhãn (Tương đương Table 1 & Appendix B.3)

Mọi quyết định gán nhãn chỉ dựa trên **ý định giao tiếp chủ đạo (primary communicative intent)** và **bằng chứng văn bản quan sát được trong chính bình luận đó**, tuyệt đối không suy diễn ngữ cảnh video bên ngoài nếu không có trong text.

| Nhãn | Định nghĩa vận hành (Operational Definition) | Dấu hiệu ngôn ngữ & Emoji điển hình | Ví dụ minh họa (từ `tiktok_comments3.csv` & thực tế TikTok) |
| :--- | :--- | :--- | :--- |
| **Positive** | Bình luận thể hiện **cảm xúc tích cực, khen ngợi, yêu thích, ủng hộ, hào hứng, hài hước vui vẻ, biết ơn hoặc hài lòng** đối với nội dung, người sáng tạo, sản phẩm hoặc sự kiện được nhắc tới. | Khen (`hay`, `cuốn`, `đỉnh`, `xịn`, `dễ thương`), hóng/mong chờ tích cực (`hóng quá`, `ra p2 đi`), cười vui vẻ (`hay v :))`, `kkkk`, `hẹ hẹ`), emoji tích cực (`🥰`, `💖`, `❤️`, `😂` khi khen/hài hước, `👏`, `🔥`, `💪`). | • `hay v :))`<br>• `ê cũng cuốn đó`<br>• `Đợi quá Ad ơiii! 😊😊😊`<br>• `ra p2 đi tr ơi ngày nào t cx vào checkkk`<br>• `🥰🥰🥰`, `💖💖💖` |
| **Neutral** | Bình luận **cung cấp thông tin, hỏi đáp, quan sát khách quan, thảo luận trung tính, trích dẫn lại lời thoại, nhận xét không mang sắc thái khen/chê rõ rệt**, hoặc quá ngắn/mơ hồ không đủ bằng chứng tích cực hay tiêu cực. | Câu hỏi thông tin (`phần 2 có chưa?`, `là ai`), trả lời thông báo (`dự kiến mai ra phần 2 ạ`, `sắp có rồi ạ`), mô tả sự việc khách quan (`sao lúc tiếng Bắc, lúc tiếng nam vy`), trích dẫn lời thoại, emoji trung tính hoặc mơ hồ đứng một mình không rõ vui/cười mỉa. | • `Phần 2 có chưa Ad ?`<br>• `Dự kiến mai ra phần 2 ạ`<br>• `Là ai` / `ai là ai`<br>• `sao lúc tiếng Bắc, lúc tiếng nam vy`<br>• `Em toàn xem cgi ý :))` |
| **Negative** | Bình luận thể hiện **sự không hài lòng, chê bai, chỉ trích, thất vọng, tức giận, mỉa mai tiêu cực, chán nản, khó chịu, xúc phạm hoặc công kích** nhắm vào nội dung, chất lượng, nhân vật, sản phẩm hoặc cá nhân/nhóm. | Từ ngữ chê/phản đối (`tệ quá`, `xịt keo`, `nhảm`, `chán`, `phí thời gian`, `công nghiệp`), mỉa mai châm biếm có bằng chứng rõ (`kịch bản thời tiền sử 🥰`, `1 bộ phim 3 nhân vật và rất nhiều diễn viên diễn chung 1 vaii`), công kích cá nhân, toxic, emoji tiêu cực (`💔`, `🤮`, `😡`, `👎`, `🙄`, `🙂` mỉa mai). | • `[USER] tệ quá 💔`<br>• `coi xong xịt keo`<br>• `kịch bản thời tiền sử 🥰` *(mỉa mai kịch bản cũ kỹ)*<br>• `phí 1 phút cuộc đời`<br>• `làm nội dung rác quá` |

### 2.2. Bộ Quy Tắc Quyết Định Cốt Lõi (Annotation Rules — Chuyển thể từ Appendix B.4)

1. **Rule 1 — Đánh giá toàn bộ câu, không bắt từ khóa đơn lẻ**: Từ chửi thề/mạnh có thể xuất hiện trong cả 3 nhãn (ví dụ: *"vãi chưởng hay thực sự"* $\rightarrow$ `Positive`; *"ủa gì v trời"* $\rightarrow$ `Neutral`; *"làm ăn như cái đầu..."* $\rightarrow$ `Negative`).
2. **Rule 2 — Ưu tiên ý định giao tiếp chủ đạo (Dominant Intent)**:
   - Câu hỏi hóng tập tiếp theo nhưng mang sắc thái háo hức khen hay rõ rệt (*"p2 đâu đang cuốn 💔"*, *"ra p2 đi tr ơi ngày nào t cx vào checkkk"*) $\rightarrow$ **`Positive`** (kỳ vọng tích cực/khen cuốn).
   - Câu hỏi thuần túy tìm thông tin (*"Phần 2 có chưa Ad ?"*, *"Là ai"*) $\rightarrow$ **`Neutral`**.
3. **Rule 3 — Phân biệt Châm biếm / Mỉa mai (Sarcasm) với Khen ngợi thật**:
   - Trên TikTok rất hay dùng emoji tích cực (`🥰`, `😊`, `🙂`, `👏`) kèm câu chê/mỉa mai (ví dụ: `kịch bản thời tiền sử 🥰`, `1 bộ phim 3 nhân vật và rất nhiều diễn viên diễn chung 1 vaii 😊`, `p2 đâu🙂`).
   - **Quy tắc**: Khi phần chữ mang nghĩa chê bai/mỉa mai rõ ràng về mặt ngữ nghĩa, **ý nghĩa văn bản thắng emoji trang trí** $\rightarrow$ gán **`Negative`** (nếu chê/chỉ trích) hoặc **`Neutral`** (nếu chỉ nhận xét nửa đùa nửa thật chưa rõ chê). Chỉ kết luận mỉa mai khi có bằng chứng ngữ nghĩa rõ ngay trong câu.
4. **Rule 4 — Không đồng nhất viết hoa / lặp ký tự / dấu cảm thán với Negative**:
   - `QUÁ ĐỈNHHHH!!!` $\rightarrow$ `Positive`; `HỎI THẬT ĐÓ???` $\rightarrow$ `Neutral` (trừ khi nội dung từ ngữ mang nghĩa công kích/chê bai).
5. **Rule 5 — Xử lý bình luận hỗn hợp cảm xúc (Mixed Signals — Priority Rule)**:
   - Vừa khen nhẹ vừa chê nặng (*"ý tưởng được nhưng làm chán quá, xem xong xịt keo"*) $\rightarrow$ chọn sắc thái **chủ đạo** hoặc nghiêng về nhãn mạnh hơn đang chi phối kết luận của người nói.
   - Khen có điều kiện nhẹ nhưng tổng thể ủng hộ (*"hơi ngắn xíu mà cuốn nha"*) $\rightarrow$ **`Positive`**.
   - Nếu hai vế cân bằng thuần túy liệt kê ưu – nhược điểm khách quan (*"hình ảnh đẹp nhưng âm thanh hơi nhỏ"*) $\rightarrow$ **`Neutral`**.
6. **Rule 6 — Bình luận quá ngắn / Mơ hồ / Không đủ ngữ cảnh**:
   - Nếu chỉ là 1–2 từ rời rạc hoặc meme không đủ bằng chứng rõ ràng về khen hay chê $\rightarrow$ **Mặc định chọn `Neutral`** (nguyên tắc VerbaGuard: *"prefer neutral/less severe label when textual evidence is insufficient"*).
   - Bình luận **chỉ có Emoji**:
     - Emoji vui vẻ, yêu thích, tán thưởng rõ ràng (`🥰`, `❤️`, `💖`, `😍`, `🔥`, `👏`, `👍`, `😁`, `😊`, `💪`, `🤣`, `😂` đứng riêng biểu đạt vui/hài) $\rightarrow$ **`Positive`**.
     - Emoji buồn bã, phẫn nộ, chê bai rõ ràng (`😡`, `🤬`, `👎`, `🤮`, `💩`, `💔`, `🙄`) $\rightarrow$ **`Negative`**.
     - Emoji mơ hồ/không rõ sắc thái (`👀`, `🤔`, `😶`, `🙃`) $\rightarrow$ **`Neutral`**.
     - *Lưu ý cho `😂😂😂` đứng một mình*: Trong ngữ cảnh TikTok phổ thông, `😂` đa số thể hiện phản ứng vui/buồn cười tích cực (`Positive`), trừ khi đi kèm text mỉa mai. Cần thống nhất quy ước này ngay từ Round 1 để 3 annotator không bị lệch!
7. **Rule 7 — Không suy đoán bối cảnh ngoài văn bản**:
   - Annotator không tự bịa nội dung video gốc nếu comment không thể hiện. Ví dụ `Đang giọng bắc sang nam😌` hoặc `sao lúc tiếng Bắc, lúc tiếng nam vy` chỉ là quan sát/thắc mắc hiện tượng $\rightarrow$ **`Neutral`** (không suy diễn là kỳ thị hay chê bai nếu câu chữ không thể hiện ý chê).

### 2.3. Cây Quyết Định Gán Nhãn (Annotation Decision Tree — Tương đương Figure B.1)

```mermaid
flowchart TD
    Q1["Đọc toàn bộ bình luận (text + emoji).<br/>Có đủ thông tin để xác định thái độ/cảm xúc không?"]
    Q1 -- "Không (quá ngắn, chỉ tên riêng,<br/>chỉ [USER], emoji mơ hồ)" --> N1["NEUTRAL"]
    Q1 -- "Có" --> Q2["Mục đích chính có phải chỉ để<br/>hỏi thông tin, trả lời trung lập, trích dẫn,<br/>hoặc nhận xét khách quan không khen/chê?"]
    Q2 -- "Có" --> N2["NEUTRAL"]
    Q2 -- "Không" --> Q3["Văn bản có mang thái độ<br/>chê bai, chỉ trích, thất vọng, bực tức,<br/>xúc phạm hoặc mỉa mai tiêu cực rõ ràng?"]
    Q3 -- "Có (kể cả kèm emoji 😊/🥰 để mỉa mai)" --> Q4["Có phần khen nào mạnh hơn/chi phối<br/>toàn bộ bình luận không?"]
    Q4 -- "Không / Tiêu cực chi phối" --> NEG["NEGATIVE"]
    Q4 -- "Hai vế cân bằng ưu-nhược" --> N3["NEUTRAL"]
    Q4 -- "Khen áp đảo, chê chỉ phụ nhẹ" --> POS1["POSITIVE"]
    Q3 -- "Không" --> Q5["Văn bản hoặc emoji thể hiện sự khen ngợi,<br/>thích thú, ủng hộ, hào hứng, hài hước tích cực?"]
    Q5 -- "Có" --> POS2["POSITIVE"]
    Q5 -- "Không rõ" --> N4["NEUTRAL"]
```

### 2.4. Quy Trình 5 Vòng Xây Dựng Tập Gold-Standard ($N = 2,000$)

Thực hiện chính xác theo **Stage 2** của VerbaGuard:
1. **Lấy mẫu phân tầng (Stratified Random Sampling)**:
   - Chọn **2,000 bình luận** từ corpus sạch (nếu chưa có nhãn thô để phân tầng, phân tầng theo nhóm đặc trưng cấu trúc: độ dài `<10`, `10–20`, `>20` từ, nhóm `emoji-only`, nhóm có `[USER]`, và nhóm từ khóa/chủ đề để bảo đảm không thiên lệch về câu dễ).
   - Chia thành **5 tập con không trùng lặp**, mỗi tập **400 bình luận** (`Round 1` $\rightarrow$ `Round 5`).
2. **Tuyển chọn & Đào tạo 3 Annotator**:
   - 3 người thành thạo tiếng Việt, am hiểu văn hóa TikTok, teencode, meme mạng xã hội Việt Nam và tiếng Anh cơ bản.
   - Đọc kỹ Guideline + thực hành thảo luận thử trên ~30–50 mẫu ngoài tập 2,000 trước khi vào Round 1.
3. **Gán nhãn độc lập & Che mù (Blinded Independent Annotation)**:
   - Ở mỗi vòng (400 câu), cả 3 annotator làm việc độc lập, **không được xem** nhãn của nhau và **không được xem** dự đoán của bất kỳ LLM nào.
   - Mỗi bình luận chỉ chọn duy nhất 1 nhãn (`Positive`, `Neutral`, hoặc `Negative`).
4. **Đo lường Đồng thuận (IAA) sau mỗi vòng**:
   - Tính **Overall Krippendorff’s $\alpha$** (nominal scale).
   - Tính **Class-specific Krippendorff’s $\alpha$ (One-vs-Rest)** cho từng nhãn (`Positive α`, `Neutral α`, `Negative α`) để phát hiện nhãn biên nào đang gây nhiễu nhất.
   - Tính **Pairwise Cohen’s $\kappa$** cho 3 cặp `(A1-A2, A1-A3, A2-A3)` và trung bình `Average κ`.
   - Mục tiêu ngưỡng tin cậy ở Round 5: **Krippendorff’s $\alpha \ge 0.80$** (VerbaGuard đạt `0.7998` ở Round 1 và tăng lên `0.8631` ở Round 5).
5. **Phân tích bất đồng & Tinh chỉnh Guideline sau mỗi vòng (Round 1 $\rightarrow$ 4)**:
   - Gom tất cả các câu có bất đồng (`!= 3/3`), phân nhóm nguyên nhân (ví dụ: *Câu quá ngắn/emoji-only*, *Mỉa mai kèm emoji tích cực*, *Câu hỏi hóng vs hỏi thuần túy*, *Teencode/lóng mới*, *Cảm xúc lẫn lộn*).
   - Bổ sung ví dụ biên và làm rõ luật vào Guideline trước khi sang vòng 400 câu tiếp theo (**không** sửa hồi tố kết quả vòng cũ trước khi tính IAA vòng mới).
6. **Agreement Resolution (Sau khi hoàn tất 5 vòng)**:
   - Các câu 2/3 đồng thuận theo đa số (`Majority Vote`) được lấy làm nhãn sơ bộ nếu không trái Guideline cuối cùng.
   - Các câu bất đồng hoàn toàn (1-1-1) hoặc câu biên khó mà đa số chưa chắc chắn sẽ được cả nhóm thảo luận tập thể dựa trên Guideline bản cuối để chốt nhãn.
   - Đầu ra: **`gold_standard_2000.csv`** (2,000 mẫu chuẩn con người).

### 2.5. Quy Trình Human-Guided LLM Calibration (Hiệu Chuẩn LLM)

- **Lựa chọn Open-Source LLM Miễn Phí & Dễ Triển Khai cho Calibration/Annotation**:
  - Khuyến nghị hàng đầu (hỗ trợ tiếng Việt + teencode + tuân thủ format pipe `|` xuất sắc, chạy miễn phí trên Google Colab L4/T4 qua `vLLM` / `Transformers 4-bit` hoặc local `Ollama`):
    - **Ưu tiên 1**: **`Qwen/Qwen2.5-14B-Instruct`** (hoặc **`Qwen/Qwen2.5-7B-Instruct`** nếu giới hạn VRAM $\le 16\text{GB}$ T4 với `AWQ`/`BNB 4-bit`).
    - **Ưu tiên 2**: **`meta-llama/Llama-3.1-8B-Instruct`** hoặc **`google/gemma-2-9b-it`** (rất mạnh tiếng Việt).
  - *Lưu ý*: Chạy với `temperature = 0.0` (hoặc `0.1`), `do_sample = False` để đảm bảo tính tái lập (reproducibility) và chuẩn đầu ra.
- **Vòng lặp Calibration trên 2,000 mẫu Gold-Standard**:
  1. Chạy Annotator LLM trên toàn bộ 2,000 bình luận của `gold_standard_2000.csv` (dùng bản chưa chuẩn hóa NER hoặc bản sạch sau Bước 1.6 để LLM vừa thực hiện chuẩn hóa NER vừa gán nhãn).
  2. Lấy nhãn dự đoán có xác suất cao nhất ($\arg\max(P_{\text{pos}}, P_{\text{neu}}, P_{\text{neg}})$) so với nhãn chuẩn của `gold_standard_2000.csv`.
  3. Tính **Agreement Accuracy** (và kiểm tra thêm Macro-F1 để tránh lệch về lớp đa số `Neutral`).
  4. **Ngưỡng đạt chuẩn (theo VerbaGuard)**: **Agreement Accuracy $\ge 85\%$** (VerbaGuard đạt `87.5%`).
  5. Nếu `< 85%`: Lấy các mẫu LLM đoán sai, nhóm theo lỗi sai hệ thống (ví dụ: hiểu nhầm mỉa mai tiếng Việt, hiểu nhầm teencode `xịt keo`, gán sai emoji), bổ sung luật & ví dụ few-shot vào prompt rồi chạy lại trên 2,000 mẫu cho tới khi đạt $\ge 85\%$.

### 2.6. Template Calibrated LLM Annotation Prompt (Chuyển thể từ Appendix B.7)

```text
You are an expert Vietnamese & multilingual social-media annotation assistant for classifying TikTok comments.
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
- Replace any remaining @mention (including multi-word or emoji TikTok display names) with: [USER]
- If the ENTIRE comment is only friend tag(s) with no sentiment text or standalone reaction emojis, normalize to "[USER]" and classify as NEUTRAL (0.00|1.00|0.00).
- Do NOT replace general proper nouns/names with [PERSON] or [ORG]; preserve original wording.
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
POSITIVE
User: hay v :))
Assistant: |0.95|0.05|0.00

User: Đợi quá Ad ơiii! 😊😊😊
Assistant: |0.95|0.05|0.00

User: ra p2 đi tr ơi ngày nào t cx vào checkkk
Assistant: |0.90|0.10|0.00

User: 🥰🥰🥰
Assistant: |0.95|0.05|0.00

NEUTRAL
User: Phần 2 có chưa Ad ?
Assistant: |0.05|0.95|0.00

User: Dự kiến mai ra phần 2 ạ
Assistant: |0.05|0.95|0.00

User: sao lúc tiếng Bắc, lúc tiếng nam vy
Assistant: |0.00|0.95|0.05

NEGATIVE
User: [USER] tệ quá 💔
Assistant: |0.00|0.05|0.95

User: coi xong xịt keo
Assistant: |0.05|0.10|0.85

User: kịch bản thời tiền sử 🥰
Assistant: |0.00|0.10|0.90

ENTITY NORMALIZATION
User: @SCULY h phải xem phim AI làm
Assistant: [USER] h phải xem phim AI làm|0.05|0.90|0.05

User: @chuối chấm mắm tôm😋 @ko ngờ đấy
Assistant: [USER]|0.00|1.00|0.00

========================
COMMENT TO CLASSIFY
========================
{{message}}
```

---

## 3. STAGE 3: Xây Dựng Bộ Dữ Liệu Hoàn Chỉnh & Thống Kê Mô Tả

### 3.1. Gán Nhãn Quy Mô Lớn & Kiểm Soát Chất Lượng Đầu Ra LLM
1. Chạy **Calibrated Prompt** trên toàn bộ `N_total - 2,000` bình luận còn lại.
2. **Parser kiểm lỗi tự động (Post-Processing Validator)**:
   - Kiểm tra đúng 4 trường phân tách bằng `|`.
   - Kiểm tra 3 xác suất hợp lệ trong `[0, 1]` và `abs(sum - 1.0) <= 0.02` (tự động re-normalize nếu lệch làm tròn nhỏ; retry tối đa 3 lần nếu LLM lỗi format).
   - Gán `label = argmax(pos_prob, neu_prob, neg_prob)`.
   - Nếu `normalized_sentence` khác rỗng $\rightarrow$ cập nhật `text_norm`, ngược lại giữ nguyên `clean_text`.
   - Khử trùng lặp lần cuối nếu bước chuẩn hóa `[USER]` làm 2 câu trùng nhau (chú ý không để trùng giữa `LLM-Annotated` và `Gold-Standard`).
3. Lưu 2 file tách biệt và 1 file tổng hợp:
   - `gold_standard_2000.csv` (2,000 mẫu nhãn con người)
   - `llm_annotated_dataset.csv` ($N - 2,000$ mẫu nhãn LLM)
   - `tiktok_sentiment_full.csv` (Toàn bộ corpus kết hợp để thống kê tổng quan)

### 3.2. Bộ Bảng & Biểu Đồ Thống Kê Bắt Buộc (Khớp Table 3, Table 4, Figure 2)

1. **Bảng Phân Bố Nhãn (Table 3 equivalent)**:
   - Thống kê số lượng & tỷ lệ `%` của `Positive`, `Neutral`, `Negative`, `Total` trên từng tập: `LLM-Annotated Dataset`, `Gold-Standard Annotation Set`, và `Full Dataset`.
   - Kiểm tra mức độ mất cân bằng lớp (`class imbalance`) để làm căn cứ dùng **Macro-F1** làm metric chính.
2. **Thống Kê Token Cấp Corpus (Table 4 equivalent)**:
   - Dùng tokenizer độc lập với subword của model huấn luyện (theo VerbaGuard dùng `SoMaJo 2.5.0`; với tiếng Việt có thể dùng **song song** `SoMaJo` hoặc regex word-emoji tokenizer + `underthesea`/`pyvi` word-segmentation để báo cáo minh bạch cả token theo âm tiết/từ social và từ ghép tiếng Việt).
   - Báo cáo đầy đủ 6 chỉ số: `Total tokens`, `Mean tokens/comment`, `Median tokens/comment`, `Minimum`, `Maximum`, `Standard deviation`.
3. **Phân Tích Độ Dài Bình Luận (Figure 2 equivalent)**:
   - Chia bin theo số từ/token: `<10`, `10–20`, `21–30`, `31–50`, `>50` (cộng thêm thống kê tỷ lệ `emoji-only`).
   - Vẽ 2 biểu đồ con:
     - **Figure 2(a)**: Phân bố độ dài toàn corpus (%).
     - **Figure 2(b)**: Cơ cấu độ dài theo từng lớp (`Positive`, `Neutral`, `Negative`).

---

## 4. STAGE 4: Thực Nghiệm Mô Hình & Phân Tích Lỗi (Theo Sát Section Experiments & Appendix A)

### 4.1. Danh Sách 4 Nhóm Mô Hình Benchmark (Tối Ưu Cho Tiếng Việt + Code-Mix)

| Nhóm | Mô hình | Vai trò / Lý do chọn (Map theo VerbaGuard) | Ghi chú triển khai |
| :--- | :--- | :--- | :--- |
| **1. Traditional ML** *(TF-IDF)* | • `Complement Naive Bayes` (CNB)<br>• `Logistic Regression` (LR)<br>• `Linear SVM` | Giữ nguyên 100% 3 mô hình baseline truyền thống của VerbaGuard. | `TfidfVectorizer` (word n-gram `(1,2)` + char/emoji-aware token pattern `r'(?u)\b\w+\b|[\U00010000-\U0010ffff]'` để không làm mất emoji!). |
| **2. Deep Learning** *(PyTorch)* | • `BiLSTM`<br>• `TextCNN`<br>• `CNN-BiLSTM` | Giữ nguyên 100% 3 kiến trúc DL của VerbaGuard. | Word/token vocabulary xây từ train fold + giữ emoji tokens; đánh giá tốc độ & F1 trên CPU/GPU. |
| **3. Pre-trained Transformer Encoders** *(Hugging Face)* | • `vinai/phobert-base-v2` *(PhoBERT-v2)*<br>• `uitnlp/visobert` *(ViSoBERT)*<br>• `microsoft/mdeberta-v3-base` *(mDeBERTa-v3)*<br>• `xlm-roberta-base` *(XLM-RoBERTa)*<br>• `bert-base-multilingual-cased` *(mBERT)*<br>• `distilbert-base-multilingual-cased` *(mDistilBERT)* | Thay thế các encoder thuần Anh (`DeBERTa-v3-en`, `DistilBERT-en`, `MiniLM-en`) bằng bộ encoder mạnh nhất cho tiếng Việt & code-mix, vẫn giữ `XLM-R` và `mBERT` để đối chiếu trực tiếp với VerbaGuard. | **PhoBERT-v2 bắt buộc tách từ** bằng `pyvi` hoặc `underthesea` (`word_tokenize(..., format="text")`) trước khi tokenize! `ViSoBERT`, `mDeBERTa-v3`, `XLM-R`, `mBERT`, `mDistilBERT` dùng text chuẩn trực tiếp (rất hợp emoji & code-mix). |
| **4. Open-Source LLMs** *(Zero-shot & Few-shot)* | • `Qwen/Qwen2.5-7B-Instruct` *(nếu không dùng làm Annotator)*<br>• `mistralai/Mistral-7B-Instruct-v0.3`<br>• `microsoft/Phi-3.5-mini-instruct`<br>• `meta-llama/Llama-3.1-8B-Instruct` *(hoặc `Viet-Mistral/Vistral-7B-Chat`)* | Đánh giá khả năng zero-shot & few-shot của các LLM mã nguồn mở miễn phí trên Gold-Standard ($N = 2,000$). | Đảm bảo **tách biệt** với model LLM đã dùng để gán nhãn ở Stage 2–3 (ví dụ: nếu Stage 2–3 dùng `Qwen2.5-14B-Instruct` hoặc `Gemma-2-9b-it`, thì Stage 4 benchmark `Qwen2.5-7B-Instruct`, `Phi-3.5-mini-instruct`, `Mistral-7B-Instruct-v0.3`, `Vistral-7B-Chat`). |

### 4.2. Giao Thức Chia Dữ Liệu & Siêu Tham Số Huấn Luyện

1. **Stratified 5-Fold Cross-Validation** trên `LLM-Annotated Dataset`:
   - Trong mỗi fold: giữ **20%** làm `Test partition`; lấy **80%** còn lại làm `Development partition`, từ đó tách **10%** của Dev làm `Validation partition`.
   - Tỷ lệ thực tế mỗi fold: **72% Train / 8% Validation / 20% Test**.
   - **Bắt buộc**: Lưu chỉ số fold cố định (`fold_0..4`) để **tất cả** mô hình ML, DL, Transformer chạy trên **cùng một bộ chia dữ liệu**.
   - Tập `Test` tuyệt đối không tham gia chọn mô hình hay tuning.
2. **Đánh giá trên `Gold-Standard Annotation Set` ($N = 2,000$)**:
   - Đánh giá các mô hình đã train (hoặc ensemble/tổng hợp qua 5 fold checkpoints trên `Gold-Standard`) + đánh giá Zero-shot / Few-shot LLMs trực tiếp trên toàn bộ 2,000 mẫu `Gold-Standard` (tái lập đúng cấu trúc Table 5 và Table A.1 của VerbaGuard).
3. **Siêu tham số chuẩn cho Transformer Encoders** (theo đúng Section Experimental Setup của VerbaGuard):
   - `epochs`: **3**
   - `train_batch_size`: **16**
   - `eval_batch_size`: **32**
   - `learning_rate`: **`2e-5`**
   - `weight_decay`: **0.01**
   - `warmup_ratio`: **0.1**
   - `optimizer`: **`AdamW`**
   - `early_stopping` + lưu best checkpoint theo **`Validation Macro-F1`**
   - `random_seed`: Cố định (ví dụ `42`) để tái lập kết quả.
   - `max_length`: `128` hoặc `256` (đủ bao phủ >99% comment TikTok ngắn, tối ưu VRAM T4 16GB).

### 4.3. Hệ Thống Chỉ Số Đánh Giá & Bảng Biểu Báo Cáo (Reproducibility Checklist)

Để báo cáo kết quả tương đương hoàn toàn với paper VerbaGuard, cần xuất đủ các bảng và biểu đồ sau:

- [ ] **Table 1 & Appendix B.3–B.7**: Định nghĩa 3 nhãn, quy tắc biên, cây quyết định, và prompt chuẩn hóa cuối cùng.
- [ ] **Table 2 (Inter-Annotator Agreement)**: `Krippendorff's α` tổng thể, `One-vs-Rest α` (`Positive`, `Neutral`, `Negative`), và `Pairwise Cohen's κ` (`A1-A2`, `A1-A3`, `A2-A3`, `Average`) qua 5 vòng (`Round 1 -> Round 5`), kèm bảng tổng hợp các nhóm nguyên nhân bất đồng (tương đương Appendix B.6).
- [ ] **LLM Calibration Log**: Độ chính xác khớp giữa Annotator LLM và Gold-Standard qua từng phiên bản prompt (chỉ dừng khi đạt **$\ge 85\%$**).
- [ ] **Table 3 & Table 4 & Figure 2**: Phân bố nhãn 3 lớp, thống kê token cấp corpus, biểu đồ phân bố độ dài bình luận tổng & theo lớp.
- [ ] **Table 5 (Main Benchmark Results)**: So sánh toàn bộ mô hình trên **cả 2 tập** (`LLM-Annotated 5-Fold` và `Gold-Standard N=2,000`) với các cột:
  - `Accuracy`, `Macro-Precision`, `Macro-Recall`, **`Macro-F1`** (metric chính), `Macro ROC-AUC`, `Macro PR-AUC`.
- [ ] **Table A.1 (Per-Class Performance)**: `Precision`, `Recall`, `F1-score` chi tiết cho từng nhãn (`Positive`, `Neutral`, `Negative`) của mọi mô hình trên cả 2 tập.
- [ ] **Table A.2 (Performance by Comment Length)**: `Macro-F1` theo từng khoảng độ dài (`<10`, `10–20`, `21–30`, `31–50` từ) + đánh giá bổ sung nhóm `emoji-only` (đặc thù TikTok).
- [ ] **Figure A.1 (5-Fold Consistency)**: Biểu đồ độ ổn định qua 5 fold của mô hình tốt nhất (ví dụ `ViSoBERT` / `PhoBERT-v2` / `mDeBERTa-v3`) gồm `Macro-P`, `Macro-R`, `Macro-F1`, `ROC-AUC`, `PR-AUC`.
- [ ] **Table 6 & Table 7 (Computational & Inference Efficiency)**:
  - `Training Time (s)`
  - `Test Prediction Time (s)`
  - `Inference Speed (ms/sample)`
  - `Single-Comment Latency (ms)` + `Latency Std. (ms)` (đo tuần tự từng comment ở batch=1)
  - `Model Load Time (s)` (đặc biệt cho các LLM zero-shot/few-shot).
- [ ] **Figure 3 (Error Analysis & Confusion Matrix)**:
  - `Figure 3(a)`: Ma trận nhầm lẫn số lượng tuyệt đối (Aggregated 5-fold Confusion Matrix) của mô hình tốt nhất.
  - `Figure 3(b)`: Ma trận nhầm lẫn chuẩn hóa theo hàng (Row-normalized `%`).
  - **Phân tích lỗi định tính (Qualitative Error Analysis)**: Thống kê các cặp nhầm lẫn phổ biến nhất (ví dụ: `Positive <-> Neutral` ở câu hỏi hóng/câu ngắn, `Negative <-> Neutral` ở câu mỉa mai kèm emoji `🥰`, `Positive <-> Negative` ở câu mỉa mai hoặc teencode lạ).

---

## 5. Cấu Trúc Thư Mục Thực Thi Đề Xuất

Khi bắt tay vào code và chạy thực nghiệm, tổ chức thư mục trong workspace theo đúng các giai đoạn:

```text
final/
├── TIKTOK_SENTIMENT_PIPELINE.md        # Tài liệu pipeline chuẩn này
├── data/
│   ├── raw/                            # Các file CSV thô TikTok (tiktok_comments*.csv)
│   ├── processed/
│   │   ├── clean_comments.csv          # Output Stage 1 (đã bỏ PII, prefix, mention-only, dedup)
│   │   └── corpus_stats.json           # Output Table 4 & Figure 2 data
│   ├── annotation/
│   │   ├── sample_2000_rounds/         # 5 file round_1..5.csv (400 dòng/vòng)
│   │   ├── iaa_metrics.csv             # Output Table 2 (alpha & kappa từng vòng)
│   │   ├── gold_standard_2000.csv      # Gold-Standard Set (N = 2,000)
│   │   ├── calibration_logs/           # Log accuracy các phiên bản prompt (>=85%)
│   │   └── llm_annotated_dataset.csv   # Dataset gán nhãn bởi LLM (N - 2,000)
│   └── splits/
│       └── folds_5_stratified.csv      # Chỉ số chia 5-fold cố định (72/8/20)
├── src/
│   ├── 01_preprocess_tiktok.py         # Stage 1: Cleaning, [USER], emoji, Unicode, PII removal, dedup
│   ├── 02_sample_and_iaa.py            # Stage 2: Stratified 2000 sample + Krippendorff alpha & Cohen kappa
│   ├── 03_llm_calibrate_annotate.py    # Stage 2B & 3: Calibration >=85% + Full LLM annotation
│   ├── 04_corpus_analysis.py           # Stage 3: Table 3, Table 4, Figure 2
│   ├── 05_train_ml_dl.py               # Stage 4: CNB, LR, LinearSVM, BiLSTM, TextCNN, CNN-BiLSTM
│   ├── 06_train_transformers.py        # Stage 4: PhoBERT-v2, ViSoBERT, mDeBERTa-v3, XLM-R, mBERT, mDistilBERT
│   ├── 07_eval_opensource_llms.py      # Stage 4: Zero-shot & Few-shot LLM benchmark trên Gold-Standard
│   └── 08_error_analysis_plots.py      # Stage 4: Table 5-7, A.1-A.2, Figure 3, Figure A.1
└── results/
    ├── tables/                         # CSV/Markdown xuất sẵn Table 2..7, A.1..A.2
    └── figures/                        # PNG/PDF Figure 2, Figure 3, Figure A.1
```

---

## 6. Danh Sách Kiểm Tra Trước Khi Chạy Từng Bước (Execution Guardrails)

- [ ] **Trước Stage 1**: Xác nhận đã đọc hết toàn bộ các file CSV thô, kiểm tra format tên cột (`cid`, `text`, `user_nickname`, ...) có đồng nhất giữa các file không.
- [ ] **Sau Stage 1**: Kiểm tra ngẫu nhiên ít nhất 100 dòng từ `clean_comments.csv` đối chiếu với raw CSV để đảm bảo: (1) không còn sót `’s comment:`, (2) không còn PII, (3) không còn câu chỉ có `@tag`, (4) emoji và teencode được giữ nguyên vẹn.
- [ ] **Trong Stage 2**: Đảm bảo 3 annotator không xem kết quả của nhau và không dùng LLM gợi ý trong suốt 5 vòng; chỉ mở thảo luận sửa Guideline **sau khi** đã tính xong Krippendorff's $\alpha$ của vòng đó.
- [ ] **Trong Calibration**: Ghi lại rõ model ID, quantization (nếu có), `temperature=0`, version prompt, và `Agreement Accuracy` đạt $\ge 85\%$.
- [ ] **Trong Stage 4**: Đảm bảo `PhoBERT-v2` được word-segment đúng (`pyvi`/`underthesea`), TF-IDF không làm rơi emoji, và toàn bộ model dùng chung file `folds_5_stratified.csv` khi báo cáo so sánh.
