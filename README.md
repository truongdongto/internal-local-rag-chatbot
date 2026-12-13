# Internal Chatbot — RAG Pipeline

Chatbot hỏi-đáp nội bộ dựa trên **RAG (Retrieval-Augmented Generation)**:

- Nạp tài liệu công ty ở nhiều định dạng: PDF (kể cả PDF scan), Word, PowerPoint, Excel/CSV, HTML/URL, Markdown, TXT và ảnh.
- Trả lời câu hỏi **chỉ** dựa trên nội dung đã nạp, kèm trích dẫn nguồn (tên file, số trang, mục) được gắn tự động.

Mặc định **mọi thứ chạy trên máy local**: ingest, OCR, embedding, vector DB, reranking và cả LLM sinh câu trả lời (Qwen `qwen3.5:4b` qua [Ollama](https://ollama.com)). Tài liệu và câu hỏi không rời khỏi máy.

- **Generator**: sinh câu trả lời (`LLM_PROVIDER` / `LLM_MODEL`, mặc định `ollama` / `qwen3.5:4b`). `LLM_LOCAL_ONLY=true` chặn mọi provider API, cho mọi vai trò (generator, viết lại câu hỏi, fallback, judge).
- **Judge (LLM-as-judge)**: chấm câu trả lời bằng một LLM thứ hai. **Tắt mặc định** (`JUDGE_ENABLED=false`); khi tắt, câu trả lời chỉ có điểm heuristic.

Provider hỗ trợ: Ollama local, endpoint tương thích OpenAI (LM Studio, vLLM… trên localhost được coi là local; Groq, DeepSeek… là API), và các API OpenRouter, OpenAI, Anthropic Claude, Google Gemini (chỉ dùng được khi `LLM_LOCAL_ONLY=false`).

Có **web UI (Gradio)** tại `http://localhost:8000/ui` để nạp tài liệu, hỏi đáp và xem kết quả chấm điểm.

---

## 1. Kiến trúc

```
 file / URL
    │
    ▼
┌───────────────────────── INGESTION (pipeline/ingestion) ─────────────────────────┐
│ Docling: PDF (text layer + layout + TableFormer), DOCX, PPTX, XLSX, CSV, MD, ảnh │
│ OCR EasyOCR (vi+en): trang scan, vùng bitmap trong PDF, ảnh trong DOCX/PPTX/XLSX │
│ trafilatura: lấy nội dung chính của trang web (bỏ menu, footer, quảng cáo)       │
│ Dedup theo sha256: file không đổi → bỏ qua; file đổi → thay phiên bản cũ         │
└───────────────────────────────────────┬──────────────────────────────────────────┘
                                        ▼
┌────────────────────────── CHUNKING (pipeline/chunking.py) ───────────────────────┐
│ Child ≤ 256 token thật (HybridChunker, theo heading/đoạn/bảng; bảng → Markdown,  │
│ bảng dài tách theo hàng và lặp lại header) → đơn vị tìm kiếm                     │
│ Parent ≤ 1024 token (gom child cùng mục) → ngữ cảnh gửi cho LLM                   │
│ Mỗi chunk có page_start/page_end và heading_path                                 │
└───────────────────────────────────────┬──────────────────────────────────────────┘
                                        ▼
┌─────────── EMBEDDING + INDEX (pipeline/embeddings.py, sparse.py, storage.py) ────┐
│ Dense: Qwen3-Embedding-0.6B, 1024 chiều; câu hỏi kèm chỉ dẫn riêng cho bài toán  │
│ Text được embed = "Tiêu đề tài liệu > mục > tiểu mục" + nội dung chunk           │
│ Sparse: BM25 hiểu tiếng Việt (giữ dấu, thêm bigram âm tiết), IDF tính ở server   │
│ Qdrant: collection `rag_chunks` (dense HNSW, bản int8 trong RAM + vector gốc     │
│         float16 trên đĩa, sparse BM25),                                          │
│         `rag_parents`, `rag_documents`                                           │
└───────────────────────────────────────┬──────────────────────────────────────────┘
                                        ▼
  QUERY (mỗi request /query hoặc /query/stream)
   1. InputGuardrails     chặn SQL/script/command/prompt injection
   2. QueryOptimizer      viết lại câu follow-up thành câu độc lập, tách câu hỏi nhiều ý (LLM, temp 0)
   3. Qdrant hybrid       dense + BM25 prefetch → RRF ngay trên server, mọi sub-query trong 1 request
   4. Reranker            Qwen3-Reranker-0.6B (đa ngôn ngữ, có chỉ dẫn; điểm = xác suất "yes");
                          thứ tự cuối = kết hợp hạng của reranker với hạng của tìm kiếm hybrid
   5. Relevance gate      điểm rerank cao nhất < RERANK_MIN_SCORE → "không tìm thấy", không gọi LLM
   6. ContextBuilder      gom theo parent, lấy parent theo batch, đóng gói theo ngân sách token
   7. LLMGenerator        mặc định Qwen local qua Ollama (API chỉ khi LLM_LOCAL_ONLY=false); nhận kèm các lượt hội thoại
                          trước (bộ nhớ hội thoại); trả về một lần hoặc stream từng token
   8. OutputGuardrails → gắn nguồn tự động → AuditLog
   9. LLM-as-judge         (tắt mặc định, JUDGE_ENABLED) chấm faithfulness / relevance / completeness so với context
  10. Feedback 👍/👎        người dùng chấm từng câu trả lời → data/feedback.jsonl, so sánh với judge
```

| Layer        | File                                         | Vai trò |
| ------------ | -------------------------------------------- | ------- |
| Ingestion    | `pipeline/ingestion/` (`converter.py`, `ocr.py`, `web.py`, `formats.py`, `service.py`) | Chuyển mọi định dạng sang `DoclingDocument`, OCR, dedup, job nền |
| Chunking     | `pipeline/chunking.py`                       | Parent/child theo cấu trúc tài liệu, đếm token bằng tokenizer thật |
| Embedding    | `pipeline/embeddings.py`, `pipeline/sparse.py` | Vector dense (SentenceTransformer) + vector sparse BM25 |
| Storage      | `pipeline/storage.py`                        | `QdrantStore`: collections, upsert/xoá theo tài liệu, hybrid search |
| Retrieval    | `pipeline/retrieval.py`                      | `QueryOptimizer`, `HybridRetriever`, `Reranker`, `ContextBuilder` |
| LLM          | `pipeline/llm_providers.py`, `pipeline/llm_generation.py` | Factory model theo provider + fallback; prompt & sinh câu trả lời |
| Guardrails   | `pipeline/guardrails.py`                     | Kiểm tra input/output, đánh giá, audit log |
| Evaluation   | `pipeline/judge.py`                          | `LLMJudge` (LLM-as-judge), `JudgeRunner` (sync / nền, lưu kết quả gần đây) |
| Feedback     | `pipeline/feedback.py`                       | Lưu 👍/👎, thống kê mức hài lòng và độ khớp với judge |
| Orchestrator | `pipeline/orchestrator.py`                   | `ChatbotPipeline` nối toàn bộ luồng |
| API          | `main.py`                                    | FastAPI |

### Định dạng hỗ trợ

| Định dạng | Cách xử lý |
| --- | --- |
| `.pdf` | Lớp text gốc + phân tích layout + bảng (TableFormer). Trang scan hoặc vùng ảnh được OCR tự động; chữ trong hình được OCR và chèn ngay sau hình |
| `.docx` | Heading, đoạn, danh sách, bảng (giữ cấu trúc Markdown); ảnh nhúng được OCR |
| `.pptx`, `.xlsx`, `.csv` | Slide, sheet và bảng; ảnh trong slide được OCR |
| `.html`, `.htm`, URL | Chỉ lấy nội dung chính; URL trỏ tới PDF/DOCX được tải về và xử lý như file |
| `.md`, `.txt` | Theo cấu trúc heading Markdown |
| `.png`, `.jpg`, `.tiff`, `.bmp`, `.webp` | OCR |
| `.doc`, `.odt`, `.rtf`, `.ppt`, `.xls` | Chỉ khi có LibreOffice (`soffice`): chuyển sang định dạng mới rồi xử lý |

---

## 2. Cài đặt

### 2.1. Yêu cầu

- Python 3.10–3.12
- Docker (chạy Qdrant)
- [Ollama](https://ollama.com) để chạy LLM local: mở ứng dụng Ollama rồi `ollama pull qwen3.5:4b` (~3,3 GB)
- RAM khuyến nghị ≥ 16 GB (embedding + reranker + Docling + LLM local)

> **Intel Mac (x86_64):** torch tối đa là 2.2.2. `requirements.txt` đã có marker theo nền tảng: torch 2.2.2, numpy<2, và docling 2.73.x (vì `docling-parse` ≥ 5 không có wheel cho Intel Mac).

### 2.2. Cài môi trường

```bash
conda activate chatbot_env            # hoặc: python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Tải trước toàn bộ model (embedding, reranker, Docling, EasyOCR) để sau đó chạy offline
python scripts/download_models.py

# Vector DB
docker compose up -d qdrant
curl http://localhost:6333/readyz     # "all shards are ready"; dashboard: http://localhost:6333/dashboard

# LLM local (Ollama)
ollama pull qwen3.5:4b
ollama list                           # model phải có trong danh sách
```

Khi khởi động, server kiểm tra Ollama và model: nếu Ollama chưa chạy hoặc model chưa được tải, log ghi rõ cách sửa; nếu ổn, model được nạp sẵn vào RAM ở chế độ nền (`OLLAMA_PRELOAD`).

### 2.3. Cấu hình (`.env`)

Xem đầy đủ trong `.env.example`. Các biến quan trọng:

| Nhóm | Biến | Mặc định | Ghi chú |
| --- | --- | --- | --- |
| LLM | `LLM_PROVIDER` / `LLM_MODEL` | `ollama` / **bắt buộc** | generator mặc định, ví dụ `qwen3.5:4b` |
| | `LLM_LOCAL_ONLY` | false (`.env.example`: true) | true = chỉ cho dùng provider local (Ollama, hoặc server tương thích OpenAI trên localhost); provider API bị từ chối ở mọi vai trò |
| | `OLLAMA_THINK` | `false` | chế độ "suy nghĩ" của model lai như Qwen3.5: `false` / `true` / `low` / `medium` / `high` / trống = mặc định của model. Trên CPU, bật suy nghĩ làm mỗi câu trả lời chậm thêm vài phút |
| | `OLLAMA_NUM_CTX` / `OLLAMA_KEEP_ALIVE` / `OLLAMA_PRELOAD` | 8192 / `30m` / true | cửa sổ context của model (phải chứa đủ prompt + câu trả lời, nếu không Ollama âm thầm cắt phần đầu prompt; server cảnh báo khi cấu hình không đủ) / thời gian giữ model trong RAM / nạp sẵn model khi khởi động |
| | `JUDGE_ENABLED` | false | bật/tắt hẳn LLM-as-judge. Khi tắt: không gọi LLM judge, `judge_mode` của request bị bỏ qua, web UI ẩn tuỳ chọn judge |
| | `JUDGE_PROVIDER` / `JUDGE_MODEL` | `LLM_PROVIDER` / **bắt buộc khi bật judge** | judge; phải khác model generator, không tự lấy model của generator |
| | `JUDGE_MODE` | `async` | chế độ mặc định khi bật judge: `off` / `async` / `sync` |
| | `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY` | trống | có key thì provider đó được bật |
| | `OPENAI_MODEL`, `OPENROUTER_MODEL`, `ANTHROPIC_MODEL`, `GEMINI_MODEL` | | model mặc định khi request chỉ chọn provider |
| | `OPENAI_COMPATIBLE_BASE_URL` (+ `_API_KEY`, `_MODEL`) | | Groq, DeepSeek, vLLM, LM Studio… |
| | `LLM_FALLBACK_PROVIDER` / `LLM_FALLBACK_MODEL` | trống | danh sách model dự phòng (phân tách bằng dấu phẩy), lần lượt được thử khi generator lỗi (429, timeout…); không bao giờ dùng model judge |
| | `LLM_MAX_TOKENS` | 1024 | giới hạn token đầu ra mỗi câu trả lời. Model suy luận (API, hoặc Ollama khi bật `OLLAMA_THINK`) tiêu một phần cho việc "suy nghĩ" trước khi trả lời: cần khoảng 8000, đặt nhỏ quá thì câu trả lời bị cắt |
| | `LLM_REASONING_EFFORT` | trống | `low` / `medium` / `high` cho model API có chế độ suy luận (OpenRouter, OpenAI o-series / gpt-5); Ollama dùng `OLLAMA_THINK` |
| | `LLM_CONTEXT_MAX_TOKENS` | 3000 | ngân sách token cho context đưa vào prompt. Trên CPU, model local đọc khoảng 60 token prompt/giây: mỗi 1000 token context thêm khoảng 15 giây trước khi có chữ đầu tiên |
| | `QUERY_REWRITE_MODEL` / `QUERY_REWRITE_MAX_TOKENS` | model generator / 1024 | viết lại câu hỏi nối tiếp; model suy luận (reasoning) cần ngân sách token lớn, nếu không sẽ trả về rỗng |
| | `CHAT_HISTORY_TURNS` / `CHAT_HISTORY_MAX_TOKENS` | 3 / 1500 | bộ nhớ hội thoại: số lượt hỏi–đáp gần nhất đưa cho generator và ngân sách token của chúng (0 = tắt) |
| Feedback | `FEEDBACK_PATH` | `./data/feedback.jsonl` | nơi lưu 👍/👎 |
| UI | `UI_ENABLED` / `UI_PATH` | true / `/ui` | web UI Gradio gắn vào server API |
| Ingest | `OCR_ENGINE` / `OCR_LANGS` | `easyocr` / `vi,en` | cũng hỗ trợ `tesseract` (cần `brew install tesseract-lang`) và `rapidocr` |
| | `OCR_FORCE_FULL_PAGE` | false | bật nếu PDF có lớp text lỗi |
| | `TABLE_MODE` | accurate | `fast` cho tốc độ cao hơn |
| | `AUTO_INGEST_ON_START`, `INGEST_PATHS`, `INGEST_URLS` | | file và/hoặc thư mục, phân tách bằng dấu phẩy |
| Chunking | `CHILD_MAX_TOKENS` / `PARENT_MAX_TOKENS` | 256 / 1024 | |
| Embedding | `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | Qwen3-Embedding-0.6B / 1024 | đổi model hoặc số chiều thì phải index lại (dùng `QDRANT_COLLECTION_PREFIX` mới) |
| | `EMBEDDING_QUERY_INSTRUCTION` | chỉ dẫn cho tài liệu nội bộ | chỉ dẫn gắn vào câu hỏi trước khi embed (model có hỗ trợ chỉ dẫn như Qwen3); viết bằng tiếng Anh; đổi không cần index lại |
| Qdrant | `QDRANT_ON_DISK_VECTORS` / `QDRANT_VECTOR_DATATYPE` | true / float16 | vector gốc nằm trên đĩa dạng float16; bản int8 để tìm kiếm vẫn trong RAM. Chỉ áp dụng khi tạo collection mới |
| Qdrant | `QDRANT_URL` | `http://localhost:6333` | để trống thì dùng chế độ nhúng `QDRANT_PATH` (chỉ cho dev) |
| Retrieval | `RERANKER_MODEL`, `RERANK_CANDIDATES`, `TOP_K_RESULTS`, `RERANK_MIN_SCORE` | Qwen3-Reranker-0.6B, 8, 8, 0.1 | `BAAI/bge-reranker-v2-m3` vẫn dùng được và nhanh hơn khoảng 5 lần trên CPU |
| | `RERANKER_MAX_LENGTH` / `RERANKER_INSTRUCTION` | 512 / trống | độ dài tối đa mỗi cặp (câu hỏi, đoạn); chỉ dẫn cho Qwen3-Reranker (trống = dùng `EMBEDDING_QUERY_INSTRUCTION`) |
| | `RERANK_FUSION_WEIGHT` / `RERANK_FUSION_K` | 0.5 / 5 | thứ tự cuối = `w/(k + hạng rerank) + (1−w)/(k + hạng hybrid)`: đoạn mà tìm kiếm hybrid xếp đầu không bị reranker đẩy mất; `w = 1` = chỉ theo reranker |

### 2.4. Chạy server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/health
```

Mở web UI tại **http://localhost:8000/ui**; tài liệu API ở http://localhost:8000/docs.

Nếu `AUTO_INGEST_ON_START=true`, các đường dẫn trong `INGEST_PATHS` (ví dụ `./documents`) được nạp trong **luồng nền**: API sẵn sàng ngay, và file không đổi sẽ được bỏ qua.

---

## 3. Web UI (Gradio)

Mở **http://localhost:8000/ui** sau khi chạy server. Giao diện bằng tiếng Anh, gồm 3 tab:

| Tab | Chức năng |
| --- | --- |
| **Conversation** | Chỉ có khung chat giữa người dùng và LLM generator. Câu trả lời **hiện dần theo từng token** (trước đó hiện trạng thái: đang tìm, đang xếp hạng, đang sinh). Khi xong, câu trả lời được thay bằng bản hoàn chỉnh kèm nguồn (file · `p.` số trang · `§` mục). Các lượt hỏi–đáp trước được đưa cho LLM nên câu hỏi nối tiếp ("còn trường hợp kia thì sao?") được hiểu đúng. Dưới mỗi câu trả lời có 👍 / 👎 và nút cờ để chọn lỗi cụ thể (*Incorrect*, *Incomplete*, *Missed information*, *Wrong sources*). |
| **Documents** | Tải lên một hoặc nhiều file (PDF, DOCX, PPTX, XLSX, CSV, HTML, MD, TXT, ảnh) hoặc nhập URL rồi bấm *Process documents*; theo dõi kết quả xử lý từng file. Bảng *Knowledge base* liệt kê tài liệu hiện có. Có thể chọn nhiều tài liệu để xoá cùng lúc. |
| **Details** | Thông tin chi tiết dạng JSON: câu trả lời gần nhất (câu hỏi sau khi viết lại, các đoạn context và điểm rerank, model generator, token, thời gian ra token đầu tiên, số lượt hội thoại đã dùng, kết quả judge, thời gian từng bước), cấu hình LLM (generator / judge / query rewriter / provider / fallback), các lần chấm của judge, **feedback của người dùng** (tỉ lệ hài lòng, lý do, độ khớp giữa người dùng và judge), trạng thái hệ thống. Nút *Export all details as JSON* tải toàn bộ về một file `.json`. Phần *Generation settings* cho phép đổi provider/model của generator và chế độ judge trong phiên trình duyệt. |

Ở chế độ judge `async`, câu trả lời hiện ngay; kết quả judge được cập nhật vào tab Details khi chấm xong.

---

## 4. Sử dụng API

### 4.1. Nạp tài liệu

```bash
# Một hoặc nhiều file bất kỳ định dạng hỗ trợ → chạy nền, trả về job_id
curl -X POST http://localhost:8000/ingest/file \
  -F "files=@/path/to/So_tay_nhan_vien.docx" -F "files=@/path/to/Quy_che_scan.pdf"

# Theo dõi job
curl http://localhost:8000/ingest/jobs/<job_id>

# Chạy đồng bộ (file nhỏ); force=true để index lại dù nội dung không đổi
curl -X POST "http://localhost:8000/ingest/file?wait=true" -F "files=@notes.md"

# Trang web hoặc tài liệu qua URL
curl -X POST http://localhost:8000/ingest/url -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/internal-policy", "wait": true}'

# Danh sách / xoá tài liệu
curl http://localhost:8000/documents
curl -X DELETE http://localhost:8000/documents/<doc_id>
```

Các endpoint cũ `/ingest/pdf`, `/ingest/docx`, `/ingest/html?url=` vẫn hoạt động (đồng bộ, giữ nguyên dạng response).

### 4.2. Hỏi đáp

```bash
# Dùng provider/model mặc định trong .env
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Nhân viên được nghỉ phép bao nhiêu ngày mỗi năm?", "user_id": "employee_001"}'

# Chọn LLM cho riêng câu hỏi này
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Nhân viên được nghỉ phép bao nhiêu ngày mỗi năm?",
       "provider": "anthropic", "model": "claude-haiku-5-5"}'

# Câu hỏi follow-up kèm lịch sử hội thoại
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Còn sau 10 năm làm việc thì sao?",
       "conversation_history": [
         {"role": "user", "content": "Nhân viên được nghỉ phép bao nhiêu ngày mỗi năm?"},
         {"role": "assistant", "content": "Nhân viên được nghỉ 12 ngày phép mỗi năm."}]}'

# Các provider đã cấu hình (không bao giờ trả API key)
curl http://localhost:8000/llm/providers
```

`execution_details` trong response có `provider`, `model`, `queries` (sau khi viết lại), `best_rerank_score`, `history_messages` (số tin nhắn hội thoại đưa cho LLM), `usage` (token), và `timings_ms` cho từng bước (`rewrite_ms`, `embed_ms`, `vector_search_ms`, `rerank_ms`, `context_ms`, `llm_ms`, `total_ms`). Response cũng có `response_id`, dùng để gửi feedback.

**Bộ nhớ hội thoại:** `conversation_history` được dùng hai lần: để viết lại câu hỏi nối tiếp thành câu độc lập trước khi tìm kiếm, và (tối đa `CHAT_HISTORY_TURNS` lượt gần nhất, trong `CHAT_HISTORY_MAX_TOKENS` token) đưa cho LLM như các lượt chat trước. Danh sách nguồn và các câu báo lỗi bị loại khỏi lịch sử. LLM chỉ dùng lịch sử để hiểu câu hỏi; mọi dữ kiện vẫn phải đến từ context hiện tại. Server không lưu phiên: client gửi lịch sử theo mỗi request (web UI tự làm việc này).

**Streaming (Server-Sent Events):**

```bash
curl -N -X POST http://localhost:8000/query/stream -H "Content-Type: application/json" \
  -d '{"question": "Nhân viên được nghỉ phép bao nhiêu ngày mỗi năm?"}'
# event: status  data: {"stage": "retrieval", "message": "Searching the knowledge base…"}
# event: status  data: {"stage": "generation", ...}
# event: token   data: {"text": "Nhân viên"}          ← lặp lại cho tới hết câu trả lời
# event: final   data: {<QueryResponse đầy đủ>}       ← luôn là sự kiện cuối
```

Sự kiện `final` chứa câu trả lời đã qua output guardrails và có danh sách nguồn: client nên hiển thị nó thay cho phần text đã stream.

### 4.3. Feedback của người dùng

```bash
# 👎 kèm lý do (response_id lấy từ /query hoặc /query/stream)
curl -X POST http://localhost:8000/feedback -H "Content-Type: application/json" \
  -d '{"response_id": "<response_id>", "rating": "down", "reason": "incomplete", "comment": "thiếu mức cho quản lý"}'

# Tổng hợp: tỉ lệ hài lòng, lý do, theo model, độ khớp với LLM judge
curl http://localhost:8000/feedback
```

`rating`: `up` | `down` | `cleared` (bỏ chấm). Server giữ khoảng `RESPONSE_CACHE_SIZE` câu trả lời gần nhất trong bộ nhớ; với câu trả lời cũ hơn (hoặc sau khi khởi động lại), gửi thêm `question` và `answer`. Mỗi lượt bấm được ghi vào `FEEDBACK_PATH`; thống kê chỉ dùng lượt chấm mới nhất của mỗi câu trả lời. Chỉ số `judge_agreement` cho biết judge đồng ý với người dùng tới đâu: `judge_pass_user_down` cao nghĩa là judge đang quá dễ dãi.

### 4.4. Đánh giá chất lượng câu trả lời (LLM-as-judge)

> **Tắt mặc định** (`JUDGE_ENABLED=false`) để mọi thứ chạy local. Phần dưới đây chỉ áp dụng khi đặt `JUDGE_ENABLED=true` và cấu hình `JUDGE_MODEL`.

Mỗi câu trả lời do LLM sinh ra được một LLM "giám khảo" chấm lại, dựa trên **đúng context** mà generator đã nhận:

| Tiêu chí | Ý nghĩa |
| --- | --- |
| `faithfulness` | mọi khẳng định trong câu trả lời đều có trong context (không bịa) |
| `answer_relevance` | câu trả lời đúng trọng tâm câu hỏi |
| `completeness` | dùng đủ thông tin cần thiết có trong context |
| `missed_answer` | trả lời "không tìm thấy" trong khi context có đáp án |

Điểm 1–5 được quy về 0–1. Kết quả `pass` khi faithfulness ≥ 4, relevance ≥ 3 và không phải `missed_answer`. `overall_quality_score` = 0,5·faithfulness + 0,3·relevance + 0,2·completeness.

```bash
# Chấm ngay (chờ thêm một lượt gọi LLM)
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Nhân viên được nghỉ phép bao nhiêu ngày?", "judge_mode": "sync"}'

# Mặc định (async): response có evaluation.evaluation_id, kết quả lấy sau
curl http://localhost:8000/evaluations/<evaluation_id>

# Tổng hợp: pass rate, điểm trung bình, số câu "missed answer", danh sách gần đây
curl http://localhost:8000/evaluations
```

Kết quả chấm cũng được ghi vào `chatbot_audit.log` (dòng `JUDGE {...}` dạng JSON).
Judge luôn là **một LLM riêng**: phải đặt `JUDGE_MODEL`, và nếu thiếu thì không chấm, response sẽ ghi rõ lý do. Nếu một request chọn generator trùng model với judge, kết quả được đánh dấu `self_evaluation: true` (tự đánh giá, dễ thiên lệch). `GET /llm/providers` cho biết model nào đang giữ vai trò nào.

### 4.5. Khác

```bash
curl http://localhost:8000/status            # trạng thái, thống kê Qdrant, cấu hình
curl -X POST http://localhost:8000/admin/clear-db
```

---

## 5. Kiểm thử

```bash
pytest                    # unit test nhanh: sparse, LLM providers, streaming, feedback, Qdrant, API, UI
pytest -m integration     # end-to-end với model thật: Docling, EasyOCR, embedding, reranker trên tài liệu mẫu tự sinh
```

---

## 6. Lưu ý và hạn chế

- **Bảo mật khi dùng API:** câu hỏi và context trích từ tài liệu nội bộ được gửi tới nhà cung cấp API, cả cho generator lẫn judge. Cấu hình mặc định (Ollama, `LLM_LOCAL_ONLY=true`) không gửi gì ra ngoài.
- **Tốc độ của LLM local trên CPU:** Ollama trên Mac Intel chỉ chạy bằng CPU (không dùng GPU AMD). Với `qwen3.5:4b` trên i9-9880H: đọc prompt khoảng 60 token/giây, sinh khoảng 6 token/giây. Một câu hỏi mất khoảng 1–3 phút (chữ đầu tiên sau khoảng 1 phút), chậm hơn nhiều khi máy nóng và CPU bị hạ xung. Muốn nhanh hơn thì giảm `LLM_CONTEXT_MAX_TOKENS` (2000 vẫn trả lời đúng bộ câu hỏi thử). `qwen3.5:2b` chỉ nhanh hơn khoảng 1,5 lần nhưng hay sai ở câu hỏi cần tra số liệu chi tiết, nên không khuyến nghị.
- **Streaming và guardrails:** token được gửi tới người dùng trước khi qua output guardrails; bản cuối (sự kiện `final`) mới là bản đã lọc. Nếu cần chặn tuyệt đối trước khi hiển thị, dùng `/query` thay vì `/query/stream`.
- **Model suy luận và giới hạn token:** nếu model dùng hết `LLM_MAX_TOKENS` khi đang suy luận, câu trả lời bị cắt sẽ kèm cảnh báo ⚠️; nếu chưa kịp viết gì, chatbot báo rõ là hết giới hạn token (không trả lời "không tìm thấy"). Tab Details hiện `finish_reason`, `truncated` và `reasoning_tokens` để kiểm tra.
- **Hỏi tiếng Việt về tài liệu tiếng Anh:** tìm kiếm xuyên ngôn ngữ yếu với thuật ngữ chuyên biệt. Ví dụ "Ai là tác giả liên hệ của bài báo GraphGPO?" không tìm được đoạn ghi "Correspondence to" (nằm ngoài top 40), trong khi "Tác giả liên hệ (corresponding author) của bài báo GraphGPO là ai?" tìm được ở hạng 3. Khi hỏi tiếng Việt, hãy kèm thuật ngữ tiếng Anh của tài liệu nếu biết. Muốn khắc phục triệt để, cần dịch câu hỏi sang ngôn ngữ của tài liệu (thêm một lượt gọi LLM) hoặc dùng model embedding lớn hơn.
- **Bộ nhớ hội thoại:** server không lưu phiên. Web UI giữ lịch sử trong tab trình duyệt (mất khi tải lại trang), và chỉ vài lượt gần nhất được đưa cho LLM; chưa có tóm tắt hội thoại dài.
- **Chi phí của LLM-as-judge (khi bật):** mỗi câu trả lời tốn thêm một lượt gọi model judge, với context dài tương đương generator. Có thể giảm `JUDGE_SAMPLE_RATE` hoặc đặt `JUDGE_ENABLED=false`. Kết quả chấm chỉ lưu trong bộ nhớ (mất khi khởi động lại) và trong audit log.
