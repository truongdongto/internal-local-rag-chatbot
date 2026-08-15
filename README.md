# Internal Chatbot — RAG Pipeline chạy Local

Chatbot hỏi-đáp nội bộ dựa trên kỹ thuật **RAG (Retrieval-Augmented Generation)**, cho phép nạp tài liệu công ty (PDF, Word, trang HTML) và trả lời câu hỏi dựa **hoàn toàn** trên nội dung đã nạp, kèm trích dẫn nguồn (tên file + số trang) tự động. Toàn bộ pipeline — embedding, reranking, sinh câu trả lời — chạy hoàn toàn trên máy local, không gọi API bên ngoài.

---

## 1. Kiến trúc tổng quan

```
                         ┌──────────────────────────────────────────┐
                         │              INGESTION                   │
                         │  pdf_loader / word_loader / html_loader  │
                         │   (PyMuPDF, unstructured, BeautifulSoup) │
                         └───────────────────┬───────────────────---┘
                                             │ documents (content + metadata)
                                             ▼
                         ┌──────────────────────────────────────────┐
                         │            CHUNKING (Parent-Child)       │
                         │   Parent chunk (~1000 token) → context   │
                         │   Child chunk  (~100 token)  → search    │
                         └───────────────────┬───────────────────---┘
                                             │
                                             ▼
                         ┌──────────────────────────────────────────┐
                         │                EMBEDDING                 │
                         │   SentenceTransformer (local model)      │
                         └───────────────────┬───────────────────---┘
                                             │
                                             ▼
                         ┌──────────────────────────────────────────┐
                         │                 STORAGE                  │
                         │  ChromaDB (vector: child chunks)         │
                         │  Redis    (parent chunks + quan hệ       │
                         │            child → parent)               │
                         └───────────────────┬───────────────────---┘
                                             │
        ┌────────────────────────────────────┴─────────────────────────────────────┐
        │                         QUERY TIME (mỗi request /query)                  │
        │                                                                          │
        │  1. InputGuardrails      → chặn SQL/script/command/prompt injection      │
        │  2. QueryOptimizer       → viết lại câu hỏi follow-up thành câu hỏi độc  │
        │                             lập, tách câu hỏi ghép nhiều ý (Ollama LLM)  │
        │  3. HybridRetriever      → Dense search (Chroma) + Sparse search (BM25)  │
        │                             rồi merge kết quả                            │
        │  4. Reranker             → xếp hạng lại bằng BGE cross-encoder           │
        │                             (BAAI/bge-reranker-large)                    │
        │  5. ContextFetcher       → lấy parent chunk tương ứng từ Redis           │
        │  6. LLMGenerator         → sinh câu trả lời bằng LLM local (Ollama)      │
        │  7. Gắn nguồn tự động    → tên file + số trang lấy từ metadata của       │
        │                             child chunk, KHÔNG do LLM tự chèn            │
        │  8. OutputGuardrails     → redact thông tin nhạy cảm (password, API key…)│
        │  9. ResponseEvaluator    → chấm điểm relevance / confidence /            │
        │                             truth-boundness                              │
        │ 10. AuditLog             → ghi log toàn bộ tương tác                     │
        └──────────────────────────────────────────────────────────────────────────┘
```



### Các thành phần chính

```
internal-local-rag-chatbot/
  ├── main.py
  ├── .env
  ├── README.md
  ├── requirements.txt
  ├── documents/
  ├── pipeline              
  │   ├── __init__.py
  │   ├── chunking.py
  │   ├── embeddings.py
  │   ├── guardrails.py
  │   ├── html_loader.py
  │   ├── llm_generation.py
  │   ├── orchestrator.py
  │   ├── pdf_loader.py
  │   ├── retrieval.py
  │   ├── storage.py
  │   └── word_loader.py
  └── config.py
```


| Layer        | File                                                | Vai trò                                                                                                               |
| ------------ | --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Ingestion    | `pdf_loader.py`, `word_loader.py`, `html_loader.py` | Trích xuất văn bản từ PDF/DOCX/HTML, kèm metadata (tên file, số trang)                                                |
| Chunking     | `chunking.py`                                       | Chiến lược **Parent-Child**: child chunk nhỏ để tìm kiếm chính xác, parent chunk lớn để LLM có đủ ngữ cảnh trả lời    |
| Embedding    | `embeddings.py`                                     | `LocalEmbeddingService` — dùng SentenceTransformer, tự động fallback sang hash-vector nếu model không tải được        |
| Storage      | `storage.py`                                        | `VectorDatabaseManager` — ChromaDB lưu vector của child chunk, Redis lưu nội dung parent chunk + quan hệ child→parent |
| Retrieval    | `retrieval.py`                                      | `QueryOptimizer`, `HybridRetriever` (Dense + BM25), `Reranker` (BGE), `ContextFetcher`                                |
| Generation   | `llm_generation.py`                                 | `PromptConstructor` (dựng prompt + trích dẫn), `LLMGenerator` (Ollama), `ResponsePostProcessor`                       |
| Guardrails   | `guardrails.py`                                     | `InputGuardrails`, `OutputGuardrails`, `ResponseEvaluator`, `AuditLog`                                                |
| Orchestrator | `orchestrator.py`                                   | `ChatbotPipeline` — nối toàn bộ luồng ingest & query                                                                  |
| API          | `main.py`                                           | FastAPI với các endpoint REST                                                                                         |


---



## 2. Ưu điểm khi chạy Local

- **Bảo mật dữ liệu nội bộ**: tài liệu công ty (chính sách, hợp đồng, số liệu tài chính...) không rời khỏi hạ tầng nội bộ, không gửi qua API bên thứ ba — phù hợp với dữ liệu nhạy cảm/bảo mật.
- **Không phát sinh chi phí theo token**: embedding (SentenceTransformer), reranking (BGE cross-encoder) và sinh câu trả lời (Ollama) đều chạy trên phần cứng sẵn có, không tính phí theo lượt gọi API.
- **Không phụ thuộc kết nối mạng ngoài**: hệ thống vẫn hoạt động khi không có internet, phù hợp môi trường có yêu cầu tuân thủ nghiêm ngặt.
- **Kiểm soát toàn bộ vòng đời dữ liệu**: tự quản lý index (ChromaDB), tự quản lý bản ghi (Redis), dễ dàng xóa/backup/audit mà không phụ thuộc nhà cung cấp thứ ba.
- **Tùy biến mô hình tự do**: có thể đổi model LLM/embedding/reranker theo phần cứng sẵn có (GPU/CPU/Apple Silicon) mà không bị giới hạn bởi API provider.
- **Guardrail + Audit log nội bộ**: toàn bộ input/output đều được kiểm tra và ghi log cục bộ, thuận tiện cho việc rà soát tuân thủ nội bộ.

---



## 3. Cài đặt & Thực thi truy vấn



### 3.1. Yêu cầu hệ thống

- Python 3.10+
- [Ollama](https://ollama.com) đã cài và đang chạy (`ollama serve`)
- Redis server đang chạy (`redis-server`)
- (Khuyến nghị) GPU/Apple Silicon để tăng tốc embedding & reranking



### 3.2. Cài đặt môi trường

```bash
# Tạo virtual environment
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# Cài dependencies
pip install -r requirements.txt

# Kéo model LLM về Ollama (ví dụ: mistral)
ollama pull mistral
ollama pull qwen2.5           # nếu dùng model riêng cho query optimization

# Khởi động Redis (nếu chưa chạy sẵn)
redis-server --daemonize yes
```



### 3.3. Cấu hình (`.env` hoặc biến môi trường tương ứng `config.py`)

```bash
# LLM Configuration
export LLM_MODEL=qwen2.5:3b-instruct-q4_K_M
export LLM_FOR_OPTIMIZATION=qwen2.5:3b-instruct-q4_K_M
export LLM_NUM_GPU=1

# Embedding Model
export EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B

# Vector Database
export VECTOR_DB_TYPE=chroma
export CHROMA_PERSIST_DIR=./data/chroma_db

# Retrieval
export TOP_K_RESULTS=5
export SIMILARITY_THRESHOLD=0.5

# Guardrails
export MAX_INPUT_LENGTH=5000
export MAX_OUTPUT_LENGTH=5000

# Auto-ingest
export INGEST_PDF_PATHS=example1.pdf,example2.pdf
export INGEST_DOCX_PATHS=example1.docx
export INGEST_HTML_PATHS=example1.html
export INGEST_URLS=fb.com/example_user
```



### 3.4. Khởi động server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Kiểm tra server đã sẵn sàng:

```bash
curl http://localhost:8000/health
```



### 3.5. Nạp tài liệu (Ingestion)

**Nạp file PDF:**

```bash
curl -X POST http://localhost:8000/ingest/pdf \
  -F "file=@/path/to/HR_Policy.pdf"
```

**Nạp file Word (.docx):**

```bash
curl -X POST http://localhost:8000/ingest/docx \
  -F "file=@/path/to/Employee_Handbook.docx"
```

**Nạp trang HTML từ URL:**

```bash
curl -X POST "http://localhost:8000/ingest/html?url=https://example.com/internal-policy"
```



### 3.6. Đặt câu hỏi (Query)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
        "question": "Nhân viên được nghỉ phép bao nhiêu ngày mỗi năm?",
        "user_id": "employee_001"
      }'
```

**Kèm lịch sử hội thoại (câu hỏi follow-up):**

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
        "question": "Còn sau 3 năm làm việc thì sao?",
        "conversation_history": [
          {"role": "user", "content": "Nhân viên được nghỉ phép bao nhiêu ngày mỗi năm?"},
          {"role": "assistant", "content": "Nhân viên được nghỉ 12 ngày phép mỗi năm."}
        ],
        "user_id": "employee_001"
      }'
```



### 3.7. Các endpoint khác

```bash
# Xem trạng thái pipeline & thống kê vector DB
curl http://localhost:8000/status

# Xóa toàn bộ vector database (admin)
curl -X POST http://localhost:8000/admin/clear-db
```

---



## 4. Nhược điểm cần cải thiện

- **Độ trễ cao hơn so với API cloud**: mỗi truy vấn phải chạy tuần tự qua nhiều bước nặng (query optimization, dense+sparse search, rerank bằng cross-encoder ~560M tham số, sinh câu trả lời) hoàn toàn trên phần cứng local — nếu không có GPU, thời gian phản hồi có thể khá chậm.
- **Chất lượng LLM local còn giới hạn**: các model chạy qua Ollama (Mistral, Qwen...) thường yếu hơn các model thương mại lớn (GPT-4, Claude...) về khả năng suy luận phức tạp và tuân thủ hướng dẫn dài.
- **Chưa hỗ trợ PDF dạng scan (ảnh)**: `PDFTextLoader` bỏ qua các PDF không có lớp text (scanned), cần tích hợp thêm OCR để xử lý các tài liệu này.
- **Quản lý tài nguyên bộ nhớ**: việc load đồng thời embedding model, reranker model và LLM local đòi hỏi RAM/VRAM đáng kể; chạy nhiều tiến trình song song có thể gây tranh chấp tài nguyên.
- `ResponseEvaluator` **dùng heuristic đơn giản**: điểm relevance/truth-boundness hiện tính bằng so khớp từ khóa và các cụm từ cố định (rule-based), chưa phản ánh chính xác chất lượng ngữ nghĩa thực sự — nên cân nhắc dùng một LLM riêng để đánh giá (LLM-as-judge) cho kết quả tin cậy hơn.

