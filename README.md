# Internal Local RAG Chatbot

Chatbot hỏi-đáp trên tài liệu nội bộ theo kiến trúc **RAG (Retrieval-Augmented Generation)**. Chatbot chỉ trả lời dựa trên tài liệu đã nạp, kèm nguồn trích dẫn (file, số trang, mục). **Toàn bộ chạy trên máy local**, kể cả LLM (Qwen qua [Ollama](https://ollama.com)): tài liệu và câu hỏi không rời khỏi máy.

## Tính năng

- **Nạp tài liệu đa định dạng:** PDF (kể cả bản scan), Word, PowerPoint, Excel/CSV, HTML/URL, Markdown, TXT và ảnh. OCR tiếng Việt và tiếng Anh. Bảng được giữ dưới dạng Markdown. Tài liệu không đổi sẽ không bị nạp lại.
- **Tìm kiếm hybrid:** dense vector kết hợp BM25 hiểu tiếng Việt trên Qdrant, rerank bằng Qwen3-Reranker. Câu hỏi không có đáp án nhận "không tìm thấy" mà không cần gọi LLM.
- **Sinh câu trả lời bằng LLM local:** model mặc định là `qwen3.5:4b`. Câu trả lời được stream từng token và hiểu được câu hỏi nối tiếp trong hội thoại.
- **Giao diện web (Gradio)** để nạp tài liệu, hỏi đáp, chấm 👍/👎 và xem chi tiết từng bước. Kèm **REST API** (FastAPI).
- **Tuỳ chọn:** dùng LLM qua API (OpenRouter, OpenAI, Claude, Gemini) và LLM-as-judge để chấm câu trả lời. Cả hai đều tắt mặc định.

## Kiến trúc

### Tổng quan

Mọi thành phần chạy trên cùng một máy. Server FastAPI chứa web UI, REST API và toàn bộ pipeline. Các model OCR, embedding và reranker chạy ngay trong tiến trình server. Qdrant (vector DB) chạy trong Docker, còn LLM chạy trong Ollama.

```mermaid
flowchart LR
    user(["👤 Người dùng<br/>(trình duyệt)"])
    client(["🧩 Ứng dụng khác"])

    subgraph server["Server FastAPI · uvicorn :8000"]
        ui["Web UI Gradio<br/>/ui"]
        api["REST API<br/>/ingest · /query · /feedback"]
        pipe["ChatbotPipeline<br/>(orchestrator)"]
        ingest["Luồng 1<br/>Nạp tài liệu"]
        query["Luồng 2<br/>Hỏi đáp"]
        models["Model chạy trong tiến trình<br/>Docling + EasyOCR<br/>Qwen3-Embedding-0.6B<br/>Qwen3-Reranker-0.6B"]
    end

    qdrant[("Qdrant · Docker :6333<br/>vector dense + BM25")]
    ollama["Ollama :11434<br/>LLM qwen3.5:4b"]
    logs[("data/feedback.jsonl<br/>chatbot_audit.log")]

    user --> ui --> pipe
    client --> api --> pipe
    pipe --> ingest & query
    ingest --> models
    query --> models
    ingest -->|"ghi"| qdrant
    query -->|"tìm kiếm"| qdrant
    query -->|"sinh câu trả lời"| ollama
    pipe --> logs

    classDef local fill:#e8f0fe,stroke:#4a6fdc,color:#1a1a1a
    classDef store fill:#fff4e0,stroke:#d08b00,color:#1a1a1a
    class models,ollama local
    class qdrant,logs store
```

### Luồng 1: Nạp tài liệu

Mỗi tài liệu được chuyển thành văn bản có cấu trúc (heading, đoạn, bảng, số trang), rồi cắt thành các đoạn nhỏ (chunk) và lưu vào Qdrant dưới hai dạng vector. Việc nạp chạy trong job nền, nên API vẫn phản hồi trong lúc xử lý. Bản cũ của tài liệu chỉ bị thay sau khi bản mới đã xử lý xong; nếu chuyển đổi lỗi, bản cũ vẫn được giữ nguyên.

```mermaid
flowchart TD
    src(["📄 File tải lên · URL · thư mục INGEST_PATHS"]) --> job["Job chạy nền"]
    job --> hash{"Nội dung đã có?<br/>(so mã sha256)"}
    hash -->|"giống hệt"| skip["Bỏ qua"]
    hash -->|"mới hoặc đã sửa"| kind{"Loại tài liệu"}
    kind -->|"PDF · ảnh"| pdf["Docling: lớp chữ, bố cục, bảng<br/>EasyOCR cho trang scan"]
    kind -->|"DOCX · PPTX · XLSX · CSV"| office["Docling<br/>+ OCR chữ trong ảnh nhúng"]
    kind -->|"HTML · URL"| web["trafilatura: lấy nội dung chính,<br/>bỏ menu và quảng cáo"]
    kind -->|"MD · TXT"| md["Đọc theo heading"]
    pdf & office & web & md --> doc["Văn bản có cấu trúc<br/>heading · đoạn · bảng · số trang"]
    doc --> chunk["Chia chunk theo cấu trúc<br/>child ≤ 256 token · parent ≤ 1024 token"]
    chunk --> crumb["Gắn đường dẫn mục vào child<br/>Tiêu đề › Mục › Tiểu mục"]
    crumb --> dense["Vector dense 1024 chiều<br/>Qwen3-Embedding-0.6B"]
    crumb --> sparse["Vector sparse BM25<br/>giữ dấu tiếng Việt"]
    dense & sparse --> swap["Ghi vào Qdrant<br/>(bản cũ chỉ bị xoá ngay trước khi ghi)"]

    subgraph qd["Qdrant"]
        c1[("chunks<br/>child + 2 loại vector")]
        c2[("parents<br/>văn bản cho LLM")]
        c3[("documents<br/>danh mục tài liệu")]
    end

    swap --> c1 & c2 & c3

    classDef local fill:#e8f0fe,stroke:#4a6fdc,color:#1a1a1a
    classDef store fill:#fff4e0,stroke:#d08b00,color:#1a1a1a
    classDef muted fill:#f2f2f2,stroke:#999,color:#1a1a1a
    class pdf,office,dense local
    class c1,c2,c3 store
    class skip muted
```

Ví dụ một child chunk thật. Phần được embed gồm đường dẫn mục và nội dung:

```text
Understanding LSTM Networks > Variants on Long Short Term Memory

What I've described so far is a pretty normal LSTM. But not all LSTMs are the same as the above. …
One popular LSTM variant, introduced by Gers & Schmidhuber (2000), is adding "peephole connections" …
```

Metadata đi kèm: `source` (file hoặc URL), `page_start`/`page_end` = 6, `heading_path`, `num_tokens` = 225, `parent_id` (trỏ tới cả mục "Variants on Long Short Term Memory").

### Luồng 2: Hỏi đáp

```mermaid
flowchart TD
    q(["❓ Câu hỏi + lịch sử hội thoại"]) --> guard{"Kiểm tra đầu vào<br/>SQL · script · lệnh shell<br/>· prompt injection"}
    guard -->|"vi phạm"| reject["Từ chối"]
    guard -->|"hợp lệ"| need{"Câu hỏi nối tiếp<br/>hoặc nhiều ý?"}
    need -->|"có"| rewrite["Qwen viết lại thành<br/>1–3 câu hỏi độc lập"]
    need -->|"không"| search
    rewrite --> search["Tìm kiếm hybrid trên Qdrant<br/>dense top 40 + BM25 top 40<br/>→ trộn RRF → 8 ứng viên"]
    search --> rerank["Qwen3-Reranker chấm từng cặp<br/>(câu hỏi, đoạn) từ 0 đến 1<br/>rồi trộn với hạng tìm kiếm"]
    rerank --> gate{"Điểm cao nhất ≥ 0,1?"}
    gate -->|"không"| nf["Trả lời “không tìm thấy”<br/>(không gọi LLM)"]
    gate -->|"có"| build["Ghép context: lấy parent của<br/>các chunk tốt nhất, ≤ 3000 token"]
    build --> prompt["Prompt = quy tắc trả lời<br/>+ 3 lượt hội thoại gần nhất<br/>+ context + câu hỏi"]
    prompt --> llm["qwen3.5:4b qua Ollama<br/>stream từng token"]
    llm --> post["Lọc đầu ra: che email, SĐT, mật khẩu<br/>+ gắn nguồn: file · trang · mục"]
    post --> ans(["✅ Câu trả lời + response_id"])
    ans -.->|"người dùng chấm"| fb["👍 / 👎<br/>data/feedback.jsonl"]

    classDef local fill:#e8f0fe,stroke:#4a6fdc,color:#1a1a1a
    classDef stop fill:#fde8e8,stroke:#c0392b,color:#1a1a1a
    classDef ok fill:#e6f6ea,stroke:#2e8b57,color:#1a1a1a
    class rewrite,rerank,llm local
    class reject,nf stop
    class ans ok
```

Thời gian từng bước, đo trên CPU Intel i9, không có GPU:

| Bước | Thời gian |
| --- | --- |
| Embed câu hỏi | 0,2–2 s |
| Tìm kiếm trên Qdrant | < 0,1 s |
| Viết lại câu hỏi (chỉ khi cần) | ~8 s |
| Rerank 8 ứng viên | 13–30 s |
| LLM đọc prompt (~2.000–3.500 token) | 25–75 s |
| LLM viết câu trả lời (4–7 token/s) | 5–120 s, tuỳ độ dài |

Phần lớn thời gian nằm ở LLM và reranker. Nếu cùng ngữ cảnh đã được Ollama xử lý ở câu trước, chữ đầu tiên xuất hiện gần như ngay lập tức.

### Vì sao thiết kế như vậy

- **Chunk nhỏ để tìm, chunk lớn để trả lời.** Child 256 token khớp sát với câu hỏi. LLM nhận cả parent (cả mục, tối đa 1024 token) nên không bị thiếu ngữ cảnh.
- **Đường dẫn mục trong mỗi chunk.** Một đoạn như "Table 7…" đứng riêng thì không rõ thuộc tài liệu nào. Khi có thêm "Tiêu đề > Mục", câu hỏi nhắc tới tên tài liệu cũng tìm được đoạn đó.
- **Tìm kiếm hybrid.** Vector dense hiểu nghĩa của câu hỏi. BM25 bắt đúng từ khoá, tên riêng và con số (ví dụ "GraphGPO", "PMLR 306") mà vector dễ bỏ sót.
- **Reranker kết hợp hạng tìm kiếm.** Reranker đọc câu hỏi và đoạn văn cùng lúc nên chấm chính xác hơn. Trộn với hạng tìm kiếm hybrid giúp một đoạn đúng không bị reranker đẩy xuống quá sâu: trong một lần đo, đoạn chứa tên tác giả lên từ hạng 7 về hạng 3.
- **Ngưỡng liên quan trước khi gọi LLM.** Khi tài liệu không có thông tin, chatbot nói "không tìm thấy" thay vì để LLM tự bịa ra câu trả lời, và tiết kiệm được một lượt gọi LLM.
- **Hoàn toàn local.** Với `LLM_LOCAL_ONLY=true`, mọi lời gọi tới LLM qua API đều bị từ chối, nên tài liệu không bao giờ rời khỏi máy.

### Mã nguồn

| Thành phần | File | Công nghệ |
| --- | --- | --- |
| Nạp tài liệu | `pipeline/ingestion/` | Docling, EasyOCR, trafilatura |
| Chia chunk | `pipeline/chunking.py` | Docling HybridChunker, tokenizer của model embedding |
| Vector | `pipeline/embeddings.py`, `pipeline/sparse.py` | sentence-transformers (Qwen3-Embedding), BM25 tự viết |
| Lưu trữ và tìm kiếm | `pipeline/storage.py` | Qdrant: HNSW, int8 quantization, RRF |
| Viết lại câu hỏi, rerank, ghép context | `pipeline/retrieval.py` | Qwen3-Reranker (transformers) |
| LLM | `pipeline/llm_providers.py`, `pipeline/llm_generation.py` | LangChain, Ollama |
| Guardrails, audit log | `pipeline/guardrails.py` | regex |
| Feedback, LLM-as-judge (tuỳ chọn) | `pipeline/feedback.py`, `pipeline/judge.py` | JSON lines |
| Điều phối | `pipeline/orchestrator.py` | |
| API, giao diện | `main.py`, `web_ui.py` | FastAPI, Gradio |

## Cài đặt và chạy

**Yêu cầu:** Python 3.10–3.12, Docker, [Ollama](https://ollama.com), RAM từ 16 GB.

```bash
pip install -r requirements.txt
cp .env.example .env                 # cấu hình mặc định: chạy hoàn toàn local

python scripts/download_models.py    # tải trước model embedding, reranker, Docling, EasyOCR
docker compose up -d qdrant          # vector DB
ollama pull qwen3.5:4b               # LLM (~3,3 GB)

uvicorn main:app --host 0.0.0.0 --port 8000
```

- Web UI: http://localhost:8000/ui
- Tài liệu API: http://localhost:8000/docs

Khi khởi động, server tự nạp thư mục `documents/` (`INGEST_PATHS`) ở chế độ nền và kiểm tra Ollama cùng model; nếu thiếu gì, log ghi rõ cách sửa.

> **Intel Mac:** `requirements.txt` tự chọn torch 2.2.2, numpy<2 và docling 2.73.x cho nền tảng này.

## Cấu hình chính (`.env`)

Danh sách đầy đủ, kèm chú thích, xem trong [`.env.example`](.env.example).

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `LLM_PROVIDER` / `LLM_MODEL` | `ollama` / `qwen3.5:4b` | LLM sinh câu trả lời |
| `LLM_LOCAL_ONLY` | `true` | Chặn mọi provider API, để dữ liệu không ra khỏi máy |
| `OLLAMA_THINK` | `false` | Tắt chế độ "suy nghĩ" của Qwen (bật thì chậm hơn nhiều trên CPU) |
| `LLM_CONTEXT_MAX_TOKENS` | `3000` | Lượng context đưa vào prompt: càng nhỏ thì trả lời càng nhanh |
| `LLM_MAX_TOKENS` | `1024` | Độ dài tối đa của câu trả lời |
| `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` | Đổi model thì phải index lại (đặt `QDRANT_COLLECTION_PREFIX` mới) |
| `RERANKER_MODEL` | `Qwen/Qwen3-Reranker-0.6B` | `BAAI/bge-reranker-v2-m3` nhanh hơn khoảng 5 lần trên CPU |
| `TOP_K_RESULTS` / `RERANK_MIN_SCORE` | `8` / `0.1` | Số đoạn giữ lại / ngưỡng để trả lời "không tìm thấy" |
| `INGEST_PATHS` | `./documents` | File hoặc thư mục tự nạp khi khởi động |
| `JUDGE_ENABLED` | `false` | Bật LLM-as-judge (cần thêm `JUDGE_MODEL`) |

Muốn dùng LLM qua API: đặt `LLM_LOCAL_ONLY=false`, `LLM_PROVIDER` (`openrouter`, `openai`, `anthropic`, `gemini` hoặc `openai_compatible`) và API key tương ứng.

## API

| Endpoint | Chức năng |
| --- | --- |
| `POST /ingest/file`, `POST /ingest/url` | Nạp file (nhiều file một lần) hoặc URL; chạy nền, trả về `job_id` |
| `GET /ingest/jobs/{job_id}` | Theo dõi tiến độ nạp |
| `GET /documents`, `DELETE /documents/{doc_id}` | Liệt kê / xoá tài liệu |
| `POST /query`, `POST /query/stream` | Hỏi đáp (`/query/stream` trả về luồng Server-Sent Events) |
| `POST /feedback`, `GET /feedback` | Gửi đánh giá 👍/👎 / xem thống kê |
| `GET /status`, `GET /llm/providers` | Trạng thái hệ thống, LLM đang dùng |

```bash
curl -X POST http://localhost:8000/ingest/file -F "files=@So_tay_nhan_vien.pdf"

curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Nhân viên được nghỉ phép bao nhiêu ngày mỗi năm?"}'
```

Response gồm câu trả lời, nguồn, `response_id` (dùng để gửi feedback) và `execution_details`: các câu hỏi sau khi viết lại, điểm rerank, token đã dùng, thời gian từng bước.

## Kiểm thử

```bash
pytest                   # unit test, không cần model hay Docker
pytest -m integration    # chạy với model thật (Docling, EasyOCR, embedding, reranker); chậm
```

## Hạn chế

- **Hỏi tiếng Việt về tài liệu tiếng Anh:** khó tìm đúng các thuật ngữ chuyên biệt. Ví dụ, "tác giả liên hệ" không khớp với "Correspondence to". Hãy kèm thuật ngữ tiếng Anh trong câu hỏi nếu biết.
- **Streaming:** các token được hiển thị trước khi qua bộ lọc đầu ra; chỉ sự kiện `final` là bản đã lọc. Cần chặn tuyệt đối thì dùng `/query`.
- **Hội thoại:** server không lưu phiên; client gửi kèm lịch sử ở mỗi request (web UI tự làm việc này).
