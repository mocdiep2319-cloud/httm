# Trợ lý hỏi đáp tài liệu nội bộ (RAG-based Document QA Assistant)

Đề tài 6, môn Phát triển hệ thống thông minh.

Chatbot trả lời câu hỏi dựa trên tài liệu nội bộ (PDF, DOCX, TXT), kèm trích dẫn nguồn. Hệ thống so sánh **3 embedding × 3 LLM** và chấm điểm tự động bằng **Ragas**. Mọi LLM đều gọi qua **Gemini API**, không cần GPU hay Ollama.

| Vai trò trong đề bài | Mô hình sử dụng |
|---|---|
| Embedding: ada-002 / BGE-M3 / PhoBERT | `gemini-embedding-001` (thay ada-002) / `BAAI/bge-m3` / `dangvantuan/vietnamese-embedding` |
| LLM: Llama 3 / Mistral / Gemini | `gemma-4-31b-it` / `gemma-4-26b-a4b-it` / `gemini-3.5-flash-lite` |

## Cấu trúc thư mục

| File / thư mục | Vai trò |
|---|---|
| `config.py` | Cấu hình: model embedding/LLM, kích thước chunk, top-k, đường dẫn |
| `rag_pipeline.py` | Đường ống RAG: đọc tài liệu, chia đoạn, embedding, ChromaDB, sinh câu trả lời |
| `ingest.py` | Tạo chỉ mục vector từ `data/docs` |
| `app.py` | Web chatbot (Streamlit) |
| `evaluate.py` | Đánh giá tự động bằng Ragas cho 9 tổ hợp embedding × LLM |
| `data/docs/`, `data/testset.json` | Tài liệu mẫu (công ty giả định) và bộ câu hỏi có đáp án chuẩn |
| `tests/` | Unit test (dùng model giả, không cần API key) |
| `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | Đóng gói container và CI/CD |

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # rồi điền GOOGLE_API_KEY (hoặc API_GEMINI)
```

Lấy key Gemini tại Google AI Studio. BGE-M3 (~2,3 GB) và PhoBERT (~540 MB) tự tải về `.cache/huggingface` ở lần chạy đầu. Trên Windows, nếu console báo lỗi `UnicodeEncodeError` thì chạy `set PYTHONUTF8=1` trước.

## Sử dụng

```bash
python ingest.py --embedding all           # tạo chỉ mục cho cả 3 embedding
streamlit run app.py                       # mở http://localhost:8501
python evaluate.py                         # đánh giá 9 tổ hợp (có thể thêm --limit 5)
pytest                                     # unit test
ruff check .                               # kiểm tra code
```

**Đánh giá:** `evaluate.py` lưu kết quả sau mỗi câu hỏi vào `results/truy_xuat.csv` và `results/tra_loi.csv`, bảng tổng hợp ở `results/tong_hop.csv`. Gemini free tier giới hạn số request theo phút và theo ngày. Khi gặp giới hạn theo phút, script tự chờ rồi thử lại; khi hết quota trong ngày, script dừng và lần chạy sau sẽ tiếp tục từ chỗ dừng.

## Docker

```bash
docker compose up -d --build               # mở http://localhost:8501
```

## CI/CD (GitHub Actions)

- **Mỗi lần push hoặc mở pull request:** chạy `ruff`, `pytest` rồi build Docker image.
- **Khi push vào `main`:** đẩy image lên GitHub Container Registry.
- **Chạy tay (workflow_dispatch):** đánh giá Ragas, pipeline dừng nếu faithfulness < 0.7. Cần tạo secret `GOOGLE_API_KEY` trong repo.
