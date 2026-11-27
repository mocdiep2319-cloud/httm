"""Cấu hình chung của hệ thống RAG hỏi đáp tài liệu nội bộ."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# Key trong file .env của dự án được ưu tiên hơn biến môi trường của hệ thống
load_dotenv(BASE_DIR / ".env", override=True)
if os.getenv("API_GEMINI"):  # cho phép đặt key Gemini với tên API_GEMINI
    os.environ["GOOGLE_API_KEY"] = os.environ["API_GEMINI"]

# Lưu model HuggingFace trong thư mục dự án thay vì ổ C
os.environ.setdefault("HF_HOME", str(BASE_DIR / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Đường dẫn
DOCS_DIR = BASE_DIR / "data" / "docs"          # tài liệu nội bộ (PDF, DOCX, TXT)
TESTSET_PATH = BASE_DIR / "data" / "testset.json"
CHROMA_DIR = BASE_DIR / "chroma_db"            # nơi ChromaDB lưu vector
RESULTS_DIR = BASE_DIR / "results"             # kết quả đánh giá Ragas

# Chia đoạn và truy xuất
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4

# 3 kỹ thuật embedding cần so sánh (tên rút gọn -> model)
EMBEDDING_MODELS = {
    "gemini-embedding": "gemini-embedding-001",     # Gemini API (thay cho ada-002 của OpenAI)
    "bge-m3": "BAAI/bge-m3",                        # chạy local, ~2.3 GB
    "phobert": "dangvantuan/vietnamese-embedding",  # PhoBERT fine-tune cho embedding câu, ~540 MB
}

# 3 LLM cần so sánh, tất cả gọi qua Gemini API (cần GOOGLE_API_KEY).
# Gemma 4 là model mã nguồn mở, đóng vai trò của Llama 3 / Mistral trong đề bài.
LLM_MODELS = {
    "gemini": "gemini-3.5-flash-lite",   # model thương mại của Google
    "gemma-31b": "gemma-4-31b-it",       # mã nguồn mở, kiến trúc dense
    "gemma-26b-moe": "gemma-4-26b-a4b-it",  # mã nguồn mở, kiến trúc MoE (giống Mixtral của Mistral)
}

# Mặc định chọn theo kết quả đánh giá: gemini-embedding truy xuất tốt nhất và không tốn RAM
DEFAULT_EMBEDDING = os.getenv("EMBEDDING", "gemini-embedding")
DEFAULT_LLM = os.getenv("LLM", "gemini")

# Ragas cần một LLM và một embedding làm "giám khảo" chấm điểm.
# Nên dùng model mạnh hơn LLM của chatbot (vd: gemini-3.5-flash), nhưng free tier
# chỉ cho gemini-3.5-flash 20 request/ngày nên mặc định dùng bản flash-lite.
JUDGE_LLM = os.getenv("JUDGE_LLM", "gemini-3.5-flash-lite")
JUDGE_EMBEDDING = os.getenv("JUDGE_EMBEDDING", "gemini-embedding-001")
