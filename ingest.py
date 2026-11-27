"""Xây dựng chỉ mục vector (ChromaDB) từ các tài liệu trong data/docs.

Ví dụ:
    python ingest.py                     # dùng embedding mặc định
    python ingest.py --embedding phobert
    python ingest.py --embedding all     # tạo chỉ mục cho cả 3 embedding
"""

import argparse
import time

import config
from rag_pipeline import build_index, get_vectorstore


def main():
    parser = argparse.ArgumentParser(description="Nạp tài liệu nội bộ vào ChromaDB")
    parser.add_argument("--embedding", default=config.DEFAULT_EMBEDDING,
                        choices=[*config.EMBEDDING_MODELS, "all"])
    args = parser.parse_args()

    names = list(config.EMBEDDING_MODELS) if args.embedding == "all" else [args.embedding]
    for name in names:
        start = time.time()
        try:
            n = build_index(get_vectorstore(name))
        except Exception as e:  # thiếu API key, chưa tải được model...
            print(f"[{name}] Lỗi: {e}")
            continue
        print(f"[{name}] Đã nạp {n} đoạn văn bản vào ChromaDB ({time.time() - start:.1f} giây)")


if __name__ == "__main__":
    main()
