"""Hệ thống đánh giá RAG tự động bằng Ragas.

So sánh các tổ hợp embedding × LLM trên bộ câu hỏi data/testset.json, chia làm 2 phần:
  1. Đánh giá TRUY XUẤT (chỉ phụ thuộc embedding, chấm 1 lần cho mỗi embedding):
     - hit_rate: có truy xuất đúng tài liệu nguồn không (không cần LLM)
     - context_precision: các đoạn truy xuất được có liên quan, có xếp đúng thứ tự không
     - context_recall: ngữ cảnh có chứa đủ thông tin của đáp án chuẩn không
  2. Đánh giá SINH CÂU TRẢ LỜI (phụ thuộc cả embedding và LLM):
     - faithfulness: câu trả lời có bám đúng ngữ cảnh không (chống bịa)
     - answer_relevancy: câu trả lời có đúng trọng tâm câu hỏi không
Ragas dùng Gemini làm "giám khảo". Kết quả được lưu sau mỗi câu hỏi vào results/, nên nếu
hết quota giữa chừng thì chạy lại lệnh sẽ tiếp tục từ chỗ dừng (không chấm lại câu đã xong).

Ví dụ:
    python evaluate.py                                            # chạy tất cả 9 tổ hợp
    python evaluate.py --embeddings bge-m3 phobert --llms gemini --limit 5
    python evaluate.py --embeddings phobert --llms gemini --min-faithfulness 0.7   # dùng trong CI
"""

import argparse
import json
import sys
import time
import warnings

import pandas as pd

import config
from rag_pipeline import RAGChatbot, build_index, count_chunks, get_vectorstore

warnings.filterwarnings("ignore")

METRICS_TRUY_XUAT = ["context_precision", "context_recall"]
METRICS_TRA_LOI = ["faithfulness", "answer_relevancy"]
FILE_TRUY_XUAT = config.RESULTS_DIR / "truy_xuat.csv"
FILE_TRA_LOI = config.RESULTS_DIR / "tra_loi.csv"
FILE_TONG_HOP = config.RESULTS_DIR / "tong_hop.csv"


class HetQuotaNgay(Exception):
    """API báo hết số request cho phép trong ngày -> dừng, hôm sau chạy tiếp."""


def la_het_quota_ngay(msg: str) -> bool:
    return "per day" in msg.lower() or "PerDay" in msg


def tao_giam_khao():
    """Tạo các metric Ragas với Gemini làm LLM và embedding giám khảo."""
    from google import genai
    from ragas.embeddings import GoogleEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    client = genai.Client()
    llm = llm_factory(config.JUDGE_LLM, provider="google", client=client)
    embeddings = GoogleEmbeddings(client=client, model=config.JUDGE_EMBEDDING)
    return {
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
    }


def score_voi_retry(metric, kwargs, so_lan=3, cho=30):
    """Gọi metric Ragas; nếu API báo quá tải (503) hoặc vượt giới hạn/phút (429) thì chờ rồi thử lại."""
    for lan in range(so_lan):
        try:
            return metric.score(**kwargs).value
        except Exception as e:
            msg = str(e)
            if la_het_quota_ngay(msg):
                raise HetQuotaNgay(msg[:300]) from e
            if ("429" not in msg and "503" not in msg) or lan == so_lan - 1:
                raise
            print(f"      ... API đang bận/giới hạn, chờ {cho} giây rồi thử lại")
            time.sleep(cho)


# Mỗi metric cần những trường dữ liệu nào
INPUTS = {
    "context_precision": ["user_input", "reference", "retrieved_contexts"],
    "context_recall": ["user_input", "retrieved_contexts", "reference"],
    "faithfulness": ["user_input", "response", "retrieved_contexts"],
    "answer_relevancy": ["user_input", "response"],
}


def cham_diem(metrics, names, **data):
    scores = {}
    for name in names:
        kwargs = {k: data[k] for k in INPUTS[name]}
        try:
            scores[name] = score_voi_retry(metrics[name], kwargs)
        except HetQuotaNgay:
            raise
        except Exception as e:
            print(f"      ! Không chấm được {name}: {str(e)[:200]}")
            scores[name] = float("nan")
    return scores


def doc_cache(path, keys):
    """Đọc kết quả đã chấm từ lần chạy trước: {khóa: dòng}."""
    if not path.exists():
        return {}
    rows = pd.read_csv(path).to_dict("records")
    return {tuple(row[k] for k in keys): row for row in rows}


def luu_cache(path, cache):
    config.RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(list(cache.values())).to_csv(path, index=False, encoding="utf-8-sig")


def da_cham_xong(row, names):
    return row is not None and all(pd.notna(row.get(n)) for n in names)


def danh_gia(embeddings, llms, testset, metrics):
    truy_xuat = doc_cache(FILE_TRUY_XUAT, ["embedding", "question"])
    tra_loi = doc_cache(FILE_TRA_LOI, ["embedding", "llm", "question"])
    try:
        for embedding_name in embeddings:
            print(f"\n===== Embedding: {embedding_name} =====")
            vectorstore = get_vectorstore(embedding_name)
            if count_chunks(vectorstore) == 0:
                print("Chưa có chỉ mục, đang tạo...")
                build_index(vectorstore)

            # 1. Truy xuất: làm 1 lần cho mỗi embedding, dùng chung cho cả 3 LLM
            ket_qua_truy_xuat = {}
            for item in testset:
                q = item["question"]
                start = time.time()
                docs = vectorstore.similarity_search(q, k=config.TOP_K)
                ket_qua_truy_xuat[q] = docs
                key = (embedding_name, q)
                if da_cham_xong(truy_xuat.get(key), METRICS_TRUY_XUAT):
                    continue
                print(f"  [truy xuất] {q}")
                row = {
                    "embedding": embedding_name,
                    "question": q,
                    "hit_rate": float(item["source"] in [d.metadata["source"] for d in docs]),
                    "retrieval_time": round(time.time() - start, 2),
                    "sources": json.dumps([d.metadata["source"] for d in docs], ensure_ascii=False),
                }
                row.update(cham_diem(metrics, METRICS_TRUY_XUAT, user_input=q, reference=item["ground_truth"],
                                     retrieved_contexts=[d.page_content for d in docs]))
                truy_xuat[key] = row
                luu_cache(FILE_TRUY_XUAT, truy_xuat)

            # 2. Sinh câu trả lời với từng LLM trên cùng ngữ cảnh đã truy xuất
            for llm_name in llms:
                bot = RAGChatbot(embedding_name, llm_name, vectorstore=vectorstore)
                for item in testset:
                    q = item["question"]
                    key = (embedding_name, llm_name, q)
                    if da_cham_xong(tra_loi.get(key), METRICS_TRA_LOI):
                        continue
                    print(f"  [{llm_name}] {q}")
                    docs = ket_qua_truy_xuat[q]
                    start = time.time()
                    try:
                        answer = bot.generate(q, docs)
                    except Exception as e:
                        if la_het_quota_ngay(str(e)):  # hết quota ngày: dừng hẳn, không gọi tiếp
                            raise HetQuotaNgay(str(e)[:300]) from e
                        print(f"      ! LLM lỗi: {str(e)[:200]}")
                        continue
                    row = {"embedding": embedding_name, "llm": llm_name, "question": q, "answer": answer,
                           "ground_truth": item["ground_truth"], "time": round(time.time() - start, 2)}
                    row.update(cham_diem(metrics, METRICS_TRA_LOI, user_input=q, response=answer,
                                         retrieved_contexts=[d.page_content for d in docs]))
                    tra_loi[key] = row
                    luu_cache(FILE_TRA_LOI, tra_loi)
    except HetQuotaNgay as e:
        print("\n!!! Hết quota trong ngày của Gemini API, đã lưu tiến độ. Chạy lại lệnh sau để tiếp tục.")
        print(e)
    return truy_xuat, tra_loi


def tong_hop(truy_xuat, tra_loi, embeddings, llms, cau_hoi=None):
    """Tính trung bình theo tổ hợp. cau_hoi: chỉ lấy các câu hỏi này (vd. khi chạy --limit N)."""
    df_tx = pd.DataFrame(list(truy_xuat.values()))
    df_tl = pd.DataFrame(list(tra_loi.values()))
    if df_tx.empty or df_tl.empty:
        return pd.DataFrame()
    df_tx = df_tx[df_tx["embedding"].isin(embeddings)]
    df_tl = df_tl[df_tl["embedding"].isin(embeddings) & df_tl["llm"].isin(llms)]
    if cau_hoi is not None:
        df_tx = df_tx[df_tx["question"].isin(cau_hoi)]
        df_tl = df_tl[df_tl["question"].isin(cau_hoi)]
    if df_tx.empty or df_tl.empty:
        return pd.DataFrame()
    tx = df_tx.groupby("embedding")[["hit_rate", *METRICS_TRUY_XUAT]].mean()
    tl = df_tl.groupby(["embedding", "llm"]).agg(
        **{m: (m, "mean") for m in METRICS_TRA_LOI}, time=("time", "mean"), so_cau=("question", "count"))
    return tl.join(tx, on="embedding").reset_index()[
        ["embedding", "llm", "hit_rate", *METRICS_TRUY_XUAT, *METRICS_TRA_LOI, "time", "so_cau"]].round(3)


def main():
    parser = argparse.ArgumentParser(description="Đánh giá RAG tự động bằng Ragas")
    parser.add_argument("--embeddings", nargs="+", default=list(config.EMBEDDING_MODELS),
                        choices=list(config.EMBEDDING_MODELS))
    parser.add_argument("--llms", nargs="+", default=list(config.LLM_MODELS), choices=list(config.LLM_MODELS))
    parser.add_argument("--limit", type=int, help="chỉ dùng N câu hỏi đầu tiên")
    parser.add_argument("--min-faithfulness", type=float,
                        help="ngưỡng tối thiểu; nếu thấp hơn thì thoát với mã lỗi 1 (dùng cho CI)")
    args = parser.parse_args()

    testset = json.loads(config.TESTSET_PATH.read_text(encoding="utf-8"))[: args.limit]
    truy_xuat, tra_loi = danh_gia(args.embeddings, args.llms, testset, tao_giam_khao())

    summary = tong_hop(truy_xuat, tra_loi, args.embeddings, args.llms, [item["question"] for item in testset])
    if summary.empty:
        print("Chưa có kết quả nào.")
        sys.exit(1)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    summary.to_csv(FILE_TONG_HOP, index=False, encoding="utf-8-sig")
    print("\n===== KẾT QUẢ TỔNG HỢP =====")
    print(summary.to_string(index=False))
    print(f"\nĐã lưu kết quả vào thư mục {config.RESULTS_DIR}")

    if args.min_faithfulness is not None:
        worst = summary["faithfulness"].min()
        if not worst >= args.min_faithfulness:  # NaN cũng tính là không đạt
            print(f"KHÔNG ĐẠT: faithfulness thấp nhất = {worst} < {args.min_faithfulness}")
            sys.exit(1)
        print(f"ĐẠT: faithfulness >= {args.min_faithfulness}")


if __name__ == "__main__":
    main()
