"""Kiểm thử pipeline RAG. Dùng embedding/LLM giả nên không cần API key hay tải model."""

import json
import uuid

import docx
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel

import config
import evaluate
import rag_pipeline as rp


def test_clean_text():
    assert rp.clean_text("Quy\xa0định\xad   mới \n\n\n\nĐiều 1") == "Quy định mới\n\nĐiều 1"


def test_load_txt_and_docx(tmp_path):
    txt = tmp_path / "a.txt"
    txt.write_text("Nội dung tiếng Việt", encoding="utf-8")
    d = docx.Document()
    d.add_paragraph("Đoạn văn trong Word")
    d.save(tmp_path / "b.docx")

    docs = rp.load_documents(tmp_path)
    assert [doc.metadata["source"] for doc in docs] == ["a.txt", "b.docx"]
    assert docs[1].page_content == "Đoạn văn trong Word"


def test_load_sample_documents():
    docs = rp.load_documents(config.DOCS_DIR)
    assert {d.metadata["source"] for d in docs} == {
        "so-tay-nhan-vien.docx", "quy-dinh-cong-tac-phi.pdf", "chinh-sach-bao-mat.txt"}
    text = " ".join(d.page_content for d in docs)
    assert "12 ngày phép năm" in text and "300.000 đồng" in text


def test_split_documents():
    chunks = rp.split_documents(rp.load_documents(config.DOCS_DIR))
    assert len(chunks) > 3
    assert all(len(c.page_content) <= config.CHUNK_SIZE for c in chunks)
    assert all("source" in c.metadata for c in chunks)


def test_prompt_contains_numbered_context():
    context = rp.format_context([Document(page_content="ABC", metadata={"source": "a.txt", "page": 1})])
    messages = rp.PROMPT.format_messages(context=context, question="Hỏi gì?")
    assert "[1] (Nguồn: a.txt, trang 1)\nABC" in messages[1].content


@pytest.fixture
def vectorstore():
    store = rp.get_vectorstore(f"test_{uuid.uuid4().hex[:8]}", embeddings=DeterministicFakeEmbedding(size=32),
                               persist_dir=None)
    yield store
    store.delete_collection()


def test_build_index_and_ask(vectorstore):
    n = rp.build_index(vectorstore)
    assert n > 0 and rp.count_chunks(vectorstore) == n

    llm = FakeListChatModel(responses=["Nhân viên có 12 ngày phép năm [1]."])
    bot = rp.RAGChatbot("test", "fake", vectorstore=vectorstore, llm=llm, top_k=3)
    result = bot.ask("Có bao nhiêu ngày phép năm?")
    assert result["answer"] == "Nhân viên có 12 ngày phép năm [1]."
    assert len(result["contexts"]) == 3
    assert all(s["source"] for s in result["sources"])


def test_empty_index_returns_not_found(vectorstore):
    bot = rp.RAGChatbot("test", "fake", vectorstore=vectorstore, llm=FakeListChatModel(responses=["x"]))
    assert bot.ask("Câu hỏi bất kỳ")["answer"] == rp.NOT_FOUND_ANSWER


def test_testset_is_valid():
    items = json.loads(config.TESTSET_PATH.read_text(encoding="utf-8"))
    assert len(items) >= 10
    for item in items:
        assert item["question"] and item["ground_truth"]
        assert (config.DOCS_DIR / item["source"]).exists()


def test_score_voi_retry_khi_bi_gioi_han_toc_do():
    class FakeMetric:
        calls = 0

        def score(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return type("Result", (), {"value": 0.9})()

    metric = FakeMetric()
    assert evaluate.score_voi_retry(metric, {}, cho=0) == 0.9
    assert metric.calls == 2


def test_score_voi_retry_khong_retry_loi_khac():
    class BrokenMetric:
        def score(self, **kwargs):
            raise ValueError("sai dữ liệu")

    with pytest.raises(ValueError):
        evaluate.score_voi_retry(BrokenMetric(), {}, cho=0)


def test_tong_hop_ghep_ket_qua_truy_xuat_va_tra_loi():
    truy_xuat = {
        ("e1", "q1"): {"embedding": "e1", "question": "q1", "hit_rate": 1.0, "context_precision": 1.0,
                       "context_recall": 0.5},
        ("e1", "q2"): {"embedding": "e1", "question": "q2", "hit_rate": 0.0, "context_precision": 0.0,
                       "context_recall": 0.5},
    }
    tra_loi = {
        ("e1", "m1", "q1"): {"embedding": "e1", "llm": "m1", "question": "q1", "faithfulness": 1.0,
                             "answer_relevancy": 0.8, "time": 2.0},
        ("e1", "m1", "q2"): {"embedding": "e1", "llm": "m1", "question": "q2", "faithfulness": 0.5,
                             "answer_relevancy": 0.6, "time": 4.0},
    }
    kq = evaluate.tong_hop(truy_xuat, tra_loi, ["e1"], ["m1"])
    row = kq.iloc[0]
    assert (row["hit_rate"], row["context_precision"], row["context_recall"]) == (0.5, 0.5, 0.5)
    assert (row["faithfulness"], row["answer_relevancy"], row["time"], row["so_cau"]) == (0.75, 0.7, 3.0, 2)

    # Chạy với --limit: chỉ tính các câu hỏi của lần chạy này, bỏ qua câu đã lưu từ trước
    row = evaluate.tong_hop(truy_xuat, tra_loi, ["e1"], ["m1"], cau_hoi=["q1"]).iloc[0]
    assert (row["hit_rate"], row["faithfulness"], row["so_cau"]) == (1.0, 1.0, 1)


def test_build_index_giu_chi_muc_cu_khi_doc_file_loi(vectorstore, monkeypatch):
    n = rp.build_index(vectorstore)

    def doc_loi(folder):
        raise ValueError("file hỏng")

    monkeypatch.setattr(rp, "load_documents", doc_loi)
    with pytest.raises(ValueError):
        rp.build_index(vectorstore)
    assert rp.count_chunks(vectorstore) == n
