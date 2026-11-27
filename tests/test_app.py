"""Test giao diện web bằng Streamlit AppTest: không cần API key (embedding, LLM giả; chỉ mục trong RAM)."""

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

import config
import rag_pipeline as rp


def test_giao_dien_tai_duoc_va_hoi_dap(monkeypatch):
    get_vectorstore_goc = rp.get_vectorstore
    monkeypatch.setattr(rp, "get_vectorstore", lambda name: get_vectorstore_goc(
        f"test_app_{name}", embeddings=DeterministicFakeEmbedding(size=32), persist_dir=None))
    monkeypatch.setattr(rp, "get_llm", lambda name: FakeListChatModel(responses=["Câu trả lời thử [1]"]))

    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert "Trợ lý hỏi đáp tài liệu nội bộ" in at.title[0].value
    assert len(at.sidebar.selectbox) == 2  # chọn embedding và LLM
    ds_tai_lieu = " ".join(m.value for m in at.sidebar.markdown)
    assert "so-tay-nhan-vien.docx" in ds_tai_lieu
    assert any("Chỉ mục đang trống" in w.value for w in at.warning)

    # Chỉ mục trống thì trả lời "không tìm thấy" mà không gọi LLM; câu hỏi và câu trả lời được lưu vào lịch sử
    at.chat_input[0].set_value("Giờ làm việc của công ty là khi nào?").run()
    assert not at.exception
    assert [m["role"] for m in at.session_state.messages] == ["user", "assistant"]
    assert at.session_state.messages[-1]["content"] == rp.NOT_FOUND_ANSWER
