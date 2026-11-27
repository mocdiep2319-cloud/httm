"""Web chatbot tra cứu tài liệu nội bộ.

Chạy: streamlit run app.py
"""

from pathlib import Path

import streamlit as st

import config
from rag_pipeline import SUPPORTED_EXTENSIONS, RAGChatbot, build_index, count_chunks, get_llm, get_vectorstore

st.set_page_config(page_title="Trợ lý tài liệu nội bộ", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Đang tải mô hình embedding...")
def load_vectorstore(embedding_name):
    return get_vectorstore(embedding_name)


@st.cache_resource(show_spinner="Đang khởi tạo LLM...")
def load_llm(llm_name):
    return get_llm(llm_name)


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"📄 Nguồn tham khảo ({len(sources)} đoạn)"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {s['source']}**, trang {s['page']} (độ tương đồng {s['score']:.2f})")
            content = s["content"]
            st.caption(content[:500] + ("..." if len(content) > 500 else ""))


if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Thanh bên: cấu hình và quản lý tài liệu ----------
with st.sidebar:
    st.header("⚙️ Cấu hình")
    embedding_names = list(config.EMBEDDING_MODELS)
    llm_names = list(config.LLM_MODELS)
    embedding_name = st.selectbox("Mô hình embedding", embedding_names,
                                  index=embedding_names.index(config.DEFAULT_EMBEDDING))
    llm_name = st.selectbox("Mô hình LLM", llm_names, index=llm_names.index(config.DEFAULT_LLM))
    top_k = st.slider("Số đoạn truy xuất (top-k)", 1, 10, config.TOP_K)

    st.header("📁 Tài liệu")
    ds_tai_lieu = st.empty()  # điền sau khi xử lý upload để file mới hiện ngay
    uploaded = st.file_uploader("Thêm tài liệu (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"],
                                accept_multiple_files=True)
    if st.button("🔄 Nạp lại chỉ mục", help="Chỉ nạp lại chỉ mục của embedding đang chọn. "
                                            "Đổi sang embedding khác thì bấm nạp lại lần nữa."):
        config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
        for f in uploaded or []:
            (config.DOCS_DIR / Path(f.name).name).write_bytes(f.getbuffer())
        try:
            with st.spinner("Đang tạo embedding và lưu vào ChromaDB..."):
                n = build_index(load_vectorstore(embedding_name))
            st.success(f"Đã nạp {n} đoạn văn bản")
        except Exception as e:
            st.error(f"Lỗi khi nạp tài liệu: {e}")
    if st.button("🗑️ Xóa hội thoại"):
        st.session_state.messages = []
    files = sorted(p.name for p in config.DOCS_DIR.glob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    ds_tai_lieu.markdown("\n".join(f"- {name}" for name in files) or "Chưa có tài liệu")

# ---------- Khung chat ----------
st.title("📚 Trợ lý hỏi đáp tài liệu nội bộ")
st.caption(f"RAG = LangChain + ChromaDB · Embedding: **{embedding_name}** · LLM: **{llm_name}**")

try:
    vectorstore = load_vectorstore(embedding_name)
except Exception as e:
    st.error(f"Không tải được embedding '{embedding_name}': {e}")
    st.stop()

if count_chunks(vectorstore) == 0:
    st.warning("Chỉ mục đang trống. Hãy bấm **Nạp lại chỉ mục** ở thanh bên trái.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources"))

if question := st.chat_input("Nhập câu hỏi về tài liệu nội bộ..."):
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Đang tìm câu trả lời..."):
                bot = RAGChatbot(embedding_name, llm_name, vectorstore=vectorstore,
                                 llm=load_llm(llm_name), top_k=top_k)
                result = bot.ask(question)
        except Exception as e:
            st.error(f"Lỗi khi gọi mô hình {llm_name}: {e}")
            st.stop()
        st.markdown(result["answer"])
        show_sources(result["sources"])
        st.caption(f"⏱️ {result['time']} giây")

    # Chỉ lưu vào lịch sử khi đã có câu trả lời (gọi API lỗi thì không để lại câu hỏi treo)
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
    )
