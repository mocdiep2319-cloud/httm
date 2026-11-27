"""Đường ống RAG: đọc tài liệu -> chia đoạn -> embedding -> ChromaDB -> truy xuất -> LLM trả lời."""

import re
import time
import unicodedata
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
NOT_FOUND_ANSWER = "Tôi không tìm thấy thông tin này trong tài liệu nội bộ."


# ============ 1. Đọc và chia nhỏ tài liệu ============

def clean_text(text: str) -> str:
    """Chuẩn hóa Unicode tiếng Việt (NFC) và bỏ các ký tự khoảng trắng lạ sinh ra khi trích xuất PDF."""
    text = unicodedata.normalize("NFC", text).replace("\xa0", " ").replace("\xad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_file(path) -> list[Document]:
    """Đọc 1 file PDF/DOCX/TXT thành danh sách Document (PDF: mỗi trang 1 Document)."""
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        import fitz  # PyMuPDF

        with fitz.open(path) as pdf:
            pages = [(i + 1, clean_text(page.get_text())) for i, page in enumerate(pdf)]
        return [
            Document(page_content=text, metadata={"source": path.name, "page": number})
            for number, text in pages
            if text
        ]

    if ext == ".docx":
        import docx  # python-docx

        d = docx.Document(path)
        lines = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        text = clean_text("\n".join(lines))
    elif ext == ".txt":
        text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
    else:
        raise ValueError(f"Không hỗ trợ định dạng {ext}")

    return [Document(page_content=text, metadata={"source": path.name, "page": 1})] if text else []


def load_documents(folder=config.DOCS_DIR) -> list[Document]:
    docs = []
    for path in sorted(Path(folder).iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.extend(load_file(path))
    return docs


def split_documents(docs, chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


# ============ 2. Mô hình embedding ============

class PhoBERTEmbeddings(Embeddings):
    """Embedding dựa trên PhoBERT. Hai điểm cần lưu ý:
    - PhoBERT được huấn luyện trên văn bản đã tách từ (vd: "nhân_viên"), nên phải tách từ
      bằng underthesea trước khi tạo embedding.
    - PhoBERT chỉ nhận tối đa 256 token (max_position_embeddings = 258), đoạn dài hơn sẽ bị cắt."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.model.max_seq_length = 256

    @staticmethod
    def tach_tu(text: str) -> str:
        from underthesea import word_tokenize

        return word_tokenize(text, format="text")

    def embed_documents(self, texts):
        vectors = self.model.encode([self.tach_tu(t) for t in texts], normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def get_embeddings(name: str) -> Embeddings:
    model = config.EMBEDDING_MODELS[name]
    if name == "gemini-embedding":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=f"models/{model}")
    if name == "phobert":
        return PhoBERTEmbeddings(model)
    from langchain_huggingface import HuggingFaceEmbeddings  # bge-m3

    return HuggingFaceEmbeddings(model_name=model, encode_kwargs={"normalize_embeddings": True})


# ============ 3. Mô hình ngôn ngữ lớn (LLM) ============

def get_llm(name: str, temperature: float = 0):
    """Mọi LLM (Gemini, Gemma) đều gọi qua Gemini API. max_retries cao vì API hay báo quá tải (503)."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=config.LLM_MODELS[name], temperature=temperature, max_retries=6)


# ============ 4. Vector database (ChromaDB) ============

def get_vectorstore(embedding_name: str, embeddings=None, persist_dir=config.CHROMA_DIR) -> Chroma:
    """Mỗi embedding có một collection riêng vì số chiều vector khác nhau."""
    return Chroma(
        collection_name=f"docs_{embedding_name}",
        embedding_function=embeddings if embeddings is not None else get_embeddings(embedding_name),
        persist_directory=str(persist_dir) if persist_dir else None,
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_index(vectorstore: Chroma, docs_dir=config.DOCS_DIR) -> int:
    """Đọc lại toàn bộ tài liệu, xóa chỉ mục cũ rồi nạp vào ChromaDB. Trả về số đoạn đã nạp."""
    chunks = split_documents(load_documents(docs_dir))  # đọc trước: file lỗi thì chỉ mục cũ vẫn còn
    vectorstore.reset_collection()
    if chunks:
        vectorstore.add_documents(chunks)
    return len(chunks)


def count_chunks(vectorstore: Chroma) -> int:
    return len(vectorstore.get(include=[])["ids"])


# ============ 5. Hỏi đáp ============

SYSTEM_PROMPT = f"""Bạn là trợ lý ảo tra cứu tài liệu nội bộ của công ty.
Quy tắc:
1. Chỉ trả lời dựa trên NGỮ CẢNH được cung cấp, không tự bịa thông tin.
2. Nếu ngữ cảnh không có câu trả lời, hãy trả lời đúng một câu: "{NOT_FOUND_ANSWER}"
3. Trả lời bằng tiếng Việt, ngắn gọn, giữ nguyên các con số, thời hạn và tên quy định.
4. Ghi nguồn bằng số thứ tự đoạn ngữ cảnh trong ngoặc vuông, ví dụ [1] hoặc [1][2]."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "NGỮ CẢNH:\n{context}\n\nCÂU HỎI: {question}"),
])


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] (Nguồn: {d.metadata.get('source')}, trang {d.metadata.get('page', 1)})\n{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )


class RAGChatbot:
    def __init__(self, embedding_name=config.DEFAULT_EMBEDDING, llm_name=config.DEFAULT_LLM,
                 vectorstore=None, llm=None, top_k=config.TOP_K):
        self.embedding_name = embedding_name
        self.llm_name = llm_name
        self.top_k = top_k
        self.vectorstore = vectorstore if vectorstore is not None else get_vectorstore(embedding_name)
        llm = llm if llm is not None else get_llm(llm_name)
        self.chain = PROMPT | llm | StrOutputParser()

    def retrieve(self, question: str):
        """Truy xuất top-k đoạn gần nhất, trả về danh sách (Document, khoảng cách cosine)."""
        return self.vectorstore.similarity_search_with_score(question, k=self.top_k)

    def generate(self, question: str, docs: list[Document]) -> str:
        if not docs:
            return NOT_FOUND_ANSWER
        return self.chain.invoke({"context": format_context(docs), "question": question}).strip()

    def ask(self, question: str) -> dict:
        start = time.time()
        results = self.retrieve(question)
        docs = [doc for doc, _ in results]
        answer = self.generate(question, docs)

        return {
            "answer": answer,
            "contexts": [d.page_content for d in docs],
            "sources": [
                {
                    "source": d.metadata.get("source"),
                    "page": d.metadata.get("page", 1),
                    "score": round(1 - distance, 3),
                    "content": d.page_content,
                }
                for d, distance in results
            ],
            "time": round(time.time() - start, 2),
        }
