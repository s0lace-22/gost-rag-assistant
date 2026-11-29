import os
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st
from src.parser import parse_directory, parse_pdf
from src.chunker import split_pages_into_chunks
from src.vectorstore import VectorStore
from src.rag_engine import RAGEngine

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

st.set_page_config(page_title="RAG-ассистент по ГОСТ и СП", layout="wide")


def check_password() -> bool:
    expected = os.getenv("APP_PASSWORD")
    if not expected:
        return True

    if st.session_state.get("authenticated"):
        return True

    st.title("Вход в систему")
    pwd = st.text_input("Введите пароль для доступа:", type="password")
    if st.button("Войти"):
        if pwd == expected:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Неверный пароль")
    return False


if not check_password():
    st.stop()


@st.cache_resource
def init_system() -> tuple[VectorStore, RAGEngine]:
    store = VectorStore(persist_dir=CHROMA_DIR)
    if store.count() == 0:
        pages = parse_directory(DATA_DIR)
        chunks = split_pages_into_chunks(pages, chunk_size=1000, chunk_overlap=200)
        store.add_chunks(chunks)
    engine = RAGEngine(vectorstore=store)
    return store, engine


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("Использованные источники"):
        for idx, item in enumerate(sources, start=1):
            meta = item["metadata"]
            st.markdown(
                f"**{idx}. {meta['doc_name']}**, п. {meta['clause']}, "
                f"стр. {meta['page']} *(dist={item['distance']})*"
            )
            st.caption(item["text"])
            if idx < len(sources):
                st.divider()


store, engine = init_system()

with st.sidebar:
    st.header("База документов")
    st.metric("Фрагментов в индексе", store.count())

    pdf_files = sorted(p.name for p in DATA_DIR.glob("*.pdf"))
    with st.expander(f"Загруженные файлы ({len(pdf_files)})"):
        for name in pdf_files:
            st.text(name)

    st.divider()
    top_k = st.slider("Количество фрагментов (top-k)", min_value=3, max_value=10, value=5)

    st.divider()
    st.subheader("Добавить PDF в базу")
    uploaded_file = st.file_uploader("Выберите PDF-файл", type=["pdf"])
    if uploaded_file is not None and st.button("Индексировать файл"):
        target_path = DATA_DIR / uploaded_file.name
        target_path.write_bytes(uploaded_file.getbuffer())
        with st.spinner("Обработка и индексация документа..."):
            pages = parse_pdf(target_path)
            chunks = split_pages_into_chunks(pages, chunk_size=1000, chunk_overlap=200)
            added = store.add_chunks(chunks)
        st.success(f"Добавлено фрагментов: {added}")
        st.rerun()

    st.divider()
    if st.button("Очистить историю чата"):
        st.session_state.messages = []
        st.rerun()

st.title("Вопросно-ответная система по ГОСТ и СП")
st.caption("Поиск ответов по строительным нормам с указанием документа и пункта")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []))

if prompt := st.chat_input("Введите вопрос по строительным нормам..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Поиск по базе и генерация ответа..."):
            result = engine.answer(prompt, top_k=top_k)
        st.markdown(result["answer"])
        render_sources(result["sources"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })