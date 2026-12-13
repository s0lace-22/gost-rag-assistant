import html
import os
from pathlib import Path
import pymupdf
from dotenv import load_dotenv
import streamlit as st
from src.parser import get_doc_name, parse_directory, parse_pdf
from src.chunker import split_pages_into_chunks
from src.vectorstore import VectorStore
from src.rag_engine import RAGEngine

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

st.set_page_config(page_title="RAG-ассистент по ГОСТ и СП", layout="wide")


def apply_custom_styles() -> None:
    st.markdown(
        """
        <style>
        /* Основной фон (арахисовая паста) и верхняя панель */
        .stApp, header[data-testid="stHeader"] {
            background-color: #9E6E51;
            color: #FBF5EE;
        }
        div[data-testid="stBottom"] > div {
            background-color: #9E6E51;
        }

        /* Заголовки и подписи на основном фоне */
        .stApp h1, .stApp h2, .stApp h3 {
            color: #FBF5EE;
        }
        .stApp [data-testid="stCaptionContainer"] {
            color: #F3E5D8;
        }

        /* Боковая панель — тёмный дуб */
        section[data-testid="stSidebar"] {
            background-color: #3A2318;
            border-right: 1px solid #593929;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span {
            color: #FBF5EE;
        }

        /* Карточки-кнопки документов в боковой панели */
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
            background-color: #4B3022;
            color: #FBF5EE;
            border: 1px solid #694533;
            border-left: 4px solid #4A8B68;
            border-radius: 6px;
            text-align: left;
            justify-content: flex-start;
            padding: 10px 12px;
        }
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
            background-color: #5C3B2A;
            border-color: #845943;
            color: #FFFFFF;
        }

        /* Загрузчик файлов и спойлер параметров в боковой панели */
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            background-color: #4B3022;
            border: 1px dashed #8C634C;
            color: #FBF5EE;
        }
        section[data-testid="stSidebar"] div[data-testid="stExpander"] {
            background-color: #4B3022;
            border: 1px solid #694533;
            border-radius: 8px;
        }

        /* Блок истории сессии в боковой панели */
        .history-box {
            background-color: #2B1911;
            border: 1px solid #593A2A;
            border-left: 4px solid #C49171;
            border-radius: 6px;
            padding: 10px 12px;
            margin-bottom: 10px;
        }
        .history-item {
            color: #FBF5EE;
            font-size: 0.9rem;
            padding: 6px 0;
            border-bottom: 1px solid #472E21;
        }
        .history-item:last-child {
            border-bottom: none;
        }

        /* Карточки чата — тёпло-белые с крупным тёмно-кофейным текстом */
        .stChatMessage {
            background-color: #FBF7F2;
            border: 1px solid #754E38;
            border-radius: 12px;
            padding: 16px 20px;
            margin-bottom: 12px;
        }
        .stChatMessage,
        .stChatMessage p,
        .stChatMessage li,
        .stChatMessage span,
        .stChatMessage strong {
            color: #2B1B12 !important;
            font-size: 1.1rem !important;
            line-height: 1.6 !important;
        }
        .stChatMessage [data-testid="stCaptionContainer"],
        .stChatMessage [data-testid="stCaptionContainer"] p {
            color: #5C4334 !important;
            font-size: 0.96rem !important;
            line-height: 1.5 !important;
        }

        /* Блок источников внутри сообщения чата */
        .stChatMessage div[data-testid="stExpander"] {
            background-color: #F2E8DC;
            border: 1px solid #D9C6B2;
            border-radius: 8px;
            margin-top: 10px;
        }

        /* Поисковая строка (поле ввода чата) */
        div[data-testid="stChatInput"] > div {
            background-color: #FBF7F2 !important;
            border: 2px solid #4A2E20 !important;
            border-radius: 12px !important;
        }
        div[data-testid="stChatInput"] textarea {
            color: #2B1B12 !important;
            font-size: 1.1rem !important;
            line-height: 1.45 !important;
            caret-color: #2F5D46 !important;
        }
        div[data-testid="stChatInput"] textarea::placeholder {
            color: #7D6252 !important;
        }
        div[data-testid="stChatInput"] button {
            color: #2F5D46 !important;
        }

        /* Спокойные уведомления в общей палитре */
        .notice-box {
            border-radius: 10px;
            padding: 14px 18px;
            margin: 10px 0 14px 0;
            font-size: 1.05rem;
            line-height: 1.5;
        }
        .notice-info {
            background-color: #865B42;
            border: 1px solid #734C36;
            border-left: 4px solid #4A7A60;
            color: #FBF5EE;
        }
        .notice-error {
            background-color: #6E332B;
            border: 1px solid #8A453B;
            border-left: 4px solid #C96B5B;
            color: #FDEEE8;
        }
        .notice-success {
            background-color: #284435;
            border: 1px solid #3D6650;
            border-left: 4px solid #5D9476;
            color: #FBF5EE;
        }

        /* Основные кнопки — хвойно-зелёный акцент */
        button[data-testid="stBaseButton-primary"],
        button[data-testid="stBaseButton-primaryFormSubmit"],
        .stDownloadButton > button {
            background-color: #2F5D46 !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 6px !important;
        }
        button[data-testid="stBaseButton-primary"]:hover,
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
        .stDownloadButton > button:hover {
            background-color: #234735 !important;
            color: #FFFFFF !important;
        }

        /* Модальное окно просмотра PDF — на тёмно-дубовой подложке */
        div[role="dialog"] {
            background-color: #3A2318 !important;
            color: #FBF5EE !important;
            border: 1px solid #694533;
        }
        div[role="dialog"] h1,
        div[role="dialog"] h2,
        div[role="dialog"] h3,
        div[role="dialog"] label,
        div[role="dialog"] p {
            color: #FBF5EE !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_notice(text: str, kind: str = "info") -> None:
    safe_text = html.escape(text)
    st.markdown(
        f'<div class="notice-box notice-{kind}">{safe_text}</div>',
        unsafe_allow_html=True,
    )


def format_file_size(path: Path) -> str:
    size_bytes = path.stat().st_size
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.2f} МБ"
    return f"{size_bytes / 1024:.0f} КБ"


@st.cache_data(show_spinner=False)
def get_pdf_page_count(file_path: str) -> int:
    with pymupdf.open(file_path) as doc:
        return len(doc)


@st.cache_data(show_spinner=False)
def render_pdf_page(file_path: str, page_index: int) -> bytes:
    with pymupdf.open(file_path) as doc:
        safe_idx = max(0, min(page_index, len(doc) - 1))
        pix = doc[safe_idx].get_pixmap(dpi=150)
        return pix.tobytes("png")


@st.dialog("Просмотр документа", width="large")
def show_pdf_dialog(pdf_path: Path) -> None:
    doc_title = get_doc_name(pdf_path.name)
    total_pages = get_pdf_page_count(str(pdf_path))
    st.subheader(f"{doc_title} ({pdf_path.name})")

    col_nav, col_dl = st.columns([2, 1])
    with col_nav:
        page_num = st.number_input(
            f"Страница (всего {total_pages})",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1,
            key=f"page_{pdf_path.name}",
        )
    with col_dl:
        st.write("")
        st.download_button(
            "Скачать PDF",
            data=pdf_path.read_bytes(),
            file_name=pdf_path.name,
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )

    img_bytes = render_pdf_page(str(pdf_path), int(page_num) - 1)
    st.image(img_bytes, use_container_width=True)


def check_password() -> bool:
    expected = os.getenv("APP_PASSWORD")
    if not expected or st.session_state.get("authenticated"):
        return True

    _, center, _ = st.columns([1, 1.4, 1])
    with center:
        st.title("Вход в систему")
        st.caption("Вопросно-ответный ассистент по строительным нормам (ГОСТ и СП)")
        with st.form("login_form"):
            pwd = st.text_input("Пароль доступа", type="password")
            submitted = st.form_submit_button("Войти", type="primary", use_container_width=True)
        if submitted:
            if pwd == expected:
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                show_notice("Неверный пароль. Попробуйте ещё раз.", kind="error")
    return False


apply_custom_styles()

if not check_password():
    st.stop()


@st.cache_resource
def init_system() -> tuple[VectorStore, RAGEngine]:
    store = VectorStore(
        persist_dir=CHROMA_DIR,
        collection_name="gost_docs",
        collection_metadata={"role": "production", "chunk_size": 1000, "chunk_overlap": 0},
    )
    if store.count() == 0:
        pages = parse_directory(DATA_DIR)
        chunks = split_pages_into_chunks(pages, chunk_size=1000, chunk_overlap=0)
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

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Документы базы")

    st.subheader("Добавить PDF")
    uploaded_file = st.file_uploader(
        "Загрузите новый стандарт (PDF)",
        type=["pdf"],
        label_visibility="collapsed",
    )
    if uploaded_file is not None and st.button(
        "Добавить в базу", type="primary", use_container_width=True
    ):
        target_path = DATA_DIR / uploaded_file.name
        target_path.write_bytes(uploaded_file.getbuffer())
        with st.spinner("Обработка и индексация документа..."):
            pages = parse_pdf(target_path)
            chunks = split_pages_into_chunks(pages, chunk_size=1000, chunk_overlap=0)
            added = store.add_chunks(chunks)
        show_notice(f"Документ добавлен ({added} фрагментов)", kind="success")
        st.rerun()

    pdf_files = sorted(DATA_DIR.glob("*.pdf"), key=lambda p: p.name.lower())
    st.subheader(f"Доступные документы ({len(pdf_files)})")
    st.caption("Нажмите на документ для просмотра")
    for pdf_path in pdf_files:
        doc_title = get_doc_name(pdf_path.name)
        file_size = format_file_size(pdf_path)
        if st.button(
            f"{doc_title}  ·  {file_size}",
            key=f"open_{pdf_path.name}",
            type="secondary",
            use_container_width=True,
        ):
            show_pdf_dialog(pdf_path)

    st.divider()
    user_questions = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    st.subheader(f"История сессии ({len(user_questions)})")
    if user_questions:
        items_html = "".join(
            f'<div class="history-item">{i}. {html.escape(q[:75])}{"..." if len(q) > 75 else ""}</div>'
            for i, q in enumerate(user_questions, start=1)
        )
        st.markdown(f'<div class="history-box">{items_html}</div>', unsafe_allow_html=True)
        if st.button("Очистить историю чата", type="primary", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    else:
        st.caption("Заданные в этой сессии вопросы появятся здесь.")

    st.divider()
    with st.expander("Параметры поиска"):
        top_k = st.slider("Количество фрагментов (top-k)", min_value=3, max_value=10, value=5)
        st.caption(f"Фрагментов в индексе: {store.count()}")

st.title("Вопросно-ответная система по ГОСТ и СП")
st.caption("Поиск требований по строительным нормам с указанием документа и пункта")

if not st.session_state.messages:
    show_notice(
        "Задайте вопрос в поле ниже — система найдёт релевантные пункты в загруженных документах.",
        kind="info",
    )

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
    st.rerun()