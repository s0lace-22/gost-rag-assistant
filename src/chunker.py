import re
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Поиск номеров пунктов в начале строки: 4.1, 5.3.3.14, А.2 и т.п.
CLAUSE_RE = re.compile(
    r"(?m)^((?:[А-ЯЁ]\.\d{1,2}(?:\.\d{1,2}){0,2})|(?:[1-9]\d?(?:\.\d{1,2}){1,3}))(?=\s+[А-ЯЁа-яё«\"(])"
)


def extract_clauses(text: str) -> list[str]:
    return CLAUSE_RE.findall(text)


def split_pages_into_chunks(
    pages: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    current_doc = None
    current_clause = "Общие положения"

    for page_data in pages:
        doc_name = page_data["doc_name"]
        source_file = page_data["source_file"]
        page_num = page_data["page"]

        if doc_name != current_doc:
            current_doc = doc_name
            current_clause = "Общие положения"

        page_chunks = splitter.split_text(page_data["text"])

        for idx, chunk_text in enumerate(page_chunks):
            found = extract_clauses(chunk_text)
            if found:
                clause_label = found[0] if len(found) == 1 else f"{found[0]}–{found[-1]}"
                current_clause = found[-1]
            else:
                clause_label = current_clause

            chunks.append({
                "id": f"{source_file}_p{page_num}_c{idx}",
                "text": chunk_text,
                "metadata": {
                    "doc_name": doc_name,
                    "source_file": source_file,
                    "page": page_num,
                    "clause": clause_label,
                },
            })

    return chunks


if __name__ == "__main__":
    from src.parser import parse_directory

    project_root = Path(__file__).resolve().parent.parent
    pages = parse_directory(project_root / "data")
    chunks = split_pages_into_chunks(pages, chunk_size=1000, chunk_overlap=200)
    print(f"Всего чанков: {len(chunks)}")

    # Вывод метаданных пары чанков для проверки распознавания пунктов
    for item in chunks[20:23]:
        print(item["id"], item["metadata"])