import re
from pathlib import Path
import pymupdf

KNOWN_DOCS = {
    "sp_54_13330_2022.pdf": "СП 54.13330.2022",
    "sp_1_13130_2020.pdf": "СП 1.13130.2020",
    "sp_2_13130_2020.pdf": "СП 2.13130.2020",
    "sp_59_13330_2020.pdf": "СП 59.13330.2020",
    "gost_27751_2014.pdf": "ГОСТ 27751-2014",
    "gost_31937_2024.pdf": "ГОСТ 31937-2024",
}

NOISE_PATTERNS = [
    r"(?i).*ООО\s*[«\"']?Вертикаль[»\"']?.*",
    r"(?i)^\s*(?:Скачать\s+)?тех\.\s*задание\s*$",
    r"(?i).*Производитель\s+в\s+России.*",
    r"(?i).*Артикул:\s*\d+.*",
    r"(?i)^\s*Арт\.\s*\S+.*",
    r"(?i)^\s*Размеры:\s*\d+.*",
    r"(?i).*Проект\s+\d+\s+раздела\s+ОДИ.*",
    r".*ÃÎÑÒ.*",
]


def get_doc_name(filename: str) -> str:
    name = filename.lower()
    if name in KNOWN_DOCS:
        return KNOWN_DOCS[name]
    return Path(filename).stem.replace("_", " ").upper()


def clean_text(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    # склейка переносов слов
    text = re.sub(r"([а-яА-ЯёЁ])-\s*\n\s*([а-яА-ЯёЁ])", r"\1\2", text)

    cleaned_lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            cleaned_lines.append("")
            continue
        if any(re.match(p, line) for p in NOISE_PATTERNS):
            continue
        cleaned_lines.append(re.sub(r"[ \t]{2,}", " ", line))

    text = "\n".join(cleaned_lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def parse_pdf(file_path: str | Path) -> list[dict]:
    path = Path(file_path)
    doc_name = get_doc_name(path.name)
    pages = []

    with pymupdf.open(path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))
            if len(text) < 30:
                continue
            pages.append({
                "doc_name": doc_name,
                "source_file": path.name,
                "page": page_num,
                "text": text,
            })

    return pages


def parse_directory(data_dir: str | Path = "data") -> list[dict]:
    data_path = Path(data_dir)
    pdf_files = sorted(data_path.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"PDF-файлы не найдены в {data_path.resolve()}")

    all_pages = []
    for pdf_file in pdf_files:
        pages = parse_pdf(pdf_file)
        print(f"{get_doc_name(pdf_file.name)}: {len(pages)} стр.")
        all_pages.extend(pages)

    return all_pages


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    result = parse_directory(project_root / "data")
    print(f"Всего страниц: {len(result)}")