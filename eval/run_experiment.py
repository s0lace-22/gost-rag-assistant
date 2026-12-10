import csv
import json
import time
from pathlib import Path
from src.parser import parse_directory
from src.chunker import split_pages_into_chunks
from src.vectorstore import VectorStore
from src.rag_engine import RAGEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
TEST_SET_PATH = PROJECT_ROOT / "eval" / "test_set.json"
RESULTS_CSV = PROJECT_ROOT / "eval" / "experiment_results.csv"
SUMMARY_TXT = PROJECT_ROOT / "eval" / "experiment_summary.txt"

REFUSAL_MARKERS = (
    "нет информации",
    "отсутствует информация",
    "не содержит информации",
    "не найдено информации",
    "нет данных",
)


def prepare_store(collection_name: str, chunk_size: int, chunk_overlap: int) -> VectorStore:
    store = VectorStore(persist_dir=CHROMA_DIR, collection_name=collection_name)
    if store.count() == 0:
        print(f"\nИндексация '{collection_name}' (size={chunk_size}, overlap={chunk_overlap})...")
        pages = parse_directory(DATA_DIR)
        chunks = split_pages_into_chunks(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        store.add_chunks(chunks)
    else:
        print(f"\nКоллекция '{collection_name}' уже проиндексирована ({store.count()} чанков).")
    return store


def evaluate_config(
    config_name: str,
    collection_name: str,
    chunk_size: int,
    chunk_overlap: int,
    test_items: list[dict],
    top_k: int = 5,
) -> tuple[dict, list[dict]]:
    store = prepare_store(collection_name, chunk_size, chunk_overlap)
    engine = RAGEngine(vectorstore=store, temperature=0.1)

    rows = []
    in_base_total = 0
    doc_hits = 0
    clause_hits = 0
    rr_scores = []
    out_base_total = 0
    refusal_hits = 0
    times = []

    print(f"Прогон '{config_name}' на {len(test_items)} вопросах (top_k={top_k})...")
    for item in test_items:
        t0 = time.perf_counter()
        res = engine.answer(item["question"], top_k=top_k)
        elapsed = round(time.perf_counter() - t0, 2)
        times.append(elapsed)

        answer_text = res["answer"]
        sources = res["sources"]
        top_docs = [
            f"{s['metadata']['doc_name']} п.{s['metadata']['clause']} (dist={s['distance']})"
            for s in sources
        ]

        doc_hit = None
        clause_hit = None
        rr = None
        refusal_ok = None

        if item["type"] == "in_base":
            in_base_total += 1
            key = item["doc_key"]
            clause = item["expected_clause"]

            doc_hit = any(key in s["metadata"]["doc_name"] for s in sources)
            rr = 0.0
            for rank, s in enumerate(sources, start=1):
                if key in s["metadata"]["doc_name"] and (
                    clause in s["metadata"]["clause"] or clause in s["text"]
                ):
                    rr = round(1.0 / rank, 4)
                    break

            clause_hit = rr > 0
            doc_hits += int(doc_hit)
            clause_hits += int(clause_hit)
            rr_scores.append(rr)
        else:
            out_base_total += 1
            lower_ans = answer_text.lower()
            refusal_ok = any(marker in lower_ans for marker in REFUSAL_MARKERS)
            refusal_hits += int(refusal_ok)

        print(
            f"  [{item['id']}] {elapsed:4.2f}s | "
            f"doc={doc_hit} clause={clause_hit} rr={rr} refusal={refusal_ok}"
        )

        rows.append({
            "config": config_name,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "expected_doc": item["expected_doc"],
            "expected_clause": item["expected_clause"],
            "expected_answer": item["expected_answer"],
            "model_answer": answer_text.replace("\n", " "),
            "top_sources": " | ".join(top_docs),
            "doc_hit_at_5": doc_hit,
            "clause_hit_at_5": clause_hit,
            "reciprocal_rank": rr,
            "refusal_ok": refusal_ok,
            "latency_sec": elapsed,
            "manual_answer_ok": "",
        })
        time.sleep(0.3)

    summary = {
        "config": config_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunks_count": store.count(),
        "doc_hit_rate": round(100 * doc_hits / in_base_total, 1),
        "clause_hit_rate": round(100 * clause_hits / in_base_total, 1),
        "mrr_at_5": round(sum(rr_scores) / len(rr_scores), 3),
        "refusal_rate": round(100 * refusal_hits / out_base_total, 1),
        "avg_latency_sec": round(sum(times) / len(times), 2),
        "doc_hits_str": f"{doc_hits}/{in_base_total}",
        "clause_hits_str": f"{clause_hits}/{in_base_total}",
        "refusal_hits_str": f"{refusal_hits}/{out_base_total}",
    }
    return summary, rows


def format_table(title: str, summaries: list[dict]) -> str:
    lines = [f"\n================ {title} ================"]
    for s in summaries:
        lines.append(
            f"size={s['chunk_size']:4d}, overlap={s['chunk_overlap']:3d} | "
            f"чанков: {s['chunks_count']:4d} | "
            f"Doc Hit@5: {s['doc_hit_rate']:5.1f}% ({s['doc_hits_str']}) | "
            f"Clause Hit@5: {s['clause_hit_rate']:5.1f}% ({s['clause_hits_str']}) | "
            f"MRR@5: {s['mrr_at_5']:.3f} | "
            f"Отказ: {s['refusal_rate']:5.1f}% ({s['refusal_hits_str']}) | "
            f"Ср. время: {s['avg_latency_sec']} с"
        )
    return "\n".join(lines)


def main() -> None:
    test_items = json.loads(TEST_SET_PATH.read_text(encoding="utf-8"))

    # 5 уникальных точек («крест» вокруг опорной конфигурации 1000/200)
    configs = [
        ("size_500_ov_200", "gost_docs_500_ov200", 500, 200),
        ("size_1000_ov_200", "gost_docs", 1000, 200),
        ("size_1500_ov_200", "gost_docs_1500_ov200", 1500, 200),
        ("size_1000_ov_0", "gost_docs_1000_ov0", 1000, 0),
        ("size_1000_ov_400", "gost_docs_1000_ov400", 1000, 400),
    ]

    summary_by_name = {}
    all_rows = []
    for name, coll, size, overlap in configs:
        summary, rows = evaluate_config(name, coll, size, overlap, test_items, top_k=5)
        summary_by_name[name] = summary
        all_rows.extend(rows)

    with RESULTS_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()), delimiter=";")
        writer.writeheader()
        writer.writerows(all_rows)

    series_1 = [
        summary_by_name["size_500_ov_200"],
        summary_by_name["size_1000_ov_200"],
        summary_by_name["size_1500_ov_200"],
    ]
    series_2 = [
        summary_by_name["size_1000_ov_0"],
        summary_by_name["size_1000_ov_200"],
        summary_by_name["size_1000_ov_400"],
    ]

    report = (
        format_table("СЕРИЯ 1: ВЛИЯНИЕ chunk_size (chunk_overlap = 200)", series_1)
        + "\n"
        + format_table("СЕРИЯ 2: ВЛИЯНИЕ chunk_overlap (chunk_size = 1000)", series_2)
    )
    SUMMARY_TXT.write_text(report.strip() + "\n", encoding="utf-8")

    print(report)
    print(f"\nСводка сохранена в: {SUMMARY_TXT}")
    print(f"Подробная таблица сохранена в: {RESULTS_CSV}")


if __name__ == "__main__":
    main()