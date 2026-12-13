import argparse
import csv
import json
import time
from pathlib import Path
from src.parser import parse_directory
from src.chunker import extract_clauses, split_pages_into_chunks
from src.vectorstore import VectorStore
from src.rag_engine import RAGEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
TEST_SET_PATH = PROJECT_ROOT / "eval" / "test_set.json"
HOLDOUT_SET_PATH = PROJECT_ROOT / "eval" / "holdout_set.json"
RESULTS_CSV = PROJECT_ROOT / "eval" / "experiment_results.csv"
SUMMARY_TXT = PROJECT_ROOT / "eval" / "experiment_summary.txt"
HOLDOUT_CSV = PROJECT_ROOT / "eval" / "holdout_results.csv"
HOLDOUT_SUMMARY_TXT = PROJECT_ROOT / "eval" / "holdout_summary.txt"

REFUSAL_MARKERS = (
    "нет информации",
    "отсутствует информация",
    "не содержит информации",
    "не найдено информации",
    "нет данных",
)


def is_exact_clause_hit(chunk_text: str, meta_clause: str, expected_clause: str) -> bool:
    """
    Точное сопоставление номера пункта стандарта:
    - сравнивает номера целиком (4.2.1 не совпадёт с 4.2.18);
    - отличает заголовок/текст самого пункта от перекрёстной ссылки внутри текста
      за счёт использования CLAUSE_RE (начало строки + пробел перед текстом пункта);
    - учитывает наследование метаданных для продолжений многоабзацных пунктов.
    """
    # 1. Заголовки пунктов непосредственно в тексте чанка (без перекрёстных ссылок)
    clauses_in_text = extract_clauses(chunk_text)
    if expected_clause in clauses_in_text:
        return True

    # 2. Точное совпадение с метаданными (продолжение пункта на следующем чанке)
    meta_str = (meta_clause or "").strip()
    if meta_str == expected_clause:
        return True

    # 3. Точные границы диапазона в метаданных (например, "4.2.26–4.2.27")
    if "–" in meta_str:
        start_c, end_c = (part.strip() for part in meta_str.split("–", 1))
        if expected_clause in (start_c, end_c):
            return True

    return False


def prepare_store(collection_name: str, chunk_size: int, chunk_overlap: int) -> VectorStore:
    expected_meta = {
        "role": "experiment",
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }
    store = VectorStore(
        persist_dir=CHROMA_DIR,
        collection_name=collection_name,
        collection_metadata=expected_meta,
    )
    actual_meta = store.get_metadata()
    params_match = (
        actual_meta.get("chunk_size") == chunk_size
        and actual_meta.get("chunk_overlap") == chunk_overlap
    )

    if store.count() == 0 or not params_match:
        if store.count() > 0:
            print(
                f"\n[ПРОВЕРКА] В коллекции '{collection_name}' метаданные {actual_meta} "
                f"не совпадают с ({chunk_size}/{chunk_overlap}) — очистка и переиндексация..."
            )
            store.clear()
        else:
            print(
                f"\nИндексация '{collection_name}' "
                f"(size={chunk_size}, overlap={chunk_overlap})..."
            )
        pages = parse_directory(DATA_DIR)
        chunks = split_pages_into_chunks(
            pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        store.add_chunks(chunks)
    else:
        print(
            f"\n[OK] Коллекция '{collection_name}' прошла проверку параметров "
            f"(size={actual_meta['chunk_size']}, overlap={actual_meta['chunk_overlap']}, "
            f"чанков={store.count()})."
        )

    # Финальная контрольная сверка перед началом прогона
    verified = store.get_metadata()
    assert verified.get("chunk_size") == chunk_size, f"Несовпадение chunk_size: {verified}"
    assert verified.get("chunk_overlap") == chunk_overlap, f"Несовпадение chunk_overlap: {verified}"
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
    actual_meta = store.get_metadata()
    engine = RAGEngine(vectorstore=store, temperature=0.1)

    rows = []
    in_base_total = 0
    doc_hits = 0
    clause_hits = 0
    unjustified_refusals = 0
    rr_scores = []
    out_base_total = 0
    refusal_hits = 0
    times = []

    print(f"Прогон '{config_name}' ({collection_name}) на {len(test_items)} вопросах...")
    for item in test_items:
        t0 = time.perf_counter()
        res = engine.answer(item["question"], top_k=top_k)
        elapsed = round(time.perf_counter() - t0, 2)
        times.append(elapsed)

        answer_text = res["answer"]
        lower_ans = answer_text.lower()
        sources = res["sources"]
        top_docs = [
            f"{s['metadata']['doc_name']} п.{s['metadata']['clause']} (dist={s['distance']})"
            for s in sources
        ]

        doc_hit = None
        clause_hit = None
        rr = None
        refusal_ok = None
        unjustified_refusal = False

        if item["type"] == "in_base":
            in_base_total += 1
            key = item["doc_key"]
            clause = item["expected_clause"]

            doc_hit = any(key in s["metadata"]["doc_name"] for s in sources)
            rr = 0.0
            for rank, s in enumerate(sources, start=1):
                if key in s["metadata"]["doc_name"] and is_exact_clause_hit(
                    s["text"], s["metadata"]["clause"], clause
                ):
                    rr = round(1.0 / rank, 4)
                    break

            clause_hit = rr > 0
            doc_hits += int(doc_hit)
            clause_hits += int(clause_hit)
            rr_scores.append(rr)

            # Отдельно фиксируем полный необоснованный отказ на вопросе по базе
            unjustified_refusal = (
                any(marker in lower_ans for marker in REFUSAL_MARKERS)
                and len(answer_text.strip()) < 120
            )
            unjustified_refusals += int(unjustified_refusal)
        else:
            out_base_total += 1
            refusal_ok = any(marker in lower_ans for marker in REFUSAL_MARKERS)
            refusal_hits += int(refusal_ok)

        print(
            f"  [{item['id']}] {elapsed:4.2f}s | doc={doc_hit} clause={clause_hit} "
            f"rr={rr} unjust_ref={unjustified_refusal} out_ref={refusal_ok}"
        )

        rows.append({
            "config": config_name,
            "collection_name": collection_name,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "verified_chunk_size": actual_meta.get("chunk_size"),
            "verified_chunk_overlap": actual_meta.get("chunk_overlap"),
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
            "unjustified_refusal": unjustified_refusal,
            "unsupported_claim_or_ref": "",
            "latency_sec": elapsed,
            "manual_answer_ok": "",
            "evaluation_note": "",
        })
        time.sleep(0.3)

    summary = {
        "config": config_name,
        "collection_name": collection_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunks_count": store.count(),
        "doc_hit_rate": round(100 * doc_hits / in_base_total, 1),
        "clause_hit_rate": round(100 * clause_hits / in_base_total, 1),
        "mrr_at_5": round(sum(rr_scores) / len(rr_scores), 3),
        "unjustified_refusals": unjustified_refusals,
        "in_base_total": in_base_total,
        "out_refusal_hits": refusal_hits,
        "out_base_total": out_base_total,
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
            f"size={s['chunk_size']:4d}, overlap={s['chunk_overlap']:3d} "
            f"[{s['collection_name']}] | чанков: {s['chunks_count']:4d} | "
            f"Doc Hit@5: {s['doc_hit_rate']:5.1f}% ({s['doc_hits_str']}) | "
            f"Clause Hit@5: {s['clause_hit_rate']:5.1f}% ({s['clause_hits_str']}) | "
            f"MRR@5: {s['mrr_at_5']:.3f} | "
            f"Необосн. отказы: {s['unjustified_refusals']}/{s['in_base_total']} | "
            f"Отказ вне базы: {s['refusal_hits_str']} | "
            f"Ср. время: {s['avg_latency_sec']} с"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Запуск независимой проверки 1000/0 против 1000/200 на eval/holdout_set.json",
    )
    args = parser.parse_args()

    if args.holdout:
        test_items = json.loads(HOLDOUT_SET_PATH.read_text(encoding="utf-8"))
        configs = [
            ("size_1000_ov_0", "exp_size_1000_ov_0", 1000, 0),
            ("size_1000_ov_200", "exp_size_1000_ov_200", 1000, 200),
        ]
        out_csv, out_txt = HOLDOUT_CSV, HOLDOUT_SUMMARY_TXT
    else:
        test_items = json.loads(TEST_SET_PATH.read_text(encoding="utf-8"))
        # Все 5 коллекций изолированы от рабочего индекса gost_docs
        configs = [
            ("size_500_ov_200", "exp_size_500_ov_200", 500, 200),
            ("size_1000_ov_200", "exp_size_1000_ov_200", 1000, 200),
            ("size_1500_ov_200", "exp_size_1500_ov_200", 1500, 200),
            ("size_1000_ov_0", "exp_size_1000_ov_0", 1000, 0),
            ("size_1000_ov_400", "exp_size_1000_ov_400", 1000, 400),
        ]
        out_csv, out_txt = RESULTS_CSV, SUMMARY_TXT

    summary_by_name = {}
    all_rows = []
    for name, coll, size, overlap in configs:
        summary, rows = evaluate_config(name, coll, size, overlap, test_items, top_k=5)
        summary_by_name[name] = summary
        all_rows.extend(rows)

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()), delimiter=";")
        writer.writeheader()
        writer.writerows(all_rows)

    if args.holdout:
        report = format_table(
            "НЕЗАВИСИМАЯ ПРОВЕРКА (HOLDOUT): 1000/0 vs 1000/200",
            [summary_by_name["size_1000_ov_0"], summary_by_name["size_1000_ov_200"]],
        )
    else:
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

    out_txt.write_text(report.strip() + "\n", encoding="utf-8")
    print(report)
    print(f"\nСводка сохранена в: {out_txt}")
    print(f"Подробная таблица сохранена в: {out_csv}")


if __name__ == "__main__":
    main()