import os
import time
from pathlib import Path
import chromadb
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

load_dotenv()


def resolve_persist_dir(persist_dir: Path | str) -> Path:
    """Перенаправляет хранилище в ASCII-путь на Windows, если путь содержит кириллицу."""
    path = Path(persist_dir).resolve()
    if os.name == "nt" and not str(path).isascii():
        fallback = Path("C:/Users/Public/gost_rag_chroma_db")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback
    path.mkdir(parents=True, exist_ok=True)
    return path


class VectorStore:
    def __init__(
        self,
        persist_dir: str | Path = "chroma_db",
        collection_name: str = "gost_docs",
        collection_metadata: dict | None = None,
    ):
        self.api_key = os.getenv("YANDEX_API_KEY")
        self.folder_id = os.getenv("YANDEX_FOLDER_ID")
        if not self.api_key or not self.folder_id:
            raise ValueError("Не заданы YANDEX_API_KEY или YANDEX_FOLDER_ID в .env")

        self.ai_client = OpenAI(
            api_key=self.api_key,
            base_url="https://llm.api.cloud.yandex.net/v1",
            project=self.folder_id,
            timeout=60.0,
            max_retries=3,
        )

        resolved_dir = resolve_persist_dir(persist_dir)
        self.db_client = chromadb.PersistentClient(path=str(resolved_dir))
        self.collection_name = collection_name
        self.collection_metadata = {"hnsw:space": "cosine"}
        if collection_metadata:
            self.collection_metadata.update(collection_metadata)

        self.collection = self.db_client.get_or_create_collection(
            name=collection_name,
            metadata=self.collection_metadata,
        )

    def get_metadata(self) -> dict:
        """Возвращает сохранённые метаданные коллекции (включая параметры чанкинга)."""
        return dict(self.collection.metadata or {})

    def _get_embedding(self, text: str, is_query: bool = False) -> list[float]:
        model_type = "text-search-query" if is_query else "text-search-doc"
        model_uri = f"emb://{self.folder_id}/{model_type}/latest"

        for attempt in range(5):
            try:
                response = self.ai_client.embeddings.create(
                    model=model_uri,
                    input=text,
                    encoding_format="float",
                )
                return response.data[0].embedding
            except RateLimitError:
                time.sleep(1.0 * (attempt + 1))

        raise RuntimeError("Превышен лимит запросов к API эмбеддингов Yandex.")

    def count(self) -> int:
        return self.collection.count()

    def clear(self) -> None:
        self.db_client.delete_collection(name=self.collection_name)
        self.collection = self.db_client.get_or_create_collection(
            name=self.collection_name,
            metadata=self.collection_metadata,
        )

    def add_chunks(self, chunks: list[dict], batch_size: int = 50) -> int:
        total = len(chunks)
        ids, docs, metas, embeddings = [], [], [], []

        for idx, chunk in enumerate(chunks, start=1):
            vector = self._get_embedding(chunk["text"], is_query=False)
            ids.append(chunk["id"])
            docs.append(chunk["text"])
            metas.append(chunk["metadata"])
            embeddings.append(vector)

            # Небольшая пауза, чтобы не упираться в лимит запросов API
            time.sleep(0.11)

            if len(ids) >= batch_size or idx == total:
                self.collection.upsert(
                    ids=ids,
                    documents=docs,
                    metadatas=metas,
                    embeddings=embeddings,
                )
                ids, docs, metas, embeddings = [], [], [], []
                print(f"Проиндексировано: {idx}/{total}")

        return total

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_vector = self._get_embedding(query, is_query=True)
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
        )

        found = []
        for text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            found.append({
                "text": text,
                "metadata": meta,
                "distance": round(float(dist), 4),
            })
        return found


if __name__ == "__main__":
    from src.parser import parse_directory
    from src.chunker import split_pages_into_chunks

    project_root = Path(__file__).resolve().parent.parent
    store = VectorStore(
        persist_dir=project_root / "chroma_db",
        collection_name="gost_docs",
        collection_metadata={"role": "production", "chunk_size": 1000, "chunk_overlap": 0},
    )

    if store.count() == 0:
        pages = parse_directory(project_root / "data")
        chunks = split_pages_into_chunks(pages, chunk_size=1000, chunk_overlap=0)
        store.add_chunks(chunks)
    else:
        print(f"В базе уже есть чанков: {store.count()}")

    test_query = "На какие категории подразделяется техническое состояние зданий?"
    hits = store.search(test_query, top_k=3)
    print(f"\nЗапрос: {test_query}")
    for i, hit in enumerate(hits, start=1):
        m = hit["metadata"]
        print(f"{i}. {m['doc_name']}, п. {m['clause']}, стр. {m['page']} (dist={hit['distance']})")