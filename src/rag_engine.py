import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from src.vectorstore import VectorStore

load_dotenv()

SYSTEM_PROMPT = (
    "Ты — справочный ассистент по строительным нормам РФ (ГОСТ, СНиП, СП). "
    "Отвечай строго на основе переданного контекста. "
    "В ответе обязательно указывай название документа и номер пункта из контекста. "
    "Если в предоставленных фрагментах нет ответа на вопрос, прямо напиши: "
    "«В загруженной базе документов нет информации для ответа на этот вопрос». "
    "Не додумывай цифры, требования и ссылки."
)


class RAGEngine:
    def __init__(
        self,
        vectorstore: VectorStore,
        model_name: str = "yandexgpt/latest",
        temperature: float = 0.1,
    ):
        self.api_key = os.getenv("YANDEX_API_KEY")
        self.folder_id = os.getenv("YANDEX_FOLDER_ID")
        if not self.api_key or not self.folder_id:
            raise ValueError("Не заданы YANDEX_API_KEY или YANDEX_FOLDER_ID в .env")

        self.vectorstore = vectorstore
        self.model_uri = f"gpt://{self.folder_id}/{model_name}"
        self.temperature = temperature
        self.ai_client = OpenAI(
            api_key=self.api_key,
            base_url="https://llm.api.cloud.yandex.net/v1",
            project=self.folder_id,
        )

    @staticmethod
    def _format_context(chunks: list[dict]) -> str:
        parts = []
        for i, item in enumerate(chunks, start=1):
            meta = item["metadata"]
            header = f"[Фрагмент {i} | {meta['doc_name']}, п. {meta['clause']}, стр. {meta['page']}]"
            parts.append(f"{header}\n{item['text']}")
        return "\n\n".join(parts)

    def answer(self, query: str, top_k: int = 5) -> dict:
        hits = self.vectorstore.search(query, top_k=top_k)
        context = self._format_context(hits)

        user_message = f"Контекст:\n{context}\n\nВопрос: {query}"
        response = self.ai_client.chat.completions.create(
            model=self.model_uri,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=self.temperature,
            max_tokens=1000,
        )

        return {
            "answer": response.choices[0].message.content,
            "sources": hits,
        }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    store = VectorStore(persist_dir=project_root / "chroma_db")
    engine = RAGEngine(vectorstore=store)

    print("Консольный тест RAG (для выхода введите 'exit'):")
    while True:
        question = input("\nВопрос: ").strip()
        if not question or question.lower() in {"exit", "quit", "выход"}:
            break

        result = engine.answer(question, top_k=5)
        print("\nОтвет:\n" + result["answer"])
        print("\nИспользованные источники:")
        for s in result["sources"]:
            m = s["metadata"]
            print(f"- {m['doc_name']}, п. {m['clause']}, стр. {m['page']} (dist={s['distance']})")