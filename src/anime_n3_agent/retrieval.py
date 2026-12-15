from pathlib import Path
from re import search

from anime_n3_agent import embeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from anime_n3_agent.embeddings import get_embeddings


BASE_DIR = Path(__file__).resolve().parents[2]

CHROMA_PATH = BASE_DIR / "storage" / "chroma"

COLLECTION_NAME = "n3_grammar"


def get_retriever(k: int = 3):
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_PATH),
    )

    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def search_grammar(query: str, k: int = 3):
    retriver = get_retriever(k)
    return retriver.invoke(query)


def main() -> None:
    print("🌸 Yuki N3 - Retrieval Testing")
    print("Nhập 'exit' để thoát.\n")

    retriever = get_retriever(k=3)

    while True:
        query = input("Anh Phú: ").strip()

        if query.lower() in {"exit", "quit"}:
            break

        if not query:
            continue

        documents = retriever.invoke(query)

        print(f"\nTìm thấy {len(documents)} kết quả:\n")

        for index, doc in enumerate(documents, start=1):
            print(f"--- Kết quả {index} ---")
            print(f"Grammar ID: {doc.metadata.get('grammar_id')}")
            print(f"Title: {doc.metadata.get('title')}")
            print(f"Source: {doc.metadata.get('source')}")
            print()
            print(doc.page_content[:700])
            print()


if __name__ == "__main__":
    main()
