from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import chromadb
from langchain_chroma import Chroma

from anime_n3_agent.chunking import load_documents
from anime_n3_agent.embeddings import get_embeddings


BASE_DIR = Path(__file__).resolve().parents[2]

CHROMA_PATH = BASE_DIR / "storage" / "chroma"

COLLECTION_NAME = "n3_grammar"


def build_index() -> None:
    """Index các bài ngữ pháp N3 vào ChromaDB."""

    # 1. Load documents
    documents = load_documents()

    print(f"Total documents: {len(documents)}")

    if len(documents) != 130:
        raise ValueError(f"Expected 130 documents, got {len(documents)}")

    # 2. Validate grammar IDs
    grammar_ids = [doc.metadata["grammar_id"] for doc in documents]

    if len(grammar_ids) != len(set(grammar_ids)):
        raise ValueError("Duplicate grammar IDs")

    # 3. Initialize ChromaDB
    CHROMA_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # 4. Initialize vector store
    vectorstore = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
    )

    # 5. Create stable IDs
    ids = [str(uuid5(NAMESPACE_URL, grammar_id)) for grammar_id in grammar_ids]

    # 6. Index documents
    batch_size = 32

    for start in range(0, len(documents), batch_size):
        end = start + batch_size

        vectorstore.add_documents(
            documents=documents[start:end],
            ids=ids[start:end],
        )

        print(f"Indexed {min(end, len(documents))}/{len(documents)}")

    # 7. Verify
    total = vectorstore._collection.count()

    print(f"\nTotal vectors in ChromaDB: {total}")
    print("Indexing completed!")


if __name__ == "__main__":
    build_index()
