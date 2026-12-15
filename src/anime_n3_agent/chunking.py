import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter


BASE_DIR = Path(__file__).resolve().parents[2]

MARKDOWN_PATH = (
    BASE_DIR / "documents" / "JLPT_N3_Ngu_Phap_Tieng_Viet_RAG_Hoan_Thien 1.md"
)


def load_documents() -> list[Document]:
    """Tách Markdown thành từng bài ngữ pháp N3."""

    markdown = MARKDOWN_PATH.read_text(encoding="utf-8")

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("##", "grammar"),
        ],
        strip_headers=False,
    )

    sections = splitter.split_text(markdown)

    documents: list[Document] = []

    for section in sections:
        title = section.metadata.get("grammar", "")

        # Chỉ lấy heading: ## 001. ..., ## 002. ...
        if not re.match(r"^\d{3}\.\s", title):
            continue

        match = re.search(
            r"\*\*Mã ngữ pháp:\*\*\s*`([^`]+)`",
            section.page_content,
        )

        if match is None:
            raise ValueError(f"Missing grammar ID: {title}")

        documents.append(
            Document(
                page_content=section.page_content,
                metadata={
                    "grammar_id": match.group(1),
                    "title": title,
                    "level": "N3",
                    "source": MARKDOWN_PATH.name,
                },
            )
        )

    return documents


if __name__ == "__main__":
    documents = load_documents()

    print(f"Total documents: {len(documents)}")

    assert len(documents) == 130

    print("\nFirst document:")
    print(documents[0].metadata)
    print(documents[0].page_content[:500])
