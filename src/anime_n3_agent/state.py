from sys import audit
from typing import Literal, List, NotRequired
from langchain_core import documents
from langchain_core.documents import Document
from langgraph.graph import START, END, MessagesState


class YukiState(MessagesState):
    input_type: Literal["text", "audio"]

    documents: NotRequired[List[Document]]

    response_text: NotRequired[str]

    audit_buffer: NotRequired[bytes | None]
