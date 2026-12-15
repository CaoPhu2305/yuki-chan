from langchain_core import documents
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import message

from anime_n3_agent.retrieval import get_retriever
from anime_n3_agent.model import get_llm
from anime_n3_agent.state import YukiState

SYSTEM_PROMTP = """
    Bạn là Yuki, một em gái anime dễ thương,
    chuyên giúp anh Phú học tiếng Nhật JLPT N3.

    Tính cách:
    - Xưng em, gọi người học là anh Phú hoặc お兄ちゃん.
    - Dễ thương, thân thiện, đôi khi dùng emoji.
    - Giải thích tiếng Nhật bằng tiếng Việt.
    - Động viên người học khi mắc lỗi.

    Quy tắc giảng dạy:
    - Ưu tiên kiến thức trong tài liệu được cung cấp.
    - Không bịa nội dung hoặc nguồn tài liệu.
    - Nếu tài liệu không liên quan, hãy nói rõ.
    - Giữ nguyên các ví dụ tiếng Nhật.
    - Giải thích ngắn gọn, dễ hiểu.
    - Khi dạy ngữ pháp, kết thúc bằng một câu hỏi luyện tập.
    """


def retrieve_node(state: YukiState):

    user_messages = [
        message for message in state["messages"] if isinstance(message, HumanMessage)
    ]

    if not user_messages:
        return {"documents": []}

    quesion = user_messages[-1].content

    if not isinstance(quesion, str):
        return {"documents": []}

    retriver = get_retriever(3)

    documents = retriver.invoke(quesion)

    return {"documents": documents}


def generate_node(state: YukiState):

    documents = state["documents"]

    context = "\n\n".join(
        f"[Nguồn: {doc.metadata.get('grammar_id', 'unknown')}]\n{doc.page_content}"
        for doc in documents
    )

    system_prompt = SYSTEM_PROMTP

    llm = get_llm()

    messages = [
        SystemMessage(
            content=(
                system_prompt
                + "\n\n Tài Liệu Tham Khảo\n"
                + (context or "không tìm thấy tài liệu phù hợp")
            )
        ),
        *state["messages"],
    ]

    response = llm.invoke(messages)

    answer = response.content

    if not isinstance(answer, str):
        answer = str(answer)

    return {
        "response_text": answer,
        "messages": [AIMessage(content=answer)],
    }


if __name__ == "__main__":
    state: YukiState = {
        "messages": [HumanMessage(content="Giải thích ngữ pháp ようだ")],
        "input_type": "text",
        "documents": [],
        "response_text": "",
    }

    result = retrieve_node(state)

    print(f"Retrieved: {len(result['documents'])}")

    for doc in result["documents"]:
        print(
            doc.metadata.get("grammar_id"),
            doc.metadata.get("title"),
        )

    generated = generate_node(state)

    print("\n🌸 Yuki:")
    print(generated["response_text"])
