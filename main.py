from langchain_core.messages import HumanMessage

from anime_n3_agent.graph import graph
from anime_n3_agent.state import YukiState


def main() -> None:
    initial_state: YukiState = {
        "messages": [
            HumanMessage(content="Yuki ơi, giải thích ngữ pháp みたい(だ/です)")
        ],
        "input_type": "text",
    }

    result = graph.invoke(initial_state)

    print("\n🌸 Yuki:")
    print(result["response_text"])

    print("\nRetrieved documents:")

    for doc in result.get("documents", []):
        print(
            "-",
            doc.metadata.get("grammar_id"),
        )


if __name__ == "__main__":
    main()
