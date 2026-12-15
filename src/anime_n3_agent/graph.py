from langgraph import graph
from langgraph.graph import END, START, StateGraph

from anime_n3_agent.nodes import generate_node, retrieve_node

from anime_n3_agent.state import YukiState


def build_graph():

    buider = StateGraph(YukiState)

    buider.add_node("retrieve", retrieve_node)
    buider.add_node("generate", generate_node)

    buider.add_edge(START, "retrieve")
    buider.add_edge("retrieve", "generate")
    buider.add_edge("generate", END)

    return buider.compile()


graph = build_graph()
