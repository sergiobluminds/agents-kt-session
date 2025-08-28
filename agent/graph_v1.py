from langgraph.graph import StateGraph, MessagesState, END
from agent.nodes.llm_node_v1 import llm_node_v1

def build_graph_v1():
    graph = StateGraph(MessagesState)

    graph.add_node("llm", llm_node_v1)

    # Entrada -> llm -> END
    graph.set_entry_point("llm")
    graph.add_edge("llm", END)

    return graph.compile()
