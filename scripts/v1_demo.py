import sys
from langchain_core.messages import HumanMessage
from agent.graph_v1 import build_graph_v1

BANNER = """
========================================
   Demo: ReportAgent V1 
   - Un solo nodo LLM
   - Lee data/data.csv y resume métricas
========================================
"""

def single_turn(question: str):
    app = build_graph_v1()
    result = app.invoke({"messages":[HumanMessage(content=question)]})
    # result["messages"] es una lista; el último es la respuesta del LLM
    msg = result["messages"][-1]
    print(BANNER)
    print(f"Usuario: {question}")
    print(f"Agente : {msg.content}")

def interactive_chat():
    app = build_graph_v1()
    print(BANNER)
    print("Escribe tu consulta (o 'salir')\n")
    state = {"messages": []}
    while True:
        try:
            q = input("Usuario> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSaliendo…")
            break
        if q.lower() in {"salir", "exit", "quit"}:
            print("¡Hasta luego!")
            break
        state["messages"].append(HumanMessage(content=q))
        state = app.invoke(state)
        print("Agente >", state["messages"][-1].content, "\n")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        single_turn(" ".join(sys.argv[1:]))
    else:
        interactive_chat()
