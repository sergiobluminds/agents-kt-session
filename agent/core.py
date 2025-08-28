# agent/core.py
from __future__ import annotations
from typing import TypedDict
from dataclasses import dataclass
from datetime import datetime

from langgraph.graph import StateGraph, START, END


# ---- Estado mínimo para LangGraph ----
class AgentState(TypedDict, total=False):
    input: str
    response: str


@dataclass
class AgentConfig:
    name: str = "ReportAgentV1"
    locale: str = "es"
    model: str = "gemma3:4b"
    temperature: float = 0.2
    csv_path: str = "data/data.csv"

class AgentV1:
    """
    Agente básico con LangGraph:
    - 1 nodo (answer_node)
    - Sin herramientas
    - Sin memoria
    - Reglas simples para demo
    """
    def __init__(self, config: AgentConfig | None = None):
        self.config = config or AgentConfig()
        self._graph = self._build_graph()

    # ---- Nodo: genera respuesta con reglas simples ----
    def _answer_node(self, state: AgentState) -> AgentState:
        text = (state.get("input") or "").lower().strip()

        # Regla 1: saludo
        if any(w in text for w in ("hola", "buenas", "hey")):
            resp = "¡Hola! Soy tu agente de reportes (V1). ¿Qué te gustaría consultar?"
        # Regla 2: reporte de ventas
        elif "reporte" in text and ("venta" in text or "ventas" in text):
            today = datetime.now().strftime("%Y-%m-%d")
            resp = (
                f"Reporte de ventas — {today}\n"
                f"- Total: 125,430 USD\n"
                f"- Unidades: 2,341\n"
                f"- Top categoría: Electrónicos\n"
                f"(V1: datos simulados, sin herramientas ni memoria)"
            )
        # Regla 3: fallback
        else:
            resp = (
                "Puedo responder consultas básicas (ej.: 'dame el reporte de ventas'). "
                "Esta es la Versión 1 (sin herramientas ni memoria)."
            )

        return {"response": resp}

    # ---- Grafo mínimo ----
    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("answer_node", self._answer_node)
        g.add_edge(START, "answer_node")
        g.add_edge("answer_node", END)
        return g.compile()

    # ---- Punto de entrada para la demo ----
    def respond(self, user_input: str) -> str:
        out: AgentState = self._graph.invoke({"input": user_input})
        return out.get("response", "")
