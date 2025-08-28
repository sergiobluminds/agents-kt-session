from typing import Dict, Any
import pandas as pd
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from agent.config.model import get_llm
from agent.core import AgentConfig

def load_metrics_from_csv(path: str = "data/data.csv") -> Dict[str, Any]:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        return {
            "ok": False,
            "summary": "No se encontró data.csv. Coloca un archivo en data/data.csv."
        }

    if df.empty or "amount" not in df.columns:
        return {"ok": False, "summary": "CSV vacío o sin columna 'amount'."}

    total_sales = float(df["amount"].sum())
    n_rows = int(len(df))

    top_category = "N/A"
    if "category" in df.columns:
        top = df.groupby("category")["amount"].sum().sort_values(ascending=False)
        if len(top) > 0:
            top_category = str(top.index[0])

    summary = (
        f"Total ventas: {total_sales:,.2f}\n"
        f"Registros: {n_rows}\n"
        f"Top categoría: {top_category}"
    )
    return {"ok": True, "summary": summary}


def llm_node_v1(state: dict) -> dict:
    cfg: AgentConfig = state.get("config") or AgentConfig()

    # 1) Calcula métricas del CSV fuera del LLM
    metrics = load_metrics_from_csv(cfg.csv_path)
    if not metrics.get("ok"):
        return {
            "messages": [
                AIMessage(content="Falta el CSV para generar el resumen de ventas. Por favor, proporciónalo.")
            ],
            "config": cfg,
        }

    # 2) Prepara LLM
    llm = get_llm(cfg.model, cfg.temperature)

    # Último mensaje humano
    user_text = ""
    for m in reversed(state.get("messages", [])):
        if getattr(m, "type", "") == "human":
            user_text = m.content
            break
    if not user_text:
        user_text = "Dame un resumen del estado de ventas."

    # 3) Prompt simple: sistema + humano con contexto
    system = SystemMessage(
        content=(
            "Eres un agente de reportes V1. Responde en español, breve y claro. "
            "Además SIEMPRE responde en base al contexto, no inventes nada"
            
        )
    )
    human = HumanMessage(
        content=(
            f"Contexto:\n{metrics['summary']}\n\n"
            f"Pregunta: {user_text}\n\n"
            "Responde como un asistente util"
        )
    )

    ai_msg = llm.invoke([system, human])
    if not isinstance(ai_msg, AIMessage):
        ai_msg = AIMessage(content=str(ai_msg))

    return {"messages": [ai_msg], "config": cfg}