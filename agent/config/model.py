from langchain_ollama import ChatOllama

def get_llm(model: str = "gemma3:4b", temperature: float = 0.2):
    return ChatOllama(model=model, temperature=temperature)
