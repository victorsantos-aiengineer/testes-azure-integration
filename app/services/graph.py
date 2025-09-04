# app/services/graph.py
from typing import Dict, Any, List, TypedDict

from langgraph.graph import StateGraph, START, END
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    BaseMessage,
)

from langchain_openai import AzureChatOpenAI

from app.core.config import get_settings
from app.loaders.prompt_loader import load_prompt, render_system_prompt


# Estado do grafo (tipagem simples)
class GraphState(TypedDict, total=False):
    messages: List[BaseMessage]


def _build_llm() -> AzureChatOpenAI:
    """
    Constrói o cliente do Azure OpenAI usando variáveis do .env.
    (lazy load) para não falhar no import se .env ainda não existe.
    """
    settings = get_settings()
    return AzureChatOpenAI(
        azure_deployment=settings.AZURE_OPENAI_DEPLOYMENT,
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        api_version=settings.AZURE_OPENAI_API_VERSION,
        api_key=settings.AZURE_OPENAI_API_KEY,
        temperature=0.2,
    )


def build_graph(domain: str):
    """
    Grafo mínimo:
      START -> system_node -> llm_node -> END
    """
    # Carrega e renderiza o prompt do domínio a partir do YAML
    spec = load_prompt(domain)              # ex.: prompts/lubrificantes.yaml
    system_prompt = render_system_prompt(spec)

    llm = _build_llm()

    def system_node(state: GraphState) -> GraphState:
        msgs: List[BaseMessage] = [SystemMessage(content=system_prompt)] + state.get("messages", [])
        return {"messages": msgs}

    def llm_node(state: GraphState) -> GraphState:
        msgs: List[BaseMessage] = state["messages"]
        resp = llm.invoke(msgs)
        return {"messages": msgs + [resp]}

    graph = StateGraph(GraphState)  # tipagem do estado
    graph.add_node("system", system_node)
    graph.add_node("llm", llm_node)
    graph.add_edge(START, "system")
    graph.add_edge("system", "llm")
    graph.add_edge("llm", END)
    return graph.compile()


def run_chat(domain: str, user_message: str, history: List[Dict[str, str]] | None) -> str:
    """
    Executa o grafo com histórico opcional e retorna o texto da resposta.
    history: [{"role": "user" | "assistant", "content": "..."}]
    """
    messages: List[BaseMessage] = []

    # Histórico opcional
    if history:
        for item in history:
            role = (item.get("role") or "user").lower()
            content = item.get("content", "")
            if not content:
                continue
            if role == "assistant":
                messages.append(AIMessage(content=content))
            else:
                messages.append(HumanMessage(content=content))

    # Mensagem atual do usuário
    messages.append(HumanMessage(content=user_message))

    # Executa o grafo
    graph = build_graph(domain)
    result = graph.invoke({"messages": messages})
    last = result["messages"][-1]
    return getattr(last, "content", "")
