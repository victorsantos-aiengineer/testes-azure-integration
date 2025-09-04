from typing import Dict, Any, List, TypedDict
import re

from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_openai import AzureChatOpenAI

from app.core.config import get_settings
from app.services.graph import build_graph  # grafo do agente por domínio


# estado compartilhado do grafo do orquestrador
class OrchestratorState(TypedDict, total=False):
    messages: List[BaseMessage]
    domain: str  # "rh" | "lubrificantes"


# --- Classificador simples: heurística + fallback LLM (curto e barato) ---

RH_HINTS = [
    r"\bRH\b", r"recursos humanos", r"pol[ií]tica(s)?", r"benef[ií]cios",
    r"avalia(ç|c)[aã]o de desempenho", r"performance", r"viagem",
    r"seguran[çc]a da informa", r"GDPR|LGPD|privacidade", r"desligamento",
    r"\bDEI\b", r"diversidade|inclus[aã]o|equidade",
]
LUB_HINTS = [
    r"lubrificante|lubrificantes|óleo|oleo|lub",
    r"\bSAE\b|\bAPI\b|\bACEA\b|\bOEM\b",
    r"5w[- ]?30|0w[- ]?20|10w[- ]?40|5w[- ]?40",
    r"viscosidade|troca de [óo]leo|motor|transmiss[aã]o",
]

def _rule_based_domain(text: str) -> str | None:
    t = text.lower()
    if any(re.search(p, t, flags=re.I) for p in LUB_HINTS):
        return "lubrificantes"
    if any(re.search(p, t, flags=re.I) for p in RH_HINTS):
        return "rh"
    return None

def _llm_classify(text: str) -> str:
    """
    Fallback baratinho: prompt curtíssimo para classificar entre dois rótulos.
    Retorna "rh" ou "lubrificantes".
    """
    settings = get_settings()
    llm = AzureChatOpenAI(
        azure_deployment=settings.AZURE_OPENAI_DEPLOYMENT,
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        api_version=settings.AZURE_OPENAI_API_VERSION,
        api_key=settings.AZURE_OPENAI_API_KEY,
        temperature=0,
    )
    system = (
        "Classifique a pergunta do usuário APENAS como 'rh' ou 'lubrificantes'. "
        "Regra: RH = políticas, performance, viagens, compliance; "
        "Lubrificantes = SAE/API/ACEA, viscosidade, óleo, motor, transmissão. "
        "Responda só com uma palavra: rh ou lubrificantes."
    )
    msg = [({"type": "system", "content": system}), ({"type": "human", "content": text})]
    # LangChain aceita messages como objetos; para manter simples:
    completion = llm.invoke([HumanMessage(content=f"{system}\n\nUSER: {text}\n\nLABEL:")])
    label = (completion.content or "").strip().lower()
    return "lubrificantes" if "lub" in label else "rh"

def classify_domain_node(state: OrchestratorState) -> OrchestratorState:
    # pega última mensagem do usuário (a última HumanMessage do estado)
    last_user = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
    text = last_user.content if last_user else ""
    domain = _rule_based_domain(text)
    if not domain:
        domain = _llm_classify(text)
    return {"domain": domain, "messages": state["messages"]}


# --- Nós que delegam para os grafos dos agentes ---

def agent_node_factory(domain: str):
    compiled = build_graph(domain)  # compila uma vez por domínio
    def _node(state: OrchestratorState) -> OrchestratorState:
        # repassa o estado de mensagens para o grafo do agente
        out = compiled.invoke({"messages": state["messages"]})
        return {"messages": out["messages"], "domain": domain}
    return _node


# --- Grafo do orquestrador ---

def build_orchestrator_graph():
    """
    START -> classify -> (rh_agent | lub_agent) -> END
    """
    graph = StateGraph(OrchestratorState)

    graph.add_node("classify", classify_domain_node)
    graph.add_node("rh_agent", agent_node_factory("rh"))
    graph.add_node("lub_agent", agent_node_factory("lubrificantes"))

    # fluxo inicial
    graph.add_edge(START, "classify")

    # roteamento condicional
    def router(state: OrchestratorState) -> str:
        return "rh_agent" if state.get("domain") == "rh" else "lub_agent"

    graph.add_conditional_edges("classify", router, {"rh_agent": "rh_agent", "lub_agent": "lub_agent"})
    graph.add_edge("rh_agent", END)
    graph.add_edge("lub_agent", END)

    return graph.compile()


def run_orchestrated_chat(user_message: str, history: List[Dict[str, str]] | None) -> tuple[str, str]:
    """
    Executa o orquestrador; retorna (reply, domain_escolhido)
    """
    from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, SystemMessage  # lazy import

    messages: List[BaseMessage] = []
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

    messages.append(HumanMessage(content=user_message))

    graph = build_orchestrator_graph()
    result = graph.invoke({"messages": messages})
    final_messages = result["messages"]
    reply = getattr(final_messages[-1], "content", "")
    chosen = result.get("domain", "rh")
    return reply, chosen
