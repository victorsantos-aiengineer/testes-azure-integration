from fastapi import APIRouter
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.graph import run_chat
from app.services.orchestrator import run_orchestrated_chat

router = APIRouter(prefix="/chat", tags=["chat"])

@router.post("", response_model=ChatResponse)
def chat(req: ChatRequest):
    history = [h.model_dump() for h in (req.history or [])]

    if req.domain == "auto":
        reply, chosen = run_orchestrated_chat(user_message=req.message, history=history)
        return ChatResponse(reply=reply, domain=chosen)

    # domínio explícito: chama agente diretamente
    reply = run_chat(domain=req.domain, user_message=req.message, history=history)
    return ChatResponse(reply=reply, domain=req.domain)
