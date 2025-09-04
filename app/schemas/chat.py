from typing import Literal, List, Optional
from pydantic import BaseModel

class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    message: str
    # agora aceitamos "auto" para deixar o orquestrador decidir
    domain: Literal["auto", "rh", "lubrificantes"] = "auto"
    history: Optional[List[ChatHistoryItem]] = None

class ChatResponse(BaseModel):
    reply: str
    domain: str
