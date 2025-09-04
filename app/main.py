from fastapi import FastAPI
from app.core.config import get_settings
from app.routers.chat import router as chat_router

settings = get_settings()
app = FastAPI(title=settings.APP_NAME, version=settings.APP_VERSION)

@app.get("/health")
def health():
    ok = all([
        settings.AZURE_OPENAI_ENDPOINT,
        settings.AZURE_OPENAI_API_KEY,
        settings.AZURE_OPENAI_DEPLOYMENT,
        settings.AZURE_OPENAI_API_VERSION,
    ])
    return {"status": "ok" if ok else "missing_env"}

app.include_router(chat_router)
