from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Azure OpenAI (modelo direto)
    AZURE_OPENAI_ENDPOINT: str
    AZURE_OPENAI_API_KEY: str
    AZURE_OPENAI_DEPLOYMENT: str = "gpt-4o"
    AZURE_OPENAI_API_VERSION: str = "2024-05-13"

    # App
    APP_NAME: str = "Agentic App (LangGraph)"
    APP_VERSION: str = "0.1.0"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

def get_settings() -> Settings:
    return Settings()
