import yaml
from pathlib import Path
from pydantic import BaseModel, Field


class PromptSpec(BaseModel):
    role: str
    instructions: list[str] = Field(default_factory=list)
    focus: list[str] = Field(default_factory=list)
    format: list[str] = Field(default_factory=list)
    style: dict = Field(default_factory=dict)


# Base dir: pasta `app/`
BASE_DIR = Path(__file__).resolve().parents[1]
PROMPTS_DIR = BASE_DIR / "prompts"


def load_prompt(domain: str) -> PromptSpec:
    """
    Carrega o arquivo YAML do domínio especificado (ex.: rh.yaml, lubrificantes.yaml).
    Procura sempre dentro de app/prompts/.
    """
    path = PROMPTS_DIR / f"{domain}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return PromptSpec(**data)


def render_system_prompt(spec: PromptSpec) -> str:
    """
    Converte o PromptSpec em um prompt estruturado com tags <role>, <instructions>, etc.
    """
    parts = [
        f"<role>\n{spec.role}\n</role>",
        "<instructions>\n" + "\n".join(f"- {i}" for i in spec.instructions) + "\n</instructions>",
        "<focus>\n" + "\n".join(f"- {i}" for i in spec.focus) + "\n</focus>",
        "<format>\n" + "\n".join(f"- {i}" for i in spec.format) + "\n</format>",
    ]
    if spec.style:
        style_block = "\n".join(f"{k}: {v}" for k, v in spec.style.items())
        parts.append(f"<style>\n{style_block}\n</style>")
    return "\n\n".join(parts)
