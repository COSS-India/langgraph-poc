"""Settings, read from the environment, with a .env file in the project root as a fallback."""

import os
import pathlib
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """Fill unset variables from ROOT/.env. Variables already set in the environment win."""
    path = ROOT / ".env"
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    host: str
    port: int
    public_base_url: str
    registry_path: pathlib.Path
    seed_dir: pathlib.Path
    max_steps: int
    soil_report_delay_s: float

    def agent_url(self, agent_id: str) -> str:
        return f"{self.public_base_url}/a2a/{agent_id}"


def load() -> Settings:
    _load_dotenv()
    port = int(os.environ.get("PORT", "8700"))
    return Settings(
        llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_model=os.environ.get("LLM_MODEL", "qwen2.5:7b"),
        llm_api_key=os.environ.get("LLM_API_KEY", "ollama"),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=port,
        public_base_url=os.environ.get("PUBLIC_BASE_URL", f"http://localhost:{port}").rstrip("/"),
        registry_path=ROOT / os.environ.get("REGISTRY_PATH", f"data/registry-{port}.json"),
        seed_dir=ROOT / os.environ.get("SEED_DIR", "agents/local"),
        max_steps=int(os.environ.get("MAX_STEPS", "8")),
        soil_report_delay_s=float(os.environ.get("SOIL_REPORT_DELAY_S", "15")),
    )
