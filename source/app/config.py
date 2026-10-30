"""서버 설정 (.env). 모델·제공자 설정은 각 모듈이 같은 환경 변수를 읽는다:

- LLM_PROVIDER=ollama|openai, VERIFY_MODEL, OLLAMA_URL, OPENAI_API_KEY → app/verify/llm_client.py
- EMBED_PROVIDER, OCR_DEVICE(gpu:0|cpu), NER_MODEL → app/rag/embeddings.py, app/common/parse.py, app/masking/detect_ner.py
"""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # 모델 모듈들이 os.environ에서 읽으므로 먼저 올린다


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    api_key: str = ""  # 비우면 인증 없음 (개발용). 배포 시 반드시 설정
    tmp_dir: Path = ROOT / "data" / "tmp"
    job_ttl_minutes: int = 30
    max_file_mb: int = 20
    max_pages: int = 10
    preload_models: bool = True  # 서버 시작 시 OCR·NER을 미리 올린다 (첫 요청 지연 방지)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
