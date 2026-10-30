"""임베딩 제공자. OPENAI_API_KEY가 있으면 OpenAI, 없으면 로컬 BAAI/bge-m3 (GPU).

EMBED_PROVIDER=openai|local 로 강제할 수 있다. 제공자를 바꾸면 벡터가 호환되지 않으므로 컬렉션을 다시 만든다
(store.py가 컬렉션 메타데이터의 embedder 이름으로 확인한다).
"""

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

OPENAI_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-3-small")
LOCAL_MODEL = os.environ.get("LOCAL_EMBED_MODEL", "BAAI/bge-m3")


class OpenAIEmbedder:
    def __init__(self, model: str = OPENAI_MODEL):
        from openai import OpenAI

        self.client = OpenAI()
        self.name = f"openai:{model}"
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for i in range(0, len(texts), 100):
            res = self.client.embeddings.create(model=self.model, input=texts[i:i + 100])
            out += [d.embedding for d in res.data]
        return out


class LocalEmbedder:
    def __init__(self, model: str = LOCAL_MODEL):
        import torch
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device="cuda" if torch.cuda.is_available() else "cpu")
        self.name = f"local:{model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, batch_size=16, normalize_embeddings=True).tolist()


def _provider() -> str:
    return os.environ.get("EMBED_PROVIDER") or ("openai" if os.environ.get("OPENAI_API_KEY") else "local")


def embedder_name() -> str:
    """모델을 올리지 않고 이름만 (조항 직접 조회는 벡터가 필요 없다)."""
    return f"openai:{OPENAI_MODEL}" if _provider() == "openai" else f"local:{LOCAL_MODEL}"


@lru_cache(maxsize=1)
def get_embedder():
    return OpenAIEmbedder() if _provider() == "openai" else LocalEmbedder()
