"""ChromaDB 컬렉션 policy_chunks: 공고문·FAQ·별지 서식의 조항 청크.

- 조항 직접 조회(get_clause): 체크 명세의 clause_id로 원문을 꺼내 결과에 인용한다 (검증 6단계).
- 검색(search): 자유 질의용. 검증 파이프라인은 주로 직접 조회를 쓴다.
"""

from functools import lru_cache
from pathlib import Path

import chromadb

from app.rag.embeddings import embedder_name, get_embedder
from app.rag.parse_notice import Chunk

ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION = "policy_chunks"


@lru_cache(maxsize=1)
def _client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection(create: bool = False, check_embedder: bool = True):
    name = embedder_name()
    client = _client()
    if create:
        try:
            existing = client.get_collection(COLLECTION)
            if existing.metadata.get("embedder") != name:
                client.delete_collection(COLLECTION)  # 임베딩 모델이 바뀌면 벡터가 호환되지 않는다
        except Exception:
            pass
        return client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine", "embedder": name}
        )
    col = client.get_collection(COLLECTION)
    if check_embedder and col.metadata.get("embedder") != name:
        raise RuntimeError(f"컬렉션 임베딩({col.metadata.get('embedder')})과 현재 설정({name})이 다릅니다. 다시 수집하세요.")
    return col


def upsert(chunks: list[Chunk], policy_id: str, doc_version: str, source_files: dict[str, str]) -> int:
    col = get_collection(create=True)
    for doc_key in {c.doc_key for c in chunks}:  # 같은 문서를 다시 넣으면 기존 청크를 지운다
        col.delete(where={"$and": [{"policy_id": policy_id}, {"doc_key": doc_key}]})
    embeddings = get_embedder().embed([c.document() for c in chunks])
    col.add(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embeddings,
        metadatas=[
            {
                "policy_id": policy_id, "doc_version": doc_version, "doc_key": c.doc_key, "doc_title": c.doc_title,
                "heading": c.heading, "page": c.page, "content_type": c.content_type,
                "source_file": source_files[c.doc_key],
            }
            for c in chunks
        ],
    )
    return len(chunks)


def get_clause(clause_id: str) -> dict | None:
    # id로 꺼내기만 하므로 임베딩 제공자가 달라도 된다 (OpenAI로 바꾼 서버에서도 bge-m3로 만든 DB를 그대로 쓴다)
    res = get_collection(check_embedder=False).get(ids=[clause_id])
    if not res["ids"]:
        return None
    return {"clause_id": clause_id, "text": res["documents"][0], **res["metadatas"][0]}


def search(query: str, k: int = 5, doc_keys: list[str] | None = None) -> list[dict]:
    where = {"doc_key": {"$in": doc_keys}} if doc_keys else None
    res = get_collection().query(query_embeddings=get_embedder().embed([query]), n_results=k, where=where)
    return [
        {"clause_id": i, "text": d, "score": round(1 - dist, 3), **m}
        for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
