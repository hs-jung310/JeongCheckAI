"""AI 서버 (FastAPI). 실행: uv run uvicorn app.main:app --host 0.0.0.0 --port 8000

- 인증: Authorization: Bearer <API_KEY> (API_KEY를 비우면 개발 모드로 인증 없음)
- X-Request-Id: 요청에 있으면 그대로, 없으면 만들어 응답 헤더와 오류 본문에 넣는다
- 로그에는 파일 내용·OCR 텍스트·추출 값을 남기지 않는다 (경로·상태·시간만)
- 워커는 1개로 띄운다: 마스킹 작업 상태를 프로세스 메모리에 두고, GPU 모델을 한 번만 올린다
"""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError

from app.config import get_settings  # noqa: I001 — .env를 다른 모듈보다 먼저 읽는다
from app.api.deps import background, run_heavy
from app.api.errors import ApiError, api_error_handler, unhandled_handler, validation_handler
from app.api.v1 import checks, masking, verifications
from app.masking.jobs import JobStore

log = logging.getLogger("jungcheck")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def _preload() -> None:
    """첫 요청이 모델 로딩(OCR 수십 초)을 떠안지 않게."""
    from app.common.parse import get_ocr
    from app.masking.detect_ner import DEFAULT_MODEL, get_pipeline

    get_ocr()
    get_pipeline(os.environ.get("NER_MODEL", DEFAULT_MODEL))


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    app.state.jobs = JobStore(s.tmp_dir, s.job_ttl_minutes)
    app.state.jobs.reset()  # 재시작 시 tmp 전체 삭제 (명세 7)
    if not s.api_key:
        log.warning("API_KEY가 비어 있어 인증 없이 동작합니다 (개발 모드).")
    if s.preload_models:
        t = time.perf_counter()
        await run_heavy(_preload)
        log.info("모델 로딩 %.1fs", time.perf_counter() - t)
    sweeper = background(app.state.jobs.sweep, 60)
    yield
    sweeper.cancel()
    app.state.jobs.reset()


app = FastAPI(title="정착 정Check AI 서버", version="0.1.0", lifespan=lifespan,
              description="개인정보 마스킹 · 서류 적합성 검증 (서울 청년월세 지원)")
app.add_exception_handler(ApiError, api_error_handler)
app.add_exception_handler(RequestValidationError, validation_handler)
app.add_exception_handler(Exception, unhandled_handler)
app.include_router(masking.router)
app.include_router(verifications.router)
app.include_router(checks.router)


@app.middleware("http")
async def request_id(request: Request, call_next):
    rid = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:16]
    request.state.request_id = rid
    t = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-Id"] = rid
    log.info("%s %s %s %.0fms rid=%s", request.method, request.url.path, response.status_code,
             (time.perf_counter() - t) * 1000, rid)
    return response


@app.get("/health", tags=["health"])
async def health():
    """프로세스 상태 + 의존성(OCR, 검증 LLM, 공고 조항 DB)을 따로 보여 준다."""
    from app.common.parse import get_ocr
    from app.verify import llm_client

    deps = {"ocr": {"loaded": get_ocr.cache_info().currsize > 0, "device": os.environ.get("OCR_DEVICE", "gpu:0")}}
    llm = {"provider": llm_client.PROVIDER, "model": llm_client.MODEL}
    if llm_client.PROVIDER == "ollama":
        try:
            async with httpx.AsyncClient(timeout=3) as c:
                tags = (await c.get(f"{llm_client.OLLAMA_URL}/api/tags")).json()
            llm["ok"] = any(m["name"] == llm_client.MODEL for m in tags.get("models", []))
            llm["detail"] = "" if llm["ok"] else "Ollama에 모델이 없어요 (ollama pull)"
        except Exception:
            llm["ok"], llm["detail"] = False, "Ollama에 연결할 수 없어요"
    else:
        llm["ok"] = bool(os.environ.get("OPENAI_API_KEY"))
        llm["detail"] = "" if llm["ok"] else "OPENAI_API_KEY가 없어요"
    deps["llm"] = llm
    try:
        from app.rag import store

        deps["policy_db"] = {"ok": True, "chunks": store._client().get_collection(store.COLLECTION).count()}
    except Exception:
        deps["policy_db"] = {"ok": False, "detail": "공고 조항 DB가 없어요 (scripts/ingest_notice.py) — 인용 없이 검증"}
    ok = deps["llm"]["ok"]
    return {"status": "ok" if ok else "degraded", "dependencies": deps}
