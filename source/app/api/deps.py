"""라우터 공통: 인증, 업로드 저장, 무거운 작업 실행."""

import asyncio
import secrets
import threading
from pathlib import Path

import pymupdf
from fastapi import Header, UploadFile
from starlette.concurrency import run_in_threadpool

from app.api.errors import ApiError
from app.common.parse import IMAGE_SUFFIXES
from app.config import get_settings

DOC_TYPES = ("rent_transfer", "lease_contract", "family_relation", "admin_consent")
CONTENT_SUFFIX = {"application/pdf": ".pdf", "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}

# OCR·NER·LLM은 GPU 하나를 같이 쓰고 PaddleOCR은 스레드 안전하지 않다 → 무거운 작업은 한 번에 하나씩
_gpu_lock = threading.Lock()


def require_api_key(authorization: str = Header(default="")) -> None:
    key = get_settings().api_key
    if not key:
        return  # 개발 모드
    token = authorization.removeprefix("Bearer ").strip()
    # str은 비ASCII면 TypeError → 바이트로 비교해 500 대신 401을 낸다
    if not secrets.compare_digest(token.encode(), key.encode()):
        raise ApiError(401, "UNAUTHORIZED", "API 키가 없거나 잘못됐어요.")


def check_doc_type(doc_type: str) -> str:
    if doc_type not in DOC_TYPES:
        raise ApiError(400, "UNKNOWN_DOC_TYPE", f"doc_type은 {', '.join(DOC_TYPES)} 중 하나예요.")
    return doc_type


async def save_upload(file: UploadFile, folder: Path, stem: str) -> Path:
    """크기·형식·쪽수를 확인하고 folder/stem.{pdf|png|jpg}로 저장한다."""
    s = get_settings()
    suffix = Path(file.filename or "").suffix.lower() or CONTENT_SUFFIX.get(file.content_type or "", "")
    if suffix != ".pdf" and suffix not in IMAGE_SUFFIXES:
        raise ApiError(400, "UNSUPPORTED_FILE", "PDF 또는 이미지(PNG·JPG)만 받을 수 있어요.")
    data = await file.read(s.max_file_mb * 1024 * 1024 + 1)
    if len(data) > s.max_file_mb * 1024 * 1024:
        raise ApiError(413, "FILE_TOO_LARGE", f"파일은 {s.max_file_mb}MB까지 받을 수 있어요.")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}{suffix}"
    path.write_bytes(data)
    if suffix == ".pdf":
        try:
            with pymupdf.open(path) as doc:
                if doc.needs_pass:
                    raise ApiError(400, "UNSUPPORTED_FILE", "암호가 걸린 PDF는 열 수 없어요.")
                if doc.page_count > s.max_pages:
                    raise ApiError(413, "FILE_TOO_LARGE", f"{s.max_pages}쪽까지 받을 수 있어요.")
        except ApiError:
            path.unlink(missing_ok=True)
            raise
        except Exception:
            path.unlink(missing_ok=True)
            raise ApiError(400, "UNSUPPORTED_FILE", "PDF를 열 수 없어요.")
    return path


def _locked(fn, *args, **kwargs):
    with _gpu_lock:
        return fn(*args, **kwargs)


async def run_heavy(fn, *args, **kwargs):
    """이벤트 루프를 막지 않게 스레드에서, GPU 작업은 한 번에 하나씩."""
    return await run_in_threadpool(_locked, fn, *args, **kwargs)


def background(coro_fn, interval_s: float):
    """주기 작업 (TTL 정리)."""
    async def loop():
        while True:
            await asyncio.sleep(interval_s)
            coro_fn()
    return asyncio.create_task(loop())
