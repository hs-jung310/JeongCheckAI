"""시연 영상용 데모 모드: 시연 파일이면 미리 만든 결과를 잠깐 기다렸다가 바로 돌려준다.

실제 처리(마스킹 + LLM 검증)는 수십 초가 걸려 영상에 맞지 않는다. 그래서 DEMO_MODE=true일 때만,
업로드한 파일이 시연 파일과 바이트까지 같으면(SHA-256) demo/{doc_type}/의 결과를 쓴다.
다른 파일은 데모 모드에서도 평소처럼 처리한다 → 녹화 뒤 끄는 것을 잊어도 실제 사용자 결과는 바뀌지 않는다.

demo/family_relation/ (feat/mask-all-labeled 이후 마스킹 수정본 'ver3'로 만든 결과):
  hashes.json        original: 시연 원본 PDF의 해시 (원본은 저장소에 두지 않는다), masked: masked.pdf의 해시
  masking.json       쪽 정보·탐지 목록 (이 서버 응답 스키마에 맞춰 label 필드는 뺐다)
  preview_p1.png     자동 마스킹 미리보기
  masked.pdf         확정 마스킹본 (앱 서버가 이 파일을 받아 그대로 검증에 올린다)
  verification.json  검증 응답 (verification_id만 빼 두고 요청마다 새로 만든다)
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import time
from functools import lru_cache
from pathlib import Path

import pymupdf

from app.common.parse import IMAGE_SUFFIXES, load_document
from app.common.types import Detection, Document, Page
from app.masking.pipeline import MaskResult

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1] / "demo"


def enabled() -> bool:
    return os.environ.get("DEMO_MODE", "").strip().lower() in ("1", "true", "yes", "on")


def delay_s() -> float:
    return float(os.environ.get("DEMO_DELAY_S", "3"))


@lru_cache(maxsize=None)
def _hashes(doc_type: str) -> dict[str, str]:
    path = ROOT / doc_type / "hashes.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def matches(doc_type: str, path: Path, kind: str) -> bool:
    """kind: original(마스킹 업로드) | masked(검증 업로드)."""
    if not enabled():
        return False
    expected = _hashes(doc_type).get(kind)
    hit = bool(expected) and hashlib.sha256(path.read_bytes()).hexdigest() == expected
    if hit:
        log.warning("DEMO_MODE: %s %s 업로드가 시연 파일과 같아 미리 만든 결과를 보낸다", doc_type, kind)
    return hit


# 시연 서류에만 있는 문구 (가족관계증명서 더미 아래 "※ 이 증명서는 시연용 가상 서류로, …")
# 사진·이미지는 OCR로 읽는다 → 한 글자쯤 틀려도 걸리게 둘 중 하나만 있어도 된다 ("가상행정처"는 걸리지 않는다)
MARKER = re.compile(r"시\s*연\s*용|가\s*상\s*서\s*류")


def matches_upload(doc_type: str, path: Path) -> bool:
    """검증 업로드: 앱 서버가 마스킹 API를 거치지 않고 자체 마스킹본이나 원본을 바로 올리기도 한다
    (웹 앱은 화면에서 가린 PNG를 보낸다) → 확정본·원본 해시, 또는 시연 문구(PDF 텍스트 층, 이미지는 OCR)로 알아본다.
    아니면 무엇이 왔는지 로그에 남긴다. OCR을 쓰므로 run_heavy로 부른다."""
    if not enabled() or not _hashes(doc_type):
        return False
    if matches(doc_type, path, "masked") or matches(doc_type, path, "original"):
        return True
    data = path.read_bytes()
    text = ""
    if path.suffix.lower() == ".pdf":
        try:
            with pymupdf.open(path) as pdf:
                text = "".join(page.get_text() for page in pdf)
        except Exception:
            pass
    elif path.suffix.lower() in IMAGE_SUFFIXES:
        try:
            text = " ".join(line.text for line in load_document(path).lines)  # OCR 약 0.3초
        except Exception:
            log.exception("DEMO_MODE: 이미지 OCR 실패")
    if MARKER.search(text):
        log.warning("DEMO_MODE: %s 검증 업로드에 시연 문구가 있어 미리 만든 결과를 보낸다 (%s)", doc_type, path.name)
        return True
    log.warning("DEMO_MODE: %s 검증 업로드가 시연 파일이 아니라 평소 처리 — %s %dB sha256=%s 텍스트 %d자",
                doc_type, path.suffix, len(data), hashlib.sha256(data).hexdigest(), len(text))
    return False


async def wait(started: float | None = None) -> None:
    """DEMO_DELAY_S초가 되도록 기다린다. started(time.monotonic())를 주면 판별에 쓴 시간만큼 덜 기다린다."""
    spent = time.monotonic() - started if started is not None else 0.0
    await asyncio.sleep(max(delay_s() - spent, 0.0))


def mask_result(doc_type: str, src: Path, work: Path) -> MaskResult:
    """미리 만든 마스킹 결과를 작업 폴더에 복사해 실제 작업처럼 만든다 (미리보기·확정은 평소 경로로 응답)."""
    d = ROOT / doc_type
    data = json.loads((d / "masking.json").read_text(encoding="utf-8"))
    work.mkdir(parents=True, exist_ok=True)
    masked = Path(shutil.copy(d / "masked.pdf", work / "masked.pdf"))
    previews = [Path(shutil.copy(p, work / p.name)) for p in sorted(d.glob("preview_p*.png"))]
    pages = [Page(p["page"], p["width"], p["height"], p["source"], []) for p in data["pages"]]
    detections = [Detection(id=x["id"], page=x["page"], bbox=tuple(x["bbox"]), category=x["category"], role=x["role"],
                            detector=x["detector"], confidence=x["confidence"], action=x["action"], reason=x["reason"])
                  for x in data["detections"]]
    return MaskResult(doc_type=doc_type, document=Document(src, "pdf", pages, {}, {}), detections=detections,
                      masked_path=masked, preview_paths=previews, recheck_passed=data["recheck_passed"],
                      timing_ms=data["timing_ms"])


def finalized(doc_type: str, dst: Path) -> Path:
    """확정: 사용자가 고른 박스와 상관없이 미리 만든 확정본 (시연 파일 전용)."""
    return Path(shutil.copy(ROOT / doc_type / "masked.pdf", dst))


def verification(doc_type: str) -> dict:
    return json.loads((ROOT / doc_type / "verification.json").read_text(encoding="utf-8"))
