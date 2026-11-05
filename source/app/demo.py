"""시연 영상용 데모 모드: 시연 파일이면 미리 만든 결과를 3초 기다렸다가 돌려준다.

실제 처리(마스킹 + LLM 검증)는 수십 초가 걸려 영상에 맞지 않는다. 그래서 DEMO_MODE=true일 때,
업로드 파일 이름이 "더미_가족관계증명서_상세"로 시작하면 demo/family_relation/의 결과를 쓴다.
다른 파일은 데모 모드에서도 평소처럼 처리한다.

demo/family_relation/ (feat/mask-all-labeled 이후 마스킹 수정본 'ver3'로 만든 결과):
  masking.json       쪽 정보·탐지 목록 (이 서버 응답 스키마에 맞춰 label 필드는 뺐다)
  preview_p1.png     자동 마스킹 미리보기
  masked.pdf         확정 마스킹본
  verification.json  검증 응답 (verification_id만 빼 두고 요청마다 새로 만든다)
"""

import asyncio
import json
import logging
import os
import shutil
import unicodedata
from pathlib import Path

from app.common.types import Detection, Document, Page
from app.masking.pipeline import MaskResult

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1] / "demo"
FILE_PREFIX = {"family_relation": "더미_가족관계증명서_상세"}


def enabled() -> bool:
    return os.environ.get("DEMO_MODE", "").strip().lower() in ("1", "true", "yes", "on")


def delay_s() -> float:
    return float(os.environ.get("DEMO_DELAY_S", "3"))


def matches(doc_type: str, filename: str | None) -> bool:
    """업로드 파일 이름이 시연 파일 이름으로 시작하는가. macOS는 한글 파일 이름을 자모로 풀어 보내므로(NFD) 모아서 본다."""
    prefix = FILE_PREFIX.get(doc_type)
    if not (enabled() and prefix):
        return False
    name = unicodedata.normalize("NFC", Path(filename or "").name)
    hit = name.startswith(prefix)
    log.warning("DEMO_MODE: %s 업로드 파일 이름 '%s' → %s", doc_type, name, "미리 만든 결과" if hit else "평소 처리")
    return hit


async def wait() -> None:
    await asyncio.sleep(delay_s())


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
