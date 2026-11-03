"""API 응답·요청 스키마 (명세 5). openapi.json으로 앱 팀과 공유하는 계약이다."""

from typing import Any, Literal

from pydantic import BaseModel, Field

Status = Literal["PASS", "FAIL", "WARN", "UNKNOWN", "SKIP"]


# ---------------------------------------------------------------- 마스킹


class DetectionOut(BaseModel):
    """탐지 1건. 원문 텍스트는 넣지 않는다 (명세 3.4)."""
    id: str
    page: int
    bbox: tuple[float, float, float, float]
    category: str
    role: str | None
    detector: str
    confidence: float
    action: Literal["mask", "keep"]
    label: str = Field(description="가림 박스에 적히는 말 (이름#40217, 주민번호, 임대인 도장, 가림 …). 원문은 아니다")
    needs_review: bool
    reason: str


class PageOut(BaseModel):
    page: int
    width: float
    height: float
    source: Literal["pdf", "ocr"]
    preview_url: str


class Recheck(BaseModel):
    passed: bool
    residual: list[DetectionOut] = []


class MaskingJobOut(BaseModel):
    job_id: str
    doc_type: str
    expires_at: str
    status: Literal["masked", "finalized"]
    pages: list[PageOut]
    detections: list[DetectionOut]
    recheck: Recheck
    timing_ms: dict[str, int] = {}


class UserBox(BaseModel):
    page: int = Field(ge=1)
    bbox: tuple[float, float, float, float]


class FinalizeIn(BaseModel):
    mask_detection_ids: list[str] = Field(description="최종적으로 가릴 자동 탐지 id (해제한 것은 빼고 보냄)")
    user_boxes: list[UserBox] = Field(default=[], description="사용자가 추가한 박스 (미리보기와 같은 좌표: PDF는 pt, 이미지는 px)")


class FinalizeOut(BaseModel):
    job_id: str
    result_url: str
    content_type: str
    recheck: Recheck


# ---------------------------------------------------------------- 검증


class Citation(BaseModel):
    clause_id: str
    quote: str
    heading: str | None = None
    page: int | None = None
    text: str | None = None


class CheckOut(BaseModel):
    id: str
    label: str
    channel: str
    status: Status
    status_label: str | None
    reason: str
    fix_hint: str
    decided_by: str = Field(description="rule | applies_when | text | mask_label | pixel | llm_page")
    evidence: dict[str, Any] | None = None
    citations: list[Citation] | None = None


class DocTypeCheck(BaseModel):
    status: Literal["PASS", "FAIL"]
    detected_type: str
    reason: str = ""


class VerificationOut(BaseModel):
    verification_id: str
    doc_type: str
    spec_version: str
    doc_type_check: DocTypeCheck
    overall: Literal["PASS", "FAIL", "WARN"]
    overall_label: str | None
    checks: list[CheckOut]
    fields: dict[str, Any] = Field(description="추출 필드. 앱 서버가 저장했다가 cross-check에 그대로 보낸다")
    unknown: list[str] = Field(description="읽지 못한 필드 경로 (가림·흐림)")
    masked: list[str] = Field(description="unknown 중 가려서 못 읽은 것")
    timing_s: dict[str, float] = {}


class CrossDocIn(BaseModel):
    doc_type: str
    fields: dict[str, Any]
    unknown: list[str] = []
    masked: list[str] = []


class CrossCheckIn(BaseModel):
    documents: list[CrossDocIn]


class Override(BaseModel):
    doc_type: str
    check_id: str
    status: Status
    reason: str


class CrossCheckOut(BaseModel):
    overall: Literal["PASS", "FAIL", "WARN"]
    overall_label: str | None
    checks: list[CheckOut]
    overrides: list[Override] = Field(default=[], description="서류별 결과 중 대조로 바뀌는 것 (예: 계약이 3월이면 rt_months WARN → PASS)")


# ---------------------------------------------------------------- 체크 명세


class CheckSpecItem(BaseModel):
    id: str
    label: str
    channel: str
    on_fail: str
    fix_hint: str
    source: dict[str, Any]


class CheckSpecOut(BaseModel):
    doc_type: str
    name: str
    spec_version: str
    status: str
    checks: list[CheckSpecItem]
