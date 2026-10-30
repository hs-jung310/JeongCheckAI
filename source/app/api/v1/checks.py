"""/v1/checks/{doc_type} — 체크 명세 조회 (앱 화면의 체크 항목 표시용)."""

from fastapi import APIRouter, Depends

from app.api.deps import DOC_TYPES, require_api_key
from app.api.errors import ApiError
from app.verify import specs
from app.schemas.api import CheckSpecOut

router = APIRouter(prefix="/v1/checks", tags=["checks"], dependencies=[Depends(require_api_key)])


@router.get("/{doc_type}", response_model=CheckSpecOut)
async def get_checks(doc_type: str):
    if doc_type not in (*DOC_TYPES, "cross_check"):
        raise ApiError(400, "UNKNOWN_DOC_TYPE", "없는 서류 종류예요.")
    spec = specs.load(doc_type)
    return CheckSpecOut(doc_type=doc_type, name=spec["name"], spec_version=spec["spec_version"], status=spec["status"],
                        checks=[{k: c[k] for k in ("id", "label", "channel", "on_fail", "fix_hint", "source")}
                                for c in spec["checks"]])
