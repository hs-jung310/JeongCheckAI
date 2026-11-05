"""/v1/verifications — 확정 마스킹본 검증, 서류 간 대조 (명세 5.3).

검증 LLM은 LLM_PROVIDER로 고른다: ollama(로컬 Qwen3-VL, GPU 필요) | openai(OPENAI_API_KEY, 마스킹본만 전송).
"""

import shutil
import time
import uuid

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from app import demo
from app.api.deps import check_doc_type, require_api_key, run_heavy, save_upload
from app.api.errors import ApiError
from app.verify import llm_client, specs
from app.verify.aggregate import LABELS, cite, overall
from app.verify.checks import PASS, CheckResult
from app.verify.cross_check import cross_check
from app.verify.pipeline import verify_document
from app.schemas.api import CheckOut, CrossCheckIn, CrossCheckOut, Override, VerificationOut

router = APIRouter(prefix="/v1/verifications", tags=["verifications"], dependencies=[Depends(require_api_key)])


def _check(r: CheckResult) -> CheckOut:
    return CheckOut(id=r.id, label=r.label, channel=r.channel, status=r.status or "UNKNOWN",
                    status_label=LABELS.get(r.status), reason=r.reason, fix_hint=r.fix_hint, decided_by=r.decided_by,
                    evidence=r.evidence, citations=r.citations)


@router.post("", response_model=VerificationOut)
async def verify(request: Request, file: UploadFile = File(..., description="확정 마스킹본"), doc_type: str = Form(...)):
    check_doc_type(doc_type)
    vid = "vf_" + uuid.uuid4().hex[:16]
    folder = request.app.state.jobs.root / vid
    try:
        path = await save_upload(file, folder, "masked")
        started = time.monotonic()
        if await run_heavy(demo.matches_upload, doc_type, path):
            await demo.wait(started)
            return VerificationOut(verification_id=vid, **demo.verification(doc_type))
        try:
            v = await run_heavy(verify_document, path, doc_type)
        except llm_client.LLMError:
            raise ApiError(503, "LLM_UNAVAILABLE", f"검증 모델({llm_client.PROVIDER})에 연결할 수 없어요.")
    finally:
        shutil.rmtree(folder, ignore_errors=True)  # 검증 입력은 저장하지 않는다
    return VerificationOut(
        verification_id=vid, doc_type=v.doc_type, spec_version=v.spec_version, doc_type_check=v.doc_type_check,
        overall=v.overall, overall_label=LABELS.get(v.overall), checks=[_check(c) for c in v.checks],
        fields=v.fields, unknown=v.unknown, masked=v.masked, timing_s=v.seconds,
    )


@router.post("/cross-check", response_model=CrossCheckOut)
async def cross(body: CrossCheckIn):
    docs, unknown, masked = {}, set(), set()
    for d in body.documents:
        check_doc_type(d.doc_type)
        docs[d.doc_type] = d.fields
        unknown |= {f"{d.doc_type}.{u}" for u in d.unknown}
        masked |= {f"{d.doc_type}.{m}" for m in d.masked}
    results = cross_check(docs, unknown, masked)
    by_id = {c["id"]: c for c in specs.load("cross_check")["checks"]}
    for r in results.values():
        cite(r, by_id[r.id])
    overrides = []
    months = results.get("x_months_since_contract")
    if months and months.status == PASS:  # 계약이 늦게 시작했으면 2·3·4월 중 계약 전 달은 없어도 된다 (FAQ Q44)
        overrides.append(Override(doc_type="rent_transfer", check_id="rt_months", status=PASS,
                                  reason="계약 시작 이후 달의 이체 내역이 모두 있어요 (계약서와 대조)."))
    checks = list(results.values())
    status = overall(checks)
    return CrossCheckOut(overall=status, overall_label=LABELS.get(status), checks=[_check(c) for c in checks],
                         overrides=overrides)
