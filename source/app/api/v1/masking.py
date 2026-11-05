"""/v1/masking — 원본 업로드 → 자동 마스킹 → 사용자 확인(박스 편집) → 확정 (명세 5.2)."""

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, Response

from app import demo
from app.api.deps import check_doc_type, require_api_key, run_heavy, save_upload
from app.api.errors import ApiError
from app.common.types import Detection
from app.masking import jobs
from app.masking.pipeline import mask_document
from app.schemas.api import DetectionOut, FinalizeIn, FinalizeOut, MaskingJobOut, PageOut, Recheck

router = APIRouter(prefix="/v1/masking", tags=["masking"], dependencies=[Depends(require_api_key)])
MEDIA = {".pdf": "application/pdf", ".png": "image/png"}


def store(request: Request) -> jobs.JobStore:
    return request.app.state.jobs


def _det(d: Detection) -> DetectionOut:
    return DetectionOut(id=d.id, page=d.page, bbox=tuple(round(v, 2) for v in d.bbox), category=d.category, role=d.role,
                        detector=d.detector, confidence=round(d.confidence, 3), action=d.action,
                        needs_review=d.needs_review, reason=d.reason)


def _job_out(job: jobs.Job) -> MaskingJobOut:
    res = job.result
    base = f"/v1/masking/jobs/{job.id}"
    pages = [PageOut(page=p.index, width=p.width, height=p.height, source=p.source,
                     preview_url=f"{base}/pages/{p.index}/preview.png") for p in res.document.pages] if res.document else []
    return MaskingJobOut(
        job_id=job.id, doc_type=job.doc_type, expires_at=job.expires_at.isoformat(timespec="seconds"),
        status="finalized" if job.finalized_path else "masked", pages=pages,
        detections=[_det(d) for d in res.detections],
        recheck=Recheck(passed=res.recheck_passed, residual=[_det(d) for d in res.residual]),
        timing_ms=res.timing_ms,
    )


def _get(request: Request, job_id: str) -> jobs.Job:
    job = store(request).get(job_id)
    if not job:
        raise ApiError(404, "JOB_NOT_FOUND", "없거나 만료된 마스킹 작업이에요.")
    return job


@router.post("/jobs", response_model=MaskingJobOut)
async def create_job(request: Request, file: UploadFile = File(...), doc_type: str = Form(...)):
    check_doc_type(doc_type)
    s = store(request)
    job_id, folder = s.new_folder()
    try:
        src = await save_upload(file, folder, "original")
        if is_demo := demo.matches(doc_type, src, "original"):
            await demo.wait()
            result = demo.mask_result(doc_type, src, folder / "work")
        else:
            result = await run_heavy(mask_document, src, doc_type, folder / "work")
    except Exception:
        s.delete(job_id)
        raise
    job = s.add(job_id, folder, src, result)
    job.demo = is_demo
    return _job_out(job)


@router.get("/jobs/{job_id}", response_model=MaskingJobOut)
async def get_job(request: Request, job_id: str):
    return _job_out(_get(request, job_id))


@router.get("/jobs/{job_id}/pages/{n}/preview.png", response_class=FileResponse)
async def preview(request: Request, job_id: str, n: int):
    job = _get(request, job_id)
    if job.finalized_path:
        raise ApiError(409, "JOB_ALREADY_FINALIZED", "확정된 작업은 결과 파일로 받아 주세요.")
    paths = jobs.preview_paths(job)
    if not 1 <= n <= len(paths):
        raise ApiError(404, "PAGE_NOT_FOUND", "없는 쪽이에요.")
    return FileResponse(paths[n - 1], media_type="image/png")


@router.post("/jobs/{job_id}/finalize", response_model=FinalizeOut)
async def finalize(request: Request, job_id: str, body: FinalizeIn):
    job = _get(request, job_id)
    if job.finalized_path:
        raise ApiError(409, "JOB_ALREADY_FINALIZED", "이미 확정된 작업이에요.")
    pages = {p.index for p in job.result.document.pages}
    if bad := [b.page for b in body.user_boxes if b.page not in pages]:
        raise ApiError(400, "INVALID_REQUEST", f"없는 쪽의 박스예요: {bad}")
    try:
        path = await run_heavy(jobs.finalize, job, body.mask_detection_ids, [(b.page, b.bbox) for b in body.user_boxes])
    except KeyError as e:
        raise ApiError(400, "INVALID_REQUEST", f"없는 탐지 id예요: {e.args[0]}")
    return FinalizeOut(job_id=job.id, result_url=f"/v1/masking/jobs/{job.id}/result", content_type=MEDIA[path.suffix],
                       recheck=Recheck(passed=not job.final_residual, residual=[_det(d) for d in job.final_residual]))


@router.get("/jobs/{job_id}/result", response_class=Response)
async def result(request: Request, job_id: str):
    """확정 마스킹본. 1회 다운로드 후 작업을 지운다."""
    job = _get(request, job_id)
    if not job.finalized_path:
        raise ApiError(409, "JOB_NOT_FINALIZED", "아직 확정하지 않은 작업이에요.")
    data = job.finalized_path.read_bytes()
    suffix = job.finalized_path.suffix
    store(request).delete(job_id)
    return Response(data, media_type=MEDIA[suffix],
                    headers={"Content-Disposition": f'attachment; filename="masked{suffix}"'})


@router.delete("/jobs/{job_id}", status_code=204)
async def cancel(request: Request, job_id: str):
    if not store(request).delete(job_id):
        raise ApiError(404, "JOB_NOT_FOUND", "없거나 만료된 마스킹 작업이에요.")
