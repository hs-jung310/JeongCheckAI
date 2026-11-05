"""마스킹 작업 임시 저장소 (명세 7 보안): 원본·중간 결과는 data/tmp/{job_id}/에만 두고
finalize 후 결과 1회 다운로드 · 취소 · TTL(30분) 중 먼저 오는 시점에 지운다. 서버 시작 시 tmp/ 전체 삭제.

작업 상태(탐지 목록, 바로 세운 이미지)는 프로세스 메모리에만 둔다 — 서버가 재시작되면 작업도 없어진다(JOB_NOT_FOUND).
"""

import shutil
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.common.types import BBox
from app.masking.pipeline import MaskResult, _boxes, recheck
from app.masking.render import padded, previews, render

KST = timezone(timedelta(hours=9))


@dataclass
class Job:
    id: str
    doc_type: str
    folder: Path
    source: Path
    result: MaskResult
    expires_at: datetime
    finalized_path: Path | None = None
    final_residual: list = field(default_factory=list)
    demo: bool = False  # 시연 파일 (app/demo.py) — 확정 시 미리 만든 확정본을 쓴다


class JobStore:
    def __init__(self, root: Path, ttl_minutes: int):
        self.root, self.ttl = root, timedelta(minutes=ttl_minutes)
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs.clear()

    def new_folder(self) -> tuple[str, Path]:
        job_id = "mj_" + uuid.uuid4().hex[:16]
        folder = self.root / job_id
        folder.mkdir(parents=True)
        return job_id, folder

    def add(self, job_id: str, folder: Path, source: Path, result: MaskResult) -> Job:
        job = Job(job_id, result.doc_type, folder, source, result, datetime.now(KST) + self.ttl)
        with self._lock:
            self._jobs[job_id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
        if job and job.expires_at < datetime.now(KST):
            self.delete(job_id)
            return None
        return job

    def delete(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.pop(job_id, None)
        shutil.rmtree(self.root / job_id, ignore_errors=True)
        return job is not None

    def sweep(self) -> int:
        now = datetime.now(KST)
        with self._lock:
            expired = [j for j, job in self._jobs.items() if job.expires_at < now]
        for j in expired:
            self.delete(j)
        # 메모리에 없는 폴더(실패한 업로드 등)도 지운다. 처리 중인 작업은 끝나야 등록되므로 TTL이 지난 것만
        cutoff = now.timestamp() - self.ttl.total_seconds()
        for d in self.root.iterdir() if self.root.exists() else []:
            if d.is_dir() and d.name not in self._jobs and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        return len(expired)


def finalize(job: Job, mask_ids: list[str], user_boxes: list[tuple[int, BBox]]) -> Path:
    """최종 박스로 다시 가리고, 원본·중간 결과를 지운다. 확정 마스킹본 경로를 돌려준다."""
    res = job.result
    known = {d.id for d in res.detections}
    unknown_ids = set(mask_ids) - known
    if unknown_ids:
        raise KeyError(sorted(unknown_ids))
    chosen = [d for d in res.detections if d.id in set(mask_ids)]
    for d in chosen:
        d.action = "mask"
    boxes = _boxes(res.document, chosen)
    source = {p.index: p.source for p in res.document.pages}
    for page, bbox in user_boxes:
        boxes.setdefault(page, []).append(padded(bbox, source.get(page, "pdf")))
    final = job.folder / f"final{res.masked_path.suffix}"
    if job.demo:
        from app import demo

        demo.finalized(job.doc_type, final)
    else:
        render(job.source, final, boxes, res.document.images.get(1))
        job.final_residual = recheck(final, job.doc_type)  # 해제한 패턴이 남았는지 알려만 준다 (사용자 결정)
    # 원본·자동 마스킹본·미리보기 즉시 삭제 → 확정본만 남긴다
    for f in job.folder.iterdir():
        if f != final:
            shutil.rmtree(f, ignore_errors=True) if f.is_dir() else f.unlink(missing_ok=True)
    res.document = None  # 원본 텍스트·이미지도 메모리에서 지운다
    job.finalized_path = final
    return final


def preview_paths(job: Job) -> list[Path]:
    return job.result.preview_paths or previews(job.result.masked_path, job.folder)
