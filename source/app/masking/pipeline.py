"""마스킹 파이프라인: (사진은 바로 세우기) 추출 → 탐지(정규식·라벨·NER) → 합치기 → 정책 → 가림 → 재확인."""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.common.parse import load_document
from app.common.types import BBox, Detection, Document
from app.masking import detect_label, detect_regex, names, policy
from app.masking.merge import merge
from app.masking.render import padded, previews, render

MAX_RECHECK_ROUNDS = 2


@dataclass
class MaskResult:
    doc_type: str
    document: Document  # 원본 파싱 결과 (서버에서는 작업 임시 저장소에만 둔다)
    detections: list[Detection]
    masked_path: Path
    preview_paths: list[Path]
    recheck_passed: bool
    residual: list[Detection] = field(default_factory=list)
    timing_ms: dict[str, int] = field(default_factory=dict)
    # 입력 좌표 → 마스킹본 좌표 (기울기 보정 등으로 이미지를 바꾼 쪽만). 3x3 행렬
    page_transforms: dict[int, "np.ndarray"] = field(default_factory=dict)


def detect(doc: Document, doc_type: str, use_ner: bool = True) -> list[Detection]:
    lines = doc.lines
    found = detect_regex.detect(lines) + detect_label.detect(lines)
    if use_ner:
        from app.masking import detect_ner

        found += detect_ner.detect(lines)
    merged = merge(found)
    merged = merge(merged + names.find_repeats(lines, merged))
    return policy.apply(doc_type, names.propagate_roles(merged))


def _boxes(doc: Document, detections: list[Detection]) -> dict[int, list[BBox]]:
    source = {p.index: p.source for p in doc.pages}
    boxes: dict[int, list[BBox]] = {}
    for d in detections:
        if d.action == "mask":
            boxes.setdefault(d.page, []).append(padded(d.bbox, source[d.page]))
    return boxes


def recheck(masked_path: Path, doc_type: str) -> list[Detection]:
    """5 가림 재확인: 마스킹본을 다시 읽어 가려야 할 패턴(주민번호·전화·계좌·이메일·상세주소)이 남았는지만 본다.

    이름은 보지 않는다. OCR이 읽을 때마다 손글씨 이름의 분할·오타가 달라져 결과가 흔들리고,
    놓친 이름은 사용자 확인 화면에서 보완한다. 라벨 탐지는 계좌의 보낸/받는 쪽 역할을 알기 위해 함께 돌린다.
    """
    masked = load_document(masked_path, normalize=False)  # 마스킹본은 이미 바로 세운 좌표
    return [d for d in detect(masked, doc_type, use_ner=False) if d.action == "mask" and d.category != "name"]


def mask_document(src: str | Path, doc_type: str, out_dir: str | Path) -> MaskResult:
    src, out_dir = Path(src), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timing: dict[str, int] = {}

    t = time.perf_counter()
    doc = load_document(src)
    timing["extract"] = int((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    detections = detect(doc, doc_type)
    timing["detect"] = int((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    suffix = ".pdf" if src.suffix.lower() == ".pdf" else ".png"
    masked_path = out_dir / f"masked{suffix}"
    render(src, masked_path, _boxes(doc, detections), doc.images.get(1))
    timing["render"] = int((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    residual = recheck(masked_path, doc_type)
    for _ in range(MAX_RECHECK_ROUNDS):
        if not residual:
            break
        for r in residual:
            r.detector, r.reason = f"recheck+{r.detector}", f"재확인에서 추가 · {r.reason}"
        detections = merge(detections + residual)
        render(src, masked_path, _boxes(doc, detections), doc.images.get(1))
        residual = recheck(masked_path, doc_type)
    timing["recheck"] = int((time.perf_counter() - t) * 1000)

    return MaskResult(
        doc_type=doc_type, document=doc, detections=detections, masked_path=masked_path,
        preview_paths=previews(masked_path, out_dir), recheck_passed=not residual,
        residual=residual, timing_ms=timing, page_transforms=doc.transforms,
    )
