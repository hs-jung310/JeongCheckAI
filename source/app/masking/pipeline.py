"""마스킹 파이프라인: (사진은 바로 세우기) 추출 → 탐지(정규식·라벨·NER·도장/서명) → 합치기 → 정책 → 라벨 → 가림 → 재확인."""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.common import mask_label
from app.common.mask_label import MaskLabel
from app.common.parse import load_document
from app.common.types import BBox, Detection, Document, Page
from app.masking import detect_label, detect_regex, detect_seal, names, policy
from app.masking.merge import merge
from app.masking.render import LabeledBox, padded, previews, render

MAX_RECHECK_ROUNDS = 2
NAME_OCR_PAD = 0.4  # 글자 높이 대비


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


def detect(doc: Document, doc_type: str, use_ner: bool = True, seals: bool = True) -> list[Detection]:
    lines = doc.lines
    found = detect_regex.detect(lines) + detect_label.detect(lines)
    if use_ner:
        from app.masking import detect_ner

        found += detect_ner.detect(lines)
    merged = merge(found)
    merged = names.propagate_roles(merge(merged + names.find_repeats(lines, merged)))
    if seals:  # 도장·서명의 주인은 이름 역할로 정하므로 이름 다음에
        merged = merge(merged + detect_seal.detect(doc, merged))
    return assign_labels(policy.apply(doc_type, merged))


def assign_labels(detections: list[Detection]) -> list[Detection]:
    """박스에 적을 라벨. 이름은 같은 사람(OCR 오타 1자모 허용)끼리 가장 많이 읽힌 표기로 코드를 만든다
    → 한 서류 안에서 같은 사람은 같은 코드."""
    groups: list[list[Detection]] = []
    for d in (d for d in detections if d.category == "name"):
        key = mask_label.normalize_name(d.text)
        for g in groups:
            if names.same_person(key, mask_label.normalize_name(g[0].text)):
                g.append(d)
                break
        else:
            groups.append([d])
    canonical = {}
    for g in groups:
        texts = [mask_label.normalize_name(d.text) for d in g]
        best = max(set(texts), key=lambda t: (texts.count(t), max(d.confidence for d in g if mask_label.normalize_name(d.text) == t)))
        for d in g:
            canonical[id(d)] = best
    for d in detections:
        d.label = mask_label.label_for(d.category, d.role, canonical.get(id(d), d.text))
    return detections


def _boxes(doc: Document, detections: list[Detection]) -> dict[int, list[LabeledBox]]:
    source = {p.index: p.source for p in doc.pages}
    boxes: dict[int, list[LabeledBox]] = {}
    for d in detections:
        if d.action == "mask":
            b = padded(d.bbox, source[d.page])
            if d.category == "name" and source[d.page] == "ocr":
                # OCR 줄의 글자 위치는 추정이라(손글씨가 섞이면 더) 이름 끝 글자가 삐져나온다 → 좌우로 조금 더
                extra = (d.bbox[3] - d.bbox[1]) * NAME_OCR_PAD
                b = (b[0] - extra, b[1], b[2] + extra, b[3])
            boxes.setdefault(d.page, []).append((b, d.label or MaskLabel("user")))
    return boxes


def _without_labels(doc: Document) -> Document:
    """마스킹본에서 가림 박스 안 글자(라벨)를 읽은 줄은 뺀다 — "임대인 도장"이 이름으로 다시 잡히지 않게."""
    images = detect_seal.page_images(doc)
    pages = []
    for page in doc.pages:
        img, scale = images.get(page.index, (None, 1.0))
        boxes = mask_label.find_boxes(img, scale) if img is not None else []

        def inside(ln) -> bool:
            cx = (ln.char_boxes[0][0] + ln.char_boxes[-1][2]) / 2
            cy = sum(b[1] + b[3] for b in ln.char_boxes) / (2 * len(ln.char_boxes))
            return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)

        lines = [ln for ln in page.lines if not (ln.char_boxes and inside(ln))]
        pages.append(Page(page.index, page.width, page.height, page.source, lines))
    return Document(doc.path, doc.kind, pages, doc.images, doc.transforms)


def recheck(masked_path: Path, doc_type: str) -> list[Detection]:
    """5 가림 재확인: 마스킹본을 다시 읽어 가려야 할 패턴(주민번호·전화·계좌·이메일·주소 등)이 남았는지만 본다.

    이름은 보지 않는다. OCR이 읽을 때마다 손글씨 이름의 분할·오타가 달라져 결과가 흔들리고,
    놓친 이름은 사용자 확인 화면에서 보완한다. 라벨 탐지는 계좌의 보낸/받는 쪽 역할을 알기 위해 함께 돌린다.
    도장·서명은 이미 검게 가려져 있어 다시 찾지 않는다.
    """
    masked = _without_labels(load_document(masked_path, normalize=False))  # 마스킹본은 이미 바로 세운 좌표
    return [d for d in detect(masked, doc_type, use_ner=False, seals=False)
            if d.action == "mask" and d.category not in ("name", "stamp", "signature")]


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
