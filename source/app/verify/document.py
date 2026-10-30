"""검증 1단계: 마스킹본을 처음부터 다시 읽는다 (마스킹 단계 결과는 쓰지 않는다).

- 쪽별 텍스트: PDF 텍스트 층 또는 OCR. 가린 칸(검은 박스)은 텍스트에서 사라지므로, 이미지에서 검은 박스를 찾아
  그 자리에 "[가림]"을 넣는다 → LLM이 '값이 없음'과 '가려짐'을 구분할 수 있다.
- 쪽별 이미지: 긴 변 1280px PNG (LLM 입력)
- 글자 위치(lines): 서명란·직인 자리를 잘라 확대해서 묻는 AI 체크용 (ai_checks.py)
"""

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image

from app.common.parse import load_document
from app.common.types import Line

MASK_TOKEN = "[가림]"
LLM_MAX_SIDE = 1280


@dataclass
class VerifyPage:
    index: int
    text: str  # "[가림]" 표시가 들어간 텍스트
    image_png: bytes
    mask_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    image: np.ndarray | None = None  # 원래 해상도 RGB (잘라 확대할 때)
    lines: list[Line] = field(default_factory=list)  # 글자 좌표는 쪽 좌표 → image 픽셀은 × scale
    scale: float = 1.0


@dataclass
class VerifyDocument:
    path: str
    kind: str  # pdf | image
    pages: list[VerifyPage]

    @property
    def text(self) -> str:
        return "\n".join(f"[{p.index}쪽]\n{p.text}" for p in self.pages)


def _page_images(path: Path) -> list[tuple[np.ndarray, float]]:
    """(RGB 이미지, 이미지 픽셀 / 좌표 단위 배율). PDF 좌표는 pt, 이미지 입력은 px."""
    if path.suffix.lower() != ".pdf":
        return [(np.array(Image.open(path).convert("RGB")), 1.0)]
    out = []
    with pymupdf.open(path) as doc:
        for page in doc:
            zoom = 150 / 72
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB)
            out.append((np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy(), zoom))
    return out


def find_mask_boxes(img: np.ndarray, scale: float) -> list[tuple[float, float, float, float]]:
    """꽉 찬 검은 사각형(가림 박스). 글자 획은 가늘어서 채움 비율로 걸러진다."""
    black = (img.max(axis=2) < 25).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(black, connectivity=4)
    boxes = []
    min_side = 6 * scale / (150 / 72)  # 약 4pt
    for x, y, w, h, area in stats[1:n]:
        if w >= min_side * 1.5 and h >= min_side and area / (w * h) > 0.85:
            boxes.append((x / scale, y / scale, (x + w) / scale, (y + h) / scale))
    return boxes


def _png(img: np.ndarray) -> bytes:
    h, w = img.shape[:2]
    k = min(1.0, LLM_MAX_SIDE / max(h, w))
    small = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img
    ok, buf = cv2.imencode(".png", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


def _page_text(lines: list[Line], boxes: list[tuple]) -> str:
    """줄과 가림 박스를 행 단위로 모아 왼쪽부터 잇는다. 박스가 줄 안쪽이면 그 글자 위치에 끼운다."""
    items = []  # (y중심, x, 높이, 텍스트)
    free = list(boxes)
    for line in lines:
        x0, y0 = line.char_boxes[0][0], min(b[1] for b in line.char_boxes)
        y1 = max(b[3] for b in line.char_boxes)
        text, inside = line.text, []
        for b in list(free):
            cy = (b[1] + b[3]) / 2
            if y0 - 2 <= cy <= y1 + 2 and line.char_boxes[0][0] < b[0] < line.char_boxes[-1][2]:
                pos = next((i for i, cb in enumerate(line.char_boxes) if cb[0] >= b[0]), len(line.text))
                inside.append(pos)
                free.remove(b)
        for pos in sorted(inside, reverse=True):
            text = text[:pos] + f" {MASK_TOKEN} " + text[pos:]
        items.append(((y0 + y1) / 2, x0, y1 - y0, text))
    for b in free:
        items.append(((b[1] + b[3]) / 2, b[0], b[3] - b[1], MASK_TOKEN))
    items.sort()
    rows: list[list] = []
    for it in items:
        if rows and abs(it[0] - rows[-1][0][0]) < max(it[2], rows[-1][0][2]) * 0.6:
            rows[-1].append(it)
        else:
            rows.append([it])
    return "\n".join("  ".join(t for _, _, _, t in sorted(r, key=lambda i: i[1])) for r in rows)


def read(path: str | Path) -> VerifyDocument:
    path = Path(path)
    parsed = load_document(path, normalize=False)  # 마스킹본은 이미 바로 세운 상태
    images = _page_images(path)
    pages = []
    for page, (img, scale) in zip(parsed.pages, images):
        boxes = find_mask_boxes(img, scale)
        pages.append(VerifyPage(page.index, _page_text(page.lines, boxes), _png(img), boxes, img, page.lines, scale))
    return VerifyDocument(str(path), parsed.kind, pages)
