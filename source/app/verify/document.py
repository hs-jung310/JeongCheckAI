"""검증 1단계: 마스킹본을 처음부터 다시 읽는다 (마스킹 단계 결과는 쓰지 않는다).

- 쪽별 텍스트: PDF 텍스트 층 또는 OCR. 가린 칸(검은 박스)은 텍스트에서 사라지므로, 이미지에서 검은 박스를 찾아
  박스에 적힌 라벨을 읽고 그 자리에 "[가림:이름#40217]"·"[가림:임대인 도장]"을 넣는다 (라벨을 못 읽으면 "[가림]").
  → LLM·규칙이 '값이 없음'과 '값은 있지만 가려짐'을 구분하고, 가명 코드로 서류 간 이름을 대조한다.
- 쪽별 이미지: 긴 변 1280px PNG (LLM 입력)
- 글자 위치(lines): 서명란·직인 자리를 잘라 확대해서 묻는 AI 체크용 (ai_checks.py)
"""

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image

from app.common import mask_label
from app.common.mask_label import MaskLabel
from app.common.parse import load_document
from app.common.types import Line

MASK_TOKEN = "[가림]"  # 무엇을 가렸는지 모르는 박스. 아는 박스는 MaskLabel.token ("[가림:주민번호]")
LABEL_PX_PER_PT = 4.0  # PDF 박스 라벨을 읽을 해상도 (작은 이름 박스의 라벨도 읽히게)
LLM_MAX_SIDE = 1280


@dataclass
class VerifyPage:
    index: int
    text: str  # "[가림]" 표시가 들어간 텍스트
    image_png: bytes
    mask_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    mask_labels: list[list[MaskLabel]] = field(default_factory=list)  # mask_boxes와 같은 순서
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
            zoom = min(150 / 72, 4000 / max(page.rect.width, page.rect.height))  # 큰 쪽(1pt=1px 스캔본)은 줄인다
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB)
            out.append((np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy(), zoom))
    return out


def find_mask_boxes(img: np.ndarray, scale: float) -> list[tuple[float, float, float, float]]:
    """가림 박스(라벨 글씨가 있어도, 겹쳐 ㄱ자여도). app/common/mask_label.find_boxes."""
    return mask_label.find_boxes(img, scale)


def _label_crops(path: Path, page_no: int, img: np.ndarray, scale: float, boxes: list[tuple]) -> list[np.ndarray]:
    """박스마다 라벨 읽기용 이미지. PDF는 박스만 고해상도로 다시 그린다 (150dpi 쪽 이미지로는 작은 라벨이 뭉개진다)."""
    crops = []
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as doc:
            page = doc[page_no - 1]
            for b in boxes:
                z = LABEL_PX_PER_PT
                pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z), clip=pymupdf.Rect(b), colorspace=pymupdf.csRGB)
                c = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
                crops.append(mask_label.label_crop(c, z))
        return crops
    for b in boxes:
        c = img[max(int(b[1] * scale), 0):int(b[3] * scale), max(int(b[0] * scale), 0):int(b[2] * scale)]
        k = 2.0 if c.shape[0] < 60 else 1.0  # 사진의 작은 박스는 키워서
        if k > 1:
            c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        crops.append(mask_label.label_crop(c, 150 / 72 * k))
    return crops


def _inside(line: Line, boxes: list[tuple]) -> bool:
    """줄이 가림 박스 안의 라벨 글씨인가 (OCR은 흰 라벨 글씨도 읽는다)."""
    cx = (line.char_boxes[0][0] + line.char_boxes[-1][2]) / 2
    cy = sum(b[1] + b[3] for b in line.char_boxes) / (2 * len(line.char_boxes))
    return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)


def tokens(labels: list[MaskLabel]) -> str:
    return " ".join(l.token for l in labels) or MASK_TOKEN


def _png(img: np.ndarray) -> bytes:
    h, w = img.shape[:2]
    k = min(1.0, LLM_MAX_SIDE / max(h, w))
    small = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img
    ok, buf = cv2.imencode(".png", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


def _page_text(lines: list[Line], boxes: list[tuple], labels: list[list[MaskLabel]] | None = None) -> str:
    """줄과 가림 박스를 행 단위로 모아 왼쪽부터 잇는다. 박스가 줄 안쪽이면 그 글자 위치에 끼운다."""
    items = []  # (y중심, x, 높이, 텍스트)
    free = list(boxes)
    token = {b: tokens(labels[i]) if labels else MASK_TOKEN for i, b in enumerate(boxes)}
    for line in lines:
        x0, y0 = line.char_boxes[0][0], min(b[1] for b in line.char_boxes)
        y1 = max(b[3] for b in line.char_boxes)
        text, inside = line.text, []
        for b in list(free):
            cy = (b[1] + b[3]) / 2
            if y0 - 2 <= cy <= y1 + 2 and line.char_boxes[0][0] < b[0] < line.char_boxes[-1][2]:
                pos = next((i for i, cb in enumerate(line.char_boxes) if cb[0] >= b[0]), len(line.text))
                inside.append((pos, token[b]))
                free.remove(b)
        for pos, tok in sorted(inside, reverse=True):
            text = text[:pos] + f" {tok} " + text[pos:]
        items.append(((y0 + y1) / 2, x0, y1 - y0, text))
    for b in free:
        items.append(((b[1] + b[3]) / 2, b[0], b[3] - b[1], token[b]))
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
        labels = mask_label.read_labels(_label_crops(path, page.index, img, scale, boxes))
        lines = [ln for ln in page.lines if not (ln.char_boxes and _inside(ln, boxes))]
        pages.append(VerifyPage(page.index, _page_text(lines, boxes, labels), _png(img), boxes, labels, img, lines,
                                scale))
    return VerifyDocument(str(path), parsed.kind, pages)
