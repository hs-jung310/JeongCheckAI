"""1단계 텍스트+좌표 추출. 마스킹과 검증이 각각 호출하며, 결과를 서로 넘기지 않는다.

- 텍스트 PDF: PyMuPDF rawdict로 글자별 bbox를 그대로 쓴다.
- 스캔 PDF·이미지: PaddleOCR 줄 박스를 글자 폭 비율로 나눠 글자별 bbox를 추정한다
  (한국어는 PaddleOCR return_word_box가 줄 전체를 한 단어로 돌려줘서 쓸 수 없다).
"""

import math
import os
import unicodedata
from functools import lru_cache
from pathlib import Path

import pymupdf
import numpy as np
from PIL import Image

from app.common.normalize import normalize_image
from app.common.types import BBox, Document, Line, Page

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MIN_TEXT_CHARS = 20  # 페이지 텍스트가 이보다 적으면 스캔본으로 보고 OCR
OCR_DPI = 300
# 스캔 PDF 중에는 이미지 1px을 1pt로 넣어 쪽이 큰 것(1444×2012pt 등)이 있다. 300dpi로 그리면 7000×10000px이 되어
# 메모리가 터진다(쪽마다 회색 이미지를 줄에 붙여 둔다). PaddleOCR도 긴 변 4000px로 줄여 읽으므로 그 이상은 의미가 없다.
OCR_MAX_SIDE = 4000


@lru_cache(maxsize=1)
def get_ocr():
    from paddleocr import PaddleOCR

    return PaddleOCR(
        lang="korean",
        device=os.environ.get("OCR_DEVICE", "gpu:0"),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def load_document(path: str | Path, normalize: bool = True) -> Document:
    """normalize: 이미지 입력의 방향·기울기를 바로잡는다 (마스킹본 재확인처럼 이미 바로 세운 파일은 False)."""
    path = Path(path)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        img = np.array(Image.open(path).convert("RGB"))
        images, transforms = {}, {}
        if normalize:
            norm = normalize_image(img)
            if norm.orientation or norm.skew:
                img = norm.image
                images, transforms = {1: img}, {1: norm.transform}
        h, w = img.shape[:2]
        page = Page(index=1, width=w, height=h, source="ocr", lines=_ocr_lines(img, page_no=1, scale=1.0))
        return Document(path=str(path), kind="image", pages=[page], images=images, transforms=transforms)

    pages = []
    with pymupdf.open(path) as pdf:
        for i, fpage in enumerate(pdf, start=1):
            lines = _pdf_lines(fpage, i)
            if sum(len(l.text.strip()) for l in lines) >= MIN_TEXT_CHARS:
                pages.append(Page(i, fpage.rect.width, fpage.rect.height, "pdf", lines))
                continue
            zoom = min(OCR_DPI / 72, OCR_MAX_SIDE / max(fpage.rect.width, fpage.rect.height))
            pix = fpage.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            pages.append(Page(i, fpage.rect.width, fpage.rect.height, "ocr", _ocr_lines(img, i, scale=1 / zoom)))
    return Document(path=str(path), kind="pdf", pages=pages)


def _pdf_lines(fpage: pymupdf.Page, page_no: int) -> list[Line]:
    lines = []
    raw = fpage.get_text("rawdict")
    for block in raw["blocks"]:
        for rline in block.get("lines", []):
            text, boxes = [], []
            for span in rline["spans"]:
                for ch in span["chars"]:
                    box = tuple(ch["bbox"])
                    # 다른 칸의 글자가 한 줄로 합쳐진 경우: 넓은 간격을 공백 두 개로 표시해 라벨·값 경계를 살린다
                    if boxes and box[0] - boxes[-1][2] > (box[3] - box[1]) * 0.8 and not text[-1].isspace():
                        gap = (boxes[-1][2], box[1], box[0], box[3])
                        text += [" ", " "]
                        boxes += [gap, gap]
                    text.append(ch["c"])
                    boxes.append(box)
            if "".join(text).strip():
                lines.append(Line(page_no, "".join(text), boxes, "pdf"))
    return lines


def _ocr_lines(img: np.ndarray, page_no: int, scale: float) -> list[Line]:
    res = get_ocr().predict(img)[0]
    gray = img.mean(axis=2, dtype=np.float32).astype(np.uint8)  # 줄마다 붙여 두므로 작게 (float64면 쪽당 수백 MB)
    lines = []
    for text, score, box in zip(res["rec_texts"], res["rec_scores"], res["rec_boxes"]):
        if not text.strip():
            continue
        px = [int(v) for v in box]
        x0, y0, x1, y1 = (v * scale for v in px)
        gaps = [(g0 * scale, g1 * scale) for g0, g1 in _ink_gaps(gray, px)]
        boxes = _align_boxes(text, (x0, y0, x1, y1), gaps) or _split_char_boxes(text, (x0, y0, x1, y1))
        lines.append(Line(page_no, text, boxes, "ocr", float(score), gaps, page_gray=gray, px_per_unit=1 / scale))
    return lines


def _ink_runs(box: BBox, gaps: list[tuple[float, float]]) -> list[tuple[float, float]]:
    x0, _, x1, _ = box
    edges = [x0] + [e for g in gaps for e in g] + [x1]
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a > 0.3]


def _align_boxes(text: str, box: BBox, gaps: list[tuple[float, float]]) -> list[BBox] | None:
    """글자 순서와 잉크 덩어리 순서를 동적 계획법으로 짝지어 글자별 박스를 만든다.

    한 글자 = 덩어리 1~4개 (한글은 '이' = ㅇ + ㅣ처럼 나뉜다), 흐린 이미지에서는 두 글자 = 덩어리 1개도 허용.
    비용은 예상 폭(글자 폭 가중치)과 실제 폭의 로그 비율 차이 + 공백 위치와 덩어리 사이 간격의 불일치.
    """
    _, y0, _, y1 = box
    runs = _ink_runs(box, gaps)
    chars = [i for i, c in enumerate(text) if not c.isspace()]
    n, m = len(chars), len(runs)
    if n == 0 or m == 0 or m < (n + 1) // 2 or m > n * 4:
        return None
    weights = [_char_weight(text[i]) for i in chars]
    unit = sum(b - a for a, b in runs) / sum(weights)
    space_before = [i > 0 and text[i - 1].isspace() for i in chars]

    INF = float("inf")
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(n):
        for j in range(m):
            if dp[i][j] == INF:
                continue
            for a in (1, 2):
                for b in (1, 2, 3, 4):
                    if i + a > n or j + b > m or (a == 2 and b > 1):
                        continue
                    width = runs[j + b - 1][1] - runs[j][0]
                    expected = sum(weights[i:i + a]) * unit
                    cost = math.log((width + 0.5) / (expected + 0.5)) ** 2 + (0.5 if a == 2 else 0.0)
                    if j > 0:  # 앞 덩어리와의 간격이 공백 여부와 맞는지
                        gap = runs[j][0] - runs[j - 1][1]
                        if space_before[i] and gap < unit * 0.2:
                            cost += 0.5
                        elif not space_before[i] and gap > unit * 0.6:
                            cost += 0.5
                    if dp[i][j] + cost < dp[i + a][j + b]:
                        dp[i + a][j + b] = dp[i][j] + cost
                        back[i + a][j + b] = (a, b)
    if dp[n][m] == INF:
        return None

    groups = []
    i, j = n, m
    while i > 0:
        a, b = back[i][j]
        groups.append((i - a, a, runs[j - b][0], runs[j - 1][1]))
        i, j = i - a, j - b
    boxes: list[BBox | None] = [None] * len(text)
    for start, a, gx0, gx1 in groups:
        total = sum(weights[start:start + a])
        x = gx0
        for k in range(start, start + a):  # 두 글자가 한 덩어리면 가중치 비율로 나눈다
            w = (gx1 - gx0) * weights[k] / total
            boxes[chars[k]] = (x, y0, x + w, y1)
            x += w
    for i, c in enumerate(text):  # 공백은 앞뒤 글자 사이
        if c.isspace():
            left = boxes[i - 1][2] if i > 0 and boxes[i - 1] else box[0]
            right = next((boxes[k][0] for k in range(i + 1, len(text)) if boxes[k] and not text[k].isspace()), box[2])
            boxes[i] = (left, y0, right, y1)
    return boxes


def _ink_gaps(gray: np.ndarray, box: list[int]) -> list[tuple[int, int]]:
    """줄 박스 안에서 잉크가 없는 열 구간 (픽셀 좌표). 배경보다 충분히 어두운 픽셀을 잉크로 본다."""
    x0, y0, x1, y1 = box
    crop = gray[max(y0, 0):y1, max(x0, 0):x1]
    if crop.size == 0:
        return []
    background = np.percentile(crop, 90)
    ink = (crop < background - 60).any(axis=0)
    gaps, start = [], None
    for i, has_ink in enumerate(ink):
        if not has_ink and start is None:
            start = i
        elif has_ink and start is not None:
            gaps.append((x0 + start, x0 + i))
            start = None
    if start is not None:
        gaps.append((x0 + start, x0 + len(ink)))
    return gaps


def _char_weight(ch: str) -> float:
    """맑은 고딕 기준 대략적인 글자 폭 (한글=1.0)."""
    if ch.isspace():
        return 0.3
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 1.0
    if ch.isdigit():
        return 0.55
    if ch.isalpha():
        return 0.6 if ch.isupper() else 0.5
    return 0.35  # 구두점, 하이픈, 콜론 등


def _split_char_boxes(text: str, box: BBox) -> list[BBox]:
    x0, y0, x1, y1 = box
    weights = [_char_weight(c) for c in text]
    unit = (x1 - x0) / sum(weights)
    boxes, x = [], x0
    for w in weights:
        boxes.append((x, y0, x + w * unit, y1))
        x += w * unit
    return boxes
