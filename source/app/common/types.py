"""파싱·탐지 단계에서 쓰는 내부 자료형. API 응답 스키마는 app/schemas/에 따로 둔다."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

BBox = tuple[float, float, float, float]  # (x0, y0, x1, y1), 좌상단 원점. PDF는 pt, 이미지는 px


@dataclass
class Line:
    """한 줄의 텍스트와 글자별 좌표. text[i]의 위치가 char_boxes[i]."""

    page: int
    text: str
    char_boxes: list[BBox]
    source: str  # pdf | ocr
    score: float = 1.0  # OCR 인식 점수 (PDF는 1.0)
    # OCR 줄 안에서 잉크가 없는 x 구간들 (페이지 좌표). 추정 글자 박스 가장자리를 글자 사이 빈칸에 맞출 때 쓴다
    gaps: list[tuple[float, float]] | None = None
    # OCR 줄이 나온 쪽의 흑백 이미지와 좌표→픽셀 배율. 가릴 박스를 위아래 잉크까지 늘릴 때 쓴다
    page_gray: Any = field(default=None, repr=False)
    px_per_unit: float = 1.0

    def span_bbox(self, start: int, end: int) -> BBox | None:
        """text[start:end]를 덮는 박스. 공백 글자는 제외한다."""
        boxes = [b for ch, b in zip(self.text[start:end], self.char_boxes[start:end]) if not ch.isspace()]
        if not boxes:
            return None
        x0, x1 = min(b[0] for b in boxes), max(b[2] for b in boxes)
        y0, y1 = min(b[1] for b in boxes), max(b[3] for b in boxes)
        if self.gaps is not None:
            # 값이 줄 처음/끝에 붙어 있으면 줄 박스 끝까지 덮는다 (OCR 표 칸에서 흔함)
            if not self.text[:start].strip():
                x0 = self.char_boxes[0][0]
            if not self.text[end:].strip():
                x1 = self.char_boxes[-1][2]
            x0, x1 = self._snap(x0, x1, limit=(y1 - y0) * 0.7)
        if self.page_gray is not None:
            y0, y1 = self._extend_to_ink(x0, y0, x1, y1)
        return (x0, y0, x1, y1)

    def _extend_to_ink(self, x0: float, y0: float, x1: float, y1: float) -> tuple[float, float]:
        """박스 바로 위아래에 잉크가 이어져 있으면 그만큼 늘린다 (최대 줄 높이의 60%).
        손글씨 이름은 인쇄 글자 줄보다 크고 위아래로 삐져나와, OCR 줄 높이로만 가리면 윗부분이 보인다.
        빈 행이 3줄 이어지면 멈춰서 윗줄·아랫줄로 번지지 않는다."""
        g, k = self.page_gray, self.px_per_unit
        h_img, w_img = g.shape
        c0, c1 = max(int(x0 * k), 0), min(int(x1 * k) + 1, w_img)
        r0, r1 = int(y0 * k), int(y1 * k)
        limit = int((r1 - r0) * 0.6)
        region = g[max(r0, 0):min(r1, h_img), c0:c1]
        if region.size == 0 or limit <= 0:
            return y0, y1
        threshold = np.percentile(region, 90) - 60  # 배경보다 충분히 어두우면 잉크

        def grow(start: int, step: int) -> int:
            edge, blank, r = start, 0, start + step
            while 0 <= r < h_img and abs(r - start) <= limit and blank < 3:
                if (g[r, c0:c1] < threshold).any():
                    edge, blank = r, 0
                else:
                    blank += 1
                r += step
            return edge

        return grow(r0, -1) / k, (grow(r1 - 1, 1) + 1) / k

    def _snap(self, x0: float, x1: float, limit: float) -> tuple[float, float]:
        """박스 왼쪽 끝은 왼쪽 빈칸으로, 오른쪽 끝은 오른쪽 빈칸으로 넓힌다 (limit 이내에서만)."""
        if not any(g0 <= x0 <= g1 for g0, g1 in self.gaps):
            left = [g1 for g0, g1 in self.gaps if g1 <= x0 and x0 - g1 <= limit]
            if left:
                x0 = max(left)
        if not any(g0 <= x1 <= g1 for g0, g1 in self.gaps):
            right = [g0 for g0, g1 in self.gaps if g0 >= x1 and g0 - x1 <= limit]
            if right:
                x1 = min(right)
        return x0, x1


@dataclass
class Page:
    index: int  # 1부터
    width: float
    height: float
    source: str  # pdf | ocr
    lines: list[Line] = field(default_factory=list)


@dataclass
class Document:
    path: str
    kind: str  # pdf | image
    pages: list[Page]
    # 이미지 입력을 바로 세운 경우: 쪽 → 바로 세운 이미지(마스킹본의 바탕), 입력 픽셀 → 그 이미지 픽셀 행렬
    images: dict[int, Any] = field(default_factory=dict)
    transforms: dict[int, Any] = field(default_factory=dict)

    @property
    def lines(self) -> list[Line]:
        return [line for page in self.pages for line in page.lines]


@dataclass
class Detection:
    id: str
    page: int
    bbox: BBox
    category: str  # name | rrn | birth | phone | account | email | address_detail | biz_no | stamp | signature
    role: str | None  # lessor | lessee | agent | issuer | self | dependent | sender | recipient | None
    detector: str  # regex | label | ner | repeat | seal | user
    confidence: float
    text: str = ""  # 디버그·평가용. API 응답에는 넣지 않는다
    action: str = "mask"  # mask | keep
    reason: str = ""
    label: Any = None  # 가림 박스에 적을 라벨 (app.common.mask_label.MaskLabel). 파이프라인이 채운다

    @property
    def needs_review(self) -> bool:
        return self.confidence < 0.8
