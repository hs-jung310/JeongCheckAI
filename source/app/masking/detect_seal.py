"""2-d 도장·서명 탐지 (원본에서): 도장 글자·서명 필체도 이름이라 가리고, 박스에 "임대인 도장"처럼 적는다.

검증 단계는 마스킹본을 보므로 도장을 직접 볼 수 없다 → 여기서 찾은 것이 곧 '날인 있음'의 근거가 된다.
그래서 확실히 있을 때만 도장·서명 라벨을 붙이고, 애매하면 그냥 '가림'으로 가린다.

1. 빨간 인주: HSV로 붉은 픽셀(바랜 인주 포함)을 모아 글자 높이 기준으로 덩어리를 만든다.
   둥글거나 네모난 덩어리 → 도장, 길쭉한 것 → 서명(빨간 펜 필체)
2. 서명란 표시 "(서명 또는 인)" 둘레의 잉크 (흑백 스캔의 손글씨 서명). OCR이 도장·필체에 가린 표시를
   "(서인)"·"(서명"처럼 읽어도 받아 준다.
3. 주인(role): 같은 행 왼쪽의 이름 탐지 역할 → 행 글자(임대인·임차인·중개사·구청장…) → 구역 머리글
"""

import re

import cv2
import numpy as np
import pymupdf
from PIL import Image

from app.common.types import BBox, Detection, Document, Line
from app.masking import detect_label

RENDER_DPI = 150
MAX_SIDE = 3000  # 큰 쪽(1pt=1px로 만든 스캔 PDF 등)은 긴 변을 이 픽셀로 줄인다

# 서명란 표시. 도장·필체가 겹치면 OCR이 "(서인)", "(서명", "또는 인)"처럼 일부만 읽는다
# ("(서명 또는 인)"이 필체에 덮여 "(서육인)", "(서을인)"으로, 도장에 잘려 "(서" + "인)" 두 줄로 읽힌다)
SIGN_MARK = re.compile(
    r"\(\s*(?:서\s*명|서\s*인|인|언|안|엔|연|날\s*인)[^()]{0,10}\)"
    r"|\(\s*서[^()]{0,8}[인언안]\s*\)"
    r"|\(\s*서\s*명?\s*(?:또\s*는|및)?[^()]{0,6}$"
    r"|^\s*(?:또\s*는|및)?\s*(?:날\s*)?[인언안]\s*\)"
    r"|(?:또\s*는|및)\s*(?:날\s*)?[인언안]\s*\)"
)
# 서명 찾는 범위: 표시 박스에서 왼쪽·위·오른쪽·아래 (글자 높이 배수). verify/ai_checks.SIGN_ZONE과 같은 생각
SIGN_ZONE = (0.3, 1.6, 1.5, 0.5)
INK_PRESENT, INK_ABSENT = 0.05, 0.02  # 표시 둘레 잉크 픽셀 / 표시 넓이
# OCR은 깨끗한 표시를 정확히 읽는다. 표시가 깨져 읽혔으면("(서육인)") 그 위에 필체·도장이 겹친 것
CLEAN_MARKS = {"(서명또는인)", "(인)", "(서명)", "(서명및날인)", "(서명또는날인)", "(날인)", "(서명또는날인)"}

ROW_ROLES = [  # 행 글자 → 주인
    (re.compile(r"임\s*대\s*사\s*업\s*자|임\s*대\s*인"), "lessor"),
    (re.compile(r"임\s*차\s*인"), "lessee"),
    (re.compile(r"중\s*개\s*사|대\s*표\s*자"), "agent"),
    (re.compile(r"부\s*양\s*자"), "dependent"),
    (re.compile(r"대\s*상\s*자|본\s*인\)"), "self"),
    (re.compile(r"(?:구청|시|군|읍|면|동)\s*장\s*$|청\s*장|직\s*인|확\s*정\s*일\s*자"), "issuer"),
]
NAME_ROLES = {"lessor", "lessee", "agent", "sender", "recipient", "self", "dependent"}


# ---------------------------------------------------------------- 쪽 이미지


def page_images(doc: Document) -> dict[int, tuple[np.ndarray, float]]:
    """쪽 → (RGB 이미지, 좌표 단위당 픽셀)."""
    if doc.kind == "image":
        img = doc.images.get(1)
        if img is None:
            img = np.array(Image.open(doc.path).convert("RGB"))
        return {1: (img, 1.0)}
    out = {}
    with pymupdf.open(doc.path) as pdf:
        for i, page in enumerate(pdf, start=1):
            z = min(RENDER_DPI / 72, MAX_SIDE / max(page.rect.width, page.rect.height))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z), colorspace=pymupdf.csRGB)
            out[i] = (np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy(), z)
    return out


def red_mask(img: np.ndarray) -> np.ndarray:
    """붉은 인주 픽셀 (바랜 분홍빛 포함). 검은 글씨·회색 배경·파란 펜은 빠진다."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h <= 12) | (h >= 160)) & (s >= 50) & (v >= 60)


def _text_height(lines: list[Line], fallback: float) -> float:
    hs = [b[3] - b[1] for ln in lines for b in ln.char_boxes[:1]]
    return float(np.median(hs)) if hs else fallback


# ---------------------------------------------------------------- 주인


def _overlap_y(a: BBox, b: BBox) -> float:
    return min(a[3], b[3]) - max(a[1], b[1])


def owner(bbox: BBox, page_lines: list[Line], names: list[Detection], h: float) -> str | None:
    """도장·서명의 주인. 서류 안의 자리(행 글자 → 구역 머리글)를 먼저 보고, 없으면 옆 이름의 역할.
    이름 역할은 다른 쪽에서 물려받은 것일 수 있어(임대인이 이체확인증의 받는 분이기도 함) 마지막에 본다."""
    cy = (bbox[1] + bbox[3]) / 2
    row = [ln for ln in page_lines if ln.char_boxes and ln.char_boxes[0][1] - h < cy < ln.char_boxes[-1][3] + h
           and ln.char_boxes[0][0] < bbox[2]]
    row.sort(key=lambda ln: bbox[0] - ln.char_boxes[-1][2] if ln.char_boxes[-1][2] <= bbox[0] else 0)
    # 1) 같은 행 글자 (가까운 줄부터)
    for ln in row:
        for pattern, role in ROW_ROLES:
            if pattern.search(ln.text):
                return role
    # 2) 구역 머리글 (임대인·임차인·개업공인중개사 표의 왼쪽 칸)
    for ln in row:
        if (role := detect_label._section_role(ln, page_lines)) in NAME_ROLES:
            return role
    # 3) 같은 행(세로로 겹침) 왼쪽 또는 밑에 깔린 이름
    near = [d for d in names if d.role in NAME_ROLES and _overlap_y(d.bbox, bbox) > 0
            and d.bbox[0] < bbox[2] and bbox[0] - d.bbox[2] < 15 * h]
    if near:
        return min(near, key=lambda d: abs((d.bbox[0] + d.bbox[2]) / 2 - (bbox[0] + bbox[2]) / 2)).role
    return None


# ---------------------------------------------------------------- 1. 빨간 인주


def _red_marks(img: np.ndarray, scale: float, h: float) -> list[tuple[BBox, str, float]]:
    """(박스, stamp|signature, 빨간 픽셀/글자높이²)."""
    hp = max(h * scale, 6.0)
    red = red_mask(img).astype(np.uint8)
    if red.sum() < 0.3 * hp * hp:
        return []
    k = max(int(hp), 3)  # 바랜 도장은 테두리가 끊겨 조각나고, 펜 필체는 획이 떨어져 있다
    grouped = cv2.dilate(red, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(grouped)
    out = []
    for x, y, w, ht, _ in stats[1:n]:
        # 부풀린 만큼 되돌린 실제 붉은 픽셀 범위
        ys, xs = np.nonzero(red[y:y + ht, x:x + w])
        if len(xs) == 0:
            continue
        x0, x1, y0, y1 = x + xs.min(), x + xs.max() + 1, y + ys.min(), y + ys.max() + 1
        bw, bh = x1 - x0, y1 - y0
        amount = len(xs) / hp ** 2
        if amount < 0.12 or max(bw, bh) < 0.8 * hp or max(bw, bh) > 15 * hp:
            continue  # 티끌, 또는 쪽 전체를 덮는 붉은 인쇄(배경 무늬)
        aspect = bw / bh
        kind = "stamp" if 0.55 <= aspect <= 1.8 and min(bw, bh) >= 1.2 * hp else "signature"
        out.append(((x0 / scale, y0 / scale, x1 / scale, y1 / scale), kind, amount))
    return out


# ---------------------------------------------------------------- 2. 서명란 표시 둘레 잉크


def _mark_box(line: Line, start: int, end: int) -> BBox | None:
    boxes = [b for ch, b in zip(line.text[start:end], line.char_boxes[start:end]) if not ch.isspace()]
    if not boxes:
        return None
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def _ink(img: np.ndarray, scale: float, mark: BBox, other_text: list[BBox]) -> tuple[float, BBox | None]:
    """(잉크 비율, 잉크가 있는 범위). 표시 글자와 다른 인쇄 글자는 뺀다."""
    h = mark[3] - mark[1]
    lx, up, rx, down = SIGN_ZONE
    zone = (mark[0] - lx * h, mark[1] - up * h, mark[2] + rx * h, mark[3] + down * h)
    H, W = img.shape[:2]
    zx0, zy0 = max(int(zone[0] * scale), 0), max(int(zone[1] * scale), 0)
    zx1, zy1 = min(int(zone[2] * scale), W), min(int(zone[3] * scale), H)
    z = img[zy0:zy1, zx0:zx1].astype(int)
    if z.size == 0:
        return 0.0, None
    gray = z.mean(axis=2)
    ink = gray < min(170, np.percentile(gray, 90) - 60)
    m = 0.15 * h
    for b in [mark] + other_text:
        bx0, by0 = int((b[0] - m) * scale) - zx0, int((b[1] - m) * scale) - zy0
        bx1, by1 = int((b[2] + m) * scale) - zx0, int((b[3] + m) * scale) - zy0
        ink[max(by0, 0):max(by1, 0), max(bx0, 0):max(bx1, 0)] = False
    ratio = ink.sum() / max((mark[2] - mark[0]) * h * scale ** 2, 1)
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        return ratio, None
    return ratio, ((zx0 + xs.min()) / scale, (zy0 + ys.min()) / scale, (zx0 + xs.max() + 1) / scale,
                   (zy0 + ys.max() + 1) / scale)


def _sign_marks(img: np.ndarray, scale: float, page_lines: list[Line]) -> list[tuple[BBox, str]]:
    """(박스, signature|unclear). 잉크가 확실히 있으면 표시+필체 범위를 서명으로, 애매하면 표시 자리만 '가림'."""
    out = []
    for ln in page_lines:
        for m in SIGN_MARK.finditer(ln.text):
            mark = _mark_box(ln, m.start(), m.end())
            if mark is None:
                continue
            h = mark[3] - mark[1]
            # 잉크로 치지 않을 인쇄 글자: 윗줄·아랫줄, 같은 행이면 표시보다 왼쪽에 끝나는 다른 줄(인쇄된 이름).
            # 표시가 든 줄의 다른 글자는 남긴다 — OCR은 표시에 겹친 필체를 같은 줄의 글자("서지우 서지우 (서육인)")로 읽는다
            others = []
            for o in page_lines:
                if o is ln or not o.char_boxes:
                    continue
                ob = (o.char_boxes[0][0], min(c[1] for c in o.char_boxes), o.char_boxes[-1][2],
                      max(c[3] for c in o.char_boxes))
                if _overlap_y(ob, mark) <= 0.3 * h or ob[2] <= mark[0] + 0.2 * h:
                    others.append(ob)
            ratio, inked = _ink(img, scale, mark, others)
            garbled = re.sub(r"\s+", "", m.group(0)) not in CLEAN_MARKS
            if ratio >= INK_PRESENT and inked:
                out.append(((min(mark[0], inked[0]), min(mark[1], inked[1]), max(mark[2], inked[2]),
                             max(mark[3], inked[3])), "signature"))
            elif garbled:  # 필체가 표시 위에 겹쳐 있다 → 표시 자리를 조금 넓혀 가린다
                out.append(((mark[0] - 0.3 * h, mark[1] - 0.4 * h, mark[2] + 0.3 * h, mark[3] + 0.4 * h), "signature"))
            elif ratio > INK_ABSENT:
                out.append((mark, "unclear"))
    return out


# ---------------------------------------------------------------- 3. 당사자 자리 둘레의 남은 필체


PARTY_ROLES = {"lessor", "lessee", "agent", "self", "dependent"}


def _loose_ink(img: np.ndarray, scale: float, page_lines: list[Line], anchors: list[BBox], covered: list[BBox],
               h: float) -> list[BBox]:
    """당사자 이름·도장·서명란 옆 행에서 인쇄 글자(OCR 줄)·표 선·이미 가린 곳·빨간 인주 밖의 잉크 덩어리.
    OCR 줄 박스보다 넓게 쓴 손글씨 서명("조 수길")이 남지 않게 '가림'으로 가린다 (서명이라고 단정하지는 않는다)."""
    H, W = img.shape[:2]
    hp = max(h * scale, 6.0)
    gray = img.mean(axis=2)
    keep = np.zeros((H, W), bool)
    for a in anchors:
        x0, x1 = int((a[0] - h) * scale), int((a[2] + 6 * h) * scale)
        y0, y1 = int((a[1] - 0.3 * h) * scale), int((a[3] + 0.3 * h) * scale)
        keep[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    if not keep.any():
        return []
    ink = (gray < min(170, float(np.percentile(gray, 90)) - 60)) & keep & ~red_mask(img)
    m = 0.1 * h
    for b in [(ln.char_boxes[0][0], min(c[1] for c in ln.char_boxes), ln.char_boxes[-1][2],
               max(c[3] for c in ln.char_boxes)) for ln in page_lines] + covered:
        ink[max(int((b[1] - m) * scale), 0):max(int((b[3] + m) * scale), 0),
            max(int((b[0] - m) * scale), 0):max(int((b[2] + m) * scale), 0)] = False
    u8 = ink.astype(np.uint8)
    long = int(hp * 1.5)  # 표 선
    lines_h = cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (long, 1)))
    lines_v = cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, long)))
    u8[(lines_h | lines_v) > 0] = 0
    k = max(int(hp * 0.3), 3)
    grouped = cv2.dilate(u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(grouped)
    out = []
    for x, y, w, ht, _ in stats[1:n]:
        ys, xs = np.nonzero(u8[y:y + ht, x:x + w])
        if len(xs) < 0.05 * hp * hp or max(xs.max() - xs.min(), ys.max() - ys.min()) < 0.5 * hp:
            continue
        out.append(((x + xs.min()) / scale, (y + ys.min()) / scale, (x + xs.max() + 1) / scale,
                    (y + ys.max() + 1) / scale))
    return out


# ---------------------------------------------------------------- 탐지


def detect(doc: Document, others: list[Detection]) -> list[Detection]:
    """others: 먼저 찾은 탐지들 (이름 역할로 주인을 정하고, 이미 가린 곳은 남은 필체에서 뺀다)."""
    names = [d for d in others if d.category == "name"]
    found = []
    images = page_images(doc)
    for page in doc.pages:
        if page.index not in images:
            continue
        img, scale = images[page.index]
        lines = [ln for ln in page.lines if ln.char_boxes]
        h = _text_height(lines, img.shape[0] / scale / 80)
        page_names = [d for d in names if d.page == page.index]
        for bbox, kind, amount in _red_marks(img, scale, h):
            role = owner(bbox, lines, page_names, h)
            if role == "issuer":  # 확정일자·기관 직인은 네모난 틀이 길쭉해도 도장
                kind = "stamp"
            found.append(Detection(
                id="", page=page.index, bbox=bbox, category=kind, role=role, detector="seal",
                confidence=0.95 if kind == "stamp" else 0.85, text="",
                reason=f"붉은 인주 {amount:.1f}" + (" (도장 모양)" if kind == "stamp" else " (필체)"),
            ))
        for bbox, kind in _sign_marks(img, scale, lines):
            role = owner(bbox, lines, page_names, h)
            found.append(Detection(
                id="", page=page.index, bbox=bbox, category="signature", role=role, detector="seal",
                confidence=0.85 if kind == "signature" else 0.5,
                text="" if kind == "signature" else "unclear",  # unclear → 라벨 '가림' (있다고 단정하지 않는다)
                reason="서명란 둘레 필체" if kind == "signature" else "서명란 둘레 잉크 애매 → 가림만",
            ))
        page_found = [d for d in found if d.page == page.index]
        anchors = [d.bbox for d in page_names] + [d.bbox for d in page_found]
        covered = [d.bbox for d in others if d.page == page.index] + [d.bbox for d in page_found]
        for bbox in _loose_ink(img, scale, lines, anchors, covered, h):
            found.append(Detection(
                id="", page=page.index, bbox=bbox, category="signature", role=owner(bbox, lines, page_names, h),
                detector="seal", confidence=0.5, text="unclear", reason="당사자 자리 옆 필체 (OCR 줄 밖) → 가림만",
            ))
    return found
