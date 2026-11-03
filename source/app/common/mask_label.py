"""가림 박스 라벨: 가린 칸 위에 '무엇을 가렸는지'를 적고, 검증 단계에서 다시 읽는다.

정책(팀 결정): 개인정보는 모두 가린다. 대신 박스 안에 항목을 흰 글씨로 적어, 검증 LLM·규칙이
"값은 있었지만 가려졌다"를 알 수 있게 한다.
  - 이름은 가명 코드를 붙인다: 이름#40217 — 서버 비밀키(PSEUDONYM_KEY)로 만든 HMAC 4자리 + 검사 숫자 1자리.
    같은 이름이면 서류가 달라도 같은 코드라 서류 간 대조(받는 사람 = 임대인 등)를 할 수 있고,
    코드에서 이름을 되돌릴 수는 없다. 검사 숫자가 맞지 않으면(OCR 오인식) 코드를 버린다 → 대조는 '모름'.
  - 도장·서명은 누구의 것인지 붙인다: "임대인 도장", "임차인 서명"
  - 사용자가 직접 그린 박스는 무엇인지 모르므로 "가림"

라벨은 텍스트 층이 아니라 픽셀로 그린다 (텍스트를 넣으면 스캔본이 텍스트 PDF로 읽혀 OCR을 건너뛴다).
글꼴은 PyMuPDF 내장 CJK 글꼴이라 서버 OS와 상관없다.
"""

import hashlib
import hmac
import io
import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger(__name__)

# 탐지 category → 박스에 적는 말
CATEGORY_LABELS = {
    "name": "이름",
    "rrn": "주민번호",  # 13자리가 다 있었다 (행정정보 동의서 '전체 기재' 체크가 이 라벨로 PASS)
    "rrn_partial": "주민번호일부",  # 발급기관이 뒷자리를 별표로 가린 번호
    "birth": "생년월일",
    "phone": "전화번호",
    "account": "계좌번호",
    "email": "이메일",
    "address_detail": "주소",
    "biz_no": "등록번호",
    "stamp": "도장",
    "signature": "서명",
    "user": "가림",
}
# 도장·서명의 주인 (탐지 role → 라벨 앞말). 라벨을 다시 읽을 때 role로 되돌린다
ROLE_LABELS = {
    "lessor": "임대인",
    "lessee": "임차인",
    "agent": "중개사",
    "issuer": "기관",
    "self": "본인",
    "dependent": "부양자",
    "sender": "보낸분",
    "recipient": "받는분",
}
ROLE_BY_LABEL = {v: k for k, v in ROLE_LABELS.items()}
DEV_KEY = "jeongcheck-dev-pseudonym-key"


# ---------------------------------------------------------------- 가명 코드


@lru_cache(maxsize=1)
def _key() -> bytes:
    key = os.environ.get("PSEUDONYM_KEY", "")
    if not key:
        log.warning("PSEUDONYM_KEY가 없어 개발용 키로 이름 코드를 만든다 (배포 시 반드시 설정)")
        key = DEV_KEY
    return key.encode()


def normalize_name(name: str) -> str:
    """같은 사람이면 같은 문자열: 공백·괄호 표기((인) 등)·호칭 제거."""
    text = re.sub(r"\(.*?\)|\s+", "", str(name))
    return re.sub(r"(님|씨)$", "", text)


def _check_digit(digits: str) -> str:
    """EAN 방식 가중치(3,1,3,1). 숫자 하나가 틀리면 항상 걸린다."""
    total = sum(int(d) * (3 if i % 2 == 0 else 1) for i, d in enumerate(digits))
    return str((10 - total % 10) % 10)


def pseudonym(name: str) -> str:
    """이름 → 5자리 코드 (4자리 + 검사 숫자)."""
    mac = hmac.new(_key(), normalize_name(name).encode(), hashlib.sha256).digest()
    body = f"{int.from_bytes(mac[:4], 'big') % 10000:04d}"
    return body + _check_digit(body)


def valid_code(code: str) -> bool:
    return bool(re.fullmatch(r"\d{5}", code)) and _check_digit(code[:4]) == code[4]


# ---------------------------------------------------------------- 라벨 문자열


@dataclass(frozen=True)
class MaskLabel:
    category: str  # CATEGORY_LABELS의 키. 읽지 못했으면 "user"(그냥 가림)
    role: str | None = None
    code: str | None = None  # 이름 가명 코드

    @property
    def text(self) -> str:
        word = CATEGORY_LABELS[self.category]
        if self.category == "name" and self.code:
            return f"{word}#{self.code}"
        if self.category in ("stamp", "signature") and self.role in ROLE_LABELS:
            return f"{ROLE_LABELS[self.role]} {word}"
        return word

    @property
    def token(self) -> str:
        """검증 텍스트에 넣는 표시: [가림:이름#40217], 항목을 모르면 [가림]."""
        return "[가림]" if self.category == "user" else f"[가림:{self.text}]"


def label_for(category: str, role: str | None = None, text: str = "") -> MaskLabel:
    if category == "name":
        return MaskLabel("name", role, pseudonym(text) if normalize_name(text) else None)
    if category in ("stamp", "signature"):
        # 잉크가 애매해 '있다'고 단정하지 않은 자리는 그냥 가림 (detect_seal.py)
        return MaskLabel("user") if text == "unclear" else MaskLabel(category, role)
    return MaskLabel(category if category in CATEGORY_LABELS else "user")


_WORD_TO_CATEGORY = {v: k for k, v in CATEGORY_LABELS.items()}
_PARSE_RE = re.compile(
    r"(?:(?P<role>" + "|".join(ROLE_BY_LABEL) + r")\s*)?"
    r"(?P<word>" + "|".join(sorted(_WORD_TO_CATEGORY, key=len, reverse=True)) + r")"
    r"(?:\s*[#＃]?\s*(?P<code>\d{5}))?"
)


def parse(text: str) -> MaskLabel | None:
    """박스에서 읽은 글자 → 라벨. 모르는 글자면 None."""
    flat = re.sub(r"\s+", "", text or "")
    m = _PARSE_RE.search(flat)
    if not m:
        return None
    category = _WORD_TO_CATEGORY[m.group("word")]
    if category == "name":
        code = m.group("code")
        return MaskLabel("name", None, code if code and valid_code(code) else None)
    if category in ("stamp", "signature"):
        return MaskLabel(category, ROLE_BY_LABEL.get(m.group("role") or ""))
    return MaskLabel(category)


_CODE_RE = re.compile(r"[#＃]\s*(\d{5})(?!\d)")


def parse_all(text: str) -> list[MaskLabel]:
    """한 박스에 라벨이 여럿일 때 (도장 밑 이름: '이름#40217 임대인 도장').
    OCR이 '이름'의 글자를 빠뜨려도("이#66501") 검사 숫자가 맞는 #코드는 이름 코드로 받는다."""
    flat = re.sub(r"\s+", "", text or "")
    out = []
    for m in _PARSE_RE.finditer(flat):
        if lab := parse(m.group(0)):
            out.append(lab)
    codes = {l.code for l in out if l.category == "name" and l.code}
    for m in _CODE_RE.finditer(flat):
        if valid_code(m.group(1)) and m.group(1) not in codes:
            out = [l for l in out if not (l.category == "name" and l.code is None)]  # 코드 없는 '이름'을 대신한다
            out.append(MaskLabel("name", None, m.group(1)))
    return list(dict.fromkeys(out))


TOKEN_RE = re.compile(r"\[가림(?::(?P<label>[^\]]+))?\]")


def token_label(value) -> MaskLabel | None:
    """값 안의 가림 표시 → 라벨 ("[가림:이름#40217]", "가림:이름#40217", "이름#40217")."""
    if not isinstance(value, str):
        return None
    if m := TOKEN_RE.search(value):
        return parse(m.group("label") or "") or MaskLabel("user")
    if re.search(r"가림\s*:", value):
        return parse(value.split(":", 1)[1])
    if re.fullmatch(r"\s*이름\s*[#＃]\s*\d{5}\s*", value):
        return parse(value)
    return None


# ---------------------------------------------------------------- 그리기


@lru_cache(maxsize=1)
def _font_bytes() -> bytes:
    import pymupdf

    return pymupdf.Font("cjk").buffer


@lru_cache(maxsize=64)
def _font(px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(io.BytesIO(_font_bytes()), px)


MIN_FONT_PX = 9  # 이보다 작으면 OCR이 못 읽는다 → 글씨를 넘치게 쓰지 않고 그만큼 작게라도 그린다
MAX_FONT_RATIO = 0.62  # 박스 높이 대비 글자 크기


def _fit(lines: list[str], w: int, h: int) -> int:
    size = int(h * MAX_FONT_RATIO / len(lines))
    while size > MIN_FONT_PX:
        if max(_font(size).getbbox(s)[2] for s in lines) <= w * 0.84:  # 좌우에 검은 여백을 남긴다 (박스 찾기)
            break
        size -= 1
    return size


def _split(text: str) -> list[str]:
    """한 라벨을 두 줄로: '임대인 도장' → 임대인 / 도장, '이름#40217' → 이름 / #40217."""
    if " " in text:
        return text.split(" ", 1)
    if "#" in text:
        a, b = text.split("#", 1)
        return [a, "#" + b]
    return [text]


def _layout(texts: list[str], w: int, h: int) -> tuple[list[str], int]:
    """(줄들, 글자 px). 라벨 여러 개는 한 줄에 하나씩 또는 한 줄에 모두, 하나면 한 줄 또는 두 줄 중 글자가 큰 쪽."""
    options = [[" ".join(texts)], texts] if len(texts) > 1 else [texts, _split(texts[0])]
    best = max(options, key=lambda lines: _fit(lines, w, h))
    return best, _fit(best, w, h)


def draw(img: Image.Image, box: tuple[int, int, int, int], labels: list[MaskLabel]) -> None:
    """img 위 box(px)를 검게 칠하고 라벨을 흰 글씨로 가운데 적는다."""
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(img)
    d.rectangle(box, fill="black")
    w, h = x1 - x0, y1 - y0
    if w < 6 or h < 6 or not labels:
        return
    lines, size = _layout([l.text for l in labels], w, h)
    font = _font(max(size, 4))
    line_h = font.getbbox("가")[3]
    gap = int(size * 0.15)
    total = line_h * len(lines) + gap * (len(lines) - 1)
    y = y0 + (h - total) / 2
    for s in lines:
        bb = font.getbbox(s)
        d.text((x0 + (w - bb[2]) / 2, y - bb[1] + (line_h - (bb[3] - bb[1])) / 2), s, font=font, fill="white")
        y += line_h + gap


def labels_png(labels: list[MaskLabel], w_pt: float, h_pt: float, px_per_pt: float = 4.0) -> bytes:
    """PDF에 이미지로 얹을 라벨 박스 (PDF는 텍스트 층에 글자를 넣지 않는다)."""
    w, h = max(int(w_pt * px_per_pt), 2), max(int(h_pt * px_per_pt), 2)
    img = Image.new("RGB", (w, h), "black")
    draw(img, (0, 0, w, h), labels)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- 찾기·읽기 (마스킹본)


def solid_black(img: np.ndarray, px_per_pt: float) -> np.ndarray:
    """꽉 찬 검은 영역 (uint8 0/1). 글자 획·표 선처럼 가는 검정은 열림 연산으로 지우고, 안의 흰 라벨 글씨 구멍은 메운다."""
    black = (img.max(axis=2) < 40).astype(np.uint8)
    k = max(3, int(round(2.4 * px_per_pt)))  # 약 2.4pt보다 가는 검정은 글자 획
    solid = cv2.morphologyEx(black, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    # 열림은 박스 가장자리의 얇은 검정(두 줄 라벨의 좌우 여백)까지 지워 박스를 위아래로 쪼갠다
    # → 남은 덩어리에서 k 안쪽의 검정만 되살린다 (표 선은 k만큼만 붙어 박스가 거의 안 커진다)
    solid = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * k + 1, 2 * k + 1))) & black
    contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(solid)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled


def find_boxes(img: np.ndarray, scale: float) -> list[tuple[float, float, float, float]]:
    """가림 영역(검은 박스, 겹쳐서 ㄱ자여도 하나)의 바깥 사각형들. 반환은 좌표 단위(px/scale).
    scale: 좌표 단위당 픽셀 (PDF는 pt당, 이미지는 1)."""
    px_per_pt = scale if scale > 1.2 else 150 / 72  # 이미지 입력은 대략 150dpi로 본다
    solid = solid_black(img, px_per_pt)
    n, _, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=4)
    boxes = []
    min_side = 4 * px_per_pt  # 약 4pt
    for x, y, w, h, area in stats[1:n]:
        if w < min_side * 1.5 or h < min_side or area / (w * h) < 0.5:
            continue
        boxes.append((x / scale, y / scale, (x + w) / scale, (y + h) / scale))
    return boxes


def label_crop(crop_img: np.ndarray, px_per_pt: float) -> np.ndarray:
    """박스 부분 이미지 → OCR용 (검은 영역 안은 반전해 흰 바탕 검은 글씨, 영역 밖 글자는 지운다)."""
    solid = solid_black(crop_img, px_per_pt).astype(bool)
    out = np.full_like(crop_img, 255)
    out[solid] = 255 - crop_img[solid]
    return out


def read_labels(crops: list[np.ndarray]) -> list[list[MaskLabel]]:
    """label_crop()으로 만든 박스 이미지마다 라벨들을 OCR로 읽는다. 못 읽으면 [MaskLabel('user')] (그냥 가림).
    작은 PDF 박스는 호출하는 쪽이 고해상도로 잘라 넘긴다 (verify/document.py)."""
    if not crops:
        return []
    from app.common.parse import get_ocr

    ocr = get_ocr()
    out = []
    for c in crops:
        if c is None or c.size == 0 or min(c.shape[:2]) < 4:
            out.append([MaskLabel("user")])
            continue
        pad = 24
        c = cv2.copyMakeBorder(c, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        res = ocr.predict(np.ascontiguousarray(c))[0]
        # 두 줄 라벨은 위에서 아래로, 같은 줄은 왼쪽부터 잇는다
        items = sorted(zip(res["rec_boxes"], res["rec_texts"]), key=lambda bt: (round(bt[0][1] / 20), bt[0][0]))
        out.append(parse_all(" ".join(t for _, t in items)) or [MaskLabel("user")])
    return out
