"""2-b 라벨 탐지: "보내는 분·받는 분·성명 …" 같은 라벨 오른쪽(같은 줄) 또는 아래 값을 찾는다.

이름은 라벨이 있어야 찾을 수 있고, 계좌번호는 정규식으로도 찾지만 보낸 쪽/받는 쪽 역할은 라벨로만 알 수 있다.
"성명"처럼 역할 없는 라벨은 위쪽 구역 머리글(임대인·임차인·개업공인중개사)에서 역할을 물려받는다.
"""

import re

from app.common.types import Detection, Line
from app.masking.detect_regex import find_spans

# 라벨 → (category, role). 라벨 글자 사이 공백은 있어도 되고 없어도 된다.
LABELS: dict[str, tuple[str, str | None]] = {
    "받는 분 통장표시": ("name", "sender"),
    "내 통장표시": ("name", "sender"),
    "보내는 분": ("name", "sender"),
    "의뢰인": ("name", "sender"),
    "고객명": ("name", "sender"),
    "받는 분": ("name", "recipient"),
    "수취인": ("name", "recipient"),
    "예금주": ("name", "recipient"),
    "임대인": ("name", "lessor"),
    "임차인": ("name", "lessee"),
    "성명": ("name", None),
    "이름": ("name", None),
    "신청인": ("name", None),
    "서명": ("name", None),
    "대표": ("name", None),
    "출금계좌": ("account", "sender"),
    "입금계좌": ("account", "recipient"),
    "수취계좌": ("account", "recipient"),
    "받는 계좌": ("account", "recipient"),
    "계좌번호": ("account", None),
}

# 구역 머리글 → 그 아래 역할 없는 라벨("성명" 등)이 물려받을 역할. "other"는 정책상 당사자가 아닌 사람
SECTIONS: dict[str, str] = {
    "임대인": "lessor",
    "임차인": "lessee",
    "개업공인중개사": "other",
    "공인중개사": "other",
    "보증인": "other",
    "대리인": "other",
}

# 표 머리글로 자주 쓰이는 단어. 라벨 오른쪽 칸이 이런 단어면 값이 아니라 다른 머리글이다
HEADER_WORDS = {"구분", "성명", "이름", "출생연월일", "생년월일", "주민등록번호", "성별", "본", "관계", "주소", "전화"}


def _label_regex(label: str) -> str:
    return r"\s*".join(re.escape(ch) for ch in label.replace(" ", ""))


# 라벨은 줄 처음(번호·괄호 허용)이나 넓은 공백·구분선 뒤에만 온다 → 문장 속 "임대인 명의"는 라벨이 아님.
# 긴 라벨부터 시도해야 "받는 분 통장표시"가 "받는 분"으로 잡히지 않는다. 뒤에는 콜론·공백·줄 끝.
LABEL_RE = re.compile(
    r"(?:^[\s\d.)(\[\]]*|(?<=\s\s)|(?<=[|│]))"
    r"(?P<label>" + "|".join(_label_regex(l) for l in sorted(LABELS, key=len, reverse=True)) + r")"
    # OCR은 띄어쓰기를 자주 빼먹는다: "대표오세라"처럼 라벨 바로 뒤에 2~4자 한글이 오고 끝나면 값으로 본다
    r"(?P<sep>\s*[:：]\s*|\s+|$|(?=[가-힣]{2,4}(?:[\s(]|$)))"
)
# 서식은 "임 대 인(확인)"처럼 글자 사이를 띄어 쓴다 (별지 서식1 실거주 확인서).
# "임대인의 주소"처럼 뒤에 한글이 바로 붙으면 머리글이 아니지만, 중개사 머리글은 OCR이 뒤 단어와 붙여 읽는다
# ("개업공인중개사사무소명칭:…") → 놓치면 위쪽 "임차인" 구역을 물려받아 제3자 이름이 남으므로 붙어 있어도 인정
_OPEN_ENDED = {"개업공인중개사", "공인중개사"}
SECTION_RE = re.compile(
    r"^[\s\[(]*(?P<sec>"
    + "|".join(
        _label_regex(s) + ("" if s in _OPEN_ENDED else r"(?![가-힣])")
        for s in sorted(SECTIONS, key=len, reverse=True)
    )
    + r")"
)
# 값 안에서 다음 항목이 시작되는 곳 ("주소: …", 넓은 공백)
NEXT_FIELD_RE = re.compile(r"\s{2,}|[가-힣]{1,8}\s*[:：]")
NAME_RE = re.compile(r"[가-힣]{2,4}")
NAME_STOPWORDS = {"은행", "본인", "없음", "해당", "날인", "서명", "인감", "또는", "통장표시", "명의"} | HEADER_WORDS
JOSA = "은는이가을를의에과와도께"


def _label_info(matched: str) -> tuple[str, str | None]:
    key = re.sub(r"\s+", "", matched)
    for label, info in LABELS.items():
        if label.replace(" ", "") == key:
            return info
    raise KeyError(matched)


def _top(line: Line) -> float:
    return line.char_boxes[0][1]


def _height(line: Line) -> float:
    return line.char_boxes[0][3] - line.char_boxes[0][1]


def _section_role(line: Line, lines: list[Line]) -> str | None:
    """line이 속한 구역의 역할: 같은 쪽에서 위쪽(같은 줄 포함) 6줄 높이 안의 가장 가까운 구역 머리글.
    서식은 머리글과 "성명" 사이에 "상호:" 같은 줄이 끼어 있다 (별지 서식1 "임 대 인(확인)" → 상호 → 성명)."""
    h = _height(line)
    headers = [
        (l, m) for l in lines
        if l.page == line.page and -h * 0.5 <= _top(line) - _top(l) <= h * 6 and (m := SECTION_RE.match(l.text))
    ]
    if not headers:
        return None
    header, m = max(headers, key=lambda x: (_top(x[0]), -x[0].char_boxes[0][0]))
    return SECTIONS[re.sub(r"\s+", "", m.group("sec"))]


def _neighbor(line: Line, lines: list[Line]) -> Line | None:
    """라벨 뒤 값이 비었을 때: 같은 높이의 오른쪽 칸, 그게 머리글이면 바로 아래 칸."""
    x_end = line.char_boxes[-1][2]
    h = _height(line)
    cy = _top(line) + h / 2
    same_page = [l for l in lines if l.page == line.page and l is not line]
    # 손글씨 값은 인쇄 라벨보다 크고 위아래로 어긋나기 쉬워 세로 허용폭을 넉넉히 둔다
    right = [
        l for l in same_page
        if abs(_top(l) + _height(l) / 2 - cy) < max(h, _height(l)) * 0.8 and l.char_boxes[0][0] >= x_end - h * 0.5
    ]
    if right:
        nearest = min(right, key=lambda l: l.char_boxes[0][0])
        if nearest.text.strip() not in HEADER_WORDS:
            return nearest
    below = [
        l for l in same_page
        if 0 < _top(l) - (_top(line) + h) < h * 2 and abs(l.char_boxes[0][0] - line.char_boxes[0][0]) < h * 2
    ]
    return min(below, key=_top) if below else None


def _name_span(text: str) -> tuple[int, int] | None:
    for m in NAME_RE.finditer(text):
        word = m.group()
        if len(word) == 4 and word[-1] in JOSA:  # "이서연은" → "이서연" (3글자 "김지은"은 그대로)
            word = word[:-1]
        if word not in NAME_STOPWORDS:
            return m.start(), m.start() + len(word)
    return None


def _value_detection(line: Line, start: int, category: str, role: str | None, label: str) -> Detection | None:
    """line.text[start:]에서 category 값을 찾는다. 다음 항목이 시작되면 거기서 끊는다."""
    rest = line.text[start:]
    nxt = NEXT_FIELD_RE.search(rest)
    if nxt:
        rest = rest[: nxt.start()]
    if category == "name":
        span = _name_span(rest)
    else:
        span = next(((s, e) for cat, s, e in find_spans(rest) if cat == category), None)
    if span is None:
        return None
    s, e = start + span[0], start + span[1]
    bbox = line.span_bbox(s, e)
    if bbox is None:
        return None
    return Detection(
        id="", page=line.page, bbox=bbox, category=category, role=role, detector="label",
        confidence=round(line.score, 3), text=line.text[s:e], reason=f"라벨 '{label}'",
    )


def detect(lines: list[Line]) -> list[Detection]:
    found = []
    for line in lines:
        for m in LABEL_RE.finditer(line.text):
            category, role = _label_info(m.group("label"))
            label = re.sub(r"\s+", " ", m.group("label"))
            if role is None:
                role = _section_role(line, lines)
            det = _value_detection(line, m.end(), category, role, label)
            if det is None and not line.text[m.end():].strip():
                nb = _neighbor(line, lines)
                if nb is not None:
                    det = _value_detection(nb, 0, category, role, label)
            if det:
                found.append(det)
    return found
