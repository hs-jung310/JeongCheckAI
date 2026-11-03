"""값 정규화: LLM이 돌려준 날짜·금액·이름을 비교할 수 있는 형태로 바꾼다.

LLM은 형식 지시를 잘 지키지 않는다 ("YYYY-MM-DD"로 달라고 해도 "2026.02.25 10:31:07"). 비교는 항상 여기를 거친다.
"""

import re
from datetime import date

_DATE_RES = [
    re.compile(r"(?P<y>\d{4})\s*[.\-/년]\s*(?P<m>\d{1,2})\s*[.\-/월]\s*(?P<d>\d{1,2})"),
    re.compile(r"^(?P<y>\d{2})[.\-/](?P<m>\d{1,2})[.\-/](?P<d>\d{1,2})"),  # 26.2.25
    re.compile(r"^(?P<y>\d{4})(?P<m>\d{2})(?P<d>\d{2})$"),  # 20260225
    re.compile(r"^(?P<y>\d{2})(?P<m>\d{2})(?P<d>\d{2})$"),  # 750315 (주민번호 앞자리)
]
CENTURY_PIVOT = 30  # 두 자리 연도: 30 이하 → 2000년대, 그 밖 → 1900년대 (생년월일·발급일 모두 이 범위)


def to_date(value) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    text = str(value).strip()
    for pattern in _DATE_RES:
        if m := pattern.search(text):
            y = int(m.group("y"))
            if y < 100:
                y += 2000 if y <= CENTURY_PIVOT else 1900
            try:
                return date(y, int(m.group("m")), int(m.group("d")))
            except ValueError:
                return None
    return None


def to_month(value) -> str | None:
    """'2026-02' 형태. 날짜든 '2026-02' 문자열이든 받는다."""
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}", value.strip()):
        return value.strip()
    d = to_date(value)
    return f"{d.year:04d}-{d.month:02d}" if d else None


_KOR_UNITS = {"억": 100_000_000, "만": 10_000, "천": 1_000}


def to_money(value) -> int | None:
    """'550,000원', '₩10,000,000', '55만원', '1억 2천만원' → 원 단위 정수."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    text = re.sub(r"[\s,₩원금정]", "", str(value))
    if text.isdigit():
        return int(text)
    total, matched = 0, False
    for m in re.finditer(r"(\d+(?:\.\d+)?)(억|천만|백만|만|천)", text):
        num, unit = float(m.group(1)), m.group(2)
        mult = {"천만": 10_000_000, "백만": 1_000_000}.get(unit) or _KOR_UNITS[unit]
        total += int(num * mult)
        matched = True
    return total if matched else None


def to_name(value) -> str | None:
    """이름 비교용: 공백·괄호 표기((인), (서명))·직함 제거."""
    if value is None:
        return None
    text = re.sub(r"\(.*?\)|\s+", "", str(value))
    text = re.sub(r"(님|씨)$", "", text)
    return text or None


def name_key(value) -> str | None:
    """서류 간 이름 대조용 키: 가명 코드. 가린 이름 "[가림:이름#40217]"은 그 코드, 보이는 이름은 같은 키로 코드를 만든다
    → 한쪽은 가리고 한쪽은 안 가렸어도 같은 사람이면 같다. 코드를 못 읽은 이름("[가림:이름]")·이름이 아닌 가림은 None(모름)."""
    from app.common.mask_label import pseudonym, token_label

    if value is None or value == "":
        return None
    lab = token_label(value)
    if lab is not None:
        return lab.code if lab.category == "name" else None
    name = to_name(value)
    return pseudonym(name) if name else None
