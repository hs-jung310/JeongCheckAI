"""2-a 패턴 탐지: 형식이 정해진 개인정보를 정규식으로 찾는다."""

import re

from app.common.types import Detection, Line

# (category, 정규식, 가릴 그룹 번호). 그룹 0이면 매치 전체를 가린다.
PATTERNS: list[tuple[str, re.Pattern, int]] = [
    # 주민등록번호: 앞 6자리(생년월일)는 남기고 뒷자리 7자리만 가린다
    ("rrn", re.compile(r"(?<!\d)\d{6}\s*-\s*([1-8]\d{6})(?!\d)"), 1),
    ("phone", re.compile(r"(?<!\d)0(?:1[016789]|[2-6]\d?|70)[-\s.]?\d{3,4}[-\s.]?\d{4}(?!\d)"), 0),
    # 계좌번호: 하이픈으로 3~4 덩어리, 숫자 합계 10~16자리 (날짜·금액과 구분)
    ("account", re.compile(r"(?<![\d-])\d{2,6}(?:-\d{2,7}){2,3}(?![\d-])"), 0),
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), 0),
    # 상세주소: 동·호·층, 도로명 번지, 지번 번지
    ("address_detail", re.compile(r"(?<![\d-])\d{1,4}\s*동\s*\d{1,4}\s*호"), 0),
    # "제1234호"(확정일자 번호), "제2026-1440호"(공고 번호)는 주소가 아니다
    ("address_detail", re.compile(r"(?<![\d\-제])\d{1,4}\s*(?:호|층)(?![가-힣])"), 0),
    ("address_detail", re.compile(r"(?<=[로길])\s*(\d{1,4}(?:-\d{1,4})?)(?=[\s,(]|$)"), 1),
    ("address_detail", re.compile(r"(?<![\d-])\d{1,5}(?:-\d{1,4})?\s*번지"), 0),
]


def _valid(category: str, text: str) -> bool:
    if category == "account":
        return 10 <= sum(c.isdigit() for c in text) <= 16
    return True


# 바로 앞에 이 라벨이 있는 번호는 계좌가 아니다 (사업자등록번호는 공고상 사업자등록증 대조에 쓰이는 공개 정보)
NOT_ACCOUNT_LABEL_RE = re.compile(r"(사업자\s*등록\s*번호|사업자\s*번호|거래\s*번호|접수\s*번호|승인\s*번호)\s*[:：]?\s*$")


def find_spans(text: str) -> list[tuple[str, int, int]]:
    """문자열에서 (category, start, end) 목록. 탐지·재확인·라벨 탐지가 함께 쓴다."""
    spans = []
    for category, pattern, group in PATTERNS:
        for m in pattern.finditer(text):
            start, end = m.span(group)
            if not (start < end and _valid(category, m.group(group))):
                continue
            if category == "account" and NOT_ACCOUNT_LABEL_RE.search(text[max(0, start - 20):start]):
                continue
            spans.append((category, start, end))
    return spans


def detect(lines: list[Line]) -> list[Detection]:
    found = []
    for line in lines:
        for category, start, end in find_spans(line.text):
            bbox = line.span_bbox(start, end)
            if bbox is None:
                continue
            found.append(
                Detection(
                    id="", page=line.page, bbox=bbox, category=category, role=None, detector="regex",
                    confidence=round(line.score, 3), text=line.text[start:end],
                )
            )
    return found
