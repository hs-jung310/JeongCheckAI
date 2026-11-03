"""2-a 패턴 탐지: 형식이 정해진 개인정보를 정규식으로 찾는다."""

import re

from app.common.types import Detection, Line

# (category, 정규식, 가릴 그룹 번호). 그룹 0이면 매치 전체를 가린다.
# 시·도 / 시·군·구 (주소에서 남기는 부분)
_PROVINCE = r"(?:(?:서울|부산|대구|인천|광주|대전|울산|세종)(?:특별자치시|특별시|광역시|시)?|[가-힣]{1,4}(?:특별자치도|도))"
_CITY = r"[가-힣]{1,4}(?:시|군|구)"
# 시·구 뒤 첫 단어가 도로명·동·읍·면·리이거나 숫자여야 주소다 ("서울특별시 소재 주택"은 아님)
_ADDR_REST = r"(?:[가-힣\d]{0,12}(?:로|길|동|읍|면|리|가)(?=[\s\d,(]|$)|\d)"
PATTERNS: list[tuple[str, re.Pattern, int]] = [
    # 주민등록번호: 13자리 전체를 가린다 (팀 결정: 개인정보는 모두 가림. 생년월일인 앞자리도 개인정보)
    ("rrn", re.compile(r"(?<!\d)\d{6}\s*-\s*[1-8]\d{6}(?!\d)"), 0),
    # 발급기관이 뒷자리를 별표로 가린 주민번호 (가족관계증명서 "990101-2******") → 남은 앞자리도 가린다
    ("rrn_partial", re.compile(r"(?<!\d)\d{6}\s*-\s*[1-8]?\s*[*＊xX●○]{6,7}"), 0),
    ("phone", re.compile(r"(?<!\d)0(?:1[016789]|[2-6]\d?|70)[-\s.]?\d{3,4}[-\s.]?\d{4}(?!\d)"), 0),
    # 계좌번호: 하이픈으로 3~4 덩어리, 숫자 합계 10~16자리 (날짜·금액과 구분)
    ("account", re.compile(r"(?<![\d-])\d{2,6}(?:-\d{2,7}){2,3}(?![\d-])"), 0),
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), 0),
    # 주소: 시·도, 시·군·구까지만 남기고 그 뒤(도로명·번지·동·호·건물명)는 줄 끝이나 다음 칸까지 가린다
    # 시·도가 있으면 OCR이 "동탄구동탄광역로"처럼 띄어쓰기를 빼먹어도 받는다. 시·도 없이 "○○시"만 있으면
    # "즉시 지급하기로"처럼 문장과 헷갈리므로 구·군만 받는다
    ("address_detail", re.compile(
        rf"{_PROVINCE}\s*(?:{_CITY}\s*){{1,2}}({_ADDR_REST}.*?)(?=\s{{2,}}|\s*(?:전\s*화|주민\s*등록|성\s*명)|$)"), 1),
    ("address_detail", re.compile(
        rf"(?<![가-힣])[가-힣]{{1,4}}(?:구|군)\s+({_ADDR_REST}.*?)(?=\s{{2,}}|\s*(?:전\s*화|주민\s*등록|성\s*명)|$)"), 1),
    # 상세주소 조각 (주소가 다음 줄로 넘어갔거나 시·구 없이 적힌 경우): 동·호·층, 도로명 번지, 지번 번지
    ("address_detail", re.compile(r"(?<![\d-])\d{1,4}\s*동\s*\d{1,4}\s*호"), 0),
    # "제1234호"(확정일자 번호), "제2026-1440호"(공고 번호)는 주소가 아니다
    ("address_detail", re.compile(r"(?<![\d\-제])\d{1,4}\s*(?:호|층)(?![가-힣])"), 0),
    # 단, 층 뒤의 "제804호"나 칸에 홀로 있는 "제804호"는 호수다 (법 조항 "제34조의2제1호"는 앞에 글자가 붙어 있다)
    ("address_detail", re.compile(r"(?<=층)\s*제\s*\d{1,4}\s*호|^\s*제\s*\d{1,4}\s*호\s*(?:\(.*\))?\s*$"), 0),
    ("address_detail", re.compile(r"(?<=[로길])\s*(\d{1,4}(?:-\d{1,4})?)(?=[\s,(]|$)"), 1),
    ("address_detail", re.compile(r"(?<![\d-])\d{1,5}(?:-\d{1,4})?\s*번지"), 0),
]


def _valid(category: str, text: str) -> bool:
    if category == "account":
        return 10 <= sum(c.isdigit() for c in text) <= 16
    return True


# 바로 앞에 이 라벨이 있는 번호는 계좌가 아니다
NOT_ACCOUNT_LABEL_RE = re.compile(r"(거래\s*번호|접수\s*번호|승인\s*번호)\s*[:：]?\s*$")
# 사업자등록번호는 계좌가 아니라 등록번호로 가린다 (팀 결정: 사업자·중개사무소 등록번호도 가림)
BIZ_LABEL_RE = re.compile(r"(사업자\s*등록\s*번호|사업자\s*번호|등록\s*번호)\s*[:：]?\s*$")


def find_spans(text: str) -> list[tuple[str, int, int]]:
    """문자열에서 (category, start, end) 목록. 탐지·재확인·라벨 탐지가 함께 쓴다."""
    spans = []
    for category, pattern, group in PATTERNS:
        for m in pattern.finditer(text):
            start, end = m.span(group)
            value = text[start:end]
            if category == "address_detail":  # 뒤 공백·쉼표는 빼고
                end -= len(value) - len(value.rstrip(" ,"))
            if not (start < end and _valid(category, m.group(group))):
                continue
            before = text[max(0, start - 20):start]
            if category == "account" and NOT_ACCOUNT_LABEL_RE.search(before):
                continue
            if category == "account" and BIZ_LABEL_RE.search(before):
                category = "biz_no"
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
