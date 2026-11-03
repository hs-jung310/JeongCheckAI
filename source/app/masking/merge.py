"""탐지기(정규식·라벨·NER)별 결과에서 같은 위치를 가리키는 탐지를 하나로 합친다."""

from app.common.types import BBox, Detection

# 서로 다른 category가 같은 위치를 가리킬 때 우선순위 (라벨 근거가 있는 쪽이 먼저)
PRIORITY = ["rrn", "rrn_partial", "birth", "phone", "account", "biz_no", "email", "address_detail", "name", "signature", "stamp"]
# 도장·서명은 글자 탐지와 합치지 않는다: 도장 밑의 이름도 '이름#코드'로 따로 적혀야 검증이 이름을 안다
# (겹친 박스는 그릴 때 한 사각형으로 합치고 라벨을 함께 적는다 — render.py)
MARKS = {"stamp", "signature"}


def overlap_ratio(a: BBox, b: BBox) -> float:
    """작은 박스 기준 겹침 비율."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / smaller if smaller > 0 else 0.0


def _rank(d: Detection) -> tuple:
    return (d.role is None, d.detector == "ner", PRIORITY.index(d.category), -d.confidence)


def merge(detections: list[Detection]) -> list[Detection]:
    result: list[Detection] = []
    for d in sorted(detections, key=_rank):
        same = next(
            (r for r in result if r.page == d.page and (r.category in MARKS) == (d.category in MARKS)
             and overlap_ratio(r.bbox, d.bbox) > 0.6),
            None,
        )
        if same is None:
            result.append(d)
            continue
        # 먼저 들어간 것이 우선순위가 높다. 같은 category면 근거만 합친다.
        if same.category == d.category and d.detector not in same.detector.split("+"):
            same.detector += f"+{d.detector}"
            same.confidence = max(same.confidence, d.confidence)
            same.bbox = (
                min(same.bbox[0], d.bbox[0]), min(same.bbox[1], d.bbox[1]),
                max(same.bbox[2], d.bbox[2]), max(same.bbox[3], d.bbox[3]),
            )
    result.sort(key=lambda d: (d.page, d.bbox[1], d.bbox[0]))
    for i, d in enumerate(result, start=1):
        d.id = f"d_{i:04d}"
    return result
