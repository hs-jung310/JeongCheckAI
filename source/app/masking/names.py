"""이름 후처리: 탐지기들이 찾은 이름을 문서 전체에서 다시 찾고, 역할(임대인·임차인 등)을 맞춘다.

- 반복 검색: 한 번 찾은 이름이 다른 곳에 또 나오면 그 위치도 탐지한다
  (OCR이 띄어쓰기를 빼먹은 "최민지은원상복구"처럼 NER이 놓치는 경우).
- 역할 전파: 역할 없는 이름이 역할이 확인된 이름과 같으면(조사 붙음, OCR 오타 1자모 허용) 역할을 물려받는다.
"""

from app.common.types import Detection, Line

JOSA = "은는이가을를의에과와도께"
MIN_REPEAT_LEN = 3  # 2글자 이름은 일반 단어와 겹치기 쉬워 반복 검색하지 않는다

_CHO = 21 * 28  # 초성 하나당 음절 수 (중성 21 × 종성 28)
_JUNG = 28


def jamo(text: str) -> list[str]:
    """한글 음절을 초성·중성·종성 번호로 푼다 ('민' → ['c6', 'j20', 'f4'])."""
    out = []
    for ch in text:
        code = ord(ch) - 0xAC00
        if 0 <= code < 11172:
            out += [f"c{code // _CHO}", f"j{code % _CHO // _JUNG}", f"f{code % _JUNG}"]
        else:
            out.append(ch)
    return out


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def strip_josa(name: str, known: str) -> str:
    """NER 결과는 조사가 붙어 올 수 있다 ("이서연은")."""
    if len(name) == len(known) + 1 and name[-1] in JOSA:
        return name[:-1]
    return name


def same_person(name: str, known: str) -> bool:
    name = strip_josa(name, known)
    if len(name) != len(known):
        return False
    return name == known or edit_distance(jamo(name), jamo(known)) <= 1


def find_repeats(lines: list[Line], detections: list[Detection]) -> list[Detection]:
    names = {d.text: d for d in detections if d.category == "name" and len(d.text) >= MIN_REPEAT_LEN}
    found = []
    for line in lines:
        for text, src in names.items():
            start = line.text.find(text)
            while start != -1:
                bbox = line.span_bbox(start, start + len(text))
                if bbox is not None:
                    found.append(
                        Detection(
                            id="", page=line.page, bbox=bbox, category="name", role=src.role, detector="repeat",
                            confidence=round(min(src.confidence, line.score), 3), text=text,
                            reason=f"다른 곳에서 찾은 이름 반복 ({src.detector})",
                        )
                    )
                start = line.text.find(text, start + 1)
    return found


def propagate_roles(detections: list[Detection]) -> list[Detection]:
    known = {d.text: d.role for d in detections if d.category == "name" and d.role}
    for d in detections:
        if d.category != "name" or d.role is not None:
            continue
        match = next((k for k in known if same_person(d.text, k)), None)
        if match:
            d.role = known[match]
            d.reason = f"'{match}'({d.role})와 같은 이름" + (f" · {d.reason}" if d.reason else "")
    return detections
