"""검증 2·3단계: 서류 종류 확인 + 필드 추출 (LLM 호출 1회).

값 우선 원칙 (V3 첫 측정에서 Qwen3-VL 8B가 값은 맞게 뽑고 상태 표시는 거꾸로 붙임 — 보이는 값을 absent·masked로 표시):
  - 값이 있으면 상태 표시는 무시하고, 텍스트 서류는 값이 원문에 실제로 있는지 대조한다(가드).
    원문에 없으면 지어낸 값일 수 있으므로 '모름'으로 바꾼다.
  - 값이 null일 때만 상태를 쓴다: masked → 모름(가림), unreadable → 모름, absent·그 밖 → 없음
  - masked라고 답했어도 서류에 가린 칸이 하나도 없으면 가림이 아니라 모름으로 본다.
날짜·금액은 LLM이 준 형식 그대로 받고 비교는 normalize.py가 한다.
"""

import re
from dataclasses import dataclass, field

from app.verify import llm_client
from app.verify.document import MASK_TOKEN, VerifyDocument
from app.verify.normalize import to_date, to_money, to_name

STATUSES = ["found", "not_in_document", "masked", "unreadable"]
STATUS_WORDS = {"가림": "masked", "masked": "masked", "[가림]": "masked", "not_in_document": "not_in_document",
                "없음": "not_in_document", "unreadable": "unreadable", "판독불가": "unreadable", "found": "found"}
TYPE_SCHEMA = {
    "string": {"type": ["string", "null"]},
    "date": {"type": ["string", "null"]},
    "money": {"type": ["integer", "null"]},
    "boolean": {"type": ["boolean", "null"]},
}
ENUMS = {  # 정해진 값 중에서만 고르게 해 정규화를 쉽게
    "contract_kind": ["임대차계약서", "전대차계약서", "입실확인서", "기숙사 입실확인서", "실거주 확인서"],
    "cert_type": ["상세", "일반", "특정"],
}

SYSTEM = (
    "너는 한국 행정 서류를 읽고 값을 정확히 옮겨 적는 도우미다. 규칙:\n"
    "1. 서류에 보이는 값만 적는다. 추측하거나 다른 항목의 값을 옮기지 않는다.\n"
    "2. status: 값을 찾았으면 found. 서류에 그 항목이 아예 없으면 not_in_document.\n"
    f"   텍스트의 {MASK_TOKEN} 또는 이미지의 검은 박스로 가려져 있으면 masked. 흐리거나 잘려서 못 읽으면 unreadable.\n"
    "3. 생년월일은 주민등록번호 앞 6자리(YYMMDD)에서 읽는다. 뒷자리만 가려졌으면 생년월일은 보이는 것이다.\n"
    "4. 날짜는 서류에 적힌 그대로, 금액은 원 단위 숫자로 적는다."
)


@dataclass
class Extraction:
    doc_type_ok: bool | None
    detected_kind: str
    doc_type_reason: str
    fields: dict
    unknown: set[str] = field(default_factory=set)
    masked: set[str] = field(default_factory=set)
    guard_notes: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)
    seconds: float = 0.0


def _is_record_list(f: dict) -> bool:
    """항목이 여러 칸인 목록(이체 내역, 가족 구성원). 칸 정의가 없는 목록은 문자열 목록(공동임대인 이름들)."""
    return f["type"] == "list" and "items" in f


def _sub_type(spec) -> str:
    return spec["type"] if isinstance(spec, dict) else spec


def _field_schema(f: dict) -> dict:
    key = f["key"]
    if _is_record_list(f):
        props = {sub: dict(TYPE_SCHEMA[_sub_type(s)]) for sub, s in f["items"].items()}
        props["masked"] = {"type": "array", "items": {"type": "string", "enum": list(f["items"])}}
        item = {"type": "object", "properties": props, "required": list(props)}
        return {"type": "array", "items": item}
    if f["type"] == "object":
        value = {"type": ["object", "null"], "properties": {k: {"type": ["string", "null"]} for k in f["items"]}}
    elif f["type"] == "list":
        value = {"type": "array", "items": {"type": "string"}}
    elif key in ENUMS:
        value = {"anyOf": [{"type": "string", "enum": ENUMS[key]}, {"type": "null"}]}
    else:
        value = dict(TYPE_SCHEMA[f["type"]])
    return {"type": "object", "properties": {"value": value, "status": {"type": "string", "enum": STATUSES}},
            "required": ["value", "status"]}


def response_schema(spec: dict) -> dict:
    props = {
        "doc_type": {"type": "object", "properties": {
            "detected_kind": {"type": "string"}, "matches": {"type": "boolean"}, "reason": {"type": "string"}},
            "required": ["detected_kind", "matches", "reason"]},
        **{f["key"]: _field_schema(f) for f in spec["fields"]},
    }
    return {"type": "object", "properties": props, "required": list(props)}


def prompt(spec: dict, doc: VerifyDocument) -> str:
    guide = "\n".join(
        f"- {f['key']}: {f['description']}"
        + (" — 항목마다 " + ", ".join(f"{k}({s['description'] if isinstance(s, dict) else s})" for k, s in f["items"].items())
           if _is_record_list(f) else "")
        for f in spec["fields"]
    )
    return (
        f"이 서류는 '{spec['name']}' 제출 칸에 올라왔다.\n"
        f"[1] doc_type: 이 칸에 맞는 서류인지 판단하라. 인정: {', '.join(spec['accept_types'])}. "
        f"인정 안 됨: {', '.join(spec['reject_examples'])}. 가린 칸이 있는 것은 정상이다. "
        "맞지 않으면 matches=false로 하고 나머지 항목은 비워도 된다.\n"
        f"[2] 아래 항목을 찾아라.\n{guide}\n"
        f"<document_text>\n{doc.text}\n</document_text>"
    )


# ---------------------------------------------------------------- 가드: 값이 원문에 있는가


def _flat(s: str) -> str:
    return re.sub(r"[\s,.\-:()/]", "", s)


def appears(value, field_type: str, text: str) -> bool:
    if value is None or value == "" or value == []:
        return True
    flat = _flat(text)
    if field_type == "date":
        d = to_date(value)
        if d is None:
            return False
        forms = [f"{d.year}{d.month:02d}{d.day:02d}", f"{d.year}{d.month}{d.day}",
                 f"{d.year}년{d.month:02d}월{d.day:02d}일", f"{d.year}년{d.month}월{d.day}일",
                 f"{d.year % 100:02d}{d.month:02d}{d.day:02d}"]
        return any(f in flat for f in forms)
    if field_type == "money":
        m = to_money(value)
        if m is None:
            return False
        return str(m) in flat or (m % 10000 == 0 and f"{m // 10000}만" in flat)
    if field_type == "list":
        return all(appears(v, "string", text) for v in value)
    if field_type == "string":
        return _flat(str(value)) in flat or (to_name(value) or "~") in flat
    return True


def label_rows(doc: VerifyDocument, labels: list[str]) -> list[str]:
    """라벨이 칸 머리로 쓰인 줄. "받는 분 통장표시"처럼 라벨 뒤에 다른 단어가 붙은 줄은 제외한다.
    라벨 앞: 줄 처음(앞에 *·※·- 기호 허용) 또는 넓은 칸 간격
    라벨 뒤: 콜론, 괄호("주민등록번호( 990101 - …)"), 넓은 칸 간격, 줄 끝"""
    pattern = re.compile(
        r"(?:^[\s*·※\-]*|\s{2,})(?:" + "|".join(r"\s*".join(map(re.escape, l.replace(" ", ""))) for l in labels) + r")"
        r"\s*(?:[:：(（]|\s{2,}|$)"
    )
    return [row for row in doc.text.splitlines() if pattern.search(row)]


def to_scope_inputs(spec: dict, raw: dict, doc: VerifyDocument) -> tuple[dict, set, set, list[str]]:
    """LLM 응답 → (fields, unknown, masked, 가드 메모).

    가드 2가지 (텍스트 서류):
      - 원문 대조: 값이 서류 텍스트 어디에도 없으면 모름
      - 위치 대조(필드에 labels가 있을 때): 값이 그 라벨 줄에 있어야 한다. 라벨 줄이 [가림]이면 가림.
        V3에서 받는 분이 가려진 이체확인증의 받는 분을 "받는 분 통장표시: 이서연 월세" 줄에서 가져온 환각을 막는다
    """
    text = doc.text.replace(MASK_TOKEN, "")
    check_text = doc.kind == "pdf"  # OCR 텍스트는 오인식이 있어 값 대조는 하지 않는다
    has_masks = MASK_TOKEN in doc.text
    fields, unknown, masked, notes = {}, set(), set(), []

    def null_status(path: str, status: str) -> None:
        if status == "masked" and has_masks:
            unknown.add(path)
            masked.add(path)
        elif status in ("masked", "unreadable"):
            unknown.add(path)

    def accept(path: str, value, t: str, labels: list[str] | None = None):
        if labels and (rows := label_rows(doc, labels)):
            if not any(appears(value, t, r.replace(MASK_TOKEN, "")) for r in rows):
                if any(MASK_TOKEN in r for r in rows):
                    notes.append(f"{path}={value!r} 라벨 줄이 가려짐 → 가림")
                    null_status(path, "masked")
                    return None
                if check_text:
                    notes.append(f"{path}={value!r} 라벨 줄에 없음 → 모름")
                    unknown.add(path)
                    return None
        if check_text and t in ("date", "money", "string", "list") and path.split(".")[-1] not in ENUMS \
                and not appears(value, t, text):
            notes.append(f"{path}={value!r} 원문에 없음 → 모름")
            unknown.add(path)
            return None
        return value

    def status_word(v) -> str | None:
        """8B가 값 자리에 상태를 적는 경우 ("가림", "not_in_document")."""
        if isinstance(v, str):
            w = v.strip().lower()
            if w in STATUS_WORDS:
                return STATUS_WORDS[w]
        return None

    for f in spec["fields"]:
        key = f["key"]
        entry = raw.get(key)
        if _is_record_list(f):
            items = []
            for it in entry or []:
                row = {}
                for sub, s in f["items"].items():
                    path, v = f"{key}[].{sub}", it.get(sub)
                    if (word := status_word(v)) is not None:
                        v = None
                        if word == "masked":
                            null_status(path, "masked")
                    if v in (None, ""):
                        if sub in (it.get("masked") or []):
                            null_status(path, "masked")
                        row[sub] = None
                    else:
                        row[sub] = accept(path, v, _sub_type(s), s.get("labels") if isinstance(s, dict) else None)
                items.append(row)
            fields[key] = items or None
            continue
        entry = entry or {}
        value, status = entry.get("value"), entry.get("status")
        if (word := status_word(value)) is not None:
            value, status = None, word
        if value in (None, "") or (f["type"] == "list" and not value):
            null_status(key, status)
            fields[key] = [] if f["type"] == "list" else None
        else:
            fields[key] = accept(key, value, f["type"], f.get("labels"))
    return fields, unknown, masked, notes


def _merge(spec: dict, parts: list[tuple[dict, set, set, list[str]]]) -> tuple[dict, set, set, list[str]]:
    """쪽별 결과 합치기: 목록은 이어 붙이고, 단일 값은 처음 읽힌 값. 한 쪽에서라도 읽혔으면 '모름'이 아니다."""
    fields, unknown, masked, notes = {}, set(), set(), []
    for f in spec["fields"]:
        key = f["key"]
        if _is_record_list(f):
            fields[key] = [it for p in parts for it in (p[0].get(key) or [])] or None
            for p in parts:
                unknown |= {u for u in p[1] if u.startswith(f"{key}[]")}
                masked |= {u for u in p[2] if u.startswith(f"{key}[]")}
            continue
        value = next((p[0].get(key) for p in parts if p[0].get(key) not in (None, "", [])), None)
        fields[key] = value
        if value is None and any(key in p[1] for p in parts):
            unknown.add(key)
            if any(key in p[2] for p in parts):
                masked.add(key)
    for p in parts:
        notes += p[3]
    return fields, unknown, masked, notes


def run(spec: dict, doc: VerifyDocument) -> Extraction:
    # 한 쪽에 한 건인 서류(은행 이체확인증)는 쪽마다 따로 묻는다 — 여러 쪽을 한 번에 넣으면 건을 빠뜨린다 (V3)
    per_page = spec.get("extract_per_page") and len(doc.pages) > 1
    docs = [VerifyDocument(doc.path, doc.kind, [p]) for p in doc.pages] if per_page else [doc]
    results = [llm_client.chat_json(SYSTEM, prompt(spec, d), [p.image_png for p in d.pages], response_schema(spec))
               for d in docs]
    seconds = sum(r.seconds for r in results)
    dt = results[0].data.get("doc_type") or {}
    raw = {"pages": [r.data for r in results]} if per_page else results[0].data
    if not dt.get("matches"):
        return Extraction(False, dt.get("detected_kind", ""), dt.get("reason", ""), {}, raw=raw, seconds=seconds)
    parts = [to_scope_inputs(spec, r.data, d) for r, d in zip(results, docs)]
    fields, unknown, masked, notes = _merge(spec, parts) if per_page else parts[0]
    return Extraction(True, dt.get("detected_kind", ""), dt.get("reason", ""), fields, unknown, masked, notes,
                      raw, seconds)
