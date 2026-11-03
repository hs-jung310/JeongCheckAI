"""검증 4-b단계: channel=ai 체크 (도장·서명·직인처럼 눈으로 봐야 하는 것).

1. 텍스트·추출 필드로 확정할 수 있으면 그것으로 (설계 원칙 5 — 규칙으로 되는 판정은 코드가 한다)
   rt_recipient_unmasked(가림 여부) · lc_full_copy(쪽 번호) · lc_payee_in_terms(특약 받는 사람 필드)
   · ac_dependent_signature(부양자 칸 비었으면 해당 없음) · fr_seal('직인 생략' 문구) · rt_alt_doc_signed(은행 이체확인증)
2. 도장·서명·직인: 마스킹이 원본에서 찾아 가린 박스의 라벨("임대인 도장", "임차인 서명")이 있으면 그것으로 판정한다
   (도장 글자·서명 필체도 이름이라 가리기로 함 → 마스킹본에서는 도장을 직접 볼 수 없다). 라벨이 없으면 **픽셀로** 판정한다. 글자 위치로 서명란·직인 자리를 찾고, 그 둘레에서
   - 빨간 인주 비율 (도장·직인·확정일자·중개사 인장)
   - 서명 표시 둘레의 잉크 비율 (표시 글자 자체는 빼고 — 손글씨 서명)
   을 잰다. 확실히 있음 → PASS, 확실히 비어 있음 → on_fail, 그 사이·가림 → UNKNOWN.
   V4 측정: Qwen3-VL 8B에 잘라 확대해서 물어도 74% — 도장 없는 칸을 "도장이 겹쳐 있음"으로 답해(놓친 문제 3건)
   시각 판정에는 쓰지 않는다. 자리를 못 찾으면(OCR이 표시를 못 읽음) UNKNOWN.
3. LLM(전체 쪽)은 시각만으로 정해지지 않는 남은 질문에만 — 납부확인서 날인(rt_alt_doc_signed), 쪽 번호 없는 계약서의 전체 쪽.
4. 가드 (명세 4.4): 근거(쪽·무엇을 보았나)가 없는 '있음'은 UNKNOWN. 가린 칸은 UNKNOWN
   (masked_is_fail 체크는 on_fail). '해당 없음'은 체크가 해당 없음을 허용할 때만 받아 준다.
"""

import re
from dataclasses import dataclass, field

import numpy as np

from app.common.mask_label import MaskLabel, token_label
from app.verify import llm_client
from app.verify.checks import FAIL, PASS, SKIP, UNKNOWN, CheckResult
from app.verify.document import VerifyDocument, VerifyPage
from app.verify.extract import Extraction

ANSWERS = ["yes", "no", "not_applicable", "masked", "unclear"]

# '해당 없음'을 받아 주는 체크와 그때의 상태 (나머지 체크는 해당 없음 답을 UNKNOWN으로)
NOT_APPLICABLE = {
    "ac_dependent_signature": SKIP,  # 부양자 칸이 비어 있음
    "rt_alt_doc_signed": SKIP,  # 은행 이체확인증
    "lc_payee_in_terms": PASS,  # 특약에 다른 받는 사람이 없음 → 임대인에게 보내면 된다
}

# OCR은 도장이 겹친 "(인)"을 "(언)"·"(안)"으로 읽기도 한다
SIGN_MARK = r"\(\s*서\s*명\s*또\s*는\s*인\s*\)|\(\s*[인언안엔연]\s*\)|\(\s*서\s*명\s*\)"
# 볼 자리. mode: all = 자리마다 있어야 PASS (당사자 모두 날인) / any = 한 곳만 있어도 PASS (확정일자 또는 중개사 날인)
# 자리: mark = 볼 곳을 알려 주는 글자, row = 같은 행에 있어야 하는 글자, kind = stamp(빨간 인장만) | sign(서명 또는 도장),
#       pad = stamp를 찾을 범위 (글자 높이의 배수, 가로·세로), after = OCR이 표시를 못 읽었을 때 그 오른쪽을 볼 글자,
#       row_end = 행 오른쪽 끝을 본다 (중개사 인장은 표시 없이 행 끝에 찍힌다)
SPOTS = {
    "ac_signature": dict(mode="all", spots=[
        dict(kind="sign", mark=SIGN_MARK, row=r"대상자|본인\)", what="대상자(본인) 서명란")]),
    "ac_dependent_signature": dict(mode="all", spots=[
        dict(kind="sign", mark=SIGN_MARK, row=r"부양자\s*성", what="부양자 서명란")]),
    "lc_signatures": dict(mode="all", spots=[
        dict(kind="sign", mark=SIGN_MARK, row=r"성\s*명|임\s*차\s*인\s*확\s*인", what="당사자 서명·날인란",
             after=r"성\s*명\s*[:：]?\s*[가-힣]{2,4}")]),
    "fr_seal": dict(mode="all", spots=[
        dict(kind="stamp", mark=r"(?:구청|시|군|읍|면|동)장\s*$|청장\s*$|직인", what="발급기관장 이름 옆 직인 자리", pad=(5, 3.5))]),
    "lc_fixed_date": dict(mode="any", spots=[
        dict(kind="stamp", mark=r"확\s*정\s*일\s*자", what="확정일자 도장", pad=(9, 5)),
        dict(kind="stamp", row_end=r"개\s*업\s*공\s*인\s*중\s*개\s*사|사\s*무\s*소\s*명\s*칭", what="공인중개사 날인 자리",
             pad=(4, 1.3))]),
}
# 판정 기준 (V4 합성 서류 41개 입력에서 측정: 있음 1.2~10 / 없음 0~0.17, 서명 잉크 있음 0.09~0.6 / 없음 0~0.01)
RED_PRESENT, RED_ABSENT = 0.8, 0.2  # 빨간 픽셀 수 / 글자 높이²
INK_PRESENT, INK_ABSENT = 0.05, 0.02  # 표시 둘레 잉크 픽셀 수 / 표시 넓이
# 서명 둘레: 표시 박스에서 왼쪽 0.3·위 1.6·오른쪽 1.5·아래 0.5 글자 높이
# (왼쪽은 인쇄된 이름이 붙어 있어 좁게, 아래는 다음 행 도장(중개사 인장)이 닿아 좁게 — 서명은 표시 위나 표시에 겹쳐 쓴다)
SIGN_ZONE = (0.3, 1.6, 1.5, 0.5)


@dataclass
class AiCheckRun:
    results: dict[str, CheckResult]
    raw: dict = field(default_factory=dict)
    seconds: float = 0.0


Decision = tuple[str, str, dict | None]  # (상태, 이유, 근거)


# ---------------------------------------------------------------- 1. 텍스트·필드로 확정


PARTIAL_MASK = re.compile(r"[*＊○●■□]")
PAGE_MARK = re.compile(r"^\s*-?\s*(\d{1,2})\s*/\s*(\d{1,2})\s*-?\s*$|(\d{1,2})\s*쪽\s*중\s*(\d{1,2})\s*쪽")


def _recipient_unmasked(check: dict, ex: Extraction, doc: VerifyDocument) -> Decision | None:
    transfers = ex.fields.get("transfers") or []
    if not transfers:
        return None  # 이체 건을 못 읽음 → LLM
    keys = ("recipient_name", "recipient_account")
    masked = [k for k in keys if f"transfers[].{k}" in ex.masked]
    partial = [k for t in transfers for k in keys if t.get(k) and PARTIAL_MASK.search(str(t[k]))]
    if masked or partial:
        return FAIL, "받는 분 성명이나 계좌번호가 가려져 있어요.", None
    if all(any(t.get(k) for k in keys) for t in transfers):
        # 마스킹이 항목을 적어 가린 값("[가림:이름#40217]")은 '표기돼 있었다'는 뜻 → 원문 대신 그렇게 알린다
        shown = ", ".join(sorted({_shown(t.get("recipient_name") or t.get("recipient_account")) for t in transfers}))
        return PASS, "", {"quote": f"받는 분 {shown}"}
    return None


def _shown(value) -> str:
    lab = token_label(value)
    return f"{lab.text.split('#')[0]} 표기됨(개인정보 가림)" if lab else str(value)


def _full_copy(check: dict, ex: Extraction, doc: VerifyDocument) -> Decision | None:
    marks = []
    for p in doc.pages:
        for line in p.text.splitlines():
            if m := PAGE_MARK.search(line):
                n, total = (int(m.group(1)), int(m.group(2))) if m.group(1) else (int(m.group(4)), int(m.group(3)))
                if 1 <= n <= total <= 30:
                    marks.append((n, total))
    if marks:
        total = max(t for _, t in marks)
        missing = sorted(set(range(1, total + 1)) - {n for n, _ in marks})
        if missing or len(doc.pages) < total:
            return check["on_fail"], f"전체 {total}쪽 중 {', '.join(map(str, missing))}쪽이 없어요.", None
        return PASS, "", {"quote": f"쪽 번호 1~{total}이 모두 있어요."}
    # 쪽 번호가 없으면: 계약 내용과 맨 끝 당사자란(임대인·임차인 성명)이 모두 읽혔는지
    parts = ("lessor_name", "lessee_name", "monthly_rent")
    if all(ex.fields.get(k) or k in ex.masked for k in parts):
        return PASS, "", {"quote": "계약 내용과 당사자 서명란이 모두 있어요."}
    return None


def _payee_in_terms(check: dict, ex: Extraction, doc: VerifyDocument) -> Decision | None:
    payee = ex.fields.get("payee")
    if "payee" in ex.unknown:
        return UNKNOWN, "특약의 받는 사람 정보가 가려져 있어요.", None
    if not payee or not any(payee.values()):
        return NOT_APPLICABLE["lc_payee_in_terms"], "특약에 임대인이 아닌 받는 사람이 없어요.", None
    if payee.get("name") and payee.get("account"):
        return PASS, "", {"quote": f"특약상 받는 사람 {payee['name']} {payee['account']}"}
    return check["on_fail"], "특약에 받는 사람의 성함과 계좌번호가 모두 적혀 있지 않아요.", None


def _dependent(check: dict, ex: Extraction, doc: VerifyDocument) -> Decision | None:
    if ex.fields.get("is_dependent") is False:
        return SKIP, "부양자 칸이 비어 있어요.", None
    return None  # 부양자 칸을 썼거나 모름 → 서명란 확인


def _seal_omitted(check: dict, ex: Extraction, doc: VerifyDocument) -> Decision | None:
    for p in doc.pages:
        if m := re.search(r"직\s*인\s*생\s*략", p.text):
            return PASS, "", {"page": p.index, "quote": m.group(0)}
    return None


def _alt_doc(check: dict, ex: Extraction, doc: VerifyDocument) -> Decision | None:
    if ex.fields.get("transfers") and not re.search(r"납부|기숙사|확인서", ex.detected_kind):
        return SKIP, "은행 이체확인증이에요.", None
    return None


RESOLVERS = {
    "rt_recipient_unmasked": _recipient_unmasked, "lc_full_copy": _full_copy, "lc_payee_in_terms": _payee_in_terms,
    "ac_dependent_signature": _dependent, "fr_seal": _seal_omitted, "rt_alt_doc_signed": _alt_doc,
}


# ---------------------------------------------------------------- 2. 도장·서명 자리 픽셀 판정


@dataclass
class Spot:
    check_id: str
    page: int
    label: str
    seen: str  # present | absent | unclear | masked
    red: float
    ink: float | None = None


def _rows(page: VerifyPage) -> list[list]:
    """세로로 겹치는 줄끼리 한 행으로."""
    def span(ln):
        return min(b[1] for b in ln.char_boxes), max(b[3] for b in ln.char_boxes)

    rows: list[list] = []
    for ln in sorted((ln for ln in page.lines if ln.char_boxes), key=lambda ln: sum(span(ln)) / 2):
        y0, y1 = span(ln)
        for row in rows:
            r0, r1 = row[0]
            if min(y1, r1) - max(y0, r0) > 0.4 * min(y1 - y0, r1 - r0):
                row.append(ln)
                break
        else:
            rows.append([(y0, y1), ln])
    return [r[1:] for r in rows]


def _text_box(ln, start: int, end: int) -> tuple | None:
    """글자 박스 그대로의 범위. span_bbox는 OCR 줄을 위아래 잉크까지 늘려 표시 위 서명까지 덮는다."""
    boxes = [b for ch, b in zip(ln.text[start:end], ln.char_boxes[start:end]) if not ch.isspace()]
    if not boxes:
        return None
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def _spot_boxes(spot: dict, p: VerifyPage) -> list[tuple]:
    """행마다 볼 곳의 박스 (쪽 좌표)."""
    boxes = []
    for row in _rows(p):
        text = " ".join(ln.text for ln in row)
        if spot.get("row") and not re.search(spot["row"], text):
            continue
        if spot.get("row_end"):
            if re.search(spot["row_end"], text):
                last = max(row, key=lambda ln: ln.char_boxes[-1][2])
                x1, y0, y1 = last.char_boxes[-1][2], min(b[1] for b in last.char_boxes), max(b[3] for b in last.char_boxes)
                h = y1 - y0
                # 행 끝의 가림 박스(전화번호 등)는 텍스트 줄이 아니다 → 그 뒤부터 본다
                x1 = max([x1] + [m[2] for m in p.mask_boxes if m[1] < y1 and y0 < m[3] and m[0] < x1 + 6 * h])
                boxes.append((x1 + 0.5 * h, y0, x1 + 4 * h, y1))
            continue
        found = [b for ln in row for m in re.finditer(spot["mark"], ln.text) if (b := _text_box(ln, m.start(), m.end()))]
        if not found and spot.get("after"):
            # 텍스트 PDF의 표시는 빠짐없이 읽히므로 OCR 줄에서만 (텍스트 PDF에서는 서명란 없는 '성명' 행까지 잡힌다)
            for ln in row:
                if ln.source == "ocr" and (m := re.search(spot["after"], ln.text)) and (b := _text_box(ln, m.start(), m.end())):
                    h = b[3] - b[1]
                    found.append((b[2] + 0.5 * h, b[1], b[2] + 2 * h, b[3]))
        boxes += found
    return boxes


def _cut(p: VerifyPage, region: tuple) -> np.ndarray:
    H, W = p.image.shape[:2]
    x0, y0, x1, y1 = (int(v * p.scale) for v in region)
    return p.image[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)].astype(int)


def _red(img: np.ndarray) -> int:
    # 라벨 없는 마스킹본용 대비책이라 V4에서 맞춘 엄격한 기준을 그대로 둔다 (마스킹의 도장 탐지는 바랜 인주까지 잡는
    # 느슨한 HSV 기준 — 여기서 쓰면 사진 잡음을 인장으로 읽어 lc_no_stamp 사진이 PASS된다)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return int(((r > 120) & (r - g > 50) & (r - b > 40)).sum())


def _overlaps_mask(p: VerifyPage, region: tuple) -> bool:
    return any(m[0] < region[2] and region[0] < m[2] and m[1] < region[3] and region[1] < m[3] for m in p.mask_boxes)


def _marked(p: VerifyPage, region: tuple, kind: str) -> bool:
    """region에 걸친 가림 박스에 도장(kind=stamp) 또는 도장·서명(kind=sign) 라벨이 있는가."""
    want = {"stamp"} if kind == "stamp" else {"stamp", "signature"}
    for m, labels in zip(p.mask_boxes, p.mask_labels or [[]] * len(p.mask_boxes)):
        if m[0] < region[2] and region[0] < m[2] and m[1] < region[3] and region[1] < m[3]:
            if any(l.category in want for l in labels):
                return True
    return False


def measure(spot: dict, p: VerifyPage, box: tuple) -> tuple[str, float, float | None]:
    """(보인 것, 빨간 비율, 서명 잉크 비율)."""
    h = box[3] - box[1]
    k2 = (h * p.scale) ** 2
    if spot["kind"] == "stamp":
        pad = spot["pad"]
        region = (box[0] - pad[0] * h, box[1] - pad[1] * h, box[2] + pad[0] * h, box[3] + pad[1] * h)
        red = _red(_cut(p, region)) / k2
        ink = None
        present, absent = red >= RED_PRESENT, red <= RED_ABSENT
    else:
        lx, up, rx, down = SIGN_ZONE
        region = (box[0] - lx * h, box[1] - up * h, box[2] + rx * h, box[3] + down * h)
        z = _cut(p, region)
        red = _red(z) / k2
        gray = z.mean(axis=2)
        ink_px = gray < min(170, np.percentile(gray, 90) - 60)
        m = 0.15 * h  # 표시 글자 자체는 뺀다
        mx0, my0 = (int((v - m - o) * p.scale) for v, o in ((box[0], region[0]), (box[1], region[1])))
        mx1, my1 = (int((v + m - o) * p.scale) for v, o in ((box[2], region[0]), (box[3], region[1])))
        ink_px[max(my0, 0):my1, max(mx0, 0):mx1] = False
        ink = ink_px.sum() / ((box[2] - box[0]) * h * p.scale ** 2)
        present = red >= RED_PRESENT or ink >= INK_PRESENT
        absent = red <= RED_ABSENT and ink <= INK_ABSENT
    # 라벨 박스는 찾는 범위가 아니라 볼 자리 자체에 걸칠 때만 (넓은 범위는 옆 행 당사자 도장까지 닿는다 — lc_no_stamp 사진)
    m = 0.25 * h
    if present or _marked(p, (box[0] - m, box[1] - m, box[2] + m, box[3] + m), spot["kind"]):
        return "present", red, ink
    # 가림은 볼 자리 자체에 걸칠 때만 — 찾는 범위가 넓어 옆 칸 가림(중개사 전화번호 등)까지 닿는다
    m = 0.25 * h
    if _overlaps_mask(p, (box[0] - m, box[1] - m, box[2] + m, box[3] + m)):
        return "masked", red, ink
    return ("absent" if absent else "unclear"), red, ink


def find_spots(check_id: str, doc: VerifyDocument) -> list[Spot]:
    out = []
    for spot in SPOTS[check_id]["spots"]:
        for p in doc.pages:
            if p.image is not None:
                out += [Spot(check_id, p.index, spot["what"], *measure(spot, p, b)) for b in _spot_boxes(spot, p)]
    return out


def _parties(check_id: str, ex: Extraction) -> int:
    """서명란이 몇 개 있어야 하나. 계약서: 임대인 + 공동임대인 + 임차인 (OCR이 한 칸을 못 찾으면 그 사람은 확인 못 한 것)."""
    if check_id == "lc_signatures":
        return 2 + len(ex.fields.get("co_lessor_names") or [])
    return 1


def _describe(s: Spot) -> str:
    what = "빨간 인장" if s.ink is None or s.red >= RED_PRESENT else "필체"
    return f"{s.page}쪽 {s.label}: {what} 있음"


def from_spots(check: dict, spots: list[Spot]) -> Decision:
    seen = [s.seen for s in spots]
    missing = ", ".join(f"{s.page}쪽 {s.label}" for s in spots if s.seen == "absent")
    present = [s for s in spots if s.seen == "present"]
    if SPOTS[check["id"]]["mode"] == "any":
        if present:
            return PASS, "", {"page": present[0].page, "quote": _describe(present[0])}
        if all(v == "absent" for v in seen):
            return check["on_fail"], f"{missing}에 도장이 보이지 않아요.", {"page": spots[0].page, "quote": missing}
    else:
        if all(v == "present" for v in seen):
            return PASS, "", {"page": spots[0].page, "quote": " / ".join(_describe(s) for s in present)}
        if "absent" in seen:
            return check["on_fail"], f"{missing}에 서명이나 도장이 보이지 않아요.", {"page": spots[0].page, "quote": missing}
    if "masked" in seen:
        if check.get("masked_is_fail"):
            return check["on_fail"], "가리면 안 되는 부분을 가렸어요.", None
        return UNKNOWN, "확인할 부분이 가려져 있어요.", None
    return UNKNOWN, "흐리거나 잘려서 서명·도장을 확실히 확인하기 어려워요.", None


# ---------------------------------------------------------------- 2-a. 가림 박스 라벨로 판정


@dataclass
class Mark:
    page: int
    label: MaskLabel
    near: str  # 박스 둘레 글자 (확정일자 도장 구별용)


def _marks(doc: VerifyDocument) -> list[Mark]:
    out = []
    for p in doc.pages:
        for box, labels in zip(p.mask_boxes, p.mask_labels or []):
            h = box[3] - box[1]
            near = " ".join(ln.text for ln in p.lines if ln.char_boxes and ln.char_boxes[0][1] < box[3] + h
                            and ln.char_boxes[-1][3] > box[1] - h and ln.char_boxes[0][0] < box[2] + h
                            and ln.char_boxes[-1][2] > box[0] - h)
            out += [Mark(p.index, l, near) for l in labels if l.category in ("stamp", "signature")]
    return out


# 체크 → 날인이 있어야 하는 주인들. 주인을 모르는 라벨은 쓰지 않는다 (확정일자 도장·옆 칸 필체를 당사자 날인으로
# 잘못 세면 미날인 계약서가 PASS된다 — 합성 lc_unsigned에서 실제로 났다)
LABEL_PARTIES = {
    "lc_signatures": ["lessor", "lessee"],
    "ac_signature": ["self"],
    "ac_dependent_signature": ["dependent"],
}
FIXED_DATE_RE = re.compile(r"확\s*정\s*일\s*자|주\s*민\s*센\s*터|행\s*정\s*복\s*지")


def from_labels(check: dict, doc: VerifyDocument, ex: Extraction) -> Decision | None:
    """마스킹 라벨로 PASS를 정할 수 있으면 PASS, 아니면 None (픽셀 판정으로 넘긴다).
    라벨은 '있음'의 근거로만 쓴다 — 라벨이 없다고 FAIL로 단정하지 않는다 (사용자가 해제했거나 라벨 없는 옛 마스킹본)."""
    marks = _marks(doc)
    if not marks:
        return None
    cid = check["id"]

    def quote(ms: list[Mark]) -> dict:
        return {"page": ms[0].page, "quote": " / ".join(f"{m.page}쪽 {m.label.text}(가림 처리)" for m in ms)}

    if cid in LABEL_PARTIES:
        need = list(LABEL_PARTIES[cid])
        if cid == "lc_signatures":
            need += ["lessor"] * len(ex.fields.get("co_lessor_names") or [])
        used: list[Mark] = []
        for role in need:
            have = [m for m in marks if m.label.role == role and all(m is not u for u in used)]  # 같은 라벨이 여럿일 수 있다
            if not have:
                return None
            used.append(have[0])
        return PASS, "", quote(used)
    if cid == "lc_fixed_date":
        ok = [m for m in marks if m.label.category == "stamp" and
              (m.label.role in ("agent", "issuer") or (m.label.role is None and FIXED_DATE_RE.search(m.near)))]
        ok += [m for m in marks if m.label.category == "signature" and m.label.role == "agent"]
        return (PASS, "", quote(ok)) if ok else None
    if cid == "fr_seal":
        ok = [m for m in marks if m.label.category == "stamp" and m.label.role in ("issuer", None)]
        return (PASS, "", quote(ok)) if ok else None
    return None


# ---------------------------------------------------------------- 3. 전체 쪽으로 묻기


PAGE_SYSTEM = (
    "너는 한국 행정 서류를 확인하는 검수자다. 이미지에서 직접 본 것만 답한다. "
    "확인할 곳이 검은 박스로 가려졌으면 masked, 흐리거나 잘려서 판단할 수 없으면 unclear. "
    "먼저 evidence에 무엇을 보았는지 짧게 적고 그에 맞는 answer를 고른다."
)


def _ask_pages(spec: dict, checks: list[dict], doc: VerifyDocument) -> tuple[dict, float]:
    answer = {"type": "object", "properties": {
        "evidence": {"type": "string"}, "page": {"type": ["integer", "null"]},
        "answer": {"type": "string", "enum": ANSWERS}}, "required": ["evidence", "page", "answer"]}
    schema = {"type": "object", "properties": {c["id"]: answer for c in checks}, "required": [c["id"] for c in checks]}
    questions = "\n".join(f"- {c['id']}: {c['question']}" for c in checks)
    text = (f"'{spec['name']}' 서류 이미지 {len(doc.pages)}쪽이다 (첫 이미지가 1쪽). 질문마다 답하라. "
            f"질문이 이 서류에 해당하지 않으면 not_applicable, yes·no이면 page에 확인한 쪽 번호.\n{questions}")
    out = llm_client.chat_json(PAGE_SYSTEM, text, [p.image_png for p in doc.pages], schema)
    return {c["id"]: out.data.get(c["id"]) or {} for c in checks}, out.seconds


def _from_answer(check: dict, a: dict, n_pages: int) -> Decision:
    answer, page, evidence = a.get("answer"), a.get("page"), (a.get("evidence") or "").strip()
    if answer == "yes":
        if not evidence or not isinstance(page, int) or not 1 <= page <= n_pages:
            return UNKNOWN, "확인한 위치를 찾지 못했어요.", None  # 근거 없는 PASS 금지
        return PASS, "", {"page": page, "quote": evidence}
    if answer == "no":
        return check["on_fail"], evidence, {"page": page, "quote": evidence} if evidence else None
    if answer == "not_applicable" and check["id"] in NOT_APPLICABLE:
        return NOT_APPLICABLE[check["id"]], "이 서류에는 해당하지 않아요.", None
    if answer == "masked":
        if check.get("masked_is_fail"):
            return check["on_fail"], "가리면 안 되는 부분을 가렸어요.", None
        return UNKNOWN, "확인할 부분이 가려져 있어요.", None
    return UNKNOWN, "흐리거나 잘려서 확인하기 어려워요.", None


# ---------------------------------------------------------------- 실행


def run(spec: dict, doc: VerifyDocument, ex: Extraction, results: dict[str, CheckResult]) -> AiCheckRun:
    """results: 규칙 단계 결과 (ai 체크는 status=None, 적용 조건으로 SKIP된 것은 그대로 둔다). 제자리 수정."""
    run_ = AiCheckRun(results)
    page_checks = []
    for check in spec["checks"]:
        res = results[check["id"]]
        if check["channel"] != "ai" or res.status is not None:
            continue
        resolver = RESOLVERS.get(check["id"])
        if resolver and (decided := resolver(check, ex, doc)):
            _set(res, check, *decided, by="text")
        elif check["id"] in SPOTS and (decided := from_labels(check, doc, ex)):
            _set(res, check, *decided, by="mask_label")
        elif check["id"] in SPOTS:
            spots = find_spots(check["id"], doc)
            run_.raw.setdefault("spots", []).extend(
                {"check": s.check_id, "page": s.page, "label": s.label, "seen": s.seen, "red": round(s.red, 2),
                 "ink": None if s.ink is None else round(s.ink, 3)} for s in spots)
            decided = from_spots(check, spots) if spots else None
            if decided and decided[0] == PASS and len(spots) < _parties(check["id"], ex):
                decided = UNKNOWN, "서명란 일부를 찾지 못해 모든 당사자의 날인을 확인하지 못했어요.", None
            if decided:
                _set(res, check, *decided, by="pixel")
            else:
                _set(res, check, UNKNOWN, "서명·도장 자리를 찾지 못했어요.", None, by="pixel")
        else:
            page_checks.append(check)

    if page_checks:
        try:
            answers, sec = _ask_pages(spec, page_checks, doc)
            run_.seconds += sec
            run_.raw["pages"] = answers
            for check in page_checks:
                _set(results[check["id"]], check, *_from_answer(check, answers[check["id"]], len(doc.pages)), by="llm_page")
        except llm_client.LLMError as e:
            run_.raw["pages_error"] = str(e)
            for check in page_checks:
                _set(results[check["id"]], check, UNKNOWN, "AI 확인에 실패했어요.", None, by="llm_page")
    return run_


def _set(res: CheckResult, check: dict, status: str, reason: str, evidence: dict | None, by: str) -> None:
    res.status, res.reason, res.evidence, res.decided_by = status, reason, evidence, by
    if status in (PASS, SKIP):
        res.fix_hint = ""
