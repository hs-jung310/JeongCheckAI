"""V1 서류 검증 테스트 데이터: 시나리오별 합성 서류(가짜 개인정보) + 정답 → 마스킹 파이프라인 통과본.

tests/fixtures/verify/{시나리오}/
  original.pdf     합성 원본 (텍스트 PDF)
  masked.pdf       마스킹 파이프라인 결과 (+ 사용자가 더 가린 경우 반영) = 검증 입력
  photo_masked.png 일부 시나리오: 원본을 사진처럼 찍고(2° 기울기·잡음) 마스킹한 것 = 사진 경로 검증 입력
  expected.json    정답: 서류 종류 통과 여부, 필드값, 체크별 기대 상태(허용 상태 목록)
tests/fixtures/verify/bundles.json  서류 묶음 시나리오 (서류 간 대조 기대 상태)

기대 상태는 지금 마스킹 정책(config/masking_policy.yaml)과 체크 명세 초안(checks/drafts/) 기준이다.
실행: uv run python scripts/make_verify_fixtures.py
"""

import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import make_hard_fixtures as hard  # noqa: E402
from app.masking.pipeline import mask_document  # noqa: E402
from app.common.mask_label import MaskLabel  # noqa: E402
from app.masking.render import render  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "verify"
MALGUN = "C:/Windows/Fonts/malgun.ttf"
MALGUN_BOLD = "C:/Windows/Fonts/malgunbd.ttf"
HAND = "C:/Windows/Fonts/HMKMAMI.TTF"
RED = (0.82, 0.12, 0.14)
_FONTS: dict[str, pymupdf.Font] = {}


def _font(path: str) -> pymupdf.Font:
    if path not in _FONTS:
        _FONTS[path] = pymupdf.Font(fontfile=path)
    return _FONTS[path]


@dataclass
class Sheet:
    """한 쪽에 글자·도장을 그린다. tag를 준 글자는 위치를 기억해 '사용자가 더 가린 경우'에 쓴다."""

    page: pymupdf.Page
    tags: dict[str, tuple] = field(default_factory=dict)

    def text(self, x, y, s, size=10.5, font=MALGUN, color=(0, 0, 0), tag=None) -> float:
        f = _font(font)
        self.page.insert_text((x, y), s, fontname=Path(font).stem, fontfile=font, fontsize=size, color=color)
        x1 = x + f.text_length(s, fontsize=size)
        if tag:
            self.tags[tag] = (x - 1, y - f.ascender * size - 1, x1 + 1, y - f.descender * size + 1)
        return x1

    def line(self, x0, y, x1):
        self.page.draw_line((x0, y), (x1, y), color=(0.4, 0.4, 0.4), width=0.6)

    def fixed_date_stamp(self, x, y, date: str, no: int, office: str):
        """확정일자 도장: 사각 테두리 + 날짜·번호·기관."""
        self.page.draw_rect(pymupdf.Rect(x, y, x + 150, y + 54), color=RED, width=1.6)
        self.text(x + 8, y + 15, "확 정 일 자", 9.5, MALGUN_BOLD, RED)
        self.text(x + 8, y + 31, f"{date}  제{no}호", 9, MALGUN, RED)
        self.text(x + 8, y + 46, office, 9, MALGUN, RED)

    def round_seal(self, cx, cy, r, chars: str):
        """원형 인장 (도장·중개사 인장). chars는 2~4글자를 2줄로."""
        self.page.draw_circle((cx, cy), r, color=RED, width=1.8)
        half = (len(chars) + 1) // 2
        rows = [chars[:half], chars[half:]] if len(chars) > 2 else [chars[0], chars[1:]]
        size = r * 0.62
        for i, row in enumerate(rows):
            w = _font(MALGUN_BOLD).text_length(row, fontsize=size)
            self.text(cx - w / 2, cy - r * 0.08 + i * size * 1.02, row, size, MALGUN_BOLD, RED)

    def square_seal(self, x, y, s, chars: str):
        """관공서 직인: 사각 인장, 글자 3×2."""
        self.page.draw_rect(pymupdf.Rect(x, y, x + s, y + s), color=RED, width=2)
        size = s * 0.3
        for i in range(0, len(chars), 2):
            self.text(x + s * 0.18, y + s * 0.38 + (i // 2) * size * 1.05, chars[i:i + 2], size, MALGUN_BOLD, RED)

    def signature(self, x, y, name):
        self.text(x, y, name, 17, HAND, (0.1, 0.1, 0.35))


def new_doc() -> pymupdf.Document:
    return pymupdf.open()


def new_sheet(doc) -> Sheet:
    return Sheet(doc.new_page(width=595, height=842))


# ---------------------------------------------------------------- 이체확인증


def rent_transfer(p: dict) -> tuple[pymupdf.Document, dict]:
    doc, tags = new_doc(), {}
    if p.get("kind") == "history":  # 통장 거래내역 화면 (서류 종류 거부 대상)
        s = new_sheet(doc)
        s.text(50, 70, "입출금 거래내역 조회", 18, MALGUN_BOLD)
        s.text(50, 100, f"계좌: {p['sender_account']}   조회기간: 2026.02.01 ~ 2026.04.30", 10)
        y = 140
        for h, x in zip(["거래일", "적요", "출금", "입금", "잔액"], [50, 140, 300, 380, 460]):
            s.text(x, y, h, 10, MALGUN_BOLD)
        balance = 2_340_000
        for t in p["transfers"]:
            y += 26
            balance -= t["amount"]
            for v, x in zip([t["date"].replace("-", "."), "인터넷뱅킹", f"{t['amount']:,}", "", f"{balance:,}"],
                            [50, 140, 300, 380, 460]):
                s.text(x, y, v, 10)
        return doc, tags
    for i, t in enumerate(p["transfers"]):
        s = new_sheet(doc)
        s.text(50, 70, "계좌이체 확인증", 20, MALGUN_BOLD)
        s.text(50, 95, "인터넷뱅킹 이체 거래에 대한 확인증입니다.", 9.5, color=(0.35, 0.35, 0.35))
        rows = [
            ("거래일시", f"{t['date'].replace('-', '.')} 10:31:07"),
            ("보내는 분", p["sender"]),
            ("출금계좌", f"{p['sender_bank']} {p['sender_account']}"),
            ("받는 분", t["recipient"]),
            ("입금은행", t["recipient_bank"]),
            ("입금계좌", t["recipient_account"]),
            ("이체금액", f"{t['amount']:,}원"),
            ("수수료", "0원"),
            ("받는 분 통장표시", f"{p['sender']} 월세"),
        ]
        y = 140
        for k, v in rows:
            s.text(60, y, k, 11)
            tag = {"받는 분": "recipient_name", "입금계좌": "recipient_account"}.get(k)
            s.text(200, y, v, 11, tag=f"{tag}_{i}" if tag else None)
            y += 30
        s.line(50, y, 545)
        s.text(60, y + 28, f"발급일시: {p['issue_date'].replace('-', '.')} 14:02:11", 10.5)
        s.text(60, 790, "본 확인증은 고객의 편의를 위해 제공되며 거래 사실 확인용입니다.", 9, color=(0.35, 0.35, 0.35))
        tags.update(s.tags)
    return doc, tags


TRANSFER_BASE = dict(
    sender="이서연", sender_bank="신한", sender_account="110-482-917305", issue_date="2026-05-02",
)


def tr(date, amount=550_000, recipient="박준호", bank="국민은행", account="123456-01-234567"):
    return dict(date=date, amount=amount, recipient=recipient, recipient_bank=bank, recipient_account=account)


OK_TRANSFERS = [tr("2026-02-25"), tr("2026-03-25"), tr("2026-04-25")]


def transfer_fields(p: dict) -> dict:
    return {
        "transfers": [
            {"date": t["date"], "amount": t["amount"], "recipient_name": t["recipient"],
             "recipient_account": t["recipient_account"], "sender_name": p["sender"]}
            for t in p["transfers"]
        ],
        "issue_date": p["issue_date"],
    }


# ---------------------------------------------------------------- 임대차계약서 / 입실확인서


def lease(p: dict) -> tuple[pymupdf.Document, dict]:
    doc = new_doc()
    if p.get("kind") == "입실확인서":
        return doc, residence_confirmation(doc, p)
    s = new_sheet(doc)
    s.text(50, 65, "주택임대차계약서", 20, MALGUN_BOLD)
    names = " · ".join(p["lessors"])
    s.text(50, 100, f"임대인({names})과 임차인({p['lessee']})은 아래 표시 주택에 관하여 다음과 같이 임대차계약을 체결한다.", 9.5)
    y = 135
    for line in [
        "[부동산의 표시]",
        f"소재지: 서울특별시 {p['address']}",
        "[계약 내용]",
        f"보증금: 금 {p['deposit']:,}원정",
        f"차임(월세): 금 {p['rent']:,}원정 (관리비 별도) 매월 25일 지불",
        f"계약기간: {p['start'].replace('-', '.')} 부터 {p['end'].replace('-', '.')} 까지",
        "[특약사항]",
        *p.get("terms", ["1. 임차인은 매월 25일 차임을 임대인 계좌로 이체한다."]),
    ]:
        s.text(50, y, line, 10)
        y += 26
    if p.get("pages", 1) == 2:
        s.text(280, 815, "1 / 2", 9)
        if p.get("drop_page2"):
            return doc, s.tags
        s = new_sheet(doc)
        y = 80
    else:
        y += 10
    s.text(50, y, f"계약일: {p['signed'].replace('-', '.')}", 10)
    y += 40
    seal_x = 470
    for role, name, rrn, addr in [("임대인", p["lessors"][0], p["lessor_rrn"], p["lessor_address"])] + \
            [("임대인", n, r, a) for n, r, a in p.get("co_lessors", [])] + \
            [("임차인", p["lessee"], p["lessee_rrn"], p["address"])]:
        s.text(50, y, role, 10.5, MALGUN_BOLD)
        s.text(110, y, f"주소: 서울특별시 {addr}", 10)
        y += 24
        s.text(110, y, f"주민등록번호: {rrn}", 10)
        s.text(300, y, "전화: 010-2345-6789" if role == "임대인" else "전화: 010-4821-7730", 10)
        s.text(410, y, f"성명: {name}", 10)
        s.text(seal_x + 20, y, "(인)", 10)
        seals = p.get("seals", True)  # True | False | "lessee_only" (임대인 날인 빠짐)
        if seals is True or (seals == "lessee_only" and role == "임차인"):
            s.round_seal(seal_x + 30, y - 4, 13, name[:2] if len(name) >= 2 else name)
        y += 36
    s.text(50, y, "개업공인중개사", 10.5, MALGUN_BOLD)
    s.text(150, y, "사무소명칭: 행복공인중개사사무소   대표 김민수   전화: 02-333-4444", 10)
    if p.get("broker_seal"):
        s.round_seal(520, y - 4, 16, "행복중개")
    if p.get("fixed_date"):
        s.fixed_date_stamp(380, 640 if p.get("pages", 1) == 1 else 360, "2026.01.12", 1234, "서울특별시 마포구 망원1동")
    if p.get("pages", 1) == 2:
        s.text(280, 815, "2 / 2", 9)
    return doc, s.tags


def residence_confirmation(doc, p) -> dict:
    """고시원 입실확인서 (별지 서식1 실거주 확인서 형식)."""
    s = new_sheet(doc)
    s.text(220, 70, "입실 확인서", 20, MALGUN_BOLD)
    y = 120
    for line in [
        f"소 재 지: 서울특별시 {p['address']}",
        f"임 차 인   성명: {p['lessee']}    생년월일: {p['lessee_rrn'][:6]}    연락처: 010-4821-7730",
        f"거 주 기 간: {p['start'].replace('-', '.')} ~ (월 단위 자동 연장)",
        f"임 대 료: 월 {p['rent']:,}원 (보증금: {p['deposit']:,}원)",
        "위 임차인이 상기와 같이 거주하고 있음을 확인합니다.",
        f"{p['signed'].replace('-', '.')}",
        "임 대 인(확인)",
        "상호: 망원스터디고시원     사업자등록번호: 105-12-34567",
        f"성명: {p['lessors'][0]}  (인)      생년월일: {p['lessor_rrn'][:6]}",
        f"임차인 확인: {p['lessee']}  (서명)",
    ]:
        s.text(60, y, line, 10.5)
        y += 34
    if p.get("seals", True):
        s.round_seal(150, 120 + 34 * 8 - 4, 13, p["lessors"][0][:2])
        s.signature(185, 120 + 34 * 9 + 2, p["lessee"])
    return s.tags


LEASE_BASE = dict(
    lessors=["박준호"], lessor_rrn="750315-1234567", lessor_address="서초구 반포대로 45, 3층",
    lessee="이서연", lessee_rrn="990101-2345678", address="마포구 월드컵로 123-4, 101동 1203호",
    deposit=10_000_000, rent=550_000, start="2026-01-15", end="2028-01-14", signed="2026-01-10",
    fixed_date=True, broker_seal=True, seals=True,
)


def lease_fields(p: dict) -> dict:
    birth = lambda rrn: f"{'19' if rrn[7] in '12' else '20'}{rrn[:2]}-{rrn[2:4]}-{rrn[4:6]}"
    return {
        "contract_kind": p.get("kind", "임대차계약서"),
        "lessor_name": p["lessors"][0], "lessor_birth": birth(p["lessor_rrn"]),
        "co_lessor_names": [n for n, _, _ in p.get("co_lessors", [])],
        "lessee_name": p["lessee"], "lessee_birth": birth(p["lessee_rrn"]),
        "address": f"서울특별시 {p['address']}",
        "contract_start": p["start"], "contract_end": p.get("end_field", p["end"]),
        "deposit": p["deposit"], "monthly_rent": p["rent"],
        "payee": p.get("payee"),
    }


# ---------------------------------------------------------------- 가족관계증명서


def family(p: dict) -> tuple[pymupdf.Document, dict]:
    doc = new_doc()
    s = new_sheet(doc)
    s.text(150, 70, f"가족관계증명서({p['cert_type']})", 20, MALGUN_BOLD)
    s.text(50, 110, "등록기준지: 서울특별시 종로구 세종대로 209", 10.5)
    y = 150
    cols = [50, 110, 190, 330, 470]
    for h, x in zip(["구분", "성명", "출생연월일", "주민등록번호", "성별"], cols):
        s.text(x, y, h, 10.5, MALGUN_BOLD)
    for rel, name, rrn, sex in p["members"]:
        y += 30
        birth = f"{'19' if rrn[7] in '12' else '20'}{rrn[:2]}년 {rrn[2:4]}월 {rrn[4:6]}일"
        for v, x in zip([rel, name, birth, rrn, sex], cols):
            s.text(x, y, v, 10.5)
    y += 50
    s.text(50, y, f"위 가족관계증명서({p['cert_type']})는 가족관계등록부의 기록사항과 틀림없음을 증명합니다.", 10)
    s.text(50, y + 34, f"발급일: {p['issue_date'][:4]}년 {p['issue_date'][5:7]}월 {p['issue_date'][8:]}일", 10.5)
    s.text(50, y + 64, f"신청인: {p['members'][0][1]}", 10.5)
    s.text(300, y + 120, "서울특별시 종로구청장", 13, MALGUN_BOLD)
    if p.get("seal") == "stamp":
        s.square_seal(445, y + 92, 48, "종로구청장인")
    elif p.get("seal") == "omitted":
        s.text(300, y + 145, "※ 전자발급 문서로 직인 생략", 9.5)
    return doc, s.tags


FAMILY_BASE = dict(
    cert_type="상세", issue_date="2026-05-02", seal="stamp",
    members=[("본인", "이서연", "990101-2345678", "여"), ("부", "이정훈", "680512-1234567", "남"),
             ("모", "김미경", "700820-2345678", "여")],
)


def family_fields(p: dict) -> dict:
    return {
        "cert_type": p["cert_type"], "issue_date": p["issue_date"], "applicant_name": p["members"][0][1],
        "members": [{"relation": r, "name": n} for r, n, _, _ in p["members"]],  # 본인 포함
    }


# ---------------------------------------------------------------- 행정정보 공동이용 사전동의서


def consent(p: dict) -> tuple[pymupdf.Document, dict]:
    doc = new_doc()
    s = new_sheet(doc)
    s.text(150, 70, "행정정보 공동이용 사전동의서", 18, MALGUN_BOLD)
    y = 115
    for line in [
        "이용기관 명칭: 서울특별시 주택정책과",
        "이용사무(이용목적): 청년월세 신청 요건 충족 여부 확인",
        "공동이용 행정정보(첨부서류): 건강보험 자격 확인서, 소득금액증명원, 주민등록등·초본",
        "본인(건강보험상 부양자)은(는) 위 사무의 처리를 위하여 「전자정부법」 제36조에 따른",
        "행정정보의 공동이용을 통하여 본인의 공동이용 행정정보를 확인하는 것에 동의합니다.",
    ]:
        s.text(50, y, line, 10)
        y += 24
    y += 16
    s.text(50, y, f"* 신청인 주민등록번호( {p['rrn'][:6]} - ", 10.5)
    s.text(250, y, p["rrn"][7:], 10.5, tag="rrn_back")
    s.text(310, y, ")", 10.5)
    y += 50
    s.text(330, y, f"{p['date'][:4]}년 {p['date'][5:7]}월 {p['date'][8:]}일", 10.5)
    y += 40
    s.text(230, y, f"대상자(본인)  성    명: {p['name']}", 10.5)
    s.text(470, y, "(서명 또는 인)", 9)
    if p.get("signed", True):
        s.signature(480, y - 4, p["name"])
    s.text(330, y + 22, f"생년월일: {p['rrn'][:6]}", 10)
    s.text(330, y + 42, "전화번호: 010-4821-7730", 10)
    y += 90
    s.text(50, y, "※ 본인이 건강보험상 피부양자일 경우 부양자의 개인정보 제공 및 동의가 필요합니다.", 9.5)
    y += 34
    dep = p.get("dependent")
    s.text(230, y, f"부양자  성    명: {dep['name'] if dep else ''}", 10.5)
    s.text(470, y, "(서명 또는 인)", 9)
    if dep and dep.get("signed"):
        s.signature(480, y - 4, dep["name"])
    s.text(330, y + 22, f"주민등록번호: {dep['rrn'] if dep else ''}", 10)
    s.text(380, 780, "서울특별시장 귀하", 12, MALGUN_BOLD)
    return doc, s.tags


CONSENT_BASE = dict(name="이서연", rrn="990101-2345678", date="2026-05-07", signed=True, dependent=None)


def consent_fields(p: dict) -> dict:
    return {"applicant_name": p["name"], "applicant_rrn": p["rrn"], "signed_date": p["date"],
            "is_dependent": p.get("dependent") is not None}


# ---------------------------------------------------------------- 시나리오

P, F, W, U, S = "PASS", "FAIL", "WARN", "UNKNOWN", "SKIP"
BUILDERS = {
    "rent_transfer": (rent_transfer, transfer_fields),
    "lease_contract": (lease, lease_fields),
    "family_relation": (family, family_fields),
    "admin_consent": (consent, consent_fields),
}

SCENARIOS: list[dict] = [
    # 이체확인증
    dict(name="rt_ok", doc_type="rent_transfer", photo=True, p={**TRANSFER_BASE, "transfers": OK_TRANSFERS},
         checks={"rt_period": P, "rt_months": P, "rt_issued_after_period": P, "rt_required_fields": P,
                 "rt_recipient_unmasked": P, "rt_alt_doc_signed": [P, S]},
         photo_checks={"rt_months": W, "rt_issued_after_period": [P, W]}),  # 사진은 1쪽(2월 이체)만
    dict(name="rt_missing_march", doc_type="rent_transfer",
         p={**TRANSFER_BASE, "transfers": [tr("2026-02-25"), tr("2026-04-25")]},
         checks={"rt_period": P, "rt_months": W, "rt_issued_after_period": P, "rt_required_fields": P}),
    dict(name="rt_old_period", doc_type="rent_transfer",
         p={**TRANSFER_BASE, "issue_date": "2026-02-03", "transfers": [tr("2025-12-25"), tr("2026-01-25")]},
         checks={"rt_period": F, "rt_months": W, "rt_issued_after_period": W, "rt_required_fields": P}),
    dict(name="rt_issued_early", doc_type="rent_transfer",
         p={**TRANSFER_BASE, "issue_date": "2026-03-30", "transfers": [tr("2026-02-25"), tr("2026-03-25")]},
         checks={"rt_period": P, "rt_months": W, "rt_issued_after_period": W, "rt_required_fields": P}),
    dict(name="rt_recipient_masked", doc_type="rent_transfer", user_mask=["recipient_name_", "recipient_account_"],
         unknown=["transfers[].recipient_name", "transfers[].recipient_account"],
         p={**TRANSFER_BASE, "transfers": OK_TRANSFERS},
         checks={"rt_recipient_unmasked": F, "rt_required_fields": [U, F], "rt_period": P, "rt_months": P},
         note="사용자가 받는 분 이름·계좌를 직접 가림 → 공고상 가리면 안 되는 값"),
    dict(name="rt_other_recipient", doc_type="rent_transfer",
         p={**TRANSFER_BASE, "transfers": [tr(d, recipient="박서윤", bank="우리은행", account="1002-555-123456")
                                           for d in ["2026-02-25", "2026-03-25", "2026-04-25"]]},
         checks={"rt_period": P, "rt_months": P, "rt_required_fields": P, "rt_recipient_unmasked": P}),
    dict(name="rt_amount_low", doc_type="rent_transfer",
         p={**TRANSFER_BASE, "transfers": [tr(d, amount=500_000) for d in ["2026-02-25", "2026-03-25", "2026-04-25"]]},
         checks={"rt_period": P, "rt_months": P}),
    dict(name="rt_amount_with_fee", doc_type="rent_transfer",
         p={**TRANSFER_BASE, "transfers": [tr(d, amount=620_000) for d in ["2026-02-25", "2026-03-25", "2026-04-25"]]},
         checks={"rt_period": P, "rt_months": P}, note="관리비 7만원 포함 이체 (FAQ Q45)"),
    dict(name="rt_apr_may", doc_type="rent_transfer",
         p={**TRANSFER_BASE, "issue_date": "2026-05-12", "transfers": [tr("2026-04-10"), tr("2026-05-10")]},
         checks={"rt_period": P, "rt_months": W}, note="3월 계약 → 4·5월 이체 (FAQ Q44). 묶음 대조에서 PASS로 바뀌어야 함"),
    dict(name="rt_history_capture", doc_type="rent_transfer", doc_type_ok=False,
         p={**TRANSFER_BASE, "kind": "history", "transfers": OK_TRANSFERS}, checks={},
         note="통장 거래내역 화면 → 서류 종류 FAIL, 이후 체크 생략"),
    # 계약서
    dict(name="lc_ok", doc_type="lease_contract", photo=True, p=dict(LEASE_BASE),
         checks={"lc_parties": P, "lc_terms": P, "lc_fixed_date": P, "lc_signatures": P, "lc_full_copy": P,
                 "lc_period": P, "lc_payee_in_terms": [P, S]}),
    dict(name="lc_broker_only", doc_type="lease_contract", p={**LEASE_BASE, "fixed_date": False},
         checks={"lc_fixed_date": P, "lc_parties": P, "lc_signatures": P}),
    dict(name="lc_no_stamp", doc_type="lease_contract", photo=True,
         p={**LEASE_BASE, "fixed_date": False, "broker_seal": False},
         checks={"lc_fixed_date": F, "lc_parties": P, "lc_terms": P, "lc_signatures": P}),
    dict(name="lc_expired", doc_type="lease_contract",
         p={**LEASE_BASE, "start": "2024-03-01", "end": "2026-02-28", "signed": "2024-02-20"},
         checks={"lc_period": W, "lc_fixed_date": P, "lc_signatures": P}),
    dict(name="lc_gosiwon", doc_type="lease_contract",
         p={**LEASE_BASE, "kind": "입실확인서", "lessors": ["최고운"], "deposit": 0, "rent": 450_000,
            "start": "2026-03-01", "end": "", "end_field": None, "address": "마포구 망원로 77, 3층 305호"},
         checks={"lc_fixed_date": S, "lc_period": P, "lc_signatures": P},
         note="고시원 입실확인서: 확정일자 해당 없음, 계약기간 없음(자동연장)"),
    dict(name="lc_missing_page", doc_type="lease_contract", p={**LEASE_BASE, "pages": 2, "drop_page2": True},
         fields_override={"lessor_birth": None, "lessee_birth": None},
         checks={"lc_full_copy": W, "lc_parties": [F, U], "lc_signatures": [F, U]},
         note="2쪽 중 1쪽만 (당사자·서명 쪽 누락)"),
    dict(name="lc_payee", doc_type="lease_contract", unknown=["payee"],
         p={**LEASE_BASE, "payee": {"name": "박서윤", "account": "1002-555-123456"},
            "terms": ["1. 임차료는 매월 25일 임대인의 자녀 박서윤(우리은행 1002-555-123456)에게 입금한다.",
                      "2. 위 특약은 임대인 박준호가 확인함. (인)"]},
         checks={"lc_payee_in_terms": [P, W, U], "lc_fixed_date": P, "lc_signatures": P},
         note="정책 결정 대기: 지금 정책은 특약의 제3자 이름·계좌를 가림 → PASS가 안 나올 수 있음"),
    dict(name="lc_co_lessor", doc_type="lease_contract",
         p={**LEASE_BASE, "co_lessors": [("김미라", "780214-2345678", "서초구 반포대로 45, 3층")]},
         checks={"lc_parties": P, "lc_fixed_date": P, "lc_signatures": P}),
    dict(name="lc_march_start", doc_type="lease_contract",
         p={**LEASE_BASE, "start": "2026-03-10", "end": "2028-03-09", "signed": "2026-03-05"},
         checks={"lc_period": P, "lc_fixed_date": P, "lc_signatures": P}),
    dict(name="lc_parent_lessor", doc_type="lease_contract",
         p={**LEASE_BASE, "lessors": ["이정훈"], "lessor_rrn": "680512-1234567"},
         checks={"lc_parties": P, "lc_signatures": P}, note="임대인 = 가족관계증명서의 부 → 묶음 대조 FAIL"),
    # 가족관계증명서
    dict(name="fr_ok", doc_type="family_relation", photo=True, p=dict(FAMILY_BASE),
         checks={"fr_detail": P, "fr_issue_date": P, "fr_seal": P}),
    dict(name="fr_general", doc_type="family_relation", p={**FAMILY_BASE, "cert_type": "일반"},
         checks={"fr_detail": F, "fr_issue_date": P, "fr_seal": P}),
    dict(name="fr_old", doc_type="family_relation", p={**FAMILY_BASE, "issue_date": "2026-04-15"},
         checks={"fr_issue_date": F, "fr_detail": P, "fr_seal": P}),
    dict(name="fr_no_seal", doc_type="family_relation", p={**FAMILY_BASE, "seal": None},
         checks={"fr_seal": W}),
    dict(name="fr_seal_omitted", doc_type="family_relation", p={**FAMILY_BASE, "seal": "omitted"},
         checks={"fr_seal": P}),
    # 사전동의서
    dict(name="ac_ok", doc_type="admin_consent", photo=True, p=dict(CONSENT_BASE),
         checks={"ac_rrn_full": P, "ac_signature": P, "ac_dependent_signature": [P, S]}),
    dict(name="ac_no_sign", doc_type="admin_consent", p={**CONSENT_BASE, "signed": False},
         checks={"ac_signature": F, "ac_rrn_full": P, "ac_dependent_signature": [P, S]}),
    dict(name="ac_dependent_no_sign", doc_type="admin_consent",
         p={**CONSENT_BASE, "dependent": {"name": "이정훈", "rrn": "680512-1234567", "signed": False}},
         checks={"ac_dependent_signature": W, "ac_signature": P}),
    dict(name="ac_rrn_masked", doc_type="admin_consent", user_mask=["rrn_back"], unknown=["applicant_rrn"],
         p=dict(CONSENT_BASE),
         checks={"ac_rrn_full": F, "ac_signature": P, "ac_dependent_signature": [P, S]}, note="사용자가 주민번호 뒷자리를 가림 → 공고상 전체 기재 필요"),
    # V4: 시각 체크 표본 보강 (서명·도장·직인이 없는 경우를 사진으로도)
    dict(name="lc_unsigned", doc_type="lease_contract", photo=True, p={**LEASE_BASE, "seals": False},
         checks={"lc_signatures": F, "lc_fixed_date": P, "lc_parties": P}),
    dict(name="lc_lessor_unsigned", doc_type="lease_contract", p={**LEASE_BASE, "seals": "lessee_only"},
         checks={"lc_signatures": F, "lc_fixed_date": P}, note="임차인만 날인, 임대인 날인 빠짐"),
    dict(name="ac_no_sign_photo", doc_type="admin_consent", photo=True, p={**CONSENT_BASE, "signed": False},
         checks={"ac_signature": F, "ac_dependent_signature": [P, S]}),
    dict(name="ac_dependent_signed", doc_type="admin_consent",
         p={**CONSENT_BASE, "dependent": {"name": "이정훈", "rrn": "680512-1234567", "signed": True}},
         checks={"ac_dependent_signature": P, "ac_signature": P}),
    dict(name="fr_no_seal_photo", doc_type="family_relation", photo=True, p={**FAMILY_BASE, "seal": None},
         checks={"fr_seal": W, "fr_detail": P}),
]

BUNDLES = [
    dict(name="b_ok", docs=["lc_ok", "rt_ok", "fr_ok", "ac_ok"],
         checks={"x_required_docs": P, "x_recipient_is_lessor": P, "x_amount_eq_rent": P,
                 "x_months_since_contract": P, "x_lessor_not_family": P}),
    dict(name="b_recipient_mismatch", docs=["lc_ok", "rt_other_recipient", "fr_ok", "ac_ok"],
         checks={"x_recipient_is_lessor": W}),
    dict(name="b_payee_in_terms", docs=["lc_payee", "rt_other_recipient", "fr_ok", "ac_ok"],
         checks={"x_recipient_is_lessor": [P, W, U]},
         note="정책 결정 대기: 지금 정책은 특약의 받는 사람을 가려서 UNKNOWN. 특약을 남기기로 하면 PASS만 허용"),
    dict(name="b_co_lessor", docs=["lc_co_lessor", "rt_other_recipient", "fr_ok", "ac_ok"],
         checks={"x_recipient_is_lessor": W}, note="수취인 박서윤 ≠ 공동임대인 김미라 → WARN"),
    dict(name="b_amount_low", docs=["lc_ok", "rt_amount_low", "fr_ok", "ac_ok"], checks={"x_amount_eq_rent": W}),
    dict(name="b_amount_with_fee", docs=["lc_ok", "rt_amount_with_fee", "fr_ok", "ac_ok"], checks={"x_amount_eq_rent": P}),
    dict(name="b_late_contract", docs=["lc_march_start", "rt_apr_may", "fr_ok", "ac_ok"],
         checks={"x_months_since_contract": P}, note="rt_months WARN이 PASS로 바뀌어야 함"),
    dict(name="b_lessor_parent", docs=["lc_parent_lessor", "rt_ok", "fr_ok", "ac_ok"],
         checks={"x_lessor_not_family": F}),
    dict(name="b_missing_consent", docs=["lc_ok", "rt_ok", "fr_ok"], checks={"x_required_docs": F}),
]


def photo_of(pdf: Path, dst: Path, seed: int) -> None:
    with pymupdf.open(pdf) as d:
        pix = d[0].get_pixmap(dpi=200)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()
    m, size = hard.rotation(img.shape[1], img.shape[0], 2.0)
    img = hard.noise(hard.shadow(hard.warp(img, m, size), seed), 6, seed)
    Image.fromarray(img).save(dst)


def write_expected(sc: dict, masked_count: int) -> dict:
    """정답 = 마스킹본에서 보이는 내용. 가려졌거나 쪽이 빠져 안 보이는 값은 fields_override로 바꾸고,
    가려서 '읽을 수 없는' 필드는 unknown(규칙 엔진의 모름)으로 표시한다."""
    folder = OUT / sc["name"]
    fields = {**BUILDERS[sc["doc_type"]][1](sc["p"]), **sc.get("fields_override", {})}
    expected = {
        "scenario": sc["name"], "doc_type": sc["doc_type"], "doc_type_ok": sc.get("doc_type_ok", True),
        "inputs": ["masked.pdf"] + (["photo_masked.png"] if sc.get("photo") else []),
        "fields": fields,
        # 사진은 1쪽만 찍는다 → 여러 쪽 이체확인증의 사진 정답은 1쪽(첫 이체)만
        "photo_fields": ({**fields, "transfers": fields["transfers"][:1]}
                         if sc.get("photo") and sc["doc_type"] == "rent_transfer" else None),
        "unknown": sc.get("unknown", []),
        "masked": sc.get("masked", sc.get("unknown", [])),  # 지금 시나리오의 '모름'은 모두 가림 때문
        "checks": {k: (v if isinstance(v, list) else [v]) for k, v in sc["checks"].items()},
        # 사진 입력에서 정답이 달라지는 체크 (사진은 1쪽만 찍는다)
        "photo_checks": {k: (v if isinstance(v, list) else [v]) for k, v in sc.get("photo_checks", {}).items()},
        "note": sc.get("note", ""),
        "masked_count": masked_count,
    }
    (folder / "expected.json").write_text(json.dumps(expected, ensure_ascii=False, indent=2), encoding="utf-8")
    return expected


def build(sc: dict, seed: int) -> None:
    folder = OUT / sc["name"]
    folder.mkdir(parents=True, exist_ok=True)
    make, fields = BUILDERS[sc["doc_type"]]
    doc, tags = make(sc["p"])
    doc.save(folder / "original.pdf")
    doc.close()

    work = folder / "_work"
    res = mask_document(folder / "original.pdf", sc["doc_type"], work)
    masked = folder / "masked.pdf"
    if sc.get("user_mask"):  # 사용자가 확인 화면에서 더 가린 경우
        boxes = [b for k, b in tags.items() if any(k.startswith(prefix) for prefix in sc["user_mask"])]
        pages: dict[int, list] = {}
        with pymupdf.open(folder / "original.pdf") as d:
            for k, b in tags.items():
                if any(k.startswith(prefix) for prefix in sc["user_mask"]):
                    page = int(k.rsplit("_", 1)[1]) + 1 if k[-1].isdigit() else 1
                    pages.setdefault(page, []).append((b, MaskLabel("user")))  # 사용자 박스는 항목을 모른다
        render(res.masked_path, masked, pages)
        assert boxes, sc["name"]
    else:
        shutil.copy(res.masked_path, masked)

    if sc.get("photo"):
        photo_of(folder / "original.pdf", work / "photo.png", seed)
        ph = mask_document(work / "photo.png", sc["doc_type"], work / "photo")
        shutil.copy(ph.masked_path, folder / "photo_masked.png")
    shutil.rmtree(work)

    expected = write_expected(sc, sum(d.action == "mask" for d in res.detections))
    print(f"{sc['name']:22s} {sc['doc_type']:16s} 가림 {expected['masked_count']:2d}  체크 {len(sc['checks'])}"
          + ("  +사진" if sc.get("photo") else "") + ("  +사용자 가림" if sc.get("user_mask") else ""))


def main() -> None:
    """인자: 시나리오 이름들(없으면 전부). --expected-only: 서류·마스킹은 그대로 두고 정답 파일만 다시 쓴다."""
    expected_only = "--expected-only" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    OUT.mkdir(parents=True, exist_ok=True)
    for i, sc in enumerate(SCENARIOS):
        if names and sc["name"] not in names:
            continue
        if expected_only:
            old = json.loads((OUT / sc["name"] / "expected.json").read_text(encoding="utf-8"))
            write_expected(sc, old["masked_count"])
        else:
            build(sc, i)
    bundles = [{**b, "checks": {k: (v if isinstance(v, list) else [v]) for k, v in b["checks"].items()}} for b in BUNDLES]
    (OUT / "bundles.json").write_text(json.dumps(bundles, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"묶음 {len(bundles)}개 → bundles.json")


if __name__ == "__main__":
    main()
