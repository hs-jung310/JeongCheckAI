"""LLM 응답 → 규칙 엔진 입력 변환 (LLM 없이). Qwen3-VL 8B가 실제로 보인 응답 형태를 넣어 본다."""

from app.verify import specs
from app.verify.document import VerifyDocument, VerifyPage
from app.verify.extract import appears, to_scope_inputs


def doc(text: str, kind: str = "pdf") -> VerifyDocument:
    return VerifyDocument("x", kind, [VerifyPage(1, text, b"")])


LEASE_TEXT = """주택임대차계약서
소재지: 서울특별시 마포구 월드컵로  [가림]  [가림]
보증금: 금 10,000,000원정
계약기간: 2026.01.15 부터 2028.01.14 까지
주민등록번호: 750315  [가림]  성명: 박준호"""


def test_value_wins_over_wrong_status():
    # V3 첫 측정: 값은 맞는데 status를 absent로 붙임 → 값을 쓴다
    spec = specs.load("lease_contract")
    raw = {"lessor_name": {"value": "박준호", "status": "absent"},
           "deposit": {"value": 10000000, "status": "absent"},
           "lessor_birth": {"value": "750315", "status": "masked"}}
    fields, unknown, masked, notes = to_scope_inputs(spec, raw, doc(LEASE_TEXT))
    assert fields["lessor_name"] == "박준호" and fields["deposit"] == 10000000
    assert fields["lessor_birth"] == "750315" and "lessor_birth" not in unknown


def test_invented_value_becomes_unknown():
    spec = specs.load("lease_contract")
    raw = {"monthly_rent": {"value": 600000, "status": "found"}}  # 원문에 없는 금액
    fields, unknown, _, notes = to_scope_inputs(spec, raw, doc(LEASE_TEXT))
    assert fields["monthly_rent"] is None and "monthly_rent" in unknown and notes


def test_null_status_masked_only_if_document_has_masks():
    spec = specs.load("family_relation")
    raw = {"issue_date": {"value": None, "status": "masked"}}
    _, unknown, masked, _ = to_scope_inputs(spec, raw, doc("발급일: [가림]"))
    assert "issue_date" in masked
    _, unknown, masked, _ = to_scope_inputs(spec, raw, doc("발급일:"))  # 가린 칸이 없는 서류
    assert "issue_date" in unknown and "issue_date" not in masked


def test_list_item_masked_subfield():
    spec = specs.load("rent_transfer")
    raw = {"transfers": [{"date": "2026.02.25 10:31:07", "amount": 550000, "recipient_name": None,
                          "recipient_account": None, "sender_name": "이서연", "masked": ["recipient_name", "recipient_account"]}]}
    text = "거래일시 2026.02.25 10:31:07\n보내는 분 이서연\n받는 분 [가림]\n입금계좌 [가림]\n이체금액 550,000원"
    fields, unknown, masked, _ = to_scope_inputs(spec, raw, doc(text))
    assert fields["transfers"][0]["date"] == "2026.02.25 10:31:07"
    assert {"transfers[].recipient_name", "transfers[].recipient_account"} <= masked


def test_appears_handles_formats():
    assert appears("2026-01-15", "date", "계약기간: 2026.01.15 부터")
    assert appears("750315", "date", "주민등록번호: 750315 -")
    assert appears(550000, "money", "차임: 금 550,000원정")
    assert not appears(600000, "money", "차임: 금 550,000원정")
    assert appears("박준호", "string", "성명: 박 준 호 (인)")


def test_status_word_written_as_value():
    # V3 전체 측정: 2쪽이 빠진 계약서에서 값 자리에 "가림", "not_in_document"를 씀
    spec = specs.load("lease_contract")
    raw = {"lessor_name": {"value": "가림", "status": "found"},
           "contract_end": {"value": "not_in_document", "status": "found"}}
    fields, unknown, masked, notes = to_scope_inputs(spec, raw, doc(LEASE_TEXT))
    assert fields["lessor_name"] is None and "lessor_name" in masked
    assert fields["contract_end"] is None and "contract_end" not in unknown  # 없음 → 거짓


def test_position_guard_blocks_value_from_other_row():
    # V3 전체 측정의 환각: 받는 분이 가려졌는데 "받는 분 통장표시  이서연 월세" 줄의 이름을 받는 분으로 답함
    spec = specs.load("rent_transfer")
    text = ("거래일시  2026.02.25 10:31:07\n보내는 분  이서연\n받는 분  [가림]\n입금계좌  [가림]\n"
            "이체금액  550,000원\n받는 분 통장표시  이서연 월세")
    raw = {"transfers": [{"date": "2026.02.25", "amount": 550000, "recipient_name": "이서연",
                          "recipient_account": None, "sender_name": "이서연", "masked": []}]}
    fields, unknown, masked, notes = to_scope_inputs(spec, raw, doc(text))
    t = fields["transfers"][0]
    assert t["recipient_name"] is None and "transfers[].recipient_name" in masked
    assert t["sender_name"] == "이서연"  # 보내는 분 줄에 있으므로 그대로


def test_position_guard_accepts_value_in_its_row():
    spec = specs.load("rent_transfer")
    text = "받는 분  박준호\n입금계좌  123456-01-234567\n받는 분 통장표시  이서연 월세"
    raw = {"transfers": [{"date": None, "amount": None, "recipient_name": "박준호",
                          "recipient_account": "123456-01-234567", "sender_name": None, "masked": []}]}
    fields, _, masked, _ = to_scope_inputs(spec, raw, doc(text))
    assert fields["transfers"][0]["recipient_name"] == "박준호" and not masked


def test_label_with_bullet_and_parenthesis():
    # 사전동의서: "* 신청인 주민등록번호( 990101 - 2345678 )" — 아래 빈 부양자 칸만 라벨 줄로 잡혀 값을 버리던 문제
    spec = specs.load("admin_consent")
    text = "* 신청인 주민등록번호( 990101 -   2345678  )\n부양자  성    명:\n주민등록번호: "
    raw = {"applicant_rrn": {"value": "9901012345678", "status": "found"}}
    fields, unknown, _, _ = to_scope_inputs(spec, raw, doc(text))
    assert fields["applicant_rrn"] == "9901012345678" and "applicant_rrn" not in unknown


def test_labeled_mask_counts_as_value():
    from app.common.mask_label import label_for

    name = label_for("name", text="박준호").token
    text = f"성명: {name}  주민등록번호: [가림:주민번호]\n소재지: 서울특별시 마포구 [가림:주소]\n임차인 [가림]"
    spec = specs.load("lease_contract")
    raw = {"lessor_name": {"value": name, "status": "found"},
           "lessor_birth": {"value": "가림:주민번호", "status": "masked"},  # 표시를 대괄호 없이 옮겨도
           "address": {"value": "서울특별시 마포구 [가림:주소]", "status": "found"},
           "lessee_name": {"value": "[가림]", "status": "masked"},  # 무엇인지 모르는 가림
           "deposit": {"value": "[가림:계좌번호]", "status": "found"}}  # 문서에 없는 표시를 지어냄
    fields, unknown, masked, _ = to_scope_inputs(spec, raw, doc(text))
    assert fields["lessor_name"] == name and fields["lessor_birth"] == "[가림:주민번호]"
    assert fields["address"] == "서울특별시 마포구 [가림:주소]"  # 보이는 시·구는 남는다
    assert fields["lessee_name"] is None and "lessee_name" in masked
    assert "deposit" in unknown
