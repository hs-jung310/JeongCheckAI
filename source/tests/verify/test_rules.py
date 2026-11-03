import importlib.util
from datetime import date
from pathlib import Path

import pytest

from app.verify import specs
from app.verify.checks import evaluate_check
from app.verify.normalize import to_date, to_money, to_name
from app.verify.rules import OPS, Scope, evaluate

ROOT = Path(__file__).resolve().parents[2]


def S(fields=None, **kw) -> Scope:
    return Scope(fields=fields or {}, **kw)


# ---------------------------------------------------------------- 정규화 (LLM이 형식을 안 지킨다)

@pytest.mark.parametrize("text", ["2026-02-25", "2026.02.25 10:31:07", "2026년 02월 25일", "2026/2/25", "26.2.25", "20260225"])
def test_date_formats(text):
    assert to_date(text) == date(2026, 2, 25)


@pytest.mark.parametrize("text,won", [("550,000원", 550_000), ("₩10,000,000", 10_000_000), ("금 550000원정", 550_000),
                                      ("55만원", 550_000), ("1억 2천만원", 120_000_000), (480000, 480_000)])
def test_money_formats(text, won):
    assert to_money(text) == won


def test_name_normalize():
    assert to_name("박 준 호 (인)") == "박준호"


# ---------------------------------------------------------------- 경계값

def test_issue_date_on_announcement_day_passes():
    rule = {"op": "date_gte", "field": "issue_date", "value": "2026-04-30"}
    assert evaluate(rule, S({"issue_date": "2026.04.30"})) is True
    assert evaluate(rule, S({"issue_date": "2026.04.29"})) is False


def test_period_includes_deadline_day():
    rule = {"op": "date_between", "field": "d", "from": "2026-02-01", "to": "2026-05-19"}
    assert evaluate(rule, S({"d": "2026-05-19"})) is True
    assert evaluate(rule, S({"d": "2026-05-20"})) is False
    assert evaluate(rule, S({"d": "2026-01-31"})) is False


def test_money_one_won_short():
    rule = {"op": "money_gte", "field": "amount", "value": 550_000}
    assert evaluate(rule, S({"amount": "549,999원"})) is False
    assert evaluate(rule, S({"amount": "550,000원"})) is True


def test_months_offset_and_minimum():
    rule = {"op": "one_per_month", "field": "rent_transfer.transfers[].date", "months_from": "lease_contract.contract_start",
            "offset_months": 1, "months_min": "2026-02", "months_to": "2026-04"}
    tr = lambda *ds: {"transfers": [{"date": d} for d in ds]}
    # 2025년 12월 계약 → 다음 달 1월이지만 2월보다 이를 수 없음 → 2·3·4월
    scope = S(docs={"lease_contract": {"contract_start": "2025-12-20"}, "rent_transfer": tr("2026-02-25", "2026-03-25", "2026-04-25")})
    assert evaluate(rule, scope) is True
    # 3월 계약 → 4월만 필요 (FAQ Q44)
    scope = S(docs={"lease_contract": {"contract_start": "2026-03-10"}, "rent_transfer": tr("2026-04-10", "2026-05-10")})
    assert evaluate(rule, scope) is True
    # 1월 계약인데 3월 누락
    scope = S(docs={"lease_contract": {"contract_start": "2026-01-15"}, "rent_transfer": tr("2026-02-25", "2026-04-25")})
    assert evaluate(rule, scope) is False


# ---------------------------------------------------------------- 3값 논리: 없음(거짓) vs 모름

def test_absent_is_false_but_unreadable_is_unknown():
    rule = {"op": "present", "field": "lessee_birth"}
    assert evaluate(rule, S({"lessee_birth": None})) is False
    assert evaluate(rule, S({"lessee_birth": None}, unknown={"lessee_birth"})) is None


def test_either_name_or_account_with_one_masked():
    # 임대인 성명 또는 계좌 — 계좌가 가려져도 이름이 있으면 통과
    rule = {"op": "all_items", "field": "transfers", "rule": {"op": "any_of", "rules": [
        {"op": "present", "field": "recipient_name"}, {"op": "present", "field": "recipient_account"}]}}
    fields = {"transfers": [{"recipient_name": "박준호", "recipient_account": None}]}
    assert evaluate(rule, S(fields, unknown={"transfers[].recipient_account"})) is True
    fields = {"transfers": [{"recipient_name": None, "recipient_account": None}]}
    assert evaluate(rule, S(fields, unknown={"transfers[].recipient_account", "transfers[].recipient_name"})) is None


def test_empty_list_is_not_vacuous_pass():
    rule = {"op": "all_items", "field": "transfers", "rule": {"op": "present", "field": "date"}}
    assert evaluate(rule, S({"transfers": []})) is False


def test_masked_required_value_fails_but_blurred_is_unknown():
    check = next(c for c in specs.load("admin_consent")["checks"] if c["id"] == "ac_rrn_full")
    fields = {"applicant_rrn": None}
    assert evaluate_check(check, S(fields, unknown={"applicant_rrn"}, masked={"applicant_rrn"})).status == "FAIL"
    assert evaluate_check(check, S(fields, unknown={"applicant_rrn"})).status == "UNKNOWN"


def test_co_lessor_and_family_names():
    assert evaluate({"op": "name_in", "field": "r", "others": "lease_contract.co_lessor_names"},
                    S({"r": "김 미라"}, docs={"lease_contract": {"co_lessor_names": ["김미라"]}})) is True
    rule = {"op": "not_in_names", "field": "lease_contract.lessor_name",
            "others": "family_relation.members[relation in 부,모,배우자].name"}
    docs = {"lease_contract": {"lessor_name": "이정훈"},
            "family_relation": {"members": [{"relation": "부", "name": "이정훈"}, {"relation": "형제", "name": "이민수"}]}}
    assert evaluate(rule, S(docs=docs)) is False
    docs["lease_contract"]["lessor_name"] = "이민수"  # 형제는 제외 대상 아님
    assert evaluate(rule, S(docs=docs)) is True


def test_applies_when_skip_for_gosiwon():
    check = next(c for c in specs.load("lease_contract")["checks"] if c["id"] == "lc_fixed_date")
    assert evaluate_check(check, S({"contract_kind": "입실확인서"})).status == "SKIP"
    assert evaluate_check(check, S({"contract_kind": None})).status is None  # 모르면 적용 (AI 체크라 V4에서 채움)


def test_ops_match_validator():
    spec = importlib.util.spec_from_file_location("validate_checks", ROOT / "scripts" / "validate_checks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OPS == OPS


# ---------------------------------------------------------------- 가린 이름 (가명 코드로 대조)


def test_masked_names_compare_by_pseudonym_code():
    from app.common.mask_label import label_for

    lessor = label_for("name", text="박준호").token  # "[가림:이름#…]"
    rule = {"op": "name_eq", "field": "r", "other": "lease_contract.lessor_name"}
    assert evaluate(rule, S({"r": lessor}, docs={"lease_contract": {"lessor_name": lessor}})) is True
    other = label_for("name", text="정다은").token
    assert evaluate(rule, S({"r": other}, docs={"lease_contract": {"lessor_name": lessor}})) is False
    # 한쪽만 가렸어도 같은 사람이면 같다 (서버 키로 보이는 이름의 코드를 만든다)
    assert evaluate(rule, S({"r": "박 준호"}, docs={"lease_contract": {"lessor_name": lessor}})) is True
    # 코드를 못 읽은 가린 이름은 모름
    assert evaluate(rule, S({"r": "[가림:이름]"}, docs={"lease_contract": {"lessor_name": lessor}})) is None


def test_masked_family_names_and_full_rrn_label():
    from app.common.mask_label import label_for

    father = label_for("name", text="이정훈").token
    rule = {"op": "not_in_names", "field": "lease_contract.lessor_name",
            "others": "family_relation.members[relation in 부,모,배우자].name"}
    docs = {"lease_contract": {"lessor_name": father},
            "family_relation": {"members": [{"relation": "부", "name": father}]}}
    assert evaluate(rule, S(docs=docs)) is False
    docs["lease_contract"]["lessor_name"] = label_for("name", text="박준호").token
    assert evaluate(rule, S(docs=docs)) is True
    # 마스킹이 13자리를 찾아 '[가림:주민번호]'로 가렸으면 전체 기재 PASS, 별표로 일부만 적었으면 FAIL
    check = next(c for c in specs.load("admin_consent")["checks"] if c["id"] == "ac_rrn_full")
    assert evaluate_check(check, S({"applicant_rrn": "[가림:주민번호]"})).status == "PASS"
    assert evaluate_check(check, S({"applicant_rrn": "[가림:주민번호일부]"})).status == "FAIL"
