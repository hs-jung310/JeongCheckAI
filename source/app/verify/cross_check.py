"""서류 간 대조 (검증 5단계). 서류별 검증 결과의 필드를 모아 cross_check 명세를 계산하고,
서류별 결과 중 대조로 다시 판정할 것을 고친다.

- x_months_since_contract가 PASS면 rent_transfer.rt_months의 WARN을 PASS로 (계약 시작이 늦은 경우, FAQ Q44)
"""

from app.verify import specs
from app.verify.checks import PASS, WARN, CheckResult, evaluate_rules
from app.verify.rules import Scope


def cross_check(docs: dict[str, dict], unknown: set[str] | None = None,
                masked: set[str] | None = None) -> dict[str, CheckResult]:
    """docs: 서류 종류 → 추출 필드. unknown: 읽지 못한 필드 경로 ("rent_transfer.transfers[].recipient_name")."""
    spec = specs.load("cross_check")
    scope = Scope(fields={}, docs=docs, unknown=unknown or set(), masked=masked or set())
    results = {}
    for check in spec["checks"]:
        if not all(dt in docs for dt in check.get("needs", [])):
            continue  # 대조할 서류가 아직 없다
        results.update(evaluate_rules({"checks": [check]}, scope))
    return results


def apply_overrides(per_doc: dict[str, dict[str, CheckResult]], cross: dict[str, CheckResult]) -> None:
    """서류별 결과를 대조 결과로 고친다 (제자리 수정)."""
    months = cross.get("x_months_since_contract")
    rt = per_doc.get("rent_transfer", {}).get("rt_months")
    if months and rt and months.status == PASS and rt.status == WARN:
        rt.status, rt.fix_hint = PASS, ""
        rt.reason = "계약 시작 이후 달의 이체 내역이 모두 있어요 (계약서와 대조)."
