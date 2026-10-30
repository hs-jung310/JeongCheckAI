"""체크 단위 평가: 적용 조건 → 규칙 → 상태. AI 체크(channel=ai)는 ai_checks.py가 채운다.

상태: PASS · FAIL · WARN · UNKNOWN · SKIP(해당 없음 — 화면에 표시하지 않음)
"""

from dataclasses import dataclass

from app.verify.rules import Scope, _is_unknown, evaluate, referenced_fields

PASS, FAIL, WARN, UNKNOWN, SKIP = "PASS", "FAIL", "WARN", "UNKNOWN", "SKIP"


@dataclass
class CheckResult:
    id: str
    label: str
    channel: str
    status: str | None  # None = 아직 평가 안 함 (AI 체크)
    reason: str = ""
    fix_hint: str = ""
    source: dict | None = None
    evidence: dict | None = None  # AI 체크: {"page", "quote"}
    decided_by: str = "rule"  # rule | applies_when | text (AI 체크를 텍스트·필드로 확정) | llm_crop | llm_page
    citations: list[dict] | None = None  # 공고 원문 (PASS가 아닐 때)


def to_status(result: bool | None, on_fail: str) -> str:
    return PASS if result is True else (on_fail if result is False else UNKNOWN)


def evaluate_check(check: dict, scope: Scope) -> CheckResult:
    res = CheckResult(check["id"], check["label"], check["channel"], None,
                      fix_hint=check["fix_hint"], source=check["source"])
    if "applies_when" in check and evaluate(check["applies_when"], scope) is False:
        res.status, res.reason, res.decided_by = SKIP, "이 서류에는 해당하지 않아요.", "applies_when"
        return res  # 적용 조건을 모르면(None) 적용한다
    if check["channel"] != "rule":
        return res
    result = evaluate(check["rule"], scope)
    res.status = to_status(result, check["on_fail"])
    if res.status == UNKNOWN:
        masked = [f for f in referenced_fields(check["rule"]) if _is_unknown(f, scope.masked)]
        if masked and check.get("masked_is_fail"):
            # 공고가 보여야 한다고 정한 값을 가렸다 → 이대로 내면 탈락 위험
            res.status, res.reason = check["on_fail"], "가리면 안 되는 값을 가렸어요."
        else:
            res.reason = "가려졌거나 흐려서 확인할 수 없는 값이 있어요."
    if res.status != PASS:
        return res
    res.fix_hint = ""
    return res


def evaluate_rules(spec: dict, scope: Scope) -> dict[str, CheckResult]:
    return {c["id"]: evaluate_check(c, scope) for c in spec["checks"]}
