"""규칙 엔진: 체크 명세의 rule을 3값 논리(True / False / None=모름)로 계산한다.

- True → PASS, False → 체크의 on_fail(FAIL/WARN), None → UNKNOWN
- None(모름)은 값을 읽지 못한 경우(흐림·잘림·가림)다. 서류에 값이 아예 없는 경우(absent)는 False로 계산한다.
  그래서 Scope.unknown에 "읽지 못한 필드 경로"를 따로 넘긴다.
- 연산자 목록은 scripts/validate_checks.py의 OPS와 같아야 한다 (tests/verify/test_rules.py가 확인).

필드 경로: "issue_date", "transfers[].date"(목록의 각 항목), "lease_contract.lessor_name"(묶음에서 다른 서류),
"family_relation.members[relation in 부,모,배우자].name"(목록 필터).
"""

import re
from dataclasses import dataclass, field
from typing import Any

from app.verify.normalize import name_key, to_date, to_money, to_month

DOC_TYPES = ("lease_contract", "rent_transfer", "family_relation", "admin_consent")
Tri = bool | None


@dataclass
class Scope:
    """규칙을 계산할 때 보는 값들."""

    fields: dict[str, Any]  # 이 서류의 필드 (묶음 대조에서는 비어 있어도 됨)
    docs: dict[str, dict[str, Any]] = field(default_factory=dict)  # 묶음: 서류 종류 → 필드
    unknown: set[str] = field(default_factory=set)  # 읽지 못한 필드 경로 ("transfers[].recipient_name", "lease_contract.payee")
    masked: set[str] = field(default_factory=set)  # unknown 중 '가려서' 못 읽은 것 (흐림·잘림과 구분)
    item: dict[str, Any] | None = None  # all_items/any_items 안에서 지금 보는 항목
    item_prefix: str = ""  # 항목의 경로 앞부분 ("transfers[]")

    def with_item(self, item: dict, prefix: str) -> "Scope":
        return Scope(self.fields, self.docs, self.unknown, self.masked, item, prefix)


# ---------------------------------------------------------------- 경로 해석

_FILTER_RE = re.compile(r"^(?P<key>\w+)\[(?P<fkey>\w+) in (?P<vals>[^\]]+)\]$")


def _get(obj, key: str):
    if isinstance(obj, dict):
        return obj.get(key)
    return None


def resolve(path: str, scope: Scope) -> tuple[Any, bool]:
    """(값, 모름 여부). 값이 목록 경로면 목록을 돌려준다."""
    parts = path.split(".")
    if parts[0] in DOC_TYPES:
        root, rest, full = scope.docs.get(parts[0]), parts[1:], path
    elif scope.item is not None and (parts[0] in scope.item or f"{scope.item_prefix}.{path}" in scope.unknown):
        root, rest, full = scope.item, parts, f"{scope.item_prefix}.{path}"
    else:
        root, rest, full = scope.fields, parts, path
    if _is_unknown(full, scope.unknown):
        return None, True
    values = [root]
    for part in rest:
        nxt = []
        if m := _FILTER_RE.match(part):
            allowed = {v.strip() for v in m.group("vals").split(",")}
            for v in values:
                for it in _get(v, m.group("key")) or []:
                    if str(_get(it, m.group("fkey"))) in allowed:
                        nxt.append(it)
            values = [nxt]
            continue
        if part.endswith("[]"):
            for v in values:
                nxt.extend(_get(v, part[:-2]) or [])
            values = [nxt]
            continue
        for v in values:
            if isinstance(v, list):
                nxt.append([_get(i, part) for i in v])
            else:
                nxt.append(_get(v, part))
        values = nxt
    return values[0] if values else None, False


def referenced_fields(rule: dict) -> set[str]:
    """규칙이 읽는 필드 경로들 (masked_is_fail 판단용)."""
    out = {rule[k] for k in ("field", "other", "others", "months_from") if k in rule}
    for sub in rule.get("rules", []):
        out |= referenced_fields(sub)
    if "rule" in rule:
        prefix = rule["field"] if rule["field"].endswith("[]") else rule["field"] + "[]"
        out |= {f"{prefix}.{f}" if f.split(".")[0] not in DOC_TYPES else f for f in referenced_fields(rule["rule"])}
    return out


def _is_unknown(path: str, unknown: set[str]) -> bool:
    # "lease_contract.payee"가 모름이면 "lease_contract.payee.name"도 모름
    return any(path == u or path.startswith(u + ".") for u in unknown)


def _blank(v) -> bool:
    return v is None or v == "" or v == [] or v == {}


# ---------------------------------------------------------------- 3값 논리


def _and(results: list[Tri]) -> Tri:
    if any(r is False for r in results):
        return False
    return None if any(r is None for r in results) else True


def _or(results: list[Tri]) -> Tri:
    if any(r is True for r in results):
        return True
    return None if any(r is None for r in results) else False


def _compare(path: str, scope: Scope, conv, test) -> Tri:
    value, unk = resolve(path, scope)
    if unk:
        return None
    v = conv(value)
    if v is None:
        return False if _blank(value) else None  # 값이 없으면 거짓, 있는데 해석이 안 되면 모름
    return test(v)


def _other(rule: dict, scope: Scope, conv):
    """비교 대상: 고정값(value) 또는 다른 필드(other). (값, 모름 여부)"""
    if "value" in rule:
        return conv(rule["value"]), False
    value, unk = resolve(rule["other"], scope)
    return (None, True) if unk else (conv(value), False)


def evaluate(rule: dict, scope: Scope) -> Tri:
    op = rule["op"]
    f = rule.get("field")

    if op == "present":
        value, unk = resolve(f, scope)
        return None if unk else not _blank(value)
    if op == "absent":
        value, unk = resolve(f, scope)
        return None if unk else _blank(value)
    if op == "equals":
        value, unk = resolve(f, scope)
        return None if unk else (None if _blank(value) else str(value).strip() == str(rule["value"]))
    if op == "in":
        value, unk = resolve(f, scope)
        return None if unk else (None if _blank(value) else str(value).strip() in rule["values"])
    if op == "matches":
        value, unk = resolve(f, scope)
        return None if unk else (False if _blank(value) else bool(re.search(rule["pattern"], str(value).strip())))

    if op in ("date_gte", "date_lte"):
        other, unk = _other(rule, scope, to_date)
        if unk or other is None:
            return None
        cmp = (lambda d: d >= other) if op == "date_gte" else (lambda d: d <= other)
        return _compare(f, scope, to_date, cmp)
    if op == "date_between":
        lo, hi = to_date(rule["from"]), to_date(rule["to"])
        return _compare(f, scope, to_date, lambda d: lo <= d <= hi)

    if op in ("money_eq", "money_gte", "money_lte"):
        other, unk = _other(rule, scope, to_money)
        if unk or other is None:
            return None
        cmp = {"money_eq": lambda m: m == other, "money_gte": lambda m: m >= other,
               "money_lte": lambda m: m <= other}[op]
        return _compare(f, scope, to_money, cmp)

    if op == "one_per_month":
        dates, unk = resolve(f, scope)
        if unk:
            return None
        have = {to_month(d) for d in (dates or [])} - {None}
        months = rule.get("months") or _month_range(rule, scope)
        if months is None:
            return None
        return all(m in have for m in months)

    if op in ("all_items", "any_items"):
        items, unk = resolve(f, scope)
        if unk:
            return None
        if not items:
            return False  # 확인할 항목이 하나도 없음
        prefix = f if f.endswith("[]") else f + "[]"  # 항목 안 필드의 '모름' 경로: "transfers[].recipient_name"
        results = [evaluate(rule["rule"], scope.with_item(it, prefix)) for it in items]
        return _and(results) if op == "all_items" else _or(results)
    if op == "all_of":
        return _and([evaluate(r, scope) for r in rule["rules"]])
    if op == "any_of":
        return _or([evaluate(r, scope) for r in rule["rules"]])

    # 이름 비교는 가명 코드로 (가린 이름 "[가림:이름#40217]"끼리, 가린 이름과 보이는 이름끼리도 비교된다)
    if op == "name_eq":
        a, unk_a = resolve(f, scope)
        b, unk_b = resolve(rule["other"], scope)
        if unk_a or unk_b:
            return None
        if _blank(b):
            return False if not _blank(a) else None
        a, b = name_key(a), name_key(b)
        if a is None or b is None:
            return None  # 코드를 못 읽은 가린 이름
        return a == b
    if op == "name_in":
        a, unk_a = resolve(f, scope)
        others, unk_b = resolve(rule["others"], scope)
        if unk_a or unk_b:
            return None
        a = name_key(a)
        keys = {name_key(o) for o in (others or [])}
        if a is None or None in keys:
            return None
        return a in keys
    if op == "not_in_names":
        a, unk_a = resolve(f, scope)
        others, unk_b = resolve(rule["others"], scope)
        if unk_a or unk_b:
            return None
        a = name_key(a)
        keys = {name_key(o) for o in (others or [])}
        if a is None:
            return None
        if a in keys:
            return False
        return None if None in keys else True

    if op == "docs_present":
        return all(dt in scope.docs for dt in rule["doc_types"])

    raise ValueError(f"알 수 없는 연산자: {op}")


def _month_range(rule: dict, scope: Scope) -> list[str] | None:
    start_value, unk = resolve(rule["months_from"], scope)
    if unk:
        return None
    start = to_month(start_value)
    end = rule["months_to"]
    if start is None:
        return None
    y, m = map(int, start.split("-"))
    m += rule.get("offset_months", 0)  # 계약 다음 달부터 (첫 월세는 보통 다음 달)
    y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
    if "months_min" in rule:
        y, m = max((y, m), tuple(map(int, rule["months_min"].split("-"))))
    ey, em = map(int, end.split("-"))
    months = []
    while (y, m) <= (ey, em):
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return months


OPS = {
    "present", "absent", "equals", "in", "matches", "date_gte", "date_lte", "date_between",
    "money_eq", "money_gte", "money_lte", "one_per_month", "all_items", "any_items", "all_of", "any_of",
    "name_eq", "name_in", "not_in_names", "docs_present",
}
