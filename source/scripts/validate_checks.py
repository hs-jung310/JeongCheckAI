"""2단계 P2 보조: 체크 명세의 형식과 근거를 확인한다 (사람 검수 전에 기계적으로 걸러낼 것).

  - 규칙 연산자가 허용 목록 안에 있는가 (명세서 4.2)
  - 모든 체크에 근거(source)가 있고, clause_id가 ChromaDB에 있으며, quote가 그 조항 원문에 실제로 있는가
  - fix_hint·on_fail·basis 등 필수 키
  - requirements.json(공고 → 체크 대조표): 요건 인용문이 원문에 있는가, 연결한 체크 ID가 있는가,
    어느 요건에도 연결되지 않은 체크는 없는가

실행: uv run python scripts/validate_checks.py [checks/drafts]
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.store import get_clause  # noqa: E402

OPS = {
    "present", "absent", "equals", "in", "matches", "date_gte", "date_lte", "date_between",
    "money_eq", "money_gte", "money_lte", "one_per_month", "all_items", "any_items", "all_of", "any_of",
    "name_eq", "name_in", "not_in_names", "docs_present",
}
REQUIRED = {"id", "label", "channel", "on_fail", "fix_hint", "source", "basis"}
REQUIREMENTS = "requirements.json"


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text)


def walk_ops(rule: dict) -> list[str]:
    ops = [rule.get("op")]
    for sub in rule.get("rules", []):
        ops += walk_ops(sub)
    if "rule" in rule:
        ops += walk_ops(rule["rule"])
    return ops


def check_source(src: dict) -> str | None:
    clause = get_clause(src["clause_id"])
    if clause is None:
        return f"없는 조항 {src['clause_id']}"
    if norm(src["quote"]) not in norm(clause["text"]):
        return f"인용문이 {src['clause_id']} 원문에 없음: '{src['quote']}'"
    return None


def report(name: str, summary: str, problems: list[str]) -> int:
    print(f"{'OK ' if not problems else 'BAD'} {name}: {summary}")
    for p in problems:
        print(f"    - {p}")
    return len(problems)


def check_spec(spec: dict) -> list[str]:
    problems = []
    ids = [c["id"] for c in spec["checks"]]
    if len(ids) != len(set(ids)):
        problems.append("체크 ID 중복")
    for c in spec["checks"]:
        if missing := REQUIRED - c.keys():
            problems.append(f"{c['id']}: 필수 키 없음 {missing}")
        if "applies_when" in c and (bad := [op for op in walk_ops(c["applies_when"]) if op not in OPS]):
            problems.append(f"{c['id']}: applies_when에 허용되지 않은 연산자 {bad}")
        if c["channel"] == "rule":
            bad = [op for op in walk_ops(c["rule"]) if op not in OPS]
            if bad:
                problems.append(f"{c['id']}: 허용되지 않은 연산자 {bad}")
        elif c["channel"] == "ai" and not c.get("question"):
            problems.append(f"{c['id']}: ai 체크에 question 없음")
        if c.get("basis") not in ("explicit", "derived"):
            problems.append(f"{c['id']}: basis는 explicit(공고에 적힘)|derived(공고에서 유도)")
        if c["on_fail"] not in ("FAIL", "WARN"):
            problems.append(f"{c['id']}: on_fail은 FAIL|WARN")
        for src in [c["source"]] + c.get("also", []):
            if err := check_source(src):
                problems.append(f"{c['id']}: {err}")
    return problems


def check_requirements(data: dict, check_ids: set[str]) -> list[str]:
    problems, linked = [], set()
    for r in data["requirements"]:
        if err := check_source(r):
            problems.append(f"{r['id']}: {err}")
        covered, out = r.get("covered_by"), r.get("out_of_scope")
        if bool(covered) == bool(out):
            problems.append(f"{r['id']}: covered_by와 out_of_scope 중 하나만 있어야 함")
        for cid in covered or []:
            if cid.endswith(".doc_type"):  # 검증 2단계(서류 종류 확인)로 처리
                continue
            if cid not in check_ids:
                problems.append(f"{r['id']}: 없는 체크 {cid}")
            linked.add(cid)
    for cid in sorted(check_ids - linked):
        problems.append(f"어느 요건에도 연결되지 않은 체크: {cid}")
    return problems


def main() -> None:
    folder = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "checks/drafts")
    errors = 0
    check_ids: set[str] = set()
    for path in sorted(folder.glob("*.json")):
        if path.name == REQUIREMENTS:
            continue
        spec = json.loads(path.read_text(encoding="utf-8"))
        check_ids |= {c["id"] for c in spec["checks"]}
        errors += report(path.name, f"체크 {len(spec['checks'])}개", check_spec(spec))

    req_path = folder / REQUIREMENTS
    if req_path.exists():
        data = json.loads(req_path.read_text(encoding="utf-8"))
        reqs = data["requirements"]
        covered = sum(1 for r in reqs if r.get("covered_by"))
        summary = f"요건 {len(reqs)}개 (체크로 확인 {covered} · 범위 밖 {len(reqs) - covered})"
        errors += report(REQUIREMENTS, summary, check_requirements(data, check_ids))

    print(f"\n체크 {len(check_ids)}개, 문제 {errors}건")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
