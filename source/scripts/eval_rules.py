"""V2 규칙 엔진 확인: 정답 필드(expected.json)를 그대로 넣었을 때 규칙 체크가 기대 상태와 맞는지.

LLM 없이 규칙·명세·정답이 서로 맞는지만 본다. 여기서 틀리면 LLM 탓이 아니라 명세나 규칙 엔진 문제다.
실행: uv run python scripts/eval_rules.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.verify import specs  # noqa: E402
from app.verify.checks import evaluate_rules  # noqa: E402
from app.verify.cross_check import apply_overrides, cross_check  # noqa: E402
from app.verify.rules import Scope  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "verify"


def load_expected() -> dict[str, dict]:
    return {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(FIXTURES.glob("*/expected.json"))}


def run_doc(exp: dict) -> dict:
    spec = specs.load(exp["doc_type"])
    return evaluate_rules(spec, Scope(fields=exp["fields"], unknown=set(exp["unknown"]), masked=set(exp["masked"])))


def main() -> None:
    expected = load_expected()
    ok = bad = 0
    print("== 서류별 규칙 체크 (AI 체크는 V4에서)")
    for name, exp in expected.items():
        if not exp["doc_type_ok"]:
            continue
        results = run_doc(exp)
        for cid, allowed in exp["checks"].items():
            r = results[cid]
            if r.status is None:  # AI 체크
                continue
            good = r.status in allowed
            ok += good
            bad += not good
            if not good:
                print(f"  X {name:22s} {cid:24s} 결과 {r.status:7s} 기대 {allowed}")

    print("\n== 서류 간 대조")
    bundles = json.loads((FIXTURES / "bundles.json").read_text(encoding="utf-8"))
    for b in bundles:
        members = [expected[n] for n in b["docs"]]
        docs = {m["doc_type"]: m["fields"] for m in members}
        unknown = {f"{m['doc_type']}.{u}" for m in members for u in m["unknown"]}
        masked = {f"{m['doc_type']}.{u}" for m in members for u in m["masked"]}
        cross = cross_check(docs, unknown, masked)
        per_doc = {m["doc_type"]: run_doc(m) for m in members}
        apply_overrides(per_doc, cross)
        for cid, allowed in b["checks"].items():
            r = cross.get(cid)
            status = r.status if r else "없음"
            good = status in allowed
            ok += good
            bad += not good
            mark = "O" if good else "X"
            print(f"  {mark} {b['name']:22s} {cid:26s} 결과 {status:7s} 기대 {allowed}")
        if b["name"] == "b_late_contract":  # 대조 후 rt_months WARN → PASS 확인
            status = per_doc["rent_transfer"]["rt_months"].status
            good = status == "PASS"
            ok += good
            bad += not good
            print(f"  {'O' if good else 'X'} {b['name']:22s} {'rt_months (대조 후)':26s} 결과 {status:7s} 기대 ['PASS']")
    print(f"\n일치 {ok} / 불일치 {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
