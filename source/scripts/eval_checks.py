"""V4 체크 상태 평가: 마스킹본 → verify_document() 전체 → 체크별 상태를 정답(expected.json의 허용 상태)과 비교.

판정
  일치          : 허용 상태 중 하나
  놓친 문제 ⚠   : 정답은 FAIL·WARN(PASS 허용 안 함)인데 PASS — 사용자가 믿고 냈다가 탈락. 목표 0건
  잘못된 FAIL   : 정답에 FAIL이 없는데 FAIL — 불필요한 재발급
  그 밖 불일치  : 예) 정답 FAIL인데 UNKNOWN (안전하지만 덜 유용)

묶음(bundles.json): 서류별 PDF 검증에서 뽑은 필드를 그대로 서류 간 대조에 넣는다 (가린 이름은 가명 코드로 대조).

실행: uv run python scripts/eval_checks.py [시나리오 이름 일부 ...]
원본: data/outputs/verify_v4/{시나리오}__{입력}.json (raw_ai: 확대 이미지별 답)
"""

import gc
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.verify import llm_client, specs  # noqa: E402
from app.verify.cross_check import cross_check  # noqa: E402
from app.verify.pipeline import verify_document  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "verify"
OUT = ROOT / "data" / "outputs" / "verify_v4"


def judge(allowed: list[str], got: str) -> str:
    if got in allowed:
        return "일치"
    if got == "PASS" and "PASS" not in allowed:
        return "놓친 문제"
    if got == "FAIL" and "FAIL" not in allowed:
        return "잘못된 FAIL"
    return "불일치"


def main() -> None:
    filters = sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    by_check: dict[str, Counter] = defaultdict(Counter)
    by_channel: dict[str, Counter] = defaultdict(Counter)
    problems, errors, times = [], [], []
    extracted: dict[str, tuple[str, dict, list, list]] = {}  # 시나리오 → (서류 종류, 필드, 모름, 가림) — PDF 입력만
    print(f"모델: {llm_client.PROVIDER}/{llm_client.MODEL}\n")
    for exp_path in sorted(FIXTURES.glob("*/expected.json")):
        exp = json.loads(exp_path.read_text(encoding="utf-8"))
        if filters and not any(f in exp["scenario"] for f in filters):
            continue
        spec = specs.load(exp["doc_type"])
        channel = {c["id"]: c["channel"] for c in spec["checks"]}
        for inp in exp["inputs"]:
            kind = "사진" if inp.endswith(".png") else "PDF"
            name = f"{exp['scenario']} {kind}"
            try:
                v = verify_document(exp_path.parent / inp, exp["doc_type"])
            except Exception as e:
                errors.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
                print(f"{name:26s} 오류 {type(e).__name__}")
                gc.collect()
                continue
            (OUT / f"{exp['scenario']}__{Path(inp).stem}.json").write_text(
                json.dumps({**v.to_dict(), "raw_ai": v.raw.get("ai_checks")}, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8")
            times.append((kind, v.seconds.get("total", 0), v.seconds.get("ai_checks", 0)))
            if kind == "PDF":
                extracted[exp["scenario"]] = (exp["doc_type"], v.fields, v.unknown, v.masked)
            if not exp["doc_type_ok"]:
                ok = v.doc_type_check["status"] == "FAIL"
                by_channel["서류 종류"]["일치" if ok else "놓친 문제"] += 1
                print(f"{name:26s} 서류 종류 거부 {'일치' if ok else '⚠ 통과시킴'}")
                continue
            got = {c.id: c for c in v.checks}
            expected = {**exp["checks"], **(exp.get("photo_checks") or {} if kind == "사진" else {})}
            marks = []
            for cid, allowed in expected.items():
                c = got.get(cid)
                status = c.status if c else "(없음)"
                verdict = judge(allowed, status)
                ch = channel[cid] if channel[cid] == "rule" else f"ai/{c.decided_by if c else '?'}"
                by_check[cid][verdict] += 1
                by_channel[ch][verdict] += 1
                if verdict != "일치":
                    marks.append(f"{cid} {status} (정답 {'/'.join(allowed)}, {ch})")
                    problems.append((verdict, name, cid, status, allowed, c.reason if c else "",
                                     (c.evidence or {}).get("quote", "") if c else ""))
            n_ok = len(expected) - len(marks)
            print(f"{name:26s} {v.seconds.get('total', 0):5.1f}s  {n_ok}/{len(expected)}  종합 {v.overall}"
                  + "".join(f"\n      ✗ {m}" for m in marks))

    bundles = json.loads((FIXTURES / "bundles.json").read_text(encoding="utf-8"))
    for b in bundles:
        if not all(d in extracted for d in b["docs"]):
            continue
        docs, unknown, masked = {}, set(), set()
        for d in b["docs"]:
            doc_type, fields, unk, msk = extracted[d]
            docs[doc_type] = fields
            unknown |= {f"{doc_type}.{u}" for u in unk}
            masked |= {f"{doc_type}.{m}" for m in msk}
        got = cross_check(docs, unknown, masked)
        marks = []
        for cid, allowed in b["checks"].items():
            status = got[cid].status if cid in got else "(없음)"
            verdict = judge(allowed, status)
            by_check[cid][verdict] += 1
            by_channel["대조"][verdict] += 1
            if verdict != "일치":
                marks.append(f"{cid} {status} (정답 {'/'.join(allowed)})")
                problems.append((verdict, f"묶음 {b['name']}", cid, status, allowed,
                                 got[cid].reason if cid in got else "", ""))
        print(f"{'묶음 ' + b['name']:26s} {len(b['checks']) - len(marks)}/{len(b['checks'])}"
              + "".join(f"\n      ✗ {m}" for m in marks))

    print("\n== 체크별")
    for cid, c in sorted(by_check.items()):
        n = sum(c.values())
        print(f"  {cid:24s} {c['일치']}/{n}" + "".join(f"  {k} {c[k]}" for k in ("놓친 문제", "잘못된 FAIL", "불일치") if c[k]))
    print("\n== 판정 방식별")
    for ch, c in sorted(by_channel.items()):
        n = sum(c.values())
        print(f"  {ch:12s} {c['일치']}/{n} ({c['일치'] / n:.0%})" + "".join(f"  {k} {c[k]}" for k in ("놓친 문제", "잘못된 FAIL", "불일치") if c[k]))
    total = sum(by_channel.values(), Counter())
    n = sum(total.values()) or 1
    print(f"\n  전체 {total['일치']}/{n} ({total['일치'] / n:.0%})  놓친 문제 {total['놓친 문제']}  잘못된 FAIL {total['잘못된 FAIL']}  그 밖 {total['불일치']}")
    for p in sorted(problems):
        print(f"    - [{p[0]}] {p[1]} {p[2]}: {p[3]} (정답 {'/'.join(p[4])}) {p[5]} {p[6]}")
    for e in errors:
        print(f"  오류: {e}")
    for kind in ("PDF", "사진"):
        ts = [t for k, t, _ in times if k == kind]
        if ts:
            ai = [a for k, _, a in times if k == kind]
            print(f"  처리 시간 {kind}: 평균 {sum(ts) / len(ts):.1f}s, 최대 {max(ts):.1f}s (AI 체크 평균 {sum(ai) / len(ai):.1f}s)")


if __name__ == "__main__":
    main()
