"""V3 필드 추출 평가: 마스킹본 → 다시 파싱 → 서류 종류 확인 → 필드 추출(LLM) → 정답(expected.json)과 비교.

필드 판정
  정답      : 정규화 후 같음 / 정답이 '없음'인데 없음 / 정답이 '모름(가림)'인데 모름
  모름      : 정답은 값이 있는데 모름으로 답함 → 안전한 쪽(UNKNOWN으로 이어짐)
  틀림 ⚠    : 다른 값을 답함 → 잘못된 PASS·FAIL로 이어질 수 있어 가장 위험
  놓침      : 값이 있는데 '없음(absent)'으로 답함 → 잘못된 FAIL로 이어짐
  지어냄 ⚠  : 정답이 없음·가림인데 값을 답함

실행: uv run python scripts/eval_verify.py [시나리오 이름 일부 ...]
원본 응답: data/outputs/verify/{시나리오}__{입력}.json
"""

import gc
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.verify import document, extract, llm_client, specs  # noqa: E402
from app.common.mask_label import token_label  # noqa: E402
from app.verify.normalize import name_key, to_date, to_money, to_name  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "verify"
OUT = ROOT / "data" / "outputs" / "verify"


def same(expected, got, t: str, key: str = "") -> bool:
    # 개인정보는 모두 가리고 박스에 항목을 적는다 ("[가림:주민번호]") → 항목이 적힌 가림은 '값 있음'으로 정답.
    # 이름은 가명 코드가 원래 이름의 코드와 같아야 정답 (서류 간 대조가 이 코드로 이뤄진다)
    if t == "list" and any(token_label(x) for x in got or []):
        return sorted(name_key(x) or "" for x in expected or []) == sorted(name_key(x) or "" for x in got or [])
    if (lab := token_label(got)) is not None:
        if lab.category == "user":
            return False
        if lab.category == "name":
            return lab.code is not None and lab.code == name_key(expected)
        return True
    if key == "address" and isinstance(got, str) and "[가림" in got:  # 시·구까지 보이고 나머지는 가림
        e, g = to_name(expected) or "", to_name(got.split("[가림")[0]) or ""
        return not g or e.startswith(g)
    if key == "address":  # 동·호·번지는 마스킹으로 가려진다 → 보이는 앞부분이 맞으면 정답
        e, g = to_name(expected) or "", to_name(got) or ""
        return len(g) >= 6 and e.startswith(g)
    if t == "date":
        return to_date(expected) == to_date(got)
    if t == "money":
        return to_money(expected) == to_money(got)
    if t == "list":
        return sorted(to_name(x) for x in expected or []) == sorted(to_name(x) for x in got or [])
    if t == "object":
        return expected == got
    if t == "boolean":
        return bool(expected) == bool(got)
    return (to_name(expected) or "").replace("-", "") == (to_name(got) or "").replace("-", "")


def judge(expected, got, t: str, exp_unknown: bool, got_unknown: bool, key: str = "") -> str:
    if exp_unknown:
        if got_unknown or got in (None, [], ""):
            return "정답"
        # 가린 값의 보이는 부분만 옮긴 경우 ("990101-") — 규칙이 형식으로 걸러 위험하지 않다
        return "부분" if isinstance(got, str) and isinstance(expected, str) and expected.startswith(got.rstrip("- ")) else "지어냄"
    if expected in (None, [], ""):
        if got in (None, [], ""):
            return "정답"
        return "지어냄"
    if got_unknown:
        return "모름"
    if got in (None, [], ""):
        return "놓침"
    return "정답" if same(expected, got, t, key) else "틀림"


def compare(spec: dict, exp: dict, ex: extract.Extraction, photo: bool = False) -> list[tuple[str, str, object, object]]:
    if photo and exp.get("photo_fields"):
        exp = {**exp, "fields": exp["photo_fields"]}
    rows = []
    for f in spec["fields"]:
        key = f["key"]
        e, g = exp["fields"].get(key), ex.fields.get(key)
        if extract._is_record_list(f):
            e_items, g_items = e or [], g or []
            if len(e_items) != len(g_items):
                rows.append((key, "틀림" if g_items else "놓침", f"{len(e_items)}건", f"{len(g_items)}건"))
            for i, ei in enumerate(e_items):
                gi = g_items[i] if i < len(g_items) else {}
                for sub, sspec in f["items"].items():
                    t = sspec["type"] if isinstance(sspec, dict) else sspec
                    path = f"{key}[].{sub}"
                    v = judge(ei.get(sub), gi.get(sub), t, path in exp["unknown"], path in ex.unknown)
                    rows.append((f"{key}[{i}].{sub}", v, ei.get(sub), gi.get(sub)))
            continue
        v = judge(e, g, f["type"], key in exp["unknown"], key in ex.unknown, key)
        rows.append((key, v, e, g))
    return rows


def main() -> None:
    filters = sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    totals: dict[str, Counter] = defaultdict(Counter)
    doc_type_errors, times, errors = [], [], []
    print(f"모델: {llm_client.PROVIDER}/{llm_client.MODEL}\n")
    for exp_path in sorted(FIXTURES.glob("*/expected.json")):
        exp = json.loads(exp_path.read_text(encoding="utf-8"))
        if filters and not any(f in exp["scenario"] for f in filters):
            continue
        spec = specs.load(exp["doc_type"])
        for inp in exp["inputs"]:
            kind = "사진" if inp.endswith(".png") else "PDF"
            out_file = OUT / f"{exp['scenario']}__{Path(inp).stem}.json"
            t = time.perf_counter()
            try:
                doc = document.read(exp_path.parent / inp)
                ex = extract.run(spec, doc)
            except Exception as e:  # 입력 하나가 실패해도 나머지는 계속 (메모리 부족 등)
                errors.append(f"{exp['scenario']} {kind}: {type(e).__name__}: {str(e)[:120]}")
                print(f"{exp['scenario']:22s} {kind:3s}  오류 {type(e).__name__}")
                gc.collect()
                continue
            total = time.perf_counter() - t
            times.append((exp["doc_type"], kind, total, ex.seconds))
            out_file.write_text(json.dumps(
                {"raw": ex.raw, "fields": ex.fields, "unknown": sorted(ex.unknown), "masked": sorted(ex.masked),
                 "guard": ex.guard_notes}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

            head = f"{exp['scenario']:22s} {kind:3s} {total:5.1f}s"
            if ex.doc_type_ok != exp["doc_type_ok"]:
                doc_type_errors.append(f"{exp['scenario']} {kind}: 기대 {exp['doc_type_ok']} / 결과 {ex.doc_type_ok} ({ex.detected_kind}: {ex.doc_type_reason})")
                print(f"{head}  서류 종류 판정 틀림 ⚠ ({ex.detected_kind})")
                continue
            if not exp["doc_type_ok"]:
                print(f"{head}  서류 종류 거부 정답 ({ex.detected_kind})")
                continue
            rows = compare(spec, exp, ex, photo=kind == "사진")
            c = Counter(v for _, v, _, _ in rows)
            totals[f"{exp['doc_type']}/{kind}"].update(c)
            print(f"{head}  정답 {c['정답']}/{len(rows)}" + "".join(f" {k} {c[k]}" for k in ("모름", "부분", "놓침", "틀림", "지어냄") if c[k]))
            for name, v, e, g in rows:
                if v != "정답":
                    print(f"      {v:4s} {name}: 정답 {e!r} / 추출 {g!r}")
            for note in ex.guard_notes:
                print(f"      가드: {note}")

    print("\n== 요약 (필드 단위)")
    for key, c in sorted(totals.items()):
        n = sum(c.values())
        print(f"  {key:24s} 정답 {c['정답']}/{n} ({c['정답'] / n:.0%})  모름 {c['모름']}  부분 {c['부분']}  놓침 {c['놓침']}  틀림 {c['틀림']}  지어냄 {c['지어냄']}")
    all_c = sum(totals.values(), Counter())
    n = sum(all_c.values()) or 1
    print(f"  {'전체':24s} 정답 {all_c['정답']}/{n} ({all_c['정답'] / n:.0%})  위험(틀림+지어냄) {all_c['틀림'] + all_c['지어냄']}")
    print(f"  서류 종류 판정 오류 {len(doc_type_errors)}건" + "".join(f"\n    - {e}" for e in doc_type_errors))
    if times:
        for kind in ("PDF", "사진"):
            ts = [t for _, k, t, _ in times if k == kind]
            if ts:
                print(f"  처리 시간 {kind}: 평균 {sum(ts) / len(ts):.1f}s, 최대 {max(ts):.1f}s")


if __name__ == "__main__":
    main()
