"""서류 1건 검증: 다시 파싱 → 서류 종류 + 필드 추출 → 규칙 체크 → AI 체크 → 종합·인용.

FastAPI(3단계)는 verify_document()를 그대로 감싼다. 응답 모양은 명세서 5.3.
"""

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.verify import ai_checks, document, extract, specs
from app.verify.aggregate import LABELS, cite, overall
from app.verify.checks import FAIL, CheckResult, evaluate_rules
from app.verify.rules import Scope


@dataclass
class Verification:
    doc_type: str
    spec_version: str
    doc_type_check: dict
    overall: str
    checks: list[CheckResult]
    fields: dict
    unknown: list[str] = field(default_factory=list)
    masked: list[str] = field(default_factory=list)
    guard_notes: list[str] = field(default_factory=list)
    seconds: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["overall_label"] = LABELS.get(self.overall)
        for c in out["checks"]:
            c["status_label"] = LABELS.get(c["status"])
        out.pop("raw")
        return out


def verify_document(path: str | Path, doc_type: str) -> Verification:
    spec = specs.load(doc_type)
    t0 = time.perf_counter()
    doc = document.read(path)
    t1 = time.perf_counter()
    ex = extract.run(spec, doc)
    t2 = time.perf_counter()
    seconds = {"parse": round(t1 - t0, 1), "extract": round(t2 - t1, 1)}
    doc_type_check = {"status": "PASS" if ex.doc_type_ok else FAIL, "detected_type": ex.detected_kind,
                      "reason": ex.doc_type_reason}
    if not ex.doc_type_ok:  # 다른 서류 → 즉시 FAIL, 이후 단계 생략 (명세 4.3)
        return Verification(doc_type, spec["spec_version"], doc_type_check, FAIL, [], {}, seconds=seconds,
                            raw={"extract": ex.raw})

    results = evaluate_rules(spec, Scope(ex.fields, unknown=ex.unknown, masked=ex.masked))
    ai = ai_checks.run(spec, doc, ex, results)
    seconds["ai_checks"] = round(ai.seconds, 1)
    by_id = {c["id"]: c for c in spec["checks"]}
    for r in results.values():
        cite(r, by_id[r.id])
    seconds["total"] = round(time.perf_counter() - t0, 1)
    checks = list(results.values())
    return Verification(doc_type, spec["spec_version"], doc_type_check, overall(checks), checks, ex.fields,
                        sorted(ex.unknown), sorted(ex.masked), ex.guard_notes, seconds,
                        raw={"extract": ex.raw, "ai_checks": ai.raw})
