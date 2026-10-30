"""검증 6·7단계: 종합 상태 + 공고 원문 인용.

종합 (명세 0.3): FAIL ≥ 1 → FAIL / 아니면 WARN·UNKNOWN ≥ 1 → WARN / 전부 PASS → PASS. SKIP은 세지 않는다.
인용: PASS가 아닌 체크에 source(+also)의 clause_id로 ChromaDB 조항을 붙인다. 벡터 DB를 못 열면 명세의 quote만.
"""

import logging
from functools import lru_cache

from app.verify.checks import FAIL, PASS, SKIP, UNKNOWN, WARN, CheckResult

log = logging.getLogger(__name__)
LABELS = {PASS: "확인됐어요", FAIL: "고쳐야 해요", WARN: "살펴봐 주세요", UNKNOWN: "판단하기 어려워요"}


def overall(results: list[CheckResult]) -> str:
    statuses = [r.status for r in results if r.status != SKIP]
    if FAIL in statuses:
        return FAIL
    if WARN in statuses or UNKNOWN in statuses or None in statuses:
        return WARN
    return PASS


@lru_cache(maxsize=256)
def _clause(clause_id: str) -> dict | None:
    try:
        from app.rag import store

        return store.get_clause(clause_id)
    except Exception as e:  # 벡터 DB가 없어도 검증은 된다
        log.warning("조항 조회 실패 %s: %s", clause_id, e)
        return None


def cite(result: CheckResult, check: dict) -> None:
    if result.status in (PASS, SKIP):
        result.citations = None
        return
    out = []
    for src in [check["source"], *check.get("also", [])]:
        c = _clause(src["clause_id"])
        out.append({
            "clause_id": src["clause_id"], "quote": src["quote"],
            "heading": c["heading"] if c else None, "page": c["page"] if c else None,
            "text": c["text"] if c else None,
        })
    result.citations = out
