"""2단계 확인: (1) 체크 명세가 쓸 조항을 ID로 정확히 꺼내는지, (2) 구어체 질문으로 정답 조항이 상위 3개에 드는지.

실행: uv run python scripts/eval_rag.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag import store  # noqa: E402

# 서류 검증 체크 명세가 인용할 조항과, 그 원문에 반드시 있어야 할 문구
CLAUSES = {
    "notice:3.제출서류": "주민등록번호 뒷자리를 지우고",
    "notice:3.제출서류.필수서류": "필수서류 미제출 시 자격요건 심사 탈락",
    "notice:3.제출서류.①": "임대인, 임차인의 성명 및 생년월일",
    "notice:3.제출서류.②": "마스킹 없이 전체 표기",
    "notice:3.제출서류.③": "본인 기준 상세증명서",
    "notice:3.제출서류.④": "주민등록번호 전체 기재, 서명 필수",
    "notice:2.자격요건.(거주)": "보증금 월세 환산액",
    "notice:2.자격요건.(소득요건)": "| 중위 150% | 3,846,357",
    "faq:Q33": "공고일 이후 발급받은",
    "faq:Q35": "직인 생략",
    "faq:Q36": "본인을",
    "faq:Q43": "자녀 김○○에게 입금",
    "faq:Q44": "보증금 잔금 이체 내역",
    "faq:Q45": "임대인 성명으로 월세 이체",
    "faq:Q49": "이체한 사람 명의가 신청인과",
    "faq:Q52": "묵시적으로 연장",
    "form:서식4": "신청인 주민등록번호",
}

# (구어체 질문, 정답 조항들) — 하나라도 상위 3개에 있으면 정답
QUERIES = [
    ("이체확인증에 집주인 이름 가려서 내도 돼요?", ["notice:3.제출서류.②"]),
    ("서류에 주민번호 뒷자리 지워야 하나요", ["faq:Q36", "notice:3.제출서류"]),
    ("계약서에 확정일자 도장이 없으면 떨어지나요", ["faq:Q38", "faq:Q57", "notice:3.제출서류.①"]),
    ("가족관계증명서는 언제 뗀 걸 내야 해요", ["notice:3.제출서류.③", "faq:Q33"]),
    ("월세를 집주인 말고 집주인 아들한테 보내요", ["faq:Q43", "notice:3.제출서류.②"]),
    ("관리비랑 월세를 한번에 보냈는데 금액이 계약서랑 달라요", ["faq:Q45"]),
    ("엄마가 대신 월세를 이체해줬어요", ["faq:Q49"]),
    ("사전동의서에 주민번호 다 써야 돼?", ["notice:3.제출서류.④", "form:서식4"]),
    ("보증금 2천에 월세 80이면 신청 가능?", ["notice:2.자격요건.(거주)", "faq:Q54"]),
    ("1인 가구 소득 기준 얼마까지예요", ["notice:2.자격요건.(소득요건)"]),
    ("월세를 카드로 냈는데 이체증이 없어요", ["faq:Q47"]),
    ("계약 기간 끝났는데 그냥 계속 살고 있어요", ["faq:Q52"]),
    ("고시원 사는데 계약서가 없어요", ["faq:Q41", "notice:3.제출서류.①"]),
    ("군대 다녀왔으면 나이 제한 늘어나요?", ["notice:2.자격요건.(연령)", "faq:Q2"]),
]


def main() -> None:
    print("== 조항 직접 조회")
    ok = 0
    for cid, must in CLAUSES.items():
        c = store.get_clause(cid)
        good = c is not None and must in c["text"].replace("\n", " ")
        ok += good
        print(f"  {'OK ' if good else 'BAD'} {cid:32s} p{c['page'] if c else '-':<3} {c['heading'][:50] if c else '없음'}")
    print(f"  → {ok}/{len(CLAUSES)}")

    print("\n== 검색 (상위 3개)")
    hits = 0
    for q, gold in QUERIES:
        res = store.search(q, k=3)
        top = [r["clause_id"] for r in res]
        hit = any(g in top for g in gold)
        hits += hit
        print(f"  {'O' if hit else 'X'} {q}\n      → " + ", ".join(f"{r['clause_id']}({r['score']})" for r in res))
    print(f"  → {hits}/{len(QUERIES)} ({hits / len(QUERIES):.0%})")


if __name__ == "__main__":
    main()
