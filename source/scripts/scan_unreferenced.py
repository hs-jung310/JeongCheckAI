"""요건 누락 찾기: 제출서류 관련 조항·FAQ의 문장 중 requirements.json 어느 인용문과도 겹치지 않는 문장을 출력한다.

출력된 문장은 사람이 하나씩 보고 (a) 안내 문구라 무시 / (b) 요건이라 requirements.json에 추가 중 하나로 처리한다.
IGNORED에 (a)로 판단한 문장의 앞부분을 적어 두면 다음 실행부터 나오지 않는다.

실행: uv run python scripts/scan_unreferenced.py
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "notice_chunks.json"
REQUIREMENTS = ROOT / "checks" / "drafts" / "requirements.json"

TARGETS = ["notice:3.제출서류", "notice:2.사업신청제외대상자.o9", "form:서식4"] + [
    f"faq:Q{i}" for i in [*range(32, 53), 57, 58, 59]
]

# 요건이 아니라고 판단한 문장 (안내·발급처·질문 문장·다른 요건과 같은 내용의 반복)
IGNORED = [
    "Q.", "-확정일자는동주민센터", "-확정일자날인을받을수없는경우", "1)주택(원룸", "2)고시원", "3)전대차", "4)기숙사",
    "㉠공인중개사가날인", "㉡(임대)사업자등록증", "㉢임대차계약서와주택", "①공인중개사가날인", "①확정일자가날인된",
    "②(임대)사업자등록증", "③임대차계약서와주택", "③중하나를제출", "※본인이월세로살고", "※“확정일자부여현황”",
    "※임대차계약사항이기재된입실확인서", "※(전대차계약사항)", "※동의서", "◦이외에필요시", "◦제출서류는가급적PDF",
    "◦2개이상의제출서류", "◦확정일자가날인된임대차계약서를제출하는것이원칙", "◦임대인과직접계약", "◦임대차계약서제출은필수",
    "◦임대차계약서가없는고시원", "◦최근1달만이체증", "◦임대인,월세금액,월세이체일자", "◦카드사고객센터", "※참고서식(월차임",
    "◦신청기간(", "◦임대차계약서에표기된월세금액을천원", "◦임대차계약서특약사항란", "◦기숙사운영기관에서발급",
    "ㅇ전세사기피해자등결정문", "ㅇ병적증명서", "-신청인의군복무내역", "행정정보공동이용사전동의서", "※색상이어두운난",
    "※행정정보의공동이용에대하여", "-)2026년",
]


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text)


def main() -> None:
    chunks = {c["id"]: c for c in json.loads(CHUNKS.read_text(encoding="utf-8"))}
    quotes = [norm(r["quote"]) for r in json.loads(REQUIREMENTS.read_text(encoding="utf-8"))["requirements"]]
    ids = [k for k in chunks if any(k == t or k.startswith(t + ".") for t in TARGETS)]
    found = 0
    for cid in ids:
        text = " " + chunks[cid]["text"].replace("\n", " ")
        for part in re.split(r"(?=\s[-※◦○]\s|\s[①②③④㉠㉡㉢]\s|\s\d\)\s)", text):
            n = norm(part)
            if len(n) < 12 or any(n.startswith(i) for i in IGNORED):
                continue
            if any(q in n or n in q or (len(q) > 15 and q[:15] in n) for q in quotes):
                continue
            found += 1
            print(f"{cid:28s} | {part.strip()[:150]}")
    print(f"\n대조표에 없는 문장 {found}개 (조항 {len(ids)}개 검사)")


if __name__ == "__main__":
    main()
