from pathlib import Path

import pytest

from app.rag.parse_notice import parse_faq, parse_forms, parse_notice

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
NOTICE = RAW / "1. 26년 서울시 청년월세지원 모집 공고.pdf"
FAQ = RAW / "3. 2026 서울시 청년월세지원 FAQ게시.pdf"
FORMS = RAW / "2. 공고문 별지 참고서식.pdf"

pytestmark = pytest.mark.skipif(not NOTICE.exists(), reason="공고문 원본(data/raw)이 없음")


def test_notice_clause_ids_and_table():
    chunks = {c.id: c for c in parse_notice(NOTICE, "공고")}
    assert "임대인 성명 또는 계좌번호 명시될 경우, 마스킹 없이 전체 표기" in chunks["notice:3.제출서류.②"].text
    assert chunks["notice:3.제출서류.②"].page == 8
    income = chunks["notice:2.자격요건.(소득요건)"]
    assert income.content_type == "table" and "| 중위 150% | 3,846,357 |" in income.text
    # 표 제목 "< 2026년 기준 중위소득표 >"는 별첨이 아니다
    assert not any(cid.startswith("notice:별첨") and "중위소득표" in c.heading for cid, c in chunks.items())


def test_faq_questions_complete():
    chunks = {c.id: c for c in parse_faq(FAQ, "FAQ")}
    assert len(chunks) == 104
    assert chunks["faq:Q47"].heading.endswith("Q47. 월세를 카드 결제로 납부하여 월세 계좌 이체증이 없는데 어떻게 해야 하나요?")
    assert chunks["faq:Q1"].path[0] == "신청자격"
    assert all(c.text.startswith("Q. ") for c in chunks.values())


def test_forms_sentence_not_split_by_layout_table():
    form4 = next(c for c in parse_forms(FORMS, "별지") if c.id == "form:서식4")
    assert "부양자의 개인정보 제공 및 동의가 필요합니다" in form4.text.replace("\n", "")
