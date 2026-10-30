"""AI 체크 중 LLM 없이 도는 부분: 텍스트·필드로 확정, 서명란 찾기, 답 → 상태 + 가드, 종합 상태."""

from pathlib import Path

from app.verify import specs
from app.verify.ai_checks import RESOLVERS, Spot, _from_answer, find_spots, from_spots
from app.verify.aggregate import overall
from app.verify.checks import CheckResult
from app.verify.document import VerifyDocument, VerifyPage, read
from app.verify.extract import Extraction

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "verify"


def check(doc_type: str, cid: str) -> dict:
    return next(c for c in specs.load(doc_type)["checks"] if c["id"] == cid)


def ex(fields: dict, unknown=(), masked=(), kind="") -> Extraction:
    return Extraction(True, kind, "", fields, set(unknown), set(masked))


def doc(*texts: str) -> VerifyDocument:
    return VerifyDocument("x", "pdf", [VerifyPage(i + 1, t, b"") for i, t in enumerate(texts)])


def test_recipient_masked_is_fail_visible_is_pass():
    c = check("rent_transfer", "rt_recipient_unmasked")
    t = {"date": "2026-02-25", "amount": 550000, "recipient_name": None, "recipient_account": None}
    masked = ex({"transfers": [t]}, {"transfers[].recipient_name"}, {"transfers[].recipient_name"})
    assert RESOLVERS[c["id"]](c, masked, doc(""))[0] == "FAIL"
    partial = ex({"transfers": [{**t, "recipient_name": "박*호"}]})
    assert RESOLVERS[c["id"]](c, partial, doc(""))[0] == "FAIL"
    ok = ex({"transfers": [{**t, "recipient_name": "박준호"}]})
    assert RESOLVERS[c["id"]](c, ok, doc(""))[0] == "PASS"


def test_full_copy_by_page_marks():
    c = check("lease_contract", "lc_full_copy")
    assert RESOLVERS[c["id"]](c, ex({}), doc("계약서\n1 / 2"))[0] == "WARN"  # 2쪽 빠짐
    assert RESOLVERS[c["id"]](c, ex({}), doc("1 / 2", "2 / 2"))[0] == "PASS"
    # 쪽 번호가 없으면 계약 내용·당사자란이 읽혔는지로, 그것도 모르면 LLM에 넘긴다
    full = ex({"lessor_name": "박준호", "lessee_name": "이서연", "monthly_rent": 550000})
    assert RESOLVERS[c["id"]](c, full, doc("계약서"))[0] == "PASS"
    assert RESOLVERS[c["id"]](c, ex({"monthly_rent": 550000}), doc("계약서")) is None


def test_payee_in_terms():
    c = check("lease_contract", "lc_payee_in_terms")
    assert RESOLVERS[c["id"]](c, ex({"payee": None}), doc(""))[0] == "PASS"  # 특약에 다른 받는 사람 없음
    assert RESOLVERS[c["id"]](c, ex({"payee": None}, {"payee"}, {"payee"}), doc(""))[0] == "UNKNOWN"
    assert RESOLVERS[c["id"]](c, ex({"payee": {"name": "박서윤", "account": None}}), doc(""))[0] == "WARN"


def test_dependent_skip_and_seal_omitted_and_bank_transfer():
    dep = check("admin_consent", "ac_dependent_signature")
    assert RESOLVERS[dep["id"]](dep, ex({"is_dependent": False}), doc(""))[0] == "SKIP"
    assert RESOLVERS[dep["id"]](dep, ex({"is_dependent": True}), doc("")) is None
    seal = check("family_relation", "fr_seal")
    assert RESOLVERS[seal["id"]](seal, ex({}), doc("※ 전자발급 문서로 직인 생략"))[0] == "PASS"
    alt = check("rent_transfer", "rt_alt_doc_signed")
    assert RESOLVERS[alt["id"]](alt, ex({"transfers": [{}]}, kind="은행 이체확인증"), doc(""))[0] == "SKIP"
    assert RESOLVERS[alt["id"]](alt, ex({"transfers": [{}]}, kind="월차임 납부확인서"), doc("")) is None


def test_find_spots_signature_rows():
    # V4: 8B는 서명·도장 유무를 믿을 만하게 못 봄 → 서명란을 글자 위치로 찾아 픽셀로 판정
    consent = read(FIXTURES / "ac_no_sign" / "masked.pdf")
    assert [s.seen for s in find_spots("ac_signature", consent)] == ["absent"]  # 본인 칸만 (부양자 칸·안내문 제외)
    assert [s.seen for s in find_spots("ac_signature", read(FIXTURES / "ac_ok" / "masked.pdf"))] == ["present"]
    lease = read(FIXTURES / "lc_co_lessor" / "masked.pdf")
    assert [s.seen for s in find_spots("lc_signatures", lease)] == ["present"] * 3  # 임대인 2 + 임차인 1
    payee = read(FIXTURES / "lc_payee" / "masked.pdf")
    assert len(find_spots("lc_signatures", payee)) == 2  # 특약 확인 "(인)"은 당사자 서명란이 아니다
    gosiwon = read(FIXTURES / "lc_gosiwon" / "masked.pdf")
    assert [s.seen for s in find_spots("lc_signatures", gosiwon)] == ["present"] * 2  # 임대인 (인) + 임차인 (서명)
    unsigned = read(FIXTURES / "lc_lessor_unsigned" / "masked.pdf")
    assert [s.seen for s in find_spots("lc_signatures", unsigned)] == ["absent", "present"]


def test_seal_and_fixed_date_spots():
    assert [s.seen for s in find_spots("fr_seal", read(FIXTURES / "fr_ok" / "masked.pdf"))] == ["present"]
    assert [s.seen for s in find_spots("fr_seal", read(FIXTURES / "fr_no_seal" / "masked.pdf"))] == ["absent"]
    ok = find_spots("lc_fixed_date", read(FIXTURES / "lc_ok" / "masked.pdf"))
    assert [(s.label, s.seen) for s in ok] == [("확정일자 도장", "present"), ("공인중개사 날인 자리", "present")]
    none = find_spots("lc_fixed_date", read(FIXTURES / "lc_no_stamp" / "masked.pdf"))
    assert [s.seen for s in none] == ["absent"]


def spots(*seen: str, check_id: str = "lc_signatures") -> list[Spot]:
    return [Spot(check_id, 1, "자리", v, 0.0) for v in seen]


def test_spots_to_status():
    sig = check("lease_contract", "lc_signatures")
    assert from_spots(sig, spots("present", "present"))[0] == "PASS"
    assert from_spots(sig, spots("present", "absent"))[0] == "FAIL"
    assert from_spots(sig, spots("present", "unclear"))[0] == "UNKNOWN"  # 애매하면 판단 보류
    assert from_spots(sig, spots("present", "masked"))[0] == "UNKNOWN"
    fixed = check("lease_contract", "lc_fixed_date")
    assert from_spots(fixed, spots("absent", "present", check_id="lc_fixed_date"))[0] == "PASS"  # 중개사 날인만
    assert from_spots(fixed, spots("absent", "absent", check_id="lc_fixed_date"))[0] == "FAIL"
    assert from_spots(fixed, spots("absent", "unclear", check_id="lc_fixed_date"))[0] == "UNKNOWN"


def test_page_answer_guard_and_not_applicable():
    fixed = check("lease_contract", "lc_fixed_date")
    assert _from_answer(fixed, {"answer": "yes", "page": 3, "evidence": "도장"}, 2)[0] == "UNKNOWN"  # 없는 쪽
    assert _from_answer(fixed, {"answer": "yes", "page": 1, "evidence": "확정일자 도장"}, 2)[0] == "PASS"
    assert _from_answer(fixed, {"answer": "not_applicable", "page": None, "evidence": ""}, 2)[0] == "UNKNOWN"
    alt = check("rent_transfer", "rt_alt_doc_signed")
    assert _from_answer(alt, {"answer": "not_applicable", "page": None, "evidence": ""}, 1)[0] == "SKIP"


def test_overall():
    r = lambda s: CheckResult("x", "", "rule", s)  # noqa: E731
    assert overall([r("PASS"), r("SKIP")]) == "PASS"
    assert overall([r("PASS"), r("UNKNOWN")]) == "WARN"
    assert overall([r("WARN"), r("FAIL")]) == "FAIL"


def test_signature_rows_must_cover_all_parties():
    # OCR이 한 사람의 "(인)"을 못 읽어 서명란을 하나만 찾으면, 그 하나가 날인돼 있어도 PASS가 아니다
    from app.verify.ai_checks import run

    spec = specs.load("lease_contract")
    spec = {**spec, "checks": [c for c in spec["checks"] if c["id"] == "lc_signatures"]}
    lease = read(FIXTURES / "lc_ok" / "masked.pdf")
    page = lease.pages[0]
    marks = [ln for ln in page.lines if ln.text.strip() == "(인)"]
    page.lines = [ln for ln in page.lines if ln not in marks[1:]]
    results = {"lc_signatures": CheckResult("lc_signatures", "", "ai", None)}
    run(spec, lease, ex({"co_lessor_names": []}), results)
    assert results["lc_signatures"].status == "UNKNOWN"
