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


def ai_status(name: str, doc_type: str, cid: str, fields: dict | None = None, inp: str = "masked.pdf"):
    from app.verify.ai_checks import run

    spec = specs.load(doc_type)
    spec = {**spec, "checks": [c for c in spec["checks"] if c["id"] == cid]}
    results = {cid: CheckResult(cid, "", "ai", None)}
    run(spec, read(FIXTURES / name / inp), ex(fields or {}), results)
    return results[cid].status, results[cid].decided_by


def test_signatures_from_mask_labels_or_visible_marks():
    # 도장·서명은 마스킹이 원본에서 찾아 "임대인 서명"처럼 적어 가린다 → 마스킹본에서는 라벨로 PASS.
    # 날인이 없는 칸은 표시 "(인)"이 그대로 보이므로 픽셀로 FAIL
    assert ai_status("ac_ok", "admin_consent", "ac_signature") == ("PASS", "mask_label")
    assert ai_status("ac_no_sign", "admin_consent", "ac_signature") == ("FAIL", "pixel")
    assert ai_status("lc_ok", "lease_contract", "lc_signatures")[0] == "PASS"
    assert ai_status("lc_gosiwon", "lease_contract", "lc_signatures")[0] == "PASS"  # 임대인 (인) + 임차인 (서명)
    co = {"co_lessor_names": ["김미라"]}
    assert ai_status("lc_co_lessor", "lease_contract", "lc_signatures", co)[0] == "PASS"  # 임대인 2 + 임차인 1
    # 한 사람이라도 날인이 없으면 FAIL — 확정일자 도장 등 주인 없는 라벨로 빈자리를 채우지 않는다
    assert ai_status("lc_lessor_unsigned", "lease_contract", "lc_signatures")[0] == "FAIL"
    assert ai_status("lc_unsigned", "lease_contract", "lc_signatures")[0] == "FAIL"


def test_seal_and_fixed_date():
    assert ai_status("fr_ok", "family_relation", "fr_seal")[0] == "PASS"
    assert ai_status("fr_no_seal", "family_relation", "fr_seal")[0] == "WARN"
    assert ai_status("lc_ok", "lease_contract", "lc_fixed_date")[0] == "PASS"
    assert ai_status("lc_no_stamp", "lease_contract", "lc_fixed_date")[0] == "FAIL"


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


def test_label_less_masked_file_is_not_pass():
    # 라벨 없는 마스킹본(예전 방식): 날인 자리가 검게 가려져 있으면 있는지 모른다 → PASS가 아니라 UNKNOWN
    from app.verify.ai_checks import run

    spec = specs.load("lease_contract")
    spec = {**spec, "checks": [c for c in spec["checks"] if c["id"] == "lc_signatures"]}
    lease = read(FIXTURES / "lc_ok" / "masked.pdf")
    for page in lease.pages:
        page.mask_labels = [[] for _ in page.mask_boxes]
    results = {"lc_signatures": CheckResult("lc_signatures", "", "ai", None)}
    run(spec, lease, ex({"co_lessor_names": []}), results)
    assert results["lc_signatures"].status == "UNKNOWN"


def test_stamp_and_signature_labels_decide_presence():
    from app.common.mask_label import MaskLabel
    from app.verify.ai_checks import from_labels

    def page(labels):
        boxes = [(10.0 * i, 0.0, 10.0 * i + 8, 8.0) for i in range(len(labels))]
        return VerifyPage(1, "", b"", boxes, [[l] for l in labels])

    both = VerifyDocument("x", "pdf", [page([MaskLabel("stamp", "lessor"), MaskLabel("signature", "lessee")])])
    assert from_labels(check("lease_contract", "lc_signatures"), both, ex({}))[0] == "PASS"
    # 공동임대인이 있으면 임대인 날인이 둘 있어야 한다 → 하나뿐이면 라벨로는 못 정함(픽셀 판정으로)
    assert from_labels(check("lease_contract", "lc_signatures"), both, ex({"co_lessor_names": ["김미라"]})) is None
    only_lessee = VerifyDocument("x", "pdf", [page([MaskLabel("signature", "lessee")])])
    assert from_labels(check("lease_contract", "lc_signatures"), only_lessee, ex({})) is None
    agent = VerifyDocument("x", "pdf", [page([MaskLabel("stamp", "agent")])])
    assert from_labels(check("lease_contract", "lc_fixed_date"), agent, ex({}))[0] == "PASS"
    # 이름만 가린 서류는 날인 근거가 아니다
    names = VerifyDocument("x", "pdf", [page([MaskLabel("name", None, "12345")])])
    assert from_labels(check("lease_contract", "lc_signatures"), names, ex({})) is None
