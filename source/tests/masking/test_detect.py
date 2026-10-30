from app.common.types import Line
from app.masking import detect_label, detect_regex, policy


def make_line(text: str, page: int = 1, y: float = 0.0, x0: float = 0.0) -> Line:
    boxes = [(x0 + i * 10.0, y, x0 + i * 10.0 + 10.0, y + 12.0) for i in range(len(text))]
    return Line(page, text, boxes, "pdf")


def spans(text: str) -> list[tuple[str, str]]:
    return [(cat, text[s:e]) for cat, s, e in detect_regex.find_spans(text)]


def test_rrn_masks_back_only():
    assert spans("주민등록번호: 990101-1234567") == [("rrn", "1234567")]


def test_phone_variants():
    for text in ["010-1234-5678", "010 1234 5678", "01012345678", "02-123-4567"]:
        assert ("phone", text) in spans(text), text


def test_account_not_date_or_amount():
    assert spans("110-482-917305") == [("account", "110-482-917305")]
    assert spans("이체일 2026-03-25") == []
    assert spans("금액 550,000원 발급일 2026.05.02") == []
    assert spans("고객센터 1599-8000") == []


def test_address_detail():
    found = spans("서울시 마포구 월드컵로 123-4 101동 1203호")
    assert ("address_detail", "123-4") in found
    assert ("address_detail", "101동 1203호") in found


def test_label_same_line_and_compound_label():
    lines = [make_line("받는 분 통장표시: 최민지 월세"), make_line("받는 분: 정다은", y=30)]
    found = {(d.text, d.role) for d in detect_label.detect(lines)}
    assert found == {("최민지", "sender"), ("정다은", "recipient")}


def test_label_value_in_right_column():
    lines = [make_line("입금계좌", y=0), make_line("352-910384-55107", y=0, x0=200)]
    [det] = detect_label.detect(lines)
    assert (det.category, det.role, det.text) == ("account", "recipient", "352-910384-55107")


def test_label_not_in_sentence():
    # 문장 속 "임대인 명의"는 라벨이 아니다
    lines = [make_line("1. 임차인은 매월 25일 차임을 임대인 명의 계좌로 이체한다.")]
    assert detect_label.detect(lines) == []


def test_section_role_for_name_label():
    lines = [
        make_line("임대인", y=0),
        make_line("주소: 서울특별시 서초구 반포대로 45", y=0, x0=110),
        make_line("성명: 박준호 (인)", y=34, x0=430),
        make_line("개업공인중개사", y=68),
        make_line("대표 김민수", y=68, x0=330),
    ]
    found = {(d.text, d.role) for d in detect_label.detect(lines)}
    assert found == {("박준호", "lessor"), ("김민수", "other")}


def test_table_header_value_below():
    lines = [
        make_line("성명", y=0, x0=110),
        make_line("출생연월일", y=0, x0=190),
        make_line("이서연", y=34, x0=110),
    ]
    [det] = detect_label.detect(lines)
    assert det.text == "이서연"


def test_josa_trim_only_for_four_chars():
    assert detect_label._name_span("이서연은 원상복구") == (0, 3)
    assert detect_label._name_span("김지은 (인)") == (0, 3)


def test_ocr_box_alignment_mixed_text():
    # "상도로 210": 글자 4개 덩어리(상·도·로 각 1개 + 숫자 3개)가 예상 폭과 맞게 짝지어져야 한다
    from app.common.parse import _align_boxes

    text = "상도로 210"
    gaps = [(20, 22), (42, 44), (64, 70), (76, 78), (84, 86)]
    boxes = _align_boxes(text, (0, 0, 92, 20), gaps)
    assert boxes is not None
    assert boxes[4][0] == 70 and boxes[6][2] == 92  # "210"이 정확히 마지막 세 덩어리


def test_policy_rent_transfer():
    assert policy.decide("rent_transfer", "account", "sender")[0] == "mask"
    assert policy.decide("rent_transfer", "account", "recipient")[0] == "keep"
    assert policy.decide("rent_transfer", "account", None)[0] == "mask"
    assert policy.decide("rent_transfer", "name", "recipient")[0] == "keep"
    assert policy.decide("rent_transfer", "phone", None)[0] == "mask"
    assert policy.decide("lease_contract", "name", None)[0] == "mask"  # 역할 모르는 이름은 가림


def test_label_without_space_after_ocr():
    [det] = detect_label.detect([make_line("대표오세라")])
    assert det.text == "오세라"


def test_same_person_allows_josa_and_one_jamo_typo():
    from app.masking.names import same_person

    assert same_person("이서연은", "이서연")
    assert same_person("최미지", "최민지")  # OCR이 받침 ㄴ을 놓침
    assert not same_person("최영희", "최민지")
    assert not same_person("김지", "김지은")


def test_repeat_finds_name_in_despaced_text():
    from app.common.types import Detection
    from app.masking.names import find_repeats

    lines = [make_line("성명:최민지", y=0), make_line("3.계약만료시최민지은원상복구", y=40)]
    known = [Detection("d", 1, (0, 0, 1, 1), "name", "lessee", "label", 0.95, text="최민지")]
    [rep] = [d for d in find_repeats(lines, known) if d.bbox[1] == 40]
    assert (rep.text, rep.role) == ("최민지", "lessee")


def test_policy_admin_consent_keeps_rrn():
    # 공고 3.제출서류.④: 사전동의서는 주민등록번호 전체 기재
    assert policy.decide("admin_consent", "rrn", None)[0] == "keep"
    assert policy.decide("admin_consent", "name", None)[0] == "keep"  # 서명 필수 — 서명(손글씨 이름)도 남긴다
    assert policy.decide("lease_contract", "rrn", None)[0] == "mask"


def test_stamp_number_is_not_address():
    assert spans("확정일자 2026.01.12 제1234호") == []
    assert spans("서울특별시 공고 제2026-1440호") == []
    assert ("address_detail", "1203호") in spans("월드컵로 123-4, 101동 1203호")


def test_business_number_is_not_account():
    assert spans("상호: 망원스터디고시원   사업자등록번호: 105-12-34567") == []
    assert spans("출금계좌: 110-482-917305") == [("account", "110-482-917305")]


def test_spaced_section_header_gives_role():
    # 별지 서식1처럼 "임 대 인(확인)" 아래의 "성명"
    lines = [make_line("임 대 인(확인)", y=0), make_line("성명: 최고운  (인)", y=34),
             make_line("임 차 인   성명: 이서연", y=80)]
    found = {(d.text, d.role) for d in detect_label.detect(lines)}
    assert ("최고운", "lessor") in found and ("이서연", "lessee") in found


def test_broker_header_merged_by_ocr_is_still_other():
    # 저해상도 OCR이 "개업공인중개사"와 "사무소명칭"을 붙여 읽어도 중개사 대표가 임차인 역할을 물려받으면 안 된다
    lines = [make_line("임차인", y=0), make_line("성명: 이서연 (인)", y=48, x0=300),
             make_line("개업공인중개사사무소명칭:행복공인중개사사무소", y=105), make_line("대표김민수", y=105, x0=300)]
    roles = {d.text: d.role for d in detect_label.detect(lines)}
    assert roles == {"이서연": "lessee", "김민수": "other"}
