from app.common.types import Line
from app.masking import detect_label, detect_regex, policy


def make_line(text: str, page: int = 1, y: float = 0.0, x0: float = 0.0) -> Line:
    boxes = [(x0 + i * 10.0, y, x0 + i * 10.0 + 10.0, y + 12.0) for i in range(len(text))]
    return Line(page, text, boxes, "pdf")


def spans(text: str) -> list[tuple[str, str]]:
    return [(cat, text[s:e]) for cat, s, e in detect_regex.find_spans(text)]


def test_rrn_masks_all_13_digits():
    # 팀 결정: 개인정보는 모두 가린다 (생년월일인 앞자리 포함)
    assert spans("주민등록번호: 990101-1234567") == [("rrn", "990101-1234567")]
    # 발급기관이 뒷자리를 별표로 가린 번호는 따로 (13자리 전체가 아니다)
    assert spans("990101-2******") == [("rrn_partial", "990101-2******")]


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


def test_address_keeps_only_city_and_district():
    # 시·도와 시·군·구까지만 남긴다
    assert ("address_detail", "월드컵로 123-4 101동 1203호") in spans("서울시 마포구 월드컵로 123-4 101동 1203호")
    assert ("address_detail", "테헤란로 33길 15(역삼동)") in spans("서울시감남구 테헤란로 33길 15(역삼동)")
    # OCR이 띄어쓰기를 빼먹어도 (시·도가 있을 때)
    assert ("address_detail", "동탄광역환승로63, 104동") in spans("경기도 화성시 동탄구동탄광역환승로63, 104동  전화")
    assert ("address_detail", "역삼동 678-6외 제8층 제804호") in spans("서울특별시 강남구 역삼동 678-6외 제8층 제804호")
    # 문장·기관명은 주소가 아니다
    assert spans("임대인은 즉시 지급하기로 한다") == []
    assert spans("서울특별시 종로구청장") == []
    assert spans("서울특별시 소재 주택") == []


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
    assert found == {("박준호", "lessor"), ("김민수", "agent")}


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


def test_policy_masks_everything():
    # 팀 결정: 서류·역할과 관계없이 개인정보는 모두 가린다 (가린 박스에 항목을 적어 검증이 '값 있음'을 안다)
    for doc_type in policy.DOC_TYPES:
        for category in ("name", "rrn", "rrn_partial", "birth", "phone", "account", "email", "address_detail",
                         "biz_no", "stamp", "signature"):
            for role in (None, "lessor", "lessee", "sender", "recipient", "agent"):
                assert policy.decide(doc_type, category, role)[0] == "mask", (doc_type, category, role)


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


def test_birth_in_table_column_and_label():
    lines = [make_line("성명", y=0, x0=110), make_line("출생연월일", y=0, x0=190),
             make_line("이서연", y=34, x0=110), make_line("1999년 01월 01일", y=34, x0=190),
             make_line("생년월일: 1975.03.15", y=80), make_line("발급일: 2026년 05월 02일", y=120, x0=150)]
    births = {d.text for d in detect_label.detect(lines) if d.category == "birth"}
    assert births == {"1999년 01월 01일", "1975.03.15"}


def test_registration_numbers_are_masked_as_biz_no():
    lines = [make_line("등록번호  9250-11634")]
    assert [(d.category, d.text) for d in detect_label.detect(lines)] == [("biz_no", "9250-11634")]


def test_name_before_rrn_and_two_char_repeat():
    from app.masking.names import find_repeats

    lines = [make_line("이란 570827-2068318", y=0), make_line("이란(서", y=40), make_line("이란희 씨", y=80)]
    found = [d for d in detect_label.detect(lines) if d.category == "name"]
    assert [d.text for d in found] == ["이란"]
    # 2글자 이름은 앞뒤가 한글이 아닐 때만 반복 검색 ("이란희"는 다른 이름)
    reps = {d.bbox[1] for d in find_repeats(lines, found)}
    assert 40 in reps and 80 not in reps


def test_spaced_name_repeat():
    from app.common.types import Detection
    from app.masking.names import find_repeats

    lines = [make_line("임차인 성명:   서 지우", y=0)]
    known = [Detection("d", 1, (0, 0, 1, 1), "name", "lessee", "label", 0.95, text="서지우")]
    assert [d.text for d in find_repeats(lines, known)] == ["서지우"]


def test_stamp_number_is_not_address():
    assert spans("확정일자 2026.01.12 제1234호") == []
    assert spans("서울특별시 공고 제2026-1440호") == []
    assert ("address_detail", "1203호") in spans("월드컵로 123-4, 101동 1203호")


def test_business_number_is_not_account():
    # 사업자등록번호도 가리되(팀 결정) 계좌가 아니라 등록번호로
    assert spans("상호: 망원스터디고시원   사업자등록번호: 105-12-34567") == [("biz_no", "105-12-34567")]
    assert spans("출금계좌: 110-482-917305") == [("account", "110-482-917305")]


def test_spaced_section_header_gives_role():
    # 별지 서식1처럼 "임 대 인(확인)" 아래의 "성명"
    lines = [make_line("임 대 인(확인)", y=0), make_line("성명: 최고운  (인)", y=34),
             make_line("임 차 인   성명: 이서연", y=80)]
    found = {(d.text, d.role) for d in detect_label.detect(lines)}
    assert ("최고운", "lessor") in found and ("이서연", "lessee") in found


def test_broker_header_merged_by_ocr_is_still_agent():
    # 저해상도 OCR이 "개업공인중개사"와 "사무소명칭"을 붙여 읽어도 중개사 대표가 임차인 역할을 물려받으면 안 된다
    lines = [make_line("임차인", y=0), make_line("성명: 이서연 (인)", y=48, x0=300),
             make_line("개업공인중개사사무소명칭:행복공인중개사사무소", y=105), make_line("대표김민수", y=105, x0=300)]
    roles = {d.text: d.role for d in detect_label.detect(lines)}
    assert roles == {"이서연": "lessee", "김민수": "agent"}


def test_header_cell_below_first_row_gives_role():
    # 표준임대차계약서: 왼쪽 머리칸 "임대사업자"가 여러 행에 걸쳐 가운데 있어 첫 행 "성명(법인명)"보다 아래에 있다
    lines = [make_line("성명(법인명)", y=0, x0=150), make_line("안태우", y=0, x0=400),
             make_line("임대사업자", y=48, x0=0), make_line("임차인", y=300, x0=0)]
    roles = {d.text: d.role for d in detect_label.detect(lines)}
    assert roles == {"안태우": "lessor"}
