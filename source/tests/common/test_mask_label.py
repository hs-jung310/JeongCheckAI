import io

import numpy as np
from PIL import Image

from app.common import mask_label as ml
from app.common.mask_label import MaskLabel


def test_pseudonym_is_stable_and_ignores_spacing():
    assert ml.pseudonym("서지우") == ml.pseudonym("서 지우") == ml.pseudonym("서지우(인)")
    assert ml.pseudonym("서지우") != ml.pseudonym("서지운")
    code = ml.pseudonym("박준호")
    assert len(code) == 5 and ml.valid_code(code)


def test_check_digit_catches_single_digit_errors():
    code = ml.pseudonym("이서연")
    for i in range(5):
        for d in "0123456789":
            if d != code[i]:
                assert not ml.valid_code(code[:i] + d + code[i + 1:])


def test_label_text_and_token():
    name = ml.label_for("name", text="박준호")
    assert name.text == f"이름#{ml.pseudonym('박준호')}" and name.token == f"[가림:{name.text}]"
    assert ml.label_for("stamp", "lessor").text == "임대인 도장"
    assert ml.label_for("signature", "agent").text == "중개사 서명"
    assert ml.label_for("signature", "lessee", "unclear").token == "[가림]"  # 애매한 필체는 '서명'이라 단정하지 않는다
    assert ml.label_for("rrn").text == "주민번호" and ml.label_for("rrn_partial").text == "주민번호일부"
    assert ml.label_for("user").token == "[가림]"


def test_parse_ocr_text_back():
    code = ml.pseudonym("박준호")
    assert ml.parse(f"이름 #{code}") == MaskLabel("name", None, code)
    assert ml.parse("이름#12345").code is None  # 검사 숫자 틀림 → 코드 버림
    assert ml.parse("임대인 도장") == MaskLabel("stamp", "lessor")
    assert ml.parse("주민번호일부") == MaskLabel("rrn_partial")
    assert ml.parse("아무글자") is None
    # 한 박스에 라벨 여럿 (도장 밑 이름)
    assert ml.parse_all(f"이름#{code} 임차인 도장") == [MaskLabel("name", None, code), MaskLabel("stamp", "lessee")]


def test_token_label_in_values():
    code = ml.pseudonym("정다은")
    assert ml.token_label(f"[가림:이름#{code}]") == MaskLabel("name", None, code)
    assert ml.token_label("서울특별시 마포구 [가림:주소]") == MaskLabel("address_detail")
    assert ml.token_label("[가림]") == MaskLabel("user")
    assert ml.token_label("박준호") is None


def test_drawn_box_is_found_even_with_white_text():
    img = Image.new("RGB", (600, 200), "white")
    ml.draw(img, (100, 50, 300, 90), [ml.label_for("name", text="박준호")])
    ml.draw(img, (250, 80, 400, 160), [ml.label_for("stamp", "lessee")])  # 겹친 박스 → ㄱ자 영역 하나
    boxes = ml.find_boxes(np.array(img), 150 / 72)
    assert len(boxes) == 1
    x0, y0, x1, y1 = (v * 150 / 72 for v in boxes[0])
    assert abs(x0 - 100) < 3 and abs(y0 - 50) < 3 and abs(x1 - 401) < 3 and abs(y1 - 161) < 3


def test_label_png_has_no_text_layer_but_label_pixels():
    png = ml.labels_png([ml.label_for("rrn")], 60, 12)
    img = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
    assert img.shape[:2] == (48, 240)
    assert (img.max(axis=2) > 200).any()  # 흰 글씨
    assert (img.max(axis=2) < 40).mean() > 0.6  # 대부분 검정


def test_code_without_name_word_is_still_a_name():
    # 사진 OCR이 "이름#66501"을 "이#66501"로 읽는다 → 검사 숫자가 맞으면 이름 코드
    code = ml.pseudonym("정다은")
    assert ml.parse_all(f"이#{code}") == [MaskLabel("name", None, code)]
    assert ml.parse_all("이#12345") == []  # 검사 숫자 틀림


def test_narrow_two_line_label_box_is_one_box():
    # 좁은 이름 박스의 두 줄 라벨("이름" / "#코드")은 좌우 여백이 얇아 박스가 위아래로 쪼개지곤 했다
    img = Image.new("RGB", (400, 200), "white")
    ml.draw(img, (100, 60, 167, 89), [ml.label_for("name", text="이서연")])  # 32x14pt @150dpi
    boxes = ml.find_boxes(np.array(img), 150 / 72)
    assert len(boxes) == 1
