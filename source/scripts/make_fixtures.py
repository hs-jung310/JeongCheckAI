"""1-2 합성 테스트 서류 생성. 모든 개인정보는 가짜 값이다.

서류마다 세 가지 형태와 정답 라벨(*.labels.json)을 만든다.
  - {name}.pdf        텍스트 PDF (전자 발급본 흉내)
  - {name}_scan.pdf   페이지를 150dpi 이미지로만 넣은 PDF (스캔본 → OCR 경로)
  - {name}_photo.png  1쪽을 200dpi로 렌더링 + 흐림·잡음 (사진 → OCR 경로)

라벨의 should_mask는 코드가 아니라 마스킹 정책(팀 결정 2026-11: 개인정보는 모두 가림, 주소는 시·구까지만 남김)을
사람이 읽고 정한 정답이다.
실행: uv run python scripts/make_fixtures.py
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures"
FONT_FILE = "C:/Windows/Fonts/malgun.ttf"
FONT = pymupdf.Font(fontfile=FONT_FILE)


@dataclass
class LabelItem:
    page: int
    bbox: list[float]
    text: str
    category: str
    role: str | None
    should_mask: bool


# 값 조각: (텍스트, 라벨 정보). 라벨 정보 = (category, role, should_mask), None이면 일반 텍스트
Seg = tuple[str, tuple[str, str | None, bool] | None]
Cell = tuple[float, list[Seg]]  # (x, 조각들)
Row = list[Cell]


def T(text: str) -> Seg:
    return (text, None)


def P(text: str, category: str, role: str | None, should_mask: bool) -> Seg:
    return (text, (category, role, should_mask))


@dataclass
class PageSpec:
    title: str
    rows: list[Row]
    size: float = 11
    gap: float = 32
    footer: str = ""


# ---------------------------------------------------------------- 이체확인증


def transfer_pages(p: dict) -> list[PageSpec]:
    pages = []
    for month in (2, 3, 4):
        fields: list[tuple[str, list[Seg]]] = [
            ("거래일시", [T(f"2026.{month:02d}.25 10:31:07")]),
            ("거래번호", [T(f"2026{month:02d}2510310{month}55")]),
            ("보내는 분", [P(p["sender"], "name", "sender", True)]),
            ("출금계좌", [T(f"{p['sender_bank']} "), P(p["sender_account"], "account", "sender", True)]),
            ("연락처", [P(p["sender_phone"], "phone", None, True)]),
            ("받는 분", [P(p["recipient"], "name", "recipient", True)]),
            ("입금은행", [T(p["recipient_bank"])]),
            ("입금계좌", [P(p["recipient_account"], "account", "recipient", True)]),
            ("이체금액", [T(f"{p['rent']:,}원")]),
            ("수수료", [T("0원")]),
            ("받는 분 통장표시", [P(p["sender"], "name", "sender", True), T(" 월세")]),
            ("발급일", [T("2026.05.02")]),
        ]
        if p["layout"] == "inline":
            rows = [[(60, [T(f"{k}: "), *v])] for k, v in fields]
        else:  # 항목명과 값이 다른 칸
            rows = [[(60, [T(k)]), (200, v)] for k, v in fields]
        pages.append(PageSpec("계좌이체 확인증", rows, footer="고객센터 1599-8000  |  본 확인증은 거래 사실 확인용입니다."))
    return pages


TRANSFERS = [
    dict(
        name="rent_transfer_a", layout="inline",
        sender="이서연", sender_bank="신한", sender_account="110-482-917305", sender_phone="010-4821-7730",
        recipient="박준호", recipient_bank="국민은행", recipient_account="123456-01-234567", rent=550000,
    ),
    dict(
        name="rent_transfer_b", layout="columns",
        sender="최민지", sender_bank="우리", sender_account="1002-731-845092", sender_phone="010 9183 2264",
        recipient="정다은", recipient_bank="하나은행", recipient_account="352-910384-55107", rent=480000,
    ),
]

# ---------------------------------------------------------------- 임대차계약서
# 정책: 이름·주민번호(13자리)·전화·계좌는 모두 가림. 주소는 시·구까지만 남기고 도로명·번지·동·호·층은 가림.


def lease_pages(p: dict) -> list[PageSpec]:
    L = 50
    rows: list[Row] = [
        [(L, [T("임대인과 임차인 쌍방은 아래 표시 주택에 관하여 다음 계약 내용과 같이 임대차계약을 체결한다.")])],
        [(L, [T("[부동산의 표시]")])],
        [(L, [T(f"소재지: 서울특별시 {p['gu']} "), P(p["road"], "address_detail", None, True), T(" "),
              P(p["bunji"], "address_detail", None, True),
              T(", "), P(p["dongho"], "address_detail", None, True)])],
        [(L, [T("[계약 내용]")])],
        [(L, [T(f"보증금: 금 {p['deposit_kor']}원정 (₩{p['deposit']:,})")])],
        [(L, [T(f"차임(월세): 금 {p['rent_kor']}원정 (₩{p['rent']:,}) 매월 25일 지불")])],
        [(L, [T("계약기간: 2026년 01월 15일부터 2028년 01월 14일까지")])],
        [(L, [T("[특약사항]")])],
        [(L, [T("1. 임차인은 매월 25일 차임을 임대인 명의 계좌(국민 "),
              P(p["lessor_account"], "account", None, True), T(")로 이체한다.")])],
        [(L, [T("2. 관리비는 별도이며, 문의는 관리인 "), P(p["manager"], "name", None, True),
              T("("), P(p["manager_phone"], "phone", None, True), T(")에게 한다.")])],
        [(L, [T("3. 계약 만료 시 "), P(p["lessee"], "name", "lessee", True), T("은 원상복구 의무를 진다.")])],
        [(L, [T("계약일: 2026년 01월 10일")])],
        [(L, [T("임대인")]), (110, [T(f"주소: 서울특별시 {p['lessor_gu']} "),
                                    P(p["lessor_road"], "address_detail", None, True), T(" "),
                                    P(p["lessor_bunji"], "address_detail", None, True), T(", "),
                                    P(p["lessor_floor"], "address_detail", None, True)])],
        [(110, [T("주민등록번호: "), P(p["lessor_rrn"], "rrn", None, True)]),
         (290, [T("전화: "), P(p["lessor_phone"], "phone", None, True)]),
         (430, [T("성명: "), P(p["lessor"], "name", "lessor", True), T(" (인)")])],
        [(L, [T("임차인")]), (110, [T(f"주소: 서울특별시 {p['gu']} "),
                                    P(p["road"], "address_detail", None, True), T(" "),
                                    P(p["bunji"], "address_detail", None, True), T(", "),
                                    P(p["dongho"], "address_detail", None, True)])],
        [(110, [T("주민등록번호: "), P(p["lessee_rrn"], "rrn", None, True)]),
         (290, [T("전화: "), P(p["lessee_phone"], "phone", None, True)]),
         (430, [T("성명: "), P(p["lessee"], "name", "lessee", True), T(" (인)")])],
        [(L, [T("개업공인중개사")]), (130, [T(f"사무소명칭: {p['agency']}")]),
         (330, [T("대표 "), P(p["agent"], "name", None, True)]),
         (420, [T("전화: "), P(p["agent_phone"], "phone", None, True)])],
    ]
    return [PageSpec("주택임대차계약서", rows, size=9.5, gap=34)]


LEASES = [
    dict(
        name="lease_contract_a", gu="마포구", road="월드컵로", bunji="123-4", dongho="101동 1203호",
        deposit=10_000_000, deposit_kor="일천만", rent=550_000, rent_kor="오십오만",
        lessor="박준호", lessor_rrn="750315-1234567", lessor_phone="010-2345-6789",
        lessor_gu="서초구", lessor_road="반포대로", lessor_bunji="45", lessor_floor="3층",
        lessor_account="123456-01-234567",
        lessee="이서연", lessee_rrn="990101-2345678", lessee_phone="010-4821-7730",
        manager="윤재석", manager_phone="010-7788-9900",
        agency="행복공인중개사사무소", agent="김민수", agent_phone="02-333-4444",
    ),
    dict(
        name="lease_contract_b", gu="관악구", road="봉천로", bunji="56-12", dongho="202동 304호",
        deposit=5_000_000, deposit_kor="오백만", rent=480_000, rent_kor="사십팔만",
        lessor="정다은", lessor_rrn="680907-2456789", lessor_phone="010-5512-3390",
        lessor_gu="동작구", lessor_road="상도로", lessor_bunji="210", lessor_floor="2층",
        lessor_account="352-910384-55107",
        lessee="최민지", lessee_rrn="000214-4123456", lessee_phone="010-9183-2264",
        manager="한승우", manager_phone="010-3141-5926",
        agency="봉천중앙공인중개사", agent="오세라", agent_phone="02-877-1234",
    ),
]

# ---------------------------------------------------------------- 가족관계증명서(상세)
# 정책: 성명·출생연월일·주민번호(13자리)·등록기준지 도로명·번지는 가림. 발급일·관계는 남김.


def family_pages(p: dict) -> list[PageSpec]:
    cols = [50, 110, 190, 330, 470]
    rows: list[Row] = [
        [(50, [T("등록기준지: 서울특별시 종로구 "), P("세종대로", "address_detail", None, True), T(" "),
               P(p["base_no"], "address_detail", None, True)])],
        [(x, [T(h)]) for x, h in zip(cols, ["구분", "성명", "출생연월일", "주민등록번호", "성별"])],
    ]
    for rel, name, rrn, sex in p["members"]:
        birth = f"{'19' if rrn[7] in '12' else '20'}{rrn[:2]}년 {rrn[2:4]}월 {rrn[4:6]}일"
        rows.append([
            (cols[0], [T(rel)]), (cols[1], [P(name, "name", None, True)]), (cols[2], [P(birth, "birth", None, True)]),
            (cols[3], [P(rrn, "rrn", None, True)]), (cols[4], [T(sex)]),
        ])
    rows += [
        [(50, [T("위 가족관계증명서(상세)는 가족관계등록부의 기록사항과 틀림없음을 증명합니다.")])],
        [(50, [T("발급일: 2026년 05월 02일")])],
        [(50, [T("신청인: "), P(p["members"][0][1], "name", None, True)])],
    ]
    return [PageSpec("가족관계증명서(상세)", rows, size=10.5, gap=34, footer="서울특별시 종로구청장")]


FAMILIES = [
    dict(name="family_relation_a", base_no="209", members=[
        ("본인", "이서연", "990101-2345678", "여"),
        ("부", "이정훈", "680512-1234567", "남"),
        ("모", "김미경", "700820-2345678", "여"),
    ]),
    dict(name="family_relation_b", base_no="17-3", members=[
        ("본인", "최민지", "000214-4123456", "여"),
        ("부", "최동현", "720305-1567890", "남"),
        ("모", "서윤아", "741118-2678901", "여"),
        ("자녀", "최하준", "250601-3123456", "남"),
    ]),
]

# ---------------------------------------------------------------- 렌더링


def write_text(page: pymupdf.Page, x: float, y: float, text: str, size: float, font_file: str = FONT_FILE) -> float:
    """baseline (x, y)에 글자를 쓰고 끝 x 좌표를 돌려준다."""
    font = FONT if font_file == FONT_FILE else pymupdf.Font(fontfile=font_file)
    page.insert_text((x, y), text, fontname=Path(font_file).stem, fontfile=font_file, fontsize=size)
    return x + font.text_length(text, fontsize=size)


def text_bbox(x0: float, x1: float, y: float, size: float, font: pymupdf.Font = FONT) -> list[float]:
    return [round(x0, 2), round(y - font.ascender * size, 2), round(x1, 2), round(y - font.descender * size, 2)]


def make_pdf(pages: list[PageSpec], path: Path, hand_font: str | None = None) -> list[LabelItem]:
    """hand_font를 주면 이름 값을 그 폰트(손글씨체)로, 1.8배 크기로 쓴다 (손글씨체는 글자가 작게 그려짐)."""
    labels: list[LabelItem] = []
    doc = pymupdf.open()
    for page_no, spec in enumerate(pages, start=1):
        page = doc.new_page(width=595, height=842)
        write_text(page, 50, 80, spec.title, 20)
        y = 140
        for row in spec.rows:
            for x, segs in row:
                for text, meta in segs:
                    hand = bool(hand_font and meta and meta[0] == "name")
                    size = spec.size * 1.8 if hand else spec.size
                    x_end = write_text(page, x, y, text, size, hand_font if hand else FONT_FILE)
                    if meta:
                        font = pymupdf.Font(fontfile=hand_font) if hand else FONT
                        labels.append(LabelItem(page_no, text_bbox(x, x_end, y, size, font), text, *meta))
                    x = x_end
            y += spec.gap
        if spec.footer:
            write_text(page, 50, 790, spec.footer, spec.size)
    doc.save(path)
    doc.close()
    return labels


def make_scan_pdf(src: Path, dst: Path, dpi: int = 150) -> None:
    with pymupdf.open(src) as pdf, pymupdf.open() as out:
        for page in pdf:
            pix = page.get_pixmap(dpi=dpi)
            new = out.new_page(width=page.rect.width, height=page.rect.height)
            new.insert_image(new.rect, stream=pix.tobytes("png"))
        out.save(dst)


def make_photo(src: Path, dst: Path, dpi: int = 200, seed: int = 0) -> float:
    with pymupdf.open(src) as pdf:
        pix = pdf[0].get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).filter(ImageFilter.GaussianBlur(0.8))
    arr = np.asarray(img).astype(np.int16)
    rng = np.random.default_rng(seed)
    arr = np.clip(arr + rng.normal(0, 8, arr.shape) - 12, 0, 255).astype(np.uint8)  # 잡음 + 약간 어둡게
    Image.fromarray(arr).save(dst)
    return dpi / 72


def save_labels(path: Path, doc_type: str, file: str, coord: str, items: list[LabelItem]) -> None:
    data = {"doc_type": doc_type, "file": file, "coord": coord, "items": [asdict(i) for i in items]}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def build(name: str, doc_type: str, pages: list[PageSpec], seed: int) -> None:
    labels = make_pdf(pages, OUT / f"{name}.pdf")
    save_labels(OUT / f"{name}.labels.json", doc_type, f"{name}.pdf", "pt", labels)

    make_scan_pdf(OUT / f"{name}.pdf", OUT / f"{name}_scan.pdf")
    save_labels(OUT / f"{name}_scan.labels.json", doc_type, f"{name}_scan.pdf", "pt", labels)

    scale = make_photo(OUT / f"{name}.pdf", OUT / f"{name}_photo.png", seed=seed)
    photo_labels = [
        LabelItem(1, [round(v * scale, 1) for v in l.bbox], l.text, l.category, l.role, l.should_mask)
        for l in labels if l.page == 1
    ]
    save_labels(OUT / f"{name}_photo.labels.json", doc_type, f"{name}_photo.png", "px", photo_labels)
    print(f"{name}: 라벨 {len(labels)}개 (가릴 것 {sum(l.should_mask for l in labels)}개)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seed = 0
    for doc_type, specs, pages_fn in [
        ("rent_transfer", TRANSFERS, transfer_pages),
        ("lease_contract", LEASES, lease_pages),
        ("family_relation", FAMILIES, family_pages),
    ]:
        for p in specs:
            build(p["name"], doc_type, pages_fn(p), seed)
            seed += 1


if __name__ == "__main__":
    main()
