"""1-1 환경 확인: PaddleOCR 한국어 모델이 GPU에서 글자와 좌표(bbox)를 읽는지 확인한다.

합성 이미지(가짜 개인정보)를 만들어 OCR하고, 인식 결과 박스를 그린 이미지를 data/outputs/에 저장한다.
실행: uv run python scripts/check_ocr.py
"""

import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "outputs"
FONT_PATH = "C:/Windows/Fonts/malgun.ttf"

LINES = [
    "계좌이체 확인증",
    "보내는 분: 홍길동   출금계좌: 110-123-456789",
    "받는 분: 김임대   입금계좌: 1002-987-654321",
    "이체금액: 550,000원   이체일: 2026.03.25",
    "연락처: 010-1234-5678",
    "주민등록번호: 990101-1234567",
]


def make_sample(path: Path) -> None:
    img = Image.new("RGB", (1200, 520), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_PATH, 34)
    for i, line in enumerate(LINES):
        draw.text((60, 40 + i * 75), line, fill="black", font=font)
    img.save(path)


def main() -> None:
    from paddleocr import PaddleOCR

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample = OUT_DIR / "ocr_sample.png"
    make_sample(sample)

    start = time.perf_counter()
    ocr = PaddleOCR(
        lang="korean",
        device="gpu:0",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    print(f"모델 로딩 {time.perf_counter() - start:.1f}s")

    ocr.predict(str(sample))  # 첫 호출은 워밍업
    start = time.perf_counter()
    res = ocr.predict(str(sample))[0]
    print(f"OCR {time.perf_counter() - start:.3f}s")

    img = Image.open(sample)
    draw = ImageDraw.Draw(img)
    for text, score, box in zip(res["rec_texts"], res["rec_scores"], res["rec_boxes"]):
        x0, y0, x1, y1 = (int(v) for v in box)
        draw.rectangle((x0, y0, x1, y1), outline="red", width=2)
        print(f"{score:.3f}  {[x0, y0, x1, y1]}  {text}")
    img.save(OUT_DIR / "ocr_sample_boxes.png")
    print(f"저장: {OUT_DIR / 'ocr_sample_boxes.png'}")


if __name__ == "__main__":
    main()
