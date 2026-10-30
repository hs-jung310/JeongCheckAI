"""4 가림 처리. PDF는 redaction으로 텍스트 층·이미지 픽셀까지 지우고, 이미지는 검은 박스를 칠한다."""

from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from app.common.types import BBox

PAD_PDF = 0.5  # pt, 텍스트 PDF 글자 박스는 정확하므로 조금만
PAD_OCR_RATIO = 0.15  # OCR 추정 박스는 글자 높이의 15%만큼 넓힌다


def padded(bbox: BBox, source: str) -> BBox:
    x0, y0, x1, y1 = bbox
    pad = PAD_PDF if source == "pdf" else (y1 - y0) * PAD_OCR_RATIO
    return (x0 - pad, y0 - pad / 2, x1 + pad, y1 + pad / 2)


def render(src: str | Path, dst: str | Path, boxes: dict[int, list[BBox]], image=None) -> Path:
    """boxes: {page: [bbox, ...]} (이미 padding 적용된 좌표). image: 바로 세운 이미지가 있으면 원본 대신 그 위에 가린다."""
    src, dst = Path(src), Path(dst)
    if src.suffix.lower() == ".pdf":
        with pymupdf.open(src) as doc:
            for page_no, page_boxes in boxes.items():
                page = doc[page_no - 1]
                for b in page_boxes:
                    page.add_redact_annot(pymupdf.Rect(b), fill=(0, 0, 0))
                # 스캔본은 이미지 픽셀도 지워야 원본이 남지 않는다
                page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)
            doc.set_metadata({})
            doc.del_xml_metadata()
            doc.save(dst, garbage=4, deflate=True)
        return dst

    # convert/fromarray로 EXIF 등 메타데이터가 떨어진다
    img = Image.fromarray(image) if image is not None else Image.open(src).convert("RGB")
    draw = ImageDraw.Draw(img)
    for b in boxes.get(1, []):
        draw.rectangle(b, fill="black")
    img.save(dst, format="PNG")
    return dst


def previews(masked: str | Path, out_dir: str | Path, dpi: int = 110) -> list[Path]:
    masked, out_dir = Path(masked), Path(out_dir)
    if masked.suffix.lower() != ".pdf":
        return [masked]
    paths = []
    with pymupdf.open(masked) as doc:
        for i, page in enumerate(doc, start=1):
            p = out_dir / f"preview_p{i}.png"
            page.get_pixmap(dpi=dpi).save(p)
            paths.append(p)
    return paths
