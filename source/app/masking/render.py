"""4 가림 처리. PDF는 redaction으로 텍스트 층·이미지 픽셀까지 지우고, 이미지는 검은 박스를 칠한다.

박스마다 무엇을 가렸는지 흰 글씨로 적는다 (app/common/mask_label.py).
겹친 박스는 합치지 않는다(합치면 그 사이 남겨야 할 글자까지 가려진다). 도장·서명처럼 큰 박스를 먼저, 글자 박스를
위에 그리고, 라벨은 나중 박스에 덮이지 않는 쪽에 적는다. 검증 단계는 검은 영역(모양 무관)마다 라벨을 모두 읽는다.
"""

from pathlib import Path

import pymupdf
from PIL import Image

from app.common import mask_label
from app.common.mask_label import MaskLabel
from app.common.types import BBox

PAD_PDF = 0.5  # pt, 텍스트 PDF 글자 박스는 정확하므로 조금만
PAD_OCR_RATIO = 0.15  # OCR 추정 박스는 글자 높이의 15%만큼 넓힌다

LabeledBox = tuple[BBox, MaskLabel]


def padded(bbox: BBox, source: str) -> BBox:
    x0, y0, x1, y1 = bbox
    pad = PAD_PDF if source == "pdf" else (y1 - y0) * PAD_OCR_RATIO
    return (x0 - pad, y0 - pad / 2, x1 + pad, y1 + pad / 2)


def _area(b: BBox) -> float:
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def _hits(a: BBox, b: BBox) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _free_area(box: BBox, covers: list[BBox]) -> BBox:
    """box 안에서 covers(위에 그릴 박스들)에 덮이지 않는 가장 넓은 띠 (위·아래·왼쪽·오른쪽)."""
    hit = [c for c in covers if _hits(box, c)]
    if not hit:
        return box
    x0, y0, x1, y1 = box
    cx0, cy0 = min(c[0] for c in hit), min(c[1] for c in hit)
    cx1, cy1 = max(c[2] for c in hit), max(c[3] for c in hit)
    candidates = [(x0, y0, x1, max(cy0, y0)), (x0, min(cy1, y1), x1, y1),
                  (x0, y0, max(cx0, x0), y1), (min(cx1, x1), y0, x1, y1)]
    best = max(candidates, key=_area)
    return best if _area(best) > 0 else box


def _inside_ratio(small: BBox, big: BBox) -> float:
    w = min(small[2], big[2]) - max(small[0], big[0])
    h = min(small[3], big[3]) - max(small[1], big[1])
    return w * h / _area(small) if w > 0 and h > 0 and _area(small) > 0 else 0.0


def layout(boxes: list[LabeledBox]) -> list[tuple[BBox, BBox, list[MaskLabel]]]:
    """(검게 칠할 박스, 라벨 적을 곳, 라벨들), 그리는 순서대로. 넓은 박스(도장·서명·긴 주소)를 먼저 칠한다.
    작은 박스가 큰 박스 안에 절반 넘게 들어가면(서명 밑의 이름) 따로 그리지 않고 큰 박스에 라벨을 함께 적는다
    — 따로 그리면 큰 박스의 라벨 자리가 좁아져 "임대인 서명"의 주인이 안 읽힌다."""
    ordered = sorted(boxes, key=lambda bl: -_area(bl[0]))
    groups: list[tuple[BBox, list[MaskLabel]]] = []
    for b, lab in ordered:
        host = next((i for i, (g, _) in enumerate(groups) if _inside_ratio(b, g) > 0.5), None)
        if host is None:
            groups.append((b, [lab]))
        else:
            g, labs = groups[host]
            groups[host] = ((min(g[0], b[0]), min(g[1], b[1]), max(g[2], b[2]), max(g[3], b[3])),
                            labs + ([lab] if lab not in labs else []))
    out = []
    for i, (b, labs) in enumerate(groups):
        known = [l for l in labs if l.category != "user"] or labs[:1]
        out.append((b, _free_area(b, [o for o, _ in groups[i + 1:]]), known))
    return out


def render(src: str | Path, dst: str | Path, boxes: dict[int, list[LabeledBox]], image=None) -> Path:
    """boxes: {page: [(bbox, 라벨), ...]} (이미 padding 적용된 좌표). image: 바로 세운 이미지가 있으면 원본 대신 그 위에 가린다."""
    src, dst = Path(src), Path(dst)
    if src.suffix.lower() == ".pdf":
        with pymupdf.open(src) as doc:
            for page_no, page_boxes in boxes.items():
                page = doc[page_no - 1]
                plan = layout(page_boxes)
                for b, _, _ in plan:
                    page.add_redact_annot(pymupdf.Rect(b), fill=(0, 0, 0))
                # 스캔본은 이미지 픽셀도 지워야 원본이 남지 않는다
                page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)
                # 라벨은 이미지로 얹는다 (텍스트 층에 넣으면 스캔본이 텍스트 PDF로 읽힌다)
                for _, area, lab in plan:
                    rect = pymupdf.Rect(area) & page.rect
                    if rect.is_empty or rect.width < 1 or rect.height < 1:
                        continue
                    page.insert_image(rect, stream=mask_label.labels_png(lab, rect.width, rect.height))
            doc.set_metadata({})
            doc.del_xml_metadata()
            doc.save(dst, garbage=4, deflate=True)
        return dst

    # convert/fromarray로 EXIF 등 메타데이터가 떨어진다
    img = Image.fromarray(image) if image is not None else Image.open(src).convert("RGB")
    plan = layout(boxes.get(1, []))

    def px(b: BBox) -> tuple[int, int, int, int]:
        return (max(int(round(b[0])), 0), max(int(round(b[1])), 0),
                min(int(round(b[2])), img.width), min(int(round(b[3])), img.height))

    for b, _, _ in plan:
        mask_label.draw(img, px(b), [])
    for _, area, labs in plan:
        mask_label.draw(img, px(area), labs)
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
