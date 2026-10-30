"""1-5 어려운 케이스: 실제 휴대폰 사진에 가까운 변형을 준 합성 서류 (가짜 개인정보).

기존 텍스트 PDF 1쪽을 200dpi로 렌더링한 뒤 회전·원근·그림자·저해상도·흔들림·도장·손글씨를 적용한다.
라벨은 원래 PDF 좌표(pt) 그대로 두고, pt → 변형된 이미지 픽셀로 가는 3x3 행렬(transform)을 함께 저장한다.
평가 스크립트는 정답 박스 안의 점들을 이 행렬로 옮겨 마스킹 박스에 들어가는지 본다.

실행: uv run python scripts/make_hard_fixtures.py  (먼저 make_fixtures.py로 기본 서류 생성)
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_fixtures as mf  # noqa: E402

BASE = ROOT / "tests" / "fixtures"
OUT = BASE / "hard"
DPI = 200
BACKDROP = (196, 186, 170)  # 책상 색
HAND_FONT = "C:/Windows/Fonts/HMKMAMI.TTF"  # 휴먼아미체 (손글씨 느낌)


def render(pdf: Path, dpi: int = DPI) -> np.ndarray:
    with pymupdf.open(pdf) as doc:
        pix = doc[0].get_pixmap(dpi=dpi)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def rotation(w: int, h: int, angle: float, margin: int = 60) -> tuple[np.ndarray, tuple[int, int]]:
    """캔버스를 넓혀 잘리지 않게 회전하는 3x3 행렬과 새 크기. angle>0 이면 반시계."""
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(w * cos + h * sin) + 2 * margin, int(w * sin + h * cos) + 2 * margin
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return np.vstack([m, [0, 0, 1]]), (nw, nh)


def perspective(w: int, h: int, top_inset: float, margin: int = 80) -> tuple[np.ndarray, tuple[int, int]]:
    """아래에서 비스듬히 찍은 것처럼 위쪽이 좁아지는 원근 변형."""
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dx = w * top_inset
    dst = np.float32([[dx, h * 0.03], [w - dx, 0], [w, h], [0, h * 0.98]]) + margin
    return cv2.getPerspectiveTransform(src, dst), (w + 2 * margin, h + 2 * margin)


def warp(img: np.ndarray, m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.warpPerspective(img, m, size, flags=cv2.INTER_LINEAR, borderValue=BACKDROP)


def shadow(img: np.ndarray, seed: int) -> np.ndarray:
    """한쪽이 어두운 조명 + 손·휴대폰 그림자 얼룩."""
    h, w = img.shape[:2]
    light = np.tile(np.linspace(0.45, 1.05, w), (h, 1))
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = rng.uniform(0.5, 0.8) * w, rng.uniform(0.6, 0.9) * h
    blob = np.exp(-(((xx - cx) / (w * 0.25)) ** 2 + ((yy - cy) / (h * 0.2)) ** 2))
    light = light * (1 - 0.35 * blob)
    return np.clip(img * light[..., None], 0, 255).astype(np.uint8)


def noise(img: np.ndarray, sd: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.int16) + rng.normal(0, sd, img.shape), 0, 255).astype(np.uint8)


def motion_blur(img: np.ndarray, k: int) -> np.ndarray:
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1 / k
    return cv2.filter2D(img, -1, kernel)


def low_res_jpeg(img: np.ndarray, dpi: int, quality: int) -> tuple[np.ndarray, float]:
    scale = dpi / DPI
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), scale


def stamp(img: np.ndarray, center: tuple[float, float], radius: float, text: str) -> np.ndarray:
    """빨간 인감 도장을 반투명하게 찍는다."""
    base = Image.fromarray(img).convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = center
    color = (200, 30, 40, 170)
    d.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=color, width=max(3, int(radius * 0.1)))
    font = ImageFont.truetype("C:/Windows/Fonts/batang.ttc", int(radius * 0.7))
    for i, ch in enumerate(text[:2]):  # 세로 두 글자
        d.text((cx, cy - radius * 0.38 + i * radius * 0.76), ch, fill=color, font=font, anchor="mm")
    return np.array(Image.alpha_composite(base, layer).convert("RGB"))


def save(name: str, img: np.ndarray, transform: np.ndarray, doc_type: str, items: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(OUT / f"{name}.png")
    labels = {
        "doc_type": doc_type, "file": f"hard/{name}.png", "coord": "pt",
        "transform": transform.tolist(), "items": [i for i in items if i["page"] == 1],
    }
    (OUT / f"{name}.labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{name}: {img.shape[1]}x{img.shape[0]}, 라벨 {len(labels['items'])}개")


def base_items(stem: str) -> list[dict]:
    return json.loads((BASE / f"{stem}.labels.json").read_text(encoding="utf-8"))["items"]


def main() -> None:
    S = np.diag([DPI / 72, DPI / 72, 1.0])  # pt → 200dpi 픽셀

    def rotated(stem, doc_type, name, angle, seed, items=None, img=None):
        img = render(BASE / f"{stem}.pdf") if img is None else img
        m, size = rotation(img.shape[1], img.shape[0], angle)
        out = noise(cv2.GaussianBlur(warp(img, m, size), (3, 3), 0), 6, seed)
        save(name, out, m @ S, doc_type, items or base_items(stem))

    rotated("lease_contract_a", "lease_contract", "rot_p3_lease", 3, 1)
    rotated("rent_transfer_a", "rent_transfer", "rot_m8_transfer", -8, 2)
    rotated("family_relation_a", "family_relation", "rot90_family", -90, 3)

    img = render(BASE / "lease_contract_b.pdf")
    m1, size1 = perspective(img.shape[1], img.shape[0], 0.06)
    m2, size2 = rotation(*size1, 2, margin=20)
    out = noise(warp(img, m2 @ m1, size2), 6, 4)
    save("persp_lease", out, m2 @ m1 @ S, "lease_contract", base_items("lease_contract_b"))

    img = render(BASE / "family_relation_b.pdf")
    save("shadow_family", noise(shadow(img, 5), 7, 5), S, "family_relation", base_items("family_relation_b"))

    img, scale = low_res_jpeg(render(BASE / "lease_contract_a.pdf"), dpi=110, quality=30)
    save("lowres_jpeg_lease", img, np.diag([scale, scale, 1.0]) @ S, "lease_contract", base_items("lease_contract_a"))

    img = noise(motion_blur(render(BASE / "rent_transfer_b.pdf"), 7), 8, 6)
    save("motion_transfer", img, S, "rent_transfer", base_items("rent_transfer_b"))

    # 도장: 임대인 이름 오른쪽 "(인)" 위에 찍되 이름 끝 글자에 겹치게
    items = base_items("lease_contract_a")
    lessor = next(i for i in items if i["role"] == "lessor")
    x0, y0, x1, y1 = (v * DPI / 72 for v in lessor["bbox"])
    img = stamp(render(BASE / "lease_contract_a.pdf"), (x1 + (y1 - y0) * 0.9, (y0 + y1) / 2), (y1 - y0) * 1.3, "박준")
    save("stamp_lease", noise(img, 5, 7), S, "lease_contract", items)

    # 손글씨 이름: 이름 값만 손글씨체로 다시 만든 계약서 + 1.5° 기울기
    hand_pdf = OUT / "_hand_lease.pdf"
    OUT.mkdir(parents=True, exist_ok=True)
    hand_labels = mf.make_pdf(mf.lease_pages(mf.LEASES[1]), hand_pdf, hand_font=HAND_FONT)
    hand_items = [vars(l) for l in hand_labels]
    rotated("_hand_lease", "lease_contract", "hand_lease", 1.5, 8, items=hand_items, img=render(hand_pdf))
    hand_pdf.unlink()


if __name__ == "__main__":
    main()
