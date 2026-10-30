"""1-5 마스킹 평가: tests/fixtures/*.labels.json 정답과 비교한다.

지표
  - 가릴 항목 재현율 (category별): 정답 박스의 90% 이상이 마스킹 박스로 덮였는가
  - keep 오마스킹: 남겨야 할 항목이 10% 넘게 덮였는가 (목표 0건)
  - 텍스트 층 잔존 (텍스트 PDF): 가린 값이 마스킹본 텍스트에서 실제로 사라졌는가
  - 정답 밖 마스킹: 어떤 정답과도 겹치지 않는 마스킹 박스 (오탐 후보)

실행: uv run python scripts/eval_masking.py [파일 이름 일부 ...]
결과 미리보기: data/outputs/eval/{fixture}/
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.common.types import BBox  # noqa: E402
from app.masking.pipeline import mask_document  # noqa: E402
from app.masking.render import padded  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
OUT = ROOT / "data" / "outputs" / "eval"


def glyph_band(b: BBox) -> BBox:
    """정답 박스는 폰트 ascender~descender 높이라 위아래가 빈 공간이다. 글자 잉크가 있는 세로 중앙 60%만 본다."""
    x0, y0, x1, y1 = b
    h = y1 - y0
    return (x0, y0 + h * 0.2, x1, y1 - h * 0.2)


def apply(h: np.ndarray | None, x: float, y: float) -> tuple[float, float]:
    if h is None:
        return x, y
    v = h @ np.array([x, y, 1.0])
    return v[0] / v[2], v[1] / v[2]


def coverage(target: BBox, boxes: list[BBox], h: np.ndarray | None = None) -> float:
    """target 면적 중 boxes로 덮인 비율 (격자 샘플링 근사). h가 있으면 target 점을 h로 옮겨서 본다."""
    x0, y0, x1, y1 = target
    n, hit = 20, 0
    for i in range(n):
        for j in range(n):
            x, y = apply(h, x0 + (x1 - x0) * (i + 0.5) / n, y0 + (y1 - y0) * (j + 0.5) / n)
            hit += any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes)
    return hit / (n * n)


def mapped_bbox(b: BBox, h: np.ndarray | None) -> BBox:
    pts = [apply(h, x, y) for x in (b[0], b[2]) for y in (b[1], b[3])]
    return (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))


def evaluate(labels_path: Path) -> dict:
    spec = json.loads(labels_path.read_text(encoding="utf-8"))
    src = FIXTURES / spec["file"]
    result = mask_document(src, spec["doc_type"], OUT / src.stem)
    # 라벨 좌표 → 마스킹본 좌표: 서류 변형(transform) 다음에 파이프라인이 한 보정(기울기 보정 등)
    fixture_h = np.array(spec["transform"]) if "transform" in spec else None

    def to_output(page: int) -> np.ndarray | None:
        pipeline_h = result.page_transforms.get(page)
        if fixture_h is None:
            return pipeline_h
        return fixture_h if pipeline_h is None else pipeline_h @ fixture_h

    source = {p.index: p.source for p in result.document.pages}
    masks: dict[int, list[BBox]] = defaultdict(list)
    for d in result.detections:
        if d.action == "mask":
            masks[d.page].append(padded(d.bbox, source[d.page]))

    rows, misses, wrong, leaked = [], [], [], []
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # category → [가린 수, 전체]
    masked_text = ""
    if src.suffix == ".pdf":
        with pymupdf.open(result.masked_path) as doc:
            masked_text = "\n".join(p.get_text() for p in doc)

    for item in spec["items"]:
        cov = coverage(glyph_band(tuple(item["bbox"])), masks[item["page"]], to_output(item["page"]))
        if item["should_mask"]:
            key = item["category"]
            stats[key][1] += 1
            if cov >= 0.9:
                stats[key][0] += 1
            else:
                misses.append(f"p{item['page']} {item['category']}/{item['role']} '{item['text']}' 덮임 {cov:.0%}")
            if masked_text and item["text"] in masked_text:
                leaked.append(f"p{item['page']} '{item['text']}'")
        elif cov > 0.1:
            wrong.append(f"p{item['page']} {item['category']}/{item['role']} '{item['text']}' 덮임 {cov:.0%}")

    extra = []
    for page, boxes in masks.items():
        gold = [mapped_bbox(tuple(i["bbox"]), to_output(page)) for i in spec["items"] if i["page"] == page]
        for b in boxes:
            if all(coverage(b, [g]) < 0.3 for g in gold):
                det = next(d for d in result.detections if d.page == page and padded(d.bbox, source[page]) == b)
                extra.append(f"p{page} {det.category} '{det.text}' ({det.detector})")

    return dict(
        name=src.name, stats=stats, misses=misses, wrong=wrong, leaked=leaked, extra=extra,
        recheck=result.recheck_passed, residual=[f"{r.category} '{r.text}'" for r in result.residual],
        timing=result.timing_ms, pages=len(result.document.pages),
        sources=sorted({p.source for p in result.document.pages}),
    )


def main() -> None:
    filters = sys.argv[1:]
    all_paths = sorted(FIXTURES.glob("*.labels.json")) + sorted(FIXTURES.glob("hard/*.labels.json"))
    paths = [p for p in all_paths if not filters or any(f in str(p.relative_to(FIXTURES)) for f in filters)]
    total: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    n_wrong = n_leak = n_extra = 0
    print(f"{'파일':<30} {'경로':<8} {'쪽':>2}  {'재현율':<38} {'오마스킹':>4} {'잔존':>4} {'재확인':<6} 시간(ms)")
    for path in paths:
        r = evaluate(path)
        for k, (a, b) in r["stats"].items():
            total[k][0] += a
            total[k][1] += b
        n_wrong += len(r["wrong"])
        n_leak += len(r["leaked"])
        n_extra += len(r["extra"])
        recall = " ".join(f"{k}={a}/{b}" for k, (a, b) in sorted(r["stats"].items()))
        print(
            f"{r['name']:<30} {'/'.join(r['sources']):<8} {r['pages']:>2}  {recall:<38} {len(r['wrong']):>4} "
            f"{len(r['leaked']):>4} {'OK' if r['recheck'] else 'FAIL':<6} {r['timing']}"
        )
        for label, items in [("놓침", r["misses"]), ("오마스킹", r["wrong"]), ("텍스트 잔존", r["leaked"]),
                             ("정답 밖 마스킹", r["extra"]), ("재확인 잔여", r["residual"])]:
            for it in items:
                print(f"    - {label}: {it}")
    print("\n합계 재현율: " + ", ".join(f"{k} {a}/{b} ({a / b:.0%})" for k, (a, b) in sorted(total.items())))
    print(f"keep 오마스킹 {n_wrong}건 · 텍스트 층 잔존 {n_leak}건 · 정답 밖 마스킹 {n_extra}건")


if __name__ == "__main__":
    main()
