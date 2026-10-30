"""1-4 NER 후보 비교: 합성 서류의 이름(정답 라벨의 name 항목)을 각 모델이 얼마나 찾는지.

정책과 무관하게 '이름을 찾았는가'만 본다. 텍스트 PDF와 사진(OCR) 두 경로로 측정한다.
  - 재현율: 정답 이름 중 NER이 같은 위치에서 찾은 비율
  - 오탐: 정답 이름과 겹치지 않는 NER 이름 (일반 단어를 이름으로 잡은 것)
실행: uv run python scripts/compare_ner.py
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.common.parse import load_document  # noqa: E402
from app.masking import detect_ner  # noqa: E402
from app.masking.merge import overlap_ratio  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
CANDIDATES = [
    "soddokayo/klue-roberta-large-klue-ner",
    "bespin-global/klue-roberta-base-ner",
    "yongsun-yoon/klue-roberta-small-ner",
    "vmaca123/korean-pii-ner-v3",
]


def load_cases() -> list[tuple[str, list, list[dict]]]:
    cases = []
    for path in sorted(FIXTURES.glob("*.labels.json")):
        if "_scan" in path.name:  # 스캔본은 사진과 같은 OCR 경로라 생략
            continue
        spec = json.loads(path.read_text(encoding="utf-8"))
        doc = load_document(FIXTURES / spec["file"])
        names = [i for i in spec["items"] if i["category"] == "name"]
        cases.append((spec["file"], doc.lines, names))
    return cases


def main() -> None:
    cases = load_cases()
    print(f"서류 {len(cases)}개, 정답 이름 {sum(len(n) for _, _, n in cases)}개\n")
    for model in CANDIDATES:
        t = time.perf_counter()
        detect_ner.get_pipeline(model)
        load_s = time.perf_counter() - t
        hit = total = 0
        fps, misses = [], []
        t = time.perf_counter()
        for file, lines, names in cases:
            found = detect_ner.detect(lines, model=model)
            for n in names:
                total += 1
                if any(f.page == n["page"] and overlap_ratio(f.bbox, tuple(n["bbox"])) > 0.5 for f in found):
                    hit += 1
                else:
                    misses.append(f"{file}:{n['text']}")
            for f in found:
                if not any(f.page == n["page"] and overlap_ratio(f.bbox, tuple(n["bbox"])) > 0.3 for n in names):
                    fps.append(f"{file}:{f.text}({f.confidence:.2f})")
        run_ms = (time.perf_counter() - t) * 1000 / len(cases)
        print(f"== {model}")
        print(f"   재현율 {hit}/{total} ({hit / total:.0%}) · 오탐 {len(fps)}개 · 로딩 {load_s:.1f}s · 서류당 {run_ms:.0f}ms")
        if misses:
            print(f"   놓침: {', '.join(misses)}")
        if fps:
            print(f"   오탐: {', '.join(fps)}")


if __name__ == "__main__":
    main()
