"""2-c AI 탐지: 라벨 없는 이름(특약 문장, 서명란 등)을 한국어 NER 모델로 찾는다.

쪽 단위로 줄을 이어 붙여 모델에 넣고, 모델이 돌려준 글자 위치를 다시 줄·글자 좌표로 되돌린다.
모델은 NER_MODEL 환경변수로 바꿀 수 있다 (후보 비교: scripts/compare_ner.py).
"""

import os
import re
from functools import lru_cache

from app.common.types import Detection, Line

DEFAULT_MODEL = "yongsun-yoon/klue-roberta-small-ner"  # 1-4 비교에서 재현율·속도 최고 (scripts/compare_ner.py)
NAME_TAGS = {"PS", "PER", "NAME"}  # KLUE는 PS, PII 모델은 NAME
MIN_SCORE = 0.5
HANGUL_NAME_RE = re.compile(r"^[가-힣]{2,5}$")
STOPWORDS = {"임대인", "임차인", "본인", "신청인", "관리인", "중개사", "대표"}


@lru_cache(maxsize=4)
def get_pipeline(model: str):
    import torch
    from transformers import pipeline

    return pipeline(
        "token-classification", model=model, aggregation_strategy="simple",
        device=0 if torch.cuda.is_available() else -1,
    )


def _page_texts(lines: list[Line]) -> dict[int, tuple[str, list[tuple[int, Line]]]]:
    """쪽별 (이어 붙인 텍스트, [(줄 시작 오프셋, 줄)])."""
    pages: dict[int, tuple[list[str], list[tuple[int, Line]]]] = {}
    for line in lines:
        parts, offsets = pages.setdefault(line.page, ([], []))
        start = sum(len(p) + 1 for p in parts)
        parts.append(line.text)
        offsets.append((start, line))
    return {p: ("\n".join(parts), offsets) for p, (parts, offsets) in pages.items()}


def detect(lines: list[Line], model: str | None = None) -> list[Detection]:
    model = model or os.environ.get("NER_MODEL", DEFAULT_MODEL)
    nlp = get_pipeline(model)
    found = []
    for page, (text, offsets) in _page_texts(lines).items():
        for ent in nlp(text):
            tag = ent["entity_group"].split("-")[-1]
            if tag not in NAME_TAGS or ent["score"] < MIN_SCORE:
                continue
            start, end = ent["start"], ent["end"]
            # 앞뒤 공백 제거
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            word = text[start:end]
            if not HANGUL_NAME_RE.match(word) or word in STOPWORDS:
                continue
            line_start, line = max((o for o in offsets if o[0] <= start), key=lambda o: o[0])
            s, e = start - line_start, end - line_start
            if e > len(line.text):  # 줄을 넘어가는 개체는 버린다
                continue
            bbox = line.span_bbox(s, e)
            if bbox is None:
                continue
            found.append(
                Detection(
                    id="", page=page, bbox=bbox, category="name", role=None, detector="ner",
                    confidence=round(float(ent["score"]) * line.score, 3), text=word,
                    reason=f"NER {tag} {ent['score']:.2f}",
                )
            )
    return found
