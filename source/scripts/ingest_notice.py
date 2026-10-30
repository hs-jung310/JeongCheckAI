"""2단계 P4: 공고문·별지 서식·FAQ → 조항 청크 → ChromaDB.

청크는 data/notice_chunks.json(체크 명세 작성·검수용)과 data/outputs/notice/chunks.md(사람이 읽는 용)로도 저장한다.
실행: uv run python scripts/ingest_notice.py
"""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag import store  # noqa: E402
from app.rag.embeddings import get_embedder  # noqa: E402
from app.rag.parse_notice import parse_faq, parse_forms, parse_notice  # noqa: E402

RAW = ROOT / "data" / "raw"
POLICY_ID = "seoul-youth-rent"
DOC_VERSION = "2026-1440"
SOURCES = {
    "notice": ("1. 26년 서울시 청년월세지원 모집 공고.pdf", "서울특별시 공고 제2026-1440호 2026년 서울시 청년월세지원 모집 공고", parse_notice),
    "form": ("2. 공고문 별지 참고서식.pdf", "2026년 서울시 청년월세지원 공고문 별지 참고서식", parse_forms),
    "faq": ("3. 2026 서울시 청년월세지원 FAQ게시.pdf", "2026년 서울시 청년월세지원 FAQ", parse_faq),
}


def main() -> None:
    chunks = []
    for key, (file, title, parse) in SOURCES.items():
        parsed = parse(RAW / file, title)
        print(f"{key}: {file} → 청크 {len(parsed)}개")
        chunks += parsed

    ids = [c.id for c in chunks]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"중복 청크 ID: {dup}")

    (ROOT / "data" / "notice_chunks.json").write_text(
        json.dumps([asdict(c) | {"heading": c.heading} for c in chunks], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    md = ROOT / "data" / "outputs" / "notice" / "chunks.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(
        "\n\n".join(f"## `{c.id}` (p{c.page})\n**{c.heading}**\n\n```\n{c.text}\n```" for c in chunks), encoding="utf-8"
    )

    t = time.perf_counter()
    n = store.upsert(chunks, POLICY_ID, DOC_VERSION, {k: v[0] for k, v in SOURCES.items()})
    print(f"ChromaDB {store.COLLECTION}: {n}개 저장 ({get_embedder().name}, {time.perf_counter() - t:.1f}s)")


if __name__ == "__main__":
    main()
