"""체크 명세 로드. 팀 검수 전에는 checks/drafts/, 검수본이 생기면 checks/를 쓴다 (CHECKS_DIR로 지정 가능)."""

import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def checks_dir() -> Path:
    if env := os.environ.get("CHECKS_DIR"):
        return ROOT / env
    published = ROOT / "checks"
    return published if any(published.glob("*.json")) else published / "drafts"


@lru_cache(maxsize=8)
def load(doc_type: str) -> dict:
    return json.loads((checks_dir() / f"{doc_type}.json").read_text(encoding="utf-8"))
