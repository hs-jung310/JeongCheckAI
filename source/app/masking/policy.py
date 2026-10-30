"""3 서류별 마스킹 정책: 탐지마다 mask / keep을 정한다 (config/masking_policy.yaml)."""

from functools import lru_cache
from pathlib import Path

import yaml

from app.common.types import Detection

POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "masking_policy.yaml"
DOC_TYPES = ("lease_contract", "rent_transfer", "family_relation", "admin_consent")


@lru_cache(maxsize=1)
def load_policy() -> dict:
    return yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))


def decide(doc_type: str, category: str, role: str | None) -> tuple[str, str]:
    """(action, reason)."""
    policy = load_policy()
    if doc_type not in DOC_TYPES:
        raise ValueError(f"unknown doc_type: {doc_type}")
    rules = policy.get(doc_type) or {}
    keys = ([f"{category}.{role}"] if role else []) + [category]
    for key in keys:
        for action in ("keep", "mask"):
            if key in (rules.get(action) or []):
                return action, f"{doc_type}: {key}"
    if category in (policy["common"].get("mask") or []):
        return "mask", f"공통: {category}"
    return policy["default"], "기본값 (정책에 없음)"


def apply(doc_type: str, detections: list[Detection]) -> list[Detection]:
    for d in detections:
        d.action, policy_reason = decide(doc_type, d.category, d.role)
        d.reason = f"{policy_reason}" + (f" · {d.reason}" if d.reason else "")
    return detections
