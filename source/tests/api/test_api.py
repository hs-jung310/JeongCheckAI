"""API 흐름 (명세 2.1): 마스킹 작업 → 확정 → 결과 1회 다운로드 / 검증 / 서류 간 대조 / 오류 형식.

검증 LLM은 부르지 않는다 — 필드 추출(extract.run)만 정답 필드로 바꿔 끼우고, 규칙·픽셀 판정·종합·인용은 실제로 돈다.
"""

import json
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.verify import extract

FIX = Path(__file__).resolve().parents[1] / "fixtures"
KEY = "test-key"
AUTH = {"Authorization": f"Bearer {KEY}"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    s = get_settings()
    s.api_key, s.tmp_dir, s.preload_models = KEY, tmp_path_factory.mktemp("tmp"), False
    from app.main import app

    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


def test_auth_and_error_format(client):
    r = client.get("/v1/checks/rent_transfer")
    assert r.status_code == 401 and r.json()["error"]["code"] == "UNAUTHORIZED"
    assert r.json()["error"]["request_id"] == r.headers["X-Request-Id"]
    r = client.get("/v1/checks/rent_transfer", headers={"Authorization": "Bearer 키".encode()})
    assert r.status_code == 401
    r = client.get("/v1/checks/nope", headers=AUTH)
    assert r.status_code == 400 and r.json()["error"]["code"] == "UNKNOWN_DOC_TYPE"
    r = client.get("/v1/checks/lease_contract", headers=AUTH)
    assert r.status_code == 200 and any(c["id"] == "lc_signatures" for c in r.json()["checks"])


def test_masking_job_flow(client):
    src = FIX / "lease_contract_a.pdf"  # verify/ 원본은 글꼴 전체를 넣어 26MB라 업로드 한도(20MB)에 걸린다
    with src.open("rb") as f:
        r = client.post("/v1/masking/jobs", headers=AUTH, files={"file": ("lease.pdf", f, "application/pdf")},
                        data={"doc_type": "lease_contract"})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["status"] == "masked" and job["recheck"]["passed"]
    assert all("text" not in d for d in job["detections"])  # 원문은 응답에 넣지 않는다
    jid = job["job_id"]
    assert client.get(job["pages"][0]["preview_url"], headers=AUTH).headers["content-type"] == "image/png"

    masked = [d["id"] for d in job["detections"] if d["action"] == "mask"]
    body = {"mask_detection_ids": masked, "user_boxes": [{"page": 1, "bbox": [50, 760, 150, 780]}]}
    r = client.post(f"/v1/masking/jobs/{jid}/finalize", headers=AUTH, json=body)
    assert r.status_code == 200, r.text
    assert client.post(f"/v1/masking/jobs/{jid}/finalize", headers=AUTH, json=body).json()["error"]["code"] == \
        "JOB_ALREADY_FINALIZED"
    folder = get_settings().tmp_dir / jid
    assert [p.name for p in folder.iterdir()] == ["final.pdf"]  # 원본·중간 결과는 확정 즉시 삭제

    r = client.get(f"/v1/masking/jobs/{jid}/result", headers=AUTH)
    assert r.status_code == 200 and r.content[:4] == b"%PDF"
    assert client.get(f"/v1/masking/jobs/{jid}/result", headers=AUTH).status_code == 404  # 1회 다운로드
    assert not folder.exists()


def test_unsupported_file(client):
    r = client.post("/v1/masking/jobs", headers=AUTH, files={"file": ("a.txt", b"hello", "text/plain")},
                    data={"doc_type": "lease_contract"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "UNSUPPORTED_FILE"


def _fake_extract(fixture: str):
    exp = json.loads((FIX / "verify" / fixture / "expected.json").read_text(encoding="utf-8"))

    def run(spec, doc):
        return extract.Extraction(True, "가족관계증명서", "", exp["fields"], set(exp["unknown"]), set(exp["masked"]))
    return run


def test_verification(client, monkeypatch):
    monkeypatch.setattr("app.verify.pipeline.extract.run", _fake_extract("fr_no_seal"))
    with (FIX / "verify" / "fr_no_seal" / "masked.pdf").open("rb") as f:
        r = client.post("/v1/verifications", headers=AUTH, files={"file": ("fr.pdf", f, "application/pdf")},
                        data={"doc_type": "family_relation"})
    assert r.status_code == 200, r.text
    v = r.json()
    checks = {c["id"]: c for c in v["checks"]}
    assert checks["fr_detail"]["status"] == "PASS"
    assert checks["fr_seal"]["status"] == "WARN" and checks["fr_seal"]["decided_by"] == "pixel"
    assert v["overall"] == "WARN" and v["overall_label"] == "살펴봐 주세요"
    assert checks["fr_seal"]["citations"][0]["clause_id"] == "faq:Q35"
    assert not list(get_settings().tmp_dir.glob("vf_*"))  # 검증 입력은 남기지 않는다


def test_cross_check(client):
    lease = json.loads((FIX / "verify" / "lc_march_start" / "expected.json").read_text(encoding="utf-8"))
    rt = json.loads((FIX / "verify" / "rt_apr_may" / "expected.json").read_text(encoding="utf-8"))
    body = {"documents": [{"doc_type": "lease_contract", "fields": lease["fields"]},
                          {"doc_type": "rent_transfer", "fields": rt["fields"]}]}
    r = client.post("/v1/verifications/cross-check", headers=AUTH, json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    checks = {c["id"]: c["status"] for c in out["checks"]}
    assert checks["x_months_since_contract"] == "PASS"
    assert out["overrides"] == [{"doc_type": "rent_transfer", "check_id": "rt_months", "status": "PASS",
                                 "reason": "계약 시작 이후 달의 이체 내역이 모두 있어요 (계약서와 대조)."}]
    assert checks["x_required_docs"] == "FAIL"  # 가족관계증명서·사전동의서가 없다


def test_sweep_keeps_folders_in_progress(tmp_path):
    from app.masking.jobs import JobStore

    jobs = JobStore(tmp_path, ttl_minutes=30)
    _, working = jobs.new_folder()  # 처리 중: 아직 add 전이라 메모리에 없다
    verifying = tmp_path / "vf_test"
    verifying.mkdir()
    jobs.sweep()
    assert working.exists() and verifying.exists()

    os.utime(working, (time.time() - 31 * 60, time.time() - 31 * 60))  # TTL이 지난 고아 폴더는 지운다
    jobs.sweep()
    assert not working.exists() and verifying.exists()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["dependencies"]["llm"]["provider"] in ("ollama", "openai")
