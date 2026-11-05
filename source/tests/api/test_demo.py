"""시연 영상용 데모 모드 (app/demo.py): 시연 파일이면 미리 만든 마스킹·검증 결과, 아니면 평소 처리."""

import hashlib
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import demo
from app.config import get_settings

KEY = "test-key"
AUTH = {"Authorization": f"Bearer {KEY}"}
DEMO = demo.ROOT / "family_relation"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    s = get_settings()
    s.api_key, s.tmp_dir, s.preload_models = KEY, tmp_path_factory.mktemp("tmp"), False
    from app.main import app

    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


@pytest.fixture
def original(tmp_path, monkeypatch) -> bytes:
    """시연 원본 대신 임시 PDF를 시연 파일로 등록한다 (실제 원본은 저장소에 없다)."""
    path = tmp_path / "demo.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "demo")
        pdf.save(path)
    data = path.read_bytes()
    masked = hashlib.sha256((DEMO / "masked.pdf").read_bytes()).hexdigest()
    hashes = {"original": hashlib.sha256(data).hexdigest(), "masked": masked}
    monkeypatch.setattr(demo, "_hashes", lambda doc_type: hashes if doc_type == "family_relation" else {})
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("DEMO_DELAY_S", "0")
    return data


def test_demo_masking_and_verification_flow(client, original):
    r = client.post("/v1/masking/jobs", headers=AUTH, files={"file": ("f.pdf", original, "application/pdf")},
                    data={"doc_type": "family_relation"})
    assert r.status_code == 200, r.text
    job = r.json()
    assert len(job["detections"]) == 17 and all("label" not in d for d in job["detections"])  # 이 서버 스키마 그대로
    assert client.get(job["pages"][0]["preview_url"], headers=AUTH).content == (DEMO / "preview_p1.png").read_bytes()

    ids = [d["id"] for d in job["detections"]]
    r = client.post(f"/v1/masking/jobs/{job['job_id']}/finalize", headers=AUTH,
                    json={"mask_detection_ids": ids, "user_boxes": []})
    assert r.status_code == 200 and r.json()["recheck"]["passed"], r.text
    masked = client.get(f"/v1/masking/jobs/{job['job_id']}/result", headers=AUTH).content
    assert masked == (DEMO / "masked.pdf").read_bytes()

    r = client.post("/v1/verifications", headers=AUTH, files={"file": ("masked.pdf", masked, "application/pdf")},
                    data={"doc_type": "family_relation"})
    assert r.status_code == 200, r.text
    v = r.json()
    assert v["overall"] == "PASS" and v["fields"]["issue_date"] == "2026년 05월 02일"
    assert v["verification_id"].startswith("vf_")


def test_demo_only_for_demo_file_and_when_enabled(original, tmp_path, monkeypatch):
    other = tmp_path / "other.pdf"
    other.write_bytes(original + b"\n%")
    same = tmp_path / "same.pdf"
    same.write_bytes(original)
    assert demo.matches("family_relation", same, "original")
    assert not demo.matches("family_relation", other, "original")  # 다른 파일은 평소 처리
    assert not demo.matches("lease_contract", same, "original")  # 시연 자료가 없는 서류
    monkeypatch.setenv("DEMO_MODE", "")
    assert not demo.matches("family_relation", same, "original")  # 기본은 꺼짐


def test_demo_verification_by_marker_text(tmp_path, monkeypatch):
    # 앱 서버가 자체 마스킹한 PDF를 바로 올려도 시연 문구가 있으면 데모 응답 (해시는 매번 달라진다)
    monkeypatch.setenv("DEMO_MODE", "true")
    doc = tmp_path / "masked.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "※ This is a demo.", fontname="helv")
        pdf.save(doc)
    assert not demo.matches_upload("family_relation", doc)
    marked = tmp_path / "marked.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "※ 이 증명서는 시연용 가상 서류로, 진위확인 대상이 아닙니다.", fontname="korea")
        pdf.save(marked)
    assert demo.matches_upload("family_relation", marked)
    assert not demo.matches_upload("lease_contract", marked)  # 시연 자료가 없는 서류


def test_demo_verification_by_marker_in_image(tmp_path, monkeypatch):
    # 웹 앱은 화면에서 가린 PNG를 보낸다 → OCR로 시연 문구를 찾는다
    monkeypatch.setenv("DEMO_MODE", "true")
    png = tmp_path / "masked.png"
    with pymupdf.open(DEMO / "masked.pdf") as pdf:
        pdf[0].get_pixmap(dpi=72).save(png)
    assert demo.matches_upload("family_relation", png)
