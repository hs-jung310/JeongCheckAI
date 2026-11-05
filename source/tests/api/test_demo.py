"""시연 영상용 데모 모드 (app/demo.py): 파일 이름이 시연 파일이면 미리 만든 마스킹·검증 결과, 아니면 평소 처리."""

import unicodedata

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import demo
from app.config import get_settings

KEY = "test-key"
AUTH = {"Authorization": f"Bearer {KEY}"}
DEMO = demo.ROOT / "family_relation"
NAME = "더미_가족관계증명서_상세.pdf"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    s = get_settings()
    s.api_key, s.tmp_dir, s.preload_models = KEY, tmp_path_factory.mktemp("tmp"), False
    from app.main import app

    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("DEMO_DELAY_S", "0")


def _pdf() -> bytes:
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "demo")
        return pdf.tobytes()


def test_demo_masking_and_verification_flow(client, on):
    r = client.post("/v1/masking/jobs", headers=AUTH, files={"file": (NAME, _pdf(), "application/pdf")},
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

    # 웹 앱은 화면에서 가린 PNG를 바로 검증에 올린다 → 이름만 맞으면 된다
    with pymupdf.open(DEMO / "masked.pdf") as pdf:
        png = pdf[0].get_pixmap(dpi=50).tobytes("png")
    r = client.post("/v1/verifications", headers=AUTH,
                    files={"file": ("더미_가족관계증명서_상세_masked.png", png, "image/png")},
                    data={"doc_type": "family_relation"})
    assert r.status_code == 200, r.text
    v = r.json()
    assert v["overall"] == "PASS" and v["fields"]["issue_date"] == "2026년 05월 02일"
    assert v["verification_id"].startswith("vf_")


def test_demo_only_for_demo_name_and_when_enabled(on, monkeypatch):
    assert demo.matches("family_relation", NAME)
    assert demo.matches("family_relation", unicodedata.normalize("NFD", NAME))  # macOS 파일 이름
    assert not demo.matches("family_relation", "가족관계증명서.pdf")  # 다른 파일은 평소 처리
    assert not demo.matches("family_relation", None)
    assert not demo.matches("lease_contract", NAME)  # 시연 자료가 없는 서류
    monkeypatch.setenv("DEMO_MODE", "")
    assert not demo.matches("family_relation", NAME)  # 기본은 꺼짐
