# 정착 정Check AI 서버 (source)

개인정보 마스킹 · 서류 검증 AI. 설계는 `../개발계획/AI_개발명세서.md`, 진행 순서는 `../개발계획/AI_개발계획.md`.

## 환경

```bash
uv sync                      # 기본: dev + masking(torch cu128, paddlepaddle-gpu cu129, paddleocr) + rag + api

uv run python scripts/check_env.py   # torch·paddle GPU 확인
uv run python scripts/check_ocr.py   # PaddleOCR 한국어 GPU 확인
```

- Python 3.12, GPU RTX 5060 Ti(Blackwell, sm_120) → CUDA 12.8+ 빌드 필수.
- Paddle·Torch의 Linux용 CUDA 의존성이 충돌해서 `tool.uv.environments`를 Windows로 한정했다. Linux(Docker) 배포 때 OCR을 별도 환경으로 나눌지 다시 정한다.
- Windows 콘솔에서 한글 출력이 깨지면 `PYTHONIOENCODING=utf-8`.

## 서버 실행

```bash
cp .env.example .env         # API_KEY, LLM_PROVIDER 등
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000   # 워커 1개 (작업 상태·GPU 모델을 프로세스에 둔다)
# 문서: http://localhost:8000/docs , 계약: /openapi.json , 상태: /health
```

| 엔드포인트 | 용도 |
| --- | --- |
| `POST /v1/masking/jobs` | 원본(file, doc_type) → 자동 마스킹, 탐지 박스 목록·미리보기 URL |
| `GET /v1/masking/jobs/{id}` · `.../pages/{n}/preview.png` | 재조회 · 미리보기 |
| `POST /v1/masking/jobs/{id}/finalize` | 가릴 탐지 id + 사용자 박스 → 확정본 (원본 즉시 삭제) |
| `GET /v1/masking/jobs/{id}/result` | 확정 마스킹본 (1회 다운로드 후 작업 삭제) · `DELETE`로 취소 |
| `POST /v1/verifications` | 확정 마스킹본(file, doc_type) → 체크별 상태·이유·고치는 법·공고 원문, 추출 필드 |
| `POST /v1/verifications/cross-check` | 서류별 `fields`(검증 응답 그대로) → 서류 간 대조 + `overrides` |
| `GET /v1/checks/{doc_type}` | 체크 명세 (화면 표시용) |

**검증 LLM 바꾸기** — `.env`만 바꾼다. 마스킹·규칙·도장 판정(픽셀)은 LLM과 무관하다.

| 설정 | 로컬 Qwen (기본) | OpenAI |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | `openai` |
| `VERIFY_MODEL` | `qwen3-vl:8b-instruct` | 예: `gpt-4.1-mini` |
| 필요 | Ollama + GPU 16GB, RAM 32GB 권장 | `OPENAI_API_KEY` (마스킹본 쪽 이미지·텍스트만 전송) |
| 공고 인용 DB | 그대로 | 그대로 (조항 id 조회라 임베딩 제공자와 무관) |

**시연 영상용 데모 모드** — `.env`에 `DEMO_MODE=true`를 두고 서버를 다시 띄운다. 가족관계증명서
요청은 파일과 상관없이 미리 만든 마스킹·검증 결과(`demo/family_relation/`)를 `DEMO_DELAY_S`초(기본 3) 뒤 보낸다.
다른 서류는 평소처럼 처리한다. 켜져 있으면 실제 사용자 가족관계증명서도 같은 결과를 받으므로 녹화가 끝나면 반드시 끈다 (`app/demo.py`).

GPU 없는 서버(OpenAI 사용)는 `OCR_DEVICE=cpu`로 PaddleOCR·NER을 CPU에서 돌린다 (사진 OCR이 느려짐 — 배포 전 측정 필요).

## 디렉토리

| 경로 | 단계 | 내용 |
| --- | --- | --- |
| `app/common/` | 공통 | PDF·이미지 텍스트+좌표 추출 (마스킹·검증이 각각 호출) |
| `app/masking/` | 1단계 | 패턴·라벨·NER 탐지, 정책 적용, 가림, 재확인, 작업 임시 저장 |
| `app/rag/` | 2단계 | 공고문 수집(조항 청크 → ChromaDB), 조항 인용 조회 |
| `app/verify/` | 3단계 | 서류 종류 확인, 필드 추출, 규칙 엔진, AI 판정, 가드, 서류 간 대조 |
| `app/api/v1/` | 3단계 | FastAPI 라우터 |
| `app/schemas/` | 공통 | Pydantic 모델 (Detection, CheckSpec, VerificationResult …) |
| `config/` | 1단계 | `masking_policy.yaml` (서류별 가릴 것·남길 것) |
| `checks/` | 2단계 | 서류별 체크 명세 검수본, `drafts/`는 LLM 초안 |
| `scripts/` | 전체 | 환경 확인, 마스킹 평가, 공고문 수집, 체크 명세 초안 생성 |
| `tests/fixtures/` | 전체 | **합성 서류만** (가짜 개인정보) + 정답 라벨 |
| `data/raw/` | 2단계 | 공고문 원본 PDF (Git 제외) |
| `data/chroma/` | 2단계 | ChromaDB (Git 제외) |
| `data/tmp/` | 3단계 | 마스킹 작업 원본·중간 결과, TTL 30분 (Git 제외) |
| `data/outputs/` | 전체 | 스크립트 실행 결과·시각화 (Git 제외) |

실제 개인 서류는 저장소 어디에도 두지 않는다.
