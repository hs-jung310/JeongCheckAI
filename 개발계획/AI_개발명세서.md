# 정착 정Check — AI 서버 개발 명세서 (마스킹·서류 검증)

v1.0 · 2026-10-29 · 근거 문서: 「정check!_AI_구현_계획_simple」(v0.4, 10/28)
이전 문서: `수정 전 문서/AI서버_개발계획서_정착정Check.md` (v0.2 — 자격 질문·챗봇 중심, 이번 범위에서 제외)

> 이 문서는 **무엇을 만드는지**(기술 스택, 구조, 데이터 형식, API)를 고정한다.
> **어떤 순서로 만들고 무엇으로 완료를 판단하는지**는 `AI_개발계획.md`에 있다.

---

## 0. 범위와 원칙

### 0.1 이번 범위

| 기능 | 하는 일 | 실행 위치 |
| --- | --- | --- |
| **AI 개인정보 마스킹** | 원본 서류 → 텍스트·좌표 추출 → 개인정보 탐지 → 서류별 정책 적용 → 가림 → 재확인. 사용자가 박스를 고친 뒤 **확정 마스킹본 1개** 생성 | AI 서버, **로컬 모델만** (GPU) |
| **서류 적합성 검증** | 확정 마스킹본만 받아 다시 파싱 → 서류 종류 확인 → 필드 추출 → 규칙·AI 판정 → 서류 간 대조 → 공고 원문 인용 | AI 서버 + OpenAI API (마스킹본만 전송) |
| **공고문 RAG (준비 단계)** | 공고문(2026-1440호) 조항 청크 → ChromaDB. 체크 명세(`checks/*.json`) 초안 생성 → 팀 검수 | AI 서버 (관리자 스크립트) |

**이번 범위가 아닌 것**: 자격 검토 질문 리스트, 공고문 Q&A 챗봇, 판정 결과 설명 (v0.2 문서의 기능). 다시 넣을지는 팀 확인 필요.

대상 서류 슬롯 (`doc_type`):

| `doc_type` | 서류 |
| --- | --- |
| `lease_contract` | 확정일자 받은 임대차계약서 |
| `rent_transfer` | 최근 3개월(2·3·4월) 월세 이체확인증 |
| `family_relation` | 가족관계증명서 (상세) |
| `admin_consent` | 행정정보 공동이용 사전동의서 |

### 0.2 설계 원칙

1. **마스킹과 검증은 분리된 기능이다.** 마스킹은 가리기만 하고, 검증은 서류 내용을 판단한다.
2. **원본은 외부로 나가지 않는다.** 마스킹은 PaddleOCR·정규식·NER 등 로컬 실행만 쓴다. 외부 LLM API에는 확정 마스킹본만 보낸다.
3. **사용자가 본 파일 = 검증 입력.** 마스킹 단계의 추출 텍스트·탐지 목록은 검증으로 넘기지 않는다. 검증은 마스킹본을 처음부터 다시 읽는다.
4. **원본은 짧게만 보관한다.** 사용자가 잘못 가린 곳을 풀려면 원본이 필요하므로, 확정(finalize) 또는 TTL(30분) 만료 시 즉시 삭제한다.
5. **규칙으로 되는 판정은 규칙 코드가 한다.** 날짜·금액·건수·일치 여부는 `channel: rule`, 도장·서명·흐림처럼 눈으로 봐야 하는 것만 `channel: ai`.
6. **근거 없는 PASS는 없다.** AI 판정은 근거 문구·쪽이 없으면 `UNKNOWN`으로 내린다. 가린 칸(■)은 누락으로 보지 않는다.
7. **출력은 JSON 스키마로 고정한다.** 앱은 텍스트를 파싱하지 않는다.

### 0.3 결과 상태

| 코드 | 화면 문구 | 의미 |
| --- | --- | --- |
| `PASS` | 확인됐어요 | 조건 충족 |
| `FAIL` | 고쳐야 해요 | 조건 위반이 확실함 → 이대로 내면 탈락 위험 |
| `WARN` | 살펴봐 주세요 | 위반 가능성, 또는 특약 등 추가 확인 필요 |
| `UNKNOWN` | 판단하기 어려워요 | 흐림·잘림·가려짐으로 근거 부족 |

서류 종합 상태: `FAIL` ≥ 1 → `FAIL` / 아니면 `WARN`·`UNKNOWN` ≥ 1 → `WARN` / 전부 `PASS` → `PASS`.

---

## 1. 기술 스택

| 영역 | 선택 | 비고 |
| --- | --- | --- |
| 언어·런타임 | Python 3.12, `uv` | 개발 PC에 설치 확인됨 (uv 0.12.10) |
| API 서버 | FastAPI + Uvicorn, Pydantic v2 | `openapi.json`을 앱 팀과 계약으로 공유 |
| PDF 처리 | **PyMuPDF** (`pymupdf`) | 텍스트+좌표 추출(`get_text("words")`), 가림(`add_redact_annot` → `apply_redactions`), 페이지 렌더링 |
| OCR | **PaddleOCR** (한국어 모델, PP-OCR 계열) | 글자 단위 bbox. GPU 사용 (아래 1.1 주의) |
| 패턴 탐지 | `re` (정규식) | 주민번호·전화·계좌·이메일·상세주소 |
| NER | Hugging Face `transformers` + KLUE-RoBERTa 기반 NER 체크포인트 | 후보 비교 후 확정 (`AI_개발계획.md` 1단계) |
| (선택) LLM 보완 | Qwen2.5-3B/7B-Instruct, 로컬 | Ollama 미설치 → 필요해지면 설치. 1차 MVP에서는 끔 |
| 이미지 처리 | Pillow | 박스 그리기, 미리보기 PNG |
| 검증 LLM | OpenAI 멀티모달 모델 (Responses API, 구조화 출력) | 모델명은 `.env` (`VERIFY_MODEL`) |
| 임베딩·벡터 DB | OpenAI `text-embedding-3-small` (키 없으면 로컬 `BAAI/bge-m3`, `EMBED_PROVIDER`로 선택) + **ChromaDB** (`PersistentClient`) | 공고문 조항 인용용. 컬렉션 메타데이터에 임베딩 이름을 저장해 바뀌면 다시 수집 |
| 테스트 | pytest, httpx | 합성 서류 fixture 사용 |
| 배포 | Docker (GPU 서버 1대) 또는 개발 PC 직접 실행 | 시연은 개발 PC(GPU)에서 실행 가능 |

### 1.1 GPU 환경 주의

- 개발 PC: **RTX 5060 Ti 16GB** (Blackwell, `sm_120`), 드라이버 610.88.
- Blackwell은 **CUDA 12.8 이상으로 빌드된 휠**이 필요하다. PaddlePaddle·PyTorch 모두 cu12.8+ 빌드를 설치하고, 실제로 GPU 연산이 도는지 1단계에서 가장 먼저 확인한다.
- 실패 시 대안: PaddleOCR CPU 실행(느리지만 동작) → 그래도 안 되면 PyTorch 기반 OCR(EasyOCR 등)로 교체. NER은 CPU로도 충분히 빠르다.
- PaddlePaddle과 PyTorch를 한 가상환경에 같이 두면 CUDA 런타임 충돌이 날 수 있다. 충돌하면 OCR을 별도 프로세스로 분리한다.
- **확인 결과 (10/29)**: `torch 2.11.0+cu128`, `paddlepaddle-gpu 3.4.0 (cu129)`, `paddleocr 3.7.0`이 한 uv 환경에서 모두 GPU로 동작. 단 Linux용 nvidia-* 의존성 버전이 서로 충돌해서 uv 해석 대상을 Windows로 한정했다 (Linux 배포 시 재검토).

---

## 2. 시스템 구조

```
 [ PWA 클라이언트 ]  ── 업로드 · 마스킹 미리보기(박스 편집) · 결과 표시
        │ HTTPS
        ▼
 [ 앱 서버 ]  ── 사용자 계정 · 서류 슬롯 · 확정 마스킹본 저장 · AI 서버 호출
        │ HTTPS (서버 간, API 키)
        ▼
 [ AI 서버 (FastAPI) ]
   ├─ /v1/masking/*        마스킹 AI   ─ PyMuPDF · PaddleOCR(GPU) · 정규식 · 라벨 규칙 · NER
   │      └─ data/tmp/{job_id}/  원본·중간결과 (TTL 30분, finalize 시 삭제)
   ├─ /v1/verifications/*  검증 AI     ─ PyMuPDF · PaddleOCR · OpenAI(마스킹본만) · 규칙 엔진
   │      ├─ checks/{doc_type}.json   체크 명세 (검수본, Git 관리)
   │      └─ ChromaDB policy_chunks   공고 조항 (인용)
   └─ scripts/              관리자용: 공고문 수집, 체크 명세 초안 생성
```

- **앱 서버만 AI 서버를 호출한다.** 클라이언트는 AI 서버에 직접 붙지 않는다.
- AI 서버는 사용자 테이블을 갖지 않는다. 확정 마스킹본의 장기 저장은 앱 서버 책임이다.
- 마스킹과 검증은 같은 서버의 다른 라우터로 시작하고, 필요하면 나중에 서버를 나눈다 (모듈 간 import 금지로 분리 가능하게 유지).

### 2.1 서류 1건의 호출 순서

```
앱 → POST /v1/masking/jobs (원본, doc_type)
   ← job_id, 페이지별 미리보기, 탐지 박스 목록(신뢰도), 재확인 결과
사용자: 박스 추가 / 잘못 가린 박스 해제
앱 → POST /v1/masking/jobs/{job_id}/finalize (최종 박스 목록)
   ← 확정 마스킹본 (원본·중간결과 즉시 삭제)
앱: 확정 마스킹본 저장
앱 → POST /v1/verifications (확정 마스킹본, doc_type)
   ← 종합 상태, 조건별 결과, 추출 필드
(서류가 다 모이면)
앱 → POST /v1/verifications/cross-check (서류별 추출 필드)
   ← 서류 간 대조 결과
```

---

## 3. 마스킹 명세

### 3.1 파이프라인

| 단계 | 처리 | 출력 |
| --- | --- | --- |
| 1. 텍스트+좌표 추출 | PDF에 텍스트 층이 있으면 PyMuPDF 단어 단위 추출. 페이지에 텍스트가 거의 없거나(기준: 20자 미만) 이미지면 페이지를 300dpi로 렌더링해 PaddleOCR | `Token{page, text, bbox, source: pdf\|ocr, ocr_score}` |
| 2-a. 패턴 탐지 | 정규식 (3.2) | `Detection` |
| 2-b. 라벨 탐지 | 라벨 사전의 토큰을 찾고, 같은 줄 오른쪽 또는 바로 아래 칸의 값을 이름으로 판단 | `Detection` |
| 2-c. AI 탐지 | NER로 `PS`(인명)·`LC`(지명/주소) 탐지. 2-a/2-b와 겹치면 합침 | `Detection` (신뢰도 = NER 점수) |
| 3. 정책 적용 | `masking_policy.yaml`(3.3)로 탐지마다 `mask` / `keep` 결정 | `Detection.action` |
| 4. 가림 | 이미지: Pillow로 검은 박스. PDF: `add_redact_annot(fill=검정)` → `apply_redactions()` (텍스트 층에서 실제 삭제) | 마스킹본 + 미리보기 PNG |
| 5. 재확인 | 마스킹본을 1단계부터 다시 읽어 `mask` 대상 패턴(2-a)이 남았는지 확인. 남았으면 4로 돌아가 추가 가림(최대 2회), 그래도 남으면 `recheck.passed=false` | `Recheck` |

### 3.2 탐지 카테고리

| `category` | 방법 | 예시 패턴 / 라벨 |
| --- | --- | --- |
| `rrn` 주민등록번호 | 정규식 | `\d{6}\s*-\s*[1-8]\d{6}` — **뒷자리 7자리만** 가림 박스로 (앞자리=생년월일은 남김) |
| `phone` 전화번호 | 정규식 | `01[016789]-?\d{3,4}-?\d{4}`, 지역번호 포함 |
| `account` 계좌번호 | 정규식 + 라벨 | `\d{2,6}-\d{2,6}-\d{2,8}` 형태, "계좌번호·출금계좌·입금계좌" 라벨 |
| `email` | 정규식 | 표준 이메일 |
| `address_detail` 상세주소 | 정규식 | `\d+동`, `\d+호`, `\d+층`, 도로명 번지(`로|길 \d+(-\d+)?`) — **구까지는 남김** |
| `name` 성명 | 라벨 + NER | 성명·임대인·임차인·예금주·수취인·받는 분·보내는 분·고객명·서명 |
| `signature` 서명 이미지 | (2차) | MVP 제외. 서명란 위치는 사용자가 직접 가림 |

정규식 OCR 오차 대응: `O→0`, `l/I→1`, 공백·하이픈 변형을 정규화한 문자열에서 매칭하고, 원래 토큰 bbox로 되돌린다.

### 3.3 서류별 마스킹 정책 (`masking_policy.yaml`)

simple 계획 2.2 표를 그대로 옮긴 **초안**. 팀 확정 전까지 수정 가능.

```yaml
common:
  mask: [rrn_back, phone, address_detail, email]

lease_contract:
  mask: [common]
  keep: [name.lessor, name.lessee, birth_date, address_to_gu, deposit, rent, fixed_date_stamp]

rent_transfer:
  mask: [common, account.sender]            # 신청인 본인 계좌
  keep: [name.recipient, account.recipient] # 공고 p.8 "마스킹 없이 전체 표기"

family_relation:
  mask: [common, rrn_back]                  # 가족 구성원 주민번호 뒷자리
  keep: [name, detail_cert_label, issue_date]

admin_consent:
  mask: []                                  # TBD — 팀 확인 (공고상 주민번호 전체 기재 서류)
  keep: [signature]
```

`name.lessor`처럼 역할이 붙은 키는 2-b 라벨 탐지가 붙인 역할(라벨 종류)로 구분한다. 역할을 모르는 이름(NER만 잡은 것)은 `mask` + 낮은 신뢰도 표시로 처리하고 사용자가 판단한다.

### 3.4 데이터 형식

```json
// Detection
{
  "id": "d_0007",
  "page": 1,
  "bbox": [412.0, 233.5, 520.2, 251.0],   // 페이지 좌표(pt), 좌상단 원점
  "category": "phone",
  "role": null,                             // name일 때 lessor | lessee | recipient | sender | null
  "detector": "regex",                      // regex | label | ner | llm | user
  "confidence": 1.0,
  "action": "mask",                         // mask | keep
  "reason": "공통: 전화번호",
  "needs_review": false                     // confidence < 0.8 이면 true → 화면 강조
}
```

- **응답에 탐지된 원문 텍스트는 넣지 않는다** (카테고리만). 앱은 미리보기 이미지 위에 박스만 그린다.
- 좌표는 PDF pt 기준. 이미지 입력은 픽셀 = pt로 취급하고 페이지 `width/height`를 함께 준다.

### 3.5 출력 파일 형식

| 입력 | 확정 마스킹본 |
| --- | --- |
| 텍스트 PDF | PDF (가린 영역의 텍스트 층 삭제됨) |
| 스캔 PDF | PDF (페이지 이미지에 박스, 텍스트 층 없음) |
| 이미지 (jpg/png/heic) | PNG (박스 적용) — HEIC는 업로드 시 PNG 변환 |

EXIF 등 메타데이터는 제거한다.

---

## 4. 검증 명세

### 4.1 준비 단계 (공고 발표 시 1회, 사람이 검수)

| 단계 | 처리 | 산출물 |
| --- | --- | --- |
| P1 | 공고문 2026-1440호 PDF를 조항 단위로 파싱 → LLM이 서류별 필요 필드·조건 초안 작성 (조건마다 공고 쪽·문장 연결) | `checks/drafts/{doc_type}.json` |
| P2 | 팀 검수: 조건·문구·기준일 확정 | 검수 기록 (PR 리뷰 또는 체크리스트) |
| P3 | 체크 명세 확정 | `checks/{doc_type}.json` |
| P4 | 공고 조항 청크 + 임베딩 → ChromaDB | `data/chroma/` |

### 4.2 체크 명세 (`checks/{doc_type}.json`)

```json
{
  "doc_type": "rent_transfer",
  "spec_version": "2026-1440.v1",
  "accept_types": ["은행 이체확인증"],
  "reject_examples": ["거래내역 캡처", "통장 사본"],
  "fields": [
    { "key": "transfers", "type": "list",
      "items": { "date": "date", "amount": "money", "sender_name": "string", "recipient_name": "string", "recipient_account": "string" },
      "description": "이체 건별 날짜·금액·보낸 사람·받는 사람" },
    { "key": "issue_date", "type": "date", "description": "발급일" }
  ],
  "checks": [
    { "id": "rt_issue_date", "label": "발급일", "channel": "rule",
      "rule": { "op": "date_gte", "field": "issue_date", "value": "2026-04-30" },
      "on_fail": "FAIL",
      "fix_hint": "2026년 4월 30일 이후에 다시 발급받아 주세요.",
      "source": { "clause_id": "notice:5.2.나", "page": 8 } },
    { "id": "rt_months", "label": "2·3·4월 각 1건", "channel": "rule",
      "rule": { "op": "one_per_month", "field": "transfers[].date", "months": ["2026-02", "2026-03", "2026-04"] },
      "on_fail": "FAIL", "fix_hint": "...", "source": { "clause_id": "...", "page": 8 } },
    { "id": "rt_recipient_visible", "label": "수취인 전체 표기", "channel": "ai",
      "question": "받는 사람 이름과 계좌번호가 가림 없이 전체 표기되어 있는가?",
      "on_fail": "FAIL", "fix_hint": "...", "source": { "clause_id": "...", "page": 8 } }
  ]
}
```

**규칙 연산자 (고정 목록)** — 이 밖의 연산은 명세에 쓸 수 없다.

| `op` | 의미 |
| --- | --- |
| `present` | 필드 값이 있음 |
| `equals` / `in` | 값 일치 / 목록 포함 |
| `date_gte` / `date_lte` | 날짜 비교 |
| `money_eq` / `money_lte` | 금액 비교 (원 단위 정수) |
| `one_per_month` | 지정 월마다 1건 이상 (`months` 고정 또는 `months_from`~`months_to`) |
| `all_items` | 목록의 모든 항목에 하위 규칙 적용 |
| `all_of` / `any_of` | 하위 규칙 모두 / 하나 이상 (예: 임대인 성명 **또는** 계좌번호) |
| `matches` | 정규식 일치 (예: 주민번호 13자리 전체) |
| `money_gte` | 금액 이상 (관리비 합산 이체 허용) |
| `name_eq` / `not_in_names` | 이름 정규화 후 같음 / 목록에 없음 (서류 간 대조) |

(2단계 초안 작성 중 필요해서 추가한 연산자. 전체 목록은 `scripts/validate_checks.py`의 `OPS`)

`channel: ai` 체크: 확정일자 도장, 서명, 상세증명서 여부, 전체 쪽 제출, 흐림/잘림.

`clause_id`·쪽·기준일 값은 **공고문 확보 후 P2 검수에서 확정**한다. 위 예시 값은 simple 계획에서 옮긴 것이다.

### 4.3 검증 단계 (서류 1건마다)

| 단계 | 처리 | 담당 |
| --- | --- | --- |
| 1. 다시 파싱 | 텍스트 PDF → PyMuPDF / 이미지·스캔 → PaddleOCR. 페이지 이미지도 렌더링 (LLM 입력용) | 로컬 |
| 2. 서류 종류 확인 | 페이지 이미지 + 텍스트 → `accept_types` 중 하나인지. 아니면 **즉시 종합 `FAIL`**, 이후 단계 생략 | OpenAI |
| 3. 필드 추출 | 이미지 + 파싱 텍스트를 통째로(청킹 없음) 넣고 명세의 `fields`만 JSON으로. 값마다 `evidence {page, quote}`, 못 읽으면 `null` + `unreadable_reason: blurred\|cropped\|masked\|absent` | OpenAI (구조화 출력) |
| 4-a. 규칙 판정 | `channel: rule` 체크를 규칙 엔진으로 계산 | 규칙 코드 |
| 4-b. AI 판정 | `channel: ai` 체크를 질문별로 판정 (`status, reason, evidence`) | OpenAI |
| 6. 근거 인용 | `FAIL`·`WARN`·`UNKNOWN` 체크의 `clause_id`로 ChromaDB `get` → 원문 | 로컬 |
| 가드 | 아래 4.4 | 규칙 코드 |
| 7. 결과 | 체크별 상태 + 이유 + 고치는 법 + 공고 원문, 종합 상태 | — |

5단계(서류 간 대조)는 서류가 여러 장 모여야 하므로 별도 엔드포인트(5.3).

| 대조 | 규칙 | 불일치 시 |
| --- | --- | --- |
| 이체 금액 = 계약서 월세 | `money_eq` | `WARN` (특약·관리비 포함 여부 확인) |
| 이체 수취인 = 계약서 임대인 | 이름 정규화 후 `equals` | `WARN` (특약상 대리 수령 확인) |

### 4.4 검증 가드

| 검사 | 처리 |
| --- | --- |
| 근거 없는 PASS | `evidence`가 비어 있는 AI 판정 `PASS` → `UNKNOWN` |
| 추출값 재확인 | 텍스트를 파싱할 수 있었던 서류는 추출값(정규화한 금액·날짜·이름)이 파싱 텍스트에 실제로 있는지 대조. 없으면 그 필드 `null` + `UNKNOWN` |
| 가린 칸 | `unreadable_reason: masked`인 필드에 걸린 체크는 `FAIL`이 아니라 `UNKNOWN` (단, 공고가 "가리지 말 것"을 요구한 필드면 `FAIL`) |
| 스키마 | Pydantic 검증 실패 → 1회 재요청 → 실패하면 해당 체크 `UNKNOWN` |
| 판정 고정 | 규칙 체크 결과는 LLM이 바꾸지 못함 (LLM은 규칙 체크의 문구를 만들지 않음, `fix_hint`는 명세에서 가져옴) |

---

## 5. API 명세

공통 규칙은 v0.2 문서 4.1을 따른다: `/v1` 접두사, `Authorization: Bearer <API_KEY>`, `X-Request-Id`, 날짜 ISO 8601, 금액 원 단위 정수, 오류 형식 `{ "error": { "code", "message", "request_id" } }`.

### 5.1 엔드포인트

| 메서드 | 경로 | 용도 |
| --- | --- | --- |
| `POST` | `/v1/masking/jobs` | 원본 업로드 → 자동 마스킹 (multipart: `file`, `doc_type`) |
| `GET` | `/v1/masking/jobs/{job_id}` | 탐지 목록·상태 재조회 |
| `GET` | `/v1/masking/jobs/{job_id}/pages/{n}/preview.png` | 페이지 미리보기 (자동 마스킹 적용본) |
| `POST` | `/v1/masking/jobs/{job_id}/finalize` | 최종 박스 목록 반영 → 확정 마스킹본 생성, 원본 삭제 |
| `GET` | `/v1/masking/jobs/{job_id}/result` | 확정 마스킹본 다운로드 (1회 다운로드 후 또는 TTL 후 삭제) |
| `DELETE` | `/v1/masking/jobs/{job_id}` | 작업 취소, 모든 파일 삭제 |
| `POST` | `/v1/verifications` | 확정 마스킹본 검증 (multipart: `file`, `doc_type`) |
| `POST` | `/v1/verifications/cross-check` | 서류 간 대조 |
| `GET` | `/v1/checks/{doc_type}` | 체크 명세 조회 (앱 화면의 체크 항목 표시용) |
| `GET` | `/health` | 프로세스 상태 + 의존성 상태(GPU, Chroma, OpenAI)를 구분해 반환 |

### 5.2 마스킹

```json
// POST /v1/masking/jobs → 200
{
  "job_id": "mj_8f2c...",
  "doc_type": "rent_transfer",
  "expires_at": "2026-10-29T15:30:00+09:00",
  "pages": [{ "page": 1, "width": 595.0, "height": 842.0, "source": "pdf", "preview_url": "/v1/masking/jobs/mj_8f2c/pages/1/preview.png" }],
  "detections": [ /* 3.4 Detection[] */ ],
  "recheck": { "passed": true, "residual": [] },
  "timing_ms": { "extract": 850, "detect": 120, "render": 90 }
}
```

```json
// POST /v1/masking/jobs/{job_id}/finalize
{
  "mask_detection_ids": ["d_0001", "d_0003"],          // 최종적으로 가릴 자동 탐지 (해제한 것은 빼고 보냄)
  "user_boxes": [{ "page": 1, "bbox": [100, 700, 220, 740] }]   // 사용자가 추가한 박스
}
// → 200
{ "job_id": "mj_8f2c...", "result_url": "/v1/masking/jobs/mj_8f2c/result", "content_type": "application/pdf",
  "recheck": { "passed": true, "residual": [] } }
```

- 사용자가 `mask` 대상 패턴(주민번호 뒷자리 등)을 해제하면 `recheck.residual`에 남은 항목을 알려준다. 앱은 경고만 하고 막지는 않는다 (사용자 결정).

### 5.3 검증

```json
// POST /v1/verifications → 200
{
  "verification_id": "vf_...",
  "doc_type": "rent_transfer",
  "spec_version": "2026-1440.v1",
  "doc_type_check": { "status": "PASS", "detected_type": "은행 이체확인증" },
  "overall": "FAIL",
  "checks": [
    {
      "id": "rt_issue_date",
      "label": "발급일",
      "status": "FAIL",
      "channel": "rule",
      "reason": "발급일이 2026-04-12로 기준일(2026-04-30)보다 빨라요.",
      "fix_hint": "2026년 4월 30일 이후에 다시 발급받아 주세요.",
      "evidence": { "page": 1, "quote": "발급일자 2026.04.12" },
      "citation": { "clause_id": "notice:5.2.나", "page": 8, "text": "…공고 원문…" }
    }
  ],
  "fields": {
    "issue_date": { "value": "2026-04-12", "evidence": { "page": 1, "quote": "발급일자 2026.04.12" } },
    "transfers": { "value": [ { "date": "2026-02-25", "amount": 550000, "recipient_name": "김OO" } ] }
  }
}
```

```json
// POST /v1/verifications/cross-check
{ "documents": [
    { "doc_type": "lease_contract", "fields": { "monthly_rent": { "value": 550000 }, "lessor_name": { "value": "김OO" } } },
    { "doc_type": "rent_transfer",  "fields": { "transfers": { "value": [ /* … */ ] } } } ] }
// → { "overall": "WARN", "checks": [ { "id": "x_amount_eq_rent", "status": "WARN", "reason": "...", "fix_hint": "...", "citation": { } } ] }
```

- 앱 서버는 `/v1/verifications` 응답의 `fields`를 그대로 저장했다가 cross-check에 보낸다 (AI 서버는 상태를 저장하지 않음).

### 5.4 오류 코드

| HTTP | code | 상황 |
| --- | --- | --- |
| 400 | `UNSUPPORTED_FILE` | 지원하지 않는 형식, 암호 걸린 PDF |
| 400 | `UNKNOWN_DOC_TYPE` | 없는 `doc_type` |
| 404 | `JOB_NOT_FOUND` | 없거나 만료된 마스킹 작업 |
| 409 | `JOB_ALREADY_FINALIZED` | 이미 확정된 작업 |
| 413 | `FILE_TOO_LARGE` | 20MB 또는 10쪽 초과 |
| 503 | `OCR_UNAVAILABLE` / `LLM_UNAVAILABLE` | 모델 로딩 실패, OpenAI 장애 (검증은 규칙 체크만 수행하고 나머지 `UNKNOWN`으로 응답하는 것을 우선) |

---

## 6. 저장소 구조

```
source/                      # 청취사/source — uv 프로젝트 루트 (README.md에 디렉토리 설명)
├─ pyproject.toml            # 의존성 그룹: masking(기본) · rag · api · dev
├─ .env.example              # OPENAI_API_KEY, VERIFY_MODEL, EMBED_MODEL, API_KEY, NER_MODEL, OCR_DEVICE=gpu|cpu
├─ app/
│  ├─ main.py                # FastAPI, 미들웨어(request_id, 인증), 모델 미리 로딩(lifespan)
│  ├─ config.py
│  ├─ api/v1/ masking.py · verifications.py · checks.py
│  ├─ schemas/               # Detection, MaskingJob, CheckSpec, VerificationResult …
│  ├─ common/
│  │  └─ parse.py            # PyMuPDF/PaddleOCR 추출 (마스킹·검증이 각각 호출, 결과 공유 안 함)
│  ├─ masking/
│  │  ├─ detect_regex.py · detect_label.py · detect_ner.py
│  │  ├─ policy.py           # masking_policy.yaml 적용
│  │  ├─ render.py           # Pillow / PyMuPDF redaction
│  │  ├─ recheck.py
│  │  └─ jobs.py             # tmp 저장소, TTL 정리
│  ├─ verify/
│  │  ├─ doc_type.py · extract.py · ai_checks.py   # OpenAI 호출
│  │  ├─ rules.py            # 규칙 연산자 (4.2)
│  │  ├─ cross_check.py · guard.py · aggregate.py
│  │  └─ llm_client.py
│  └─ rag/ ingest.py · store.py · cite.py
├─ config/masking_policy.yaml
├─ checks/                   # {doc_type}.json 검수본, drafts/
├─ scripts/
│  ├─ ingest_notice.py       # P4
│  ├─ draft_checks.py        # P1
│  └─ eval_masking.py        # 1단계 평가 스크립트
├─ data/                     # Git 제외: chroma/, tmp/, raw/
└─ tests/
   ├─ fixtures/              # 합성 서류 (가짜 개인정보만) + 정답 라벨
   ├─ masking/ · verify/ · api/
```

---

## 7. 비기능 요구사항

| 항목 | 목표 (1단계 측정 후 조정) |
| --- | --- |
| 마스킹 (텍스트 PDF 1쪽) | 1초 이하 |
| 마스킹 (사진 1장, GPU OCR) | 3초 이하 |
| 검증 (서류 1건) | 20초 이하 (LLM 호출 2~3회) |
| 패턴 카테고리 탐지 재현율 | 합성 테스트셋 기준 100% |
| 이름 탐지 재현율 | 95% 이상 (놓친 건 사용자 확인 화면이 보완) |
| `keep` 항목 오마스킹 | 0건 (검증에 필요한 값이 가려지면 안 됨) |

**보안·개인정보**

- 원본·OCR 결과·탐지 목록은 `data/tmp/{job_id}/`에만 두고 finalize·취소·TTL 30분 중 먼저 오는 시점에 삭제한다. 서버 재시작 시 `tmp/` 전체 삭제.
- 로그에 파일 내용, OCR 텍스트, 추출 필드 값을 남기지 않는다 (job_id·카테고리·건수·시간만).
- OpenAI에는 확정 마스킹본만 보낸다. 마스킹 코드 경로에서 OpenAI 클라이언트를 import하지 않는다 (테스트로 확인).
- 테스트·시연에는 **합성 서류만** 쓴다. 실제 개인 서류를 저장소에 올리지 않는다.

---

## 8. 팀 확정이 필요한 항목

| 항목 | 현재 초안 | 누가 / 언제 |
| --- | --- | --- |
| 서류별 마스킹 정책 (3.3) | simple 계획 2.2 표 | 1단계 테스트 전 |
| 사전동의서 마스킹 여부 | **확정: 주민번호 keep** (공고 ④ "주민등록번호 전체 기재") | 10/30 반영 |
| 계약서 특약의 실제 월세 받는 사람 성명·계좌 | 지금은 가림 (계약 당사자 외 이름·계좌는 mask) | **팀 결정 필요**: 공고 ②·FAQ Q43은 특약에 받는 사람 성함·계좌번호가 보여야 한다고 함 |
| 계약서 임차주택 소재지의 동·호 | 지금은 가림 (상세주소) | **팀 결정 필요**: 공고 ①은 "임차주택 소재지"가 확인 가능해야 한다고 함 |
| 체크 명세 조건·기준일·조항 번호 (4.2) | `source/checks/drafts/` 초안 19개 (근거 인용 자동 확인 통과) | 2단계 P2 검수 |
| 검증 OpenAI 모델 | `.env` 지정 | 팀 API 키 기준 |
| 사용자 박스 편집을 앱이 어떤 UI로 할지 (좌표 체계) | PDF pt, 좌상단 원점 | 앱 팀과 3단계 전 |
| 이전 범위(질문 리스트·챗봇) 유지 여부 | 이번 문서에서 제외 | 팀 |
