# 정착 정Check — AI 서버 개발 계획서

v0.2 · 2026-10-28 · 대상 기획: 「정착 정Check — 청년월세지원 서비스 기획서 (10/27)」

> 이 문서는 두 부분으로 되어 있습니다.
> **Part 1**은 개발 전에 정해야 할 명세(기술 스택, DB, 구조, 통신 규약)이고, **Part 2**는 그 명세를 따르는 개발 계획(저장소 구조, 에이전트, RAG, 가드레일, 비기능 요구사항)입니다.

---

## 0. 범위와 원칙

### 0.1 이번 범위 (MVP)

| 구분    | 기능                                                                                                  | 담당                                               |
| ------- | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| 신청 전 | **자격 검토 질문 리스트** — 공고문에서 자격 조건을 뽑아 질문·선택지·판정 기준·근거 조항을 만들어 제공 | ✅ AI 서버                                         |
| 신청 전 | **자격 판정 계산** — 사용자 답변으로 "가능성 있음 / 확인 필요 / 해당 없음" 계산                       | 앱 레이어 (AI 서버가 준 판정 기준 사용)            |
| 신청 전 | **판정 결과 설명** — 앱이 계산한 결과(기준별 통과 여부)를 쉬운 말과 근거 조항으로 설명                | ✅ AI 서버                                         |
| 신청 중 | **맞춤 서류 체크리스트** — 필수·조건부 서류, 발급처, 주의사항과 표시 조건을 공고문에서 만들어 제공    | ✅ AI 서버 (조건 적용은 앱)                        |
| 공통    | **공고문 Q&A 챗봇** — 자격 검토 중 나오는 자유 질문을 공고문 근거로 답변                              | ✅ AI 서버                                         |
| 신청 후 | 납부·청구 알림                                                                                        | 앱 레이어. AI 서버는 공고문에서 추출한 일정만 제공 |

### 0.2 설계 원칙

기획서 5절의 원칙 **"판정은 검증 스크립트가, 설명은 AI가"**와 팀 AI 피드백(규칙으로 할 수 있는 일은 AI에게 맡기지 않는다, 출력 형식을 고정한다)을 서버 구조로 옮기면 다음 다섯 가지가 됩니다.

1. **판정은 앱 레이어의 규칙 코드가 한다.** AI 서버는 자격 여부를 계산하지 않고, 계산에 필요한 질문과 판정 기준 데이터를 공고문에서 만들어 넘긴다.
2. **질문 리스트와 체크리스트의 "원본"은 공고문에서 만들고, 사람이 검수한 뒤 배포한다.** 준비 단계에 RAG + LLM으로 초안을 만들고, 검수를 거쳐 버전을 붙여 발행한다. 앱은 발행본을 받아 쓴다.
3. **LLM은 세 가지만 한다.** ① 공고문에서 자격 조건·서류·일정을 구조화해 뽑기, ② 질문·결과를 쉬운 말로 풀어 설명하기, ③ 공고문 근거를 찾아 인용하며 질문에 답하기.
4. **모든 출력은 JSON 스키마로 고정한다.** 앱은 텍스트를 파싱하지 않고 블록(질문 카드, 체크리스트, 답변)을 그대로 렌더링한다.
5. **AI 레이어는 사용자의 답변 값을 받지 않는다.** 계산은 앱이 하므로 보증금·소득 같은 수치는 AI 서버로 오지 않는다. 설명 요청에도 기준 ID와 통과 여부만 담는다.

---

# Part 1. 개발 명세 (결정 사항)

## 1. 기술 스택

| 영역           | 선택                                                                    | 이유 / 비고                                                                                                                          |
| -------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| 언어·런타임    | Python 3.12, `uv`로 의존성 관리                                         | 팀 PC에 Python 3.12·uv 설치되어 있음                                                                                                 |
| API 서버       | **FastAPI** + Uvicorn, Pydantic v2                                      | 스키마가 곧 OpenAPI 명세 → 앱 팀과 계약 공유가 쉬움                                                                                  |
| 에이전트       | **LangGraph** (StateGraph)                                              | 생성 파이프라인(추출 → 검증 → 저장)과 챗봇(분류 → 검색 → 답변 → 검증)을 단계별 노드로 나눠 관리                                      |
| LLM 호출       | **OpenAI Python SDK** 직접 사용                                         | LangGraph 노드는 일반 Python 함수라 LangChain 없이 SDK를 그대로 호출하면 된다. 구조화 출력은 SDK의 Pydantic 파싱(`parse`)으로 받는다 |
| 모델 구성      | 2-tier: **빠른 모델**(질문 분류) / **상위 모델**(공고문 추출·설명·답변) | 비용·지연 절감. 모델명은 `.env`로 지정                                                                                               |
| 임베딩         | OpenAI 임베딩 모델 (`text-embedding-3-small` 기본)                      | 공고문 몇 건 규모라 비용 부담 없음. 한국어 검색 품질이 부족하면 `-large`로 교체                                                      |
| 벡터 DB        | **ChromaDB** (`PersistentClient`, 로컬 파일 저장)                       | 해커톤 운영 부담 최소                                                                                                                |
| 키워드 검색    | `kiwipiepy`(한국어 형태소 분석) + BM25 (`rank_bm25`)                    | "2.1.가" 같은 조항 번호나 금액은 단어 일치 검색이 더 정확해서 벡터 검색과 함께 쓴다                                                  |
| 문서 파싱      | `pymupdf` (PDF), HWP는 PDF로 변환 후 처리                               | 공고문 표(소득 기준표 등)는 Markdown 표로 바꿔 청크에 보존                                                                           |
| 대화 상태 저장 | `langgraph-checkpoint-sqlite`                                           | 챗봇 대화 맥락을 파일 하나(SQLite)에 저장. 별도 DB 서버 불필요                                                                       |
| 테스트         | pytest, httpx                                                           | 응답 스키마·생성 데이터 검증                                                                                                         |
| 배포           | Docker (AI 서버 컨테이너 1개 + 데이터 볼륨)                             | 앱 서버와 별도 서버에 배포                                                                                                           |

**쓰지 않는 것 (MVP)**: PostgreSQL 등 별도 DB 서버, Redis, 메시지 큐. AI 서버의 데이터는 ChromaDB·JSON 파일·SQLite 파일로 충분하다.

## 2. 시스템 구조

### 2.1 레이어 분리

```
 [ PWA 클라이언트 ]
        │  HTTPS (사용자 인증, 화면)
        ▼
 [ 앱 서버 (App Layer) ]  ─── 사용자 계정 · 자격 판정 계산 · 체크리스트 조건 적용
        │                      · 알림 · 신청 일정 · 화면 상태 · 앱 DB
        │  HTTPS
        ▼
 [ AI 서버 (AI Layer, FastAPI) ]   ※ 앱 서버와 다른 서버
   ├─ API 라우터 (/v1/...)
   ├─ LangGraph 에이전트
   │    ├─ 생성 그래프: 공고문 → 질문 리스트 · 체크리스트 · 일정 초안
   │    └─ 챗봇 그래프: 공고문 Q&A · 판정 결과 설명
   ├─ RAG 검색기 (벡터 + 키워드, 조항 메타데이터)
   └─ 수집 파이프라인 (공고문 → 조항 청크 → 임베딩)  ← 관리자용
        │
        ├──▶ ChromaDB (공고문 조항 청크)
        ├──▶ 발행 데이터 (질문 리스트 · 체크리스트 JSON 파일)
        └──▶ OpenAI API (LLM · 임베딩)
```

- **앱 서버만 AI 서버를 호출한다.** 클라이언트가 AI 서버에 직접 붙지 않는다 (API 키 노출·남용 방지).
- **AI 서버는 사용자 테이블과 답변 값을 갖지 않는다.** 챗봇 대화는 세션 ID로만 묶는다.
- 앱 레이어가 알림 일정을 계산할 때 필요한 공고 일정(신청 기간, 발표일, 계좌 개설 기한)은 AI 서버가 **검수된 발행 데이터에서** 내려 준다 (`GET /v1/policies/{id}`).

### 2.2 두 개의 파이프라인

| 파이프라인         | 언제                                          | 하는 일                                                                                                                      | LLM 역할           |
| ------------------ | --------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ------------------ |
| **준비(생성)**     | 공고문이 새로 나오거나 바뀔 때, 관리자가 실행 | 공고문 파싱 → 조항 단위 청크 → ChromaDB 저장 → LLM으로 **자격 조건·질문·서류·일정 초안 추출** → 사람이 검수 → 버전 붙여 발행 | 구조화 추출 (초안) |
| **서비스(런타임)** | 사용자가 앱을 쓸 때                           | 앱이 발행된 질문 리스트·체크리스트를 받아 화면 표시·판정 계산 / 자유 질문은 챗봇이 답변 / 판정 결과는 AI가 설명              | 답변, 설명, 인용   |

"질문 리스트와 체크리스트를 공고문 RAG 기반으로 생성한다"는 기획 의도는 **준비 단계**에 반영한다.

- 준비 단계: 공고문 전체를 근거로 "어떤 질문이 필요하고, 각 질문의 판정 기준은 무엇이며, 어떤 서류가 어떤 조건에서 필요한지"를 **생성**(초안) → 검수 후 고정
- 서비스 단계: 앱은 고정된 데이터로 질문을 보여주고 계산한다. AI는 사용자가 막힐 때 공고문 조항을 **인용해 설명**한다

이렇게 하면 모든 사용자에게 같은 기준의 질문과 서류 목록이 나오고(재현성), 공고문이 바뀌면 새 버전만 발행하면 된다.

## 3. 데이터·DB 관리

### 3.1 저장소 구성

AI 서버의 데이터는 세 종류이고, 모두 서버의 `data/` 폴더(Docker 볼륨) 안에 파일로 저장한다.

| 데이터                      | 저장 위치                                    | 내용                                                |
| --------------------------- | -------------------------------------------- | --------------------------------------------------- |
| 공고문 원본                 | `data/raw/`                                  | PDF·HWP 원본 파일 (Git에는 올리지 않음)             |
| 공고문 조항 청크            | **ChromaDB** `data/chroma/`                  | 검색용 텍스트 조각 + 임베딩 + 메타데이터            |
| 질문 리스트·체크리스트·일정 | `data/policies/{policy_id}/{version}/*.json` | 생성 → 검수 → 발행한 결과물. Git으로 변경 이력 관리 |
| 챗봇 대화 상태              | `data/checkpoints.sqlite`                    | LangGraph 대화 맥락 (세션 ID별)                     |

질문 리스트·체크리스트를 ChromaDB가 아니라 JSON 파일로 두는 이유: 검색 대상이 아니라 **사람이 검수하고 앱이 그대로 받아 가는 데이터**라서, 파일로 두면 Git diff로 검수 내용을 확인하기 쉽다.

### 3.2 ChromaDB 컬렉션 명세

**컬렉션 `policy_chunks`** (정책이 늘어나도 컬렉션 하나, 메타데이터로 구분)

| 항목        | 값                                                                                            |
| ----------- | --------------------------------------------------------------------------------------------- |
| 거리 함수   | cosine (`metadata={"hnsw:space": "cosine"}`)                                                  |
| 임베딩      | 수집 시 OpenAI 임베딩을 직접 계산해 `embeddings`로 전달 (Chroma 기본 임베딩 함수는 쓰지 않음) |
| `ids`       | `{document_id}:{clause_path}:{순번}` 예: `seoul-2026-notice:2.1.가:0`                         |
| `documents` | 청크 본문. 앞에 상위 제목을 붙임 (`[2. 신청자격 > 가. 연령] ...`)                             |

**메타데이터 필드** (Chroma 메타데이터는 문자열·숫자·불리언만 가능 → 목록은 쉼표 문자열로 저장)

| 필드           | 예시                                  | 용도                      |
| -------------- | ------------------------------------- | ------------------------- |
| `policy_id`    | `seoul-youth-rent`                    | 정책별 검색 필터          |
| `document_id`  | `seoul-2026-notice`                   | 문서 단위 삭제·재수집     |
| `doc_version`  | `2026.1`                              | 공고 연도별 필터          |
| `doc_title`    | `2026년 서울시 청년월세지원 모집공고` | 인용 표시                 |
| `clause_path`  | `2.1.가`                              | 인용 표시, 조항 직접 조회 |
| `heading`      | `신청자격 > 연령`                     | 인용 표시                 |
| `page`         | `3`                                   | 원문 위치                 |
| `content_type` | `text` / `table`                      | 표 청크 구분              |
| `source_url`   | 서울주거포털 공고 URL                 | 인용 링크                 |

**운영 규칙**

- 조회: 검색은 `collection.query(query_embeddings=..., where={"policy_id": ..., "doc_version": ...}, n_results=20)`, 조항 직접 조회는 `collection.get(where={"clause_path": ...})`.
- 재수집: 같은 문서가 바뀌면 `collection.delete(where={"document_id": ...})` 후 다시 넣는다.
- 임베딩 모델을 바꾸면 컬렉션을 지우고 전체 재수집한다 (모델마다 벡터가 호환되지 않음).
- 키워드 검색(BM25) 인덱스는 서버 시작 시 Chroma의 청크 본문을 읽어 메모리에 만든다. 따로 저장하지 않는다.
- 백업: `data/` 폴더 복사로 끝난다.

### 3.3 발행 데이터 구조

생성 그래프가 초안을 만들면 검수자가 YAML/JSON을 고치고, 발행 시 `data/policies/{policy_id}/{version}/`에 아래 파일이 생긴다. **수치·조건은 반드시 공고문 원문 조항(`source`)과 연결**한다.

| 파일             | 내용                               | 받는 쪽                   |
| ---------------- | ---------------------------------- | ------------------------- |
| `questions.json` | 질문 리스트 + 질문별 판정 기준     | 앱 (질문 화면, 판정 계산) |
| `checklist.json` | 서류 항목 + 표시 조건 + 경고       | 앱 (조건 적용 후 표시)    |
| `policy.json`    | 정책 요약, 일정, 문의처, 버전 정보 | 앱 (알림, 안내)           |

```yaml
# questions (초안 예시)
policy_id: seoul-youth-rent
version: "2026.1"
source_documents: [seoul-2026-notice, seoul-2026-required-docs]

questions:
  - id: q_birth
    slot: birth_date # 앱이 답변을 저장할 키
    ui: date # date | number | money | boolean | single_choice | multi_choice
    prompt: "생년월일을 알려주세요."
    help: "만 19~39세 청년이 대상이에요. 군대를 다녀왔다면 복무 기간만큼 나이 기준이 늘어나요."
    priority: 10 # 묻는 순서 (6.4)
    early_exit: true # 기준에 안 맞으면 앱이 바로 결과를 보여줘도 되는 질문
    ask_when: always
    source: "공고 2.1.가"

  - id: q_military
    slot: military_months
    ui: number
    prompt: "군 복무 기간은 몇 개월인가요?"
    ask_when: "q_birth 기준 초과" # 조건 표현 방식은 앱 팀과 합의
    source: "공고 2.1.가"

  - id: q_housing
    slots: [deposit, monthly_rent] # 한 카드에 두 입력
    ui: money
    prompt: "보증금과 월세(관리비 제외)를 알려주세요."
    source: "공고 2.1.라"

criteria: # 앱의 규칙 코드가 계산에 쓰는 판정 기준
  - id: age
    label: "나이"
    type: birth_date_range # 기준 유형 목록은 앱 팀과 합의해 고정
    inputs: [birth_date, military_months]
    params: { from: 1986-01-01, to: 2007-12-31, max_extension_years: 3 }
    source: "공고 2.1.가"
  - id: housing_cost
    label: "보증금·월세"
    type: deposit_rent_limit
    inputs: [deposit, monthly_rent]
    params: { deposit_max: 80000000, rent_max: 600000, conversion_rate: 0.045, converted_total_max: 900000 }
    source: "공고 2.1.라"
  - id: income
    label: "가구 소득"
    type: median_income_band
    inputs: [household_size, income_band]
    params: { lower_exclusive: 0.48, upper_inclusive: 1.50, median_table: { 1: TBD, 2: TBD } } # 공고 표 값으로 검수자가 입력
    source: "공고 2.2"
  # ... 재산·차량·거주·무주택·명의·제외 대상
```

```yaml
# checklist (초안 예시)
documents:
  - id: lease_contract
    name: "확정일자를 받은 임대차계약서"
    required: always # always | conditional
    issuer: "확정일자: 주민센터 또는 인터넷등기소"
    how_to: ["계약서 원본을 들고 주민센터 방문", "또는 인터넷등기소에서 온라인 신청"]
    reason: "본인 명의로 집을 빌렸는지, 보증금·월세가 얼마인지 확인하는 서류예요."
    source: "제출서류 안내 1"
    warnings:
      - code: NO_FIXED_DATE
        show_when: { slot: has_fixed_date, in: [no, unknown] }
        text: "확정일자가 없으면 서류 미비로 탈락할 수 있어요. 신청 전에 받아 두세요."
  - id: rent_transfer_receipt
    name: "최근 3개월 월세 이체확인증"
    required: always
    source: "제출서류 안내 2"
    warnings:
      - code: PAYMENT_NOT_TRANSFER
        show_when: { slot: rent_payment_method, in: [cash, card, mixed] }
        text: "현금으로 낸 달은 이체확인증이 없어 증빙이 어려워요. 계약서상 임대인 계좌로 이체하세요."
  # 가족관계증명서, 행정정보 공동이용 사전동의서, 특별공급 유형별 추가 서류 ...

checklist_questions: # 체크리스트 조건에 필요한 추가 질문 (확정일자, 납부 방법 등)
  - id: q_fixed_date
    slot: has_fixed_date
    ui: single_choice
    options: [{ value: yes, label: "받았어요" }, { value: no, label: "안 받았어요" }, { value: unknown, label: "모르겠어요" }]
```

```yaml
# policy (초안 예시)
schedule:
  application: { start: 2026-05-06, end: 2026-05-19 }
  announcement: 2026-07-31
  account_opening: { start: 2026-08-10, end: 2026-08-14 }
contact: "서울주택도시공사 청년월세지원센터 1833-2030"
```

> 위 수치는 기획서 4절 요약에서 옮긴 것이며, **조항 번호(`source`)와 중위소득 표 값은 실제 공고문을 수집한 뒤 검수자가 확정**한다. `TBD` 값이 남아 있으면 발행이 거부된다.

## 4. 입출력 통신 규약

### 4.1 기본 규칙

| 항목      | 규칙                                                                                                    |
| --------- | ------------------------------------------------------------------------------------------------------- |
| 프로토콜  | **서버 간 HTTPS**, JSON (UTF-8). 챗봇 응답은 **SSE 스트리밍 선택 지원** (`Accept: text/event-stream`)   |
| 버전      | URL 접두사 `/v1`                                                                                        |
| 인증      | `Authorization: Bearer <API_KEY>` — 앱 서버 전용 키. 관리자 API는 별도 키(`ADMIN_API_KEY`)              |
| 접근 제한 | 가능하면 AI 서버 방화벽에서 앱 서버 IP만 허용. 브라우저에서 직접 부르지 않으므로 CORS는 열지 않음       |
| 추적      | 앱이 `X-Request-Id`를 보내면 그대로 로그·응답에 사용, 없으면 AI 서버가 생성                             |
| 계약 공유 | FastAPI가 생성한 `openapi.json`을 저장소에 커밋 → 앱 팀은 이를 보고 클라이언트 코드 작성                |
| 시간·금액 | 날짜 ISO 8601 (`2026-05-06`), 금액은 **원 단위 정수** (`600000`)                                        |
| 타임아웃  | 앱→AI: 조회 API 5초, 챗봇·설명 30초. LLM 실패 시 대체 응답 (9.2)                                        |
| 캐시      | 질문 리스트·체크리스트·정책 정보는 버전이 바뀔 때만 달라지므로 `ETag`를 붙이고, 앱 서버는 캐시해서 쓴다 |

### 4.2 엔드포인트 목록

| 메서드   | 경로                                               | 용도                                                                   | 호출 주체 |
| -------- | -------------------------------------------------- | ---------------------------------------------------------------------- | --------- |
| `GET`    | `/v1/policies/{policy_id}`                         | 발행된 정책 요약 (현재 버전, 일정, 문의처 — 앱 알림용)                 | 앱        |
| `GET`    | `/v1/policies/{policy_id}/questions`               | 자격 검토 질문 리스트 + 판정 기준 (`?version=` 생략 시 최신 발행본)    | 앱        |
| `GET`    | `/v1/policies/{policy_id}/checklist`               | 서류 체크리스트 + 표시 조건 + 경고                                     | 앱        |
| `POST`   | `/v1/chat/sessions`                                | 챗봇 세션 시작, 첫 인사 반환                                           | 앱        |
| `POST`   | `/v1/chat/sessions/{session_id}/messages`          | 사용자 자유 질문 전송 → 공고문 근거 답변                               | 앱        |
| `GET`    | `/v1/chat/sessions/{session_id}`                   | 대화 기록 조회 (재접속 시 복원)                                        | 앱        |
| `DELETE` | `/v1/chat/sessions/{session_id}`                   | 세션 삭제                                                              | 앱        |
| `POST`   | `/v1/explanations`                                 | 앱이 계산한 판정 결과(기준별 통과 여부)를 쉬운 말 + 근거 조항으로 설명 | 앱        |
| `POST`   | `/v1/policies/{policy_id}/qa`                      | 세션 없는 단발 Q&A (질문 카드의 "이게 무슨 뜻이에요?" 버튼 등)         | 앱        |
| `POST`   | `/v1/admin/documents`                              | 공고문 업로드·수집 실행 (ChromaDB 저장)                                | 관리자    |
| `POST`   | `/v1/admin/policies/{policy_id}/drafts`            | 공고문으로 질문 리스트·체크리스트·일정 초안 생성                       | 관리자    |
| `POST`   | `/v1/admin/policies/{policy_id}/{version}/publish` | 검수 끝난 초안 발행                                                    | 관리자    |
| `GET`    | `/health`                                          | 헬스체크 (ChromaDB·OpenAI 연결)                                        | 인프라    |

### 4.3 질문 리스트·체크리스트 응답

`GET /v1/policies/{policy_id}/questions`, `/checklist`는 3.3의 발행 데이터를 JSON으로 그대로 돌려준다. 공통 머리 정보만 붙는다.

```json
{
  "policy_id": "seoul-youth-rent",
  "version": "2026.1",
  "published_at": "2026-10-30T10:00:00+09:00",
  "questions": [
    {
      "id": "q_birth",
      "slot": "birth_date",
      "ui": "date",
      "prompt": "...",
      "help": "...",
      "priority": 10,
      "early_exit": true,
      "source": "공고 2.1.가",
      "citations": [{ "chunk_id": "seoul-2026-notice:2.1.가:0", "clause_path": "2.1.가", "quote": "..." }]
    }
  ],
  "criteria": [{ "id": "age", "type": "birth_date_range", "inputs": ["birth_date", "military_months"], "params": {} }]
}
```

- 앱은 `questions`를 `priority` 순으로 보여주고, `criteria`로 판정을 계산한다.
- 체크리스트는 앱이 사용자 답변에 `show_when` 조건을 적용해 항목·경고를 고른다.

### 4.4 챗봇 메시지: 요청

```json
POST /v1/chat/sessions/{session_id}/messages
{
  "text": "청년수당 받고 있으면 신청 못 해요?",
  "context": {                          // 선택. 사용자가 지금 보고 있는 화면
    "policy_id": "seoul-youth-rent",
    "current_question_id": "q_benefits"
  }
}
```

- `context.current_question_id`가 있으면 그 질문의 `source` 조항을 먼저 검색에 넣어, "이게 무슨 뜻이에요?" 같은 짧은 질문에도 맞는 답을 한다.

### 4.5 챗봇 메시지: 응답 (블록 배열)

```json
{
  "session_id": "6f1c...",
  "message_id": "msg_0003",
  "blocks": [
    {
      "type": "answer",
      "text": "네, 청년수당을 받고 있는 동안에는 서울시 청년월세지원을 함께 받을 수 없어요.",
      "citations": [
        {
          "chunk_id": "seoul-2026-notice:3:0",
          "clause_path": "3",
          "doc_title": "2026년 서울시 청년월세지원 모집공고",
          "quote": "청년수당 ... 수혜 중인 자",
          "source_url": "https://housing.seoul.go.kr/..."
        }
      ],
      "confidence": "high" // high | low  (low면 앱이 문의처 안내를 함께 표시)
    },
    { "type": "notice", "level": "info", "code": "FINAL_DECISION", "text": "정확한 수혜 여부는 청년월세지원센터(1833-2030)에서 확인할 수 있어요." }
  ],
  "related_question_id": "q_benefits", // 답변과 관련된 질문 카드 (앱이 다시 보여줄 수 있음)
  "policy_version": "2026.1"
}
```

**블록 타입 명세**

| `type`   | 필드                                | 설명                                           |
| -------- | ----------------------------------- | ---------------------------------------------- |
| `text`   | `text`                              | 일반 안내 문구 (Markdown 일부 허용: 굵게·목록) |
| `answer` | `text`, `citations[]`, `confidence` | 공고문 근거 답변                               |
| `notice` | `level`(info/warn), `code`, `text`  | 주의 문구, 대체 응답 안내                      |

### 4.6 판정 결과 설명

앱이 계산한 결과를 보내면 AI가 설명 문구를 만든다. **사용자의 답변 값은 보내지 않는다.**

```json
POST /v1/explanations
{
  "policy_id": "seoul-youth-rent",
  "version": "2026.1",
  "verdict": "NEEDS_CHECK",                 // LIKELY | NEEDS_CHECK | NOT_ELIGIBLE (앱이 계산)
  "criteria": [
    { "id": "age", "status": "PASS" },
    { "id": "housing_cost", "status": "PASS" },
    { "id": "income", "status": "UNKNOWN" }
  ]
}
```

```json
{
  "summary": "나이와 집 조건은 맞아요. 가구 소득만 확인하면 신청 가능성을 판단할 수 있어요.",
  "criteria": [
    {
      "id": "income",
      "status": "UNKNOWN",
      "explanation": "가구 소득이 기준 범위 안에 있는지 아직 알 수 없어요.",
      "how_to_resolve": "건강보험료 납부확인서로 가구 소득 구간을 확인할 수 있어요.",
      "citations": [{ "chunk_id": "seoul-2026-notice:2.2:0", "clause_path": "2.2", "quote": "..." }]
    }
  ],
  "disclaimer": "이 결과는 공고문 기준의 사전 점검이며, 최종 선정은 서울시 심사로 결정됩니다."
}
```

- `PASS`인 기준은 짧게, `FAIL`·`UNKNOWN`인 기준만 자세히 설명한다.

### 4.7 SSE 이벤트 (챗봇, 선택)

| event   | data                                  | 설명                                            |
| ------- | ------------------------------------- | ----------------------------------------------- |
| `token` | `{ "delta": "네, 청년수당을 " }`      | 답변 문구 토큰 스트리밍                         |
| `done`  | 4.5 전체 응답                         | 최종본 (앱은 이것으로 확정, 인용도 여기서 받음) |
| `error` | `{ "code": "...", "message": "..." }` | 오류                                            |

### 4.8 오류 형식

```json
{ "error": { "code": "SESSION_NOT_FOUND", "message": "세션이 없거나 만료되었습니다.", "request_id": "req_..." } }
```

| HTTP | code                                                         | 상황                                                       |
| ---- | ------------------------------------------------------------ | ---------------------------------------------------------- |
| 400  | `INVALID_REQUEST`                                            | 없는 기준 ID, 잘못된 상태 값 등                            |
| 401  | `UNAUTHORIZED`                                               | API 키 오류                                                |
| 404  | `SESSION_NOT_FOUND`, `POLICY_NOT_FOUND`, `VERSION_NOT_FOUND` |                                                            |
| 409  | `NOT_PUBLISHED`                                              | 발행된 버전 없음                                           |
| 422  | (FastAPI 기본)                                               | 스키마 검증 실패                                           |
| 429  | `RATE_LIMITED`                                               | 요청 과다                                                  |
| 503  | `LLM_UNAVAILABLE`                                            | LLM 장애 — 단, 가능한 경우 200 + `notice` 대체 응답을 우선 |

---

# Part 2. 개발 계획서

## 5. 저장소 구조

```
ai-server/
├─ pyproject.toml                # uv
├─ .env.example                  # OPENAI_API_KEY, FAST_MODEL, SMART_MODEL, EMBED_MODEL, API_KEY, ADMIN_API_KEY
├─ Dockerfile
├─ data/                         # Docker 볼륨으로 마운트
│  ├─ raw/                       # 공고문 원본 (Git 제외)
│  ├─ chroma/                    # ChromaDB 저장 폴더 (Git 제외)
│  ├─ checkpoints.sqlite         # 챗봇 대화 상태 (Git 제외)
│  └─ policies/seoul-youth-rent/
│     ├─ drafts/                 # 생성 그래프가 만든 초안 (검수 대상)
│     └─ 2026.1/                 # 발행본: questions.json, checklist.json, policy.json (Git 관리)
├─ app/
│  ├─ main.py                    # FastAPI 앱, 라우터 등록, 미들웨어(request_id, API 키 인증)
│  ├─ config.py                  # pydantic-settings
│  ├─ api/v1/
│  │  ├─ policies.py             # 정책·질문 리스트·체크리스트 조회, 단발 Q&A
│  │  ├─ chat.py                 # 챗봇 세션·메시지 (SSE 포함)
│  │  ├─ explanations.py         # 판정 결과 설명
│  │  └─ admin.py                # 수집·초안 생성·발행
│  ├─ schemas/                   # Pydantic: 요청/응답, 블록 타입, 질문·기준·서류 모델
│  ├─ agent/
│  │  ├─ generate_graph.py       # 생성 그래프 (6.1)
│  │  ├─ chat_graph.py           # 챗봇 그래프 (6.2)
│  │  ├─ explain.py              # 판정 결과 설명 (6.3)
│  │  ├─ state.py                # 그래프 상태 정의
│  │  ├─ nodes/                  # 노드 함수
│  │  └─ prompts/                # 프롬프트 템플릿 (버전 파일명: answer_v1.md)
│  ├─ rag/
│  │  ├─ ingest.py               # 파싱 → 조항 청크 → 임베딩 → ChromaDB 저장
│  │  ├─ chunker.py              # 조항 번호 기반 분할, 표 → Markdown
│  │  ├─ store.py                # ChromaDB 클라이언트·컬렉션 래퍼
│  │  └─ retriever.py            # 벡터 + BM25 검색, 결과 합치기, 정책/버전 필터
│  ├─ llm/
│  │  └─ client.py               # OpenAI SDK 래퍼 (구조화 출력, 재시도, 타임아웃)
│  └─ publish/
│     ├─ validate.py             # 발행 전 검증 (TBD 금지, source 필수, 스키마)
│     └─ repository.py           # 발행 데이터 읽기·캐시
└─ tests/
   ├─ api/                       # 응답 스키마 테스트
   ├─ rag/                       # 검색 정확도 테스트 (질문 → 정답 조항)
   └─ publish/                   # 발행 데이터 검증 테스트
```

## 6. LangGraph 에이전트 명세

### 6.1 생성 그래프 (준비 단계: 질문 리스트·체크리스트 초안)

관리자가 `POST /v1/admin/policies/{policy_id}/drafts`를 부르면 한 번 실행된다.

```
 [load_sections]   ChromaDB에서 해당 정책·버전의 조항을 목차 순으로 불러옴
        ▼
 [extract_criteria]   자격 조건 조항 → 판정 기준(criteria) 추출        (상위 모델, 구조화 출력)
        ▼
 [build_questions]    기준별로 필요한 입력(slot) → 질문·선택지·도움말 작성  (상위 모델)
        ▼
 [extract_documents]  제출서류 조항 → 서류 항목·발급처·조건·경고 추출     (상위 모델)
        ▼
 [extract_schedule]   일정 조항 → 신청 기간·발표일·계좌 개설 기한 추출   (상위 모델)
        ▼
 [validate]           스키마 검증 · 모든 항목에 source 조항 존재 확인 · 수치가 인용 원문에 있는지 대조
        │   실패 항목 ──▶ 해당 노드만 1회 재실행, 그래도 실패하면 초안에 "검수 필요" 표시
        ▼
 [save_draft]         data/policies/{id}/drafts/ 에 저장 → 사람이 검수 → publish API로 발행
```

| 노드                | LLM       | 입력 → 출력                                                                         |
| ------------------- | --------- | ----------------------------------------------------------------------------------- |
| `load_sections`     | ✗         | 정책 ID·버전 → 조항 청크 목록                                                       |
| `extract_criteria`  | 상위 모델 | 자격·제외 대상 조항 → `criteria[]` (`type`은 앱 팀과 합의한 목록에서만 고르게 제한) |
| `build_questions`   | 상위 모델 | `criteria[].inputs` → `questions[]` (해요체, 쉬운 말, `help`에 조항 요약)           |
| `extract_documents` | 상위 모델 | 제출서류 조항 → `documents[]`, `checklist_questions[]`                              |
| `extract_schedule`  | 상위 모델 | 일정 조항 → `schedule`                                                              |
| `validate`          | ✗         | 초안 → 검증 결과 (항목별 통과/실패 사유)                                            |
| `save_draft`        | ✗         | 초안 + 검증 결과 파일 저장                                                          |

### 6.2 챗봇 그래프 (서비스 단계: 공고문 Q&A)

`POST /v1/chat/sessions/{id}/messages` 한 번에 그래프가 한 번 실행된다. 같은 `session_id`를 LangGraph `thread_id`로 써서 이전 대화 맥락을 이어 간다.

```
 입력 ──▶ [router] ──┬─ 공고문 질문 ─────▶ [retrieve] ─▶ [answer] ─▶ [guard] ─▶ 응답
                     ├─ 질문 카드 도움 ──▶ [retrieve] (현재 질문의 source 조항 우선)
                     └─ 범위 밖 ─────────▶ [redirect] (정중히 안내 + 문의처) ─▶ 응답
```

| 노드       | LLM       | 입력 → 출력                                                                   |
| ---------- | --------- | ----------------------------------------------------------------------------- |
| `router`   | 빠른 모델 | 질문 + 대화 맥락 → `intent: policy_question \| question_help \| out_of_scope` |
| `retrieve` | ✗         | 질문(+ 맥락으로 보완한 검색어) → 조항 top-5 (7.2)                             |
| `answer`   | 상위 모델 | 질문 + 조항 → `answer` 블록 (사용한 `chunk_id` 목록을 구조화 출력으로 받음)   |
| `redirect` | ✗         | 고정 안내 문구 + 문의처                                                       |
| `guard`    | ✗         | 블록 검증 (8절)                                                               |

**상태 (`ChatState`)**

| 필드                                        | 타입           | 설명                            |
| ------------------------------------------- | -------------- | ------------------------------- |
| `session_id`, `policy_id`, `policy_version` | str            | 세션 시작 시 고정               |
| `messages`                                  | list           | 대화 기록 (LangGraph가 저장)    |
| `context`                                   | dict           | 사용자가 보고 있는 질문 ID 등   |
| `intent`                                    | enum           | router 결과                     |
| `retrieved`                                 | list[ChunkRef] | 이번 턴 검색 결과 (인용 검증용) |
| `blocks`                                    | list[Block]    | 이번 턴 응답 블록               |

### 6.3 판정 결과 설명

`POST /v1/explanations`는 검색이 필요 없어서 그래프 없이 함수 하나로 처리한다.

1. 요청의 기준 ID로 발행 데이터에서 `source` 조항을 찾고, ChromaDB에서 해당 조항(`clause_path`)을 직접 가져온다.
2. 상위 모델에 "판정 결과(기준별 상태) + 해당 조항"을 주고 `summary`, `explanation`, `how_to_resolve`를 구조화 출력으로 받는다.
3. 8절 가드레일을 거쳐 응답한다. 판정 자체(`verdict`, `status`)는 바꾸지 않고 그대로 돌려준다.

### 6.4 질문 순서 전략

질문 순서는 생성 그래프가 `priority`로 정하고 검수자가 확정한다. 앱은 이 순서대로 질문을 보여준다.

- **조기 탈락 우선**: 탈락 가능성이 큰 조건부터 묻는다 → 나이 → 제외 대상(현재 수혜 중인 정책) → 보증금·월세 → 무주택·명의 → 소득 → 재산.
- 조기 탈락을 판단할 수 있는 질문에는 `early_exit: true`를 붙여, 앱이 기준에 안 맞는 답을 받으면 남은 질문 없이 바로 결과를 보여줄 수 있게 한다.
- 비슷한 입력은 한 카드로 묶는다 (보증금·월세).
- 서류 관련 질문(확정일자, 납부 방법)은 자격 질문이 끝난 뒤 체크리스트 단계에서 묻는다 (`checklist_questions`).

## 7. RAG 명세

### 7.1 수집 파이프라인

1. **파싱**: PDF → 페이지별 텍스트 + 표 추출. HWP 공고문은 PDF로 변환 후 투입.
2. **구조 분할**: 공고문 번호 체계(`1.`, `가.`, `1)`, `①`)를 정규식으로 인식해 조항 트리를 만들고, **조항 하나 = 청크 하나**를 기본으로 한다. 800토큰을 넘으면 문단 기준으로 나누고, 상위 제목을 청크 앞에 붙인다 (`[2. 신청자격 > 가. 연령] ...`).
3. **표 처리**: 소득 기준표·모집 인원표는 Markdown 표로 바꿔 `content_type=table` 청크로 저장한다 (표는 나누지 않음).
4. **임베딩·저장**: OpenAI 임베딩을 계산해 ChromaDB `policy_chunks`에 `ids`·`documents`·`embeddings`·`metadatas`로 저장한다 (3.2).

### 7.2 검색

- 질의 → (a) ChromaDB 벡터 검색 top-20, (b) BM25 키워드 검색 top-20 → 두 순위를 합쳐(RRF, 순위 역수 합) **top-5**. 필터: `policy_id`, `doc_version`.
- 생성 그래프와 판정 설명은 검색 대신 **조항을 직접 조회**한다 (`clause_path`로 `get`). 자유 Q&A만 검색을 쓴다.
- 질의 확장: 사용자 구어 → 공고 용어 사전 (예: "알바" → 소득, "부모님 집" → 무주택·가구원)을 정책 데이터에 두고 키워드 검색어에 덧붙인다.

### 7.3 생성 규칙 (프롬프트 공통)

- "제공된 조항에 있는 내용만 말한다. 없으면 모른다고 하고 청년월세지원센터(1833-2030)를 안내한다."
- 답변에 사용한 `chunk_id`를 구조화 출력 필드에 넣게 한다 → guard가 실제 검색된 ID인지 확인.
- 말투: 해요체, 2~3문장, 전문 용어는 풀어서 ("기준중위소득 150%" → "가구 소득이 일정 기준 이하").
- 단정 금지: "받을 수 있습니다" 대신 "가능성이 있어요".
- 사용자 질문은 항상 `<user_input>` 구분자로 감싸 시스템 지시와 분리한다.

## 8. 가드레일

챗봇 `guard` 노드와 판정 설명, 생성 그래프의 `validate`에 공통으로 적용한다.

| 검사        | 방법                                                                                                 | 실패 시                                                                       |
| ----------- | ---------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| 스키마      | Pydantic 검증                                                                                        | 1회 재생성 → 실패 시 고정 문구로 대체                                         |
| 인용 유효성 | `citations[].chunk_id`가 이번에 검색·조회한 조항 안에 있는지                                         | 해당 인용 제거, 근거 없는 답변이면 "공고문에서 찾지 못했어요 + 문의처"로 대체 |
| 수치 일관성 | LLM 문구 속 금액·날짜를 정규식으로 뽑아 인용 원문에 있는지 대조                                      | 불일치 문장 제거 (생성 그래프는 "검수 필요" 표시)                             |
| 판정 일관성 | 설명 문구가 앱이 보낸 `verdict`와 상충하는 표현을 쓰는지 (금지어: "확실히", "무조건", "반드시 선정") | 고정 문구로 대체                                                              |
| 면책 문구   | 판정 설명 응답에 `disclaimer` 강제 삽입                                                              | —                                                                             |
| 광고 분리   | 질문·체크리스트·설명에 제휴 콘텐츠 금지 (기획서 6절)                                                 | 스키마상 필드 없음                                                            |

## 9. 비기능 요구사항

### 9.1 성능·비용 목표

| 항목                             | 목표                                                   |
| -------------------------------- | ------------------------------------------------------ |
| 질문 리스트·체크리스트·정책 조회 | p95 200ms 이하 (발행 파일을 메모리에 캐시, LLM 미사용) |
| 챗봇 답변                        | 첫 토큰 2초, 완료 6초 이하 (SSE)                       |
| 판정 결과 설명                   | p95 5초 이하                                           |
| 생성 그래프 (관리자)             | 공고문 1건 기준 수 분 이내 (실시간 아님)               |

### 9.2 장애 대응 (대체 응답)

- **질문 리스트·체크리스트는 LLM 장애와 무관하다.** 발행된 파일을 돌려주기만 하므로 LLM이 멈춰도 자격 검토 흐름은 계속된다.
- 챗봇: LLM 타임아웃(15초)·오류 시 재시도 1회 → 실패하면 `notice` 블록으로 "지금은 답변을 불러오지 못했어요. 청년월세지원센터(1833-2030)로 문의해 주세요."
- 판정 설명: 실패하면 발행 데이터의 기준별 고정 설명(`criteria[].label` + 질문 `help`)으로 대체한다.
- 임베딩 API 장애 시 BM25 키워드 검색만으로 답한다.

### 9.3 보안

- API 키는 환경변수로만 관리하고 로그에 남기지 않는다. 앱용 키와 관리자용 키를 분리한다.
- HTTPS 필수. 가능하면 앱 서버 IP만 허용한다.
- 요청 크기 제한, 분당 요청 수 제한 (앱 서버에서 1차, AI 서버에서 2차).
- 프롬프트 인젝션: 사용자 질문은 구분자로 감싸고, 출력은 스키마로 제한되어 있어 영향 범위가 작다.
