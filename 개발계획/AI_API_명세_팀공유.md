# 정착 정Check AI 서버 API 명세 (팀 공유용)

2026-11-02 기준 · 서버 코드 `source/` · 실제 호출로 확인한 내용만 적었다.

## 1. 접속 정보

| 항목 | 값 |
| --- | --- |
| 서버 | GCP `jeongcheck-gpu` (프로젝트 `jungcheckai`, `asia-northeast3-a`, NVIDIA L4 24GB) |
| 서버 상태 | **평소에는 중지 상태.** 쓸 때 담당자가 켠다 (비용 시간당 약 $1.1) |
| Base URL | `https://34-64-55-241.sslip.io` |
| 고정 IP | `34.64.55.241` (`jeongcheck-ip`, 서버를 꺼도 유지) |
| API 문서 (Swagger) | SSH 터널에서만: `http://localhost:8000/docs` |
| OpenAPI | SSH 터널에서만: `http://localhost:8000/openapi.json` |
| 인증 | `Authorization: Bearer <API_KEY>` (`/health` 제외) |

서버 앞에 Caddy를 두어 HTTPS를 처리한다. 앱은 `127.0.0.1:8000`에서만 듣고, 외부에는 443·80만 열려 있다 (80은 HTTPS로 전환). 인증서는 Caddy가 자동으로 발급·갱신한다. 설정은 `source/deploy/Caddyfile`.

공개 주소에서는 `/docs`, `/redoc`, `/openapi.json`이 404다. 볼 때는 GCP 프로젝트 권한이 있는 사람이 아래처럼 터널을 연다. 사내망처럼 22번 포트가 막힌 곳에서는 `--tunnel-through-iap`를 붙인다.

```bash
gcloud compute instances start jeongcheck-gpu --project=jungcheckai --zone=asia-northeast3-a
gcloud compute ssh jeongcheck-gpu --project=jungcheckai --zone=asia-northeast3-a --tunnel-through-iap -- -N -L 8000:localhost:8000
# 사용 후 반드시 중지
gcloud compute instances stop jeongcheck-gpu --project=jungcheckai --zone=asia-northeast3-a
```

- 서버를 켜면 Caddy와 API가 자동으로 시작된다. 시작 명령부터 `/health`가 응답할 때까지 약 1분 걸린다 (실측 64초).
- `API_KEY`는 이 문서에 적지 않는다. 담당자에게 따로 받는다 (서버의 `/home/mungom/app/source/.env`).

## 2. 기능별 URL

| 기능 | 메서드 | 경로 | 입력 | 성공 |
| --- | --- | --- | --- | --- |
| 서버 상태 | GET | `/health` | - | 200 JSON |
| 마스킹 시작 | POST | `/v1/masking/jobs` | multipart: `file`, `doc_type` | 200 JSON |
| 마스킹 재조회 | GET | `/v1/masking/jobs/{job_id}` | - | 200 JSON |
| 미리보기 | GET | `/v1/masking/jobs/{job_id}/pages/{n}/preview.png` | `n`은 1부터 | 200 PNG |
| 마스킹 확정 | POST | `/v1/masking/jobs/{job_id}/finalize` | JSON | 200 JSON |
| 확정본 다운로드 | GET | `/v1/masking/jobs/{job_id}/result` | - | 200 PDF/PNG (**1회만**) |
| 마스킹 취소 | DELETE | `/v1/masking/jobs/{job_id}` | - | 204 |
| 서류 검증 | POST | `/v1/verifications` | multipart: `file`(확정본), `doc_type` | 200 JSON |
| 서류 간 대조 | POST | `/v1/verifications/cross-check` | JSON | 200 JSON |
| 체크 항목 조회 | GET | `/v1/checks/{doc_type}` | - | 200 JSON |

**`doc_type` 값**

| 값 | 서류 | 체크 수 |
| --- | --- | --- |
| `rent_transfer` | 월세 이체확인증 | 6 |
| `lease_contract` | 임대차계약서 | 7 |
| `family_relation` | 가족관계증명서 | 3 |
| `admin_consent` | 행정정보 공동이용 사전동의서 | 3 |

**파일 제한:** PDF·PNG·JPG, 20MB, 10쪽 이하. 암호 걸린 PDF는 받지 않는다.

## 3. 사용 순서

1. `POST /v1/masking/jobs`로 원본을 올린다.
2. `preview_url`과 `detections`로 사용자에게 가린 곳을 보여 준다.
3. `POST .../finalize`로 최종 박스를 보낸다. 이때 서버의 원본이 즉시 삭제된다.
4. `GET .../result`로 확정본을 받는다. 받은 뒤 작업이 삭제되어 다시 받을 수 없다.
5. `POST /v1/verifications`에 확정본을 올린다.
6. 4종 검증이 끝나면 각 응답의 `fields`, `unknown`, `masked`를 모아 `POST /v1/verifications/cross-check`로 보낸다.

- AI 서버는 검증 결과를 저장하지 않는다. `fields`는 앱 서버가 보관해야 한다.
- 마스킹 작업은 30분 뒤 만료된다. 서버가 재시작돼도 사라진다 (`JOB_NOT_FOUND`).
- 서버는 워커 1개로 돌고 GPU 작업을 한 번에 하나씩 처리한다. 동시 요청은 순서대로 대기한다.

## 4. 요청·응답 예시 (합성 서류)

### 마스킹 시작

```bash
curl -X POST https://34-64-55-241.sslip.io/v1/masking/jobs \
  -H "Authorization: Bearer $API_KEY" \
  -F doc_type=lease_contract -F file=@lease.pdf
```

```json
{
  "job_id": "mj_b4ab351f735d4f11",
  "doc_type": "lease_contract",
  "expires_at": "2026-11-02T01:03:03+09:00",
  "status": "masked",
  "pages": [{ "page": 1, "width": 595.0, "height": 842.0, "source": "pdf",
              "preview_url": "/v1/masking/jobs/mj_b4ab351f735d4f11/pages/1/preview.png" }],
  "detections": [{ "id": "d_0001", "page": 1, "bbox": [197.47, 199.26, 223.95, 210.18],
                   "category": "address_detail", "role": null, "detector": "regex", "confidence": 1.0,
                   "action": "mask", "label": "주소", "needs_review": false, "reason": "공통: address_detail" }],
  "recheck": { "passed": true, "residual": [] },
  "timing_ms": { "extract": 13, "detect": 243, "render": 298, "recheck": 37 }
}
```

- **마스킹 정책 (2026-11 팀 결정): 개인정보는 서류 종류와 관계없이 모두 가린다.** 이름, 주민번호 13자리, 생년월일, 전화, 계좌, 이메일, 사업자·중개사무소 등록번호, 도장, 서명이 대상이다. 주소는 시·도와 시·군·구까지만 남긴다.
- 가린 박스 안에는 무엇을 가렸는지 흰 글씨로 적힌다 (`label`). 검증 서버는 이 글씨를 읽고 "값은 있었지만 가려졌다"로 판정한다. 그래서 주민번호 전체 기재, 받는 분 표기, 날인 같은 체크를 가린 채로 PASS할 수 있다.
  - `label` 예: `이름#40217`, `주민번호`, `주민번호일부`(발급기관이 별표로 일부 가린 번호), `생년월일`, `전화번호`, `계좌번호`, `주소`, `등록번호`, `임대인 도장`, `임차인 서명`, `중개사 도장`, `가림`
  - `이름#40217`의 숫자는 서버 비밀키로 만든 가명 코드다. 같은 이름이면 서류가 달라도 같은 코드가 나와서 서류 간 대조(받는 사람 = 임대인 등)에 쓴다. 코드로 이름을 되돌릴 수는 없다.
  - 사용자가 확인 화면에서 직접 그린 박스는 무엇인지 모르므로 `가림`으로 적힌다. 검증에 필요한 값을 이 박스로만 가리면 그 체크는 UNKNOWN(또는 FAIL)이 된다.
- `category`: `name`, `rrn`, `rrn_partial`, `birth`, `phone`, `account`, `email`, `address_detail`, `biz_no`, `stamp`, `signature`
- `action`: 지금 정책에서는 항상 `mask`다 (`keep`은 정책을 다시 바꿀 때를 위해 남겨 둔 값). 원문 텍스트는 응답에 없다.
- `bbox`: `[x0, y0, x1, y1]`, 좌상단 원점. PDF는 pt, 이미지는 px.
- `needs_review: true`면 사용자에게 강조해서 보여 준다.

### 마스킹 확정

```json
// POST /v1/masking/jobs/{job_id}/finalize
{ "mask_detection_ids": ["d_0001", "d_0002"],
  "user_boxes": [{ "page": 1, "bbox": [50, 700, 150, 720] }] }

// 200
{ "job_id": "mj_b4ab351f735d4f11", "result_url": "/v1/masking/jobs/mj_b4ab351f735d4f11/result",
  "content_type": "application/pdf", "recheck": { "passed": true, "residual": [] } }
```

`mask_detection_ids`에는 최종적으로 가릴 id만 넣는다. 사용자가 해제한 것은 뺀다. 패턴 항목을 해제해서 `recheck.residual`이 생기면 앱에서 경고만 한다.

### 서류 검증

```bash
curl -X POST https://34-64-55-241.sslip.io/v1/verifications \
  -H "Authorization: Bearer $API_KEY" \
  -F doc_type=lease_contract -F file=@masked.pdf
```

```json
{
  "verification_id": "vf_12499d8ca0c44e36",
  "doc_type": "lease_contract",
  "spec_version": "2026-1440.draft4",
  "doc_type_check": { "status": "PASS", "detected_type": "주택임대차계약서", "reason": "..." },
  "overall": "FAIL",
  "overall_label": "고쳐야 해요",
  "checks": [{
    "id": "lc_fixed_date", "label": "확정일자 또는 공인중개사 날인", "channel": "ai",
    "status": "FAIL", "status_label": "고쳐야 해요",
    "reason": "1쪽 공인중개사 날인 자리에 도장이 보이지 않아요.",
    "fix_hint": "확정일자는 동주민센터나 인터넷등기소에서 받을 수 있어요. ...",
    "decided_by": "pixel",
    "evidence": { "page": 1, "quote": "1쪽 공인중개사 날인 자리" },
    "citations": [{ "clause_id": "notice:3.제출서류.①", "quote": "확정일자 또는 공인중개사 날인",
                    "heading": "3. 신청방법 및 제출서류 > ...", "page": 7, "text": "..." }]
  }],
  "fields": { "lessor_name": "박준호", "monthly_rent": 550000, "contract_start": "2026.01.15" },
  "unknown": [],
  "masked": [],
  "timing_s": { "parse": 0.3, "extract": 11.6, "ai_checks": 0.0, "total": 11.8 }
}
```

| `status` | 화면 문구 (`status_label`) | 의미 |
| --- | --- | --- |
| `PASS` | 확인됐어요 | 통과 |
| `FAIL` | 고쳐야 해요 | 문제 있음 |
| `WARN` | 살펴봐 주세요 | 확인 필요 |
| `UNKNOWN` | 판단하기 어려워요 | 흐림·가림 등으로 판단 불가 |
| `SKIP` | 없음 | 해당 없음. **화면에 표시하지 않는다** |

- `overall`: FAIL이 하나라도 있으면 `FAIL`, WARN·UNKNOWN이 있으면 `WARN`, 그 외 `PASS`. SKIP은 계산에서 뺀다.
- `doc_type_check.status`가 `FAIL`이면 `checks`가 비어 있다.
- `fields`의 키는 서류마다 다르다.
- `spec_version`의 `draft`는 체크 명세가 아직 팀 검수 전이라는 뜻이다.

### 서류 간 대조

```json
// POST /v1/verifications/cross-check
{ "documents": [
    { "doc_type": "lease_contract", "fields": { }, "unknown": [], "masked": [] },
    { "doc_type": "rent_transfer", "fields": { }, "unknown": [], "masked": [] },
    { "doc_type": "family_relation", "fields": { }, "unknown": [], "masked": [] },
    { "doc_type": "admin_consent", "fields": { }, "unknown": [], "masked": [] } ] }

// 200
{ "overall": "PASS", "overall_label": "확인됐어요",
  "checks": [{ "id": "x_required_docs", "label": "필수서류 4종 모두 제출", "channel": "rule", "status": "PASS",
               "status_label": "확인됐어요", "reason": "", "fix_hint": "", "decided_by": "rule",
               "evidence": null, "citations": null }],
  "overrides": [{ "doc_type": "rent_transfer", "check_id": "rt_months", "status": "PASS",
                  "reason": "계약 시작 이후 달의 이체 내역이 모두 있어요 (계약서와 대조)." }] }
```

- 체크 5개: `x_required_docs`, `x_recipient_is_lessor`, `x_amount_eq_rent`, `x_months_since_contract`, `x_lessor_not_family`.
- 대조할 서류가 없는 체크는 응답에서 빠진다.
- `overrides`가 오면 앱이 해당 서류의 체크 결과를 그 값으로 바꿔서 보여 준다.

### 서버 상태

```json
{ "status": "ok",
  "dependencies": {
    "ocr": { "loaded": true, "device": "gpu:0" },
    "llm": { "provider": "ollama", "model": "qwen3-vl:8b-instruct", "ok": true, "detail": "" },
    "policy_db": { "ok": true, "chunks": 172 } } }
```

`status`가 `degraded`면 LLM을 쓸 수 없는 상태다.

## 5. 오류

모든 오류는 같은 형식이고, 응답 헤더 `X-Request-Id`와 `request_id`가 같다.

```json
{ "error": { "code": "JOB_NOT_FOUND", "message": "없거나 만료된 마스킹 작업이에요.", "request_id": "42b6e128190c488a" } }
```

| HTTP | code | 상황 |
| --- | --- | --- |
| 400 | `UNSUPPORTED_FILE` | 지원하지 않는 형식, 암호 걸린 PDF, 열 수 없는 PDF |
| 400 | `UNKNOWN_DOC_TYPE` | 없는 `doc_type` |
| 400 | `INVALID_REQUEST` | 없는 탐지 id, 없는 쪽의 박스 |
| 401 | `UNAUTHORIZED` | API 키 없음 또는 틀림 |
| 404 | `JOB_NOT_FOUND` | 없거나 만료된 작업, 이미 다운로드한 결과 |
| 404 | `PAGE_NOT_FOUND` | 없는 쪽 번호 |
| 409 | `JOB_ALREADY_FINALIZED` | 이미 확정된 작업 |
| 409 | `JOB_NOT_FINALIZED` | 확정 전 결과 다운로드 |
| 413 | `FILE_TOO_LARGE` | 20MB 또는 10쪽 초과. 약 21MB를 넘으면 Caddy가 먼저 막아서 이 JSON 형식이 아닌 413이 온다 |
| 422 | `INVALID_REQUEST` | 요청 본문 형식 오류 |
| 500 | `INTERNAL_ERROR` | 서버 내부 오류 |
| 503 | `LLM_UNAVAILABLE` | 검증 모델 연결 불가 |

## 6. 처리 시간 (L4 GPU 실측)

| 작업 | 시간 |
| --- | --- |
| 마스킹 PDF 1쪽 | 약 1초 |
| 마스킹 사진 1장 | 약 4.5초 |
| 검증 서류 1건 | 7~12초, 이체확인증 3쪽 약 25초 |
| 서버를 켠 뒤 첫 검증 | 약 45초 |
| 서버 설치 직후 첫 검증 | 약 2분 |

Ollama는 일정 시간 요청이 없으면 모델을 내리므로, 오래 쉰 뒤 첫 검증도 느릴 수 있다. 앱의 요청 타임아웃은 **최소 200초**로 둔다.

## 7. 확인 결과와 알려진 문제

2026-11-03 "개인정보 전부 가림 + 박스 라벨" 반영 후 (합성 서류 + 실제 임대차계약서 1건)

| 항목 | 결과 |
| --- | --- |
| URL 호출 전체 기능 | 47/48 (2026-11-02, 이번 변경 후 다시 확인 필요) |
| 자동 테스트 | 91개 통과 |
| OCR 연속 업로드 + 검증 혼합 | 63건 오류 0 (2026-11-02, 이번 변경 후 다시 확인 필요) |
| 체크 판정 평가 | 139/143 (97%), 놓친 문제 0건, 잘못된 FAIL 1건 (서류 간 대조 묶음 13건 포함) |
| 마스킹 재현율 | 합성 27개 전 항목 100% (이름·주민번호·생년월일·전화·계좌·주소) |
| 실제 서류 | 표준임대차계약서 6쪽: 도장·서명 탐지 후 계약서 체크 7개 모두 PASS |

**알려진 문제**

1. **거래내역 오판:** 통장 거래내역 화면을 이체확인증으로 잘못 인정한다 (`doc_type_check`가 PASS, 3회 재현). 받는 분 체크가 FAIL이라 `overall`은 FAIL로 나오지만 이유 문구가 "서류 종류가 다름"이 아니다. 2026-11-03 평가에서는 거부했지만 이전에 3회 재현됐으므로 해결된 것으로 보지 않는다.
2. **사진 서류:** 사진에서는 가림 박스 라벨 글씨가 작게 그려져 잘 읽히지 않는 경우가 있다. 그 결과 행정정보 동의서 사진의 주민번호 전체 기재가 잘못된 FAIL 1건, 서명이 UNKNOWN으로 나왔고, 미날인 계약서 사진의 `lc_signatures`도 FAIL이 아니라 UNKNOWN으로 나왔다.
3. **저해상도 사진:** 상세주소 1건의 번지가 85%만 가려진 사례가 있다. 사용자 확인 화면이 꼭 필요하다.
4. **GPU 메모리:** OCR과 LLM을 함께 쓰면 GPU 메모리를 많이 쓴다. 서비스에서는 63건 동안 문제가 없었지만, 같은 GPU에서 별도 평가 프로세스를 함께 돌리면 메모리 부족이 났다. 운영 서버에서 다른 GPU 작업을 함께 돌리지 않는다.
5. **응답 차이:** 초기 명세의 `citation`은 실제로 `citations`(배열)이고, `fields`는 `{value, evidence}` 구조가 아니라 값만 들어간다. **이 문서와 `/openapi.json` 기준으로 맞춘다.** 또 명세 5.4와 달리 LLM 장애 시 부분 결과 대신 503을 반환한다.
6. **팀 검수 대기:** 체크 명세 24개 검수. (마스킹 범위는 2026-11 결정으로 정리됨: 개인정보 전부 가림, 주소는 시·구까지만 남김)

**참고: 검증 방식 비교 (2026-11-03, 합성 서류 143개 체크, 로컬 Qwen3-VL 8B)**

마스킹본 검증에서 OCR을 빼고 쪽 이미지만 LLM에 넣는 방식도 시험했다. 지금 방식(OCR + 가림 박스 라벨)을 유지한다.

| | OCR + 박스 라벨 (채택) | LLM만 (이미지 1280px) |
| --- | --- | --- |
| 전체 일치 | 139/143 (97%) | 121/143 (85%) |
| 놓친 문제 (잘못된 PASS) | 0 | 7 |
| 잘못된 FAIL | 1 | 9 |
| 처리 시간 (PDF 평균) | 14.1초 | 20.7초 |

- 차이는 도장·서명·직인 판정에서 났다. LLM만 쓰면 이 판정이 47개 중 27개만 맞았다(57%).
  - 직인이 없는 가족관계증명서 3건에 "도장이 명확히 찍혀 있음"이라고 지어냈다.
  - "임대인 서명"이라고 적힌 가림 박스를 "가려져 있으니 서명 없음"으로 읽었다. 박스 글씨의 뜻을 프롬프트로 알려 줘도 일관되게 따르지 않았다.
- 값을 옮기는 규칙 체크(64/65)와 서류 간 대조(13/13)는 두 방식이 거의 같았다.
- 결론: 도장·서명이 있는지는 마스킹 단계에서 원본을 보고 찾아 라벨로 넘기고, LLM에는 맡기지 않는다 (V4 측정 74%와 같은 경향).
