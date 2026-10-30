"""V0 로컬 LLM 확인: Ollama의 OpenAI 호환 API로 Qwen3-VL에 서류 이미지+텍스트를 주고 JSON 스키마로 받는다.

확인 항목: 이미지 입력, JSON 스키마 강제(response_format), 응답 시간, GPU 사용(ollama ps)
실행: uv run python scripts/check_llm.py [모델명]   (기본 qwen3-vl:8b-instruct)
"""

import base64
import json
import subprocess
import sys
import time
from pathlib import Path

import pymupdf
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
OLLAMA = Path.home() / "AppData/Local/Programs/Ollama/ollama.exe"
SAMPLE = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "tests/fixtures/verify/rt_ok/masked.pdf")

SCHEMA = {
    "type": "object",
    "properties": {
        "doc_kind": {"type": "string", "description": "서류 종류 (예: 계좌이체 확인증)"},
        "transfer_date": {"type": ["string", "null"], "description": "이체 일자 YYYY-MM-DD"},
        "amount": {"type": ["integer", "null"], "description": "이체 금액(원)"},
        "recipient_name": {"type": ["string", "null"]},
        "recipient_account": {"type": ["string", "null"]},
        "masked_fields": {"type": "array", "items": {"type": "string"}, "description": "검은 박스로 가려진 항목 이름"},
    },
    "required": ["doc_kind", "transfer_date", "amount", "recipient_name", "recipient_account", "masked_fields"],
}


def page_image_b64(pdf: Path, max_side: int = 1280) -> str:
    with pymupdf.open(pdf) as d:
        page = d[0]
        zoom = max_side / max(page.rect.width, page.rect.height)
        png = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
    return base64.b64encode(png).decode()


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen3-vl:8b-instruct"
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    with pymupdf.open(SAMPLE) as d:
        text = d[0].get_text()

    messages = [
        {"role": "system", "content": "너는 한국 서류에서 값을 정확히 옮겨 적는 도우미다. 보이는 값만 적고, 없거나 가려졌으면 null."},
        {"role": "user", "content": [
            {"type": "text", "text": f"아래는 서류 1쪽 이미지와 그 텍스트다. 스키마대로 JSON으로 답하라.\n<page_text>\n{text}\n</page_text>"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{page_image_b64(SAMPLE)}"}},
        ]},
    ]
    for attempt in ("1차(모델 로딩 포함)", "2차"):
        t = time.perf_counter()
        res = client.chat.completions.create(
            model=model, messages=messages, temperature=0,
            response_format={"type": "json_schema", "json_schema": {"name": "transfer", "schema": SCHEMA}},
        )
        elapsed = time.perf_counter() - t
        content = res.choices[0].message.content
        print(f"[{attempt}] {elapsed:.1f}s, 토큰 in {res.usage.prompt_tokens} / out {res.usage.completion_tokens}")
    data = json.loads(content)
    print(json.dumps(data, ensure_ascii=False, indent=2))
    print(subprocess.run([str(OLLAMA), "ps"], capture_output=True, text=True, encoding="utf-8").stdout)


if __name__ == "__main__":
    main()
