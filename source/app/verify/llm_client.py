"""검증용 LLM 클라이언트. 이미지 + 텍스트를 넣고 JSON 스키마로 받는다.

LLM_PROVIDER=ollama(기본, 로컬 Qwen3-VL) | openai. 모델은 VERIFY_MODEL.
Ollama는 요청마다 문맥 길이(num_ctx)를 지정하려고 OpenAI 호환 API 대신 네이티브 /api/chat을 쓴다
(기본 4096 토큰이라 여러 쪽 계약서가 넘친다).
"""

import base64
import json
import os
import time
from dataclasses import dataclass

import httpx
from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.environ.get("LLM_PROVIDER", "ollama")
MODEL = os.environ.get("VERIFY_MODEL", "qwen3-vl:8b-instruct" if PROVIDER == "ollama" else "gpt-4.1-mini")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "16384"))
TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "180"))


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    data: dict
    seconds: float
    prompt_tokens: int = 0
    output_tokens: int = 0


def chat_json(system: str, text: str, images: list[bytes], schema: dict, retries: int = 2) -> LLMResult:
    """images: PNG 바이트 목록. 스키마에 맞는 JSON이 아니면 retries만큼 다시 묻는다."""
    last = None
    for _ in range(retries + 1):
        t = time.perf_counter()
        try:
            raw, pt, ot = (_ollama if PROVIDER == "ollama" else _openai)(system, text, images, schema)
            return LLMResult(json.loads(raw), time.perf_counter() - t, pt, ot)
        except (json.JSONDecodeError, httpx.HTTPError, KeyError) as e:
            last = e
    raise LLMError(f"LLM 응답 실패: {last}")


def _ollama(system, text, images, schema):
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text, "images": [base64.b64encode(i).decode() for i in images]},
        ],
        "format": schema,
        "options": {"temperature": 0, "num_ctx": NUM_CTX},
        "stream": False,
        "keep_alive": "30m",
    }
    res = httpx.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=TIMEOUT)
    res.raise_for_status()
    out = res.json()
    return out["message"]["content"], out.get("prompt_eval_count", 0), out.get("eval_count", 0)


def _openai(system, text, images, schema):
    from openai import OpenAI

    content = [{"type": "text", "text": text}] + [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(i).decode()}"}}
        for i in images
    ]
    res = OpenAI().chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
        response_format={"type": "json_schema", "json_schema": {"name": "result", "schema": schema}},
    )
    return res.choices[0].message.content, res.usage.prompt_tokens, res.usage.completion_tokens
