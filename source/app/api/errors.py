"""오류 형식 (명세 5): { "error": { "code", "message", "request_id" } }"""

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def _body(request: Request, code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message, "request_id": getattr(request.state, "request_id", None)}}


async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(_body(request, exc.code, exc.message), status_code=exc.status)


async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    fields = ", ".join(".".join(str(p) for p in e["loc"][1:]) for e in exc.errors())
    return JSONResponse(_body(request, "INVALID_REQUEST", f"요청 형식이 잘못됐어요: {fields}"), status_code=422)


async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
    # 파일 내용·추출 값이 메시지에 섞일 수 있어 예외 문자열은 응답에 넣지 않는다 (명세 7)
    return JSONResponse(_body(request, "INTERNAL_ERROR", "서버 오류가 발생했어요."), status_code=500)
