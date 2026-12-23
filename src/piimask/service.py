"""Local HTTP interface for the trained PIIMask model."""

import json
import os

import joblib
from threadpoolctl import threadpool_limits

MAX_BODY_BYTES = 64 * 1024


def response(start_response, status, value, headers=()):
    body = json.dumps(value, ensure_ascii=False).encode("utf-8")
    start_response(
        status,
        [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"),
            *headers,
        ],
    )
    return [body]


def read_body(stream, length):
    limit = MAX_BODY_BYTES + 1 if length is None else length
    body = bytearray()
    while len(body) < limit:
        block = stream.read(min(8192, limit - len(body)))
        if not block:
            if length is not None:
                raise EOFError
            break
        body.extend(block)
    return body


def create_app():
    model = joblib.load(os.environ.get("PIIMASK_MODEL", "models/person.joblib"))

    # This dedicated sync worker keeps the same limit for its whole lifetime.
    threadpool_limits(limits=1)

    def app(environ, start_response):
        path = environ.get("PATH_INFO")
        method = environ["REQUEST_METHOD"]
        if path not in ("/mask", "/health"):
            return response(start_response, "404 Not Found", {"error": "unknown path"})
        allowed = "POST" if path == "/mask" else "GET"
        if method != allowed:
            return response(
                start_response,
                "405 Method Not Allowed",
                {"error": "unsupported method"},
                [("Allow", allowed)],
            )
        if path == "/health":
            return response(start_response, "200 OK", {"status": "ready"})
        if environ.get("CONTENT_TYPE", "").partition(";")[0].strip().lower() != "application/json":
            return response(
                start_response, "415 Unsupported Media Type", {"error": "expected JSON"}
            )
        size = environ.get("CONTENT_LENGTH") or ""
        length = None
        if size:
            if not size.isascii() or not size.isdecimal():
                return response(start_response, "400 Bad Request", {"error": "invalid length"})
            if len(size) > 10 or int(size) > MAX_BODY_BYTES:
                return response(
                    start_response, "413 Content Too Large", {"error": "body too large"}
                )
            length = int(size)
        elif not environ.get("wsgi.input_terminated"):
            return response(start_response, "411 Length Required", {"error": "length required"})
        try:
            body = read_body(environ["wsgi.input"], length)
        except Exception:
            return response(start_response, "400 Bad Request", {"error": "body read failed"})
        if len(body) > MAX_BODY_BYTES:
            return response(start_response, "413 Content Too Large", {"error": "body too large"})
        try:
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("text"), str):
                raise ValueError
            text = data["text"]
            text.encode("utf-8")
        except (ValueError, RecursionError):
            return response(
                start_response, "400 Bad Request", {"error": "expected UTF-8 text field"}
            )
        try:
            masked, spans = model.mask(text)
            result = {
                "masked_text": masked,
                "spans": [{"start": a, "end": b, "type": kind} for a, b, kind in spans],
            }
        except Exception:
            return response(start_response, "503 Service Unavailable", {"error": "masking failed"})
        return response(start_response, "200 OK", result)

    return app
