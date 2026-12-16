"""Local HTTP interface for the trained PIIMask model."""

import json
import os

import joblib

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


def create_app():
    model = joblib.load(os.environ.get("PIIMASK_MODEL", "models/person.joblib"))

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
        size = environ.get("CONTENT_LENGTH", "")
        if not size or not size.isascii() or not size.isdecimal():
            return response(start_response, "411 Length Required", {"error": "length required"})
        if len(size) > 10 or int(size) > MAX_BODY_BYTES:
            return response(start_response, "413 Content Too Large", {"error": "body too large"})
        try:
            data = json.loads(environ["wsgi.input"].read(int(size)).decode("utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("text"), str):
                raise ValueError
            text = data["text"]
            text.encode("utf-8")
        except (ValueError, RecursionError):
            return response(
                start_response, "400 Bad Request", {"error": "expected UTF-8 text field"}
            )
        masked, spans = model.mask(text)
        return response(
            start_response,
            "200 OK",
            {
                "masked_text": masked,
                "spans": [{"start": a, "end": b, "type": kind} for a, b, kind in spans],
            },
        )

    return app
