"""Exercise the actual Gunicorn transport without downloading data or trained weights."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from grouped_data import Example
from load_test import request, server
from train_person import fit

from piimask.service import MAX_BODY_BYTES


def check(path):
    with server(1, path) as (port, _):
        body = b'{"text":"a@example.org"}'
        expected = {"masked_text": "[EMAIL]", "spans": [{"start": 0, "end": 13, "type": "EMAIL"}]}
        for data in (body, iter([body[:5], body[5:]])):
            if request(port, "POST", "/mask", data) != (200, expected):
                raise AssertionError("Unexpected fixed-length or chunked response")
        for size, status in ((MAX_BODY_BYTES, 200), (MAX_BODY_BYTES + 1, 413)):
            chunks = iter([body, b" " * (size - len(body))])
            code, result = request(port, "POST", "/mask", chunks)
            if code != status or (code == 200 and result != expected):
                raise AssertionError(f"Unexpected response for {size} bytes: {code}")
        for method, route, payload, expected_status in [
            ("GET", "/mask", None, 405),
            ("POST", "/mask", b"{}", 400),
            ("GET", "/absent", None, 404),
        ]:
            if request(port, method, route, payload)[0] != expected_status:
                raise AssertionError(f"Expected HTTP {expected_status}")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        path = Path(directory) / "fixture.joblib"
        model, _ = fit(
            [
                Example("Анна Иванова ждёт заказ", [(0, 12, "PERSON")], []),
                Example("Почта a@example.org", [], []),
            ]
        )
        joblib.dump(model, path)
        check(path)
    print("Gunicorn HTTP checks passed")
