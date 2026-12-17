"""Measure PIIMask over loopback with one and two local Gunicorn workers."""

import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from statistics import median

import gunicorn
import joblib

from piimask.service import MAX_BODY_BYTES

MODEL = Path("models/person.joblib")
REQUESTS = 360
TEXTS = (
    "Анна Иванова, заказ A-42 не приехал.",
    "Телефон для связи +7 (999) 123-45-67, почта client@example.org. Проверьте заказ.",
    "Заказ A-42 был передан в доставку. Прошу проверить срок. " * 12 + "Контакт test@example.org.",
)


def request(port, method, route, body=None, content_type="application/json"):
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, route, body=body, headers={"Content-Type": content_type})
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


@contextmanager
def server(workers):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        command = [
            sys.executable,
            "-m",
            "gunicorn",
            "--preload",
            "--worker-class",
            "sync",
            "--workers",
            str(workers),
            "--bind",
            f"fd://{listener.fileno()}",
            "--log-level",
            "warning",
            "piimask.service:create_app()",
        ]
        env = dict(
            os.environ,
            PIIMASK_MODEL=str(MODEL),
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )
        with subprocess.Popen(command, env=env, pass_fds=(listener.fileno(),)) as process:
            try:
                for _ in range(100):
                    if process.poll() is not None:
                        raise RuntimeError("Gunicorn exited during startup")
                    try:
                        if request(port, "GET", "/health") == (200, {"status": "ready"}):
                            break
                    except (OSError, HTTPException):
                        time.sleep(0.05)
                else:
                    raise RuntimeError("Service did not become ready")
                yield port, process.pid
            finally:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=35)


def sample(port, clients, cases):
    def send(index):
        body, expected = cases[index % len(cases)]
        start = time.perf_counter()
        try:
            status, actual = request(port, "POST", "/mask", body)
            result = str(status) if status != 200 or actual == expected else "wrong_output"
        except (OSError, HTTPException, ValueError) as exc:
            result = type(exc).__name__
        return (time.perf_counter() - start) * 1000, result

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=clients) as pool:
        results = list(pool.map(send, range(REQUESTS)))
    elapsed = time.perf_counter() - start
    durations = sorted(ms for ms, _ in results)
    statuses = Counter(result for _, result in results)
    return {
        "clients": clients,
        "requests": REQUESTS,
        "statuses": statuses,
        "errors": REQUESTS - statuses["200"],
        "successful_per_second": round(statuses["200"] / elapsed, 1),
        "median_ms": round(median(durations), 2),
        "p95_ms": round(durations[math.ceil(0.95 * len(durations)) - 1], 2),
    }


def memory_mib(master):
    children = Path(f"/proc/{master}/task/{master}/children").read_text().split()
    kib = 0
    for pid in [master, *children]:
        lines = Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines()
        kib += int(next(line for line in lines if line.startswith("Pss:")).split()[1])
    return round(kib / 1024, 1)


def run():
    model = joblib.load(MODEL)
    cases = []
    for text in TEXTS:
        masked, spans = model.mask(text)
        expected = {
            "masked_text": masked,
            "spans": [{"start": a, "end": b, "type": k} for a, b, k in spans],
        }
        cases.append((json.dumps({"text": text}, ensure_ascii=False).encode(), expected))
    scenarios = []
    for workers in (1, 2):
        with server(workers) as (port, pid):
            for i in range(24):
                body, expected = cases[i % len(cases)]
                if request(port, "POST", "/mask", body) != (200, expected):
                    raise ValueError("Warmup mismatch")
            runs = [sample(port, clients, cases) for clients in (1, 4, 12)]
            scenarios.append({"workers": workers, "runs": runs, "server_pss_mib": memory_mib(pid)})
            for method, route, body, content_type, expected_status in [
                ("GET", "/mask", None, "application/json", 405),
                ("POST", "/mask", b"{}", "application/json", 400),
                ("POST", "/mask", b"x", "text/plain", 415),
                ("POST", "/mask", b"x" * (MAX_BODY_BYTES + 1), "application/json", 413),
                ("GET", "/missing", None, "application/json", 404),
            ]:
                if request(port, method, route, body, content_type)[0] != expected_status:
                    raise ValueError(f"Expected HTTP {expected_status}")
    return {
        "cpu": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "host_ram_kib": int(Path("/proc/meminfo").read_text().split()[1]),
        "python": platform.python_version(),
        "gunicorn": gunicorn.__version__,
        "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        "utf8_request_bytes": [len(body) for body, _ in cases],
        "text_lengths": [len(s) for s in TEXTS],
        "scenarios": scenarios,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
