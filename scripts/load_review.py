"""Measure the updated local API with real texts and a synthetic 64 KiB body."""

import csv
import json
import math
import platform
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from threading import Barrier, Event

import gunicorn
import joblib
from evaluate_pilot import TEST, TEST_SHA, digest
from host_info import host_info
from load_test import MODEL, request, server
from threadpoolctl import threadpool_limits

from piimask.service import MAX_BODY_BYTES

SECONDS = 30
CLIENTS = (1, 12, 32, 64, 128, 256)
WORKERS = 2


def payload(text):
    return json.dumps({"text": text}, ensure_ascii=False).encode()


def case(model, text):
    body = payload(text)
    if len(body) > MAX_BODY_BYTES:
        raise ValueError("Input exceeds API limit")
    masked, spans = model.mask(text)
    expected = {
        "masked_text": masked,
        "spans": [{"start": a, "end": b, "type": k} for a, b, k in spans],
    }
    return body, expected


def measure(port, clients, cases):
    ready = Barrier(clients + 1)
    go = Event()

    def worker(index):
        ready.wait()
        go.wait()
        times = []
        errors = Counter()
        while time.monotonic() < stop:
            body, expected = cases[index % len(cases)]
            index += clients
            begin = time.monotonic()
            try:
                status, result = request(port, "POST", "/mask", body)
                elapsed = (time.monotonic() - begin) * 1000
                if status != 200:
                    errors[str(status)] += 1
                elif result != expected:
                    errors["wrong_output"] += 1
                else:
                    times.append(elapsed)
            except (OSError, HTTPException, ValueError) as exc:
                errors[type(exc).__name__] += 1
        return times, errors

    times = []
    errors = Counter()
    with ThreadPoolExecutor(max_workers=clients) as pool:
        futures = [pool.submit(worker, i) for i in range(clients)]
        ready.wait()
        start = time.monotonic()
        stop = start + SECONDS
        go.set()
        for future in futures:
            durations, failures = future.result()
            times.extend(durations)
            errors.update(failures)
    elapsed = time.monotonic() - start
    times.sort()
    return {
        "clients": clients,
        "elapsed_s": round(elapsed, 3),
        "successes": len(times),
        "errors": errors,
        "successful_rps": round(len(times) / elapsed, 2),
        "p95_ms": round(times[math.ceil(0.95 * len(times)) - 1], 2) if times else None,
    }


def run():
    if digest(TEST) != TEST_SHA:
        raise ValueError("Expected the pinned test.csv")
    model = joblib.load(MODEL)
    with TEST.open(encoding="utf-8-sig", newline="") as stream:
        texts = [row["text"] for row in csv.DictReader(stream)]
    random.Random(42).shuffle(texts)
    # Many short tokens stress feature extraction at the JSON byte limit.
    length = MAX_BODY_BYTES - len(payload(""))
    long_text = ("a " * length)[:length]
    with threadpool_limits(limits=1):
        real = [case(model, text) for text in texts]
        limit = [case(model, long_text)]
    report = {
        **host_info(),
        "python": platform.python_version(),
        "gunicorn": gunicorn.__version__,
        "workers": WORKERS,
        "seconds": SECONDS,
        "test_sha256": TEST_SHA,
        "model_sha256": digest(MODEL),
        "test_rows": len(real),
        "test_max_body_bytes": max(len(body) for body, _ in real),
        "limit_bytes": len(limit[0][0]),
        "test": [],
        "limit": [],
    }
    with server(WORKERS) as (port, _):
        for name, cases, levels in (("test", real, CLIENTS), ("limit", limit, (1, 12))):
            for i in range(24 if name == "test" else 2):
                body, expected = cases[i % len(cases)]
                if request(port, "POST", "/mask", body) != (200, expected):
                    raise ValueError("Warmup mismatch")
            for clients in levels:
                result = measure(port, clients, cases)
                report[name].append(result)
                print(name, result, file=sys.stderr, flush=True)
                if name == "test" and (result["p95_ms"] is None or result["p95_ms"] > 100):
                    break
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
