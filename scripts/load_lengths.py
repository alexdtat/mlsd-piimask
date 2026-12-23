"""Isolate request size at the pilot concurrency, using the same short-token pattern."""

import json
import sys

import joblib
from evaluate_pilot import digest
from host_info import host_info
from load_review import MODEL, SECONDS, WORKERS, case, measure, payload
from load_test import request, server
from threadpoolctl import threadpool_limits


def run():
    model = joblib.load(MODEL)
    results = []
    with server(WORKERS) as (port, _), threadpool_limits(limits=1):
        for size in (4096, 8192, 16384, 32768):
            body, expected = case(model, ("a " * size)[: size - len(payload(""))])
            for _ in range(2):
                if request(port, "POST", "/mask", body) != (200, expected):
                    raise ValueError("Warmup mismatch")
            row = {"body_bytes": len(body), **measure(port, 12, [(body, expected)])}
            results.append(row)
            print(row, file=sys.stderr, flush=True)
    return {
        **host_info(),
        "workers": WORKERS,
        "seconds": SECONDS,
        "model_sha256": digest(MODEL),
        "runs": results,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
