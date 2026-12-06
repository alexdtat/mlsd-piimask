"""Evaluate the fixed HW3 model on the published test and time local masking."""

import csv
import hashlib
import json
import math
import platform
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import joblib
from audit_pii import normalize, parse_template
from grouped_data import aligned_example, grouped_split
from threadpoolctl import threadpool_limits
from train_person import Metrics

from piimask.rules import detect

TRAIN = Path("data/raw/train.csv")
TEST = Path("data/raw/test.csv")
MODEL = Path("models/person.joblib")
TEST_SHA = "6bf544a380a3ee5bec94b946124bea3afaecce49e734679ad0f0c0e7c12977bb"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream), 1):
            text = row["text"]
            tokens, tags = json.loads(row["tokens"]), json.loads(row["ner_tags"])
            compact = ["".join(token.split()) for token in tokens]
            if "".join(text.split()) == "".join(compact):
                template, _ = parse_template(tokens, tags)
                yield i, aligned_example(text, compact, tags), template


def evaluate():
    validation = json.loads(Path("docs/model_validation.json").read_text())
    if digest(TRAIN) != validation["train_sha256"] or digest(TEST) != TEST_SHA:
        raise ValueError("Dataset revision differs from the pilot protocol")
    rows, validation_ids, _ = grouped_split(TRAIN)
    fit = rows.keys() - set(validation_ids)
    seen_templates = {template for i, _, template in records(TRAIN) if i in fit}
    seen_texts = {normalize(rows[i].text) for i in fit}

    start = perf_counter_ns()
    model = joblib.load(MODEL)
    load_ms = (perf_counter_ns() - start) / 1e6
    if model.threshold != validation["selected_threshold"]:
        raise ValueError("Pilot threshold differs from the selected validation threshold")
    results = defaultdict(lambda: {"B0": Metrics(), "model": Metrics()})
    sizes, latencies = Counter(), defaultdict(list)
    duplicate_rows = 0
    with threadpool_limits(limits=1):
        model.mask("Анна Иванова, заказ A-42 не приехал.")
        for _, row, template in records(TEST):
            length = "short" if len(row.text) <= 256 else "long"
            familiarity = "seen_template" if template in seen_templates else "new_template"
            duplicate_rows += normalize(row.text) in seen_texts
            start = perf_counter_ns()
            _, prediction = model.mask(row.text)
            latencies[length].append((perf_counter_ns() - start) / 1e6)
            baseline = detect(row.text)
            for group in ("all", familiarity, length):
                sizes[group] += 1
                results[group]["model"].add(row, prediction)
                results[group]["B0"].add(row, baseline)
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    with TEST.open(encoding="utf-8-sig", newline="") as stream:
        total = sum(1 for _ in csv.DictReader(stream))
    return {
        "train_sha256": digest(TRAIN),
        "test_sha256": digest(TEST),
        "model_sha256": digest(MODEL),
        "threshold": model.threshold,
        "excluded_unaligned_rows": total - sizes["all"],
        "normalized_test_texts_matching_fit": duplicate_rows,
        "groups": {
            g: {"rows": sizes[g], **{k: v.report() for k, v in methods.items()}}
            for g, methods in results.items()
        },
        "timing": {
            "cpu": cpu,
            "host_ram_kib": int(Path("/proc/meminfo").read_text().split()[1]),
            "python": platform.python_version(),
            "native_threads": 1,
            "joblib_load_ms_after_imports": round(load_ms, 3),
            "mask_ms": {
                g: {
                    "n": len(v),
                    "median": round(median(v), 4),
                    "p95": round(sorted(v)[math.ceil(0.95 * len(v)) - 1], 4),
                }
                for g, v in latencies.items()
            },
        },
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, sort_keys=True))
