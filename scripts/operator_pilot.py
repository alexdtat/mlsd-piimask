"""Prepare two offline calibration forms, or score the participants' exported answers."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean, stdev

import joblib
from evaluate_pilot import MODEL, TEST, TEST_SHA, TRAIN, digest, records
from grouped_data import grouped_split
from train_person import LABELS, Metrics

OUTPUT = Path("data/interim/operator-pilot")
SEED = 27112026


def protocol(hw3=False):
    validation = json.loads(Path("docs/model_validation.json").read_text())
    if digest(TRAIN) != validation["train_sha256"] or digest(TEST) != TEST_SHA:
        raise ValueError("Unexpected data revision")
    _, ids, _ = grouped_split(TRAIN)
    valid = set(ids)
    test_templates = {template for _, _, template in records(TEST)}
    candidates = [
        (i, row, template)
        for i, row, template in records(TRAIN)
        if i in valid and template not in test_templates
    ]
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    modes = ["manual", "assisted"] * 2
    rng.shuffle(modes)
    tasks = {"A": [], "B": []}
    used = set()
    for label, short_mode in zip((*LABELS, "clean"), modes, strict=True):
        for long in (False, True):
            for candidate in candidates:
                row_id, row, template = candidate
                labels = {kind for _, _, kind in row.targets}
                eligible = (
                    labels == {label} if label != "clean" else not labels and not row.other_pii
                )
                if eligible and (len(row.text) > 256) == long and template not in used:
                    break
            else:
                raise ValueError(f"No calibration example for {label}, long={long}")
            used.add(template)
            other = "assisted" if short_mode == "manual" else "manual"
            for role, mode in (
                ("A", other if long else short_mode),
                ("B", short_mode if long else other),
            ):
                tasks[role].append({"id": row_id, "mode": mode})
    for role, items in tasks.items():
        rng.shuffle(items)
        manual = [item for item in items if item["mode"] == "manual"]
        assisted = [item for item in items if item["mode"] == "assisted"]
        blocks = (
            zip(manual, assisted, strict=True)
            if role == "A"
            else zip(assisted, manual, strict=True)
        )
        tasks[role] = [item for pair in blocks for item in pair]
    descriptor = {"tasks": tasks, "model": digest(MODEL), "version": 1 if hw3 else 2, "seed": SEED}
    study = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()[:16]
    selected = {task["id"] for task in tasks["A"]}
    return study, tasks, {i: row for i, row, _ in candidates if i in selected}


def prepare(hw3=False):
    study, tasks, rows = protocol(hw3)
    target = OUTPUT / study
    target.mkdir(parents=True, exist_ok=True)
    model = joblib.load(MODEL)
    mask = model.mask_v1 if hw3 else model.mask
    template = Path(__file__).with_name("operator_form.html").read_text()
    for role, assignments in tasks.items():
        items = []
        for task in assignments:
            text = rows[task["id"]].text
            spans = mask(text)[1] if task["mode"] == "assisted" else []
            items.append({**task, "text": text, "spans": spans})
        payload = json.dumps({"study": study, "role": role, "items": items}).replace("<", r"\u003c")
        html = template.replace("/*PILOT_DATA*/", payload)
        path = target / f"participant-{role}.html"
        if not path.exists():
            with path.open("x") as stream:
                stream.write(html)
        elif path.read_text() != html:
            raise ValueError(f"Existing form differs: {path}")
        print(path)


def score(paths, hw3=False):
    study, tasks, rows = protocol(hw3)
    observed = {}
    metrics = {mode: Metrics() for mode in ("manual", "assisted")}
    times = {}
    for path in paths:
        data = json.loads(path.read_text())
        role = data["role"]
        if data["study"] != study or role not in tasks or role in observed:
            raise ValueError("Need matching, different participant forms")
        answers = data["answers"]
        if len(answers) != len(tasks[role]):
            raise ValueError("Both sessions must be complete")
        observed[role] = True
        for assignment, answer in zip(tasks[role], answers, strict=True):
            i, mode = assignment["id"], assignment["mode"]
            if answer["id"] != i or answer["mode"] != mode:
                raise ValueError("Unexpected assignment")
            spans = sorted(tuple(span) for span in answer["spans"])
            end = 0
            for a, b, kind in spans:
                if kind not in LABELS or not (
                    type(a) is type(b) is int and end <= a < b <= len(rows[i].text)
                ):
                    raise ValueError("Invalid operator spans")
                end = b
            metrics[mode].add(rows[i], spans)
            seconds = answer["seconds"]
            if (
                not isinstance(answer["interrupted"], bool)
                or not math.isfinite(seconds)
                or seconds <= 0
            ):
                raise ValueError("Invalid timing")
            times[i, mode] = None if answer["interrupted"] else seconds
    deltas = [
        times[i, "manual"] - times[i, "assisted"]
        for i in rows
        if times[i, "manual"] is not None and times[i, "assisted"] is not None
    ]
    return {
        "phase": "calibration",
        "study": study,
        "paired_rows": len(rows),
        "uninterrupted_pairs": len(deltas),
        "mean_seconds_saved": mean(deltas) if deltas else None,
        "sd_paired_difference_seconds": stdev(deltas) if len(deltas) > 1 else None,
        "by_mode": {mode: metric.report() for mode, metric in metrics.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hw3", action="store_true", help="Reproduce original HW3 forms only")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    sub.add_parser("score").add_argument("results", type=Path, nargs=2)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.hw3)
    else:
        print(json.dumps(score(args.results, args.hw3), indent=2))
