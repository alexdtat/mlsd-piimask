"""Explore lower thresholds on HW3 validation, without fitting or saving a model."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import joblib
from grouped_data import SPLIT_VERSION, grouped_split
from threadpoolctl import threadpool_limits
from train_person import Metrics, characters

from piimask.person import decode, merge_contacts_v1
from piimask.rules import detect

TRAIN = Path("data/raw/train.csv")
MODEL = Path("models/person.joblib")
GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
WORD = re.compile("[А-Яа-яЁё]+")
FULL_NAME = re.compile(r"[А-ЯЁ][а-яё]+(?: +[А-ЯЁ][а-яё]+){1,2}")


def names(row):
    for start, end, label in row.targets:
        if label == "PERSON":
            yield start, end, row.text[start:end]


def variants(name):
    """Change one name at a time, keeping all surrounding context."""
    for match in WORD.finditer(name):
        word = match.group()
        if len(word) >= 5 and word[1] != word[2]:
            i = match.start() + 1
            yield "typo", name[:i] + name[i + 1] + name[i] + name[i + 2 :]
            break
    if FULL_NAME.fullmatch(name):
        yield "initial", name[0] + ". " + name.split(" ", 1)[1].lstrip()


def visibility(text, start, end, masked):
    letters = {i for i in range(start, end) if text[i].isalpha()}
    if not letters:
        raise ValueError("Expected letters in PERSON")
    if not letters - masked:
        return "hidden"
    return "partial" if letters & masked else "visible"


def analyze(model, rows, ids):
    held_out = set(ids)
    frequency = Counter(
        word.casefold()
        for i, row in rows.items()
        if i not in held_out
        for _, _, name in names(row)
        for word in WORD.findall(name)
    )
    metrics = {t: Metrics() for t in GRID}
    slices = {key: Counter() for key in ("unseen", "rare", "common")}
    pairs = {key: Counter() for key in ("typo", "initial")}
    for i in ids:
        row = rows[i]
        contacts = detect(row.text)
        scores = model.token_scores(row.text)
        for t in GRID:
            predictions = merge_contacts_v1(contacts, decode(scores, t))
            metrics[t].add(row, predictions)
        masked = characters(merge_contacts_v1(contacts, decode(scores, model.threshold)))
        for start, end, name in names(row):
            words = WORD.findall(name)
            if not words:
                continue
            count = min(frequency[word.casefold()] for word in words)
            group = "unseen" if not count else "rare" if count <= 2 else "common"
            before = visibility(row.text, start, end, masked)
            slices[group][before] += 1
            for kind, replacement in variants(name):
                text = row.text[:start] + replacement + row.text[end:]
                after = visibility(
                    text, start, start + len(replacement), characters(model.mask_v1(text)[1])
                )
                pairs[kind][f"{before}_to_{after}"] += 1
    return {
        "thresholds": {str(t): m.report() for t, m in metrics.items()},
        "frequency_at_0.3": slices,
        "paired_at_0.3": pairs,
    }


def validation_inputs():
    reference = json.loads(Path("docs/model_validation.json").read_text())
    digest = hashlib.sha256(TRAIN.read_bytes()).hexdigest()
    if digest != reference["train_sha256"] or reference["split_version"] != SPLIT_VERSION:
        raise ValueError("Expected HW3 training data and split")
    rows, ids, _ = grouped_split(TRAIN)
    id_hash = hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()
    if id_hash != reference["validation_row_ids_sha256"]:
        raise ValueError("Unexpected validation rows")
    model = joblib.load(MODEL)
    if model.threshold != 0.3:
        raise ValueError("Expected the frozen HW3 model")
    return reference, model, rows, ids


def run():
    reference, model, rows, ids = validation_inputs()
    with threadpool_limits(limits=1):
        report = analyze(model, rows, ids)
    if report["thresholds"]["0.3"] != reference["baseline_plus_person"]["0.3"]:
        raise ValueError("Control does not reproduce HW3")
    return {
        "train_sha256": reference["train_sha256"],
        "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        "validation_row_ids_sha256": reference["validation_row_ids_sha256"],
        "validation_rows": len(ids),
        **report,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
