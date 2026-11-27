"""Read aligned BIO rows and reproduce the grouped split used in homework 2."""

import csv
import hashlib
import json
from dataclasses import dataclass

from audit_pii import normalize, parse_template
from audit_train_spans import TARGET_TYPES, bio_spans

from piimask.rules import Span

NAME_TYPES = {"FIRST_NAME", "LAST_NAME", "MIDDLE_NAME"}
SPLIT_VERSION = "piimask-v1"


@dataclass
class Example:
    text: str
    targets: list[Span]
    other_pii: list[Span]


def aligned_example(text: str, compact_tokens: list[str], tags: list[str]) -> Example:
    offsets = [i for i, char in enumerate(text) if not char.isspace()]
    spans: list[Span] = []
    other_pii = []
    name_parts: set[str] = set()
    for start, end, label in bio_spans(compact_tokens, tags):
        if label not in TARGET_TYPES:
            if start < end:
                other_pii.append((offsets[start], offsets[end - 1] + 1, label))
            continue
        if start == end:
            raise ValueError("Empty target BIO span")
        left, right = offsets[start], offsets[end - 1] + 1
        if label in NAME_TYPES:
            if name_parts and label not in name_parts and text[spans[-1][1] : left].isspace():
                spans[-1] = (spans[-1][0], right, "PERSON")
                name_parts.add(label)
                continue
            name_parts = {label}
            spans.append((left, right, "PERSON"))
        else:
            name_parts.clear()
            spans.append((left, right, label))
    return Example(text, spans, other_pii)


def find_group(parents, row_id):
    while parents[row_id] != row_id:
        parents[row_id] = parents[parents[row_id]]
        row_id = parents[row_id]
    return row_id


def add_group_keys(parents, owners, row_id, text, tokens, tags):
    template, _ = parse_template(tokens, tags)
    parents[row_id] = row_id
    for key in (("text", normalize(text)), ("template", template)):
        owner = owners.setdefault(key, row_id)
        first = find_group(parents, row_id)
        second = find_group(parents, owner)
        parents[max(first, second)] = min(first, second)


def grouped_split(path):
    parents, owners, rows = {}, {}, {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row_id, row in enumerate(csv.DictReader(handle), start=1):
            text = row["text"]
            tokens, tags = json.loads(row["tokens"]), json.loads(row["ner_tags"])
            compact_tokens = ["".join(token.split()) for token in tokens]
            if "".join(compact_tokens) != "".join(text.split()):
                continue
            add_group_keys(parents, owners, row_id, text, tokens, tags)
            rows[row_id] = aligned_example(text, compact_tokens, tags)

    groups = {row_id: find_group(parents, row_id) for row_id in rows}
    validation_groups = {
        group
        for group in set(groups.values())
        if hashlib.sha256(f"{SPLIT_VERSION}:{group}".encode()).digest()[0] < 51
    }
    validation_ids = [row_id for row_id, group in groups.items() if group in validation_groups]
    return rows, validation_ids, len(validation_groups)
