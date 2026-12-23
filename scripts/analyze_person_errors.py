"""Separate PERSON boundary mistakes from names left visible after masking."""

import json
from collections import Counter

import joblib
from evaluate_pilot import MODEL, TEST, TRAIN, digest, records
from grouped_data import grouped_split
from train_person import characters


def summarize(model, rows):
    counts = Counter()
    for row in rows:
        names = [s for s in row.targets if s[2] == "PERSON"]
        _, predictions = model.mask_v1(row.text)
        masked = characters(predictions)
        all_pii = characters(row.targets + row.other_pii)
        for start, end, kind in names:
            counts["gold"] += 1
            covered = len(masked.intersection(range(start, end)))
            if (start, end, kind) in predictions:
                counts["exact"] += 1
            elif not covered:
                counts["fully_visible"] += 1
            elif covered < end - start:
                counts["partly_visible"] += 1
            else:
                counts["fully_hidden_inexact"] += 1
        for a, b, kind in predictions:
            if kind == "PERSON" and masked.difference(all_pii).intersection(range(a, b)):
                key = (
                    "extra_with_name_overlap"
                    if any(a < end and start < b for start, end, _ in names)
                    else "extra_without_name_overlap"
                )
                counts[key] += 1
    return counts


if __name__ == "__main__":
    model = joblib.load(MODEL)
    rows, validation_ids, _ = grouped_split(TRAIN)
    print(
        json.dumps(
            {
                "model_sha256": digest(MODEL),
                "threshold": model.threshold,
                "validation": summarize(model, (rows[i] for i in validation_ids)),
                "test": summarize(model, (row for _, row, _ in records(TEST))),
            },
            indent=2,
            sort_keys=True,
        )
    )
