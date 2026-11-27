"""Evaluate contact rules on a deterministic, grouped validation split within train."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from grouped_data import SPLIT_VERSION, grouped_split

from piimask.rules import detect


def evaluate(path):
    rows, validation_ids, validation_groups = grouped_split(path)
    counts = {label: Counter() for label in ("PERSON", "PHONE", "EMAIL")}
    with_uncovered_gold = 0
    with_nonmatching_prediction = 0
    gold_email_with_whitespace = 0
    for row_id in validation_ids:
        text, gold = rows[row_id].text, rows[row_id].targets
        prediction = set(detect(text))
        expected = set(gold)
        for start, end, label in expected:
            counts[label]["gold"] += 1
            if label == "EMAIL":
                gold_email_with_whitespace += any(char.isspace() for char in text[start:end])
        for _, _, label in prediction:
            counts[label]["predicted"] += 1
        for _, _, label in prediction & expected:
            counts[label]["exact_matches"] += 1
        with_uncovered_gold += any(
            not any(left <= start and end <= right for left, right, _ in prediction)
            for start, end, _ in expected
        )
        with_nonmatching_prediction += bool(prediction - expected)

    return {
        "train_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "split_version": SPLIT_VERSION,
        "aligned_rows": len(rows),
        "fit_rows": len(rows) - len(validation_ids),
        "validation_rows": len(validation_ids),
        "validation_groups": validation_groups,
        "validation_row_ids_sha256": hashlib.sha256(
            "\n".join(map(str, validation_ids)).encode()
        ).hexdigest(),
        "validation_rows_with_uncovered_gold": with_uncovered_gold,
        "validation_rows_with_nonmatching_prediction": with_nonmatching_prediction,
        "validation_gold_email_spans_with_whitespace": gold_email_with_whitespace,
        "by_type": {
            label: {
                "gold": count["gold"],
                "predicted": count["predicted"],
                "exact_matches": count["exact_matches"],
                "precision": count["exact_matches"] / count["predicted"]
                if count["predicted"]
                else None,
                "recall": count["exact_matches"] / count["gold"] if count["gold"] else None,
            }
            for label, count in counts.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.train), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
