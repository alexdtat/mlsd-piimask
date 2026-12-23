"""Paired check of contact handling with the fixed model and original HW3 splits."""

import json
from pathlib import Path

from evaluate_pilot import MODEL, TEST, TEST_SHA, digest, records
from threadpoolctl import threadpool_limits
from train_person import Metrics, characters
from validate_thresholds import validation_inputs


def compare(model, examples, reference):
    before, after = Metrics(), Metrics()
    count = changed = restored = 0
    for row in examples:
        count += 1
        old = model.mask_v1(row.text)[1]
        new = model.mask(row.text)[1]
        before.add(row, old)
        after.add(row, new)
        if old != new:
            changed += 1
            added = characters(new) - characters(old)
            restored += bool(added & characters(row.targets))
            if characters(old) - characters(new):
                raise ValueError("A previously hidden character was exposed")
    if before.report() != reference:
        raise ValueError("Baseline differs from HW3")
    return {
        "rows": count,
        "changed_rows": changed,
        "rows_with_newly_hidden_target_chars": restored,
        "original": before.report(),
        "updated": after.report(),
    }


def evaluate():
    reference, model, rows, ids = validation_inputs()
    pilot = json.loads(Path("docs/pilot_test.json").read_text())
    if digest(TEST) != TEST_SHA:
        raise ValueError("Expected the pinned test.csv")
    with threadpool_limits(limits=1):
        return {
            "threshold": model.threshold,
            "model_sha256": digest(MODEL),
            "train_sha256": reference["train_sha256"],
            "validation_row_ids_sha256": reference["validation_row_ids_sha256"],
            "test_sha256": TEST_SHA,
            "validation": compare(
                model, (rows[i] for i in ids), reference["baseline_plus_person"]["0.3"]
            ),
            "test": compare(
                model, (row for _, row, _ in records(TEST)), pilot["groups"]["all"]["model"]
            ),
        }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, sort_keys=True))
