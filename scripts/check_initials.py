"""Locate exposed letters in the synthetic initial cases at the frozen threshold."""

import json
from collections import Counter

from train_person import characters
from validate_thresholds import names, validation_inputs, variants


def check():
    _, model, rows, ids = validation_inputs()
    counts = Counter()
    for i in ids:
        row = rows[i]
        for start, end, name in names(row):
            for kind, replacement in variants(name):
                if kind != "initial":
                    continue
                text = row.text[:start] + replacement + row.text[end:]
                hidden = characters(model.mask_v1(text)[1])
                remaining = {start + j for j, c in enumerate(replacement) if j and c.isalpha()}
                initial = "masked" if start in hidden else "open"
                rest = (
                    "masked"
                    if remaining <= hidden
                    else "partly_open"
                    if remaining & hidden
                    else "open"
                )
                counts[f"initial_{initial}_rest_{rest}"] += 1
    return counts


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, sort_keys=True))
