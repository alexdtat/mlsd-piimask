"""Train the PERSON model and compare masking methods on the homework 2 split."""

import argparse
import hashlib
import json
import re
import warnings
from collections import Counter
from pathlib import Path

import joblib
from grouped_data import SPLIT_VERSION, grouped_split
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from piimask.person import TOKEN, PersonModel, decode, features, merge_contacts_v1, training_labels
from piimask.rules import contact_spans, detect

# Allow spaces or tabs next to @ and the dots in the domain.
SPACED_EMAIL = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9_+-]+(?:\.[A-Za-z0-9_+-]+)*"
    r"[ \t]*@[ \t]*(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?[ \t]*\.[ \t]*)+"
    r"[A-Za-z]{2,}(?![\w-])"
)
THRESHOLDS = (0.3, 0.5, 0.7)
LABELS = ("PERSON", "PHONE", "EMAIL")


def fit(examples):
    labels = []
    counts = Counter()

    def fit_features():
        for row in examples:
            tokens = list(TOKEN.finditer(row.text))
            names = [span for span in row.targets if span[2] == "PERSON"]
            for item, label in zip(features(tokens), training_labels(tokens, names), strict=True):
                if label is None:
                    counts["unalignable_tokens"] += 1
                    continue
                counts[label] += 1
                labels.append(label)
                yield item

    vectorizer = DictVectorizer()
    matrix = vectorizer.fit_transform(fit_features())
    classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-5)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        classifier.fit(matrix, labels)
    if list(classifier.classes_) != ["B", "I", "O"]:
        raise ValueError("Training data must contain all three BIO classes")
    return PersonModel(vectorizer, classifier, 0.5), dict(counts)


def characters(spans):
    return {i for start, end, _ in spans for i in range(start, end)}


class Metrics:
    def __init__(self):
        self.rows = Counter()
        self.by_type = {label: Counter() for label in LABELS}

    def add(self, row, predictions):
        gold, prediction = set(row.targets), set(predictions)
        masked = characters(prediction)
        target = characters(gold)
        missed = bool(target - masked)
        outside = bool(masked - target - characters(row.other_pii))
        self.rows["uncovered_target"] += missed
        self.rows["outside_any_pii"] += outside
        self.rows["uncovered_person"] += any(
            label == "PERSON" and any(i not in masked for i in range(start, end))
            for start, end, label in gold
        )
        for field, spans in (
            ("gold", gold),
            ("predicted", prediction),
            ("exact", gold & prediction),
        ):
            for _, _, label in spans:
                self.by_type[label][field] += 1

    def report(self):
        by_type = {}
        for label, counts in self.by_type.items():
            gold, pred, exact = counts["gold"], counts["predicted"], counts["exact"]
            by_type[label] = {
                "gold": gold,
                "predicted": pred,
                "exact": exact,
                "precision": exact / pred if pred else None,
                "recall": exact / gold if gold else None,
                "f1": 2 * exact / (pred + gold) if pred + gold else None,
            }
        return {"rows": self.rows, "by_type": by_type}


def experiment(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "612586403223c0a1d8f23281b8f299e20c53287ceafeca4cb33e15937853f6c6":
        raise ValueError("Expected the pinned Red Mad Robot train.csv (see docs/eda.md)")
    rows, validation_ids, group_count = grouped_split(path)
    held_out = set(validation_ids)
    model, fit_counts = fit(row for i, row in rows.items() if i not in held_out)
    baseline, email_variant = Metrics(), Metrics()
    candidates = {threshold: Metrics() for threshold in THRESHOLDS}
    for i in validation_ids:
        row = rows[i]
        contacts = detect(row.text)
        baseline.add(row, contacts)
        email_variant.add(row, contact_spans(row.text, SPACED_EMAIL))
        scores = model.token_scores(row.text)
        for threshold, metrics in candidates.items():
            metrics.add(row, merge_contacts_v1(contacts, decode(scores, threshold)))
    reports = {t: metrics.report() for t, metrics in candidates.items()}
    model.threshold = max(reports, key=lambda t: (reports[t]["by_type"]["PERSON"]["f1"], t))
    return model, {
        "train_sha256": digest,
        "split_version": SPLIT_VERSION,
        "fit_rows": len(rows) - len(validation_ids),
        "validation_rows": len(validation_ids),
        "validation_groups": group_count,
        "validation_row_ids_sha256": hashlib.sha256(
            "\n".join(map(str, validation_ids)).encode()
        ).hexdigest(),
        "training_tokens": fit_counts,
        "optimizer_iterations": int(model.classifier.n_iter_[0]),
        "baseline": baseline.report(),
        "spaced_email_only": email_variant.report(),
        "baseline_plus_person": reports,
        "selected_threshold": model.threshold,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    model, report = experiment(args.train)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
