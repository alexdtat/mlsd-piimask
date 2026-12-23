"""Token-level PERSON detector for the local masking pipeline."""

import re
from dataclasses import dataclass

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from piimask.rules import Span, apply_masks, detect

TOKEN = re.compile(r"\w+|[^\w\s]")


def features(tokens):
    words = [match.group() for match in tokens]
    for index, word in enumerate(words):
        lower = word.casefold()
        yield {
            "word": lower,
            "left": words[index - 1].casefold() if index else "<START>",
            "right": words[index + 1].casefold() if index + 1 < len(words) else "<END>",
            "suffix2": lower[-2:],
            "suffix3": lower[-3:],
            "title": word.istitle(),
            "upper": word.isupper(),
            "digits": word.isdigit(),
            "shape": re.sub(r"(.)\1+", r"\1", "".join(map(char_shape, word))),
        }


def char_shape(char):
    if char.isupper():
        return "X"
    if char.islower():
        return "x"
    return "0" if char.isdigit() else char


def training_labels(tokens, names):
    """Ignore tokens intersecting a name whose bounds cannot be reproduced."""
    labels = ["O"] * len(tokens)
    for start, end, _ in names:
        indices = [
            i for i, token in enumerate(tokens) if token.start() < end and start < token.end()
        ]
        if not indices:
            raise ValueError("PERSON without a token")
        aligned = tokens[indices[0]].start() == start and tokens[indices[-1]].end() == end
        for j, i in enumerate(indices):
            labels[i] = ("I" if j else "B") if aligned else None
    return labels


@dataclass
class PersonModel:
    vectorizer: DictVectorizer
    classifier: LogisticRegression
    threshold: float

    def token_scores(self, text):
        tokens = list(TOKEN.finditer(text))
        if not tokens:
            return []
        matrix = self.vectorizer.transform(features(tokens))
        # sklearn sorts the three training labels alphabetically: B, I, O.
        return [
            (token.start(), token.end(), prob_b + prob_i, prob_i > prob_b)
            for token, (prob_b, prob_i, _) in zip(
                tokens, self.classifier.predict_proba(matrix), strict=True
            )
        ]

    def mask(self, text: str) -> tuple[str, list[Span]]:
        names = decode(self.token_scores(text), self.threshold)
        return apply_masks(text, merge_contacts(detect(text), names, text=text))

    def mask_v1(self, text: str) -> tuple[str, list[Span]]:
        """Reproduce HW3 only. Overlap can leave an entire name unmasked."""
        spans = merge_contacts_v1(detect(text), decode(self.token_scores(text), self.threshold))
        return apply_masks(text, spans)


def decode(scores, threshold):
    spans = []
    active = False
    for start, end, probability, inside in scores:
        if probability < threshold:
            active = False
            continue
        if inside and active:
            spans[-1] = (spans[-1][0], end, "PERSON")
        else:
            spans.append((start, end, "PERSON"))
        active = True
    return spans


def merge_contacts_v1(contacts, names):
    """Frozen HW3 policy: discard the entire overlapping name."""
    return sorted(
        contacts
        + [
            (start, end, label)
            for start, end, label in names
            if all(end <= left or right <= start for left, right, _ in contacts)
        ]
    )


def merge_contacts(
    contacts: list[Span], names: list[Span], *, text: str | None = None
) -> list[Span]:
    """Subtract ordered contact intervals from ordered, non-overlapping PERSON spans."""
    result = []
    i = 0

    def keep(left, right):
        while text is not None and left < right and text[left].isspace():
            left += 1
        while text is not None and right > left and text[right - 1].isspace():
            right -= 1
        if left < right:
            result.append((left, right, "PERSON"))

    for start, end, _ in names:
        while i < len(contacts) and contacts[i][1] <= start:
            i += 1
        while i < len(contacts) and contacts[i][0] < end:
            left, right, _ = contacts[i]
            keep(start, left)
            start = max(start, right)
            if right >= end:
                break
            i += 1
        keep(start, end)
    return sorted(contacts + result)
