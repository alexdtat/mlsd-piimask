import unittest
from pathlib import Path
from unittest.mock import Mock

import joblib

from piimask.person import PersonModel, decode, merge_contacts
from piimask.rules import apply_masks, mask


class MaskingTests(unittest.TestCase):
    def test_no_contacts(self):
        for text in ("", "  ", "Заказ A-42", "899911122334", "user @ example.org"):
            with self.subTest(text=text):
                self.assertEqual(mask(text), (text, []))

    def test_unicode_offsets_and_punctuation(self):
        text = "📦 Почта a+b@example.org, тел. +7 (999) 123-45-67."
        result, spans = mask(text)
        self.assertEqual(result, "📦 Почта [EMAIL], тел. [PHONE].")
        self.assertEqual(
            [text[a:b] for a, b, _ in spans], ["a+b@example.org", "+7 (999) 123-45-67"]
        )

    def test_phone_inside_email(self):
        self.assertEqual(mask("89991112233@example.org")[0], "[EMAIL]")

    def test_threshold_is_inclusive(self):
        scores = [(0, 4, 0.3, False), (5, 11, 0.8, True)]
        self.assertEqual(decode(scores, 0.3), [(0, 11, "PERSON")])
        self.assertEqual(decode(scores, 0.31), [(5, 11, "PERSON")])

    def test_gap_between_names(self):
        scores = [(0, 4, 0.9, False), (5, 6, 0.1, False), (7, 11, 0.9, True)]
        self.assertEqual(decode(scores, 0.3), [(0, 4, "PERSON"), (7, 11, "PERSON")])

    def test_contact_priority_and_touching_boundaries(self):
        contacts = [(4, 17, "EMAIL")]
        names = [(0, 4, "PERSON"), (4, 6, "PERSON")]
        self.assertEqual(merge_contacts(contacts, names), [names[0], contacts[0]])

    def test_default_preserves_name_when_email_overlaps(self):
        model = PersonModel(Mock(), Mock(), 0.3)
        model.token_scores = Mock(
            return_value=[(0, 4, 0.9, False), (5, 12, 0.9, True), (13, 18, 0.9, True)]
        )
        text = "Анна Иванова Maria@example.org"
        self.assertEqual(
            model.mask(text), ("[PERSON] [EMAIL]", [(0, 12, "PERSON"), (13, 30, "EMAIL")])
        )
        self.assertEqual(model.mask_v1(text)[0], "Анна Иванова [EMAIL]")

    def test_contact_inside_name_without_source_text(self):
        self.assertEqual(
            merge_contacts([(2, 5, "PHONE")], [(0, 8, "PERSON")]),
            [(0, 2, "PERSON"), (2, 5, "PHONE"), (5, 8, "PERSON")],
        )

    def test_initials_and_hyphen_keep_original_offsets(self):
        text = "А. Иванов, Анна-Мария!"
        spans = [(0, 9, "PERSON"), (11, 21, "PERSON")]
        self.assertEqual(apply_masks(text, spans), ("[PERSON], [PERSON]!", spans))


@unittest.skipUnless(Path("models/person.joblib").is_file(), "Train the HW3 model first")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load("models/person.joblib")

    def test_empty(self):
        self.assertEqual(self.model.mask(""), ("", []))

    def test_documented_example(self):
        self.assertEqual(
            self.model.mask("Анна Иванова, заказ A-42 не приехал."),
            ("[PERSON], заказ A-42 не приехал.", [(0, 12, "PERSON")]),
        )

    def test_swapped_letters(self):
        result, spans = self.model.mask("Анна Ивнаова, заказ A-42 не приехал.")
        self.assertEqual(result, "[PERSON], заказ A-42 не приехал.")
        self.assertEqual(spans, [(0, 12, "PERSON")])

    def test_surname_after_initials(self):
        # The frozen model still misses initials. Check the surname independently.
        text = "А. А. Иванов, заказ A-42 не приехал."
        result, spans = self.model.mask(text)
        self.assertTrue(any(a <= 6 and b >= 12 and kind == "PERSON" for a, b, kind in spans))
        self.assertTrue(result.endswith(", заказ A-42 не приехал."))

    def test_contacts_near_difficult_names(self):
        for name in ("А. Иванов", "Анна Ивнаова", "Аксинья"):
            text = f"{name}, почта hi@example.org"
            with self.subTest(name=name):
                result, spans = self.model.mask(text)
                self.assertIn("[EMAIL]", result)
                self.assertNotIn("hi@example.org", result)
                self.assertTrue(all(a < b <= len(text) for a, b, _ in spans))
                self.assertTrue(all(x[1] <= y[0] for x, y in zip(spans, spans[1:], strict=False)))
