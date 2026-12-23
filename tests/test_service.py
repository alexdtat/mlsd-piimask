import json
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import joblib

from piimask.person import PersonModel, merge_contacts
from piimask.service import MAX_BODY_BYTES, create_app


class OverlapTests(unittest.TestCase):
    def test_middle_and_multiple_contacts(self):
        text = "А x@y.ru Б 89991112233 В"
        contacts = [(2, 8, "EMAIL"), (11, 22, "PHONE")]
        spans = merge_contacts(contacts, [(0, len(text), "PERSON")], text=text)
        self.assertEqual([text[a:b] for a, b, _ in spans], ["А", "x@y.ru", "Б", "89991112233", "В"])

    def test_shared_contact_and_touching_names(self):
        names = [(0, 3, "PERSON"), (3, 5, "PERSON"), (5, 9, "PERSON"), (9, 10, "PERSON")]
        self.assertEqual(
            merge_contacts([(2, 7, "EMAIL")], names, text="abcdefghij"),
            [(0, 2, "PERSON"), (2, 7, "EMAIL"), (7, 9, "PERSON"), (9, 10, "PERSON")],
        )


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.model = PersonModel(Mock(), Mock(), 0.3)
        self.model.token_scores = Mock()
        self.model.token_scores.return_value = []
        with (
            patch("piimask.service.joblib.load", return_value=self.model),
            patch("piimask.service.threadpool_limits") as limit,
        ):
            self.app = create_app()
            limit.assert_called_once_with(limits=1)

    def call(self, status, body=b'{"text":""}', **extra):
        env = {
            "PATH_INFO": "/mask",
            "REQUEST_METHOD": "POST",
            "CONTENT_TYPE": "application/json; charset=utf-8",
            "CONTENT_LENGTH": str(len(body)),
            "wsgi.input": BytesIO(body),
            **extra,
        }
        start = Mock()
        raw = b"".join(self.app(env, start))
        code, headers = start.call_args.args
        self.assertEqual(int(code.split()[0]), status)
        self.assertEqual(dict(headers)["Cache-Control"], "no-store")
        self.assertEqual(int(dict(headers)["Content-Length"]), len(raw))
        result = json.loads(raw)
        if status >= 400:
            self.assertEqual(set(result), {"error"})
            self.assertNotIn(b"secret", raw)
        return result

    def test_email_overlaps_name(self):
        self.model.token_scores.return_value = [
            (0, 4, 0.9, False),
            (5, 12, 0.9, True),
            (13, 18, 0.9, True),
        ]
        body = json.dumps({"text": "Анна Иванова Maria@example.org"}).encode()
        result = self.call(200, body)
        self.assertEqual(result["masked_text"], "[PERSON] [EMAIL]")
        self.assertEqual(
            result["spans"],
            [
                {"start": 0, "end": 12, "type": "PERSON"},
                {"start": 13, "end": 30, "type": "EMAIL"},
            ],
        )

    def test_routes(self):
        self.assertEqual(
            self.call(200, PATH_INFO="/health", REQUEST_METHOD="GET"), {"status": "ready"}
        )
        self.call(405, REQUEST_METHOD="GET")
        self.call(404, PATH_INFO="/absent")
        self.call(415, CONTENT_TYPE="text/plain")
        self.call(411, CONTENT_LENGTH="")
        self.call(400, CONTENT_LENGTH="abc")
        self.model.token_scores.assert_not_called()

    def test_body_limit(self):
        body = b'{"text":""}'.ljust(MAX_BODY_BYTES)
        for extra in ({}, {"CONTENT_LENGTH": "", "wsgi.input_terminated": True}):
            self.assertEqual(self.call(200, body, **extra)["masked_text"], "")
            self.call(413, body + b" ", **extra)

    def test_bad_input(self):
        for body in (b"{", b'{"text":null}', b'{"text":1}', b"[]", b"\xff", b"{}"):
            self.call(400, body)
        self.call(400, CONTENT_LENGTH="25")
        stream = Mock()
        stream.read.side_effect = ConnectionResetError("secret")
        self.call(400, **{"wsgi.input": stream})
        self.model.token_scores.assert_not_called()

    def test_failure_does_not_echo_input(self):
        self.model.token_scores.side_effect = RuntimeError("secret")
        self.call(503, b'{"text":"secret"}')


@unittest.skipUnless(Path("models/person.joblib").is_file(), "Train HW3 first")
class TrainedServiceTests(unittest.TestCase):
    def test_overlap_with_real_model(self):
        model = joblib.load("models/person.joblib")
        text = "Анна Иванова Maria@example.org"
        self.assertEqual(
            model.mask(text), ("[PERSON] [EMAIL]", [(0, 12, "PERSON"), (13, 30, "EMAIL")])
        )
