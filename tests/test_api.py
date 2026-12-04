import unittest

from ner_api.api import create_app
from ner_api.pipeline import Entity, LABELS


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(lambda text: [Entity("Paris", "GPE", 0, 5)])
        self.client = self.app.test_client()

    def test_returns_validated_offsets(self):
        with self.assertLogs(self.app.logger, "INFO") as logs:
            response = self.client.post("/v1/entities", json={"text": "Paris greeted us."})
        body = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["count"], 1)
        self.assertEqual(body["entities"], [{"text": "Paris", "label": "GPE", "start": 0, "end": 5}])
        self.assertIn(body["request_id"], logs.output[0])
        self.assertNotIn("Paris", logs.output[0])
        self.assertEqual(self.client.post("/ner_extract", json={"text": "Paris"}).status_code, 200)

    def test_checks_json_and_text(self):
        cases = [
            ({"data": "hello"}, 415, "unsupported_media_type"),
            ({"data": "{", "content_type": "application/json"}, 400, "invalid_request"),
            ({"json": ["Paris"]}, 400, "invalid_request"),
            ({"json": {"text": "Paris", "extra": 1}}, 400, "invalid_request"),
            ({"json": {"text": "   "}}, 400, "invalid_text"),
            ({"json": {"text": 123}}, 400, "invalid_text"),
            ({"json": {"text": "\ud800"}}, 400, "invalid_text"),
            ({"json": {"text": "x" * 10_001}}, 413, "text_too_long"),
            ({"json": {"text": "x" * 66_000}}, 413, "payload_too_large"),
        ]
        for kwargs, status, code in cases:
            with self.subTest(code=code), self.assertLogs(self.app.logger, "WARNING"):
                response = self.client.post("/v1/entities", **kwargs)
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.get_json()["error"]["code"], code)

    def test_rejects_wrong_offsets_and_logs_the_failure(self):
        app = create_app(lambda text: [Entity("Paris", "GPE", 1, 6)])
        with self.assertLogs(app.logger, "ERROR") as logs:
            response = app.test_client().post("/v1/entities", json={"text": "Paris secret"})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json()["error"]["code"], "invalid_prediction")
        self.assertNotIn("Paris secret", logs.output[0])
        self.assertIn(response.get_json()["request_id"], logs.output[0])

    def test_handles_predictor_exceptions_without_logging_request_text(self):
        def throws(text):
            raise RuntimeError(text)

        app = create_app(throws)
        with self.assertLogs(app.logger, "ERROR") as logs:
            response = app.test_client().post("/v1/entities", json={"text": "private sample"})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json()["error"]["code"], "prediction_failed")
        self.assertNotIn("private sample", response.get_data(as_text=True) + logs.output[0])

    def test_provides_json_http_errors_and_health(self):
        self.assertEqual(self.client.get("/health").get_json()["label_count"], len(LABELS))
        with self.assertLogs(self.app.logger, "WARNING"):
            response = self.client.get("/v1/entities")
        self.assertEqual(response.status_code, 405)
        self.assertIn("POST", response.headers["Allow"])
        self.assertEqual(response.get_json()["error"]["code"], "method_not_allowed")


if __name__ == "__main__":
    unittest.main()
