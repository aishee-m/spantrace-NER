from dataclasses import asdict
import json
import logging
from time import perf_counter
from uuid import uuid4

from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException

from .pipeline import LABELS, SpacyPipeline, validate_entities


MAX_TEXT_LENGTH = 10_000
MAX_BODY_BYTES = 64 * 1024


def create_app(predictor=None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
    app.logger.setLevel(logging.INFO)
    predict = SpacyPipeline() if predictor is None else predictor

    @app.before_request
    def begin_request():
        g.request_id = uuid4().hex
        g.started_at = perf_counter()

    def record(level, event, **metadata):
        elapsed = round((perf_counter() - g.started_at) * 1000, 2)
        app.logger.log(level, "%s", json.dumps({
            "event": event, "request_id": g.request_id,
            "duration_ms": elapsed, **metadata,
        }, sort_keys=True))

    def problem(status, code, message, *, level=logging.WARNING):
        record(level, "request_failed", status=status, error_code=code)
        return jsonify(
            request_id=g.request_id,
            error={"code": code, "message": message},
        ), status

    @app.errorhandler(HTTPException)
    def handle_http_error(error):
        status = error.code
        details = {
            404: ("not_found", "This endpoint does not exist."),
            405: ("method_not_allowed", "This method is unavailable for this endpoint."),
            413: ("payload_too_large", "The JSON body exceeds 64 KiB."),
        }
        code, message = details.get(status, ("http_error", "The request could not be completed."))
        body, _ = problem(status, code, message)
        response = error.get_response()
        response.content_type = body.content_type
        response.set_data(body.get_data())
        return response

    @app.get("/health")
    def health():
        return jsonify(status="ok", label_count=len(LABELS))

    @app.post("/ner_extract")
    @app.post("/v1/entities")
    def extract():
        if not request.is_json:
            return problem(415, "unsupported_media_type", "Send the request as application/json.")

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or payload.keys() != {"text"}:
            return problem(400, "invalid_request", "Send a JSON object with a single text field.")

        text = payload["text"]
        if not isinstance(text, str) or not text.strip():
            return problem(400, "invalid_text", "The text field must be a non-blank string.")
        if len(text) > MAX_TEXT_LENGTH:
            return problem(413, "text_too_long", "The text field exceeds 10,000 characters.")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            return problem(400, "invalid_text", "The text field must contain valid Unicode.")

        try:
            entities = predict(text)
        except Exception:
            return problem(500, "prediction_failed", "Entity prediction failed.", level=logging.ERROR)
        try:
            validate_entities(text, entities)
        except (TypeError, ValueError):
            return problem(500, "invalid_prediction", "Entity prediction failed.", level=logging.ERROR)

        record(logging.INFO, "entities_extracted", status=200,
               characters=len(text), entity_count=len(entities))
        return jsonify(
            request_id=g.request_id,
            count=len(entities),
            entities=[asdict(entity) for entity in entities],
        )

    return app
