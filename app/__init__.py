"""Flask application factory for EcoVision AI."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from app.routes import api_bp
from app.services.evaluation_service import EvaluationDataService
from app.services.inference_service import BackendInferenceService


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Create and configure the EcoVision AI Flask application."""
    load_dotenv()

    app = Flask(__name__, template_folder="templates", static_folder="static")

    project_root = Path(__file__).resolve().parent.parent
    max_mb = float(os.getenv("MAX_CONTENT_LENGTH_MB", "10"))
    checkpoint_path = os.getenv(
        "MODEL_CHECKPOINT_PATH",
        str(project_root / "models" / "checkpoints" / "best_model.pth"),
    )
    confidence_threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.50"))
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()

    app.config.update(
        SECRET_KEY=os.getenv("SECRET_KEY", "ecovision-dev-secret-key"),
        MAX_CONTENT_LENGTH=int(max_mb * 1024 * 1024),
        MODEL_CHECKPOINT_PATH=checkpoint_path,
        CONFIDENCE_THRESHOLD=confidence_threshold,
        ALLOWED_EXTENSIONS={"jpg", "jpeg", "png", "webp", "bmp"},
        ALLOWED_MIME_TYPES={
            "image/jpeg",
            "image/jpg",
            "image/png",
            "image/webp",
            "image/bmp",
        },
    )

    if test_config:
        app.config.update(test_config)

    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    service = BackendInferenceService(
        checkpoint_path=app.config["MODEL_CHECKPOINT_PATH"],
        confidence_threshold=app.config["CONFIDENCE_THRESHOLD"],
    )
    # Warm/load singleton once at startup unless explicitly disabled in tests
    if not app.config.get("DEFER_MODEL_LOAD", False):
        try:
            service.get_model()
        except Exception as exc:
            app.logger.warning("Model could not be preloaded at startup: %s", exc)

    app.extensions["inference_service"] = service
    app.extensions["evaluation_service"] = EvaluationDataService(
        evaluation_dir=app.config.get("EVALUATION_DIR")
    )
    app.register_blueprint(api_bp)

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        max_bytes = app.config.get("MAX_CONTENT_LENGTH", 0)
        max_mb_val = round(max_bytes / (1024 * 1024), 2)
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "file_too_large",
                    "message": f"Uploaded file exceeds maximum allowed size of {max_mb_val} MB.",
                }
            ),
            413,
        )

    @app.errorhandler(HTTPException)
    def handle_http_exception(err: HTTPException):
        return (
            jsonify(
                {
                    "status": "error",
                    "error": err.name.lower().replace(" ", "_"),
                    "message": err.description,
                }
            ),
            err.code or 500,
        )

    @app.errorhandler(Exception)
    def handle_unexpected_error(err: Exception):
        app.logger.exception("Unhandled server error: %s", type(err).__name__)
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "internal_server_error",
                    "message": "An unexpected error occurred while processing the request.",
                }
            ),
            500,
        )

    return app
