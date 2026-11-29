from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from src.model_loader import load_models
from src.predictor import (
    MAX_GENERATION_WORDS,
    MAX_TOP_K,
    MIN_GENERATION_WORDS,
    MIN_TOP_K,
    PredictionError,
    PredictionService,
)


def _read_count(
    payload: dict,
    key: str,
    default: int,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise PredictionError(f"{label} must be a whole number.")
    if not minimum <= value <= maximum:
        raise PredictionError(f"{label} must be between {minimum} and {maximum}.")
    return value


def create_app(prediction_service: PredictionService | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    service = prediction_service or PredictionService(load_models())

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "models_loaded": list(service.model_names),
            }
        )

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Send a JSON request body."}), 400

        text = payload.get("text")
        model_name = payload.get("model")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Enter some text before predicting."}), 400
        if len(text) > 2000:
            return jsonify({"error": "Input must be 2,000 characters or fewer."}), 400
        if not isinstance(model_name, str) or model_name not in service.model_names:
            return jsonify({"error": "Choose one of the available models."}), 400

        try:
            top_k = _read_count(
                payload, "top_k", 5, "Top predictions", MIN_TOP_K, MAX_TOP_K
            )
            num_words = _read_count(
                payload,
                "num_words",
                10,
                "Words to generate",
                MIN_GENERATION_WORDS,
                MAX_GENERATION_WORDS,
            )
            result = service.predict(
                text=text,
                model_name=model_name,
                include_continuation=payload.get("include_continuation") is True,
                top_k=top_k,
                num_words=num_words,
            )
        except PredictionError as error:
            return jsonify({"error": str(error)}), 400
        except Exception:
            app.logger.exception("Prediction failed for model %s", model_name)
            return jsonify({"error": "Prediction failed. Check the server logs."}), 500
        return jsonify(result)

    @app.post("/generate")
    def generate():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Send a JSON request body."}), 400

        text = payload.get("text")
        model_name = payload.get("model")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Enter some text before generating a continuation."}), 400
        if len(text) > 2000:
            return jsonify({"error": "Input must be 2,000 characters or fewer."}), 400
        if not isinstance(model_name, str) or model_name not in service.model_names:
            return jsonify({"error": "Choose one of the available models."}), 400

        try:
            num_words = _read_count(
                payload,
                "num_words",
                10,
                "Words to generate",
                MIN_GENERATION_WORDS,
                MAX_GENERATION_WORDS,
            )
            result = service.generate(
                text=text,
                model_name=model_name,
                num_words=num_words,
            )
        except PredictionError as error:
            return jsonify({"error": str(error)}), 400
        except Exception:
            app.logger.exception("Text generation failed for model %s", model_name)
            return jsonify({"error": "Text generation failed. Check the server logs."}), 500
        return jsonify(result)

    @app.post("/compare")
    def compare():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Send a JSON request body."}), 400

        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Enter some text before comparing models."}), 400
        if len(text) > 2000:
            return jsonify({"error": "Input must be 2,000 characters or fewer."}), 400

        try:
            top_k = _read_count(
                payload, "top_k", 5, "Top predictions", MIN_TOP_K, MAX_TOP_K
            )
            result = service.compare(text, top_k=top_k)
        except PredictionError as error:
            return jsonify({"error": str(error)}), 400
        except Exception:
            app.logger.exception("Model comparison failed")
            return jsonify({"error": "Comparison failed. Check the server logs."}), 500
        return jsonify(result)

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify({"error": "Request body is too large."}), 413

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5056")), debug=False)
