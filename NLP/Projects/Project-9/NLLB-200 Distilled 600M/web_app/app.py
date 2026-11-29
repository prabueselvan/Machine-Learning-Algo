"""
Flask backend for the Lexora customer-support translator (NLLB-200 Distilled 600M).

Run:
    python app.py
Then open http://127.0.0.1:5001
"""

import os

from flask import Flask, jsonify, render_template, request

from translation_system import CONFIG, LANGUAGES, LexoraTranslationSystem, detect_language

MAX_INPUT_CHARS = 5000   # long messages are segmented into sentence chunks by the pipeline

print(f"Loading {CONFIG['checkpoint']} ...")
SYSTEM = LexoraTranslationSystem()
print(f"Model loaded on {SYSTEM.device} in {SYSTEM.translator.load_seconds:.1f}s")

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/languages", methods=["GET"])
def languages():
    return jsonify({"languages": [meta["name"] for meta in LANGUAGES.values()]})


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": CONFIG["checkpoint"], "device": SYSTEM.device})


@app.route("/api/detect", methods=["POST"])
def detect():
    data = request.get_json(silent=True) or {}
    return jsonify(detect_language(data.get("text", "")))


@app.route("/api/translate", methods=["POST"])
def translate():
    """
    Request : {"text": "...", "target_language": "Tamil", "source_language": "English" (optional)}
    Response: {"source_language", "target_language", "translated_text", "diagnostics": {...}}
    """
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    if isinstance(text, str) and len(text) > MAX_INPUT_CHARS:
        return jsonify({"error": f"Text is longer than {MAX_INPUT_CHARS} characters"}), 400

    source = data.get("source_language")
    if source in ("", "auto", "Auto-detect"):
        source = None

    try:
        response, rec = SYSTEM.translate(
            {"text": text, "target_language": data.get("target_language", ""), "source_language": source},
            return_diagnostics=True,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Translation failed")
        return jsonify({"error": f"Translation failed: {exc}"}), 500

    response["diagnostics"] = {
        "status": rec.get("status"),
        "source_specified": rec.get("source_specified"),
        "detected_language": LANGUAGES[rec["detected_lang"]]["name"] if rec.get("detected_lang") else None,
        "detection_status": rec.get("detection_status"),
        "detection_confidence": rec.get("detection_conf"),
        "detection_method": rec.get("detection_method"),
        "protected_identifiers": rec.get("protected_values", []),
        "identifiers_ok": rec.get("identifiers_ok"),
        "attempts": rec.get("attempts"),
        "placeholder_style": rec.get("placeholder_style"),
        "flag_unverified": rec.get("flag_unverified"),
        "n_chunks": rec.get("n_chunks"),
        "model_input": rec.get("model_input"),
        "quality_checks": rec.get("quality_checks", {}),
        "success": rec.get("success"),
        "execution_time": rec.get("total_seconds"),
    }
    return jsonify(response)


if __name__ == "__main__":
    # use_reloader=False so the 600M model is not loaded twice
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5001)), debug=True, use_reloader=False)
