# Lexora Support Translator – Flask Web App

Web UI + Flask API for the production pipeline in
`Lexora_Language_Translation_System.ipynb`, using `facebook/nllb-200-distilled-600M`.

## Pipeline (ported from the notebook)

```
text + target language
 → language detection   (Unicode script → romanised Hinglish/Tanglish lexicon → langdetect)
 → normalisation        (NFC, zero-width chars, whitespace)
 → segmentation         (messages > 400 chars split into ~300-char sentence chunks)
 → identifier protection (URLs, e-mails, error codes, versions, API paths, products, account ids, emoji)
 → preprocessing        (elongation "pleeease", English abbreviations "pls/asap/acct")
 → NLLB beam search     (num_beams=4)
 → restore + verify     (tolerant placeholder matcher; retry PHX0 → [0] → ZZ0ZZ)
 → post-processing      (punctuation spacing; French spacing kept)
 → quality checks       (non-empty, no leftover placeholder, no repetition, not a copy, target script)
```

Supported languages: English, French, Spanish, Hindi, Tamil (the notebook's language registry).

## Structure

```
web_app/
├── app.py                 # Flask routes
├── translation_system.py  # the pipeline (Phases 3.1, 4, 5.3, 6, 7, 12 of the notebook)
├── requirements.txt
├── templates/index.html
└── static/
    ├── style.css
    └── script.js
```

## Run

```bash
conda activate tf_env
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5001 (port 5000 is used by macOS AirPlay Receiver).
Set `PORT=xxxx` to use a different port.

## API

| Method | Path             | Description                                    |
|--------|------------------|------------------------------------------------|
| GET    | `/api/languages` | Supported language names                       |
| GET    | `/api/health`    | Model / device status                          |
| POST   | `/api/detect`    | Language detection only                        |
| POST   | `/api/translate` | Full pipeline translation                      |

`POST /api/translate`

```json
{"text": "Hi, my payment failed again. Error code 404. Please resolve this ASAP.",
 "target_language": "Tamil",
 "source_language": null}
```

`source_language` is optional; leave it out (or `null`) for auto-detection.

Response (assessment I/O spec + diagnostics):

```json
{"source_language": "English",
 "target_language": "Tamil",
 "translated_text": "…பிழை குறியீடு 404…",
 "diagnostics": {"detection_status": "ok", "protected_identifiers": ["404"],
                 "identifiers_ok": true, "attempts": 1, "quality_checks": {…},
                 "success": true, "execution_time": 3.2}}
```

Unsupported source languages (e.g. German) return HTTP 400 with a clear message.
