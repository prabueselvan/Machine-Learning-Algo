# Lifecycle stage 9 — Model Deployment (hand-off)
from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.data.preprocess import analyser, clean_text, create_sentiment

# Paths are built from this file's location, so the app works no matter
# which folder uvicorn is started from.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Customer Feedback Sentiment API")

# The trained TF-IDF + Logistic Regression model (from src/models/train.py)
model = joblib.load(PROJECT_ROOT / "models" / "sentiment_model.pkl")
vectorizer = joblib.load(PROJECT_ROOT / "models" / "tfidf_vectorizer.pkl")


class Review(BaseModel):
    text: str
    # Which algorithm to use: "tfidf" (the model trained in this project)
    # or "vader" (NLTK's rule-based scorer)
    model: Literal["tfidf", "vader"] = "tfidf"


def predict_vader(text: str) -> dict:
    # VADER gets the RAW text: capitals, "!", "not" and "but" change its
    # score, and clean_text() would remove them.
    scores = analyser.polarity_scores(text)
    return {
        "name": "VADER",
        "description": "Rule-based lexicon of ~7,500 scored words (NLTK)",
        "sentiment": create_sentiment(text),
        "score": round(scores["compound"], 2),  # -1 (negative) to +1 (positive)
        "breakdown": {
            "negative": round(scores["neg"], 2),
            "neutral": round(scores["neu"], 2),
            "positive": round(scores["pos"], 2),
        },
    }


def predict_tfidf(text: str) -> dict:
    # The trained model needs the same cleaning it was trained with
    X = vectorizer.transform([clean_text(text)])
    probs = model.predict_proba(X)[0]
    best = probs.argmax()
    return {
        "name": "TF-IDF + Logistic Regression",
        "description": "Trained on 1,048 product reviews (this project)",
        "sentiment": model.classes_[best],
        "confidence": round(float(probs[best]), 2),
        "breakdown": {
            label: round(float(p), 2) for label, p in zip(model.classes_, probs)
        },
    }


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/predict")
def predict(review: Review):
    if not review.text.strip():
        raise HTTPException(status_code=422, detail="Please enter some text.")

    if review.model == "vader":
        return predict_vader(review.text)
    return predict_tfidf(review.text)
