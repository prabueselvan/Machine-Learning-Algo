from pathlib import Path

import joblib
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.data.preprocess import clean_text
from src.routing.store import route_article
 
PROJECT_ROOT = Path(__file__).resolve().parents[2]
 
app = FastAPI(title="News Classification")
 
model = joblib.load(PROJECT_ROOT / "models" / "news_model.pkl")
vectorizer = joblib.load(PROJECT_ROOT / "models" / "tfidf_vectorizer.pkl")
 
 
class Article(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "src" / "api" / "static" / "index.html")
 
 
@app.post("/predict")
def predict(article: Article):
 
    X = vectorizer.transform([clean_text(article.text)])
 
    category = model.predict(X)[0]
 
    route_article(article.text, category)
 
    return {"category": category}
