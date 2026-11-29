import os

import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("data/processed/cleaned_reviews.csv")

# Reviews that were only stopwords (e.g. "Too") are empty after cleaning,
# and an empty string reads back from CSV as NaN. Fill instead of dropping
# so rows stay aligned with the sentiment labels.
texts = df["clean_review"].fillna("")

vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))

X = vectorizer.fit_transform(texts)

os.makedirs("models", exist_ok=True)
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print(X.shape)
