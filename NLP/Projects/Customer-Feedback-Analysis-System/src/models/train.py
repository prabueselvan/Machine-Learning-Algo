import os

import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)
 
from sklearn.model_selection import (
    train_test_split
)
 
df = pd.read_csv(
    "data/processed/cleaned_reviews.csv"
)
 
# Reviews that were only stopwords are empty after cleaning and read back as NaN
X = df["clean_review"].fillna("")

y = df["sentiment"]

# stratify keeps the same positive/neutral/negative mix in train and test
X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
)

# The data has changed, so the vectorizer must learn its vocabulary again.
# Fit on the training split only, so it never sees the test reviews.
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# "balanced" gives the rare labels (neutral, negative) more weight; with equal
# weights the model almost always answers "positive".
model = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)

# A new model has learned nothing yet: train it on the training split first
model.fit(X_train, y_train)

# Save both, so predict.py uses this model with its matching vectorizer
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

predictions = model.predict(X_test)
 
print(
    classification_report(
        y_test,
        predictions
    )
)
 
# Fix the label order so the grid is readable and the
# negative class always sits in the top-left corner.
labels = ["negative", "neutral", "positive"]
 
cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)
 
cm_table = pd.DataFrame(
    cm,
    index=["actual_negative", "actual_neutral", "actual_positive"],
    columns=["pred_negative", "pred_neutral", "pred_positive"]
)
 
print("\nConfusion Matrix (rows = actual, columns = predicted)")
print(cm_table)