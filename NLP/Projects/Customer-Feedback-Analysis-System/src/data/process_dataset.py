import pandas as pd
 
from src.data.preprocess import create_sentiment, clean_batch
 
def process_dataset():
 
    print("Script Started")
 
    df = pd.read_csv("data/raw/customer_feedback.csv")
 
    print("Dataset Loaded")

    # Missing reviews become empty strings so VADER and spaCy don't fail on NaN
    df["reviews.text"] = df["reviews.text"].fillna("").astype(str)

    # The same review is often listed once per product variant. Keep one copy,
    # so a repeated review can't outweigh the others in training and the same
    # review can't end up in both the train and test sets. Drop empty reviews too.
    before = len(df)
    df = df[df["reviews.text"].str.strip() != ""]
    df = df.drop_duplicates(subset="reviews.text")
    print(f"Removed {before - len(df)} duplicate/empty reviews, {len(df)} left")

    # Random sample, NOT head() — the file is grouped by product,
    # so the first rows are a narrow slice. random_state keeps it repeatable.
    # Cap at the dataset size so small files don't raise a ValueError.
    df = df.sample(min(50000, len(df)), random_state=42)

    df["sentiment"] = df["reviews.text"].apply(create_sentiment)
 
    print("Sentiment Created")
 
    # Lowercasing + regex are fast as vectorized pandas ops,
    # so we do them here and leave only tokenizing/lemmatizing to spaCy.
    texts = df["reviews.text"].str.lower()
    texts = texts.str.replace(r"http\S+", "", regex=True)
    texts = texts.str.replace(r"[^a-zA-Z ]", "", regex=True)
 
    df["clean_review"] = clean_batch(texts)
 
    print("Cleaning Completed")
 
    df.to_csv(
 
        "data/processed/cleaned_reviews.csv",
 
        index=False
 
    )
 
    print("File Saved")