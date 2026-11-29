
# from src.data.load import load_data
# from src.data.preprocess import create_sentiment


# df = load_data("data/raw/customer_feedback.csv")

# # Missing reviews become empty strings so VADER doesn't fail on NaN
# df["sentiment"] = df["reviews.text"].fillna("").astype(str).apply(create_sentiment)
# print(df[["reviews.text", "sentiment"]])


# from src.data.preprocess import clean_text, clean_batch, process_dataset

# sample = """This product is AMAZING!!! I bought 2 units."""

# print (clean_text(sample))

from src.data.process_dataset import process_dataset
process_dataset()