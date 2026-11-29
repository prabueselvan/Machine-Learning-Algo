import sys
from pathlib import Path

# Add the project root to the import path so `from src...` works when this
# file is run directly (python src/models/predict.py), not only with -m.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.preprocess import analyser, create_sentiment

# Predictions use VADER instead of the trained TF-IDF model. VADER ships with a
# scored word list (~7,500 words, incl. "worst", "bad", "poor") and handles
# negation ("not bad") and contrast ("good ... but poor"). The trained model
# only knows words from our 1,048 mostly-positive reviews, so it called
# "worst product" and "Bad product" positive.
#
# VADER is given the RAW review, not clean_text(review): capitals, "!",
# "not" and "but" all change its score, and cleaning would remove them.

while True:

    # Type "quit" (or press Ctrl+C / Ctrl+D) to exit
    try:
        review = input(
            "\nEnter Review (or 'quit'): "
        )
    except (EOFError, KeyboardInterrupt):
        break

    if review.strip().lower() in ("quit", "exit", "q"):
        break

    prediction = create_sentiment(review)

    # compound runs from -1 (most negative) to +1 (most positive);
    # >= 0.05 is positive, <= -0.05 is negative, in between is neutral
    score = analyser.polarity_scores(review)["compound"]

    print(
        "\nPrediction:",
        prediction,
        f"(score {score:+.2f})"
    )
