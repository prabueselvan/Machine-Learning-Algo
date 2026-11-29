
import re
import nltk
import spacy

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


# Preserve important legal negation words
LEGAL_NEGATIONS = {"no", "not", "nor", "never"}

# Load English stop words
STOP_WORDS = set(stopwords.words("english")) - LEGAL_NEGATIONS

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")


def preprocess_text(text):
    """
    Preprocess a legal clause for Word2Vec training
    and similarity retrieval.

    Steps:
    1. Handle missing or empty text
    2. Convert to lowercase
    3. Remove URLs and email addresses
    4. Remove numbers
    5. Remove punctuation and special characters
    6. Tokenize text
    7. Remove stop words
    8. Lemmatize tokens

    Returns:
        list[str]: Preprocessed tokens
    """

    if not isinstance(text, str) or not text.strip():
        return []

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs and email addresses
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)

    # 3. Remove punctuation and special characters.
    # Keep only English letters and whitespace.
    text = re.sub(r"[^a-z\s]", " ", text)

    # 4. Tokenize
    tokens = word_tokenize(text)

    # 5. Remove stop words and one-character tokens
    tokens = [
        token
        for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]

    # 6. Lemmatize
    doc = nlp(" ".join(tokens))

    processed_tokens = [
        token.lemma_
        for token in doc
        if not token.is_space
    ]

    return processed_tokens
