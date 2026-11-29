from __future__ import annotations

import html
import re
import unicodedata


def preprocess_text(text: str) -> str:
    """Apply the notebook's normalization to input for the Keras models."""
    text = unicodedata.normalize("NFKC", text)
    text = html.unescape(text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s.,!?'-]", " ", text)
    return re.sub(r"\s+", " ", text.lower()).strip()
