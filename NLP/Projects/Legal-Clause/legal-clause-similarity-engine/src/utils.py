
import joblib
import numpy as np
from pathlib import Path
from gensim.models import Word2Vec


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"


def load_pickle_file(filename):
    """Load a trusted pickle/joblib artifact."""
    file_path = MODEL_DIR / filename

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {file_path}"
        )

    if file_path.stat().st_size == 0:
        raise ValueError(
            f"Model file is empty: {file_path}. "
            "Export the real artifact from Google Colab."
        )

    return joblib.load(file_path)


def load_model_artifacts():
    """
    Load the trained Word2Vec model, clause vectors,
    and legal clause records.
    """

    # Load the native Gensim model
    model_path = MODEL_DIR / "word2vec_model.pkl.model"

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Word2Vec model not found: {model_path}"
        )

    if model_path.stat().st_size == 0:
        raise ValueError(
            f"Word2Vec model is empty: {model_path}"
        )

    word2vec_model = Word2Vec.load(str(model_path))

    # Load precomputed clause vectors and clause records
    clause_vectors = load_pickle_file("clause_vectors.pkl")
    clauses = load_pickle_file("clauses.pkl")

    clause_vectors = np.asarray(
        clause_vectors,
        dtype=np.float32
    )

    # Validate the artifacts
    if clause_vectors.ndim != 2:
        raise ValueError(
            "Clause vectors must be a two-dimensional array."
        )

    if len(clauses) == 0:
        raise ValueError("No legal clause records were loaded.")

    if len(clause_vectors) != len(clauses):
        raise ValueError(
            "The number of clause vectors must match "
            "the number of legal clauses."
        )

    if clause_vectors.shape[1] != word2vec_model.vector_size:
        raise ValueError(
            "Clause vector dimensions do not match "
            "the Word2Vec model."
        )

    if not np.isfinite(clause_vectors).all():
        raise ValueError(
            "Clause vectors contain invalid numeric values."
        )

    return word2vec_model, clause_vectors, clauses


def validate_query(query):
    """Validate a user-provided legal clause."""
    return isinstance(query, str) and bool(query.strip())
