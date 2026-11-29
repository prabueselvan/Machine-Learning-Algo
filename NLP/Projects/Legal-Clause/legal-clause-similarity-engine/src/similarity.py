
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import preprocess_text


def clause_to_vector(clause_text, word2vec_model):
    """
    Convert a legal clause into a single vector by averaging
    the Word2Vec vectors of its preprocessed words.
    """
    tokens = preprocess_text(clause_text)

    word_vectors = [
        word2vec_model.wv[word]
        for word in tokens
        if word in word2vec_model.wv
    ]

    if not word_vectors:
        return np.zeros(word2vec_model.vector_size, dtype=np.float32)

    return np.mean(word_vectors, axis=0).astype(np.float32)


def retrieve_top_k(
    query,
    word2vec_model,
    clause_vectors,
    clauses,
    top_k=5,
    clause_type=None,
):
    """
    Retrieve the Top-K legal clauses most similar to a query.

    Args:
        query: Input legal clause or sentence.
        word2vec_model: Trained Gensim Word2Vec model.
        clause_vectors: Precomputed NumPy array of clause vectors.
        clauses: List of dictionaries containing clause_text and clause_type.
        top_k: Maximum number of results to return.
        clause_type: Optional clause category to restrict results to.

    Returns:
        List of dictionaries containing matching clauses and similarity scores.
    """

    if not isinstance(query, str) or not query.strip():
        return []

    if len(clauses) == 0 or len(clause_vectors) == 0:
        return []

    # 1. Convert the query to a vector
    query_vector = clause_to_vector(query, word2vec_model)

    # 2. Handle queries with no known vocabulary words
    if np.linalg.norm(query_vector) == 0:
        return []

    # 3. Validate the stored vectors
    clause_vectors = np.asarray(clause_vectors, dtype=np.float32)

    if (
        clause_vectors.ndim != 2
        or len(clause_vectors) != len(clauses)
        or clause_vectors.shape[1] != len(query_vector)
    ):
        raise ValueError(
            "Clause vectors must match the number of clauses "
            "and the Word2Vec vector dimensions."
        )

    # 4. Calculate cosine similarity against all clauses
    scores = cosine_similarity(
        query_vector.reshape(1, -1),
        clause_vectors
    )[0]

    # 5. Select the indices of the Top-K scores
    valid_indices = np.flatnonzero(
        np.linalg.norm(clause_vectors, axis=1) > 0
    )

    if clause_type:
        normalized_type = clause_type.casefold()
        valid_indices = np.asarray([
            index
            for index in valid_indices
            if str(clauses[index].get("clause_type", "Unknown")).casefold()
            == normalized_type
        ])

    top_k = max(0, min(top_k, len(valid_indices)))

    if top_k == 0:
        return []

    top_k_indices = valid_indices[
        np.argsort(scores[valid_indices])[::-1][:top_k]
    ]

    # 6. Return the ranked results
    results = []

    for index in top_k_indices:
        results.append({
            "clause_text": clauses[index]["clause_text"],
            "clause_type": clauses[index].get("clause_type", "Unknown"),
            "similarity_score": round(float(scores[index]), 4)
        })

    return results
