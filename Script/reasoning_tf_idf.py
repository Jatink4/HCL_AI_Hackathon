from functools import lru_cache
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
KEYWORD_WEIGHT = 0.4


@lru_cache(maxsize=1)
def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME, device="cpu")


@lru_cache(maxsize=32)
def _encode_notes(texts):
    return load_embedding_model().encode(
        list(texts),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def find_requested_ids(query, product_id, supplier_id, warehouse_id):
    requested_ids = {
        str(value).strip().upper()
        for value in (product_id, supplier_id, warehouse_id)
        if value is not None
    }

    if requested_ids:
        return requested_ids

    pattern = r"\b(?:P\d+|S\d+|WH-[A-Z0-9]+(?:-[A-Z0-9]+)*)\b"
    return set(re.findall(pattern, str(query).upper()))


def note_is_applicable(scope, requested_ids):
    scope_ids = {value.strip().upper() for value in str(scope).split("/")}
    return (
        not requested_ids
        or "ALL" in scope_ids
        or bool(scope_ids.intersection(requested_ids))
    )


def search_notes(
    query,
    notes,
    as_of=None,
    product_id=None,
    supplier_id=None,
    warehouse_id=None,
    limit=3,
):
    if not str(query).strip() or limit < 1:
        return []

    matching_notes = notes.copy()
    matching_notes["Effective_Date"] = pd.to_datetime(
        matching_notes["Effective_Date"], errors="coerce"
    )

    status = matching_notes["Status"].astype("string").str.strip().str.lower()
    matching_notes = matching_notes[status.isin({"current", "provisional"})]

    if as_of is not None:
        matching_notes = matching_notes[
            matching_notes["Effective_Date"].le(pd.Timestamp(as_of))
        ]

    requested_ids = find_requested_ids(
        query, product_id, supplier_id, warehouse_id
    )
    matching_notes = matching_notes[
        matching_notes["Product_or_Supplier"].map(
            lambda scope: note_is_applicable(scope, requested_ids)
        )
    ]

    if matching_notes.empty:
        return []

    note_texts = (
        matching_notes["Title"].fillna("").astype(str)
        + " "
        + matching_notes["Document_Text"].fillna("").astype(str)
    ).tolist()

    tfidf = TfidfVectorizer(stop_words="english")
    note_word_vectors = tfidf.fit_transform(note_texts)
    query_word_vector = tfidf.transform([query])
    keyword_scores = cosine_similarity(
        query_word_vector, note_word_vectors
    ).ravel()

    note_meaning_vectors = _encode_notes(tuple(note_texts))
    query_meaning_vector = load_embedding_model().encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    meaning_scores = note_meaning_vectors @ query_meaning_vector

    matching_notes = matching_notes.copy()
    matching_notes["Score"] = (
        KEYWORD_WEIGHT * keyword_scores
        + (1 - KEYWORD_WEIGHT) * meaning_scores
    )
    matching_notes = matching_notes.sort_values(
        "Score", ascending=False, kind="stable"
    ).head(limit)

    return [
        {
            "Document_ID": row.Document_ID,
            "Title": row.Title,
            "Score": float(row.Score),
            "Status": row.Status,
            "Effective_Date": row.Effective_Date,
            "Excerpt": str(row.Document_Text)[:300],
        }
        for row in matching_notes.itertuples(index=False)
    ]
