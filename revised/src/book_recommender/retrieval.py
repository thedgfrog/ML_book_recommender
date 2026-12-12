from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from scipy import sparse


@dataclass(frozen=True)
class Recommendation:
    row_id: str
    title: str
    authors: str
    categories: str
    cluster: int | None
    predicted_category: str
    sentiment_polarity: str
    sentiment_lexicon_polarity: str
    sentiment_compound: float
    description: str
    score: float
    published_year: object
    average_rating: object
    thumbnail: object


class BookRetriever:
    def __init__(self, catalog: pd.DataFrame, vectorizer, matrix):
        self.catalog = catalog.reset_index(drop=True)
        self.vectorizer = vectorizer
        self.matrix = sparse.csr_matrix(matrix)

    @classmethod
    def load(cls, catalog_path: Path, vectorizer_path: Path, matrix_path: Path):
        catalog = pd.read_csv(catalog_path)
        vectorizer = joblib.load(vectorizer_path)
        matrix = sparse.load_npz(matrix_path)
        return cls(catalog, vectorizer, matrix)

    def recommend(self, query: str, k: int = 10, categories: Iterable[str] | None = None,
                  cluster_categories: Iterable[str] | None = None,
                  exclude_row_ids: Iterable[str] | None = None,
                  sentiment_polarities: Iterable[str] | None = None) -> list[Recommendation]:
        query = str(query).strip()
        if not query:
            raise ValueError("Query must not be empty.")
        if k < 1:
            raise ValueError("k must be at least 1.")

        mask = np.ones(len(self.catalog), dtype=bool)
        if categories:
            allowed = {str(item).strip().lower() for item in categories if str(item).strip()}
            if allowed:
                values = self.catalog["categories"].fillna("").astype(str).str.lower()
                mask &= values.apply(lambda value: any(item in value for item in allowed))

        if cluster_categories:
            allowed_clusters = {
                str(item).strip().lower()
                for item in cluster_categories
                if str(item).strip()
            }
            if allowed_clusters:
                values = self.catalog["predicted_category"].fillna(
                    "Unassigned"
                ).astype(str).str.lower()
                mask &= values.isin(allowed_clusters)

        if sentiment_polarities:
            allowed_polarities = {
                str(item).strip().lower()
                for item in sentiment_polarities
                if str(item).strip()
            }
            if allowed_polarities:
                values = self.catalog["sentiment_polarity"].fillna(
                    "Unassigned"
                ).astype(str).str.lower()
                mask &= values.isin(allowed_polarities)

        excluded = set(exclude_row_ids or [])
        if excluded:
            mask &= ~self.catalog["row_id"].astype(str).isin(excluded)

        candidate_indexes = np.flatnonzero(mask)
        if len(candidate_indexes) == 0:
            return []

        query_vector = self.vectorizer.transform([query])
        scores = (self.matrix[candidate_indexes] @ query_vector.T).toarray().ravel()
        finite = np.isfinite(scores)
        candidate_indexes = candidate_indexes[finite]
        scores = scores[finite]
        order = np.argsort(-scores, kind="stable")[:k]

        results = []
        for index, score in zip(candidate_indexes[order], scores[order]):
            row = self.catalog.iloc[index]
            cluster = row.get("cluster")
            results.append(Recommendation(
                row_id=str(row["row_id"]),
                title=str(row["title"]),
                authors=str(row["authors"]),
                categories=str(row["categories"]),
                cluster=int(cluster) if pd.notna(cluster) else None,
                predicted_category=str(row.get("predicted_category", "Unassigned")),
                sentiment_polarity=str(
                    row.get("sentiment_polarity", "Unassigned")
                ),
                sentiment_lexicon_polarity=str(
                    row.get("sentiment_lexicon_polarity", "Unassigned")
                ),
                sentiment_compound=(
                    float(row["sentiment_compound"])
                    if pd.notna(row.get("sentiment_compound"))
                    else 0.0
                ),
                description=str(row["description"]),
                score=float(score),
                published_year=row.get("published_year"),
                average_rating=row.get("average_rating"),
                thumbnail=row.get("thumbnail"),
            ))
        return results
