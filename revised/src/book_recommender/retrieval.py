from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer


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


class ChromaBookRetriever:
    def __init__(self, catalog: pd.DataFrame, vectorizer, matrix,
                 collection, seed: int = 42,
                 encoder_path: Path | None = None):
        self.catalog = catalog.reset_index(drop=True)
        self.vectorizer = vectorizer
        self.collection = collection
        catalog_ids = self.catalog["row_id"].astype(str).tolist()
        if len(set(catalog_ids)) != len(catalog_ids):
            raise ValueError("Catalog row_id values must be unique.")
        matrix = sparse.csr_matrix(matrix)
        if matrix.shape[0] != len(catalog_ids):
            raise ValueError("TF-IDF matrix rows do not match the catalog.")

        stored = collection.get(include=["embeddings"])
        stored_ids = [str(row_id) for row_id in stored["ids"]]
        stored_embeddings = stored.get("embeddings")
        if (
            set(stored_ids) != set(catalog_ids)
            or len(stored_ids) != len(catalog_ids)
        ):
            raise ValueError(
                "Chroma collection IDs do not match the catalog; rebuild it "
                "with `book-recommender build --with-chroma`."
            )
        if stored_embeddings is None or len(stored_embeddings) == 0:
            raise ValueError("Chroma collection contains no stored embeddings.")

        embeddings = np.asarray(stored_embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(catalog_ids):
            raise ValueError("Chroma collection has inconsistent embeddings.")
        if collection.count() != len(catalog_ids):
            raise ValueError("Chroma collection count does not match the catalog.")
        space = (collection.metadata or {}).get("hnsw:space", "l2")
        if space != "cosine":
            raise ValueError(
                f"Chroma collection uses {space!r}; expected cosine space."
            )

        embedding_by_id = dict(zip(stored_ids, embeddings))
        ordered_embeddings = np.asarray(
            [embedding_by_id[row_id] for row_id in catalog_ids],
            dtype=np.float32,
        )
        verification_rows = min(20, len(catalog_ids))
        if encoder_path is not None and encoder_path.exists():
            self.svd = joblib.load(encoder_path)
            if not isinstance(self.svd, TruncatedSVD):
                raise ValueError(
                    f"Saved Chroma encoder at {encoder_path} is not a TruncatedSVD model."
                )
            if (
                self.svd.components_.shape[0] != embeddings.shape[1]
                or self.svd.n_features_in_ != matrix.shape[1]
            ):
                raise ValueError(
                    "Saved Chroma encoder dimensions do not match the stored "
                    "collection and TF-IDF matrix."
                )
            projected = self.svd.transform(matrix[:verification_rows])
            fit_encoder = False
        else:
            self.svd = TruncatedSVD(
                n_components=embeddings.shape[1],
                random_state=seed,
            )
            projected = self.svd.fit_transform(matrix)[:verification_rows]
            fit_encoder = True
        reconstructed = Normalizer(copy=False).fit_transform(
            projected
        ).astype(np.float32)
        max_difference = float(np.max(np.abs(
            reconstructed
            - ordered_embeddings[:verification_rows]
        )))
        if max_difference > 1e-4:
            raise ValueError(
                "The Chroma encoder does not match the stored vectors; the "
                "catalog or embedding pipeline may have changed."
            )
        if fit_encoder and encoder_path is not None:
            encoder_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.svd, encoder_path)
        self.row_id_to_position = {
            row_id: position for position, row_id in enumerate(catalog_ids)
        }

    @classmethod
    def load(cls, catalog_path: Path, vectorizer_path: Path, matrix_path: Path,
             chroma_dir: Path, encoder_path: Path | None = None):
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                "ChromaDB is required by the app. Install it with "
                "py -m pip install -e '.[app]'."
            ) from exc

        catalog = pd.read_csv(catalog_path)
        vectorizer = joblib.load(vectorizer_path)
        matrix = sparse.load_npz(matrix_path)
        client = chromadb.PersistentClient(path=str(chroma_dir))
        collection = client.get_collection("books")
        return cls(
            catalog,
            vectorizer,
            matrix,
            collection,
            encoder_path=encoder_path,
        )

    def _where_filter(self, cluster_categories, sentiment_polarities):
        filters = []
        for field, requested in (
            ("predicted_category", cluster_categories),
            ("sentiment_polarity", sentiment_polarities),
        ):
            if not requested:
                continue
            wanted = {
                str(value).strip().casefold()
                for value in requested
                if str(value).strip()
            }
            values = (
                self.catalog[field].fillna("Unassigned").astype(str).unique()
            )
            matching = [
                value for value in values if value.casefold() in wanted
            ]
            if not matching:
                return None, True
            filters.append(
                {field: matching[0]}
                if len(matching) == 1
                else {field: {"$in": matching}}
            )
        if len(filters) > 1:
            return {"$and": filters}, False
        return (filters[0] if filters else None), False

    def recommend(self, query: str, k: int = 10,
                  cluster_categories=None,
                  sentiment_polarities=None) -> list[Recommendation]:
        query = str(query).strip()
        if not query:
            raise ValueError("Query must not be empty.")
        if k < 1:
            raise ValueError("k must be at least 1.")

        where, no_matches = self._where_filter(
            cluster_categories, sentiment_polarities
        )
        if no_matches:
            return []

        query_tfidf = self.vectorizer.transform([query])
        if query_tfidf.nnz == 0:
            raise ValueError(
                "Search terms do not match the catalog vocabulary."
            )
        query_embedding = Normalizer(copy=False).fit_transform(
            self.svd.transform(query_tfidf)
        ).astype(np.float32)
        if not np.isfinite(query_embedding).all() or not np.any(query_embedding):
            raise ValueError("Query could not be represented by the Chroma encoder.")

        result = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=min(k, self.collection.count()),
            where=where,
            include=["distances"],
        )
        row_ids = result["ids"][0]
        distances = result["distances"][0]
        recommendations = []
        for row_id, distance in zip(row_ids, distances):
            row_id = str(row_id)
            if row_id not in self.row_id_to_position:
                raise ValueError(
                    f"Chroma returned unknown catalog row_id {row_id!r}."
                )
            distance = float(distance)
            if not np.isfinite(distance):
                raise ValueError("Chroma returned a non-finite cosine distance.")
            row = self.catalog.iloc[self.row_id_to_position[row_id]]
            cluster = row.get("cluster")
            recommendations.append(Recommendation(
                row_id=row_id,
                title=str(row["title"]),
                authors=str(row["authors"]),
                categories=str(row["categories"]),
                cluster=int(cluster) if pd.notna(cluster) else None,
                predicted_category=str(
                    row.get("predicted_category", "Unassigned")
                ),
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
                score=max(0.0, min(1.0, 1.0 - distance)),
                published_year=row.get("published_year"),
                average_rating=row.get("average_rating"),
                thumbnail=row.get("thumbnail"),
            ))
        return recommendations
