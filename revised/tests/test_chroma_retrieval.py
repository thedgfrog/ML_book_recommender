import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

from book_recommender.retrieval import ChromaBookRetriever
from book_recommender.vector_db import build_chroma_vectors


class FakeCollection:
    name = "books"
    metadata = {"hnsw:space": "cosine"}

    def __init__(self, ids, embeddings, metadata):
        self.ids = list(ids)
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.metadata_by_id = dict(zip(ids, metadata))
        order = list(reversed(range(len(self.ids))))
        self.stored_ids = [self.ids[index] for index in order]
        self.stored_embeddings = self.embeddings[order]

    def count(self):
        return len(self.ids)

    def get(self, include):
        return {
            "ids": self.stored_ids,
            "embeddings": self.stored_embeddings,
        }

    def query(self, query_embeddings, n_results, where, include):
        if where and "$and" in where:
            filters = where["$and"]
        elif where:
            filters = [where]
        else:
            filters = []

        candidates = []
        for index, row_id in enumerate(self.ids):
            metadata = self.metadata_by_id[row_id]
            accepted = True
            for condition in filters:
                field, expected = next(iter(condition.items()))
                value = metadata[field]
                if isinstance(expected, dict) and "$in" in expected:
                    accepted &= value in expected["$in"]
                else:
                    accepted &= value == expected
            if accepted:
                candidates.append(index)

        query = np.asarray(query_embeddings[0], dtype=np.float32)
        scores = self.embeddings[candidates] @ query
        order = np.argsort(-scores, kind="stable")[:n_results]
        ranked = [candidates[index] for index in order]
        return {
            "ids": [[self.ids[index] for index in ranked]],
            "distances": [[
                float(1.0 - self.embeddings[index] @ query)
                for index in ranked
            ]],
        }


class ChromaRetrievalTests(unittest.TestCase):
    def setUp(self):
        titles = [
            "detective murder mystery",
            "detective case investigation",
            "space astronomy stars",
            "romance family love",
            "science distant planets",
            "historical war story",
        ]
        self.catalog = pd.DataFrame({
            "row_id": [str(index) for index in range(len(titles))],
            "isbn13": [str(index) for index in range(len(titles))],
            "title": titles,
            "authors": ["Author"] * len(titles),
            "categories": ["Fiction"] * len(titles),
            "cluster": list(range(len(titles))),
            "predicted_category": [
                "Mystery, Thriller & Young Adult",
                "Mystery, Thriller & Young Adult",
                "Non-Fiction & Academic / Guides",
                "Romance, Drama & Life Fiction",
                "Non-Fiction & Academic / Guides",
                "Classics, Short Stories & Historical",
            ],
            "sentiment_polarity": [
                "Negative", "Negative", "Positive",
                "Positive", "Positive", "Negative",
            ],
            "sentiment_lexicon_polarity": ["Neutral"] * len(titles),
            "sentiment_compound": [0.0] * len(titles),
            "sentiment_positive": [0.4] * len(titles),
            "sentiment_negative": [0.2] * len(titles),
            "sentiment_neutral": [0.4] * len(titles),
            "description": titles,
            "published_year": [2020] * len(titles),
            "average_rating": [4.0] * len(titles),
            "thumbnail": [""] * len(titles),
            "search_text": titles,
        })
        self.vectorizer = TfidfVectorizer()
        matrix = self.vectorizer.fit_transform(self.catalog["search_text"])
        self.matrix = matrix
        dimensions = min(
            256,
            max(2, matrix.shape[0] - 1),
            max(2, matrix.shape[1] - 1),
        )
        svd = TruncatedSVD(n_components=dimensions, random_state=42)
        embeddings = Normalizer(copy=False).fit_transform(
            svd.fit_transform(matrix)
        ).astype(np.float32)
        metadata = self.catalog[
            ["predicted_category", "sentiment_polarity"]
        ].to_dict("records")
        collection = FakeCollection(
            self.catalog["row_id"].tolist(), embeddings, metadata
        )
        self.collection = collection
        self.retriever = ChromaBookRetriever(
            self.catalog, self.vectorizer, matrix, collection
        )

    def test_chroma_search_uses_index_and_applies_app_filters(self):
        hits = self.retriever.recommend(
            "detective murder mystery",
            k=5,
            cluster_categories=["Mystery, Thriller & Young Adult"],
            sentiment_polarities=["negative"],
        )

        self.assertTrue(hits)
        self.assertEqual(hits[0].row_id, "0")
        self.assertTrue(all(
            hit.predicted_category == "Mystery, Thriller & Young Adult"
            and hit.sentiment_polarity == "Negative"
            for hit in hits
        ))
        self.assertTrue(all(0.0 <= hit.score <= 1.0 for hit in hits))

    def test_unknown_query_terms_are_reported(self):
        with self.assertRaisesRegex(ValueError, "catalog vocabulary"):
            self.retriever.recommend("zzzzunseenword")

    def test_svd_encoder_is_saved_and_reused(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            encoder_path = Path(temp_dir) / "chroma_svd.joblib"
            saved = ChromaBookRetriever(
                self.catalog,
                self.vectorizer,
                self.matrix,
                self.collection,
                encoder_path=encoder_path,
            )
            self.assertTrue(encoder_path.is_file())

            with patch.object(
                TruncatedSVD,
                "fit_transform",
                side_effect=AssertionError("cached encoder should be reused"),
            ):
                loaded = ChromaBookRetriever(
                    self.catalog,
                    self.vectorizer,
                    self.matrix,
                    self.collection,
                    encoder_path=encoder_path,
                )

            expected = saved.recommend("detective mystery", k=2)
            actual = loaded.recommend("detective mystery", k=2)
            self.assertEqual(
                [hit.row_id for hit in actual],
                [hit.row_id for hit in expected],
            )

    def test_svd_encoder_verification_handles_more_than_twenty_books(self):
        catalog = pd.concat(
            [self.catalog] * 4,
            ignore_index=True,
        )
        catalog["row_id"] = [str(index) for index in range(len(catalog))]
        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform(catalog["search_text"])
        dimensions = min(
            256,
            max(2, matrix.shape[0] - 1),
            max(2, matrix.shape[1] - 1),
        )
        svd = TruncatedSVD(n_components=dimensions, random_state=42)
        embeddings = Normalizer(copy=False).fit_transform(
            svd.fit_transform(matrix)
        ).astype(np.float32)
        metadata = catalog[
            ["predicted_category", "sentiment_polarity"]
        ].to_dict("records")
        collection = FakeCollection(
            catalog["row_id"].tolist(),
            embeddings,
            metadata,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            encoder_path = Path(temp_dir) / "chroma_svd.joblib"
            retriever = ChromaBookRetriever(
                catalog,
                vectorizer,
                matrix,
                collection,
                encoder_path=encoder_path,
            )
            self.assertTrue(encoder_path.is_file())
            self.assertEqual(len(retriever.catalog), 24)

    def test_chroma_build_saves_its_svd_encoder(self):
        class BuildCollection:
            name = "books"

            def __init__(self):
                self.ids = []

            def count(self):
                return len(self.ids)

            def get(self, include):
                return {"ids": self.ids}

            def add(self, ids, embeddings, documents, metadatas):
                self.ids.extend(ids)

        collection = BuildCollection()
        client = types.SimpleNamespace(
            get_or_create_collection=lambda name, metadata: collection
        )
        fake_chromadb = types.ModuleType("chromadb")
        fake_chromadb.PersistentClient = lambda path: client

        with tempfile.TemporaryDirectory() as temp_dir:
            encoder_path = Path(temp_dir) / "artifacts" / "chroma_svd.joblib"
            with patch.dict(sys.modules, {"chromadb": fake_chromadb}):
                result = build_chroma_vectors(
                    self.matrix,
                    self.catalog,
                    Path(temp_dir) / "chroma",
                    encoder_path=encoder_path,
                )

            encoder = joblib.load(encoder_path)
            self.assertEqual(result["rows"], len(self.catalog))
            self.assertEqual(result["encoder"], str(encoder_path))
            self.assertEqual(
                encoder.components_.shape[0],
                result["dimensions"],
            )


if __name__ == "__main__":
    unittest.main()
