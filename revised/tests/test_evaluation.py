import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

from book_recommender.evaluation import (
    evaluate_chroma_retrieval,
    evaluate_retrieval,
    precision_recall_ndcg,
)


class EvaluationTests(unittest.TestCase):
    def test_precision_recall_ndcg(self):
        precision, recall, ndcg = precision_recall_ndcg(
            {"a", "b", "c"}, ["a", "x", "b", "y", "z"], 5
        )
        self.assertGreater(precision, 0)
        self.assertGreater(recall, 0)
        self.assertGreater(ndcg, 0)

    def test_empty_relevance(self):
        precision, recall, ndcg = precision_recall_ndcg(set(), ["a"], 1)
        self.assertEqual((precision, recall, ndcg), (0.0, 0.0, 0.0))

    def test_query_details_cover_metrics_and_explain_skipped_queries(self):
        catalog = pd.DataFrame({
            "row_id": ["1", "2", "3", "4"],
            "title": [
                "detective mystery",
                "detective case",
                "romance love",
                "space science",
            ],
            "categories": ["Fiction", "Fiction", "Fiction", "History"],
        })
        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform(catalog["title"])

        result = evaluate_retrieval(
            catalog,
            vectorizer,
            matrix,
            sample_size=4,
            seed=42,
        )

        self.assertEqual(result["requested_sample_size"], 4)
        self.assertEqual(result["sample_size"], 3)
        self.assertEqual(result["skipped_no_relevant"], 1)
        self.assertEqual(len(result["per_query"]), 3)
        self.assertTrue(all(
            len(query["top10_results"]) == 3
            and all(hit["row_id"] != query["query_row_id"]
                    for hit in query["top10_results"])
            and all("is_relevant" in hit for hit in query["top10_results"])
            for query in result["per_query"]
        ))
        self.assertIn("bootstrap_95_ci", result["metric_uncertainty"]["ndcg@10"])

    def test_chroma_quality_uses_matching_vectors_and_query_sample(self):
        titles = [
            "mystery detective case",
            "detective murder mystery",
            "romance family story",
            "love and family novel",
            "space science planets",
            "science astronomy stars",
        ]
        catalog = pd.DataFrame({
            "row_id": [str(index) for index in range(len(titles))],
            "isbn13": [str(index) for index in range(len(titles))],
            "title": titles,
            "authors": ["Author"] * len(titles),
            "categories": [
                "Mystery", "Mystery", "Fiction", "Fiction", "Science", "Science",
            ],
            "search_text": titles,
            "cluster": [0] * len(titles),
            "predicted_category": ["Test group"] * len(titles),
            "sentiment_polarity": ["Positive"] * len(titles),
            "sentiment_lexicon_polarity": ["Positive"] * len(titles),
            "sentiment_positive": [0.8] * len(titles),
            "sentiment_negative": [0.1] * len(titles),
            "sentiment_neutral": [0.1] * len(titles),
            "sentiment_compound": [0.7] * len(titles),
        })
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

        class FakeCollection:
            name = "books"
            metadata = {"hnsw:space": "cosine"}

            def __init__(self):
                self.ids = catalog["row_id"].astype(str).tolist()
                self.embeddings = embeddings

            def get(self, include):
                return {
                    "ids": self.ids,
                    "embeddings": self.embeddings,
                }

            def count(self):
                return len(self.ids)

            def query(self, query_embeddings, n_results, include):
                similarities = (
                    np.asarray(query_embeddings, dtype=np.float32)
                    @ self.embeddings.T
                )
                orders = np.argsort(-similarities, axis=1, kind="stable")[
                    :, :n_results
                ]
                return {
                    "ids": [[self.ids[index] for index in order] for order in orders],
                    "distances": [
                        [1.0 - similarities[row, index] for index in order]
                        for row, order in enumerate(orders)
                    ],
                }

        collection = FakeCollection()
        fake_client = types.SimpleNamespace(
            get_collection=lambda name: collection
        )
        fake_chromadb = types.ModuleType("chromadb")
        fake_chromadb.PersistentClient = lambda path: fake_client
        sparse_result = evaluate_retrieval(
            catalog, vectorizer, matrix, sample_size=6, seed=42
        )
        with patch.dict(sys.modules, {"chromadb": fake_chromadb}):
            chroma_result = evaluate_chroma_retrieval(
                catalog,
                vectorizer,
                matrix,
                "unused-chroma-path",
                sparse_result["per_query"],
                seed=42,
            )

        self.assertEqual(chroma_result["collection_count"], len(catalog))
        self.assertTrue(chroma_result["catalog_ids_match"])
        self.assertEqual(chroma_result["query_count"], sparse_result["sample_size"])
        self.assertLess(chroma_result["max_embedding_difference"], 1e-4)
        self.assertIn("ndcg@10", chroma_result["metrics"])
        self.assertIn("exact_dense_ndcg@10", chroma_result["exact_dense_metrics"])
        self.assertIn(
            "ndcg@10",
            chroma_result["paired_differences"]["chroma_minus_sparse"],
        )


if __name__ == "__main__":
    unittest.main()
