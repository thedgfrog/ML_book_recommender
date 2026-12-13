import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from book_recommender.config import Config
from book_recommender.clustering import K8_CLUSTER_GROUPS, top_word_frequencies
from book_recommender.data import clean_text, load_catalog
from book_recommender.pipeline import build
from book_recommender.retrieval import BookRetriever


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.legacy = self.root / "legacy"
        (self.legacy / "data" / "raw").mkdir(parents=True)
        (self.legacy / "data" / "processed").mkdir(parents=True)

        pd.DataFrame([
            {
                "isbn13": "1", "isbn10": "x", "title": "A <b>Detective</b>",
                "subtitle": "London", "authors": "Writer", "categories": "Fiction",
                "thumbnail": "", "description": "A detective solves mysteries in London.",
                "published_year": 2020, "average_rating": 4.5,
                "num_pages": 300, "ratings_count": 100,
            },
            {
                "isbn13": "2", "isbn10": "y", "title": "Love Story",
                "subtitle": "", "authors": "Author", "categories": "Romance",
                "thumbnail": "", "description": "A warm detective story about friendship and love.",
                "published_year": 2021, "average_rating": 4.2,
                "num_pages": 200, "ratings_count": 80,
            },
        ]).to_csv(self.legacy / "data" / "raw" / "books.csv", index=False)
        pd.DataFrame([
            {
                "isbn13": "1",
                "cluster": 0,
                "predicted_category": "Non-Fiction & Academic / Guides",
            },
            {
                "isbn13": "2",
                "cluster": 3,
                "predicted_category": "Mystery, Thriller & Young Adult",
            },
        ]).to_csv(
            self.legacy / "data" / "processed" / "books_with_clusters.csv",
            index=False,
        )

        self.config = Config(project_root=self.root / "revised", legacy_root=self.legacy)

    def tearDown(self):
        self.temp.cleanup()

    def test_top_word_frequencies_uses_raw_description_counts(self):
        frequencies = top_word_frequencies([
            "A detective follows a mystery.",
            "A detective solves another mystery.",
        ], limit=12)

        self.assertEqual(
            frequencies[:2],
            [
                {"word": "detective", "frequency": 2},
                {"word": "mystery", "frequency": 2},
            ],
        )

    def test_clean_text_removes_html_and_whitespace(self):
        self.assertEqual(clean_text("<p>Hello &amp;  world</p>\n"), "Hello & world")

    def test_build_and_retrieve(self):
        sentiment = pd.DataFrame({
            "sentiment_negative": [0.8, 0.0],
            "sentiment_neutral": [0.2, 0.2],
            "sentiment_positive": [0.0, 0.8],
            "sentiment_compound": [-0.8, 0.8],
            "sentiment_lexicon_polarity": ["Negative", "Positive"],
            "sentiment_cluster": [0, 1],
            "sentiment_polarity": ["Negative", "Positive"],
        })
        with patch(
            "book_recommender.pipeline.fit_lexicon_spherical_sentiment",
            return_value=sentiment,
        ):
            summary = build(self.config)
        retriever = BookRetriever.load(
            self.config.catalog_csv,
            self.config.vectorizer_joblib,
            self.config.matrix_npz,
        )
        hits = retriever.recommend("detective London", k=1)
        self.assertEqual(summary["rows"], 2)
        self.assertEqual(summary["cluster_categories"], 2)
        self.assertEqual(sum(summary["k8_cluster_counts"].values()), 2)
        self.assertEqual(
            summary["sentiment_polarity_counts"],
            {"Negative": 1, "Positive": 1},
        )
        self.assertEqual(
            set((
                "sentiment_polarity",
                "sentiment_compound",
                "sentiment_lexicon_polarity",
            ))
            .difference(retriever.catalog.columns),
            set(),
        )
        self.assertTrue(all(
            row.predicted_category == K8_CLUSTER_GROUPS[row.cluster]
            for row in retriever.catalog.itertuples()
        ))
        self.assertEqual(hits[0].row_id, "1")

    def test_empty_query_rejected(self):
        catalog = load_catalog(self.legacy / "data" / "raw" / "books.csv")
        vectorizer, matrix = __import__(
            "book_recommender.features", fromlist=["build_tfidf"]
        ).build_tfidf(catalog["search_text"].tolist())
        retriever = BookRetriever(catalog, vectorizer, matrix)
        with self.assertRaises(ValueError):
            retriever.recommend(" ")

    def test_category_filter(self):
        catalog = load_catalog(self.legacy / "data" / "raw" / "books.csv")
        catalog["categories"] = ["Fiction", "Science"]
        vectorizer, matrix = __import__(
            "book_recommender.features", fromlist=["build_tfidf"]
        ).build_tfidf(catalog["search_text"].tolist())
        retriever = BookRetriever(catalog, vectorizer, matrix)
        hits = retriever.recommend("story", k=10, categories=["science"])
        self.assertTrue(all(hit.row_id == "2" for hit in hits))

    def test_k8_group_filter(self):
        catalog = load_catalog(self.legacy / "data" / "raw" / "books.csv")
        catalog["cluster"] = [0, 2]
        catalog["predicted_category"] = [
            "Romance, Drama & Life Fiction",
            "Mystery, Thriller & Young Adult",
        ]
        catalog["sentiment_polarity"] = ["Positive", "Negative"]
        catalog["sentiment_lexicon_polarity"] = ["Positive", "Negative"]
        catalog["sentiment_compound"] = [0.6, -0.7]
        vectorizer, matrix = __import__(
            "book_recommender.features", fromlist=["build_tfidf"]
        ).build_tfidf(catalog["search_text"].tolist())
        retriever = BookRetriever(catalog, vectorizer, matrix)

        hits = retriever.recommend(
            "story",
            k=10,
            cluster_categories=["Mystery, Thriller & Young Adult"],
        )

        self.assertTrue(all(hit.row_id == "2" for hit in hits))
        self.assertEqual(hits[0].cluster, 2)
        self.assertEqual(
            hits[0].predicted_category,
            "Mystery, Thriller & Young Adult",
        )
        polarity_hits = retriever.recommend(
            "story",
            k=10,
            sentiment_polarities=["negative"],
        )
        self.assertEqual([hit.row_id for hit in polarity_hits], ["2"])

    def test_chroma_dependency_error_is_explicit(self):
        from book_recommender.vector_db import build_chroma_vectors

        try:
            import chromadb  # noqa: F401
        except ImportError:
            catalog = load_catalog(self.legacy / "data" / "raw" / "books.csv")
            vectorizer, matrix = __import__(
                "book_recommender.features", fromlist=["build_tfidf"]
            ).build_tfidf(catalog["search_text"].tolist())
            with self.assertRaisesRegex(RuntimeError, "ChromaDB is not installed"):
                build_chroma_vectors(
                    matrix,
                    catalog,
                    self.root / "revised" / "artifacts" / "chroma",
                )


if __name__ == "__main__":
    unittest.main()
