import unittest

import numpy as np
from scipy import sparse

from book_recommender.sentiment import (
    fit_lexicon_spherical_sentiment,
    spherical_kmeans,
)


class FixtureAnalyzer:
    def polarity_scores(self, text):
        if any(word in text for word in ("joyful", "happy", "delightful")):
            return {"neg": 0.0, "neu": 0.1, "pos": 0.9, "compound": 0.8}
        return {"neg": 0.9, "neu": 0.1, "pos": 0.0, "compound": -0.8}


class SentimentTests(unittest.TestCase):
    def test_lexicon_features_orient_spherical_clusters(self):
        descriptions = [
            "joyful bright story with happy characters",
            "happy joyful uplifting tale",
            "delightful joyful and warm story",
            "bright happy delightful ending",
            "awful dark story with terrible characters",
            "terrible dreadful and sad tale",
            "awful terrible tragic story",
            "dark sad awful ending",
        ]

        result = fit_lexicon_spherical_sentiment(
            descriptions,
            analyzer=FixtureAnalyzer(),
            seed=42,
        )

        self.assertEqual(result["sentiment_cluster"].nunique(), 2)
        self.assertEqual(
            set(result["sentiment_polarity"]),
            {"Positive", "Negative"},
        )
        self.assertEqual(
            set(result["sentiment_lexicon_polarity"]),
            {"Positive", "Negative"},
        )
        self.assertTrue(
            (result.loc[:3, "sentiment_polarity"] == "Positive").all()
        )
        self.assertTrue(
            (result.loc[4:, "sentiment_polarity"] == "Negative").all()
        )

    def test_spherical_kmeans_rejects_indistinguishable_documents(self):
        identical = sparse.csr_matrix(np.ones((4, 2)))
        with self.assertRaisesRegex(ValueError, "could not form two non-empty"):
            spherical_kmeans(identical, k=2, seed=42)


if __name__ == "__main__":
    unittest.main()
