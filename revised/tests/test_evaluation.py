import unittest

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from book_recommender.evaluation import evaluate_retrieval, precision_recall_ndcg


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


if __name__ == "__main__":
    unittest.main()
