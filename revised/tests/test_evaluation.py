import unittest

import pandas as pd

from book_recommender.evaluation import precision_recall_ndcg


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


if __name__ == "__main__":
    unittest.main()
