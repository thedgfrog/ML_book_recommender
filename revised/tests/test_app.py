import unittest

from book_recommender.app import _render_cards, _render_detail
from book_recommender.retrieval import Recommendation


class AppRenderingTests(unittest.TestCase):
    def setUp(self):
        self.book = Recommendation(
            row_id="1",
            title="A <script>Book</script>",
            authors="Writer & Co.",
            categories="Fiction",
            cluster=7,
            predicted_category="Mystery, Thriller & Young Adult",
            sentiment_polarity="Negative",
            sentiment_lexicon_polarity="Negative",
            sentiment_compound=-0.7,
            description="A <script>alert('unsafe')</script> story.",
            score=0.82,
            published_year=2020,
            average_rating=4.5,
            thumbnail="javascript:alert(1)",
        )

    def test_book_cards_escape_catalog_content_and_ignore_unsafe_image_urls(self):
        rendered = _render_cards([self.book])

        self.assertIn("A &lt;script&gt;Book&lt;/script&gt;", rendered)
        self.assertIn("Writer &amp; Co.", rendered)
        self.assertIn("Negative · VADER -0.700", rendered)
        self.assertNotIn("javascript:", rendered)
        self.assertNotIn("<script>", rendered)

    def test_book_detail_shows_description_and_k8_metadata_safely(self):
        rendered = _render_detail(self.book)

        self.assertIn("K-Means K=8 cluster: 7", rendered)
        self.assertIn(
            "A &lt;script&gt;alert(&#x27;unsafe&#x27;)&lt;/script&gt; story.",
            rendered,
        )
        self.assertNotIn("<script>", rendered)


if __name__ == "__main__":
    unittest.main()
