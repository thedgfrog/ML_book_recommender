import argparse
import json

from .config import default_config
from .data import CLUSTER_CATEGORY_LABELS
from .pipeline import build
from .retrieval import BookRetriever
from .evaluation import (
    evaluate_clustering,
    evaluate_data,
    evaluate_retrieval,
    evaluate_sentiment,
)
from .sentiment import SENTIMENT_POLARITIES


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="book-recommender")
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--with-chroma", action="store_true")

    search = sub.add_parser("search")
    search.add_argument("query")
    search.add_argument("--k", type=int, default=10)
    search.add_argument("--category", action="append")
    search.add_argument(
        "--cluster-category",
        action="append",
        help="Filter by the approved four-group mapping of description-based K=8 clusters.",
        choices=CLUSTER_CATEGORY_LABELS,
    )
    search.add_argument(
        "--sentiment-polarity",
        action="append",
        choices=SENTIMENT_POLARITIES,
        help="Filter by lexicon-supported Spherical K-Means polarity pseudo-label.",
    )

    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--sample-size", type=int, default=600)

    serve = sub.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=7860)

    args = parser.parse_args(argv)
    config = default_config()

    if args.command == "build":
        print(json.dumps(build(config, with_chroma=args.with_chroma), indent=2))
        return 0

    if args.command == "search":
        retriever = BookRetriever.load(
            config.catalog_csv, config.vectorizer_joblib, config.matrix_npz
        )
        print(json.dumps([item.__dict__ for item in retriever.recommend(
            args.query,
            k=args.k,
            categories=args.category,
            cluster_categories=args.cluster_category,
            sentiment_polarities=args.sentiment_polarity,
        )],
                         ensure_ascii=False, indent=2, default=str))
        return 0

    if args.command == "evaluate":
        retriever = BookRetriever.load(
            config.catalog_csv, config.vectorizer_joblib, config.matrix_npz
        )
        retrieval = evaluate_retrieval(
            retriever.catalog,
            retriever.vectorizer,
            retriever.matrix,
            sample_size=args.sample_size,
        )
        clustering = evaluate_clustering(retriever.catalog)
        sentiment = evaluate_sentiment(retriever.catalog)
        data = evaluate_data(config.raw_csv, config.catalog_csv)
        report = {
            "data": data,
            "retrieval": retrieval,
            "clustering": clustering,
            "sentiment": sentiment,
        }
        output_dir = config.project_root / "reports"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "evaluation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (output_dir / "k8_mapping_proposal.json").write_text(
            json.dumps(
                report["clustering"]["k8_cluster_analysis"],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=True, indent=2))
        return 0

    if args.command == "serve":
        from .app import launch
        launch(config, host=args.host, port=args.port)
        return 0

    return 2
