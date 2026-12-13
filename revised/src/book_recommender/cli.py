import argparse
import json

import pandas as pd

from .config import default_config
from .data import CLUSTER_CATEGORY_LABELS
from .pipeline import build
from .retrieval import BookRetriever
from .evaluation import (
    evaluate_clustering,
    evaluate_chroma_retrieval,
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
    evaluate.add_argument(
        "--with-chroma",
        action="store_true",
        help="Evaluate the existing ChromaDB collection against the sparse baseline.",
    )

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
        query_details = retrieval.pop("per_query")
        chroma_report = None
        if args.with_chroma:
            chroma_report = evaluate_chroma_retrieval(
                retriever.catalog,
                retriever.vectorizer,
                retriever.matrix,
                config.chroma_dir,
                query_details,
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
        chroma_query_details = []
        if chroma_report is not None:
            chroma_query_details = chroma_report.pop("per_query")
            report["chroma_retrieval"] = chroma_report
        output_dir = config.project_root / "reports"
        output_dir.mkdir(parents=True, exist_ok=True)
        query_metrics = []
        query_results = []
        for query in query_details:
            query_metrics.append({
                key: value
                for key, value in query.items()
                if key != "top10_results"
            })
            for result in query["top10_results"]:
                query_results.append({
                    "query_row_id": query["query_row_id"],
                    "query_title": query["query_title"],
                    "query_category": query["query_category"],
                    "relevant_books": query["relevant_books"],
                    "rank": result["rank"],
                    "result_row_id": result["row_id"],
                    "result_title": result["title"],
                    "result_categories": result["categories"],
                    "is_relevant": result["is_relevant"],
                })
        pd.DataFrame(query_metrics).to_csv(
            output_dir / "retrieval_query_metrics.csv",
            index=False,
            encoding="utf-8",
        )
        pd.DataFrame(query_results).to_csv(
            output_dir / "retrieval_top10_results.csv",
            index=False,
            encoding="utf-8",
        )
        if chroma_query_details:
            chroma_query_metrics = []
            chroma_query_results = []
            for query in chroma_query_details:
                chroma_query_metrics.append({
                    key: value
                    for key, value in query.items()
                    if key != "top10_results"
                })
                for result in query["top10_results"]:
                    chroma_query_results.append({
                        "query_row_id": query["query_row_id"],
                        "query_title": query["query_title"],
                        "query_category": query["query_category"],
                        "relevant_books": query["relevant_books"],
                        "rank": result["rank"],
                        "result_row_id": result["row_id"],
                        "result_title": result["title"],
                        "result_categories": result["categories"],
                        "is_relevant": result["is_relevant"],
                    })
            pd.DataFrame(chroma_query_metrics).to_csv(
                output_dir / "chroma_query_metrics.csv",
                index=False,
                encoding="utf-8",
            )
            pd.DataFrame(chroma_query_results).to_csv(
                output_dir / "chroma_top10_results.csv",
                index=False,
                encoding="utf-8",
            )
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
