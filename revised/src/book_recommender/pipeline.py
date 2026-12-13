from pathlib import Path

import pandas as pd

from .config import Config
from .clustering import K8_CLUSTER_GROUPS, fit_k8_cluster_labels
from .data import CLUSTER_CATEGORY_LABELS, load_catalog
from .features import build_tfidf, save_features
from .sentiment import fit_lexicon_spherical_sentiment
from .vector_db import build_chroma_vectors


def build(config: Config, with_chroma: bool = False) -> dict:
    catalog = load_catalog(config.raw_csv, config.legacy_clusters_csv)
    labels = fit_k8_cluster_labels(catalog["description"].tolist())
    catalog["cluster"] = labels
    catalog["predicted_category"] = [
        K8_CLUSTER_GROUPS.get(int(cluster), "Unassigned")
        for cluster in labels
    ]
    sentiment = fit_lexicon_spherical_sentiment(catalog["description"].tolist())
    catalog = pd.concat([catalog, sentiment], axis=1)
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(config.catalog_csv, index=False)

    vectorizer, matrix = build_tfidf(catalog["search_text"].tolist())
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    save_features(vectorizer, matrix, config.vectorizer_joblib, config.matrix_npz)

    result = {
        "rows": len(catalog),
        "features": matrix.shape,
        "catalog": str(config.catalog_csv),
        "matrix": str(config.matrix_npz),
        "cluster_categories": int(
            catalog["predicted_category"].isin(CLUSTER_CATEGORY_LABELS).sum()
        ),
        "unassigned_cluster_category": int(
            catalog["predicted_category"].eq("Unassigned").sum()
        ),
        "k8_cluster_counts": {
            str(cluster): int(count)
            for cluster, count in catalog["cluster"].value_counts().sort_index().items()
        },
        "sentiment_polarity_counts": {
            str(polarity): int(count)
            for polarity, count in catalog["sentiment_polarity"].value_counts().items()
        },
    }
    if with_chroma:
        result["chroma"] = build_chroma_vectors(
            matrix,
            catalog,
            config.chroma_dir,
            encoder_path=config.chroma_svd_joblib,
        )
    return result
