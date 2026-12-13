import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import Normalizer
from .clustering import (
    K8_CLUSTER_GROUPS,
    K8_CLUSTER_RATIONALES,
    fit_description_vectors,
    top_word_frequencies,
)
from .sentiment import (
    SENTIMENT_FEATURE_WEIGHT,
    VADER_NEUTRAL_THRESHOLD,
    sentiment_feature_matrix,
)

def precision_recall_ndcg(relevant: set[str], ranked: list[str], k: int) -> tuple[float, float, float]:
    top = ranked[:k]
    hits = sum(item in relevant for item in top)
    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    dcg = sum(
        1.0 / np.log2(rank + 2)
        for rank, item in enumerate(top)
        if item in relevant
    )
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_hits))
    ndcg = dcg / idcg if idcg else 0.0
    return precision, recall, ndcg


def _summarize_query_metrics(metrics: dict, seed: int) -> tuple[dict, dict]:
    averages = {}
    uncertainty = {}
    for name, values in metrics.items():
        observations = np.asarray(values, dtype=float)
        averages[name] = float(np.mean(observations)) if observations.size else 0.0
        if observations.size == 0:
            uncertainty[name] = {
                "std": None,
                "bootstrap_95_ci": [None, None],
            }
            continue
        rng = np.random.default_rng(seed)
        bootstrap_indexes = rng.integers(
            0,
            observations.size,
            size=(1000, observations.size),
        )
        bootstrap_means = observations[bootstrap_indexes].mean(axis=1)
        uncertainty[name] = {
            "std": float(np.std(observations, ddof=1))
            if observations.size > 1 else 0.0,
            "bootstrap_95_ci": [
                float(np.percentile(bootstrap_means, 2.5)),
                float(np.percentile(bootstrap_means, 97.5)),
            ],
        }
    return averages, uncertainty


def evaluate_retrieval(catalog: pd.DataFrame, vectorizer, matrix,
                       sample_size: int = 600, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    candidate = catalog[
        catalog["title"].fillna("").str.strip().ne("")
        & catalog["categories"].fillna("unknown").ne("unknown")
    ]
    positions = candidate.index.to_numpy()
    size = min(sample_size, len(candidate))
    indexes = rng.choice(positions, size=size, replace=False)

    metric_names = ("precision@5", "precision@10", "recall@10", "ndcg@10")
    metrics = {name: [] for name in metric_names}
    query_details = []
    skipped_no_relevant = 0
    for index in indexes:
        row = candidate.loc[index]
        category = str(row["categories"]).split(",")[0].strip().lower()
        if not category:
            skipped_no_relevant += 1
            continue
        relevant = set(
            candidate.index[
                candidate["categories"].fillna("").astype(str).str.lower()
                .str.startswith(category)
            ].astype(str)
        )
        relevant.discard(str(index))
        if not relevant:
            skipped_no_relevant += 1
            continue

        query = vectorizer.transform([str(row["title"])])
        scores = (matrix @ query.T).toarray().ravel()
        scores[index] = -np.inf
        order = np.argsort(-scores, kind="stable")
        order = order[order != index][:10]
        ranked = [str(i) for i in order]
        p5, _, _ = precision_recall_ndcg(relevant, ranked, 5)
        p10, recall10, ndcg10 = precision_recall_ndcg(relevant, ranked, 10)
        query_metrics = {
            "precision@5": p5,
            "precision@10": p10,
            "recall@10": recall10,
            "ndcg@10": ndcg10,
        }
        for name, value in query_metrics.items():
            metrics[name].append(value)

        top10_results = []
        for rank, result_index in enumerate(order, start=1):
            result_row = catalog.loc[result_index]
            top10_results.append({
                "rank": rank,
                "row_id": str(result_row.get("row_id", result_index)),
                "title": str(result_row["title"]),
                "categories": str(result_row["categories"]),
                "is_relevant": str(result_index) in relevant,
            })
        query_details.append({
            "query_row_id": str(row.get("row_id", index)),
            "query_title": str(row["title"]),
            "query_category": str(row["categories"]),
            "relevant_books": len(relevant),
            "hits_at_5": int(round(p5 * 5)),
            "hits_at_10": int(round(p10 * 10)),
            **query_metrics,
            "top10_results": top10_results,
        })

    averages, metric_uncertainty = _summarize_query_metrics(metrics, seed)

    return {
        "sample_size": len(metrics["precision@10"]),
        "requested_sample_size": int(sample_size),
        "skipped_no_relevant": skipped_no_relevant,
        "seed": int(seed),
        "definition": "Proxy relevance: books whose categories start with the sampled query's category.",
        "metric_uncertainty": metric_uncertainty,
        "per_query": query_details,
        **averages,
    }


def evaluate_chroma_retrieval(catalog: pd.DataFrame, vectorizer, matrix,
                              chroma_dir: Path, query_details: list[dict],
                              seed: int = 42) -> dict:
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "ChromaDB is not installed. Install it with "
            "py -m pip install -e '.[vector-db]'"
        ) from exc

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection("books")
    stored = collection.get(include=["embeddings"])
    stored_ids = [str(row_id) for row_id in stored["ids"]]
    catalog_ids = catalog["row_id"].astype(str).tolist()
    stored_id_set = set(stored_ids)
    catalog_id_set = set(catalog_ids)
    if stored_id_set != catalog_id_set or len(stored_ids) != len(catalog_ids):
        raise ValueError(
            "Chroma collection IDs do not match the catalog; rebuild it with "
            "`book-recommender build --with-chroma` before evaluating."
        )

    stored_embeddings = stored.get("embeddings")
    if stored_embeddings is None or len(stored_embeddings) == 0:
        raise ValueError("Chroma collection contains no stored embeddings.")
    embedding_dimensions = len(stored_embeddings[0])
    embedding_by_id = {
        row_id: embedding
        for row_id, embedding in zip(stored_ids, stored_embeddings)
    }
    dense_vectors = np.asarray(
        [embedding_by_id[row_id] for row_id in catalog_ids],
        dtype=np.float32,
    )
    if dense_vectors.ndim != 2 or dense_vectors.shape[1] != embedding_dimensions:
        raise ValueError("Chroma collection has inconsistent embedding dimensions.")

    svd = TruncatedSVD(n_components=embedding_dimensions, random_state=seed)
    reconstructed = svd.fit_transform(matrix)
    reconstructed = Normalizer(copy=False).fit_transform(reconstructed).astype(
        np.float32
    )
    verification_rows = min(20, len(catalog))
    max_embedding_difference = float(np.max(np.abs(
        reconstructed[:verification_rows] - dense_vectors[:verification_rows]
    )))
    if max_embedding_difference > 1e-4:
        raise ValueError(
            "Reconstructed SVD embeddings do not match Chroma's stored vectors; "
            "the query encoder or catalog may be from a different build."
        )

    row_id_to_position = {
        row_id: position for position, row_id in enumerate(catalog_ids)
    }
    query_positions = []
    query_titles = []
    for query in query_details:
        query_id = str(query["query_row_id"])
        if query_id not in row_id_to_position:
            raise ValueError(f"Query book {query_id} is missing from the catalog.")
        query_positions.append(row_id_to_position[query_id])
        query_titles.append(str(query["query_title"]))

    query_tfidf = vectorizer.transform(query_titles)
    query_embeddings = Normalizer(copy=False).fit_transform(
        svd.transform(query_tfidf)
    ).astype(np.float32)
    neighbor_count = min(11, collection.count())
    chroma_results = collection.query(
        query_embeddings=query_embeddings.tolist(),
        n_results=neighbor_count,
        include=["distances"],
    )
    exact_scores = dense_vectors @ query_embeddings.T

    metric_names = (
        "precision@5",
        "precision@10",
        "recall@10",
        "ndcg@10",
    )
    chroma_metrics = {name: [] for name in metric_names}
    exact_metrics = {f"exact_dense_{name}": [] for name in metric_names}
    ann_recalls = []
    per_query = []
    categories = catalog["categories"].fillna("").astype(str).str.lower()
    eligible = (
        catalog["title"].fillna("").str.strip().ne("")
        & catalog["categories"].fillna("unknown").ne("unknown")
    )

    for query_index, (query, query_position) in enumerate(
        zip(query_details, query_positions)
    ):
        query_id = catalog_ids[query_position]
        query_category = (
            str(catalog.iloc[query_position]["categories"])
            .split(",")[0]
            .strip()
            .lower()
        )
        relevant = set(
            catalog.loc[
                eligible & categories.str.startswith(query_category),
                "row_id",
            ].astype(str)
        )
        relevant.discard(query_id)

        chroma_ranked = [
            str(row_id)
            for row_id in chroma_results["ids"][query_index]
            if str(row_id) != query_id
        ][:10]
        dense_query_scores = exact_scores[:, query_index].copy()
        dense_query_scores[query_position] = -np.inf
        exact_order = np.argsort(-dense_query_scores, kind="stable")[:10]
        exact_ranked = [catalog_ids[position] for position in exact_order]

        p5, _, _ = precision_recall_ndcg(relevant, chroma_ranked, 5)
        p10, recall10, ndcg10 = precision_recall_ndcg(
            relevant, chroma_ranked, 10
        )
        chroma_values = {
            "precision@5": p5,
            "precision@10": p10,
            "recall@10": recall10,
            "ndcg@10": ndcg10,
        }
        for name, value in chroma_values.items():
            chroma_metrics[name].append(value)

        exact_p5, _, _ = precision_recall_ndcg(relevant, exact_ranked, 5)
        exact_p10, exact_recall10, exact_ndcg10 = precision_recall_ndcg(
            relevant, exact_ranked, 10
        )
        exact_values = {
            "exact_dense_precision@5": exact_p5,
            "exact_dense_precision@10": exact_p10,
            "exact_dense_recall@10": exact_recall10,
            "exact_dense_ndcg@10": exact_ndcg10,
        }
        for name, value in exact_values.items():
            exact_metrics[name].append(value)

        ann_recall = (
            len(set(chroma_ranked) & set(exact_ranked)) / len(exact_ranked)
            if exact_ranked else 0.0
        )
        ann_recalls.append(ann_recall)

        top10_results = []
        for rank, row_id in enumerate(chroma_ranked, start=1):
            result_position = row_id_to_position[row_id]
            result_row = catalog.iloc[result_position]
            top10_results.append({
                "rank": rank,
                "row_id": row_id,
                "title": str(result_row["title"]),
                "categories": str(result_row["categories"]),
                "is_relevant": row_id in relevant,
            })
        per_query.append({
            "query_row_id": query_id,
            "query_title": str(catalog.iloc[query_position]["title"]),
            "query_category": str(catalog.iloc[query_position]["categories"]),
            "relevant_books": len(relevant),
            **chroma_values,
            **exact_values,
            "ann_recall@10": ann_recall,
            "top10_results": top10_results,
        })

    chroma_metrics["ann_recall@10"] = ann_recalls
    metric_averages, metric_uncertainty = _summarize_query_metrics(
        chroma_metrics, seed
    )
    exact_averages, exact_uncertainty = _summarize_query_metrics(
        exact_metrics, seed
    )
    sparse_by_query = {
        str(query["query_row_id"]): query for query in query_details
    }
    difference_values = {
        "chroma_minus_sparse": {name: [] for name in metric_names},
        "chroma_minus_exact_dense": {name: [] for name in metric_names},
    }
    for query in per_query:
        sparse_query = sparse_by_query[query["query_row_id"]]
        for name in metric_names:
            difference_values["chroma_minus_sparse"][name].append(
                query[name] - sparse_query[name]
            )
            difference_values["chroma_minus_exact_dense"][name].append(
                query[name] - query[f"exact_dense_{name}"]
            )

    paired_differences = {}
    for comparison, values in difference_values.items():
        means, uncertainties = _summarize_query_metrics(values, seed)
        paired_differences[comparison] = {
            name: {
                "mean_difference": means[name],
                **uncertainties[name],
            }
            for name in metric_names
        }
    return {
        "collection": collection.name,
        "collection_count": int(collection.count()),
        "catalog_rows": int(len(catalog)),
        "catalog_ids_match": True,
        "embedding_dimensions": int(embedding_dimensions),
        "embedding_space": (
            collection.metadata.get("hnsw:space", "l2")
            if collection.metadata else "l2"
        ),
        "svd_random_state": int(seed),
        "svd_explained_variance_ratio": float(
            svd.explained_variance_ratio_.sum()
        ),
        "verified_embedding_rows": int(verification_rows),
        "max_embedding_difference": max_embedding_difference,
        "query_count": len(per_query),
        "seed": int(seed),
        "metrics": metric_averages,
        "metric_uncertainty": metric_uncertainty,
        "exact_dense_metrics": exact_averages,
        "exact_dense_metric_uncertainty": exact_uncertainty,
        "paired_differences": paired_differences,
        "per_query": per_query,
    }


def evaluate_clustering(catalog: pd.DataFrame, sample_size: int = 3000,
                        seed: int = 42) -> dict:
    vectorizer, tfidf, svd, vectors = fit_description_vectors(
        catalog["description"], seed=seed
    )

    rng = np.random.default_rng(seed)
    size = min(sample_size, len(vectors))
    sample = rng.choice(len(vectors), size=size, replace=False)
    x_sample = vectors[sample]

    results = []
    inertia = []
    k8_details = []
    candidate_ks = (3, 4, 5, 6, 8)
    for k in candidate_ks:
        model = KMeans(n_clusters=k, random_state=seed, n_init=10, max_iter=300)
        labels = model.fit_predict(vectors)
        metric_labels = labels[sample]
        silhouette = silhouette_score(x_sample, metric_labels, metric="cosine")
        db = davies_bouldin_score(x_sample, metric_labels)
        ch = calinski_harabasz_score(x_sample, metric_labels)
        results.append({
            "k": k,
            "silhouette_cosine": float(silhouette),
            "davies_bouldin": float(db),
            "calinski_harabasz": float(ch),
        })
        inertia.append({"k": k, "inertia": float(model.inertia_)})
        if k == 8:
            for cluster_id in range(k):
                member_indexes = np.flatnonzero(labels == cluster_id)
                cluster_row = catalog.iloc[member_indexes]
                word_frequencies = top_word_frequencies(
                    cluster_row["description"],
                    limit=12,
                )
                legacy_counts = (
                    cluster_row["legacy_k4_category"]
                    .value_counts()
                    .to_dict()
                    if "legacy_k4_category" in cluster_row.columns else {}
                )
                distances = np.linalg.norm(
                    vectors[member_indexes] - model.cluster_centers_[cluster_id],
                    axis=1,
                )
                representative_order = np.argsort(distances)[:5]
                representatives = []
                for local_index in representative_order:
                    row = cluster_row.iloc[local_index]
                    representatives.append({
                        "title": str(row["title"]),
                        "authors": str(row["authors"]),
                        "description": str(row["description"])[:220],
                    })
                mapped_counts = {
                    str(label): int(count)
                    for label, count in legacy_counts.items()
                    if label != "Unassigned"
                }
                legacy_majority_reference = (
                    max(mapped_counts, key=mapped_counts.get)
                    if mapped_counts else "Needs manual review"
                )
                assigned_group = K8_CLUSTER_GROUPS[cluster_id]
                k8_details.append({
                    "cluster_id": cluster_id,
                    "size": int(len(member_indexes)),
                    "top_terms": [item["word"] for item in word_frequencies],
                    "top_word_frequencies": word_frequencies,
                    "representative_books": representatives,
                    "legacy_k4_group_counts": {
                        str(label): int(count) for label, count in legacy_counts.items()
                    },
                    "legacy_k4_majority_reference_only": legacy_majority_reference,
                    "four_group": assigned_group,
                    "group_rationale": K8_CLUSTER_RATIONALES[cluster_id],
                    "mapping_status": "approved_and_applied",
                })

    return {
        "lsa_shape": list(vectors.shape),
        "explained_variance_ratio": float(svd.explained_variance_ratio_.sum()),
        "settings": {
            "candidate_ks": list(candidate_ks),
            "metric_sample_size": int(size),
            "metric_sample_seed": int(seed),
            "lsa_components": int(vectors.shape[1]),
            "lsa_random_state": int(seed),
            "kmeans_random_state": int(seed),
            "kmeans_n_init": 10,
            "kmeans_max_iter": 300,
        },
        "models": results,
        "elbow": inertia,
        "k8_cluster_analysis": k8_details,
    }


def evaluate_sentiment(catalog: pd.DataFrame, sample_size: int = 3000,
                       seed: int = 42) -> dict:
    features, lexicon_scores = sentiment_feature_matrix(
        catalog["description"], analyzer=None
    )
    cluster_ids = catalog["sentiment_cluster"].to_numpy(dtype=int)
    labels = catalog["sentiment_polarity"].astype(str).to_numpy()
    compounds = catalog["sentiment_compound"].to_numpy(dtype=float)

    rng = np.random.default_rng(seed)
    size = min(sample_size, len(catalog))
    sample = rng.choice(len(catalog), size=size, replace=False)
    sampled_labels = cluster_ids[sample]
    silhouette = None
    if np.unique(sampled_labels).size > 1:
        silhouette = float(
            silhouette_score(features[sample], sampled_labels, metric="cosine")
        )

    vader_compound = lexicon_scores["compound"].to_numpy(dtype=float)
    non_neutral = np.abs(vader_compound) >= VADER_NEUTRAL_THRESHOLD
    vader_polarities = np.where(vader_compound >= 0, "Positive", "Negative")
    lexicon_agreement = (
        float(np.mean(labels[non_neutral] == vader_polarities[non_neutral]))
        if non_neutral.any()
        else None
    )

    summaries = []
    for cluster_id in sorted(np.unique(cluster_ids)):
        mask = cluster_ids == cluster_id
        cluster_polarity = str(labels[np.flatnonzero(mask)[0]])
        cluster_compounds = compounds[mask]
        summaries.append({
            "cluster_id": int(cluster_id),
            "polarity": cluster_polarity,
            "books": int(mask.sum()),
            "mean_compound": float(np.mean(cluster_compounds)),
            "median_compound": float(np.median(cluster_compounds)),
            "positive_lexicon_share": float(
                np.mean(cluster_compounds >= VADER_NEUTRAL_THRESHOLD)
            ),
            "negative_lexicon_share": float(
                np.mean(cluster_compounds <= -VADER_NEUTRAL_THRESHOLD)
            ),
            "neutral_lexicon_share": float(
                np.mean(np.abs(cluster_compounds) < VADER_NEUTRAL_THRESHOLD)
            ),
        })

    positive_mean = next(
        row["mean_compound"] for row in summaries
        if row["polarity"] == "Positive"
    )
    negative_mean = next(
        row["mean_compound"] for row in summaries
        if row["polarity"] == "Negative"
    )
    examples = {}
    for polarity in ("Positive", "Negative"):
        indexes = np.flatnonzero(labels == polarity)
        order = indexes[np.argsort(compounds[indexes])]
        if polarity == "Positive":
            order = order[::-1]
        examples[polarity] = [
            {
                "title": str(catalog.iloc[index]["title"]),
                "compound": float(compounds[index]),
                "description": str(catalog.iloc[index]["description"])[:220],
            }
            for index in order[:5]
        ]

    return {
        "method": (
            "NLTK VADER lexicon scores appended to description TF-IDF, "
            "L2-normalized, then clustered by spherical K-Means K=2; cluster "
            "names are oriented by mean VADER compound score."
        ),
        "ground_truth_available": False,
        "accuracy_metrics_reported": False,
        "lexicon_feature_weight": SENTIMENT_FEATURE_WEIGHT,
        "vader_neutral_threshold": VADER_NEUTRAL_THRESHOLD,
        "evaluation_sample_size": size,
        "silhouette_cosine": silhouette,
        "cluster_polarity_gap": float(positive_mean - negative_mean),
        "lexicon_agreement_on_non_neutral": lexicon_agreement,
        "non_neutral_lexicon_coverage": float(np.mean(non_neutral)),
        "lexicon_polarity_counts": {
            str(label): int(count)
            for label, count in pd.Series(
                np.where(
                    vader_compound >= VADER_NEUTRAL_THRESHOLD,
                    "Positive",
                    np.where(
                        vader_compound <= -VADER_NEUTRAL_THRESHOLD,
                        "Negative",
                        "Neutral",
                    ),
                )
            ).value_counts().items()
        },
        "clusters": summaries,
        "extreme_examples": examples,
        "interpretation": (
            "These are unsupervised, lexicon-oriented polarity pseudo-labels. "
            "Silhouette and lexicon agreement are diagnostics, not accuracy "
            "against independently labeled ground truth."
        ),
    }


def evaluate_data(raw_csv: Path, processed_csv: Path) -> dict:
    raw = pd.read_csv(raw_csv)
    processed = pd.read_csv(processed_csv)
    missing_raw = raw.isna().sum()
    cluster_counts = (
        processed["predicted_category"].fillna("Unassigned").value_counts().to_dict()
        if "predicted_category" in processed.columns else {}
    )
    legacy_counts = (
        processed["legacy_k4_category"].fillna("Unassigned").value_counts().to_dict()
        if "legacy_k4_category" in processed.columns else {}
    )
    sentiment_counts = (
        processed["sentiment_polarity"].fillna("Unassigned").value_counts().to_dict()
        if "sentiment_polarity" in processed.columns else {}
    )
    sentiment_lexicon_counts = (
        processed["sentiment_lexicon_polarity"]
        .fillna("Unassigned").value_counts().to_dict()
        if "sentiment_lexicon_polarity" in processed.columns else {}
    )
    return {
        "raw_rows": len(raw),
        "raw_columns": len(raw.columns),
        "processed_rows": len(processed),
        "removed_rows": len(raw) - len(processed),
        "raw_missing_values": {str(k): int(v) for k, v in missing_raw.items()},
        "raw_duplicate_isbn13": int(raw["isbn13"].duplicated().sum()),
        "processed_duplicate_isbn13": int(processed["isbn13"].duplicated().sum()),
        "processed_empty_titles": int(processed["title"].fillna("").str.strip().eq("").sum()),
        "processed_empty_descriptions": int(processed["description"].fillna("").str.strip().eq("").sum()),
        "cluster_category_counts": {str(k): int(v) for k, v in cluster_counts.items()},
        "legacy_k4_category_counts": {
            str(k): int(v) for k, v in legacy_counts.items()
        },
        "sentiment_polarity_counts": {
            str(k): int(v) for k, v in sentiment_counts.items()
        },
        "sentiment_lexicon_polarity_counts": {
            str(k): int(v) for k, v in sentiment_lexicon_counts.items()
        },
        "cluster_category_labeled_rows": int(
            sum(v for k, v in cluster_counts.items() if k != "Unassigned")
        ),
        "cluster_category_unassigned_rows": int(cluster_counts.get("Unassigned", 0)),
    }
