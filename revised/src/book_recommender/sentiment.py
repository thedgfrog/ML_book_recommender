import numpy as np
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from scipy import sparse
from sklearn.preprocessing import normalize

from .clustering import build_description_tfidf


SENTIMENT_POLARITIES = ("Positive", "Negative")
SENTIMENT_FEATURE_WEIGHT = 1.0
VADER_NEUTRAL_THRESHOLD = 0.05


def _load_analyzer() -> SentimentIntensityAnalyzer:
    try:
        return SentimentIntensityAnalyzer()
    except LookupError as exc:
        raise RuntimeError(
            "The NLTK VADER lexicon is missing. Install the project and run "
            "`py -c \"import nltk; nltk.download('vader_lexicon')\"`."
        ) from exc


def sentiment_feature_matrix(descriptions, analyzer=None):
    descriptions = pd.Series(descriptions).fillna("").astype(str).tolist()
    analyzer = analyzer or _load_analyzer()
    vectorizer, tfidf = build_description_tfidf(descriptions)
    scores = pd.DataFrame(
        [analyzer.polarity_scores(text) for text in descriptions],
        columns=("neg", "neu", "pos", "compound"),
    )
    lexicon_features = sparse.csr_matrix(
        scores[["pos", "neg", "compound"]].to_numpy(dtype=np.float64)
        * SENTIMENT_FEATURE_WEIGHT
    )
    features = sparse.hstack((tfidf, lexicon_features), format="csr")
    return normalize(features, norm="l2", axis=1), scores


def _initialize_centers(features, rng, k: int) -> np.ndarray:
    selected = [int(rng.integers(features.shape[0]))]
    centers = [features.getrow(selected[0]).toarray().ravel()]
    closest_similarity = np.asarray(features @ centers[0]).ravel()
    while len(centers) < k:
        distances = np.maximum(1.0 - closest_similarity, 0.0) ** 2
        distances[selected] = 0.0
        total = distances.sum()
        if total <= 0.0:
            remaining = np.setdiff1d(
                np.arange(features.shape[0]), np.asarray(selected), assume_unique=True
            )
            next_index = int(rng.choice(remaining))
        else:
            next_index = int(rng.choice(features.shape[0], p=distances / total))
        selected.append(next_index)
        center = features.getrow(next_index).toarray().ravel()
        centers.append(center)
        similarity = np.asarray(features @ center).ravel()
        closest_similarity = np.maximum(closest_similarity, similarity)
    return np.vstack(centers)


def spherical_kmeans(features, k: int = 2, seed: int = 42,
                     n_init: int = 10, max_iter: int = 100):
    features = normalize(sparse.csr_matrix(features), norm="l2", axis=1)
    if features.shape[0] < k:
        raise ValueError("Spherical K-Means requires at least k documents.")

    best = None
    for restart in range(n_init):
        rng = np.random.default_rng(seed + restart)
        centers = _initialize_centers(features, rng, k)
        previous_labels = None
        for _ in range(max_iter):
            similarities = np.asarray(features @ centers.T)
            labels = similarities.argmax(axis=1)
            if previous_labels is not None and np.array_equal(
                labels, previous_labels
            ):
                break

            updated_centers = []
            for cluster_id in range(k):
                members = features[labels == cluster_id]
                if members.shape[0] == 0:
                    farthest_index = int(np.argmin(similarities.max(axis=1)))
                    centroid = features.getrow(farthest_index).toarray().ravel()
                else:
                    centroid = np.asarray(members.sum(axis=0)).ravel()
                norm = np.linalg.norm(centroid)
                if norm == 0.0:
                    break
                updated_centers.append(centroid / norm)
            if len(updated_centers) != k:
                break
            centers = np.vstack(updated_centers)
            previous_labels = labels

        similarities = np.asarray(features @ centers.T)
        labels = similarities.argmax(axis=1)
        if np.unique(labels).size != k:
            continue
        objective = float(np.max(similarities, axis=1).mean())
        if best is None or objective > best[2]:
            best = labels.copy(), centers.copy(), objective

    if best is None:
        raise ValueError(
            "Spherical K-Means could not form two non-empty clusters; "
            "the descriptions may not contain enough distinct sentiment/text features."
        )
    return best


def fit_lexicon_spherical_sentiment(descriptions, analyzer=None,
                                   seed: int = 42) -> pd.DataFrame:
    features, scores = sentiment_feature_matrix(descriptions, analyzer=analyzer)
    cluster_ids, _, _ = spherical_kmeans(features, k=2, seed=seed)
    means = scores.assign(cluster=cluster_ids).groupby("cluster")["compound"].mean()
    ordered_clusters = means.sort_values(kind="stable").index.tolist()
    if (
        len(ordered_clusters) != 2
        or means.loc[ordered_clusters[0]] > -VADER_NEUTRAL_THRESHOLD
        or means.loc[ordered_clusters[1]] < VADER_NEUTRAL_THRESHOLD
    ):
        raise ValueError(
            "The spherical clusters do not have clearly opposite mean VADER "
            "polarity (compound must cross the ±0.05 neutral thresholds); "
            "binary labels would be arbitrary."
        )
    polarity_by_cluster = {
        ordered_clusters[0]: "Negative",
        ordered_clusters[1]: "Positive",
    }

    result = scores.rename(columns={
        "neg": "sentiment_negative",
        "neu": "sentiment_neutral",
        "pos": "sentiment_positive",
        "compound": "sentiment_compound",
    })
    result["sentiment_cluster"] = cluster_ids
    result["sentiment_polarity"] = [
        polarity_by_cluster[int(cluster_id)] for cluster_id in cluster_ids
    ]
    result["sentiment_lexicon_polarity"] = np.select(
        [
            result["sentiment_compound"] >= VADER_NEUTRAL_THRESHOLD,
            result["sentiment_compound"] <= -VADER_NEUTRAL_THRESHOLD,
        ],
        ["Positive", "Negative"],
        default="Neutral",
    )
    return result
