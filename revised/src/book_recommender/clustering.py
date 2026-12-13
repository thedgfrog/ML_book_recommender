import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import text
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer


K8_CLUSTER_GROUPS = {
    0: "Romance, Drama & Life Fiction",
    1: "Non-Fiction & Academic / Guides",
    2: "Mystery, Thriller & Young Adult",
    3: "Romance, Drama & Life Fiction",
    4: "Classics, Short Stories & Historical",
    5: "Mystery, Thriller & Young Adult",
    6: "Non-Fiction & Academic / Guides",
    7: "Classics, Short Stories & Historical",
}

K8_CLUSTER_RATIONALES = {
    0: "Broad young/family/romance story vocabulary; low confidence.",
    1: "Guide, information, recipes, advice, and practical instructional vocabulary.",
    2: "Murder, killer, detective, case, and police vocabulary.",
    3: "Life, family, love, career, and personal-story vocabulary.",
    4: "War and history vocabulary; representatives include historical war titles.",
    5: "School-age and young-character vocabulary; likely young-adult books.",
    6: "History, philosophy, political, social, and introduction vocabulary.",
    7: "Short stories, essays, tales, poems, and literary-collection vocabulary.",
}

_CUSTOM_STOPWORDS = {
    "reprint", "printing", "print", "printed", "edition", "editions",
    "000", "copies", "copy", "publication", "published", "publisher",
    "publishers", "paperback", "hardcover", "isbn", "book", "books",
    "author", "authors", "presents", "includes", "including", "volume",
    "volumes", "work", "works", "written", "writing", "new", "best",
    "bestselling", "bestseller", "award", "famous", "popular",
}


def build_description_tfidf(descriptions):
    descriptions = list(descriptions)
    description_count = len(descriptions)
    stop_words = list(text.ENGLISH_STOP_WORDS.union(_CUSTOM_STOPWORDS))
    vectorizer = TfidfVectorizer(
        stop_words=stop_words,
        max_features=20_000,
        ngram_range=(1, 2),
        min_df=2 if description_count > 2 else 1,
        max_df=0.85 if description_count > 2 else 1.0,
        sublinear_tf=True,
    )
    tfidf = vectorizer.fit_transform(pd.Series(descriptions).fillna("").astype(str))
    return vectorizer, tfidf


def fit_description_vectors(descriptions, seed: int = 42):
    vectorizer, tfidf = build_description_tfidf(descriptions)
    components = min(100, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
    if components < 1:
        raise ValueError("At least two descriptions and two TF-IDF features are required.")
    svd = TruncatedSVD(n_components=components, random_state=seed)
    vectors = make_pipeline(svd, Normalizer(copy=False)).fit_transform(tfidf)
    return vectorizer, tfidf, svd, vectors


def fit_k8_cluster_labels(descriptions, seed: int = 42) -> np.ndarray:
    _, _, _, vectors = fit_description_vectors(descriptions, seed=seed)
    model = KMeans(
        n_clusters=min(8, len(vectors)),
        random_state=seed,
        n_init=10,
        max_iter=300,
    )
    return model.fit_predict(vectors)


def top_word_frequencies(descriptions, limit: int = 12) -> list[dict]:
    cleaned = pd.Series(descriptions).fillna("").astype(str)
    if cleaned.str.strip().eq("").all():
        return []

    stop_words = list(text.ENGLISH_STOP_WORDS.union(_CUSTOM_STOPWORDS))
    vectorizer = CountVectorizer(
        stop_words=stop_words,
        ngram_range=(1, 1),
        max_features=20_000,
    )
    counts = vectorizer.fit_transform(cleaned)
    frequencies = np.asarray(counts.sum(axis=0)).ravel()
    term_names = vectorizer.get_feature_names_out()
    order = np.argsort(-frequencies, kind="stable")[:limit]
    return [
        {
            "word": str(term_names[index]),
            "frequency": int(frequencies[index]),
        }
        for index in order
        if frequencies[index] > 0
    ]
