from pathlib import Path
import joblib
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf(texts, max_features: int = 20_000):
    document_count = len(texts)
    min_df = 2 if document_count >= 10 else 1
    max_df = 0.85 if document_count >= 10 else 1.0
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(texts)
    matrix = sparse.csr_matrix(matrix)
    return vectorizer, matrix


def save_features(vectorizer, matrix, vectorizer_path: Path, matrix_path: Path) -> None:
    vectorizer_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, vectorizer_path)
    sparse.save_npz(matrix_path, matrix)
