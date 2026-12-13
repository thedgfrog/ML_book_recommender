from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer


def build_chroma_vectors(tfidf_matrix, catalog: pd.DataFrame,
                         chroma_dir: Path, dimensions: int = 256,
                         seed: int = 42,
                         encoder_path: Path | None = None) -> dict:
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "ChromaDB is not installed. Install it with "
            "py -m pip install -e '.[vector-db]'"
        ) from exc

    dimensions = min(dimensions, max(2, tfidf_matrix.shape[0] - 1),
                     max(2, tfidf_matrix.shape[1] - 1))
    svd = TruncatedSVD(n_components=dimensions, random_state=seed)
    vectors = svd.fit_transform(tfidf_matrix)
    vectors = Normalizer(copy=False).fit_transform(vectors).astype(np.float32)

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    existing = client.get_or_create_collection(
        name="books",
        metadata={"hnsw:space": "cosine"},
    )

    if existing.count():
        existing_ids = existing.get(include=[])["ids"]
        if existing_ids:
            existing.delete(ids=existing_ids)

    batch_size = 500
    for start in range(0, len(catalog), batch_size):
        stop = min(start + batch_size, len(catalog))
        batch = catalog.iloc[start:stop]
        ids = batch["row_id"].astype(str).tolist()
        embeddings = vectors[start:stop].tolist()
        documents = batch["search_text"].fillna("").astype(str).tolist()
        metadatas = []
        for _, row in batch.iterrows():
            metadatas.append({
                "title": str(row["title"])[:500],
                "authors": str(row["authors"])[:500],
                "categories": str(row["categories"])[:500],
                "cluster": int(row["cluster"]),
                "predicted_category": str(row.get("predicted_category", "Unassigned"))[:200],
                "sentiment_polarity": str(row["sentiment_polarity"])[:20],
                "sentiment_lexicon_polarity": str(
                    row["sentiment_lexicon_polarity"]
                )[:20],
                "sentiment_positive": float(row["sentiment_positive"]),
                "sentiment_negative": float(row["sentiment_negative"]),
                "sentiment_neutral": float(row["sentiment_neutral"]),
                "sentiment_compound": float(row["sentiment_compound"]),
                "isbn13": str(row["isbn13"])[:100],
            })
        existing.add(ids=ids, embeddings=embeddings,
                     documents=documents, metadatas=metadatas)

    if existing.count() != len(catalog):
        raise RuntimeError(
            "Chroma collection row count does not match the catalog after build."
        )
    if encoder_path is not None:
        encoder_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(svd, encoder_path)

    return {
        "backend": "chromadb",
        "path": str(chroma_dir),
        "collection": "books",
        "rows": existing.count(),
        "dimensions": dimensions,
        "explained_variance_ratio": float(svd.explained_variance_ratio_.sum()),
        "encoder": str(encoder_path) if encoder_path is not None else None,
    }
