from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    project_root: Path
    legacy_root: Path

    @property
    def raw_csv(self) -> Path:
        return self.legacy_root / "data" / "raw" / "books.csv"

    @property
    def author_fills_csv(self) -> Path:
        return self.legacy_root / "data" / "intermediate" / "missing_authors_filled.csv"

    @property
    def category_fills_csv(self) -> Path:
        return self.legacy_root / "data" / "intermediate" / "missing_categories_filled.csv"

    @property
    def legacy_clusters_csv(self) -> Path:
        return self.legacy_root / "data" / "processed" / "books_with_clusters.csv"

    @property
    def processed_dir(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def catalog_csv(self) -> Path:
        return self.processed_dir / "catalog.csv"

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def vectorizer_joblib(self) -> Path:
        return self.artifacts_dir / "tfidf.joblib"

    @property
    def matrix_npz(self) -> Path:
        return self.artifacts_dir / "tfidf_matrix.npz"

    @property
    def catalog_joblib(self) -> Path:
        return self.artifacts_dir / "catalog.joblib"

    @property
    def chroma_dir(self) -> Path:
        return self.artifacts_dir / "chroma"

    @property
    def chroma_svd_joblib(self) -> Path:
        return self.artifacts_dir / "chroma_svd.joblib"


def default_config() -> Config:
    project_root = Path(__file__).resolve().parents[2]
    return Config(project_root=project_root, legacy_root=project_root.parent)
