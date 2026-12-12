import html
import re
from pathlib import Path

import pandas as pd

TEXT_COLUMNS = ["isbn13", "title", "authors", "categories", "thumbnail",
                "description", "published_year", "average_rating"]

CLUSTER_CATEGORY_LABELS = (
    "Non-Fiction & Academic / Guides",
    "Romance, Drama & Life Fiction",
    "Classics, Short Stories & Historical",
    "Mystery, Thriller & Young Adult",
)

def clean_text(value: object) -> str:
    text = html.unescape("" if pd.isna(value) else str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_catalog(raw_csv: Path, clusters_csv: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(raw_csv)
    df = df.drop_duplicates(subset=["isbn13"])
    df = df.copy()

    df["title"] = df["title"].map(clean_text)
    df["subtitle"] = df["subtitle"].map(clean_text)
    df["authors"] = df["authors"].map(clean_text).replace("", pd.NA)
    df["categories"] = df["categories"].map(clean_text).replace("", pd.NA)
    df["description"] = df["description"].map(clean_text).replace("", pd.NA)
    df["authors"] = df["authors"].fillna("Unknown")
    df["categories"] = df["categories"].fillna("unknown")
    df = df[df["title"].notna() & df["title"].ne("")]
    df = df[df["description"].notna() & df["description"].ne("")]
    df = df[df["isbn13"].notna()]
    df = df.reset_index(drop=True)
    df["search_text"] = (
        df["title"].fillna("")
        + " "
        + df["subtitle"].fillna("")
        + " "
        + df["authors"].fillna("")
        + " "
        + df["categories"].fillna("")
        + " "
        + df["description"].fillna("")
    ).map(clean_text)
    df["row_id"] = df["isbn13"].astype(str)
    df["isbn13"] = df["isbn13"].astype(str)

    df["cluster"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["predicted_category"] = "Unassigned"
    if clusters_csv is not None and Path(clusters_csv).exists():
        legacy = pd.read_csv(clusters_csv)
        required = {"isbn13", "cluster", "predicted_category"}
        missing = required.difference(legacy.columns)
        if missing:
            raise ValueError(
                f"Legacy cluster file is missing required columns: {sorted(missing)}"
            )
        cluster_lookup = legacy[["isbn13", "cluster", "predicted_category"]].copy()
        cluster_lookup = cluster_lookup.rename(columns={
            "cluster": "legacy_k4_cluster",
            "predicted_category": "legacy_k4_category",
        })
        cluster_lookup["isbn13"] = cluster_lookup["isbn13"].astype(str)
        cluster_lookup = cluster_lookup.drop_duplicates("isbn13", keep="first")
        df = df.merge(
            cluster_lookup,
            on="isbn13",
            how="left",
            sort=False,
            validate="one_to_one",
        )
        df["legacy_k4_category"] = df["legacy_k4_category"].where(
            df["legacy_k4_category"].isin(CLUSTER_CATEGORY_LABELS),
            "Unassigned",
        )
        df["legacy_k4_cluster"] = pd.to_numeric(
            df["legacy_k4_cluster"], errors="coerce"
        ).astype("Int64")
        df["legacy_k4_cluster"] = df["legacy_k4_cluster"].where(
            df["legacy_k4_category"] != "Unassigned"
        )
        df = df.reset_index(drop=True)

    if "legacy_k4_cluster" not in df.columns:
        df["legacy_k4_cluster"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    if "legacy_k4_category" not in df.columns:
        df["legacy_k4_category"] = "Unassigned"

    return df
