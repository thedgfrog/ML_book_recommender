# AI Engineering Project Report

> A separate revised implementation and detailed design report are available in
> [`revised/`](revised/). The revised project is a new source tree and does not
> replace or modify the legacy notebooks, raw data, or generated artifacts.

## 1. Executive Summary

This workspace contains a book recommendation and discovery project built around
catalog metadata, text cleaning, TF-IDF text features, clustering, emotion
labels, vector search, and a Gradio interface. The strongest reproducible
implementation candidate is
`notebooks/book-recommender/Book_Recommender_Project_Source_Code.ipynb`; the
project summary, UI, and ChromaDB variants are supporting or experimental
notebooks.

The current workspace is notebook-centric, Colab-oriented, and has no package
source tree, dependency manifest, automated tests, or documented entry point.
It also contains generated data and model artifacts in several incompatible
states. The main engineering priority is to promote the canonical notebook into
a small Python package and separate raw data, processed data, experiment
notebooks, and generated vector indexes.

## 2. Project Goal

The recommender aims to:

- Clean and enrich a book catalog.
- Represent book descriptions as text features.
- Find similar books with TF-IDF/cosine or ChromaDB vector search.
- Assign books to clusters or category themes.
- Rank or filter books by emotional attributes.
- Provide a Gradio-based interactive UI.

The system is a research prototype rather than a production application. It
does not currently expose a stable API or command-line entry point.

## 3. Workspace Organization

```text
ML_PROJECT/
├── data/
│   ├── raw/
│   ├── processed/
│   └── intermediate/
├── artifacts/
│   └── vector_db/
├── notebooks/
│   ├── book-recommender/
│   ├── experiments/
│   └── other/
└── report.md
```

- `data/raw/` contains the original catalog.
- `data/processed/` contains cleaned and enriched datasets.
- `data/intermediate/` contains missing-author and missing-category work files.
- `artifacts/vector_db/` contains the persisted TF-IDF and ChromaDB assets.
- `notebooks/book-recommender/` contains the primary pipeline, report, UI, and
  vector-search variants.
- `notebooks/experiments/` contains category exploration and emotion modeling
  experiments.
- `notebooks/other/` contains a separate machine-learning notebook that is not
  part of the book recommender.

## 4. Data Inventory

| Asset | Rows | Columns | Role |
|---|---:|---:|---|
| `data/raw/books.csv` | 6,810 | 12 | Original catalog |
| `data/processed/books_cleaned.csv` | 6,383 | 10 | Initial cleaned catalog |
| `data/processed/books_cleaned_v2.csv` | 6,377 | 10 | Revised cleaned catalog |
| `data/processed/books_with_clusters.csv` | 6,377 | 13 | Catalog with cluster assignment |
| `data/processed/books_with_emotions.csv` | 6,377 | 23 | Catalog with cluster and emotion fields |
| `data/processed/category_emotional_book_recommender.csv` | 5,197 | 24 | Category/emotion-oriented recommender dataset |
| `data/intermediate/missing_authors_filled.csv` | 65 | 8 | Author imputation output |
| `data/intermediate/missing_categories_filled.csv` | 88 | 3 | Category imputation output |

Across the current CSV assets:

- Raw data has 5,326 null values and no duplicate rows.
- The cleaned datasets have no duplicate rows.
- `books_cleaned.csv` to `books_cleaned_v2.csv` removes six rows.
- `books_cleaned_v2.csv` and the two cluster/emotion datasets share the same
  6,377-row shape, suggesting a likely derived lineage.
- The category/emotion recommender dataset is smaller by 1,180 rows and must
  not be assumed to be a superset or fully cleaned successor without validating
  its exact transformation.

The raw metadata columns are: ISBN-13, ISBN-10, title, subtitle, authors,
categories, thumbnail, description, publication year, average rating, page
count, and ratings count.

## 5. AI and ML Pipeline

The primary notebook combines several stages:

1. Load and integrate the raw catalog.
2. Fill or infer missing author and category values.
3. Clean, merge, and normalize text fields.
4. Remove records that lack sufficient text or metadata.
5. Build TF-IDF features from book descriptions.
6. Reduce text dimensions with SVD/LSA.
7. Normalize vectors and compare clustering methods.
8. Select clusters with metrics and visualization.
9. Create emotion or category attributes.
10. Persist TF-IDF data and/or build a ChromaDB index.
11. Retrieve similar books and serve results through Gradio.

Observed methods include TF-IDF, Truncated SVD, K-Means, HDBSCAN,
Agglomerative Clustering, DBSCAN, Gaussian Mixture clustering, cosine or
Euclidean similarity, and multi-label emotion classification experiments.

## 6. Notebook Inventory

### Primary book-recommender notebooks

- `Book_Recommender_Project_Source_Code.ipynb`: 129 cells; the most complete
  pipeline, from cleaning through clustering and vector search.
- `Project_Summary_Report.ipynb`: 33 cells; a summarized engineering report
  with data cleaning and TF-IDF, LSA, clustering, and ChromaDB work.
- `UI.ipynb`: 14 cells; prepares dominant emotions and rebuilds the TF-IDF
  interface.
- `book_recommender_chromadb_colab.ipynb`: 29 cells; standalone TF-IDF +
  ChromaDB Colab variant.
- `vectorsearch.ipynb`: 4 cells; a small data exploration/vector-search
  starting point.

### Experiments

- `category_explorer.ipynb`: sentence embeddings and category clustering.
- `category_explorer_rewritten.ipynb`: TF-IDF/SVD clustering with K-Means,
  HDBSCAN, UMAP, BIRCH, and Gradio variants.
- `data_explorer.ipynb`: catalog data cleaning and missing-value analysis.
- `filter_by_emotions.ipynb`: multi-label TF-IDF and LinearSVC emotion
  filtering experiment.

### Other

- `File 5_ Project Source Code.ipynb`: a 121-cell insurance or tabular regression
  analysis covering age, BMI, sex, smoking status, and medical cost prediction.
  It is unrelated to the book recommender and should remain isolated.

## 7. Generated Artifacts

`artifacts/vector_db/book_vector_db_ml/` contains:

- `tfidf_matrix.npy`, approximately 487 MiB.
- `tfidf_vectorizer.pkl`.
- `chroma.sqlite3`, approximately 48 MiB.
- Four ChromaDB collection directories.

The TF-IDF matrix and SQLite data are substantial generated products and should
not be treated as source files. They should be reproducible from versioned data
and a deterministic build command.

## 8. Engineering Risks

### High

- No dependency manifest means exact package versions are unknown.
- No automated tests or CI checks protect data and ranking behavior.
- Generated artifact lineage is unclear; the matrix and CSV files may not
  match.
- The notebooks rely on Google Colab and Google Drive paths.
- Large model/data files consume about 644 MB of workspace storage.

### Medium

- There is no explicit schema or data validation.
- Notebook outputs contain stale execution state and are not deterministic
  evidence of the source.
- Several clustering and UI variants duplicate implementation logic.
- Relative or absolute paths are not standardized.
- Missing-data outputs have not been reconciled against the canonical cleaned
  datasets.

### Low

- No license or dataset provenance is documented.
- Notebook naming and cell structure are inconsistent.
- The separate insurance notebook makes project scope ambiguous.

## 9. Recommended Target Architecture

The next engineering milestone should extract reusable code:

```text
src/book_recommender/
├── config.py
├── data/
│   ├── ingest.py
│   ├── clean.py
│   └── validate.py
├── features/
│   └── tfidf.py
├── models/
│   ├── clustering.py
│   ├── emotions.py
│   └── retrieval.py
└── app/
    └── gradio_app.py

tests/
├── test_clean.py
├── test_features.py
├── test_retrieval.py
└── test_app.py

requirements.txt or pyproject.toml
README.md
```

## 10. Prioritized Implementation Plan

### Phase 1: Baseline and reproducibility

- Establish `Book_Recommender_Project_Source_Code.ipynb` as the canonical
  notebook.
- Add `pyproject.toml` or `requirements.txt` with pinned direct dependencies.
- Add a seed and configuration file.
- Replace Google Drive assumptions with environment-relative paths.
- Document the expected clean, processed, and generated artifact stages.

### Phase 2: Package the core pipeline

- Extract data loading and cleaning into functions.
- Extract TF-IDF, clustering, emotion, and retrieval logic.
- Add a CLI or one build script that regenerates processed datasets and indexes.
- Emit provenance metadata with source row counts and package versions.

### Phase 3: Quality gates

- Test missing-value handling and duplicate removal.
- Test retrieval for empty, unknown, and valid queries.
- Validate output schemas and no-null rules.
- Add a small offline smoke test that does not download external models.
- Add CI for formatting, linting, and tests.

### Phase 4: Application

- Rebuild the Gradio UI from the packaged retrieval API.
- Clearly distinguish content-based search, cluster browsing, and emotion
  filtering.
- Add example queries and visible result provenance.
- Add pagination and no-result behavior.

### Phase 5: Experiment governance

- Keep exploratory notebooks in `notebooks/experiments/`.
- Record the winner of each clustering experiment and its metric tradeoffs.
- Remove or archive notebooks once behavior is implemented and tested in source.
- Keep generated vector databases out of source control or provide clear build
  instructions.

## 11. Recommended Success Metrics

- Reproducibility: clean build succeeds from raw CSV on a new machine.
- Data quality: 100% of output schema fields pass validation.
- Retrieval quality: use labeled relevant/irrelevant pairs for precision,
  recall, and NDCG evaluation.
- Latency: measure median and p95 query response time.
- Reliability: automated tests cover ingestion, retrieval, and app launch.
- Maintainability: the UI calls a tested service or function, not duplicated
  notebook code.

## 12. Conclusion

The project has a coherent machine-learning direction, useful intermediate
datasets, and a complete exploration of text retrieval and clustering concepts.
The immediate bottleneck is engineering structure: reproducibility, canonical
lineage, dependency control, tests, and extraction from notebooks. The
workspace is now organized enough to identify the production candidate and
experiments, but the book recommender should not be considered deployable until
its canonical pipeline is rebuilt as source code and validated with data and
retrieval tests.
