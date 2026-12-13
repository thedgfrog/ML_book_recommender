# Revised Book Recommender - Engineering Report

## 1. Scope

This report describes the revised implementation in `revised/`. The original notebooks and data remain unchanged. The revised project converts the canonical ideas in the legacy pipeline into package code, a deterministic offline build, tested retrieval, and an optional Gradio UI.

## 2. What the old project does

The legacy workspace loads `data/raw/books.csv`, cleans metadata, uses Google Books enrichment in the main Colab pipeline, builds text features, experiments with clustering and emotion labels, persists TF-IDF/ChromaDB artifacts, and demonstrates recommendation through Gradio.

### 2.1 Legacy stages

| Stage | Legacy behavior | Engineering selection |
|---|---|---|
| Load | Reads 12-column CSV | Validate required columns and unique ISBN-13 values |
| Clean | HTML/text normalization, API fill, row removal | Offline cleaning only; no network-required build |
| Missing metadata | Fills authors/categories, with intermediate/manual artifacts | Fill authors/categories only when revision data is available; preserve explicit unknown values |
| Features | TF-IDF, n-grams, stop words | Sparse TF-IDF with English stop words, 1-2 grams, document-frequency limits |
| Dimension reduction | Truncated SVD/LSA in many experiments | Kept as an experiment; retrieval baseline remains sparse TF-IDF for fidelity and speed |
| Clustering | K-Means, HDBSCAN, DBSCAN, GMM, agglomerative | Documented but not part of core retrieval because it was exploratory and label quality was not validated |
| Emotions/polarity | Legacy decision scores or heuristic dominant emotion | Use NLTK VADER lexicon features with Spherical K-Means K=2 for binary description polarity pseudo-labels; do not claim reader emotion or supervised accuracy |
| Vector index | Dense `.npy`/TF-IDF and ChromaDB | Sparse `.npz` plus cosine similarity; simple, exact, reproducible, and much smaller |
| Ranking | Cosine similarity, optional filters, ratings | Cosine over title/subtitle/author/category/description, with optional category and exclusion filters |
| UI | Gradio/Colab with public sharing | Local-first Gradio with safe HTML escaping and no public share default |

### 2.2 Legacy insights

- Raw catalog: 6,810 rows and 12 columns.
- Raw metadata has no duplicate ISBN-13 values.
- Missing values include subtitle 4,429, authors 72, categories 99, thumbnail 329, description 262, and rating/page fields.
- `books_cleaned_v2.csv` contains 6,377 rows, while cluster/emotion derivatives add fields without changing its ISBN order.
- `category_emotional_book_recommender.csv` is a separate 5,197-row view, not a proven complete successor.
- TF-IDF and Chroma artifacts lack a reproducible source build and may not match every CSV snapshot.
- No dependency lock, test suite, CI, or stable CLI existed.
- The checked-in canonical notebook contains a final `BEST_K = 4` cell, while the revised project independently fits K-Means `K=8` and applies the user-approved mapping into four UI groups. Saved K=4 assignments are retained only as reference evidence.

An initial revised build produced 6,548 catalog rows from the raw 6,810-row source by removing duplicate or unusable records and records without title/description. It should be considered the new baseline, not a claim that it exactly reproduces any individual legacy CSV snapshot.

## 3. Target architecture

```text
revised/
  pyproject.toml
  src/book_recommender/
    config.py
    data.py
    clustering.py
    features.py
    pipeline.py
    retrieval.py
    vector_db.py
    cli.py
    app.py
  data/processed/
  artifacts/
  tests/
  report.md
  README.md
```

The pipeline is:

```text
raw CSV
  -> schema and duplicate handling
  -> text normalization
  -> required-field removal
  -> description TF-IDF / LSA / K-Means K=8
  -> approved K=8-to-four-group mapping
  -> NLTK VADER lexicon scores + sentiment-augmented spherical K-Means K=2
  -> processed catalog (K=8 groups, sentiment scores/labels, legacy K=4 references)
  -> TF-IDF sparse matrix
  -> cosine retrieval
  -> CLI/Gradio
```

## 4. Selection rationale

### 4.1 Sparse TF-IDF instead of ChromaDB

The catalog is small enough for an in-memory sparse matrix. TF-IDF is transparent,
deterministic, easy to test, and avoids a second storage schema. ChromaDB is now
available as an optional persistent backend for the same revised pipeline.

### 4.2 Sparse `.npz` instead of dense `.npy`

The legacy dense matrix is approximately 487 MiB. A sparse matrix stores only nonzero TF-IDF values and is a better fit for text search. It also keeps vectorizer and matrix versions tied to the processed catalog.

### 4.3 TF-IDF cosine retrieval

The legacy UI already performs cosine-style retrieval. Cosine similarity is normalized and is not biased toward long documents merely because they contain more terms. It is a strong zero-training baseline.

### 4.4 K-Means K=8 consolidated to four UI groups

The user's intended architecture is K-Means `K=8`, with the eight fine-grained
clusters consolidated into four interpretable UI groups. Before the approved
mapping is applied, each K=8 cluster is summarized from raw word appearance
counts in its member descriptions (English/custom stopwords removed).
The checked-in legacy
notebook snapshot currently shows `BEST_K = 4` and a four-label mapping; that
saved K=4 dataset cannot supply the actual K=8 assignments. We therefore ran a
fresh description-only TF-IDF → 100D LSA → normalized K-Means K=8 analysis.
The approved eight-to-four assignments are applied to the catalog, UI, CLI,
and ChromaDB metadata. Cluster terms, representative titles, and saved legacy
K=4 assignments are retained as supporting evidence; the older labels are not
treated as ground truth.

### 4.5 Lexicon-supported positive/negative polarity

The revised pipeline scores each book description with NLTK's VADER lexicon,
appends positive, negative, and compound scores to description TF-IDF
(English/custom stopwords, 1-2 grams, `min_df=2`, `max_df=0.85`,
`max_features=20,000`, sublinear TF) at feature weight 1.0. The lexicon vector
has a scale comparable to the unit-normalized text vector; the concatenated
vector is L2-normalized. Spherical K-Means uses K=2, seed 42, 10 restarts, and
up to 100 iterations. At each iteration it renormalizes centroids and assigns
documents to the centroid with greatest cosine similarity. Clusters are named
Negative/Positive by mean VADER compound score; the two cluster means must cross
the standard ±0.05 VADER neutral thresholds or the build fails rather than
assigning arbitrary polarity names.

The processed catalog stores `sentiment_cluster`, `sentiment_polarity`, VADER
positive/negative/neutral proportions, `sentiment_compound`, and the independent
VADER lexicon class using the ±0.05 neutral threshold.

This classifies polarity in the book description, not a reader's emotion or the
book's overall emotional experience. With no human-labeled holdout set, the
outputs are pseudo-labels; silhouette and lexicon agreement are diagnostics,
not accuracy/F1. NLTK itself is a Python dependency, and its VADER lexicon must
be downloaded once during setup.

The binary Spherical K-Means assignment intentionally includes lexicon-neutral
descriptions: the K=2 model assigns every row to one of the two groups. The
separate `sentiment_lexicon_polarity` field preserves VADER's Positive, Negative,
or Neutral result so this forced binary assignment is visible rather than hidden.
The UI shows both fields.

For example, the UI smoke test returned *The Drawing of the Three* as a
Spherical Negative result with VADER compound `-0.026` and VADER-only class
`Neutral`. This demonstrates why the two outputs are stored/displayed separately.

### 4.6 Offline build

The legacy Google Books calls are optional and nondeterministic. The revised build never calls the network, uses the repository data as the source of truth, and produces repeatable outputs from a seed-independent sparse method.

### 4.7 Local-first UI

The legacy UI launches with public sharing in notebook code. The revised app uses `127.0.0.1` by default and requires an explicit host/port decision for deployment.

## 5. Data contract

Required raw source columns:

- `isbn13`
- `title`
- `subtitle`
- `authors`
- `categories`
- `description`

Copied metadata can include `thumbnail`, `published_year`, `average_rating`,
`num_pages`, and `ratings_count`. Legacy K=4 assignments are optional inputs
from the separate saved cluster CSV.

Generated processed fields:

- `row_id`
- `title`
- `authors`
- `categories`
- `description`
- `search_text`
- `cluster`, `predicted_category` (revised K=8 cluster and approved four-group assignment)
- `legacy_k4_cluster`, `legacy_k4_category` (optional reference-only saved labels)
- `sentiment_cluster`, `sentiment_polarity` (spherical K=2 cluster and oriented binary pseudo-label)
- `sentiment_positive`, `sentiment_negative`, `sentiment_neutral`, `sentiment_compound` (VADER lexicon scores)
- `sentiment_lexicon_polarity` (VADER-only Positive/Negative/Neutral class)

Validation rules:

- ISBN-13 must exist.
- Duplicate ISBN-13 rows are removed.
- Title and description must be nonempty.
- Authors and categories receive explicit `Unknown`/`unknown` fallback values.
- HTML and repeated whitespace are removed.
- Each matrix row must correspond to one processed catalog row.

## 6. Quality gates

Automated tests cover:

- HTML and whitespace cleaning
- Rebuilding the catalog and sparse TF-IDF matrix
- Retrieval ranking with a known reference query
- Lexicon polarity filtering and spherical clustering orientation
- Empty-query validation

Additional production gates should include:

- Duplicate and null checks
- Matrix finite-value checks
- Vector/matrix row alignment
- Precision@K/Recall@K/NDCG with manually labeled queries
- p50/p95 latency under a representative query workload

## 7. How to run

```powershell
cd revised
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
py -m pip install -e .
py -c "import nltk; nltk.download('vader_lexicon')"
book-recommender build
book-recommender search "detective solving crimes in London" --k 10
book-recommender search "detective solving crimes" --k 10 --cluster-category "Mystery, Thriller & Young Adult"
```

Optional UI:

```powershell
py -m pip install -e ".[app]"
py -c "import nltk; nltk.download('vader_lexicon')"
py src\book_recommender\app.py
```

Alternatively, start the same local UI through the CLI:

```powershell
book-recommender serve --host 127.0.0.1 --port 7860
```

## 8. Complete evaluation and visual reporting

No user relevance judgments, click logs, or held-out recommendation labels exist in
the repository. The revised evaluation therefore uses two separate levels:

1. **Data quality:** row/column counts, missing values, duplicate ISBN-13 values,
   empty titles, and empty descriptions.
2. **Proxy retrieval quality:** for sampled title queries, a result is treated as
   relevant when its category begins with the sampled query category. This is a
   measurable offline proxy, not a claim about real user satisfaction.

Run:

```powershell
cd revised
book-recommender evaluate --sample-size 600
py reports\visualize.py
```

Outputs:

- `reports/evaluation.json`
- `reports/catalog_row_flow.png`
- `reports/raw_missing_values.png`
- `reports/retrieval_metrics.png`
- `reports/clustering_metrics.png`
- `reports/cluster_category_counts.png`
- `reports/sentiment_polarity_counts.png`
- `reports/sentiment_compound_by_polarity.png`

The clustering report compares K-Means `k=3,4,5,6,8` in description-only,
100-dimensional LSA space using cosine silhouette, Davies-Bouldin,
Calinski-Harabasz and inertia. It also shows the approved groupings for all eight
K=8 clusters using keywords and representative titles. Existing K=4 assignments
are reference pseudo-labels, not ground truth.

## 9. Executed evaluation results

The complete offline evaluation has been run on the revised catalog.

### Data quality

- Raw data: 6,810 rows and 12 columns.
- Revised catalog: 6,548 rows.
- Rows removed: 262, because title or description was unusable.
- Duplicate ISBN-13: zero in raw and revised data.
- Revised empty titles: zero.
- Revised empty descriptions: zero.

### Retrieval proxy

The evaluation sampled 571 valid title-category pairs. Relevance was defined as
the beginning of the category field matching the sampled query.

| Metric | Result |
|---|---:|
| Precision@5 | 0.2914 |
| Precision@10 | 0.2587 |
| Recall@10 | 0.0091 |
| NDCG@10 | 0.2733 |

This is lower than a user-grounded result and is not a production quality
guarantee. It is useful for detecting implementation regressions and comparing
future retrieval models.

### Lexicon-supported polarity diagnostics

The processed catalog contains 6,548 polarity rows. Spherical K-Means assigns
every row to a binary cluster; VADER's lexicon-only class separately marks
neutral descriptions instead of silently treating them as positive or negative.

| Output | Count |
|---|---:|
| Spherical cluster labeled Positive | 4,145 |
| Spherical cluster labeled Negative | 2,403 |
| VADER-only Positive | 3,479 |
| VADER-only Negative | 2,254 |
| VADER-only Neutral | 815 |

The diagnostic run sampled 3,000 rows for cosine silhouette evaluation:

| Diagnostic | Result |
|---|---:|
| Cosine silhouette on combined TF-IDF + lexicon features | 0.3263 |
| Mean compound gap (Positive minus Negative cluster) | 1.1258 |
| VADER agreement among non-neutral descriptions | 1.0000 |
| Non-neutral VADER coverage | 0.8755 |

These are not supervised quality metrics. The lexicon scores are part of the
clustering features and are also used to orient the two clusters, so the 100%
agreement is expected by construction and is not independent validation. The
silhouette measures separation in the combined feature space, not whether the
labels match a reader's emotional reaction. The 815 VADER-neutral descriptions
are still forced into one binary cluster; users can see their VADER-only label
and compound score in the app.

Book descriptions often use negative words to describe conflicts, crimes, or
historical events, and positive words in promotional copy. VADER is not tuned
for literary narrative or reader experience. The classification should therefore
be treated as a rough description-level polarity feature pending independent
human annotation.

![Spherical sentiment pseudo-label counts](reports/sentiment_polarity_counts.png)

![VADER compound by cluster polarity](reports/sentiment_compound_by_polarity.png)

### Clustering

Description-only TF-IDF followed by normalized 100-dimensional LSA retained
9.36% of the TF-IDF variance in the revised 6,548-row build.

| K | Silhouette cosine | Davies-Bouldin | Calinski-Harabasz | Inertia |
|---:|---:|---:|---:|---:|
| 3 | 0.0404 | 5.9772 | 49.3230 | 5888.3048 |
| 4 | 0.0356 | 5.8923 | 45.4240 | 5817.7914 |
| 5 | 0.0394 | 5.7930 | 43.6456 | 5748.4751 |
| 6 | 0.0449 | 5.3358 | 41.7911 | 5682.2680 |
| 8 | 0.0499 | 4.7882 | 39.3617 | 5569.0208 |

No strong natural separation was observed; silhouette values remain low. K=8
scores better on silhouette among the tested candidate Ks, while K=5 has the
lowest Davies-Bouldin value. The approved K=8-to-four-group mapping is based on
cluster terms and representative titles, not on a claim that the unsupervised
clusters are ground-truth genres. The current checked-in legacy K=4 mapping
covers 6,377 books; 171 of the revised 6,548 books have no matching saved K=4
assignment. The app now filters on the freshly generated K=8-derived groups.

### Approved K=8-to-four-group mapping

| K=8 cluster IDs | Applied group | Combined books |
|---|---|---:|
| 1, 6 | Non-Fiction & Academic / Guides | 1804 |
| 0, 3 | Romance, Drama & Life Fiction | 3154 |
| 4, 7 | Classics, Short Stories & Historical | 762 |
| 2, 5 | Mystery, Thriller & Young Adult | 828 |

Cluster 0 is broad and has a low-confidence assignment; its high-frequency terms
are generic story/young/family terms and representative titles are mixed. Its
placement was approved, but low confidence and weak cluster separation should
be considered when interpreting the UI filter.

![K=8 approved four-group counts](reports/k8_proposed_four_groups.png)

![K=8 vs saved K=4 reference labels](reports/k8_to_legacy_groups.png)

## 10. Generated visuals

![Catalog row flow](reports/catalog_row_flow.png)

![Raw missing values](reports/raw_missing_values.png)

![Retrieval metrics](reports/retrieval_metrics.png)

![Clustering metrics](reports/clustering_metrics.png)

![Approved K=8-derived group counts](reports/cluster_category_counts.png)
