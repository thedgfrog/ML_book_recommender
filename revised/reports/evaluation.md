# Evaluation Report

## Executive conclusion

The revised implementation is reproducible and has passed its focused unit tests.
Its main baseline retrieval model has no ground-truth recommendation labels, so the
reported retrieval metrics are category-overlap proxies.

## Data quality

| Metric | Result |
|---|---:|
| Raw rows | 6810 |
| Processed rows | 6548 |
| Removed rows | 262 |
| Raw duplicate ISBN-13 | 0 |
| Processed duplicate ISBN-13 | 0 |
| Processed empty descriptions | 0 |

## K-Means K=8 and approved four-group mapping

The user-requested target is K-Means `K=8`, consolidated into four UI groups.
The revised build now fits K=8 over the cleaned description corpus using
description-only TF-IDF and normalized 100-dimensional LSA, and persists the
cluster IDs and approved four-group labels in the processed catalog.

The four group names were approved by the user based on K=8 top terms and
representative books. They are applied in the catalog, CLI, UI, and ChromaDB
metadata. They remain unsupervised group labels, not verified genre ground truth.

| K=8 cluster | Approved group | Evidence |
|---:|---|---|
| 0 | Romance, Drama & Life Fiction | Young, story, novel, love, family; broad cluster, low confidence |
| 1 | Non-Fiction & Academic / Guides | Guide, information, recipes, advice, practical |
| 2 | Mystery, Thriller & Young Adult | Murder, killer, detective, mystery, police |
| 3 | Romance, Drama & Life Fiction | Life, family, love, career, personal |
| 4 | Classics, Short Stories & Historical | War, World War, civil war, history |
| 5 | Mystery, Thriller & Young Adult | Year-old, school, girl, sister, young characters |
| 6 | Non-Fiction & Academic / Guides | History, philosophy, political, introduction, social |
| 7 | Classics, Short Stories & Historical | Short stories, essays, tales, poems, literary collections |

Applied consolidation and total rows:

| Cluster IDs | Approved group | Books |
|---|---|---:|
| 1, 6 | Non-Fiction & Academic / Guides | 1804 |
| 0, 3 | Romance, Drama & Life Fiction | 3154 |
| 4, 7 | Classics, Short Stories & Historical | 762 |
| 2, 5 | Mystery, Thriller & Young Adult | 828 |

K=8 internal metrics: cosine silhouette 0.0499, Davies-Bouldin 4.7882,
Calinski-Harabasz 39.3617, inertia 5569.0208. LSA explains 9.36% variance.
All eight cluster details, keywords, representative books, legacy overlap, and
mapping rationales are saved in `k8_mapping_proposal.json`.

The app's dropdown now reflects the approved K=8 mapping. The old K=4 labels
remain in separate catalog fields for reference only. The existing labels cover
6,377 books; 171 of the 6,548 revised rows have no saved legacy cluster.
K=4 overlap is only reference evidence: the notebook's expected cluster sizes
do not match the saved cluster CSV sizes, suggesting cluster IDs/labels may
have drifted between runs.

![K=8 approved group sizes](k8_proposed_four_groups.png)

![K=8 vs old K=4 assignments](k8_to_legacy_groups.png)

## Retrieval evaluation

The run requested 600 sampled title queries; 571 had at least one other
same-category book and were evaluated. The remaining 29 were skipped because
the category-overlap proxy supplied no relevant result. Per-query metric rows
and the ranked top-10 results with relevance flags are exported separately,
so each aggregate can be audited. Bootstrap 95% confidence intervals describe
variation across this sampled proxy-query set only; they are not human relevance
validation.

| Metric | Result |
|---|---:|
| Metric | Sparse TF-IDF exact |
|---|---:|
| Precision@5 | 0.2914 |
| Precision@10 | 0.2587 |
| Recall@10 | 0.0091 |
| NDCG@10 | 0.2733 |

Supporting CSVs:

- `retrieval_query_metrics.csv`
- `retrieval_top10_results.csv`

## Existing ChromaDB retrieval quality

The existing `books` collection was evaluated without rebuilding it, using the
same 571 eligible queries and category-prefix relevance proxy as the sparse
baseline. It contains all 6,548 catalog IDs, uses 256-dimensional cosine
embeddings, and the deterministic SVD reconstruction matched 20 sampled stored
vectors within `2.98e-8` maximum absolute difference. The SVD representation
explains 19.55% of the TF-IDF variance.

| Metric | Sparse TF-IDF exact | Exact dense SVD (256D) | Chroma HNSW |
|---|---:|---:|---:|
| Precision@5 | 0.2914 | 0.3271 | 0.3292 |
| Precision@10 | 0.2587 | 0.3144 | 0.3280 |
| Recall@10 | 0.0091 | 0.0151 | 0.0152 |
| NDCG@10 | 0.2733 | 0.3257 | 0.3334 |

Paired bootstrap 95% confidence intervals for the difference between Chroma
HNSW and the sparse baseline were positive for all four metrics:

| Difference (Chroma HNSW - sparse) | Mean difference | Paired bootstrap 95% CI |
|---|---:|---:|
| Precision@5 | 0.0378 | [0.0179, 0.0592] |
| Precision@10 | 0.0694 | [0.0515, 0.0874] |
| Recall@10 | 0.0060 | [0.0034, 0.0095] |
| NDCG@10 | 0.0602 | [0.0424, 0.0778] |

The exact dense control helps separate the SVD representation from the HNSW
index. Relative to exact dense SVD, HNSW's paired differences were +0.0021
(95% CI [0.0004, 0.0039]) for Precision@5, +0.0137 ([0.0093, 0.0182]) for
Precision@10, +0.00004 ([-0.00015, 0.00018]) for Recall@10, and +0.0077
([0.0052, 0.0103]) for NDCG@10. Its top-10 neighbor recall against exact dense
cosine was 0.9270.

These are paired intervals over this sampled query set, not human relevance
judgments. The benchmark defines relevance by shared category prefix, so the
small HNSW-vs-exact metric differences only describe this proxy; they do not
establish better recommendations or user satisfaction. The app now uses this
validated Chroma collection for cosine recommendations. The deterministic SVD
query encoder is saved as `artifacts/chroma_svd.joblib`; if missing, the app
reconstructs and saves it on first startup. It verifies collection IDs,
dimensions, cosine space, and sampled stored vectors. The command-line `search`
command continues to use sparse TF-IDF.

Additional audit files:

- `chroma_query_metrics.csv`
- `chroma_top10_results.csv`
- `appendix/chroma_retrieval_comparison.csv`
- `appendix/chroma_paired_differences.csv`
- `appendix/chroma_index_quality.csv`

## Clustering evaluation

The 100-dimensional LSA representation explained 9.36% of TF-IDF variance in
this description-only run. K=8 had silhouette cosine 0.0499, Davies-Bouldin
4.7882, and Calinski-Harabasz 39.36. The low silhouette indicates weak natural
separation, so the four groups should be treated as useful search filters, not
verified genres or a high-confidence classification model.
Metrics were calculated on a deterministic sample of 3,000 rows (seed 42);
K-Means was fit on the full vector matrix using `n_init=10` and `max_iter=300`.
The tested K values were 3, 4, 5, 6, and 8; the elbow curve did not establish
a uniquely optimal K.

## Lexicon-supported positive/negative polarity

The revised build uses NLTK's VADER lexicon, not scikit-learn as a lexicon
source. VADER positive, negative, and compound scores are appended to
description TF-IDF (English/custom stopwords, 1-2 grams, `min_df=2`,
`max_df=0.85`, 20,000 features, sublinear TF) at feature weight 1.0. The
concatenated vectors are L2-normalized and clustered with spherical K-Means K=2
(seed 42, 10 restarts, 100-iteration cap). Centroids are renormalized each
iteration and documents are assigned by cosine similarity. The cluster with
the higher mean compound score is named Positive and the lower Negative; the
two means must cross VADER's ±0.05 thresholds or the build fails instead of
assigning arbitrary polarity names.

The processed `catalog.csv` now contains the spherical cluster ID and binary
polarity pseudo-label, all VADER scores, and a separate VADER-only
Positive/Negative/Neutral class using the ±0.05 neutral threshold. The UI shows
the binary pseudo-label and the VADER-only class, and filters recommendations
by the binary polarity.

| Persisted polarity | Books |
|---|---:|
| Spherical K=2 group: Positive | 4145 |
| Spherical K=2 group: Negative | 2403 |
| VADER-only: Positive | 3479 |
| VADER-only: Negative | 2254 |
| VADER-only: Neutral | 815 |

| Diagnostic | Result |
|---|---:|
| Cosine silhouette on combined TF-IDF + lexicon features (3,000-row sample) | 0.3263 |
| Mean compound gap, Positive minus Negative cluster | 1.1258 |
| VADER agreement among non-neutral descriptions | 1.0000 |
| Non-neutral VADER coverage | 0.8755 |

No human sentiment labels are available, so accuracy, precision, recall, and
F1 are not reported. The 100% non-neutral agreement is not independent
validation: VADER features are included in clustering and VADER scores orient
the cluster names. Silhouette measures separation in the combined feature
space, not agreement with human perception. All 815 lexicon-neutral records
are still forced into one binary cluster; their neutral VADER label remains
available in the catalog and UI.

The UI smoke test also surfaced a concrete ambiguity: *The Drawing of the
Three* was assigned to the Negative cluster while its VADER compound was
`-0.026` (VADER-only class Neutral). This is why the catalog and result card
preserve both the cluster polarity and lexicon-only class.

This is description-level word polarity, not an emotion detector or a measure
of how readers feel about a book. VADER is not tuned for literary summaries;
negative words may describe plot conflict, crime, or history, while positive
words may come from promotional copy. Human-labeled review data is required
before claiming sentiment-classification accuracy.

Install the package and NLTK lexicon once with:

```powershell
py -m pip install -e .
py -c "import nltk; nltk.download('vader_lexicon')"
```

![Spherical K=2 polarity pseudo-label counts](sentiment_polarity_counts.png)

![VADER compound by cluster polarity](sentiment_compound_by_polarity.png)

## ChromaDB vector storage

The revised build can persist a 256-dimensional LSA representation and the
applied K=8 cluster/group metadata to a local ChromaDB collection:

```powershell
py -m pip install -e ".[vector-db]"
book-recommender build --with-chroma
```

The updated build persisted 6,548 vectors with the applied K=8 group and
sentiment metadata to:
`revised/artifacts/chroma/chroma.sqlite3`

Collection: `books`; embedding dimensions: 256

The app's `.[app]` extra installs ChromaDB. Start the app only after the
collection exists; if it is missing, create it with the build command above.

To evaluate the already-saved collection without rebuilding it:

```powershell
book-recommender evaluate --sample-size 600 --with-chroma
```

## Visuals

![Catalog row flow](catalog_row_flow.png)

![Missing values](raw_missing_values.png)

![Retrieval metrics](retrieval_metrics.png)

![Clustering metrics](clustering_metrics.png)

![Legacy K-Means category counts](cluster_category_counts.png)
