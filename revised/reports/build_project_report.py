import json
from pathlib import Path

import nbformat as nbf


REPORTS_DIR = Path(__file__).resolve().parent
REVISED_DIR = REPORTS_DIR.parent
NOTEBOOK_PATH = REPORTS_DIR / "Book_Recommender_Project_Report.ipynb"
PROJECT_ROOT = REVISED_DIR.parent


def markdown(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.10",
    },
}

cells = []
cells.append(code(
    "from pathlib import Path\n"
    "import sys\n"
    "import json\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "import seaborn as sns\n"
    "from IPython.display import display\n"
    "\n"
    "plt.style.use('ggplot')\n"
    "sns.set_theme(style='whitegrid')\n"
    "%matplotlib inline\n"
    "\n"
    "ROOT_CANDIDATES = (Path.cwd(), *Path.cwd().parents)\n"
    "PROJECT_ROOT = next((path for path in ROOT_CANDIDATES\n"
    "    if (path / 'data' / 'raw' / 'books.csv').is_file()\n"
    "    and (path / 'revised' / 'reports' / 'evaluation.json').is_file()), None)\n"
    "if PROJECT_ROOT is None:\n"
    "    REVISED_DIR = next((path for path in ROOT_CANDIDATES\n"
    "        if path.name.lower() == 'revised'\n"
    "        and (path / 'reports' / 'evaluation.json').is_file()), None)\n"
    "    if REVISED_DIR is None:\n"
    "        raise FileNotFoundError('Open this notebook from the project or revised folder.')\n"
    "    PROJECT_ROOT = REVISED_DIR.parent\n"
    "else:\n"
    "    REVISED_DIR = PROJECT_ROOT / 'revised'\n"
    "REPORTS_DIR = REVISED_DIR / 'reports'\n"
    "sys.path.insert(0, str(REVISED_DIR / 'src'))\n"
))

cells.append(markdown("# Revised Book Recommender Project Report"))

cells.append(markdown("## Dataset Overview"))
cells.append(markdown(
    "The source dataset is `data/raw/books.csv` with 6,810 catalog records and "
    "12 metadata columns.\n\n"
    "- `isbn13`, `isbn10`: book identifiers\n"
    "- `title`, `subtitle`, `authors`, `categories`: descriptive metadata\n"
    "- `thumbnail`, `description`: content and image fields\n"
    "- `published_year`, `average_rating`, `num_pages`, `ratings_count`: numerical metadata"
))
cells.append(code(
    "raw_df = pd.read_csv(PROJECT_ROOT / 'data' / 'raw' / 'books.csv')\n"
    "processed_df = pd.read_csv(REVISED_DIR / 'data' / 'processed' / 'catalog.csv')\n"
    "print('Raw shape:', raw_df.shape)\n"
    "print('Processed shape:', processed_df.shape)\n"
    "raw_df.head()"
))
cells.append(code(
    "raw_df.info()\n"
    "print('\\nNumeric summary')\n"
    "raw_df.describe().T"
))

cells.append(markdown("## Data Integration"))
cells.append(markdown(
    "It trains K-Means K=8 from cleaned book descriptions, then applies the "
    "user-approved mapping to four UI groups. Saved legacy K=4 assignments are "
    "retained only for comparison. Legacy emotion outputs are not treated as "
    "ground truth; the revised sentiment feature uses NLTK VADER lexicon scores "
    "and spherical K-Means K=2."
))

cells.append(markdown("## Data Cleaning"))
cells.append(markdown(
    "Cleaning rules:\n\n"
    "- Remove duplicate ISBN-13 values.\n"
    "- Remove HTML tags and repeated whitespace.\n"
    "- Fill missing authors/categories with explicit `Unknown`/`unknown` values.\n"
    "- Remove records without a usable title or description.\n"
    "- Preserve the raw dataset unchanged."
))
cells.append(code(
    "missing_raw = raw_df.isna().sum().sort_values(ascending=False)\n"
    "missing_table = pd.DataFrame({\n"
    "    'Missing count': raw_df.isna().sum(),\n"
    "    'Missing percent': (raw_df.isna().mean() * 100).round(2),\n"
    "}).sort_values('Missing count', ascending=False)\n"
    "\n"
    "from book_recommender.data import clean_text\n"
    "deduplicated = raw_df.drop_duplicates(subset=['isbn13'])\n"
    "valid_isbn = deduplicated.loc[deduplicated['isbn13'].notna()]\n"
    "cleaned_titles = raw_df['title'].map(clean_text)\n"
    "valid_title = valid_isbn.loc[cleaned_titles.loc[valid_isbn.index].ne('')]\n"
    "cleaned_descriptions = raw_df['description'].map(clean_text)\n"
    "valid_description = valid_title.loc[\n"
    "    cleaned_descriptions.loc[valid_title.index].ne('')\n"
    "]\n"
    "cleaning_funnel = pd.DataFrame([\n"
    "    {'Step': 'Raw source rows', 'Rows remaining': len(raw_df), 'Removed at step': 0},\n"
    "    {'Step': 'After duplicate ISBN-13 removal', 'Rows remaining': len(deduplicated),\n"
    "     'Removed at step': len(raw_df) - len(deduplicated)},\n"
    "    {'Step': 'After missing ISBN-13 removal', 'Rows remaining': len(valid_isbn),\n"
    "     'Removed at step': len(deduplicated) - len(valid_isbn)},\n"
    "    {'Step': 'After blank/invalid title removal', 'Rows remaining': len(valid_title),\n"
    "     'Removed at step': len(valid_isbn) - len(valid_title)},\n"
    "    {'Step': 'After blank/invalid description removal', 'Rows remaining': len(valid_description),\n"
    "     'Removed at step': len(valid_title) - len(valid_description)},\n"
    "    {'Step': 'Processed catalog', 'Rows remaining': len(processed_df),\n"
    "     'Removed at step': 0},\n"
    "])\n"
    "if len(valid_description) != len(processed_df):\n"
    "    raise ValueError('Cleaning funnel does not reconcile with the processed catalog.')\n"
    "display(missing_table)\n"
    "cleaning_funnel"
))
cells.append(code(
    "fig, ax = plt.subplots(figsize=(11, 6))\n"
    "missing_raw.head(12).plot(kind='bar', ax=ax, color='#4C78A8')\n"
    "ax.set_title('Missing Values in Raw Catalog')\n"
    "ax.set_ylabel('Missing value count')\n"
    "plt.xticks(rotation=45, ha='right')\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

cells.append(markdown("## Exploratory Data Analysis"))
cells.append(markdown("### Numeric metadata"))
cells.append(code(
    "numeric_cols = ['published_year', 'average_rating', 'num_pages', 'ratings_count']\n"
    "available = [col for col in numeric_cols if col in raw_df.columns]\n"
    "numeric_summary = raw_df[available].describe().T\n"
    "numeric_summary"
))
cells.append(code(
    "fig, axes = plt.subplots(2, 2, figsize=(12, 8))\n"
    "plot_cols = ['published_year', 'average_rating', 'num_pages', 'ratings_count']\n"
    "for ax, col in zip(axes.ravel(), plot_cols):\n"
    "    if col not in raw_df:\n"
    "        ax.set_visible(False)\n"
    "        continue\n"
    "    sns.histplot(raw_df[col].dropna(), kde=True, ax=ax, color='#59A14F')\n"
    "    ax.set_title(col)\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

cells.append(markdown("### Category distribution"))
cells.append(code(
    "category_counts = raw_df['categories'].fillna('unknown').value_counts().head(15)\n"
    "category_counts"
))
cells.append(code(
    "fig, ax = plt.subplots(figsize=(11, 7))\n"
    "category_counts.sort_values().plot(kind='barh', ax=ax, color='#F28E2B')\n"
    "ax.set_title('Top 15 Raw Categories')\n"
    "ax.set_xlabel('Number of books')\n"
    "plt.tight_layout()\n"
    "plt.show()"
))
cells.append(markdown(
    "### K=8-derived four-group assignments\n\n"
    "The revised build fits K-Means K=8 from descriptions and maps each cluster "
    "to the user-approved four-group taxonomy. Saved legacy K=4 labels are "
    "retained separately as reference evidence only."
))
cells.append(code(
    "cluster_counts = processed_df['predicted_category'].value_counts()\n"
    "print('K=8-derived labeled rows:', int(cluster_counts.drop(index='Unassigned', errors='ignore').sum()))\n"
    "print('Unassigned rows:', int(cluster_counts.get('Unassigned', 0)))\n"
    "cluster_counts"
))
cells.append(code(
    "taxonomy = cluster_counts.drop(index='Unassigned', errors='ignore').sort_values()\n"
    "fig, ax = plt.subplots(figsize=(11, 6))\n"
    "taxonomy.plot(kind='barh', ax=ax, color='#4C78A8')\n"
    "ax.set_title('Approved K=8 Clusters Mapped to Four Groups')\n"
    "ax.set_xlabel('Books')\n"
    "plt.tight_layout()\n"
    "plt.show()"
))


cells.append(markdown("## Feature Engineering"))
cells.append(markdown(
    "The retrieval baseline combines title, subtitle, authors, categories, and "
    "description into one search text. TF-IDF uses English stop words, 1–2 grams, "
    "document-frequency limits, sublinear term frequency, and a maximum of 20,000 features.\n\n"
    "The sparse matrix is retained as the exact retrieval baseline and as input "
    "to the SVD query encoder. The app searches the persisted 256-dimensional "
    "ChromaDB vectors with cosine distance and the approved cluster/group metadata."
))
cells.append(code(
    "feature_summary = pd.DataFrame([\n"
    "    {'Component': 'Text combination', 'Selection': 'title + subtitle + authors + categories + description'},\n"
    "    {'Component': 'Vectorizer', 'Selection': 'TF-IDF, 1-2 grams, English stop words'},\n"
    "    {'Component': 'Document limits', 'Selection': 'min_df=2, max_df=0.85'},\n"
    "    {'Component': 'Feature limit', 'Selection': '20,000'},\n"
    "    {'Component': 'Similarity', 'Selection': 'Cosine similarity'},\n"
    "    {'Component': 'Sentiment lexicon', 'Selection': 'NLTK VADER positive/negative/compound scores'},\n"
    "    {'Component': 'Sentiment features', 'Selection': 'Append lexicon scores to TF-IDF at weight 1.0; L2-normalize'},\n"
    "    {'Component': 'Polarity clustering', 'Selection': 'Spherical K-Means, K=2; orient clusters by mean VADER compound'},\n"
    "])\n"
    "feature_summary"
))

cells.append(markdown("## Experiment"))
cells.append(markdown(
    "### 1. Retrieval experiment\n\n"
    "The baseline retrieval model is cosine similarity over sparse TF-IDF vectors. "
    "For proxy evaluation, a sampled book is used as the query title and books "
    "with matching category prefixes are treated as relevant. These are "
    "category-overlap proxies, not human relevance judgments. The confidence "
    "intervals below are bootstrap intervals across the evaluated queries."
))
cells.append(code(
    "with open(REPORTS_DIR / 'evaluation.json', 'r', encoding='utf-8') as f:\n"
    "    evaluation = json.load(f)\n"
    "\n"
    "retrieval = evaluation['retrieval']\n"
    "metric_labels = {\n"
    "    'precision@5': 'Precision@5',\n"
    "    'precision@10': 'Precision@10',\n"
    "    'recall@10': 'Recall@10',\n"
    "    'ndcg@10': 'NDCG@10',\n"
    "}\n"
    "retrieval_table = pd.DataFrame([\n"
    "    {\n"
    "        'Metric': label,\n"
    "        'Mean': retrieval[key],\n"
    "        'Std dev across queries': retrieval['metric_uncertainty'][key]['std'],\n"
    "        'Bootstrap 95% CI': tuple(retrieval['metric_uncertainty'][key]['bootstrap_95_ci']),\n"
    "    }\n"
    "    for key, label in metric_labels.items()\n"
    "])\n"
    "print('Requested queries:', retrieval['requested_sample_size'])\n"
    "print('Evaluated queries:', retrieval['sample_size'])\n"
    "print('Skipped: no other same-category book:', retrieval['skipped_no_relevant'])\n"
    "print('Sampling seed:', retrieval['seed'])\n"
    "print(retrieval['definition'])\n"
    "retrieval_table"
))
cells.append(code(
    "query_metrics = pd.read_csv(REPORTS_DIR / 'retrieval_query_metrics.csv')\n"
    "query_results = pd.read_csv(REPORTS_DIR / 'retrieval_top10_results.csv')\n"
    "print('Per-query metric rows:', len(query_metrics))\n"
    "print('Ranked result rows:', len(query_results))\n"
    "display(query_metrics.head(10))\n"
    "query_results.head(20)"
))
cells.append(code(
    "fig, ax = plt.subplots(figsize=(9, 5))\n"
    "mean_values = retrieval_table['Mean'].to_numpy()\n"
    "ci_bounds = np.asarray([\n"
    "    retrieval['metric_uncertainty'][key]['bootstrap_95_ci']\n"
    "    for key in metric_labels\n"
    "])\n"
    "error_bars = np.vstack((mean_values - ci_bounds[:, 0], ci_bounds[:, 1] - mean_values))\n"
    "bars = ax.bar(retrieval_table['Metric'], retrieval_table['Mean'],\n"
    "              yerr=error_bars, capsize=4,\n"
    "              color=['#4C78A8', '#59A14F', '#F28E2B', '#E15759'])\n"
    "ax.set_ylim(0, max(1.0, retrieval_table['Mean'].max() * 1.15))\n"
    "ax.set_title('Retrieval Metrics - Category-Overlap Proxy')\n"
    "for bar, value in zip(bars, retrieval_table['Mean']):\n"
    "    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{value:.3f}',\n"
    "            ha='center', va='bottom')\n"
    "plt.tight_layout()\n"
    "plt.show()"
))
cells.append(markdown(
    "### 1.1 ChromaDB retrieval quality\n\n"
    "ChromaDB is compared using the same query books and category-overlap "
    "relevance proxy as the sparse TF-IDF baseline. Its stored vectors are "
    "256-dimensional normalized SVD projections of the same TF-IDF features. "
    "The exact dense cosine result is a control for the dimensionality reduction; "
    "Chroma HNSW versus exact dense isolates the approximate-index effect. "
    "These remain proxy-quality metrics, not human relevance judgments. The "
    "app now queries this validated stored collection. Its deterministic SVD "
    "query encoder is saved as `artifacts/chroma_svd.joblib`; if missing, the "
    "app reconstructs and caches it on first startup."
))
cells.append(code(
    "if 'chroma_retrieval' in evaluation:\n"
    "    chroma = evaluation['chroma_retrieval']\n"
    "    comparison_rows = []\n"
    "    for key, label in metric_labels.items():\n"
    "        exact_key = f'exact_dense_{key}'\n"
    "        comparison_rows.append({\n"
    "            'Metric': label,\n"
    "            'Sparse TF-IDF exact': retrieval[key],\n"
    "            'Dense SVD exact (256D)': chroma['exact_dense_metrics'][exact_key],\n"
    "            'ChromaDB HNSW': chroma['metrics'][key],\n"
    "            'Sparse 95% CI': tuple(retrieval['metric_uncertainty'][key]['bootstrap_95_ci']),\n"
    "            'Dense exact 95% CI': tuple(chroma['exact_dense_metric_uncertainty'][exact_key]['bootstrap_95_ci']),\n"
    "            'Chroma 95% CI': tuple(chroma['metric_uncertainty'][key]['bootstrap_95_ci']),\n"
    "        })\n"
    "    chroma_comparison = pd.DataFrame(comparison_rows)\n"
    "    display(chroma_comparison)\n"
    "    paired_difference_rows = []\n"
    "    comparison_labels = {\n"
    "        'chroma_minus_sparse': 'Chroma HNSW minus sparse TF-IDF',\n"
    "        'chroma_minus_exact_dense': 'Chroma HNSW minus exact dense SVD',\n"
    "    }\n"
    "    for comparison, comparison_label in comparison_labels.items():\n"
    "        for key, label in metric_labels.items():\n"
    "            result = chroma['paired_differences'][comparison][key]\n"
    "            paired_difference_rows.append({\n"
    "                'Comparison': comparison_label,\n"
    "                'Metric': label,\n"
    "                'Mean paired difference': result['mean_difference'],\n"
    "                'Paired bootstrap 95% CI': tuple(result['bootstrap_95_ci']),\n"
    "            })\n"
    "    paired_difference_table = pd.DataFrame(paired_difference_rows)\n"
    "    display(paired_difference_table)\n"
    "    chroma_quality_table = pd.DataFrame([\n"
    "        {'Check': 'Stored Chroma rows', 'Value': chroma['collection_count']},\n"
    "        {'Check': 'Processed catalog rows', 'Value': chroma['catalog_rows']},\n"
    "        {'Check': 'All catalog IDs match', 'Value': chroma['catalog_ids_match']},\n"
    "        {'Check': 'Embedding dimensions', 'Value': chroma['embedding_dimensions']},\n"
    "        {'Check': 'Cosine space', 'Value': chroma['embedding_space']},\n"
    "        {'Check': 'Queries evaluated', 'Value': chroma['query_count']},\n"
    "        {'Check': 'SVD variance explained', 'Value': chroma['svd_explained_variance_ratio']},\n"
    "        {'Check': 'Max stored-vector reconstruction difference (20 rows)', 'Value': chroma['max_embedding_difference']},\n"
    "        {'Check': 'HNSW neighbor recall@10 vs exact dense', 'Value': chroma['metrics']['ann_recall@10']},\n"
    "    ])\n"
    "    display(chroma_quality_table)\n"
    "    chroma_metrics_by_query = pd.read_csv(REPORTS_DIR / 'chroma_query_metrics.csv')\n"
    "    chroma_results_by_query = pd.read_csv(REPORTS_DIR / 'chroma_top10_results.csv')\n"
    "    print('Per-query Chroma metrics and ranked results are exported as CSV.')\n"
    "    display(chroma_metrics_by_query.head(10))\n"
    "    display(chroma_results_by_query.head(20))\n"
    "else:\n"
    "    print('ChromaDB quality was not evaluated. Run evaluate with --with-chroma.')"
))
cells.append(code(
    "if 'chroma_retrieval' in evaluation:\n"
    "    plot_table = chroma_comparison.set_index('Metric')[\n"
    "        ['Sparse TF-IDF exact', 'Dense SVD exact (256D)', 'ChromaDB HNSW']\n"
    "    ]\n"
    "    plot_table.plot(kind='bar', figsize=(11, 6), color=['#4C78A8', '#F28E2B', '#59A14F'])\n"
    "    plt.ylim(0, 1)\n"
    "    plt.ylabel('Metric value')\n"
    "    plt.title('Sparse Retrieval vs Dense SVD vs ChromaDB HNSW')\n"
    "    plt.xticks(rotation=0)\n"
    "    plt.tight_layout()\n"
    "    plt.savefig(REPORTS_DIR / 'chroma_retrieval_quality.png', dpi=180, bbox_inches='tight')\n"
    "    plt.show()"
))

cells.append(markdown(
    "### 2. Clustering experiment\n\n"
    "The legacy notebook compared K-Means, HDBSCAN, DBSCAN, GMM, and agglomerative "
    "clustering. The requested target is K-Means `K=8`, followed by consolidating "
    "the eight clusters into the four user-approved groups. Evidence includes "
    "top description terms, representative books, and overlap with the legacy K=4 "
    "pseudo-labels."
))
cells.append(code(
    "clustering = evaluation['clustering']\n"
    "clustering_table = pd.DataFrame(clustering['models'])\n"
    "elbow_table = pd.DataFrame(clustering['elbow'])\n"
    "clustering_settings = clustering['settings']\n"
    "clustering_metrics_table = clustering_table.merge(elbow_table, on='k')\n"
    "clustering_settings_table = pd.DataFrame([\n"
    "    {'Parameter': 'Candidate K values', 'Value': clustering_settings['candidate_ks']},\n"
    "    {'Parameter': 'Metric evaluation sample size', 'Value': clustering_settings['metric_sample_size']},\n"
    "    {'Parameter': 'Metric sampling seed', 'Value': clustering_settings['metric_sample_seed']},\n"
    "    {'Parameter': 'LSA dimensions', 'Value': clustering_settings['lsa_components']},\n"
    "    {'Parameter': 'K-Means random state', 'Value': clustering_settings['kmeans_random_state']},\n"
    "    {'Parameter': 'K-Means n_init', 'Value': clustering_settings['kmeans_n_init']},\n"
    "    {'Parameter': 'K-Means max_iter', 'Value': clustering_settings['kmeans_max_iter']},\n"
    "])\n"
    "print('LSA shape:', clustering['lsa_shape'])\n"
    "print('Explained variance:', round(clustering['explained_variance_ratio'], 4))\n"
    "display(clustering_settings_table)\n"
    "clustering_metrics_table"
))
cells.append(code(
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "axes[0].plot(clustering_table['k'], clustering_table['silhouette_cosine'], marker='o')\n"
    "axes[0].set_title('Silhouette Cosine by K')\n"
    "axes[0].set_xlabel('Number of clusters')\n"
    "axes[0].set_ylabel('Silhouette (higher is better)')\n"
    "axes[1].plot(elbow_table['k'], elbow_table['inertia'], marker='o', color='#E15759')\n"
    "axes[1].set_title('K-Means Elbow')\n"
    "axes[1].set_xlabel('Number of clusters')\n"
    "axes[1].set_ylabel('Inertia (lower is better)')\n"
    "plt.tight_layout()\n"
    "plt.show()"
))
cells.append(markdown(
    "Silhouette is better when higher; inertia is expected to decrease as K "
    "increases, so the elbow is the point where its per-cluster reduction "
    "starts flattening. Here the tested K values are 3, 4, 5, 6, and 8; the "
    "curve does not establish a clear elbow. K=8 is retained to meet the "
    "eight-cluster design and four-group mapping, not because these metrics "
    "prove eight natural genres. Silhouette values near zero also indicate "
    "weak separation."
))
cells.append(markdown(
    "#### K=8 cluster interpretation and approved 8-to-4 grouping\n\n"
    "The high-frequency words below are raw appearance counts in the descriptions "
    "assigned to each K=8 cluster. English and custom stopwords are removed. A "
    "count is the total number of appearances across cluster descriptions (a "
    "word can occur more than once in one description), not the number of books "
    "containing that word. These counts explain the vocabulary before mapping "
    "the clusters into four UI groups.\n\n"
    "The four approved mappings are:\n\n"
    "| K=8 clusters | Approved four-group label |\n"
    "|---|---|\n"
    "| 0, 3 | Romance, Drama & Life Fiction |\n"
    "| 1, 6 | Non-Fiction & Academic / Guides |\n"
    "| 2, 5 | Mystery, Thriller & Young Adult |\n"
    "| 4, 7 | Classics, Short Stories & Historical |\n\n"
    "The mapping combines clusters only after their top-description words and "
    "representative books are reviewed. Legacy K=4 overlap is supporting evidence "
    "only; it is not treated as ground truth."
))
cells.append(code(
    "k8_table = pd.DataFrame(clustering['k8_cluster_analysis'])\n"
    "k8_table['top_word_frequencies'] = k8_table['top_word_frequencies'].apply(\n"
    "    lambda items: ', '.join(f\"{item['word']} ({item['frequency']})\" for item in items)\n"
    ")\n"
    "k8_table['legacy_k4_group_counts'] = k8_table['legacy_k4_group_counts'].apply(\n"
    "    lambda x: ', '.join(f'{name}: {count}' for name, count in x.items())\n"
    ")\n"
    "k8_table['representative_books'] = k8_table['representative_books'].apply(\n"
    "    lambda x: ' | '.join(book['title'] for book in x)\n"
    ")\n"
    "k8_table[['cluster_id', 'size', 'top_word_frequencies', 'representative_books',\n"
    "          'legacy_k4_group_counts', 'legacy_k4_majority_reference_only',\n"
    "          'four_group', 'group_rationale', 'mapping_status']]"
))
cells.append(code(
    "frequency_table = pd.DataFrame([\n"
    "    {\n"
    "        'cluster_id': item['cluster_id'],\n"
    "        'size': item['size'],\n"
    "        'frequent_words': ', '.join(\n"
    "            f\"{word['word']} ({word['frequency']})\"\n"
    "            for word in item['top_word_frequencies']\n"
    "        ),\n"
    "        'mapped_four_group': item['four_group'],\n"
    "        'mapping_reason': item['group_rationale'],\n"
    "    }\n"
    "    for item in clustering['k8_cluster_analysis']\n"
    "])\n"
    "frequency_table"
))
cells.append(code(
    "frequency_rows = []\n"
    "for item in clustering['k8_cluster_analysis']:\n"
    "    for rank, word in enumerate(item['top_word_frequencies'][:10], start=1):\n"
    "        frequency_rows.append({\n"
    "            'cluster_id': item['cluster_id'],\n"
    "            'rank': rank,\n"
    "            'word': word['word'],\n"
    "            'frequency': word['frequency'],\n"
    "            'four_group': item['four_group'],\n"
    "        })\n"
    "frequency_rows = pd.DataFrame(frequency_rows)\n"
    "with pd.option_context('display.max_rows', 100, 'display.max_columns', None):\n"
    "    display(frequency_rows)\n"
    "\n"
    "fig, axes = plt.subplots(4, 2, figsize=(14, 16))\n"
    "axes = axes.ravel()\n"
    "for axis, item in zip(axes, clustering['k8_cluster_analysis']):\n"
    "    words = pd.DataFrame(item['top_word_frequencies'][:10]).iloc[::-1]\n"
    "    axis.barh(words['word'], words['frequency'], color='#4C78A8')\n"
    "    axis.set_title(f\"Cluster {item['cluster_id']} - {item['size']} books\")\n"
    "    axis.set_xlabel('Word appearance count')\n"
    "    axis.grid(axis='x', alpha=0.25)\n"
    "    for y, value in enumerate(words['frequency']):\n"
    "        axis.text(value, y, f' {value}', va='center', fontsize=9)\n"
    "\n"
    "plt.tight_layout()\n"
    "plt.savefig(REPORTS_DIR / 'k8_top_word_frequencies.png', dpi=180, bbox_inches='tight')\n"
    "plt.show()"
))
cells.append(markdown(
    "### Cách gộp cluster thành 4 nhóm\n\n"
    "- **Romance, Drama & Life Fiction:** cluster 0 và 3 vì các từ nổi bật "
    "tập trung vào `life`, `world`, `story`, `love`, `family`, `man`, `woman`.\n"
    "- **Non-Fiction & Academic / Guides:** cluster 1 và 6 vì cluster 1 có "
    "`guide`, `information`, `study`, còn cluster 6 có `history`, `philosophy`, "
    "`political`, `modern`.\n"
    "- **Mystery, Thriller & Young Adult:** cluster 2 và 5 vì cluster 2 có "
    "`murder`, `killer`, `detective`, `death`, còn cluster 5 có `year`, `girl`, "
    "`school`, `friend`.\n"
    "- **Classics, Short Stories & Historical:** cluster 4 và 7 vì cluster 4 có "
    "`war`, `history`, `civil`, còn cluster 7 có `stories`, `collection`, "
    "`short`, `essays`, `tales`."
))
cells.append(code(
    "mapping_summary = (\n"
    "    k8_table.assign(group_size=k8_table['size'])\n"
    "    .groupby('four_group', as_index=False)\n"
    "    .agg(combined_books=('size', 'sum'), k8_clusters=('cluster_id', lambda ids: ', '.join(map(str, sorted(ids)))))\n"
    "    .sort_values('combined_books', ascending=False)\n"
    ")\n"
    "mapping_summary"
))
cells.append(code(
    "cross_tab = pd.DataFrame({\n"
    "    item['cluster_id']: item['legacy_k4_group_counts']\n"
    "    for item in clustering['k8_cluster_analysis']\n"
    "}).fillna(0).T\n"
    "display(cross_tab.astype(int))\n"
    "plt.figure(figsize=(12, 6))\n"
    "sns.heatmap(cross_tab, annot=True, fmt='.0f', cmap='Blues')\n"
    "plt.title('K-Means K=8 vs Existing Four-Group Pseudo-Labels')\n"
    "plt.xlabel('Existing group (reference only)')\n"
    "plt.ylabel('K=8 cluster ID')\n"
    "plt.tight_layout()\n"
    "plt.show()"
))
cells.append(code(
    "proposal_counts = k8_table.groupby('four_group')['size'].sum().sort_values()\n"
    "proposal_counts.plot(kind='barh', figsize=(11, 6), color='#59A14F')\n"
    "plt.title('Approved K=8 Clusters Consolidated into Four Groups')\n"
    "plt.xlabel('Books')\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

cells.append(markdown(
    "### 3. Positive/negative polarity: NLTK VADER + Spherical K-Means\n\n"
    "Each cleaned description is scored with NLTK's VADER lexicon. Its positive, "
    "negative, and compound scores are appended to description TF-IDF "
    "(English/custom stopwords, 1-2 grams, min_df=2, max_df=0.85, 20,000 "
    "features, sublinear TF) at feature weight 1.0. Combined vectors are "
    "L2-normalized. Spherical K-Means uses K=2, seed=42, 10 restarts, and a "
    "100-iteration cap; it renormalizes centroids and assigns by cosine "
    "similarity. Cluster names follow mean VADER compound, and the two means "
    "must cross the ±0.05 thresholds or the build fails. The dataset also stores "
    "the VADER-only Positive/Negative/Neutral class using that threshold.\n\n"
    "Spherical K=2 assigns every document to a binary cluster, including the "
    "815 descriptions VADER marks Neutral. Both the cluster assignment and the "
    "VADER-only class are retained in the dataset and shown in the UI.\n\n"
    "In the UI smoke test, *The Drawing of the Three* landed in the Negative "
    "cluster with VADER compound -0.026 and VADER-only class Neutral. This is "
    "why both outputs remain visible. There are no human labels. The following "
    "silhouette and lexicon agreement "
    "are diagnostics only—not accuracy or F1. The lexicon helps orient the "
    "clusters, so its agreement is not an independent validation."
))
cells.append(code(
    "sentiment = evaluation['sentiment']\n"
    "sentiment_table = pd.DataFrame(sentiment['clusters'])\n"
    "sentiment_metrics = pd.DataFrame([\n"
    "    {'Diagnostic': 'Cosine silhouette (combined features)', 'Value': sentiment['silhouette_cosine']},\n"
    "    {'Diagnostic': 'Positive-minus-negative mean compound gap', 'Value': sentiment['cluster_polarity_gap']},\n"
    "    {'Diagnostic': 'Agreement with VADER on non-neutral rows (not accuracy)', 'Value': sentiment['lexicon_agreement_on_non_neutral']},\n"
    "    {'Diagnostic': 'Non-neutral VADER coverage', 'Value': sentiment['non_neutral_lexicon_coverage']},\n"
    "])\n"
    "print(sentiment['method'])\n"
    "print(sentiment['interpretation'])\n"
    "sentiment_metrics"
))
cells.append(code(
    "sentiment_table[['cluster_id', 'polarity', 'books', 'mean_compound',\n"
    "                 'median_compound', 'positive_lexicon_share',\n"
    "                 'negative_lexicon_share', 'neutral_lexicon_share']]"
))
cells.append(code(
    "pd.Series(sentiment['lexicon_polarity_counts'], name='Books')"
    ".rename_axis('VADER-only class').to_frame()"
))
cells.append(code(
    "fig, axes = plt.subplots(1, 2, figsize=(13, 5))\n"
    "polarity_counts = pd.Series(evaluation['data']['sentiment_polarity_counts']).reindex(\n"
    "    ['Positive', 'Negative'], fill_value=0)\n"
    "polarity_counts.plot(kind='bar', ax=axes[0], color=['#59A14F', '#E15759'])\n"
    "axes[0].set_title('Spherical K=2 Polarity Pseudo-Label Counts')\n"
    "axes[0].set_ylabel('Books')\n"
    "axes[0].tick_params(axis='x', rotation=0)\n"
    "sns.boxplot(data=processed_df, x='sentiment_polarity', y='sentiment_compound',\n"
    "            order=['Positive', 'Negative'], showfliers=False, ax=axes[1])\n"
    "axes[1].axhline(0.05, color='#59A14F', linestyle='--')\n"
    "axes[1].axhline(-0.05, color='#E15759', linestyle='--')\n"
    "axes[1].set_title('VADER Compound by Cluster-Oriented Polarity')\n"
    "plt.tight_layout()\n"
    "plt.show()"
))
cells.append(code(
    "pd.DataFrame([\n"
    "    {'Assigned polarity': polarity, 'Title': book['title'],\n"
    "     'VADER compound': book['compound'], 'Description excerpt': book['description']}\n"
    "    for polarity, books in sentiment['extreme_examples'].items()\n"
    "    for book in books\n"
    "])"
))

cells.append(markdown("## Results"))
cells.append(markdown(
    "**Key results:**\n\n"
    "- The revised catalog contains 6,548 records after cleaning.\n"
    "- Raw and processed ISBN-13 values have no duplicates.\n"
    "- Sparse TF-IDF proxy baseline Precision@5 is 0.2914 and NDCG@10 is 0.2733.\n"
    "- On the same 571 category-proxy queries, saved Chroma HNSW scores Precision@5 0.3292, Precision@10 0.3280, Recall@10 0.0152, and NDCG@10 0.3334; this is not human relevance validation.\n"
    "- K-Means K=8 labels are persisted in the catalog and mapped to the four user-approved groups used by the UI and CLI.\n"
    "- Existing legacy group overlaps and representative books are supporting evidence, not ground-truth labels.\n"
    "- The processed catalog now stores VADER scores and Spherical K-Means K=2 polarity pseudo-labels for all valid descriptions.\n"
    "- VADER-only scoring marks 815 descriptions Neutral; binary clustering still assigns them to a Positive or Negative pseudo-label, and the UI displays both values.\n"
    "- The current Spherical K=2 distribution is 4,145 Positive and 2,403 Negative; no independent labels exist for accuracy/F1.\n"
    "- No human sentiment labels are available; the report therefore presents clustering/lexicon diagnostics, not supervised accuracy."
))

cells.append(markdown("## Conclusions"))
cells.append(markdown(
    "**Conclusions:**\n\n"
    "1. Sparse TF-IDF cosine retrieval is reproducible and suitable as the baseline.\n"
    "2. The saved Chroma collection was integrity-checked against the current 6,548-row catalog and is now the app's retrieval backend; rebuild it when its source catalog or embedding pipeline changes.\n"
    "3. The requested clustering design is K-Means K=8, with the eight clusters consolidated into the four user-approved groups.\n"
    "4. Cluster separation remains weak, so the mapped groups are search filters rather than verified genre labels.\n"
    "5. Lexicon-supported Positive/Negative polarity is a description-level pseudo-label, not a reader-emotion ground truth.\n"
    "6. Collect independent human-labeled sentiment examples before claiming accuracy, precision, recall, or F1 for polarity.\n"
    "7. Chroma HNSW outperforms the sparse baseline on this category-prefix proxy and now powers the app; validate with human relevance judgments before treating this as better user-facing recommendations.\n"
    "8. Before production deployment, collect labeled relevance queries and evaluate Precision@K, Recall@K, NDCG@K, and user satisfaction.\n"
))

cells.append(markdown(
    "## Supporting data exports\n\n"
    "The tables below are the numerical evidence behind the report's charts and "
    "conclusions. Full per-query retrieval metrics and ranked results are also "
    "saved as CSV so the aggregate retrieval scores can be audited."
))
cells.append(code(
    "appendix_dir = REPORTS_DIR / 'appendix'\n"
    "appendix_dir.mkdir(parents=True, exist_ok=True)\n"
    "\n"
    "missing_table.to_csv(appendix_dir / 'missing_values_by_column.csv')\n"
    "cleaning_funnel.to_csv(appendix_dir / 'cleaning_funnel.csv', index=False)\n"
    "numeric_summary.to_csv(appendix_dir / 'numeric_summary.csv')\n"
    "category_counts.rename('books').to_csv(appendix_dir / 'top_categories.csv')\n"
    "retrieval_table.to_csv(appendix_dir / 'retrieval_metrics.csv', index=False)\n"
    "query_metrics.to_csv(appendix_dir / 'retrieval_query_metrics.csv', index=False)\n"
    "query_results.to_csv(appendix_dir / 'retrieval_top10_results.csv', index=False)\n"
    "clustering_metrics_table.to_csv(appendix_dir / 'clustering_metrics_and_inertia.csv', index=False)\n"
    "frequency_rows.to_csv(appendix_dir / 'cluster_word_frequencies.csv', index=False)\n"
    "mapping_summary.to_csv(appendix_dir / 'four_group_mapping_counts.csv', index=False)\n"
    "cross_tab.to_csv(appendix_dir / 'k8_vs_legacy_group_counts.csv')\n"
    "sentiment_metrics.to_csv(appendix_dir / 'sentiment_diagnostics.csv', index=False)\n"
    "sentiment_table.to_csv(appendix_dir / 'sentiment_cluster_summary.csv', index=False)\n"
    "pd.Series(sentiment['lexicon_polarity_counts'], name='books').rename_axis(\n"
    "    'vader_only_class').to_csv(appendix_dir / 'vader_only_class_counts.csv')\n"
    "if 'chroma_retrieval' in evaluation:\n"
    "    chroma_comparison.to_csv(appendix_dir / 'chroma_retrieval_comparison.csv', index=False)\n"
    "    paired_difference_table.to_csv(appendix_dir / 'chroma_paired_differences.csv', index=False)\n"
    "    chroma_quality_table.to_csv(appendix_dir / 'chroma_index_quality.csv', index=False)\n"
    "    chroma_metrics_by_query.to_csv(appendix_dir / 'chroma_query_metrics.csv', index=False)\n"
    "    chroma_results_by_query.to_csv(appendix_dir / 'chroma_top10_results.csv', index=False)\n"
    "    plot_table.to_csv(appendix_dir / 'chroma_retrieval_chart_data.csv')\n"
    "print('Evidence tables saved to:', appendix_dir)"
))

cells.append(markdown("## Reproducibility Commands"))
cells.append(markdown(
    "Run these commands from the repository root:\n\n"
    "```powershell\n"
    "book-recommender build\n"
    "book-recommender evaluate --sample-size 600\n"
    "book-recommender evaluate --sample-size 600 --with-chroma\n"
    "python revised/reports/build_project_report.py\n"
    "book-recommender search \"detective solving crimes in London\" --k 10\n"
    "book-recommender search \"a hopeful story\" --k 10 --sentiment-polarity Positive\n"
    "```"
))

code_guidance = [
    (
        "Initialize the notebook environment and discover the project root.",
        "The report paths are resolved from the current folder or its ancestors; "
        "the cell raises an error if the expected source data and evaluation files are absent.",
        "Imports the analysis libraries, configures plots, adds the revised source "
        "directory to Python's import path, and locates the project folders.",
        "The next cell loads the raw source and processed catalog so their sizes and records can be compared.",
    ),
    (
        "Load the raw and processed book catalogs and inspect their dimensions and sample records.",
        "The raw catalog has 6,810 rows and 12 columns; the processed catalog has 6,548 rows.",
        "Uses pandas to read the two CSV files and displays their shapes and a raw-record preview.",
        "The next cell examines column types, null counts, and numerical summaries before cleaning evidence is reviewed.",
    ),
    (
        "Inspect the raw schema and summarize numerical fields.",
        "The output reports data types and non-null counts for all 12 source fields, followed by descriptive statistics for numeric columns.",
        "Uses DataFrame.info() and describe() to expose data completeness, ranges, quartiles, and possible scale differences.",
        "The next cell reconciles missing data and row removal against the processed catalog.",
    ),
    (
        "Quantify missing values and verify the cleaning funnel against the saved catalog.",
        "The funnel reconciles 6,810 raw rows to 6,548 processed rows; the report records 262 removed rows and no duplicate ISBN-13 values.",
        "Counts missingness and reconstructs the documented ISBN, title, and description filters; it raises an error if valid-description rows do not match the processed catalog.",
        "The next cell visualizes the largest raw missing-value counts, highlighting why some fields are unsuitable as mandatory filters.",
    ),
    (
        "Plot the most incomplete raw fields.",
        "Subtitle has the largest missing count (4,429); the chart also makes other missing fields, including descriptions, easy to compare.",
        "Sorts raw null counts and draws the 12 largest as a bar chart; this is a descriptive quality check, not an imputation step.",
        "The next cell summarizes numerical metadata before its distributions are plotted.",
    ),
    (
        "Calculate descriptive statistics for available numerical metadata.",
        "The output provides counts, means, standard deviations, quartiles, and ranges for publication year, rating, page count, and rating count where present.",
        "Selects only numerical fields found in the raw data and calls describe(); no predictive model is fit here.",
        "The next cell plots these variables so skew and concentration can be assessed visually.",
    ),
    (
        "Visualize the distributions of key numerical catalog fields.",
        "The four panels show the shape and concentration of publication years, ratings, page counts, and rating counts; use the adjacent summary table for exact quantiles.",
        "Draws one histogram per available numeric field and labels each panel; the plots are exploratory rather than inferential.",
        "The next cell counts the most frequent raw categories.",
    ),
    (
        "Count the 15 most common raw category labels.",
        "Fiction is the most frequent raw label, with 2,588 records; the table preserves the exact counts for the remaining top labels.",
        "Normalizes missing category text to 'unknown', computes value counts, and selects the 15 largest categories.",
        "The next cell renders those counts as a ranked horizontal bar chart.",
    ),
    (
        "Plot the most common raw categories.",
        "The chart makes the dominance of Fiction and the long tail of less frequent category labels visible.",
        "Sorts the top-category counts for horizontal plotting; bar length represents book count.",
        "The next cell checks how the revised catalog is distributed across the four K=8-derived groups.",
    ),
    (
        "Summarize how many processed books belong to each approved four-group label.",
        "All 6,548 processed books have a saved group assignment; Romance, Drama & Life Fiction is the largest group at 3,154 books.",
        "Counts the processed catalog's mapped labels and reports any Unassigned rows separately.",
        "The next cell visualizes the same group counts for quick comparison.",
    ),
    (
        "Plot the sizes of the four approved book groups.",
        "The chart shows the group-size imbalance; it describes catalog composition and does not indicate classification accuracy.",
        "Removes the Unassigned category from the plotted series and orders groups by count.",
        "The next cell documents the text representation used for retrieval.",
    ),
    (
        "Document the baseline text features and retrieval configuration.",
        "The table records the combined title/metadata/description text, TF-IDF settings, cosine similarity, and VADER feature design.",
        "Builds a compact configuration table from the report's stated pipeline settings; it does not refit the vectorizer.",
        "The next cell loads measured retrieval results and displays the sparse TF-IDF baseline metrics.",
    ),
    (
        "Load the retrieval evaluation and summarize the sparse TF-IDF baseline.",
        "Of 600 requested queries, 571 were evaluable; Precision@5 is 0.2914, Precision@10 is 0.2587, Recall@10 is 0.0091, and NDCG@10 is 0.2733.",
        "Reads saved evaluation JSON, presents per-query bootstrap 95% confidence intervals, and reports the category-prefix proxy definition.",
        "The next cell opens query-level scores and ranked books so the aggregate metrics can be audited.",
    ),
    (
        "Inspect individual retrieval queries and their ranked results.",
        "The exports contain 571 per-query metric rows and up to 5,710 ranked top-10 result rows, with relevance flags for auditing.",
        "Loads the two saved CSVs and displays representative rows; relevance means category-prefix overlap, not human judgment.",
        "The next cell plots the aggregate sparse-baseline metrics and their confidence intervals.",
    ),
    (
        "Plot sparse-baseline retrieval metrics with uncertainty intervals.",
        "The figure compares Precision@5, Precision@10, Recall@10, and NDCG@10; the intervals show query-sample uncertainty, not human-label uncertainty.",
        "Draws means from the saved evaluation and asymmetric error bars from the bootstrap 95% confidence bounds.",
        "The next cell compares the sparse baseline with exact dense SVD and the saved Chroma HNSW index.",
    ),
    (
        "Compare three retrieval backends and validate the saved Chroma collection.",
        "On the same 571 queries, Chroma HNSW scores 0.3292 Precision@5, 0.3280 Precision@10, 0.0152 Recall@10, and 0.3334 NDCG@10. The collection has 6,548 matching IDs, 256 dimensions, and 0.9270 top-10 neighbor recall against exact dense cosine.",
        "Displays paired metric differences and bootstrap intervals, checks stored collection properties and reconstructed-vector agreement, then shows query-level Chroma evidence.",
        "The next cell visualizes the three-way metric comparison; interpret proxy improvements cautiously because category prefixes are not user relevance labels.",
    ),
    (
        "Visualize sparse, exact-dense, and Chroma retrieval scores side by side.",
        "The grouped bars show how the three backends compare on the same four category-proxy metrics; this figure is descriptive and does not establish user satisfaction.",
        "Plots the comparison table produced by the previous cell using the same metric scale.",
        "The next cell loads clustering metrics, LSA dimensions, and fitting settings.",
    ),
    (
        "Load clustering results and report LSA shape, variance, and model settings.",
        "The clustering representation has shape 6,548 by 100 and explains 9.36% of TF-IDF variance; the table lists tested K values and reproducibility settings.",
        "Reads saved clustering metrics and settings from evaluation JSON and combines model scores with the elbow data.",
        "The next cell plots silhouette and inertia so cluster-separation evidence and the elbow trend can be compared.",
    ),
    (
        "Plot cosine silhouette and K-Means inertia across candidate K values.",
        "K=8 has the highest tested cosine silhouette (0.0499), but values remain close to zero and the inertia curve does not establish a unique elbow.",
        "Plots saved silhouette scores and inertia against K; higher silhouette is preferable, while inertia normally decreases as K increases.",
        "The next cell examines K=8 cluster sizes, frequent terms, representative books, and the proposed group mapping.",
    ),
    (
        "Review the eight clusters and their evidence for the approved four-group mapping.",
        "The table places cluster sizes, top description terms, representative books, legacy-label overlap, and mapping rationale together for review.",
        "Transforms nested evaluation data into readable columns; the legacy K=4 comparison is reference evidence only.",
        "The next cell lists top word-appearance counts for each cluster before the 8-to-4 consolidation.",
    ),
    (
        "Prepare a compact table of frequent words and cluster interpretation evidence.",
        "The output lists each cluster's size, leading word counts, representative titles, legacy overlap, and proposed four-group label.",
        "Formats saved per-cluster analysis fields into readable table columns while retaining mapping rationale and reference-only labels.",
        "The next cell expands the word counts into ranked rows and creates one frequency chart per cluster.",
    ),
    (
        "Display ranked word-appearance counts and eight cluster-specific frequency charts.",
        "The table and panels expose the ten most frequent description terms in each cluster before groups are consolidated; counts are token appearances, not distinct books.",
        "Uses saved CountVectorizer-based raw counts, removes stopwords as documented, and plots each cluster independently for comparison.",
        "The next cell combines the reviewed cluster labels into four groups and reports the resulting book totals.",
    ),
    (
        "Summarize the approved cluster-to-group mapping and group sizes.",
        "The mapping combines clusters 0 and 3 into Romance (3,154 books), 1 and 6 into Non-Fiction (1,804), 2 and 5 into Mystery/YA (828), and 4 and 7 into Classics/Historical (762).",
        "Groups cluster-analysis records by approved label, sums book counts, and lists the contributing K=8 cluster IDs.",
        "The next cell compares the new cluster assignments with saved legacy K=4 labels as a non-ground-truth reference.",
    ),
    (
        "Compare K=8 assignments with legacy K=4 labels.",
        "The cross-tabulation shows where assignments overlap or diverge; it is diagnostic because legacy labels are not verified genre truth and may have drifted between runs.",
        "Builds a raw cluster-by-legacy-label count table and annotates the heatmap with book counts.",
        "The next cell plots the approved four-group sizes without using legacy labels.",
    ),
    (
        "Plot final book counts for the approved four-group taxonomy.",
        "The bar chart summarizes the final group-size distribution; the largest group is Romance, Drama & Life Fiction.",
        "Aggregates K=8 cluster sizes by their approved four-group label and orders the bars by total books.",
        "The next cell evaluates the VADER-informed spherical K-Means polarity outputs and their limitations.",
    ),
    (
        "Summarize VADER and spherical K-Means polarity diagnostics.",
        "The catalog has 4,145 Positive and 2,403 Negative spherical-cluster assignments. Combined-space silhouette is 0.3263; VADER agreement is 1.0000 on non-neutral rows, but it is not independent validation.",
        "Reads saved diagnostics and prints the feature/clustering method; the lexicon is part of the clustering features and orients cluster names.",
        "The next cell inspects per-cluster compound-score distributions and lexicon class shares.",
    ),
    (
        "Inspect sentiment composition and VADER statistics by spherical cluster.",
        "The table reports book counts, mean/median compound scores, and Positive/Negative/Neutral lexicon shares for each cluster.",
        "Selects the saved per-cluster diagnostics; these are descriptive measures, not accuracy or F1 against human labels.",
        "The next cell counts VADER-only Positive, Negative, and Neutral classes independently of the binary cluster labels.",
    ),
    (
        "Count the independent VADER-only polarity classes.",
        "VADER-only scores label 3,479 descriptions Positive, 2,254 Negative, and 815 Neutral; neutral rows are still assigned to one of the two spherical clusters.",
        "Converts saved lexicon class counts into a labeled table for direct comparison with binary cluster counts.",
        "The next cell visualizes both the binary cluster counts and VADER compound-score distributions.",
    ),
    (
        "Plot polarity cluster counts and compound-score distributions.",
        "The left panel shows the Positive/Negative cluster balance; the right panel shows VADER compound scores by cluster with the ±0.05 neutral thresholds.",
        "Combines a count bar chart with a boxplot over saved compound scores; thresholds are reference lines, not class-accuracy boundaries.",
        "The next cell inspects representative extreme descriptions to identify cases that deserve human review.",
    ),
    (
        "Review example descriptions at the polarity extremes.",
        "The output provides example titles, assigned polarity, VADER compound score, and description excerpts; examples illustrate model behavior but cannot validate it.",
        "Displays saved representative examples selected by the evaluation pipeline for qualitative inspection.",
        "The next cell writes the report's supporting numerical tables and query-level evidence to appendix CSV files.",
    ),
    (
        "Export report tables and query evidence for independent review.",
        "The appendix directory receives cleaning, retrieval, clustering, word-frequency, sentiment, and Chroma comparison CSVs; per-query rankings can be checked without rerunning the notebook.",
        "Writes the displayed DataFrames and saved query evidence with pandas, preserving row-level evidence behind plots and conclusions.",
        "The next markdown cell lists commands to reproduce the pipeline, evaluation, and report.",
    ),
]

code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
if len(code_cells) != len(code_guidance):
    raise ValueError(
        f"Expected guidance for {len(code_cells)} code cells, "
        f"found {len(code_guidance)} entries."
    )

explained_cells = []
guidance_index = 0
for cell in cells:
    if cell["cell_type"] == "code":
        objective, result, method, next_step = code_guidance[guidance_index]
        explained_cells.append(markdown(f"**Cell objective:** {objective}"))
        explained_cells.append(cell)
        explained_cells.append(markdown(
            f"**Result:** {result}\n\n"
            f"**Method:** {method}\n\n"
            f"**Next:** {next_step}"
        ))
        guidance_index += 1
    else:
        explained_cells.append(cell)

nb["cells"] = explained_cells
NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NOTEBOOK_PATH)
print(NOTEBOOK_PATH)
