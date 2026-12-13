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
    "import warnings\n"
    "warnings.filterwarnings('ignore')\n\n"
    "from pathlib import Path\n"
    "import json\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "import seaborn as sns\n"
    "\n"
    "plt.style.use('ggplot')\n"
    "sns.set_theme(style='whitegrid')\n"
    "%matplotlib inline\n"
    "\n"
    f"REVISED_DIR = Path(r'{REVISED_DIR}')\n"
    f"PROJECT_ROOT = Path(r'{PROJECT_ROOT}')\n"
    "REPORTS_DIR = REVISED_DIR / 'reports'\n"
))

cells.append(markdown("# Revised Book Recommender Project Report"))
cells.append(markdown(
    "This notebook reports the revised implementation in `revised/`. "
    "It follows the project-report structure used by the repository: "
    "dataset overview, data integration, cleaning, exploratory analysis, "
    "feature engineering, model experiments, evaluation, and conclusions.\n\n"
    "**Important limitation:** The repository has no human relevance judgments, "
    "click logs, or human-labeled sentiment examples. Retrieval metrics are "
    "category-overlap proxies; sentiment outputs are lexicon-oriented "
    "pseudo-labels, not measured emotion ground truth."
))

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
    "The revised pipeline uses the raw CSV as the sole offline source. "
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
    "quality = pd.DataFrame({\n"
    "    'Metric': ['Raw rows', 'Processed rows', 'Removed rows',\n"
    "               'Duplicate ISBN-13 (raw)', 'Duplicate ISBN-13 (processed)',\n"
    "               'Empty titles (processed)', 'Empty descriptions (processed)'],\n"
    "    'Value': [len(raw_df), len(processed_df), len(raw_df) - len(processed_df),\n"
    "              int(raw_df['isbn13'].duplicated().sum()),\n"
    "              int(processed_df['isbn13'].duplicated().sum()),\n"
    "              int(processed_df['title'].fillna('').str.strip().eq('').sum()),\n"
    "              int(processed_df['description'].fillna('').str.strip().eq('').sum())]\n"
    "})\n"
    "quality"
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
    "raw_df[available].describe().T"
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
    "The sparse matrix is exact and reproducible and is the default search "
    "backend. An optional ChromaDB build persists reduced-dimension vectors "
    "with the approved cluster/group metadata."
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
    "The retrieval model is cosine similarity over sparse TF-IDF vectors. "
    "For proxy evaluation, a sampled book is used as the query title and books "
    "with matching category prefixes are treated as relevant."
))
cells.append(code(
    "with open(REPORTS_DIR / 'evaluation.json', 'r', encoding='utf-8') as f:\n"
    "    evaluation = json.load(f)\n"
    "\n"
    "retrieval = evaluation['retrieval']\n"
    "retrieval_table = pd.DataFrame([\n"
    "    {'Metric': 'Precision@5', 'Value': retrieval['precision@5']},\n"
    "    {'Metric': 'Precision@10', 'Value': retrieval['precision@10']},\n"
    "    {'Metric': 'Recall@10', 'Value': retrieval['recall@10']},\n"
    "    {'Metric': 'NDCG@10', 'Value': retrieval['ndcg@10']},\n"
    "])\n"
    "print('Proxy sample size:', retrieval['sample_size'])\n"
    "print(retrieval['definition'])\n"
    "retrieval_table"
))
cells.append(code(
    "fig, ax = plt.subplots(figsize=(9, 5))\n"
    "bars = ax.bar(retrieval_table['Metric'], retrieval_table['Value'],\n"
    "              color=['#4C78A8', '#59A14F', '#F28E2B', '#E15759'])\n"
    "ax.set_ylim(0, max(1.0, retrieval_table['Value'].max() * 1.15))\n"
    "ax.set_title('Retrieval Metrics - Category-Overlap Proxy')\n"
    "for bar, value in zip(bars, retrieval_table['Value']):\n"
    "    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{value:.3f}',\n"
    "            ha='center', va='bottom')\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

cells.append(markdown(
    "### 2. Clustering experiment\n\n"
    "The legacy notebook compared K-Means, HDBSCAN, DBSCAN, GMM, and agglomerative "
    "clustering. The requested target is K-Means `K=8`, followed by consolidating "
    "the eight clusters into the four user-approved groups. Evidence includes "
    "top description terms, representative books, and overlap with the legacy K=4 "
    "pseudo-labels; legacy overlap is not treated as ground truth."
))
cells.append(code(
    "clustering = evaluation['clustering']\n"
    "clustering_table = pd.DataFrame(clustering['models'])\n"
    "elbow_table = pd.DataFrame(clustering['elbow'])\n"
    "print('LSA shape:', clustering['lsa_shape'])\n"
    "print('Explained variance:', round(clustering['explained_variance_ratio'], 4))\n"
    "clustering_table"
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
    "#### K=8 cluster interpretation and approved 8-to-4 grouping\n\n"
    "The high-frequency words below are raw appearance counts in the descriptions "
    "assigned to each K=8 cluster. English and custom stopwords are removed, and "
    "each word is counted by document term frequency within that cluster. These "
    "counts explain the cluster vocabulary before the mapping into four UI groups.\n\n"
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
    "- Proxy Precision@5 is 0.2914 and NDCG@10 is 0.2733.\n"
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
    "2. The legacy dense `.npy`/ChromaDB artifacts should not be treated as source of truth until rebuilt from versioned data.\n"
    "3. The requested clustering design is K-Means K=8, with the eight clusters consolidated into the four user-approved groups.\n"
    "4. Cluster separation remains weak, so the mapped groups are search filters rather than verified genre labels.\n"
    "5. Lexicon-supported Positive/Negative polarity is a description-level pseudo-label, not a reader-emotion ground truth.\n"
    "6. Collect independent human-labeled sentiment examples before claiming accuracy, precision, recall, or F1 for polarity.\n"
    "7. Before production deployment, collect labeled relevance queries and evaluate Precision@K, Recall@K, NDCG@K, and user satisfaction.\n"
))

cells.append(markdown("## Reproducibility Commands"))
cells.append(markdown(
    "Run these commands from the repository root:\n\n"
    "```powershell\n"
    "book-recommender build\n"
    "book-recommender evaluate --sample-size 600\n"
    "book-recommender search \"detective solving crimes in London\" --k 10\n"
    "book-recommender search \"a hopeful story\" --k 10 --sentiment-polarity Positive\n"
    "```"
))

nb["cells"] = cells
NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NOTEBOOK_PATH)
print(NOTEBOOK_PATH)
