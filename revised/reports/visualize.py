import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
REPORT_ROOT = Path(__file__).resolve().parent
REVISED_ROOT = REPORT_ROOT.parent

with (REPORT_ROOT / "evaluation.json").open("r", encoding="utf-8") as handle:
    evaluation = json.load(handle)

data = evaluation["data"]
catalog = pd.read_csv(REVISED_ROOT / "data" / "processed" / "catalog.csv")
plt.figure(figsize=(10, 5))
bars = plt.bar(
    ["Raw rows", "Processed rows", "Removed rows"],
    [data["raw_rows"], data["processed_rows"], data["removed_rows"]],
)
for bar in bars:
    bar.set_label(str(int(bar.get_height())))
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
             f"{int(bar.get_height()):,}", ha="center", va="bottom")
plt.title("Catalog Row Flow")
plt.ylabel("Number of books")
plt.tight_layout()
plt.savefig(REPORT_ROOT / "catalog_row_flow.png", dpi=180)
plt.close()

missing = pd.Series(data["raw_missing_values"]).sort_values(ascending=False).head(12)
plt.figure(figsize=(11, 6))
missing.plot(kind="bar")
plt.title("Missing Values in Raw Catalog")
plt.ylabel("Missing values")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(REPORT_ROOT / "raw_missing_values.png", dpi=180)
plt.close()

cluster_counts = pd.Series(data["cluster_category_counts"]).drop(
    labels=["Unassigned"], errors="ignore"
).sort_values()
plt.figure(figsize=(11, 6))
cluster_counts.plot(kind="barh", color="#4C78A8")
plt.title("Approved K=8 Clusters Mapped to Four Groups")
plt.xlabel("Books")
plt.tight_layout()
plt.savefig(REPORT_ROOT / "cluster_category_counts.png", dpi=180)
plt.close()

k8_clusters = evaluation["clustering"].get("k8_cluster_analysis", [])
proposal_counts = {}
for cluster in k8_clusters:
    group = cluster["four_group"]
    proposal_counts[group] = proposal_counts.get(group, 0) + cluster["size"]
if proposal_counts:
    pd.Series(proposal_counts).sort_values().plot(
        kind="barh",
        figsize=(11, 6),
        color="#59A14F",
    )
    plt.title("Approved K=8 Clusters Consolidated into Four Groups")
    plt.xlabel("Books")
    plt.tight_layout()
    plt.savefig(REPORT_ROOT / "k8_proposed_four_groups.png", dpi=180)
    plt.close()

cross_tab = pd.DataFrame(
    {
        row["cluster_id"]: row.get("legacy_k4_group_counts", {})
        for row in k8_clusters
    }
).fillna(0).T
if not cross_tab.empty:
    plt.figure(figsize=(12, 6))
    sns.heatmap(cross_tab, annot=True, fmt=".0f", cmap="Blues")
    plt.title("K-Means K=8 Clusters vs Existing Four-Group Taxonomy")
    plt.xlabel("Existing legacy group (reference only)")
    plt.ylabel("K=8 cluster ID")
    plt.tight_layout()
    plt.savefig(REPORT_ROOT / "k8_to_legacy_groups.png", dpi=180)
    plt.close()

retrieval = evaluation["retrieval"]
metric_names = ["precision@5", "precision@10", "recall@10", "ndcg@10"]
values = [retrieval[name] for name in metric_names]
plt.figure(figsize=(9, 5))
bars = plt.bar(metric_names, values, color=["#4C78A8", "#59A14F", "#F28E2B", "#E15759"])
plt.ylim(0, max(1.0, max(values) * 1.15))
for bar, value in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
             f"{value:.3f}", ha="center", va="bottom")
plt.title("Retrieval Metrics (Category-Overlap Proxy)")
plt.ylabel("Metric value")
plt.tight_layout()
plt.savefig(REPORT_ROOT / "retrieval_metrics.png", dpi=180)
plt.close()

clustering = evaluation["clustering"]
models = pd.DataFrame(clustering["models"])
elbow = pd.DataFrame(clustering["elbow"])

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(models["k"], models["silhouette_cosine"], marker="o")
axes[0].set_title("Silhouette by K (higher is better)")
axes[0].set_xlabel("Number of clusters")
axes[0].set_ylabel("Silhouette cosine")
axes[1].plot(elbow["k"], elbow["inertia"], marker="o")
axes[1].set_title("K-Means Elbow")
axes[1].set_xlabel("Number of clusters")
axes[1].set_ylabel("Inertia")
plt.tight_layout()
plt.savefig(REPORT_ROOT / "clustering_metrics.png", dpi=180)
plt.close()

sentiment_counts = pd.Series(
    data["sentiment_polarity_counts"]
).reindex(["Positive", "Negative"], fill_value=0)
sentiment_counts.plot(
    kind="bar",
    color=["#59A14F", "#E15759"],
    figsize=(8, 5),
)
plt.title("Lexicon-Supported Spherical K-Means Polarity Groups")
plt.ylabel("Books")
plt.xlabel("Cluster-oriented polarity pseudo-label")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(REPORT_ROOT / "sentiment_polarity_counts.png", dpi=180)
plt.close()

plt.figure(figsize=(9, 5))
sns.boxplot(
    data=catalog,
    x="sentiment_polarity",
    y="sentiment_compound",
    order=["Positive", "Negative"],
    showfliers=False,
)
plt.axhline(0.05, color="#59A14F", linestyle="--", linewidth=1)
plt.axhline(-0.05, color="#E15759", linestyle="--", linewidth=1)
plt.title("VADER Compound Scores by Spherical Cluster Polarity")
plt.xlabel("Cluster-oriented polarity pseudo-label")
plt.ylabel("VADER compound score")
plt.tight_layout()
plt.savefig(REPORT_ROOT / "sentiment_compound_by_polarity.png", dpi=180)
plt.close()

print(f"Visual reports written to {REPORT_ROOT}")
