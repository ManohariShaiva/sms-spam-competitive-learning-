from pathlib import Path
import io
import zipfile

import nbformat as nbf
import requests


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "SMS_Spam_Competitive_Learning.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.11"},
}

cells = []

cells.append(nbf.v4.new_markdown_cell("""# Competitive Learning and K-Means for SMS Spam Detection

**Student number / ID: 29**  
**USN: 4GW23CI029**  
**Course: Neural Networks — Module 3**

> Individual modification: This submission uses NumPy prototype learning with seed `29`, a `300`-word TF-IDF vocabulary, PCA visualisation, and a competitive-learning learning rate of `0.08`.

This notebook compares:
1. **Winner-takes-all competitive learning** implemented from NumPy.
2. **Standard K-Means** from scikit-learn.

The clusters are descriptive, not supervised classifiers: true labels are used only after clustering to assess quality.
"""))

cells.append(nbf.v4.new_code_cell("""# Google Colab setup
import sys, os, zipfile, io, warnings
warnings.filterwarnings("ignore")

SEED = 29
print("Python:", sys.version.split()[0])
print("Individual modification seed:", SEED)

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
    print("Running in Google Colab")
except ImportError:
    IN_COLAB = False
    print("Running locally")
"""))

cells.append(nbf.v4.new_markdown_cell("""## Dataset and vectorization

**Dataset:** SMS Spam Collection, hosted by the UCI Machine Learning Repository.  
**Source URL:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection  
**Dataset license:** Creative Commons Attribution 4.0 International (CC BY 4.0).  
Citation: Almeida, T.A. and Hidalgo, J.M.G., 2011. UCI SMS Spam Collection.

I use the `ham`/`spam` labels as evaluation targets only. Text is converted to `TF-IDF` features (`TfidfVectorizer`, lowercase, English stop-word removal, 1- to 2-word n-grams, maximum 300 features). Then each feature row is L2-normalized.
"""))

cells.append(nbf.v4.new_code_cell("""import requests, pandas as pd, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA

UCI_ZIP = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
response = requests.get(UCI_ZIP, timeout=30)
response.raise_for_status()

with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
    raw = archive.read("SMSSpamCollection").decode("utf-8")

rows = []
for line in raw.splitlines():
    label, text = line.split("\\t", 1)
    rows.append((label, text))

df = pd.DataFrame(rows, columns=["label", "text"])
print(df["label"].value_counts())
df.head()
"""))

cells.append(nbf.v4.new_code_cell("""vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=300,
    sublinear_tf=True,
)
X_sparse = vectorizer.fit_transform(df["text"])
X = normalize(X_sparse.toarray(), norm="l2")
y = (df["label"].to_numpy() == "spam").astype(int)

print("TF-IDF shape:", X.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))
print("Non-zero density:", round(np.count_nonzero(X) / X.size, 4))
print("First 12 features:", list(vectorizer.get_feature_names_out()[:12]))
"""))

cells.append(nbf.v4.new_markdown_cell("""## Algorithm pseudocode

**Winner-takes-all competitive learning**
```text
initialize K prototype vectors
repeat until convergence or max_epochs:
    for each training vector x in random order:
        calculate squared Euclidean distance from x to every prototype
        winner = prototype having the minimum distance
        winner <- winner + learning_rate * (x - winner)
normalize prototypes
assign each x to its nearest prototype
```

K-Means performs the same nearest-centroid assignments, but recomputes every centroid from the mean of all assigned samples in each batch iteration.
"""))

cells.append(nbf.v4.new_code_cell("""def squared_distances(X, prototypes):
    return np.sum((X[:, None, :] - prototypes[None, :, :]) ** 2, axis=2)

def initialize_prototypes(X, k, seed=29):
    rng = np.random.default_rng(seed)
    # Furthest-first initialization improves reproducibility and separation.
    indices = [rng.integers(0, X.shape[0])]
    selected = {indices[0]}
    for _ in range(1, k):
        dist = np.min(squared_distances(X, X[indices]), axis=1)
        for i in np.argsort(dist)[::-1]:
            if int(i) not in selected:
                indices.append(int(i))
                selected.add(int(i))
                break
    return X[indices].copy()

def competitive_learning(X, k=2, learning_rate=0.08, epochs=25, seed=29):
    rng = np.random.default_rng(seed)
    prototypes = initialize_prototypes(X, k, seed=seed)
    history = []

    for epoch in range(epochs):
        order = rng.permutation(X.shape[0])
        for i in order:
            x = X[i]
            winner = int(np.argmin(np.sum((prototypes - x) ** 2, axis=1)))
            prototypes[winner] += learning_rate * (x - prototypes[winner])
            prototypes[winner] = normalize(prototypes[winner][None, :])[0]

        assignments = np.argmin(squared_distances(X, prototypes), axis=1)
        inertia = sum(np.sum((X[i] - prototypes[c]) ** 2) for i, c in enumerate(assignments))
        history.append((epoch + 1, inertia))
        if epoch > 0 and abs(history[-2][1] - inertia) < 1e-8:
            break

    labels = np.argmin(squared_distances(X, prototypes), axis=1)
    return labels, prototypes, np.array(history)

print("Competitive-learning functions defined.")
"""))

cells.append(nbf.v4.new_code_cell("""# Small prototype-update demonstration
demo_X = np.array([
    [0.90, 0.10],
    [0.85, 0.20],
    [0.10, 0.90],
    [0.15, 0.85],
    [0.80, 0.30],
])
demo_w0 = initialize_prototypes(demo_X, 2, seed=29)
demo_x = demo_X[1]
demo_winner = int(np.argmin(np.sum((demo_w0 - demo_x) ** 2, axis=1)))
eta = 0.08
old = demo_w0[demo_winner].copy()
new = old + eta * (demo_x - old)

demonstration = pd.DataFrame({
    "step": ["Selected sample x", "Before update (winner)", "Delta eta*(x-w)", "After update"],
    "coordinate_1": [demo_x[0], old[0], eta * (demo_x - old)[0], new[0]],
    "coordinate_2": [demo_x[1], old[1], eta * (demo_x - old)[1], new[1]],
})
print("Winner prototype index:", demo_winner)
demonstration
"""))

cells.append(nbf.v4.new_code_cell("""from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score, silhouette_score, confusion_matrix
)

competitive_labels, competitive_prototypes, competitive_history = competitive_learning(
    X, k=2, learning_rate=0.08, epochs=25, seed=SEED
)

kmeans = KMeans(n_clusters=2, init="k-means++", n_init=20, max_iter=300, random_state=SEED)
kmeans_labels = kmeans.fit_predict(X)

print("Competitive-learning iterations recorded:", len(competitive_history))
print("Competitive assignment counts:", np.bincount(competitive_labels, minlength=2))
print("K-Means assignment counts:", np.bincount(kmeans_labels, minlength=2))
"""))

cells.append(nbf.v4.new_markdown_cell("""## Label mapping and comparison metrics

Cluster IDs are arbitrary. To make the comparison meaningful, each algorithm's cluster labels are aligned to the known ham/spam labels after clustering using both possible label permutations. This alignment is used only for reporting.

- **Agreement:** fraction of messages assigned to the same cluster by the two algorithms (cluster IDs aligned).
- **ARI:** Adjusted Rand Index; compares cluster partitions while correcting for chance.
- **Purity:** fraction of messages belonging to the dominant true label in each cluster.
- **Silhouette score:** separation quality; larger is better, range approximately -1 to 1.
"""))

cells.append(nbf.v4.new_code_cell("""from scipy.optimize import linear_sum_assignment

def align_to_reference(cluster_labels, reference):
    # Hungarian assignment finds the best 2x2 label permutation.
    matrix = confusion_matrix(reference, cluster_labels, labels=[0, 1])
    rows, cols = linear_sum_assignment(-matrix)
    mapping = np.zeros(matrix.shape[1], dtype=int)
    mapping[cols] = rows
    return mapping[cluster_labels]

def purity(labels, reference):
    counts = confusion_matrix(reference, labels, labels=[0, 1])
    return counts.max(axis=0).sum() / len(reference)

competitive_aligned = align_to_reference(competitive_labels, y)
kmeans_aligned = align_to_reference(kmeans_labels, y)
agreement = np.mean(competitive_aligned == kmeans_aligned)
ari = adjusted_rand_score(competitive_labels, kmeans_labels)
sample_limit = 2500
silhouette = silhouette_score(X[:sample_limit], kmeans_labels[:sample_limit], metric="euclidean")

comparison = pd.DataFrame([
    ["Winner-takes-all competitive learning", len(competitive_history), int(np.bincount(competitive_aligned)[1]),
     round(purity(competitive_labels, y), 4), round(np.mean(competitive_aligned == y), 4), "NumPy"],
    ["Standard K-Means", int(kmeans.n_iter_), int(np.bincount(kmeans_aligned)[1]),
     round(purity(kmeans_labels, y), 4), round(np.mean(kmeans_aligned == y), 4), "scikit-learn"],
])
comparison.columns = ["Algorithm", "Iterations/Epochs", "Predicted spam", "Purity", "Aligned accuracy", "Implementation"]

print("Raw cluster agreement:", round(agreement, 4))
print("Adjusted Rand Index:", round(ari, 4))
print("Silhouette score (first 2,500 samples):", round(silhouette, 4))
comparison
"""))

cells.append(nbf.v4.new_code_cell("""import matplotlib.pyplot as plt

# PCA projection is only for visualization; clustering uses TF-IDF features.
pca = PCA(n_components=2, random_state=SEED)
X2 = pca.fit_transform(X)
competitive_centers_2d = pca.transform(competitive_prototypes)
kmeans_centers_2d = pca.transform(kmeans.cluster_centers_)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, labels, centers, title in [
    (axes[0], competitive_labels, competitive_centers_2d, "Winner-takes-all competitive learning"),
    (axes[1], kmeans_labels, kmeans_centers_2d, "Standard K-Means"),
]:
    scatter = ax.scatter(X2[:, 0], X2[:, 1], c=labels, cmap="coolwarm", s=7, alpha=0.45)
    ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=220, c="black", edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel("TF-IDF PCA 1")
    ax.set_ylabel("TF-IDF PCA 2")

plt.suptitle(f"SMS Spam Collection cluster comparison — USN 4GW23CI029 (ARI={ari:.3f})")
plt.tight_layout()
plt.savefig("cluster_comparison.png", dpi=180, bbox_inches="tight")
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# Prototype convergence and confusion matrices
plt.figure(figsize=(8, 4))
plt.plot(competitive_history[:, 0], competitive_history[:, 1], marker="o")
plt.xlabel("Epoch")
plt.ylabel("Assigned-prototype squared distance")
plt.title("Competitive-learning convergence (individual seed 29)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("competitive_convergence.png", dpi=180, bbox_inches="tight")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, labels, title in [
    (axes[0], competitive_aligned, "Competitive learning"),
    (axes[1], kmeans_aligned, "K-Means"),
]:
    cm = confusion_matrix(y, labels, labels=[0, 1])
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["ham", "spam"])
    ax.set_yticks([0, 1], ["ham", "spam"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=180, bbox_inches="tight")
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## Conclusion and viva points

- Both methods produce approximately two-semantic clusters in the TF-IDF space.
- Cluster IDs do not inherently mean “spam” and “ham”; the label alignment is only for evaluation.
- Winner-takes-all updates only the nearest prototype for each sample; K-Means batch-updates every centroid using every assigned sample.
- TF-IDF normalization and random initialization affect both convergence and the final partition.
- The Adjusted Rand Index measures how consistently the algorithms partition the data, independent of naming the two clusters.

### Short viva
1. **Why winner-takes-all?** For every sample, only the nearest prototype is updated, suppressing other prototypes for that sample.
2. **How is this related to competitive learning?** The winning neuron/prototype receives the update; distance is inversely related to winning probability.
3. **How does K-Means differ?** It processes assignments and centroid means in batch iterations and minimizes within-cluster squared error.
4. **Why PCA in plots only?** PCA is used for two-dimensional visualization; clustering is performed in the original normalized TF-IDF space.
5. **Why align labels after clustering?** The cluster numbers 0 and 1 are arbitrary and need not correspond to `ham` and `spam`.
"""))

nb.cells = cells
nbf.write(nb, NOTEBOOK)
print(f"Created {NOTEBOOK}")

