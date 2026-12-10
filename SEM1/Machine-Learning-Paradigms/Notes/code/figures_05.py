"""Figures for Note 05 (Unsupervised learning, k-means, elbow, silhouette).

Run from anywhere:  python3 figures_05.py
Saves PNGs to ../images/05_*.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent.parent / "images"
OUT.mkdir(exist_ok=True)
COLORS = np.array(["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])

P = np.array([[2, 10], [2, 5], [8, 4], [5, 8], [7, 5], [6, 4], [1, 2], [4, 9]], float)
NAMES = [f"A{i + 1}" for i in range(8)]


def kmeans_trace(X, C):
    """Plain Lloyd's k-means; returns list of (centroids, labels) per iteration."""
    trace = []
    while True:
        D = np.linalg.norm(X[:, None] - C[None], axis=2)
        lab = D.argmin(1)
        trace.append((C.copy(), lab.copy()))
        newC = np.array([X[lab == k].mean(0) for k in range(len(C))])
        if np.allclose(newC, C):
            return trace
        C = newC


# 1. k-means iterations on the slide exercise -------------------------------
trace = kmeans_trace(P, P[[0, 3, 6]].copy())
fig, axes = plt.subplots(1, len(trace), figsize=(4 * len(trace), 4), sharey=True)
xx, yy = np.meshgrid(np.linspace(0, 9, 300), np.linspace(1, 11, 300))
grid = np.c_[xx.ravel(), yy.ravel()]
for it, (ax, (C, lab)) in enumerate(zip(axes, trace), start=1):
    region = np.linalg.norm(grid[:, None] - C[None], axis=2).argmin(1)
    ax.contourf(xx, yy, region.reshape(xx.shape), levels=[-0.5, 0.5, 1.5, 2.5],
                colors=COLORS[:3], alpha=0.12)
    ax.scatter(P[:, 0], P[:, 1], c=COLORS[lab], s=60, edgecolor="k", zorder=3)
    for n, (px, py) in zip(NAMES, P):
        ax.annotate(n, (px, py), xytext=(4, 4), textcoords="offset points", fontsize=9)
    ax.scatter(C[:, 0], C[:, 1], marker="X", s=220, c=COLORS[:3], edgecolor="k", zorder=4)
    wcss = sum(((P[lab == k] - C[k]) ** 2).sum() for k in range(3))
    ax.set_title(f"Iteration {it}: assign to these centroids\nWCSS = {wcss:.2f}")
    ax.set_xlim(0, 9); ax.set_ylim(1, 11); ax.set_aspect("equal"); ax.grid(alpha=0.3)
fig.suptitle("k-means on the slide's 8 points (X = centroid, shaded = region nearest to each centroid)")
fig.tight_layout()
fig.savefig(OUT / "05_kmeans_iterations.png", dpi=130)
plt.close(fig)

# 2. Elbow + silhouette ------------------------------------------------------
Ks = range(1, 6)
wcss, sil = [], []
for k in Ks:
    km = KMeans(k, n_init=50, random_state=0).fit(P)
    wcss.append(km.inertia_)
    sil.append(silhouette_score(P, km.labels_) if k > 1 else np.nan)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
a1.plot(list(Ks), wcss, "o-")
for k, w in zip(Ks, wcss):
    a1.annotate(f"{w:.2f}", (k, w), xytext=(8, 4), textcoords="offset points")
a1.annotate("elbow", (3, wcss[2]), xytext=(3.6, 45), arrowprops=dict(arrowstyle="->"), fontsize=12)
a1.set(xlabel="K (number of clusters)", ylabel="WCSS", title="Elbow method", xticks=list(Ks))
a1.grid(alpha=0.3)
a2.plot(list(Ks)[1:], sil[1:], "o-", color="#2ca02c")
for k, s in zip(list(Ks)[1:], sil[1:]):
    a2.annotate(f"{s:.3f}", (k, s), xytext=(8, -4), textcoords="offset points")
a2.set(xlabel="K (number of clusters)", ylabel="average silhouette", title="Silhouette method (higher is better)",
       xticks=list(Ks)[1:])
a2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "05_elbow_silhouette.png", dpi=130)
plt.close(fig)

# 3. Per-point silhouette: slide's final clustering vs the converged one ------
slide_lab = np.array([0, 2, 1, 1, 1, 1, 2, 1])
true_lab = trace[-1][1]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, lab, title in [(axes[0], slide_lab, "Slide's 'final' clusters"),
                       (axes[1], true_lab, "Correct converged clusters")]:
    s = silhouette_samples(P, lab)
    ax.bar(NAMES, s, color=COLORS[lab], edgecolor="k")
    ax.axhline(s.mean(), ls="--", c="k")
    ax.set_title(f"{title}\nmean silhouette = {s.mean():.3f}")
    ax.axhline(0, c="grey", lw=0.8)
    ax.grid(alpha=0.3, axis="y")
axes[0].set_ylabel("silhouette s(i)")
fig.tight_layout()
fig.savefig(OUT / "05_silhouette_per_point.png", dpi=130)
plt.close(fig)

# 4. Four clustering families on two datasets --------------------------------
Xm, _ = make_moons(300, noise=0.06, random_state=0)
Xb, _ = make_blobs(300, centers=[[0, 0], [4, 0], [2, 3.5]], cluster_std=[0.4, 1.0, 0.6], random_state=1)
models = {
    "k-means (partition)": lambda X: KMeans(2 if X is Xm else 3, n_init=10, random_state=0).fit_predict(X),
    "GMM (model-based)": lambda X: GaussianMixture(2 if X is Xm else 3, random_state=0).fit(X).predict(X),
    "DBSCAN (density)": lambda X: DBSCAN(eps=0.2 if X is Xm else 0.5, min_samples=5).fit_predict(StandardScaler().fit_transform(X) if X is Xb else X),
    "Agglomerative, single link (hierarchy)": lambda X: AgglomerativeClustering(2 if X is Xm else 3, linkage="single").fit_predict(X),
}
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
for r, X in enumerate([Xm, Xb]):
    for c, (name, f) in enumerate(models.items()):
        lab = f(X)
        col = np.where(lab[:, None] == -1, "#bbbbbb", COLORS[lab % 5][:, None]).ravel()
        axes[r, c].scatter(X[:, 0], X[:, 1], c=col, s=12)
        axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        if r == 0:
            axes[r, c].set_title(name)
axes[0, 0].set_ylabel("two moons")
axes[1, 0].set_ylabel("three blobs, unequal spread")
fig.suptitle("Same data, four clustering families (grey = DBSCAN 'noise')")
fig.tight_layout()
fig.savefig(OUT / "05_clustering_families.png", dpi=110)
plt.close(fig)

# 5. Feature scaling matters -------------------------------------------------
rng = np.random.default_rng(0)
age = np.r_[rng.normal(25, 3, 60), rng.normal(55, 3, 60)]
income = rng.normal(60000, 15000, 120)
X = np.c_[age, income]
truth = np.r_[np.zeros(60, int), np.ones(60, int)]
raw = KMeans(2, n_init=10, random_state=0).fit_predict(X)
scaled = KMeans(2, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(X))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, lab, t in [(axes[0], raw, "k-means on raw features"), (axes[1], scaled, "k-means after StandardScaler")]:
    ax.scatter(age, income, c=COLORS[lab], s=15)
    ax.set(xlabel="age (years)", ylabel="income (₹)", title=t)
    ax.grid(alpha=0.3)
fig.suptitle("Two real age groups; without scaling, income (big numbers) dominates the distance")
fig.tight_layout()
fig.savefig(OUT / "05_scaling.png", dpi=120)
plt.close(fig)

print("WCSS", np.round(wcss, 3))
print("silhouette", np.round(sil, 3))
print("trace iterations", len(trace))
