"""Figures for Note 06 (DBSCAN). Run from anywhere: python3 figures_06.py
Saves PNGs to ../images/06_*.png and prints the numbers quoted in the note."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.neighbors import NearestNeighbors

OUT = Path(__file__).resolve().parent.parent / "images"
OUT.mkdir(exist_ok=True)
NOISE = "#9a9a9a"
PAL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]


def colours(labels):
    return [NOISE if l < 0 else PAL[l % len(PAL)] for l in labels]


def scatter_labels(ax, X, labels, title):
    ax.scatter(X[:, 0], X[:, 1], c=colours(labels), s=14, edgecolor="none")
    n = len(set(labels)) - (1 if -1 in labels else 0)
    ax.set_title(f"{title}\nclusters = {n}, noise = {(labels == -1).sum()}", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


# ---------------------------------------------------------------- 1. K-means vs DBSCAN
rng = np.random.default_rng(0)
Xm, _ = make_moons(n_samples=300, noise=0.06, random_state=0)
out = rng.uniform(-1.5, 2.5, size=(15, 2))
X1 = np.vstack([Xm, out])
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X1)
db = DBSCAN(eps=0.2, min_samples=5).fit_predict(X1)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
scatter_labels(ax[0], X1, km, "K-means (K = 2)")
scatter_labels(ax[1], X1, db, "DBSCAN (eps = 0.2, MinPts = 5)")
fig.suptitle("Two moons + 15 random outliers (grey = noise)")
fig.tight_layout(); fig.savefig(OUT / "06_kmeans_vs_dbscan.png", dpi=120); plt.close(fig)
print("moons: DBSCAN clusters", len(set(db)) - (-1 in db), "noise", (db == -1).sum())

# ---------------------------------------------------------------- 2. worked example
P = {"A": (1, 1), "B": (1, 2), "C": (2, 1), "D": (2, 2), "E": (3, 2), "F": (4, 2),
     "G": (8, 8), "H": (8, 9), "I": (9, 8), "J": (9, 9), "K": (10, 9), "N": (5, 6)}
names = list(P); X2 = np.array([P[n] for n in names], float)
m = DBSCAN(eps=1.5, min_samples=4).fit(X2)
core = np.zeros(len(X2), bool); core[m.core_sample_indices_] = True
fig, ax = plt.subplots(figsize=(6.5, 6))
for i, n in enumerate(names):
    kind = "core" if core[i] else ("noise" if m.labels_[i] == -1 else "border")
    c = {"core": "#d62728", "border": "#f2b705", "noise": "#1f77b4"}[kind]
    ax.add_patch(plt.Circle(X2[i], 1.5, fill=False, ls="--", lw=0.7, color=c, alpha=0.6))
    ax.scatter(*X2[i], s=110, color=c, edgecolor="k", zorder=3)
    ax.annotate(n, X2[i], xytext=(6, 6), textcoords="offset points", fontsize=11)
for kind, c in [("core", "#d62728"), ("border", "#f2b705"), ("noise", "#1f77b4")]:
    ax.scatter([], [], color=c, edgecolor="k", s=80, label=kind)
ax.set_xlim(-0.5, 11.5); ax.set_ylim(-0.5, 10.5); ax.set_aspect("equal"); ax.grid(alpha=0.3)
ax.legend(loc="lower right"); ax.set_title("Worked example: eps = 1.5, MinPts = 4 (circle = eps-neighbourhood)")
fig.tight_layout(); fig.savefig(OUT / "06_worked_example.png", dpi=120); plt.close(fig)
print("worked example labels", dict(zip(names, m.labels_.tolist())))

# ---------------------------------------------------------------- 3. k-distance plot
X3, _ = make_blobs(n_samples=[150, 150, 150], centers=[[0, 0], [4, 4], [0, 5]],
                   cluster_std=0.5, random_state=1)
X3 = np.vstack([X3, np.random.default_rng(1).uniform(-3, 7, size=(30, 2))])
k = 5
d, _ = NearestNeighbors(n_neighbors=k).fit(X3).kneighbors(X3)   # includes the point itself
kd = np.sort(d[:, -1])
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(kd); ax[0].axhline(0.45, color="r", ls="--", label="elbow ~ 0.45 -> eps")
ax[0].set_xlabel("points sorted by distance"); ax[0].set_ylabel(f"distance to {k}th neighbour (incl. self)")
ax[0].set_title("k-distance plot (MinPts = 5)"); ax[0].legend()
lab = DBSCAN(eps=0.45, min_samples=k).fit_predict(X3)
scatter_labels(ax[1], X3, lab, "DBSCAN with eps = 0.45, MinPts = 5")
fig.tight_layout(); fig.savefig(OUT / "06_k_distance.png", dpi=120); plt.close(fig)
print("k-dist: clusters", len(set(lab)) - (-1 in lab), "noise", (lab == -1).sum())

# ---------------------------------------------------------------- 4. eps sensitivity
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for a, e in zip(ax, [0.15, 0.45, 1.5]):
    lab = DBSCAN(eps=e, min_samples=5).fit_predict(X3)
    scatter_labels(a, X3, lab, f"eps = {e}")
    print(f"eps={e}: clusters", len(set(lab)) - (-1 in lab), "noise", (lab == -1).sum())
fig.suptitle("Same data, MinPts = 5: too small / about right / too large")
fig.tight_layout(); fig.savefig(OUT / "06_eps_sensitivity.png", dpi=120); plt.close(fig)

# ---------------------------------------------------------------- 5. varying density
X5, _ = make_blobs(n_samples=[300, 100], centers=[[0, 0], [3.5, 0]], cluster_std=[0.3, 1.5],
                   random_state=3)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for a, e in zip(ax[:2], [0.2, 0.9]):
    lab = DBSCAN(eps=e, min_samples=5).fit_predict(X5)
    scatter_labels(a, X5, lab, f"DBSCAN eps = {e}")
    print(f"density eps={e}: clusters", len(set(lab)) - (-1 in lab), "noise", (lab == -1).sum())
lab = HDBSCAN(min_cluster_size=15, copy=True).fit_predict(X5)
scatter_labels(ax[2], X5, lab, "HDBSCAN (min_cluster_size = 15)")
print("HDBSCAN: clusters", len(set(lab)) - (-1 in lab), "noise", (lab == -1).sum())
fig.suptitle("One dense + one sparse cluster: no single eps suits both")
fig.tight_layout(); fig.savefig(OUT / "06_varying_density.png", dpi=120); plt.close(fig)
