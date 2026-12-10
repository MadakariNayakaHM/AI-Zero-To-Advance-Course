"""Figures for Note 08 (Active Learning). Run from anywhere: python3 figures_08.py
Saves PNGs to ../images/08_*.png and prints the numbers quoted in the note."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent.parent / "images"
OUT.mkdir(exist_ok=True)


# ---------------------------------------------------------------- 1. uncertainty measures (binary)
def fig_measures():
    p = np.linspace(0.001, 0.999, 500)
    lc = 1 - np.maximum(p, 1 - p)
    margin = np.abs(p - (1 - p))
    ent = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(p, lc, label="least-confidence score  1 − max P")
    ax.plot(p, 1 - margin, label="1 − margin  (higher = more uncertain)")
    ax.plot(p, ent, label="entropy (bits)")
    ax.axvline(0.5, color="grey", ls=":", lw=1)
    ax.set_xlabel("P(hate | x)")
    ax.set_ylabel("uncertainty")
    ax.set_title("Two classes: all three measures peak at P = 0.5")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "08_uncertainty_measures.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 2. query synthesis (slide 14)
def fig_synthesis():
    rng = np.random.default_rng(0)
    x1 = np.linspace(0, 5.6, 50)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(x1, -0.78 * x1 + 4.4, "r--", label="boundary  0.78·x1 + x2 − 4.4 = 0")
    a = rng.normal([1.2, 1.0], 0.35, size=(8, 2))
    b = rng.normal([4.0, 3.6], 0.35, size=(8, 2))
    ax.scatter(*a.T, marker="o", c="tab:blue", label="labeled class A")
    ax.scatter(*b.T, marker="s", c="tab:green", label="labeled class B")
    pts = np.array([[2.7, 2.00], [3.2, 1.70], [3.0, 2.20]])
    ax.scatter(*pts.T, marker="*", s=180, c="tab:orange", edgecolor="k", label="synthesised queries (slide 14)")
    offsets = [(-62, -4), (8, -10), (8, 4)]           # keep the three labels apart
    for (u, v), off in zip(pts, offsets):
        ax.annotate(f"({u}, {v:.2f})", (u, v), textcoords="offset points", xytext=off, fontsize=8)
    ax.set_xlabel("feature 1 (x1)")
    ax.set_ylabel("feature 2 (x2)")
    ax.set_xlim(0, 5.6)
    ax.set_ylim(0, 5)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Query synthesis: invent points right next to the boundary")
    fig.tight_layout()
    fig.savefig(OUT / "08_query_synthesis.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 3. pool-based AL vs random (digits)
def score(proba, kind):
    s = np.sort(proba, axis=1)[:, ::-1]
    if kind == "least confidence":
        return 1 - s[:, 0]
    if kind == "margin":
        return -(s[:, 0] - s[:, 1])
    if kind == "entropy":
        return -(proba * np.log(proba + 1e-12)).sum(1)
    raise ValueError(kind)


def run(strategy, seed, X_pool, y_pool, X_test, y_test, seed_size=20, batch=10, rounds=30):
    rng = np.random.default_rng(seed)
    labeled = list(rng.choice(len(X_pool), seed_size, replace=False))
    accs, sizes = [], []
    for _ in range(rounds + 1):
        clf = LogisticRegression(max_iter=2000).fit(X_pool[labeled], y_pool[labeled])
        accs.append(clf.score(X_test, y_test))
        sizes.append(len(labeled))
        unl = np.setdiff1d(np.arange(len(X_pool)), labeled)
        if strategy == "random":
            pick = rng.choice(unl, batch, replace=False)
        else:
            sc = score(clf.predict_proba(X_pool[unl]), strategy)
            pick = unl[np.argsort(-sc)[:batch]]
        labeled += list(pick)
    return np.array(sizes), np.array(accs)


def fig_curves():
    X, y = load_digits(return_X_y=True)
    X_pool, X_test, y_pool, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    sc = StandardScaler().fit(X_pool)
    X_pool, X_test = sc.transform(X_pool), sc.transform(X_test)
    full = LogisticRegression(max_iter=2000).fit(X_pool, y_pool).score(X_test, y_test)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    results = {}
    for strat in ["random", "least confidence", "margin", "entropy"]:
        curves = [run(strat, s, X_pool, y_pool, X_test, y_test) for s in range(5)]
        sizes = curves[0][0]
        mean = np.mean([c[1] for c in curves], axis=0)
        results[strat] = (sizes, mean)
        ax.plot(sizes, mean, label=strat, ls="--" if strat == "random" else "-")
    ax.axhline(full, color="k", lw=0.8, ls=":", label=f"all {len(y_pool)} labels ({full:.3f})")
    ax.set_xlabel("number of labeled images")
    ax.set_ylabel("test accuracy (mean of 5 runs)")
    ax.set_title("Pool-based active learning on handwritten digits")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "08_al_vs_random.png", dpi=130)
    plt.close(fig)
    print(f"pool size {len(y_pool)}, test size {len(y_test)}, full-label accuracy {full:.3f}")
    for strat, (sizes, mean) in results.items():
        print(f"{strat:17s}", " ".join(f"{n}:{a:.3f}" for n, a in zip(sizes, mean) if n in (20, 60, 120, 200, 320)))


if __name__ == "__main__":
    fig_measures()
    fig_synthesis()
    fig_curves()
