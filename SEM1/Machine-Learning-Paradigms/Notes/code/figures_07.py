"""Figures and checked numbers for Note 07 (Semi-Supervised Learning).
Run from anywhere:  python3 figures_07.py
Saves PNGs to ../images/07_*.png and prints every number quoted in the note."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier

OUT = Path(__file__).resolve().parent.parent / "images"
OUT.mkdir(exist_ok=True)
np.set_printoptions(precision=3, suppress=True)

# ---------------------------------------------------------------- 1. slide graph
W = np.array([[1, .9, .4, 0, 0],
              [.9, 1, .5, 0, 0],
              [.4, .5, 1, .7, .3],
              [0, 0, .7, 1, .8],
              [0, 0, .3, .8, 1]])
names = list("ABCDE")
d = W.sum(1)
S = W / d[:, None]
Y = np.array([[0, 1], [1, 0], [0, 0], [0, 0], [0, 0]], float)  # A = class 1, B = class 0
alpha = 0.9
print("degrees", d)
print("S =\n", S)

F, hist = Y.copy(), [Y.copy()]
for t in range(1, 200):
    Fn = alpha * S @ F + (1 - alpha) * Y
    hist.append(Fn)
    if np.abs(Fn - F).max() < 1e-4:
        F = Fn
        break
    F = Fn
print("F(1) =\n", hist[1])
print("F(2) =\n", hist[2])
print(f"converged after {len(hist)-1} iterations (max change < 1e-4)")
print("F(final) =\n", F, "\nrow-normalised =\n", F / F.sum(1, keepdims=True))
print("closed form (1-a)(I-aS)^-1 Y =\n", np.linalg.solve(np.eye(5) - alpha * S, (1 - alpha) * Y))

Fc = Y.copy()
for _ in range(2000):
    Fc = S @ Fc
    Fc[:2] = Y[:2]
print("hard-clamped =\n", Fc)
with np.printoptions(precision=5):
    print("closed form, 5 decimals =\n", np.linalg.solve(np.eye(5) - alpha * S, (1 - alpha) * Y))

fig, ax = plt.subplots(figsize=(7, 3.6))
for i, c in zip([2, 3, 4], ["tab:purple", "tab:green", "tab:orange"]):
    share = [h[i, 1] / h[i].sum() if h[i].sum() > 0 else np.nan for h in hist]
    ax.plot(range(len(hist)), share, "o-", ms=3, color=c, label=f"node {names[i]}")
ax.axhline(0.5, color="grey", ls="--", lw=1)
ax.text(len(hist) - 1, 0.505, "above 0.5: class 1 (A's label)", ha="right", va="bottom", fontsize=8)
ax.text(len(hist) - 1, 0.40, "below 0.5: class 0 (B's label)", ha="right", va="bottom", fontsize=8)
ax.set_xticks(range(0, len(hist), 2))
ax.set_xlabel("iteration t")
ax.set_ylabel("share of score for class 1")
ax.set_title("Label propagation on the slide graph (alpha = 0.9)")
ax.set_ylim(0.38, 0.62)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "07_label_propagation_iterations.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 2. two moons
X, y = make_moons(n_samples=300, noise=0.08, random_state=0)
rng = np.random.default_rng(1)
lab = np.concatenate([rng.choice(np.where(y == k)[0], 3, replace=False) for k in (0, 1)])
y_semi = np.full_like(y, -1)
y_semi[lab] = y[lab]
unl = y_semi == -1

sup = KNeighborsClassifier(n_neighbors=3).fit(X[lab], y[lab])
ls = LabelSpreading(kernel="rbf", gamma=20, alpha=0.9, max_iter=1000).fit(X, y_semi)
st = SelfTrainingClassifier(KNeighborsClassifier(n_neighbors=3), threshold=0.9).fit(X, y_semi)
print("self-training rounds:", st.n_iter_, "| pseudo-labels added per round:",
      np.bincount(st.labeled_iter_[st.labeled_iter_ > 0])[1:], "| never labeled:", (st.labeled_iter_ == -1).sum())
print("wrong pseudo-labels per round:",
      [int((st.transduction_[st.labeled_iter_ == r] != y[st.labeled_iter_ == r]).sum())
       for r in range(1, st.labeled_iter_.max() + 1)])
acc = {
    "supervised only (6 labels, 3-NN)": (sup.predict(X[unl]) == y[unl]).mean(),
    "self-training (3-NN, threshold 0.9)": (st.predict(X[unl]) == y[unl]).mean(),
    "label spreading (RBF graph, gamma 20, alpha 0.9)": (ls.transduction_[unl] == y[unl]).mean(),
}
for k, v in acc.items():
    print(f"{k}: accuracy on the 294 unlabeled points = {v:.3f}")

xx, yy = np.meshgrid(np.linspace(-1.5, 2.5, 300), np.linspace(-1, 1.5, 250))
grid = np.c_[xx.ravel(), yy.ravel()]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
for ax, (title, model) in zip(axes, [("Supervised only (6 labels)", sup),
                                     ("Self-training", st),
                                     ("Label spreading", ls)]):
    Z = model.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.18, cmap="coolwarm")
    ax.contour(xx, yy, Z, levels=[0.5], colors="k", linewidths=1)
    ax.scatter(X[unl, 0], X[unl, 1], c="lightgrey", s=10, label="unlabeled")
    ax.scatter(X[lab, 0], X[lab, 1], c=y[lab], cmap="coolwarm", s=90, edgecolor="k",
               label="labeled")
    key = [k for k in acc if k.split()[0].lower() == title.split()[0].lower()][0]
    ax.set_title(f"{title}\naccuracy on unlabeled = {acc[key]:.3f}")
    ax.set_xticks([]); ax.set_yticks([])
axes[0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "07_two_moons_ssl.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- 3. assumptions
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
ax = axes[0]
pts = np.array([0, 1, 2, 3.0]); ax.scatter(pts, np.zeros(4), s=200,
                                            c=["tab:blue", "lightgrey", "lightgrey", "lightgrey"],
                                            edgecolor="k")
for a_, b_ in zip(pts[:-1], pts[1:]):
    ax.annotate("", xy=(b_ - .12, 0), xytext=(a_ + .12, 0), arrowprops=dict(arrowstyle="->"))
for p_, n_ in zip(pts, ["x1 (labeled)", "x2", "x3", "x4"]):
    ax.text(p_, .12, n_, ha="center")
ax.set_ylim(-.5, .5); ax.axis("off"); ax.set_title("Smoothness: labels travel step by step")
ax = axes[1]
r = np.random.default_rng(0)
A = r.normal([0, 0], .4, (40, 2)); B = r.normal([3, 0], .4, (40, 2))
ax.scatter(*A.T, s=12, c="tab:blue"); ax.scatter(*B.T, s=12, c="tab:red")
ax.axvline(1.5, color="k", ls="--"); ax.text(0.5, 1.02, "boundary in the empty gap", fontsize=8, transform=ax.transAxes, ha="center", va="bottom")
ax.set_title("Cluster / low-density separation\n"); ax.set_xticks([]); ax.set_yticks([])
ax = axes[2]
t = np.linspace(0, 3 * np.pi, 300)
ax.plot(t * np.cos(t), t * np.sin(t), color="grey", lw=.8)
ts = np.linspace(.5, 3 * np.pi, 40)
ax.scatter(ts * np.cos(ts), ts * np.sin(ts), c=(ts > 1.6 * np.pi), cmap="coolwarm", s=18)
ax.set_title("Manifold: a 1-D curve living in 2-D"); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(OUT / "07_assumptions.png", dpi=120)
plt.close(fig)
print("saved figures to", OUT)
