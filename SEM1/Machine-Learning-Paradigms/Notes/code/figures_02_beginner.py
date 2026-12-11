"""Beginner figures for Note 02 (the ML pipeline, hands-on).

Run from this folder:  python figures_02_beginner.py
Figures are written to ../images/02_*.png (new names; figures_02.py makes the deep-dive ones).

1. 02_class_demo_boundary.png  - the class demo: 5 train + 5 test reviews, logistic-regression regions
2. 02_pearson_examples.png     - what r = +1, -0.9, 0 and "r = 0 but y = x^2" look like
3. 02_iris_tsne.png            - iris (4-D) drawn in 2-D with t-SNE, same settings as the class Colab
4. 02_kfold.png                - train/test split vs 5-fold cross-validation, as coloured blocks
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close()
    print("saved", name)


# 1. Class demo decision boundary --------------------------------------------------
# (word_count, verb_count) of the class reviews. word_count = len(text.split());
# verb_count = tokens whose NLTK 3.10 POS tag starts with "VB" (see Note 02, Sections 4 and 7).
X_train = np.array([[7, 1], [7, 3], [4, 1], [6, 1], [5, 0]])
y_train = np.array([0, 1, 0, 1, 0])
X_test = np.array([[7, 2], [5, 1], [7, 3], [7, 1], [5, 2]])
y_test = np.array([0, 1, 0, 1, 0])
model = LogisticRegression().fit(X_train, y_train)
print("weights", model.coef_.round(3), "bias", model.intercept_.round(3))
print("test predictions", model.predict(X_test))

xx, yy = np.meshgrid(np.linspace(2.5, 9, 300), np.linspace(-0.8, 4.2, 300))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.contourf(xx, yy, Z, alpha=0.18, cmap="coolwarm")
w, b = model.coef_[0], model.intercept_[0]
xs = np.linspace(2.5, 9, 50)
ax.plot(xs, -(w[0] * xs + b) / w[1], "k--", lw=1, label="boundary: P = 0.5")
cols = {0: "tab:blue", 1: "tab:red"}
for lab in (0, 1):
    m = y_train == lab
    ax.scatter(X_train[m, 0], X_train[m, 1], c=cols[lab], s=90, edgecolor="k",
               label=f"train, true {'positive' if lab else 'negative'}")
    m = y_test == lab
    ax.scatter(X_test[m, 0] + 0.08, X_test[m, 1] + 0.08, c=cols[lab], marker="X", s=110,
               label=f"test, true {'positive' if lab else 'negative'}")
ax.text(3.0, 3.6, "region predicted POSITIVE (1)", color="darkred")
ax.text(5.6, -0.55, "region predicted NEGATIVE (0)", color="navy")
ax.set(xlabel="word_count", ylabel="verb_count", xlim=(2.5, 9), ylim=(-0.8, 4.2),
       title="Class demo: 4 of 5 test reviews land in the wrong region")
ax.legend(fontsize=7, loc="upper right")
save("02_class_demo_boundary.png")

# 2. Pearson correlation examples ----------------------------------------------------
rng = np.random.default_rng(1)
x = rng.uniform(-3, 3, 60)
xs_sym = np.linspace(-3, 3, 61)          # symmetric x, so the parabola gives r = 0 exactly
cases = [
    ("perfect straight line, y = 2x + 1", x, 2 * x + 1),
    ("strong downward trend + noise", x, -x + rng.normal(0, 0.8, 60)),
    ("no pattern (pure noise)", x, rng.normal(0, 1, 60)),
    ("perfect curve y = x², yet r = 0", xs_sym, xs_sym ** 2),
]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, (title, xv, yv) in zip(axes, cases):
    rr = np.corrcoef(xv, yv)[0, 1]
    print(f"{title}: r = {rr:+.3f}")
    ax.scatter(xv, yv, s=14)
    ax.set_title(f"{title}\nPearson r = {rr:+.2f}", fontsize=9)
    ax.set_xlabel("x")
axes[0].set_ylabel("y")
save("02_pearson_examples.png")

# 3. Iris t-SNE (Colab settings: perplexity=30, learning_rate=200, random_state=42) ----------
iris = load_iris()
emb = TSNE(n_components=2, perplexity=30, learning_rate=200, random_state=42).fit_transform(iris.data)
fig, ax = plt.subplots(figsize=(6, 4.4))
for k, name in enumerate(iris.target_names):
    m = iris.target == k
    ax.scatter(emb[m, 0], emb[m, 1], s=22, label=name)
ax.set(title="Iris: 4 features squeezed into 2-D by t-SNE", xlabel="t-SNE feature 1",
       ylabel="t-SNE feature 2")
ax.legend()
save("02_iris_tsne.png")

# 4. Hold-out split vs 5-fold cross-validation ---------------------------------------------
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.grid(False)
ax.barh(6, 80, left=0, color="tab:blue", edgecolor="k")
ax.barh(6, 20, left=80, color="tab:orange", edgecolor="k")
ax.text(40, 6, "train 80%", ha="center", va="center", color="white")
ax.text(90, 6, "test 20%", ha="center", va="center")
for i in range(5):
    for j in range(5):
        ax.barh(4 - i, 20, left=20 * j, color="tab:orange" if i == j else "tab:blue", edgecolor="k")
    ax.text(101, 4 - i, f"round {i + 1}: score s{i + 1}", va="center", fontsize=8)
ax.set_yticks([6, 2])
ax.set_yticklabels(["one hold-out split", "5-fold CV"])
ax.set_xlim(0, 125)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel("% of the (training) data   (blue = used to fit, orange = used to score)")
ax.set_title("Each row is one model fit. In k-fold CV every sample is scored exactly once.")
save("02_kfold.png")
