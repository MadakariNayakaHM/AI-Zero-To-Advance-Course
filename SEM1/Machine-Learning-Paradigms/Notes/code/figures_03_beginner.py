"""Beginner figures for Note 03 (regression).

Run from this folder:  python figures_03_beginner.py
Figures are written to ../images/ (new names only; make_figures.py owns the older 0N_*.png files).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

# Slide dataset: word count (X) -> votes (Y)
X = np.array([7, 8, 4, 7, 5], dtype=float)
Y = np.array([3, 15, 5, 20, 4], dtype=float)
m_ols = ((X - X.mean()) * (Y - Y.mean())).sum() / ((X - X.mean()) ** 2).sum()
c_ols = Y.mean() - m_ols * X.mean()


def mse(m, c):
    return np.mean((Y - (m * X + c)) ** 2)


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close()
    print("saved", name)


# 1. The three lines of slide 14 plus the true OLS line, each with its residuals and MSE
lines = [
    (2.0, 0.0, "Slide line 1: Y = 2X"),
    (3.5, -5.0, "Slide line 2: Y = 3.5X - 5"),
    (4.41, -18.0, "Slide line 3: Y = 4.41X - 18"),
    (m_ols, c_ols, f"True OLS: Y = {m_ols:.2f}X {c_ols:+.2f}"),
]
xs = np.linspace(3.5, 8.5, 50)
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
for ax, (m, c, title) in zip(axes, lines):
    ax.scatter(X, Y, s=45, zorder=3, c="C0")
    ax.plot(xs, m * xs + c, c="C3" if "OLS" not in title else "C2", lw=2)
    for xi, yi in zip(X, Y):
        ax.plot([xi, xi], [yi, m * xi + c], c="gray", alpha=0.6, lw=1)
    ax.set_title(f"{title}\nMSE = {mse(m, c):.2f}", fontsize=9)
    ax.set_xlabel("Word count (X)")
axes[0].set_ylabel("Votes (Y)")
save("03_beginner_four_lines.png")

# 2. Gradient descent on a one-parameter bowl G(theta) = (theta - 3)^2 with three learning rates
def G(t):
    return (t - 3) ** 2


ts = np.linspace(-5, 11, 200)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, a, title in zip(axes, [0.1, 0.9, 1.1], ["alpha = 0.1: small, steady steps",
                                                  "alpha = 0.9: zig-zags but still converges",
                                                  "alpha = 1.1: overshoots more each time (diverges)"]):
    t, path = 0.0, [0.0]
    for _ in range(5):
        t = t - a * 2 * (t - 3)
        path.append(t)
    path = np.array(path)
    ax.plot(ts, G(ts), c="gray")
    ax.plot(path, G(path), "o-", c="C3", ms=5)
    for k, p in enumerate(path[:4]):
        ax.annotate(str(k), (p, G(p)), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("theta")
    ax.set_ylim(-2, 50)
axes[0].set_ylabel("G(theta) = (theta - 3)^2")
save("03_beginner_gd_steps.png")
