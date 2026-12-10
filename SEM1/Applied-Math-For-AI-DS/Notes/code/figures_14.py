"""Figures for Note 14: random variables, PMFs and discrete distributions.

Run from anywhere:  python figures_14.py
Saves PNGs to ../images/14_*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy import stats

OUT = Path(__file__).resolve().parent.parent / "images"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def stem(ax, xs, ps, color="C0", label=None):
    ax.vlines(xs, 0, ps, color=color, lw=2.5, label=label)
    ax.plot(xs, ps, "o", color=color, ms=6)


# 1. The board's MCQ PMF (p. 28), with the value 1 shown as probability 0
fig, ax = plt.subplots(figsize=(7, 3.6))
xs = np.array([-4, -3, -2, -1, 0, 2])
ps = np.array([1, 2, 1, 2, 2, 1]) / 9
stem(ax, xs, ps)
ax.plot([1], [0], "o", color="C3", ms=7)
ax.annotate("score 1 is impossible:\np = 0", (1, 0), (0.6, 0.12), color="C3",
            arrowprops=dict(arrowstyle="->", color="C3"))
for x, p in zip(xs, ps):
    ax.text(x, p + 0.008, f"{round(p * 9)}/9", ha="center")
ax.set_xticks(range(-5, 3))
ax.set_ylim(0, 0.28)
ax.set_xlabel("score x")
ax.set_ylabel(r"$p_X(x) = P(X = x)$")
ax.set_title("PMF of the two-question MCQ score (all 9 outcomes equally likely)")
fig.tight_layout()
fig.savefig(OUT / "14_mcq_pmf.png", dpi=150)
plt.close(fig)

# 2. The five named distributions from the board
fig, axes = plt.subplots(1, 5, figsize=(17, 3.4))
ax = axes[0]
stem(ax, [0, 1], [0.7, 0.3])
ax.set_xticks([0, 1]); ax.set_title("Bernoulli(p = 0.3)")
ax = axes[1]
k = np.arange(0, 11)
stem(ax, k, stats.binom(10, 0.3).pmf(k), "C1")
ax.set_title("Binomial(n = 10, p = 0.3)")
ax = axes[2]
k = np.arange(1, 13)
stem(ax, k, stats.geom(0.3).pmf(k), "C2")
ax.set_title("Geometric(p = 0.3)")
ax = axes[3]
k = np.arange(1, 7)
stem(ax, k, np.full(6, 1 / 6), "C4")
ax.set_ylim(0, 0.3); ax.set_title("Equally likely, N = 6 (a die)")
ax = axes[4]
k = np.arange(0, 13)
stem(ax, k, stats.poisson(3).pmf(k), "C3")
ax.set_title(r"Poisson($\lambda$ = 3)")
for ax in axes:
    ax.set_xlabel("x")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
axes[0].set_ylabel("P(X = x)")
fig.tight_layout()
fig.savefig(OUT / "14_named_distributions.png", dpi=150)
plt.close(fig)

# 3. Binomial(n, 4/n) approaches Poisson(4) as n grows
fig, ax = plt.subplots(figsize=(8, 3.8))
k = np.arange(0, 13)
w = 0.2
for i, (n, c) in enumerate([(10, "C0"), (50, "C1"), (500, "C2")]):
    ax.bar(k + (i - 1.5) * w, stats.binom(n, 4 / n).pmf(k), width=w, color=c,
           label=f"Binomial(n = {n}, p = 4/{n})")
ax.bar(k + 1.5 * w, stats.poisson(4).pmf(k), width=w, color="k", label=r"Poisson($\lambda$ = 4)")
ax.set_xticks(k)
ax.set_xlabel("number of successes / arrivals")
ax.set_ylabel("probability")
ax.set_title("Many trials, each with a tiny chance: Binomial becomes Poisson")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "14_binomial_to_poisson.png", dpi=150)
plt.close(fig)

print("saved:", sorted(p.name for p in OUT.glob("14_*.png")))
