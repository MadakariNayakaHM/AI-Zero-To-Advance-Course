"""Beginner figures for Note 04 (classification). Writes ../images/04_beginner_*.png.

Complements figures_04.py (which writes ../images/04_clf_*.png).
Run from this folder:  python figures_04_beginner.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#52514e"
sig = lambda z: 1 / (1 + np.exp(-z))


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close()
    print("saved", name)


# 1. The sigmoid, and the slide-14 model on the 13-point word-count data
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
ax = axes[0]
z = np.linspace(-7, 7, 400)
ax.plot(z, sig(z), color=BLUE, lw=2)
ax.axhline(0.5, color="k", lw=0.8, ls=":")
ax.axvline(0, color="k", lw=0.8, ls=":")
for zz in (-2, 0, 2):
    ax.plot(zz, sig(zz), "o", color=BLUE, ms=8, mec="white")
    ax.annotate(f"g({zz}) = {sig(zz):.3f}", (zz, sig(zz)), textcoords="offset points",
                xytext=(8, -14 if zz > 0 else 6), fontsize=9)
ax.set_xlabel("z  (the linear score w·x + b)")
ax.set_ylabel("g(z)")
ax.set_title("Sigmoid: any number in, a value in (0, 1) out")
ax.set_ylim(-0.05, 1.05)

ax = axes[1]
x0 = np.array([2, 3, 5, 1, 4, 6])
x1 = np.array([26, 27, 28, 29, 30, 31, 32])
w, b = 1.9292, -30.8841
grid = np.linspace(0, 34, 500)
ax.plot(grid, sig(w * grid + b), color=GREY, lw=2, label="P(y = 1) from the slide's weights")
ax.scatter(x0, np.zeros_like(x0), color=BLUE, s=45, zorder=3, ec="white", label="label 0 (low quality)")
ax.scatter(x1, np.ones_like(x1), color=ORANGE, s=45, zorder=3, ec="white", label="label 1 (high quality)")
ax.axhline(0.5, color="k", lw=0.8, ls=":")
bnd = -b / w
ax.axvline(bnd, color="k", lw=0.8, ls="--")
ax.annotate(f"boundary x = {bnd:.2f}", (bnd, 0.25), textcoords="offset points", xytext=(6, 0), fontsize=9)
p17 = sig(w * 17 + b)
ax.plot(17, p17, "o", color=GREY, ms=8, mec="white", zorder=4)
ax.annotate(f"x = 17: P = {p17:.3f}", (17, p17), textcoords="offset points", xytext=(8, -16), fontsize=9)
ax.set_xlabel("word count")
ax.set_ylabel("P(high quality)")
ax.set_title("Logistic regression on the slide-14 data")
ax.legend(loc="center right", fontsize=8)
save("04_beginner_sigmoid.png")

# 2. Log loss for each label
f = np.linspace(0.005, 0.995, 400)
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(f, -np.log(f), color=ORANGE, lw=2, label="true label y = 1:  loss = −log f")
ax.plot(f, -np.log(1 - f), color=BLUE, lw=2, label="true label y = 0:  loss = −log(1 − f)")
for ff in (0.1, 0.5, 0.9):
    ax.plot(ff, -np.log(ff), "o", color=ORANGE, ms=7, mec="white")
    ax.plot(ff, -np.log(1 - ff), "o", color=BLUE, ms=7, mec="white")
ax.annotate("f = 0.1, y = 1: 2.303\n(confident and wrong)", (0.1, -np.log(0.1)), textcoords="offset points",
            xytext=(10, 4), fontsize=8)
ax.annotate("f = 0.5: 0.693 either way", (0.5, np.log(2)), textcoords="offset points", xytext=(-10, 14),
            fontsize=8, ha="center")
ax.annotate("f = 0.9, y = 1: 0.105", (0.9, -np.log(0.9)), textcoords="offset points", xytext=(-40, 14), fontsize=8)
ax.set_xlabel("predicted probability f = P(y = 1)")
ax.set_ylabel("loss for one sample")
ax.set_title("Log loss: near 0 when right, huge when confidently wrong")
ax.set_ylim(0, 5)
ax.legend(loc="upper center", fontsize=8)
save("04_beginner_logloss.png")
