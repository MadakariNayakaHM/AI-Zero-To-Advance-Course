"""Figures for Note 13 (Conditional Probability, Independence & Bayes' Theorem).

Run from this folder:  python figures_13.py
Figures are written to ../images/ with the prefix 13_.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "font.size": 10})
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close()
    print("saved", name)


# ------------------------------------------------ 1. shrinking intervals -> zero probability
def shrinking_intervals():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.plot([0, 1], [1, 1], color=GREY, lw=2)
    ax.plot([-0.2, 0], [0, 0], color=GREY, lw=2)
    ax.plot([1, 1.2], [0, 0], color=GREY, lw=2)
    widths = [0.4, 0.2, 0.08, 0.02]
    shades = ["#cfe0f6", "#9cc0ec", "#5f9ae0", BLUE]
    for w, c in zip(widths, shades):
        ax.fill_between([0.5 - w / 2, 0.5 + w / 2], 0, 1, color=c, alpha=0.9)
    ax.plot([0.5], [0], "o", color=ORANGE, ms=7)
    ax.annotate("the single point x = 0.5\narea = 0", xy=(0.5, 0), xytext=(0.62, 0.35),
                color=ORANGE, arrowprops=dict(arrowstyle="->", color=ORANGE))
    ax.set_xlim(-0.2, 1.2); ax.set_ylim(0, 1.25)
    ax.set_xlabel("x"); ax.set_ylabel("density")
    ax.set_title("Uniform on [0, 1]: P(interval) = its width")

    ax = axes[1]
    w = np.logspace(0, -4, 50)
    ax.loglog(w, w, color=BLUE, lw=2)
    for v in [1, 0.1, 0.01, 0.001]:
        ax.plot(v, v, "o", color=ORANGE)
        ax.text(v * 1.2, v * 0.6, f"{v:g}", color=ORANGE)
    ax.invert_xaxis()
    ax.set_xlabel("width of the interval around 0.5 (shrinking →)")
    ax.set_ylabel("probability")
    ax.set_title("Probability → 0, yet x = 0.5 can still happen")
    save("13_shrinking_intervals.png")


# ------------------------------------------------ 2. conditioning = new sample space (two dice)
def conditioning_two_dice():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for k, ax in enumerate(axes):
        for i in range(1, 7):          # first die
            for j in range(1, 7):      # second die
                inB = i == 3
                inA = i + j == 8
                if k == 0:
                    face = ORANGE if inA else "white"
                else:
                    face = (ORANGE if inA else "#cfe0f6") if inB else "#eeeeee"
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=face, edgecolor=GREY))
                ax.text(j, i, f"{i},{j}", ha="center", va="center", fontsize=8,
                        color="black" if (k == 0 or inB) else "#aaaaaa")
        ax.set_xlim(0.5, 6.5); ax.set_ylim(6.5, 0.5); ax.set_aspect("equal")
        ax.set_xticks(range(1, 7)); ax.set_yticks(range(1, 7))
        ax.set_xlabel("second die"); ax.set_ylabel("first die")
    axes[0].set_title("Before: Ω has 36 outcomes\nA = 'sum is 8' (orange): P(A) = 5/36")
    axes[1].set_title("After learning B = 'first die is 3':\nnew Ω = row 3 (6 outcomes), P(A | B) = 1/6")
    save("13_conditioning_two_dice.png")


# ------------------------------------------------ 3. late to office: prior vs posterior
def late_prior_posterior():
    names = ["R0\nnormal\nmorning", "R1\nwoke\nlate", "R2\nbreak-\nfast", "R3\nweather",
             "R4\nvehicle", "R5\ngadgets", "R6\ntraffic", "R7\nother"]
    prior = np.array([0.55, 0.10, 0.05, 0.06, 0.03, 0.04, 0.12, 0.05])
    lik = np.array([0.02, 0.70, 0.30, 0.50, 0.80, 0.60, 0.45, 0.25])
    joint = prior * lik
    post = joint / joint.sum()
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - 0.2, prior, 0.4, color=GREY, label="prior P(Rᵢ)  (before you know you were late)")
    ax.bar(x + 0.2, post, 0.4, color=ORANGE, label="posterior P(Rᵢ | L)  (after you know you were late)")
    for xi, p, q in zip(x, prior, post):
        ax.text(xi - 0.2, p + 0.01, f"{p:.2f}", ha="center", fontsize=8)
        ax.text(xi + 0.2, q + 0.01, f"{q:.3f}", ha="center", fontsize=8, color=ORANGE)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("probability"); ax.set_ylim(0, 0.62)
    ax.set_title(f"Bayes' theorem on the 'late to office' example (illustrative numbers), P(L) = {joint.sum():.4f}")
    ax.legend(frameon=False)
    save("13_late_prior_posterior.png")


# ------------------------------------------------ 4. base-rate effect in a medical test
def base_rate():
    prev = np.logspace(-4, 0, 400)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for sens, fpr, c in [(0.99, 0.05, BLUE), (0.99, 0.01, AQUA)]:
        post = sens * prev / (sens * prev + fpr * (1 - prev))
        ax.semilogx(prev, post, color=c, lw=2, label=f"sensitivity {sens}, false-positive rate {fpr}")
    p = 0.01
    q = 0.99 * p / (0.99 * p + 0.05 * (1 - p))
    ax.plot(p, q, "o", color=ORANGE)
    ax.annotate(f"prevalence 1% → P(disease | +) = {q:.3f}", xy=(p, q), xytext=(1.3e-4, 0.55),
                color=ORANGE, arrowprops=dict(arrowstyle="->", color=ORANGE))
    ax.set_xlabel("prior P(disease)  (prevalence, log scale)")
    ax.set_ylabel("posterior P(disease | test +)")
    ax.set_title("The same test means very different things for rare and common diseases")
    ax.legend(frameon=False, loc="lower right")
    save("13_base_rate.png")


if __name__ == "__main__":
    shrinking_intervals()
    conditioning_two_dice()
    late_prior_posterior()
    base_rate()
