"""Figures for Note 12 (Probability foundations). Run from anywhere:
    python figures_12.py
Saves PNGs to ../images/12_*.png
"""
from pathlib import Path
from itertools import product
from math import comb

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "images"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#a0aec0"


# 1. Long-run frequency: the proportion settles near the probability
def frequency_convergence():
    rng = np.random.default_rng(31102026)
    n = 5000
    coin = rng.integers(0, 2, n)          # 1 = heads
    die = rng.integers(1, 7, n)           # faces 1..6
    k = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(k, np.cumsum(coin) / k, color=BLUE, label="coin: proportion of heads")
    ax.plot(k, np.cumsum(die == 6) / k, color=ORANGE, label="die: proportion of sixes")
    ax.axhline(1 / 2, color=BLUE, ls="--", lw=1)
    ax.axhline(1 / 6, color=ORANGE, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("number of trials (log scale)")
    ax.set_ylabel("proportion so far")
    ax.set_title("Repeat an experiment many times: the proportion settles near 1/2 and 1/6")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "12_frequency_convergence.png", dpi=130)
    plt.close(fig)
    return coin[:10].tolist(), np.cumsum(coin)[[9, 99, 999, 4999]] / np.array([10, 100, 1000, 5000])


# 2. Set operations as Venn diagrams
def venn_operations():
    x, y = np.meshgrid(np.linspace(-2.2, 2.2, 400), np.linspace(-1.6, 1.6, 300))
    A = (x + 0.55) ** 2 + y ** 2 < 1
    B = (x - 0.55) ** 2 + y ** 2 < 1
    panels = [
        ("A ∪ B  (A or B)", A | B),
        ("A ∩ B  (A and B)", A & B),
        ("Aᶜ  (not A)", ~A),
        ("A ∩ Bᶜ  (A but not B)", A & ~B),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, (title, mask) in zip(axes, panels):
        img = np.ones(mask.shape + (3,))
        img[mask] = matplotlib.colors.to_rgb(BLUE)
        ax.imshow(img, extent=(-2.2, 2.2, -1.6, 1.6), alpha=0.55)
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(-0.55 + np.cos(t), np.sin(t), "k", lw=1.2)
        ax.plot(0.55 + np.cos(t), np.sin(t), "k", lw=1.2)
        ax.add_patch(plt.Rectangle((-2.2, -1.6), 4.4, 3.2, fill=False, lw=1.5))
        ax.text(-1.2, 0.0, "A", fontsize=13, ha="center", va="center")
        ax.text(1.2, 0.0, "B", fontsize=13, ha="center", va="center")
        ax.text(-2.05, 1.35, "Ω", fontsize=13)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.text(0.5, 0.03, "Shaded = the event. The rectangle is the sample space Ω.", ha="center", fontsize=10)
    fig.savefig(OUT / "12_venn_operations.png", dpi=130)
    plt.close(fig)


# 3. Number of subsets by size (n = 4 and n = 6)
def subsets_by_size():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, n in zip(axes, (4, 6)):
        counts = [comb(n, k) for k in range(n + 1)]
        bars = ax.bar(range(n + 1), counts, color=BLUE)
        ax.bar_label(bars)
        ax.set_xticks(range(n + 1))
        ax.set_xlabel("size of the subset (number of elements)")
        ax.set_ylabel("how many subsets")
        ax.set_title(f"n = {n}: total = {sum(counts)} = 2^{n}")
        ax.set_ylim(0, max(counts) * 1.2)
    fig.tight_layout()
    fig.savefig(OUT / "12_subsets_by_size.png", dpi=130)
    plt.close(fig)


# 4. Two dice: 36 equally likely outcomes, sum = 7 highlighted
def two_dice_grid():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    for a, b in product(range(1, 7), repeat=2):
        s = a + b
        ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1,
                                   color=ORANGE if s == 7 else "white", ec="k", alpha=0.7))
        ax.text(b, a, str(s), ha="center", va="center")
    ax.set_xlim(0.5, 6.5); ax.set_ylim(6.5, 0.5)
    ax.set_xticks(range(1, 7)); ax.set_yticks(range(1, 7))
    ax.set_xlabel("second die"); ax.set_ylabel("first die")
    ax.set_title("36 outcomes; sum shown. Sum = 7: 6 cells")
    ax.set_aspect("equal")
    ax = axes[1]
    sums = [a + b for a, b in product(range(1, 7), repeat=2)]
    vals = list(range(2, 13))
    cnt = [sums.count(v) for v in vals]
    bars = ax.bar(vals, cnt, color=[ORANGE if v == 7 else BLUE for v in vals])
    ax.bar_label(bars, labels=[f"{c}/36" for c in cnt], fontsize=8)
    ax.set_xticks(vals)
    ax.set_xlabel("sum of the two dice")
    ax.set_ylabel("number of the 36 outcomes")
    ax.set_title("The 11 sums are NOT equally likely")
    ax.set_ylim(0, 7.2)
    fig.tight_layout()
    fig.savefig(OUT / "12_two_dice.png", dpi=130)
    plt.close(fig)


# 5. Inclusion-exclusion on the die: E = even, G = at least 4
def inclusion_exclusion():
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    t = np.linspace(0, 2 * np.pi, 200)
    ax.fill(-0.6 + np.cos(t), np.sin(t), color=BLUE, alpha=0.3)
    ax.fill(0.6 + np.cos(t), np.sin(t), color=ORANGE, alpha=0.3)
    ax.plot(-0.6 + np.cos(t), np.sin(t), color=BLUE)
    ax.plot(0.6 + np.cos(t), np.sin(t), color=ORANGE)
    ax.add_patch(plt.Rectangle((-2.3, -1.5), 4.6, 3.2, fill=False))
    ax.text(-1.2, 0.0, "2", fontsize=16, ha="center", va="center")
    ax.text(0.0, 0.25, "4", fontsize=16, ha="center", va="center")
    ax.text(0.0, -0.25, "6", fontsize=16, ha="center", va="center")
    ax.text(1.2, 0.0, "5", fontsize=16, ha="center", va="center")
    ax.text(-1.9, -1.2, "1", fontsize=16)
    ax.text(1.9, -1.2, "3", fontsize=16)
    ax.text(-1.3, 1.3, "E = even = {2,4,6}", color=BLUE, ha="center")
    ax.text(1.3, 1.3, "G = at least 4 = {4,5,6}", color=ORANGE, ha="center")
    ax.text(-2.2, -1.35, "Ω", fontsize=13)
    ax.set_title("P(E ∪ G) = 3/6 + 3/6 − 2/6 = 4/6\nthe overlap {4, 6} was counted twice, so subtract it once")
    ax.set_xlim(-2.4, 2.4); ax.set_ylim(-1.6, 1.8)
    ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "12_inclusion_exclusion.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    first10, props = frequency_convergence()
    print("first 10 tosses (1=H):", first10)
    print("proportion of heads after 10, 100, 1000, 5000:", np.round(props, 4).tolist())
    venn_operations()
    subsets_by_size()
    two_dice_grid()
    inclusion_exclusion()
    print("saved:", sorted(p.name for p in OUT.glob("12_*.png")))
