"""Figures for Note 05 (Semantic Processing in NLP).

Run from anywhere:  python3 figures_05.py
Writes images/05_*.png next to this code/ folder.
Needs: numpy, matplotlib, nltk (with the 'wordnet' and 'brown' corpora).
"""
import os
import math

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nltk.corpus import wordnet as wn, brown

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "images")
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#222222", "#666666", "#dddddd"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(path, os.path.join(HERE, "..")))


def draw_tree(ax, pos, edges, labels=None, highlight=(), box_color="#eef4fc"):
    for a, b in edges:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.plot([x1, x2], [y1, y2], color=INK2, lw=1.4, zorder=1)
    for n, (x, y) in pos.items():
        fc = "#fde3d5" if n in highlight else box_color
        ec = ORANGE if n in highlight else BLUE
        ax.text(x, y, labels.get(n, n) if labels else n, ha="center", va="center", fontsize=10,
                color=INK, zorder=3,
                bbox=dict(boxstyle="round,pad=0.35", fc=fc, ec=ec, lw=1.3))
    ax.set_axis_off()


# ---------------------------------------------------------------- 1. slide-17 tree
def fig_path_tree():
    par = {"medium of exchange": "standard", "scale": "standard", "currency": "medium of exchange",
           "money": "medium of exchange", "coinage": "currency", "fund": "money", "budget": "fund",
           "coin": "coinage", "nickel": "coin", "dime": "coin", "Richter scale": "scale"}

    def anc(x):
        p = [x]
        while x in par:
            x = par[x]
            p.append(x)
        return p

    def edges_between(a, b):
        A, B = anc(a), anc(b)
        for i, x in enumerate(A):
            if x in B:
                return i + B.index(x)

    pos = {"standard": (4.5, 6), "medium of exchange": (3, 5), "scale": (6.6, 5),
           "currency": (1.9, 4), "money": (4.1, 4), "Richter scale": (6.6, 4),
           "coinage": (1.9, 3), "fund": (4.1, 3), "coin": (1.9, 2), "budget": (4.1, 2),
           "nickel": (1.2, 1), "dime": (2.6, 1)}
    fig, (ax, axt) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    draw_tree(ax, pos, [(c, p) for c, p in par.items()], highlight={"nickel"})
    ax.set_title("Toy IS-A hierarchy from slides 17 and 19\n(it is also a real WordNet 3.0 subtree)",
                 fontsize=10, color=INK, loc="left")
    pairs = [("nickel", "coin"), ("fund", "budget"), ("nickel", "dime"), ("nickel", "currency"),
             ("nickel", "money"), ("coinage", "Richter scale"), ("nickel", "Richter scale")]
    rows = []
    for a, b in pairs:
        e = edges_between(a, b)
        rows.append([f"{a} - {b}", str(e), str(e + 1), f"1/{e + 1} = {1 / (e + 1):.3f}"])
    axt.set_axis_off()
    t = axt.table(cellText=rows, colLabels=["pair", "edges", "pathlen", "sim_path"],
                  loc="center", cellLoc="left", colLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(9.5)
    t.scale(1, 1.55)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(weight="bold", color=INK)
    t.auto_set_column_width([0, 1, 2, 3])
    axt.set_title("pathlen = edges + 1\nsim_path = 1 / pathlen", fontsize=10, color=INK, loc="left")
    save(fig, "05_path_toy_tree.png")


# ---------------------------------------------------------------- 2. slide-21 IC tree
def fig_ic_tree():
    P = {"entity": 0.395, "inanimate-object": 0.167, "natural-object": 0.0163,
         "geological-formation": 0.00176, "natural-elevation": 0.000113, "shore": 0.0000836,
         "hill": 0.0000189, "coast": 0.0000216}
    pos = {"entity": (3, 6), "inanimate-object": (3, 5), "natural-object": (3, 4),
           "geological-formation": (3, 3), "natural-elevation": (1.6, 2), "shore": (4.4, 2),
           "hill": (1.6, 1), "coast": (4.4, 1)}
    labels = {k: f"{k}\nP = {v:g}\nIC = {-math.log2(v):.2f} bits" for k, v in P.items()}
    edges = [("entity", "inanimate-object"), ("inanimate-object", "natural-object"),
             ("natural-object", "geological-formation"), ("geological-formation", "natural-elevation"),
             ("geological-formation", "shore"), ("natural-elevation", "hill"), ("shore", "coast")]
    fig, ax = plt.subplots(figsize=(8, 7))
    draw_tree(ax, pos, edges, labels=labels, highlight={"geological-formation"})
    ax.set_xlim(0.4, 5.6)
    ax.set_ylim(0.4, 6.6)
    res = -math.log2(P["geological-formation"])
    lin = 2 * math.log(P["geological-formation"]) / (math.log(P["hill"]) + math.log(P["coast"]))
    ax.set_title("Slide 21's probabilities with IC = -log2 P(c). LCS(hill, coast) is highlighted.\n"
                 f"Resnik(hill, coast) = {res:.2f} bits     Lin(hill, coast) = {lin:.3f}",
                 fontsize=10.5, color=INK, loc="left")
    save(fig, "05_ic_tree.png")


# ---------------------------------------------------------------- 3. bass.n.03 two paths
def fig_bass_paths():
    paths = wn.synset("bass.n.03").hypernym_paths()
    nodes = []
    for p in paths:
        for s in p:
            if s not in nodes:
                nodes.append(s)
    long_p = max(paths, key=len)
    short_p = min(paths, key=len)
    pos = {}
    for i, s in enumerate(reversed(long_p)):
        pos[s] = (2.0, i)
    only_short = [s for s in short_p if s not in long_p]
    # place causal_agent beside the levels between physical_entity and person
    for s in only_short:
        pos[s] = (4.4, (pos[wn.synset("person.n.01")][1] + pos[wn.synset("physical_entity.n.01")][1]) / 2)
    edges = set()
    for p in paths:
        for a, b in zip(p[:-1], p[1:]):
            edges.add((a, b))
    fig, ax = plt.subplots(figsize=(7.5, 9))
    lab = {s: s.name() for s in nodes}
    draw_tree(ax, {lab[s]: xy for s, xy in pos.items()}, [(lab[a], lab[b]) for a, b in edges],
              highlight={"bass.n.03", "person.n.01"})
    ax.set_xlim(0.3, 5.6)
    ax.set_ylim(-0.7, len(long_p) - 0.3)
    ax.invert_yaxis()
    ax.set_title(f"bass.n.03 ('an adult male singer with the lowest voice') has {len(paths)} hypernym paths\n"
                 f"(lengths {len(long_p)} and {len(short_p)} synsets). Slide 16 shows only the longer one.",
                 fontsize=10, color=INK, loc="left")
    save(fig, "05_bass_hypernym_paths.png")


# ---------------------------------------------------------------- 4. term-document space
def fig_term_doc():
    docs = ["As You Like It", "Twelfth Night", "Julius Caesar", "Henry V"]
    words = ["battle", "soldier", "fool", "clown"]
    M = np.array([[1, 1, 8, 15], [2, 2, 12, 36], [37, 58, 1, 5], [6, 117, 0, 0]], float)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
    colors = [BLUE, AQUA, ORANGE, YELLOW]
    for j, d in enumerate(docs):
        x, y = M[0, j], M[2, j]
        a1.annotate("", xy=(x, y), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=colors[j], lw=2))
        a1.text(x + 1, y + 1.5, f"{d} ({x:g}, {y:g})", fontsize=9.5, color=INK)
    a1.set_xlim(0, 45)
    a1.set_ylim(0, 65)
    a1.set_xlabel("count of 'battle'")
    a1.set_ylabel("count of 'fool'")
    a1.grid(color=GRID, lw=0.8)
    a1.set_title("Each play as a vector (2 of its 4 dimensions)", fontsize=10.5, color=INK, loc="left")
    n = M / np.linalg.norm(M, axis=1, keepdims=True)
    C = n @ n.T
    im = a2.imshow(C, cmap="Blues", vmin=0, vmax=1)
    a2.set_xticks(range(4), words)
    a2.set_yticks(range(4), words)
    for i in range(4):
        for j in range(4):
            a2.text(j, i, f"{C[i, j]:.3f}", ha="center", va="center",
                    color="white" if C[i, j] > 0.6 else INK, fontsize=10)
    a2.spines[:].set_visible(False)
    fig.colorbar(im, ax=a2, fraction=0.046, pad=0.04, label="cosine")
    a2.set_title("Cosine between word rows (slides 30-31)", fontsize=10.5, color=INK, loc="left")
    save(fig, "05_term_doc_space.png")


# ---------------------------------------------------------------- 5. counts vs PPMI
def fig_ppmi():
    ctx = ["aardvark", "computer", "data", "pinch", "result", "sugar"]
    rows = ["apricot", "pineapple", "digital", "information"]
    T = np.array([[0, 0, 0, 1, 0, 1], [0, 0, 0, 1, 0, 1], [0, 2, 1, 0, 1, 0], [0, 1, 6, 0, 4, 0]], float)
    tot = T.sum()
    pw, pc = T.sum(1) / tot, T.sum(0) / tot
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log2((T / tot) / np.outer(pw, pc))
    ppmi = np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, A, title, fmt in [(axs[0], T, "Raw co-occurrence counts (slide 34), total = 19", "{:.0f}"),
                              (axs[1], ppmi, "PPMI = max(0, log2 P(w,c) / (P(w) P(c)))", "{:.2f}")]:
        im = ax.imshow(A, cmap="Blues", vmin=0, vmax=A.max())
        ax.set_xticks(range(6), ctx, rotation=30, ha="right")
        ax.set_yticks(range(4), rows)
        for i in range(4):
            for j in range(6):
                ax.text(j, i, fmt.format(A[i, j]), ha="center", va="center",
                        color="white" if A[i, j] > 0.6 * A.max() else INK, fontsize=10)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    save(fig, "05_ppmi_heatmap.png")


# ---------------------------------------------------------------- 6. measures compared
def fig_measures():
    ic = wn.ic(brown)  # NLTK defaults: add-1 smoothing, count split over a word's senses
    pairs = [("nickel.n.02", "coin.n.01"), ("nickel.n.02", "dime.n.01"), ("nickel.n.02", "currency.n.01"),
             ("nickel.n.02", "money.n.01"), ("coinage.n.01", "richter_scale.n.01"),
             ("hill.n.01", "coast.n.01")]
    names = ["nickel-coin", "nickel-dime", "nickel-currency", "nickel-money", "coinage-Richter", "hill-coast"]
    S = wn.synset
    path = [S(a).path_similarity(S(b)) for a, b in pairs]
    wup = [S(a).wup_similarity(S(b)) for a, b in pairs]
    lin = [S(a).lin_similarity(S(b), ic) for a, b in pairs]
    x = np.arange(len(pairs))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for k, (vals, lab, col) in enumerate([(path, "path", BLUE), (wup, "Wu-Palmer", ORANGE),
                                          (lin, "Lin (Brown IC)", AQUA)]):
        bars = ax.bar(x + (k - 1) * w, vals, w - 0.03, label=lab, color=col)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center",
                    fontsize=8, color=INK)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("similarity (0 to 1)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_title("Three WordNet 3.0 similarity measures on the slide pairs (NLTK)", fontsize=10.5,
                 color=INK, loc="left")
    save(fig, "05_similarity_measures.png")


if __name__ == "__main__":
    fig_path_tree()
    fig_ic_tree()
    fig_bass_paths()
    fig_term_doc()
    fig_ppmi()
    fig_measures()
