"""Figures for Note 11: orthogonal complements, the four subspaces, normal equations.

Run from anywhere:  python figures_11.py
Saves PNGs to ../images/11_*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent.parent / "images"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "figure.dpi": 110})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- 1. four subspaces
def four_subspaces():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    def box(x, y, w, h, color, title, sub):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, alpha=0.25, edgecolor=color, lw=2))
        ax.text(x + w / 2, y + h / 2 + 0.3, title, ha="center", va="center", fontsize=12, weight="bold")
        ax.text(x + w / 2, y + h / 2 - 0.35, sub, ha="center", va="center", fontsize=10)

    # left: R^n ; boxes meet at the origin (3.4, 3.0)
    box(0.6, 3.0, 2.8, 2.2, "tab:green", "Row space  C(Aᵀ)", "dim r")
    box(0.6, 0.6, 2.8, 2.4, "tab:purple", "Null space  N(A)", "dim n − r\nall x with Ax = 0")
    # right: R^m ; boxes meet at the origin (8.6, 3.0)
    box(8.6, 3.0, 2.8, 2.2, "tab:red", "Column space  C(A)", "dim r")
    box(8.6, 0.6, 2.8, 2.4, "tab:olive", "Left null space  N(Aᵀ)", "dim m − r\nall y with Aᵀy = 0")
    ax.text(2.0, 5.55, "ℝⁿ  (where x lives)", ha="center", fontsize=13, weight="bold")
    ax.text(10.0, 5.55, "ℝᵐ  (where b lives)", ha="center", fontsize=13, weight="bold")
    for ox, lab in [(3.4, "0 ∈ ℝⁿ"), (8.6, "0 ∈ ℝᵐ")]:
        ax.plot(ox, 3.0, "ko", ms=7, zorder=5)
        ax.text(ox + (0.12 if ox < 6 else -0.12), 3.12, lab, ha="left" if ox < 6 else "right",
                va="bottom", fontsize=10)
    ax.text(0.45, 3.0, "⊥", fontsize=22, ha="right", va="center")
    ax.text(11.55, 3.0, "⊥", fontsize=22, ha="left", va="center")

    def arrow(p, q, color, rad):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18,
                                     connectionstyle=f"arc3,rad={rad}", color=color, lw=2))

    arrow((3.45, 4.6), (8.55, 4.6), "black", -0.12)
    ax.text(6.0, 5.25, "A x : row space → column space", ha="center", fontsize=11)
    arrow((8.55, 4.0), (3.45, 4.0), "tab:blue", -0.12)
    ax.text(6.0, 3.3, "Aᵀ y : ℝᵐ → row space", ha="center", fontsize=11, color="tab:blue")
    arrow((3.45, 1.6), (8.5, 2.95), "tab:purple", 0.0)
    ax.text(6.4, 1.85, "A x = 0  for x in N(A)", ha="center", fontsize=11, color="tab:purple", rotation=14)
    arrow((8.55, 1.2), (3.5, 2.9), "tab:olive", 0.0)
    ax.text(5.0, 1.05, "Aᵀ y = 0  for y in N(Aᵀ)", ha="center", fontsize=11, color="olive", rotation=-17)
    ax.set_title("The four fundamental subspaces of an m×n matrix A of rank r (board, p.104)", fontsize=13)
    save(fig, "11_four_subspaces_map.png")


# ---------------------------------------------------------------- 2. W and W-perp in R^3
def orth_complement():
    w1, w2 = np.array([1, 1, 0.0]), np.array([0, 1, 1.0])
    n = np.array([1, -1, 1.0])
    fig = plt.figure(figsize=(6.5, 6))
    ax = fig.add_subplot(projection="3d")
    s, t = np.meshgrid(np.linspace(-1.2, 1.2, 10), np.linspace(-1.2, 1.2, 10))
    P = s[..., None] * w1 + t[..., None] * w2
    ax.plot_surface(P[..., 0], P[..., 1], P[..., 2], alpha=0.25, color="tab:blue")
    for v, c, lab in [(w1, "tab:blue", "(1,1,0) ∈ W"), (w2, "tab:cyan", "(0,1,1) ∈ W")]:
        ax.quiver(0, 0, 0, *v, color=c, lw=2.5, arrow_length_ratio=0.12)
        ax.text(*(v * 1.1), lab, color=c)
    L = np.linspace(-1.4, 1.4, 2)[:, None] * n
    ax.plot(L[:, 0], L[:, 1], L[:, 2], color="tab:red", lw=3)
    ax.text(*(n * -1.5), "W⊥: the line\nthrough (1,−1,1)", color="tab:red")
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.set_zlabel("x₃")
    ax.set_title("A plane W (dim 2) and its orthogonal complement W⊥ (dim 1)\n2 + 1 = 3 = dim ℝ³")
    ax.view_init(elev=22, azim=-62)
    save(fig, "11_plane_and_normal_line.png")


# ---------------------------------------------------------------- 3. projecting b onto C(A)
def project_b():
    A = np.array([[1, 0], [0, 1], [2, 1.0]])
    b = np.array([1, 1, 2.0])
    x = np.linalg.solve(A.T @ A, A.T @ b)
    bh = A @ x
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    s, t = np.meshgrid(np.linspace(-0.3, 1.3, 10), np.linspace(-0.3, 1.3, 10))
    P = s[..., None] * A[:, 0] + t[..., None] * A[:, 1]
    ax.plot_surface(P[..., 0], P[..., 1], P[..., 2], alpha=0.22, color="tab:green")
    ax.quiver(0, 0, 0, *b, color="tab:blue", lw=2.5, arrow_length_ratio=0.08, label="b = (1, 1, 2)")
    ax.quiver(0, 0, 0, *bh, color="tab:red", lw=2.5, arrow_length_ratio=0.08, label="b̂ = Ax* = (2/3, 5/6, 13/6)")
    ax.plot(*np.c_[b, bh], color="goldenrod", lw=3, label="e = b − b̂ = (1/3, 1/6, −1/6)")
    ax.plot([], [], color="tab:green", lw=8, alpha=0.3, label="plane C(A)")
    fig.legend(loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    # right-angle mark at the foot of e (two short sides along b̂ and e)
    u1 = -bh / np.linalg.norm(bh) * 0.15
    u2 = (b - bh) / np.linalg.norm(b - bh) * 0.15
    ax.plot(*np.c_[bh + u1, bh + u1 + u2, bh + u2], color="k", lw=1.2)
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.set_zlabel("x₃")
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.set_zticks([0, 1, 2, 3])
    ax.set_box_aspect((np.ptp(P[..., 0]), np.ptp(P[..., 1]), np.ptp(P[..., 2])))  # equal scales: true angles
    ax.set_proj_type("ortho")
    ax.set_title("p.110 example: b is not on the plane C(A).\nDrop it straight down: e ⊥ C(A), ‖e‖² = 1/6")
    # a view in which both the plane and the right angle between e and b̂ are visible
    ax.view_init(elev=24, azim=-104)
    save(fig, "11_project_b_onto_colspace.png")


# ---------------------------------------------------------------- 4. line fit and other lines
def line_fit():
    x = np.array([1, 1, 2.0]); y = np.array([1, 2, 3.0])
    A = np.c_[np.ones(3), x]
    lines = [((0, 1.5), "best: ŷ = 1.5x", "tab:red"), ((0, 0), "ŷ = 0", "tab:gray"),
             ((1, 3), "ŷ = 1 + 3x", "tab:purple"), ((-0.5, 1), "ŷ = −0.5 + x", "tab:green")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    xx = np.linspace(0, 2.6, 50)
    for (c, m), lab, col in lines:
        sse = np.sum((y - (c + m * x)) ** 2)
        a1.plot(xx, c + m * xx, color=col, lw=2.5 if col == "tab:red" else 1.5, label=f"{lab}   SSE = {sse:g}")
    a1.scatter(x, y, s=70, color="k", zorder=5)
    for xi, yi in zip(x, y):
        a1.annotate(f"({xi:g},{yi:g})", (xi, yi), textcoords="offset points", xytext=(8, -4))
    a1.set_ylim(-0.5, 5); a1.set_xlabel("x"); a1.set_ylabel("y"); a1.legend(fontsize=9, loc="upper left")
    a1.set_title("pp.116–121: best line vs three others")
    C, M = np.meshgrid(np.linspace(-1.5, 1.8, 200), np.linspace(-0.5, 3.5, 200))
    S = sum((yi - (C + M * xi)) ** 2 for xi, yi in zip(x, y))
    cs = a2.contour(C, M, S, levels=[0.5, 1, 2, 4.75, 8, 14, 20, 29], cmap="viridis")
    a2.clabel(cs, fmt="%g", fontsize=8)
    for (c, m), lab, col in lines:
        a2.plot(c, m, "o", color=col, ms=9)
        a2.annotate(f"({c:g}, {m:g})", (c, m), textcoords="offset points", xytext=(6, 6), color=col)
    a2.set_xlabel("intercept c"); a2.set_ylabel("slope m")
    a2.set_title("SSE over (c, m): one bowl, bottom at (0, 3/2)")
    save(fig, "11_line_fit_and_sse_bowl.png")


# ---------------------------------------------------------------- 5. rank-deficient Ex 2
def rank_deficient():
    x = np.array([1, 1, 1.0]); y = np.array([1, 0, 0.0])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    xx = np.linspace(-0.2, 2.2, 50)
    for c, col in [(0, "tab:red"), (1 / 3, "tab:blue"), (2 / 3, "tab:green"), (-2 / 3, "tab:purple")]:
        m = 1 / 3 - c
        a1.plot(xx, c + m * xx, color=col, label=f"c = {c:.3g}, m = {m:.3g}  →  SSE = 2/3")
    a1.scatter(x, y, s=70, color="k", zorder=5)
    a1.annotate("(1,1)", (1, 1), textcoords="offset points", xytext=(8, 0))
    a1.annotate("(1,0) twice", (1, 0), textcoords="offset points", xytext=(8, -12))
    a1.plot(1, 1 / 3, "*", ms=16, color="gold", markeredgecolor="k", zorder=6)
    a1.set_ylim(-1.2, 1.6); a1.set_xlabel("x"); a1.set_ylabel("y"); a1.legend(fontsize=8.5, loc="lower left")
    a1.set_title("pp.122–124: all lines through (1, 1/3) tie")
    C, M = np.meshgrid(np.linspace(-1, 1.5, 200), np.linspace(-1, 1.5, 200))
    S = sum((yi - (C + M * xi)) ** 2 for xi, yi in zip(x, y))
    cs = a2.contour(C, M, S, levels=[0.7, 1, 1.5, 2.5, 4], cmap="viridis")
    a2.clabel(cs, fmt="%g", fontsize=8)
    cc = np.linspace(-1, 1.5, 2)
    a2.plot(cc, 1 / 3 - cc, color="tab:red", lw=2.5, label="all minimisers: c + m = 1/3 (SSE = 2/3)")
    a2.plot(1 / 6, 1 / 6, "*", ms=15, color="gold", markeredgecolor="k", label="pseudo-inverse pick (1/6, 1/6): shortest")
    a2.set_xlabel("intercept c"); a2.set_ylabel("slope m"); a2.legend(fontsize=9, loc="lower left")
    a2.set_title("SSE is a valley: a whole line of minima")
    save(fig, "11_rank_deficient_valley.png")


if __name__ == "__main__":
    four_subspaces()
    orth_complement()
    project_b()
    line_fit()
    rank_deficient()
