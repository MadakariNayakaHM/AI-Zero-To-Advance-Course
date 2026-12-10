"""Figures for Note 09 (Eigenvalues & Eigenvectors).

Run from this folder:  python figures_09.py
Figures are written to ../images/ with the prefix 09_eig_ (09_null_space.png belongs to Note 05).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "font.size": 10})
BLUE, ORANGE, AQUA, GREY, PURPLE, RED = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#8a5cd1", "#d63a3a"


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close()
    print("saved", name)


def arrow(ax, end, color, start=(0, 0), ls="-", lw=2):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls))


def setup(ax, lim, title):
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal")
    ax.axhline(0, color=GREY, lw=0.8); ax.axvline(0, color=GREY, lw=0.8)
    ax.grid(alpha=0.3); ax.set_title(title)
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")


A = np.array([[2.0, 1.0], [1.0, 2.0]])


# ---------------------------------------------------------------- 1. the board picture (p.83)
def board_picture():
    tests = [((1, 0), RED, "(1,0)", (0.08, -0.25)), ((0, 1), ORANGE, "(0,1)", (-1.6, 0.15)),
             ((1, 2), PURPLE, "(1,2)", (-1.3, 0.15)), ((1, 1), AQUA, "(1,1)", (0.08, 0.05)),
             ((1, -1), BLUE, "(1,−1)", (0.08, -0.1))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    ax = axes[0]
    setup(ax, ((-1.5, 5.5), (-1.8, 5.5)), "Board p.83: $x$ (dashed) and $Ax$ (solid), $A=[[2,1],[1,2]]$")
    for v, c, lab, off in tests:
        v = np.array(v, float); Av = A @ v
        arrow(ax, v, c, ls="--", lw=1.5); arrow(ax, Av, c)
        ax.text(Av[0] + off[0], Av[1] + off[1], f"{lab}→({Av[0]:.0f},{Av[1]:.0f})".replace("-", "−"), color=c, fontsize=9)
    ax.text(-1.4, -1.6, "Only (1,1) and (1,−1) stay on their own line:\n(1,1)→3·(1,1),  (1,−1)→1·(1,−1)", fontsize=9)

    # unit circle -> ellipse
    ax = axes[1]
    setup(ax, ((-3.6, 3.6), (-3.6, 3.6)), "Unit circle → ellipse; the axes of the ellipse are the eigenvectors")
    t = np.linspace(0, 2 * np.pi, 400)
    circ = np.vstack([np.cos(t), np.sin(t)])
    ell = A @ circ
    ax.plot(*circ, color=GREY, lw=1.2, label="all unit vectors $x$")
    ax.plot(*ell, color=BLUE, lw=2, label="their images $Ax$")
    u1, u2 = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
    arrow(ax, u1, AQUA, lw=1.5, ls="--"); arrow(ax, 3 * u1, AQUA)
    arrow(ax, u2, ORANGE, lw=1.5, ls="--"); arrow(ax, 1 * u2 * 1.0, ORANGE)
    ax.text(*(3 * u1 + 0.1), "λ=3: stretched ×3", color=AQUA)
    ax.text(u2[0] + 0.1, u2[1] - 0.35, "λ=1: unchanged", color=ORANGE)
    ax.legend(loc="lower left", fontsize=8)
    save("09_eig_board_picture.png")


# ---------------------------------------------------------------- 2. shear, rotation, 3-D rotation idea
def three_cases():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    pts = np.vstack([np.cos(t), np.sin(t)])
    cases = [
        (np.array([[2.0, 1.0], [1.0, 2.0]]), "Symmetric [[2,1],[1,2]]:\ntwo eigen-directions (λ=3, λ=1)"),
        (np.array([[1.0, 1.0], [0.0, 1.0]]), "Shear [[1,1],[0,1]]: λ=1,1\nbut only ONE eigen-direction (x₁-axis)"),
        (np.array([[0.0, -1.0], [1.0, 0.0]]), "Rotation 90° [[0,−1],[1,0]]: λ=±i\nno vector keeps its direction"),
    ]
    for ax, (M, title) in zip(axes, cases):
        setup(ax, ((-3.2, 3.2), (-3.2, 3.2)), title)
        for k in range(pts.shape[1]):
            p = pts[:, k]; q = M @ p
            same = abs(p[0] * q[1] - p[1] * q[0]) < 1e-9
            c = AQUA if same else GREY
            ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6 if same else 0.8))
            ax.plot(*p, "o", color=c, ms=3)
        ax.text(-3.1, -3.05, "green = x and Ax on the same line", color=AQUA, fontsize=8)
    save("09_eig_three_cases.png")


# ---------------------------------------------------------------- 3. repeated application M(M(Mx)) (p.83)
def repeated_application():
    x = np.array([1.0, 0.0])
    xs = [x]
    for _ in range(5):
        x = A @ x; xs.append(x)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    setup(ax, ((-0.1, 1.1), (-0.1, 1.1)), "Directions of $x, Ax, A^2x, …$ (scaled to length 1)")
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(xs)))
    for k, (v, c) in enumerate(zip(xs, cols)):
        u = v / np.linalg.norm(v)
        arrow(ax, u, c)
        if k <= 2:
            ax.text(u[0] + 0.01, u[1] + 0.01, f"$A^{k}x$", color=c, fontsize=9)
    ax.text(0.72, 0.75, "$A^3x, A^4x, A^5x$", color=cols[-1], fontsize=9)
    ax.plot([0, 1 / np.sqrt(2)], [0, 1 / np.sqrt(2)], ":", color=AQUA, lw=2)
    ax.text(0.45, 0.62, "eigenvector (1,1)", color=AQUA, rotation=45)
    ax = axes[1]
    ratios = [np.linalg.norm(xs[k + 1]) / np.linalg.norm(xs[k]) for k in range(len(xs) - 1)]
    ax.plot(range(1, len(xs)), ratios, "o-", color=BLUE)
    ax.axhline(3, color=AQUA, ls="--", label="λ₁ = 3")
    ax.set_xlabel("step k"); ax.set_ylabel("‖Aᵏx‖ / ‖Aᵏ⁻¹x‖"); ax.set_title("Growth factor per step → largest eigenvalue")
    ax.grid(alpha=0.3); ax.legend()
    save("09_eig_power_iteration.png")


if __name__ == "__main__":
    board_picture()
    three_cases()
    repeated_application()
