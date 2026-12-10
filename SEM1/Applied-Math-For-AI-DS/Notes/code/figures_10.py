"""Figures for Note 10 (Diagonalization, Symmetric Matrices & Spectral Decomposition).

Run from this folder:  python figures_10.py
Figures are written to ../images/ with the prefix 10_.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "font.size": 10})
BLUE, ORANGE, AQUA, GREY, RED = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#c23b3b"


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close()
    print("saved", name)


def arrow(ax, start, end, color, label=None, ls="-", offset=(0.1, 0.1)):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2, linestyle=ls))
    if label:
        ax.text(end[0] + offset[0], end[1] + offset[1], label, color=color, fontsize=10)


def setup(ax, lim, title):
    ax.axhline(0, color=GREY, lw=0.6)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.set_title(title)


# ------------------------------------------------- 1. a symmetric matrix maps a circle to an ellipse
def circle_to_ellipse():
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    t = np.linspace(0, 2 * np.pi, 400)
    circle = np.vstack([np.cos(t), np.sin(t)])
    ellipse = A @ circle
    u = np.array([1, 1]) / np.sqrt(2)
    v = np.array([1, -1]) / np.sqrt(2)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    ax = axes[0]
    setup(ax, (-3.4, 3.4), "Before: the unit circle")
    ax.plot(*circle, color=GREY)
    arrow(ax, (0, 0), u, BLUE, "u = (1,1)/√2")
    arrow(ax, (0, 0), v, ORANGE, "v = (1,−1)/√2", offset=(0.1, -0.3))
    ax = axes[1]
    setup(ax, (-3.4, 3.4), "After multiplying by A = [[2,1],[1,2]]")
    ax.plot(*circle, color=GREY, lw=0.8, ls=":")
    ax.plot(*ellipse, color=GREY)
    arrow(ax, (0, 0), 3 * u, BLUE, "Au = 3u  (stretched ×3)")
    arrow(ax, (0, 0), 1 * v, ORANGE, "Av = 1v  (unchanged)", offset=(0.1, -0.35))
    save("10_circle_to_ellipse.png")


# ------------------------------------------------- 2. the (2,3) -> (7,8) question
def two_three_to_seven_eight():
    x = np.array([2.0, 3.0])
    u = np.array([1, 1]) / np.sqrt(2)
    v = np.array([1, -1]) / np.sqrt(2)
    pu = (u @ x) * u          # (2.5, 2.5)
    pv = (v @ x) * v          # (-0.5, 0.5)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    ax = axes[0]
    setup(ax, (-1.5, 8.5), "Step 1: split x into eigen-directions")
    ax.plot([-1.5, 8.5], [-1.5, 8.5], color=BLUE, lw=0.8, ls="--")
    ax.plot([-1.5, 1.5], [1.5, -1.5], color=ORANGE, lw=0.8, ls="--")
    arrow(ax, (0, 0), x, GREY, "x = (2,3)")
    arrow(ax, (0, 0), pu, BLUE, "(2.5, 2.5)", offset=(0.2, -0.4))
    arrow(ax, (0, 0), pv, ORANGE, "(−0.5, 0.5)", offset=(-1.2, 0.3))
    ax.plot([pu[0], x[0]], [pu[1], x[1]], color=ORANGE, lw=1, ls=":")
    ax = axes[1]
    setup(ax, (-1.5, 8.5), "Step 2: scale each piece by its λ")
    ax.plot([-1.5, 8.5], [-1.5, 8.5], color=BLUE, lw=0.8, ls="--")
    arrow(ax, (0, 0), 3 * pu, BLUE, "3 × (2.5, 2.5) = (7.5, 7.5)", offset=(-4.5, 0.4))
    arrow(ax, (0, 0), 1 * pv, ORANGE, "1 × (−0.5, 0.5)", offset=(-1.2, 0.4))
    ax = axes[2]
    setup(ax, (-1.5, 8.5), "Step 3: add the pieces back")
    arrow(ax, (0, 0), 3 * pu, BLUE)
    arrow(ax, 3 * pu, 3 * pu + pv, ORANGE)
    arrow(ax, (0, 0), 3 * pu + pv, AQUA, "Ax = (7, 8)", offset=(-3.2, -0.2))
    arrow(ax, (0, 0), x, GREY, "x = (2,3)")
    save("10_two_three_to_seven_eight.png")


# ------------------------------------------------- 3. quadratic forms: bowl, saddle, valley, dome
def quadratic_forms():
    cases = [
        (np.array([[2, 1], [1, 2]]), "Positive definite\nλ = 3, 1   (bowl)"),
        (np.array([[1, 2], [2, 1]]), "Indefinite\nλ = 3, −1   (saddle)"),
        (np.array([[1, 1], [1, 1]]), "Positive semidefinite\nλ = 2, 0   (flat valley)"),
        (np.array([[-2, -1], [-1, -2]]), "Negative definite\nλ = −1, −3   (dome)"),
    ]
    g = np.linspace(-2, 2, 161)
    X1, X2 = np.meshgrid(g, g)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
    for ax, (A, title) in zip(axes, cases):
        Q = A[0, 0] * X1**2 + 2 * A[0, 1] * X1 * X2 + A[1, 1] * X2**2
        cf = ax.contourf(X1, X2, Q, levels=21, cmap="RdBu_r",
                         vmin=-np.abs(Q).max(), vmax=np.abs(Q).max())
        ax.contour(X1, X2, Q, levels=[0], colors="k", linewidths=1.2)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("x₁")
        ax.set_ylabel("x₂")
        fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("xᵀAx: red = positive, blue = negative, black line = 0", y=1.02)
    save("10_quadratic_forms.png")


# ------------------------------------------------- 4. diagonalization decorrelates data
def decorrelation():
    rng = np.random.default_rng(0)
    C = np.array([[2.5, 2.0], [2.0, 2.5]])
    data = rng.multivariate_normal([0, 0], C, size=400)
    data -= data.mean(axis=0)
    S = data.T @ data / len(data)
    lam, P = np.linalg.eigh(S)
    lam, P = lam[::-1], P[:, ::-1]           # largest first
    P = P * np.sign(P[0, :])                 # make the first component of each eigenvector positive
    Z = data @ P
    Sz = Z.T @ Z / len(Z)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    ax = axes[0]
    setup(ax, (-6, 6), "Original features: correlated")
    ax.scatter(data[:, 0], data[:, 1], s=6, color=GREY, alpha=0.6)
    for k, col in zip(range(2), (BLUE, ORANGE)):
        arrow(ax, (0, 0), 2 * np.sqrt(lam[k]) * P[:, k], col, f"eigenvector {k + 1}")
    ax.set_xlabel("feature 1")
    ax.set_ylabel("feature 2")
    ax.text(-5.7, 4.7, f"covariance\n[[{S[0,0]:.2f}, {S[0,1]:.2f}],\n [{S[1,0]:.2f}, {S[1,1]:.2f}]]",
            fontsize=9, family="monospace")
    ax = axes[1]
    setup(ax, (-6, 6), "Rotated into the eigenbasis: uncorrelated")
    ax.scatter(Z[:, 0], Z[:, 1], s=6, color=AQUA, alpha=0.6)
    ax.set_xlabel("new feature 1 (along eigenvector 1)")
    ax.set_ylabel("new feature 2")
    ax.text(-5.7, 4.7, f"covariance\n[[{Sz[0,0]:.2f}, {abs(Sz[0,1]):.2f}],\n [{abs(Sz[1,0]):.2f}, {Sz[1,1]:.2f}]]",
            fontsize=9, family="monospace")
    save("10_decorrelation.png")
    print("S =", S.round(2).tolist(), "eigenvalues", lam.round(2).tolist(), "Sz =", Sz.round(2).tolist())


if __name__ == "__main__":
    circle_to_ellipse()
    two_three_to_seven_eight()
    quadratic_forms()
    decorrelation()
