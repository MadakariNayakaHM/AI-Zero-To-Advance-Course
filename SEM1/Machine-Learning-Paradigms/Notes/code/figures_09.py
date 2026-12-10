"""Figures for Note 09 (Neural networks, backpropagation, self-supervised learning).

Run from anywhere:  python3 figures_09.py
Saves PNGs to ../images/09_*.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "images"
OUT.mkdir(exist_ok=True)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# 1. Activation functions -------------------------------------------------------
z = np.linspace(-6, 6, 400)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, (name, y) in zip(axes, [("sigmoid  σ(z) = 1/(1+e^-z)", sigmoid(z)),
                                ("tanh(z)", np.tanh(z)),
                                ("ReLU(z) = max(z, 0)", np.maximum(z, 0))]):
    ax.plot(z, y, lw=2)
    ax.axhline(0, color="grey", lw=0.6)
    ax.axvline(0, color="grey", lw=0.6)
    ax.set_title(name)
    ax.set_xlabel("z")
    ax.grid(alpha=0.3)
axes[0].set_ylim(-0.1, 1.1)
axes[1].set_ylim(-1.1, 1.1)
axes[2].set_ylim(-0.5, 6)
fig.tight_layout()
fig.savefig(OUT / "09_activations.png", dpi=130)
plt.close(fig)

# 2. XOR: original space vs hidden space ------------------------------------------
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])
W = np.array([[1, 1], [1, 1]])
b = np.array([0, -1])
H = np.maximum(X @ W.T + b, 0)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, P, title, xl, yl in [(axes[0], X, "Original space (x1, x2): no straight line works", "x1", "x2"),
                             (axes[1], H, "Hidden space (h1, h2) after ReLU layer", "h1", "h2")]:
    for (p, lab) in zip(P, y):
        ax.scatter(*p, s=140, c="tab:blue" if lab == 1 else "white",
                   edgecolors="tab:blue", linewidths=2, zorder=3)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.grid(alpha=0.3)
axes[0].set_xlim(-0.4, 1.4); axes[0].set_ylim(-0.4, 1.4)
axes[1].set_xlim(-0.4, 2.4); axes[1].set_ylim(-0.4, 1.4)
xs = np.linspace(-0.4, 2.4, 10)
axes[1].plot(xs, (xs - 0.5) / 2, "r--", label="h1 − 2·h2 = 0.5 (a separating line)")
axes[1].legend(loc="upper left", fontsize=8)
for p, txt, off in [((0, 0), "x=(0,0) → y=0", (-20, 14)),
                    ((1, 0), "x=(0,1) and x=(1,0)\nboth land here → y=1", (6, -28)),
                    ((2, 1), "x=(1,1) → y=0", (-85, 6))]:
    axes[1].annotate(txt, p, textcoords="offset points", xytext=off, fontsize=8)
fig.suptitle("Filled = class 1, hollow = class 0", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "09_xor_hidden_space.png", dpi=130)
plt.close(fig)

# 3. Training the 2-2-1 network from slide 40 for many steps ------------------------
x = np.array([1.0, 0.5])
target = 1.0
Wh = np.array([[0.1, 0.2], [0.3, 0.4]])
v = np.array([0.4, 0.5])
lr = 0.1
losses = []
for step in range(200):
    h = sigmoid(Wh @ x)
    yh = sigmoid(v @ h)
    losses.append(-np.log(yh))
    d = yh - target                     # dL/dz for sigmoid + BCE
    gv = d * h
    gW = np.outer(d * v * h * (1 - h), x)
    v -= lr * gv
    Wh -= lr * gW
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(losses, lw=2)
ax.set_xlabel("gradient-descent step")
ax.set_ylabel("loss  L = −log ŷ")
ax.set_title("2-2-1 network (slide 40 start), η = 0.1, one example")
ax.annotate(f"step 0: {losses[0]:.4f}", (0, losses[0]), xytext=(30, losses[0]),
            arrowprops=dict(arrowstyle="->"))
ax.annotate(f"step 1: {losses[1]:.4f}", (1, losses[1]), xytext=(30, losses[0] - 0.06),
            arrowprops=dict(arrowstyle="->"))
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "09_training_loss.png", dpi=130)
plt.close(fig)

# 4. Softmax of the slide vector ----------------------------------------------------
zv = np.array([0.6, 1.1, -1.5, 1.2, 3.2, -1.1])
sm = np.exp(zv) / np.exp(zv).sum()
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
axes[0].bar(range(1, 7), zv, color="grey")
axes[0].set_title("scores z (any real numbers)")
axes[1].bar(range(1, 7), sm, color="tab:orange")
axes[1].set_title("softmax(z): positive, sum to 1")
for i, p in enumerate(sm, 1):
    axes[1].text(i, p + 0.01, f"{p:.3f}", ha="center", fontsize=8)
for ax in axes:
    ax.set_xlabel("class i")
    ax.axhline(0, color="black", lw=0.6)
fig.tight_layout()
fig.savefig(OUT / "09_softmax.png", dpi=130)
plt.close(fig)

print("saved to", OUT)
