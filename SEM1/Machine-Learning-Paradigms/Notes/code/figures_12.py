"""Figures for Note 12 (Transformers). Run from Notes/: python3 code/figures_12.py"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "images"
OUT.mkdir(exist_ok=True)


def positional_encoding(n_pos, d):
    pos = np.arange(n_pos)[:, None]
    i = np.arange(d)[None, :]
    angle = pos / 10000 ** ((2 * (i // 2)) / d)
    return np.where(i % 2 == 0, np.sin(angle), np.cos(angle))


# 1. Sinusoidal positional encoding
pe = positional_encoding(50, 64)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
im = axes[0].imshow(pe, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
axes[0].set_xlabel("embedding dimension")
axes[0].set_ylabel("position in sentence")
axes[0].set_title("Positional encoding (50 positions, d = 64)")
fig.colorbar(im, ax=axes[0])
for dim in [0, 10, 30]:
    axes[1].plot(pe[:, dim], label=f"dimension {dim}")
axes[1].set_xlabel("position")
axes[1].set_ylabel("value")
axes[1].set_title("Low dimensions wiggle fast, high dimensions slowly")
axes[1].legend()
fig.tight_layout()
fig.savefig(OUT / "12_positional_encoding.png", dpi=130)
plt.close(fig)

# 2. Attention weights: full vs causal mask (toy example of section 6 and 13)
X = np.array([[1., 0.], [0., 1.], [1., 1.]])
S = X @ X.T / np.sqrt(2)


def softmax(a):
    e = np.exp(a - a.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


full = softmax(S)
masked = softmax(S + np.triu(np.full((3, 3), -np.inf), 1))
toks = ["I", "am", "going"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, W, title in [(axes[0], full, "Encoder self-attention\n(every word sees every word)"),
                     (axes[1], masked, "Masked (causal) self-attention\n(no peeking at future words)")]:
    ax.imshow(W, cmap="Blues", vmin=0, vmax=1)
    for r in range(3):
        for c in range(3):
            ax.text(c, r, f"{W[r, c]:.2f}", ha="center", va="center",
                    color="white" if W[r, c] > 0.6 else "black", fontsize=12)
    ax.set_xticks(range(3), toks)
    ax.set_yticks(range(3), toks)
    ax.set_xlabel("attends to (key)")
    ax.set_ylabel("query word")
    ax.set_title(title)
fig.tight_layout()
fig.savefig(OUT / "12_attention_masks.png", dpi=130)
plt.close(fig)
print("saved", sorted(p.name for p in OUT.glob("12_*.png")))
