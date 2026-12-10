"""Figures for Note 10 (Contrastive Learning / SimCLR). Run: python3 figures_10.py"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)

# ---------- 1. similarity matrix of the worked example ----------
Z = np.array([[3., 4., 0.], [4., 3., 0.], [0., 1., 2.], [1., 0., 2.]])
U = Z / np.linalg.norm(Z, axis=1, keepdims=True)
S = U @ U.T
labels = ["cat A", "cat B", "elephant A", "elephant B"]
fig, ax = plt.subplots(figsize=(5.2, 4.4))
im = ax.imshow(S, cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        txt = "self\n(ignored)" if i == j else f"{S[i, j]:.3f}"
        ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                color="white" if S[i, j] > 0.7 else "black")
for (i, j) in [(0, 1), (1, 0), (2, 3), (3, 2)]:
    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="green", lw=3))
ax.set_xticks(range(4), labels, rotation=20)
ax.set_yticks(range(4), labels)
ax.set_title("Cosine similarities of the 2N = 4 views\n(green = positive pair, rest = negatives)")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "10_similarity_matrix.png"), dpi=130)
plt.close(fig)

# ---------- 2. temperature sharpens the softmax ----------
s = np.array([0.9, 0.5, 0.1])
names = ["positive\n(sim 0.9)", "negative 1\n(sim 0.5)", "negative 2\n(sim 0.1)"]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, t in zip(axes, [1.0, 0.5, 0.1]):
    e = np.exp(s / t); p = e / e.sum()
    bars = ax.bar(names, p, color=["#2a9d8f", "#e76f51", "#e76f51"])
    for b, v in zip(bars, p):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center")
    ax.set_title(f"τ = {t}")
    ax.set_ylim(0, 1.1)
axes[0].set_ylabel("softmax probability")
fig.suptitle("Same similarities, different temperature τ: small τ = sharper, more 'confident'")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "10_temperature.png"), dpi=130)
plt.close(fig)

# ---------- 3. loss vs positive similarity ----------
pos = np.linspace(-1, 1, 200)
negs = np.array([0.2, -0.1])
fig, ax = plt.subplots(figsize=(6, 3.8))
for t in [1.0, 0.5, 0.1]:
    L = -(pos / t) + np.log(np.exp(pos / t) + np.exp(negs / t).sum())
    ax.plot(pos, L, label=f"τ = {t}")
ax.axvline(0.2, color="gray", ls=":", lw=1)
ax.text(0.22, 8, "hardest negative\n(sim 0.2)", fontsize=8, color="gray")
ax.set_xlabel("cosine similarity of the positive pair")
ax.set_ylabel("loss for this anchor")
ax.set_title("NT-Xent falls as the positive pair gets more similar\n(negatives fixed at 0.2 and −0.1)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "10_loss_vs_positive.png"), dpi=130)
plt.close(fig)
print("saved 3 figures to", os.path.abspath(OUT))
