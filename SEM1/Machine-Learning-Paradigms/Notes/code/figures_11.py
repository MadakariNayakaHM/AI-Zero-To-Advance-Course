"""Figures for Note 11 (Transfer Learning). Run: python3 figures_11.py"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "images"
OUT.mkdir(exist_ok=True)

# 1. Static vs contextual "apple"
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
sents = {"S1 apple a day": (0.6, 0.0), "S2 apple is healthy": (0.7, 0.0),
         "S3 better than orange": (0.8, 0.0), "S4 makes great phones": (0.8, 0.2)}
ax = axes[0]
offs = [(-60, 40), (-40, 80), (10, 120), (-120, 60)]
for (name, (x, y)), off in zip(sents.items(), offs):
    ax.scatter(x, y, s=70, color="#3a7bd5")
    ax.annotate(name, (x, y), textcoords="offset points", xytext=off, fontsize=8,
                arrowprops=dict(arrowstyle="-", color="gray", lw=.6))
ax.set_title("Contextual (ELMo-style): one vector per USE")
ax = axes[1]
ax.scatter([0.9], [0.3], s=110, color="#d1495b", label="90% fruit corpus: slide's value")
ax.scatter([0.2], [0.9], s=110, color="#edae49", label="90% phones corpus: slide's value")
# what a 90/10 frequency-weighted average of the slide's own per-sentence vectors gives
fruit, phone = np.array([0.7, 0.0]), np.array([0.8, 0.2])
avg_f, avg_p = 0.9 * fruit + 0.1 * phone, 0.1 * fruit + 0.9 * phone   # [0.71, 0.02], [0.79, 0.18]
ax.scatter(*avg_f, s=110, facecolors="none", edgecolors="#d1495b", lw=2,
           label="90% fruit: weighted average [0.71, 0.02]")
ax.scatter(*avg_p, s=110, facecolors="none", edgecolors="#edae49", lw=2,
           label="90% phones: weighted average [0.79, 0.18]")
ax.set_title("Static (Word2Vec/GloVe): one vector per WORD")
ax.legend(fontsize=7, loc="lower left")
for ax in axes:
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.1, 1.05)
    ax.set_xlabel("dim 1: taste"); ax.grid(alpha=.3)
axes[0].set_ylabel("dim 2: technology")
fig.suptitle('"Apple": the static vector depends on which sense dominates the corpus')
fig.tight_layout(); fig.savefig(OUT / "11_apple_static_vs_contextual.png", dpi=130); plt.close(fig)

# 2. ELMo weighted combination for "bank" (slide 59-60 numbers)
h = np.array([[0.12, -0.33, 0.48, 0.07], [0.41, 0.18, 0.55, -0.12], [0.73, 0.29, 0.81, 0.14]])
s = np.array([0.2, 0.3, 0.5])
contrib = s[:, None] * h
elmo = contrib.sum(0)
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(4); w = 0.2
labels = ["0.2 x h(0) char-CNN", "0.3 x h(1) BiLSTM-1", "0.5 x h(2) BiLSTM-2"]
colors = ["#7fb3d5", "#82c785", "#f5b041"]
for j in range(3):
    ax.bar(x + (j - 1.5) * w, contrib[j], w, label=labels[j], color=colors[j])
ax.bar(x + 1.5 * w, elmo, w, label="ELMo(bank) = sum", color="#8e44ad")
for i, v in enumerate(elmo):
    ax.text(x[i] + 1.5 * w, v + (0.02 if v >= 0 else -0.06), f"{v:.3f}", ha="center", fontsize=8)
ax.axhline(0, color="k", lw=.8)
ax.set_xticks(x); ax.set_xticklabels([f"dim {i+1}" for i in range(4)])
ax.set_title('ELMo embedding of "bank" = weighted sum of layer outputs (gamma = 1)')
ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "11_elmo_bank_combination.png", dpi=130); plt.close(fig)

# 3. VGG16 trainable parameters: scratch vs fine-tune vs feature extraction (5-class head)
conv = 14_714_688
head = 512 * 256 + 256 + 256 * 5 + 5          # GAP -> Dense(256) -> Dense(5)
full = 138_357_544
block5 = 3 * (512 * 512 * 9 + 512)              # Conv 5-1, 5-2, 5-3: 3x3 kernels, 512 -> 512
bars = {"Train VGG16 from scratch\n(original 1000-class)": full,
        "Fine-tune all layers\n(conv base + new head)": conv + head,
        "Fine-tune block 5 + new head\n(slide 70)": block5 + head,
        "Feature extraction\n(new head only)": head}
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.barh(list(bars), list(bars.values()), color=["#c0392b", "#e67e22", "#f1c40f", "#27ae60"])
ax.set_xscale("log"); ax.invert_yaxis()
for i, v in enumerate(bars.values()):
    ax.text(v * 1.1, i, f"{v:,}", va="center", fontsize=9)
ax.set_xlim(5e4, 2e9)
ax.set_xlabel("trainable parameters (log scale)")
ax.set_title("How many weights must be learned?")
fig.tight_layout(); fig.savefig(OUT / "11_vgg16_trainable_params.png", dpi=130); plt.close(fig)
print("saved 3 figures to", OUT)
