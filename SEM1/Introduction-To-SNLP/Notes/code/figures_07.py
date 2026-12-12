"""Figures for Note 07 (designing spoken LLMs). Writes ../images/07_*.png.

All models here are toys (numpy / scikit-learn only); see 07_spoken_llm_deep_dive.ipynb.
"""
import os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, INK, MUTED, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#b8b6b0"
PURPLE, YELLOW = "#7b5ea7", "#e0a800"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white"})
from scipy.signal import lfilter
FS = 16000
VOW = {"i": (270, 2290, 3010), "a": (730, 1090, 2440), "u": (300, 870, 2240)}

def vowel(formants, dur, f0, rng):
    n = int(FS * dur); src = np.zeros(n); t = 0.0
    while t < n:
        src[int(t)] = 1.0; t += FS / f0 * (1 + 0.01 * rng.standard_normal())
    y = src
    for F, B in zip(formants, (60, 90, 120)):
        r, th = np.exp(-np.pi * B / FS), 2 * np.pi * F / FS
        y = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], y)
    return y / np.max(np.abs(y)) + 0.005 * rng.standard_normal(n)

def utterance(seq, f0, rng):
    parts, labs = [], []
    for s in seq:
        dur = rng.uniform(0.15, 0.35)
        x = 0.005 * rng.standard_normal(int(FS * dur)) if s == "sil" else vowel(VOW[s], dur, f0, rng)
        parts.append(x); labs += [s] * len(x)
    return np.concatenate(parts), np.array(labs)

def mel_fbank(n_bands=24, nfft=512):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = imel(np.linspace(0, mel(FS / 2), n_bands + 2))
    bins = np.floor((nfft + 1) * pts / FS).astype(int)
    H = np.zeros((n_bands, nfft // 2 + 1))
    for j in range(n_bands):
        l, c, r = bins[j], bins[j + 1], bins[j + 2]
        H[j, l:c] = (np.arange(l, c) - l) / max(c - l, 1)
        H[j, c:r] = (r - np.arange(c, r)) / max(r - c, 1)
    return H

H = mel_fbank()
def frames(x, labs, win=400, hop=160):
    """25 ms Hamming windows every 10 ms -> 24 log mel band energies per frame."""
    w = np.hamming(win); F, L = [], []
    for s in range(0, len(x) - win + 1, hop):
        P = np.abs(np.fft.rfft(x[s:s + win] * w, 512)) ** 2
        F.append(np.log(H @ P + 1e-10))
        v, c = np.unique(labs[s:s + win], return_counts=True); L.append(v[np.argmax(c)])
    return np.array(F), np.array(L)

# ---------------------------------------------------------------- 1. latency
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
names = ["end-of-speech wait", "ASR", "LLM first token", "LLM rest of reply", "TTS"]
cols = [GREY, BLUE, ORANGE, "#f4b393", AQUA]
nonstream = [0.50, 0.40, 0.30, 1.20, 0.60]
stream = [0.50, 0.40, 0.30, 0.20, 0.15]      # first 10 tokens, first TTS chunk
for row, vals, lab in ((1, nonstream, "non-streaming\ncascade"), (0, stream, "streaming cascade\n(time to first audio)")):
    left = 0
    for v, c, n in zip(vals, cols, names):
        a1.barh(row, v, left=left, color=c, edgecolor="white", label=n if row == 1 else None)
        if v >= 0.3: a1.text(left + v / 2, row, f"{v:.2f}", ha="center", va="center", fontsize=9, color=INK)
        left += v
    a1.text(left + 0.05, row, f"{left:.2f} s", va="center", color=INK, fontweight="bold")
a1.set_yticks([0, 1], ["streaming cascade\n(time to first audio)", "non-streaming\ncascade"])
a1.set_xlim(0, 3.6); a1.set_xlabel("seconds after the user stops speaking")
a1.set_title("Toy latency budget (invented stage times)", color=INK)
a1.legend(fontsize=8, loc="lower right", frameon=False, ncol=1)

pub = [("ChatGPT Voice Mode with GPT-4\n(3-model pipeline, average)", 5.4, ORANGE),
       ("ChatGPT Voice Mode with GPT-3.5\n(3-model pipeline, average)", 2.8, ORANGE),
       ("GPT-4o (one end-to-end model,\naverage response)", 0.32, BLUE),
       ("Moshi (end-to-end, full-duplex,\nmeasured in practice)", 0.20, BLUE),
       ("Humans: median gap between turns\n(10 languages, Stivers et al. 2009)", 0.10, AQUA)]
y = np.arange(len(pub))[::-1]
a2.barh(y, [p[1] for p in pub], color=[p[2] for p in pub])
for yi, p in zip(y, pub): a2.text(p[1] + 0.08, yi, f"{p[1]:g} s", va="center", color=INK)
a2.set_yticks(y, [p[0] for p in pub], fontsize=8.5); a2.set_xlim(0, 6.4); a2.set_xlabel("seconds")
a2.set_title("Published response times (setups differ)", color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "07_latency.png"), dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 2. error propagation
rng = np.random.default_rng(7)
INTENTS = {
 "book_appointment":  (["book", "schedule", "fix"], ["an appointment", "a visit", "a consultation"], ["with the doctor", "for tomorrow", "next week"]),
 "medicine_reminder": (["remind me to take", "when do I take", "set a reminder for"], ["my tablets", "the insulin", "my medicine"], ["after lunch", "at night", "every morning"]),
 "report_symptom":    (["I have", "I am feeling", "I keep getting"], ["a headache", "fever", "chest pain", "a cough"], ["since yesterday", "since morning", "again today"]),
 "emergency":         (["call", "please get", "I need"], ["an ambulance", "emergency help", "a nurse"], ["right now", "immediately", "fast"]),
 "cancel_appointment":(["cancel", "drop", "call off"], ["my appointment", "the visit", "my consultation"], ["for tomorrow", "next week", "with the doctor"]),
}
def sample(n):
    X, y = [], []
    for _ in range(n):
        lab = list(INTENTS)[rng.integers(5)]
        a, b, c = INTENTS[lab]
        X.append(f"{rng.choice(a)} {rng.choice(b)} {rng.choice(c)}"); y.append(lab)
    return X, y
Xtr, ytr = sample(2000); Xte, yte = sample(1000)
vec = CountVectorizer().fit(Xtr)
clf = LogisticRegression(max_iter=2000).fit(vec.transform(Xtr), ytr)
VOCAB = sorted(vec.vocabulary_)
def fake_asr(sentence, wer, rng):
    return " ".join(rng.choice(VOCAB) if rng.random() < wer else w for w in sentence.split())
wers = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6); exact, acc = [], []
for wer in wers:
    r = np.random.default_rng(100)
    noisy = [fake_asr(s, wer, r) for s in Xte]
    exact.append(np.mean([s == t for s, t in zip(Xte, noisy)]))
    acc.append(clf.score(vec.transform(noisy), yte))
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(wers, acc, "o-", color=BLUE, lw=2, label="intent recognised correctly (toy 'LLM' stage)")
ax.plot(wers, exact, "s--", color=ORANGE, lw=2, label="whole transcript exactly right (ASR stage)")
for w, a, e in zip(wers, acc, exact):
    if w in (0.1, 0.3, 0.6):
        ax.annotate(f"{a:.3f}", (w, a), textcoords="offset points", xytext=(0, 8), ha="center", color=BLUE, fontsize=9)
        ax.annotate(f"{e:.3f}", (w, e), textcoords="offset points", xytext=(0, 8), ha="center", color=ORANGE, fontsize=9)
ax.set_xlabel("simulated ASR word error rate (WER)"); ax.set_ylabel("fraction of 1000 test commands")
ax.set_ylim(-0.03, 1.08); ax.legend(frameon=False, loc="lower left")
ax.set_title("Toy cascade: ASR errors flow into the next stage", color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "07_error_propagation.png"), dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 3. speech tokens
rng = np.random.default_rng(0)
seqs = [["sil", "a", "i", "u", "sil"], ["sil", "u", "a", "sil", "i", "sil"], ["sil", "i", "u", "a", "sil"]]
X, Y = [], []
for f0 in (110, 210):
    for sq in seqs:
        x, l = utterance(sq, f0, rng); F, L = frames(x, l); X.append(F); Y.append(L)
X, Y = np.vstack(X), np.concatenate(Y)
km4 = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
name = {c: str(collections.Counter(Y[km4.labels_ == c].tolist()).most_common(1)[0][0]) for c in range(4)}
x, l = utterance(["sil", "i", "a", "u", "sil"], 160, np.random.default_rng(42))
F, L = frames(x, l); tok = km4.predict(F)
dedup = [int(t) for i, t in enumerate(tok) if i == 0 or t != tok[i - 1]]
TC = {0: ORANGE, 1: GREY, 2: BLUE, 3: AQUA}
fig, axes = plt.subplots(3, 1, figsize=(11, 7.2), gridspec_kw={"height_ratios": [1, 1.4, 0.55]}, sharex=False)
t = np.arange(len(x)) / FS
axes[0].plot(t, x, color=INK, lw=0.4); axes[0].set_xlim(0, t[-1]); axes[0].set_ylabel("amplitude")
axes[0].set_title("1. Continuous waveform (synthetic /i/ /a/ /u/, F0 = 160 Hz: a voice not used to fit k-means)", color=INK, fontsize=10.5, loc="left")
axes[1].imshow(F.T, aspect="auto", origin="lower", cmap="Blues", extent=[0, len(F) * 0.01, 0, 24])
axes[1].set_ylabel("mel band"); axes[1].set_title("2. Frame features: 24 log mel-band energies, one column every 10 ms", color=INK, fontsize=10.5, loc="left")
for i, tk in enumerate(tok): axes[2].add_patch(plt.Rectangle((i * 0.01, 0), 0.01, 1, color=TC[tk], lw=0))
axes[2].set_xlim(0, len(F) * 0.01); axes[2].set_ylim(0, 1); axes[2].set_yticks([])
axes[2].set_xlabel("time (s)")
axes[2].set_title(f"3. k-means (K = 4) token per frame: {len(tok)} tokens; collapse repeats -> {dedup}  ("
                  + " ".join(name[d] for d in dedup) + ")", color=INK, fontsize=10.5, loc="left")
handles = [plt.Rectangle((0, 0), 1, 1, color=TC[c]) for c in range(4)]
axes[2].legend(handles, [f"token {c} (mostly {name[c]})" for c in range(4)], ncol=4, fontsize=8.5, frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, -0.55))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "07_speech_tokens.png"), dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 4. sequence lengths
rows = [("raw samples, 16 kHz", 160000, GREY), ("Whisper encoder frames (50 Hz)", 500, BLUE),
        ("HuBERT units (50 Hz)", 500, BLUE), ("Audio Flamingo 3 after pooling (25 Hz)", 250, BLUE),
        ("Mimi codec: 12.5 Hz x 8 codebooks", 1000, PURPLE), ("text tokens (3-4 per second)", 35, AQUA)]
fig, ax = plt.subplots(figsize=(9, 4.2))
yy = np.arange(len(rows))[::-1]
ax.barh(yy, [r[1] for r in rows], color=[r[2] for r in rows]); ax.set_xscale("log")
for yi, r in zip(yy, rows): ax.text(r[1] * 1.15, yi, f"{r[1]:,}" if r[1] != 35 else "30-40", va="center", color=INK)
ax.set_yticks(yy, [r[0] for r in rows]); ax.set_xlim(10, 2e6)
ax.set_xlabel("number of items for 10 seconds of speech (log scale)")
ax.set_title("10 seconds of speech: how many items?", color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "07_token_rates.png"), dpi=130); plt.close(fig)
print("wrote 07_latency.png, 07_error_propagation.png, 07_speech_tokens.png, 07_token_rates.png")
print("check:", [round(a, 3) for a in acc], [round(e, 3) for e in exact], dedup, [name[d] for d in dedup])
