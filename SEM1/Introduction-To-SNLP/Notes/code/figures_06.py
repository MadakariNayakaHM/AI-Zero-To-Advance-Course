"""Figures for Note 06 (speech production and the source-filter model).

Writes ../images/06_*.png. Everything is synthesised with numpy/scipy:
a Rosenberg glottal pulse train (the source) is passed through three
second-order formant resonators (the vocal-tract filter) and a first
difference (lip radiation). Run:  python3 figures_06.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import lfilter, freqz

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white"})

FS = 16000                      # sampling rate (samples per second)
BW = (80, 100, 120)             # formant bandwidths B1, B2, B3 in Hz
VOWELS = {"ɑ": (730, 1090, 2440), "i": (270, 2290, 3010), "u": (300, 870, 2240)}  # Peterson & Barney, men


# ---------------------------------------------------------------- DSP helpers
def rosenberg_pulse(T0, open_frac=0.4, close_frac=0.16):
    """One period (T0 samples) of a Rosenberg glottal-flow pulse."""
    n1, n2 = int(round(open_frac * T0)), int(round(close_frac * T0))
    g = np.zeros(T0)
    n = np.arange(n1 + 1)
    g[: n1 + 1] = 0.5 * (1 - np.cos(np.pi * n / n1))            # opening phase
    n = np.arange(1, n2 + 1)
    g[n1 + 1 : n1 + n2 + 1] = np.cos(np.pi * n / (2 * n2))       # closing phase
    return g


def glottal_train(F0, dur):
    T0 = int(round(FS / F0))
    reps = int(np.ceil(dur * FS / T0))
    return np.tile(rosenberg_pulse(T0), reps)[: int(dur * FS)]


def resonator(F, B):
    """Two-pole resonator with unity gain at 0 Hz: returns (b, a)."""
    r, th = np.exp(-np.pi * B / FS), 2 * np.pi * F / FS
    a = np.array([1.0, -2 * r * np.cos(th), r * r])
    return np.array([a.sum()]), a


def vocal_tract(formants, bws=BW):
    b, a = np.array([1.0]), np.array([1.0])
    for F, B in zip(formants, bws):
        bi, ai = resonator(F, B)
        b, a = np.convolve(b, bi), np.convolve(a, ai)
    return b, a


RAD = (np.array([1.0, -1.0]), np.array([1.0]))      # lip radiation: first difference


def vowel(formants, F0=100, dur=0.5):
    g = glottal_train(F0, dur)
    b, a = vocal_tract(formants)
    return lfilter(RAD[0], RAD[1], lfilter(b, a, g))


def spectrum_db(x, nfft=16384):
    """Hann-windowed magnitude spectrum, normalised so a harmonic's peak = its complex amplitude."""
    w = np.hanning(len(x))
    X = np.abs(np.fft.rfft(x * w, nfft)) / w.sum()
    return np.fft.rfftfreq(nfft, 1 / FS), 20 * np.log10(X + 1e-12)


def envelope_db(formants, F0, f, source=True, tract=True, radiation=True):
    """Exact envelope |P(f) H(f) R(f)| / T0 of the periodic synthetic vowel."""
    T0 = int(round(FS / F0))
    w = 2 * np.pi * f / FS
    H = np.ones_like(f, dtype=complex)
    if source:
        H *= freqz(rosenberg_pulse(T0), [1.0], worN=w)[1] / T0
    if tract:
        b, a = vocal_tract(formants)
        H *= freqz(b, a, worN=w)[1]
    if radiation:
        H *= freqz(*RAD, worN=w)[1]
    return 20 * np.log10(np.abs(H) + 1e-12)


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=130)
    plt.close(fig)


# ------------------------------------------- 1. the glottal source (time + frequency)
F0 = 100
T0 = FS // F0
g = glottal_train(F0, 0.5)
dg = lfilter(*RAD, g)
t_ms = np.arange(len(g)) / FS * 1000
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
axes[0].plot(t_ms[:480], g[:480], color=BLUE, lw=2)
axes[0].annotate("", xy=(10, 1.08), xytext=(0, 1.08), arrowprops=dict(arrowstyle="<->", color=ORANGE))
axes[0].text(5, 1.12, "T0 = 10 ms", ha="center", color=ORANGE)
axes[0].text(2.2, 0.45, "open", color=MUTED, fontsize=9, ha="center")
axes[0].text(7.8, 0.06, "closed", color=MUTED, fontsize=9, ha="center")
axes[0].set_ylim(-0.05, 1.25)
axes[0].set_title("(a) glottal airflow: 3 Rosenberg pulses", color=INK, fontsize=11)
axes[0].set_xlabel("time (ms)")
axes[1].plot(t_ms[:480], dg[:480], color=BLUE, lw=2)
axes[1].set_title("(b) after lip radiation (rate of change)", color=INK, fontsize=11)
axes[1].set_xlabel("time (ms)")
axes[1].set_ylim(-0.08, 0.03)
axes[1].annotate("sharp closure =\nthe 'kick' each period", xy=(5.7, dg[:160].min()), xytext=(7.5, -0.074),
                 color=ORANGE, fontsize=9, arrowprops=dict(arrowstyle="->", color=ORANGE))
f, S = spectrum_db(g[:4000])
env = envelope_db(None, F0, f, tract=False, radiation=False)
ref = S.max()
axes[2].plot(f, S - ref, color=BLUE, lw=1)
axes[2].plot(f, env - ref, color=ORANGE, lw=1.6, ls="--", label="envelope of one pulse")
axes[2].set_xlim(0, 4000)
axes[2].set_ylim(-80, 5)
axes[2].set_xlabel("frequency (Hz)")
axes[2].set_ylabel("dB re strongest harmonic")
axes[2].set_title("(c) spectrum of (a): harmonics every 100 Hz", color=INK, fontsize=11)
axes[2].legend(frameon=False, fontsize=9)
for ax in axes:
    style(ax)
save(fig, "06_glottal_source.png")

# ------------------------------------------- 2. the vocal-tract filter for /ɑ/
f = np.linspace(1, FS / 2, 4000)
w = 2 * np.pi * f / FS
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for k, (F, B) in enumerate(zip(VOWELS["ɑ"], BW), 1):
    hk = 20 * np.log10(np.abs(freqz(*resonator(F, B), worN=w)[1]))
    ax.plot(f, hk, lw=1.2, ls=":", color=MUTED)
    ax.text(F + (-25 if k == 1 else 25 if k == 2 else 0), hk.max() + 9, f"F{k}={F} Hz\nB{k}={B} Hz",
            ha=("right" if k == 1 else "left" if k == 2 else "center"), fontsize=9, color=MUTED)
H = envelope_db(VOWELS["ɑ"], F0, f, source=False, radiation=False)
ax.plot(f, H, color=BLUE, lw=2.2, label="cascade H(f) = H1·H2·H3")
ax.set_xlim(0, 4000)
ax.set_ylim(-30, 45)
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("gain (dB)")
ax.set_title("Vocal-tract filter for /ɑ/: three resonators in a chain (dotted = each alone)", color=INK, fontsize=11)
ax.legend(frameon=False, loc="lower left")
style(ax)
save(fig, "06_vocal_tract_filter.png")

# ------------------------------------------- 3. source x filter = vowel
x = vowel(VOWELS["ɑ"], F0=100)
f, Sx = spectrum_db(x[2000:6000])
_, Sg = spectrum_db(dg[2000:6000])
fig = plt.figure(figsize=(13, 7.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
ref = Sg.max()
ax1.plot(f, Sg - ref, color=BLUE, lw=1)
ax1.plot(f, envelope_db(None, 100, f, tract=False) - ref, color=ORANGE, ls="--", lw=1.5)
ax1.set_title("SOURCE: glottal pulses (+ radiation)\nevenly spaced harmonics, smooth fall", color=INK, fontsize=10.5)
ax2.plot(f, envelope_db(VOWELS["ɑ"], 100, f, source=False, radiation=False), color=AQUA, lw=2)
for k, F in enumerate(VOWELS["ɑ"], 1):
    ax2.axvline(F, color=MUTED, ls=":", lw=1)
    ax2.text(F, 41, f"F{k}", ha="center", color=INK, fontsize=9)
ax2.set_title("FILTER: vocal tract for /ɑ/\nthree resonance peaks (formants)", color=INK, fontsize=10.5)
ref = Sx.max()
ax3.plot(f, Sx - ref, color=BLUE, lw=1)
ax3.plot(f, envelope_db(VOWELS["ɑ"], 100, f) - ref, color=ORANGE, ls="--", lw=1.5, label="envelope")
for k, F in enumerate(VOWELS["ɑ"], 1):
    ax3.axvline(F, color=MUTED, ls=":", lw=1)
ax3.set_title("OUTPUT: the vowel /ɑ/\nharmonics (pitch) under formant envelope", color=INK, fontsize=10.5)
ax3.legend(frameon=False, fontsize=9, loc="upper right")
for ax, lo, hi in ((ax1, -60, 5), (ax2, -30, 48), (ax3, -80, 5)):
    ax.set_xlim(0, 4000)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("frequency (Hz)")
    style(ax)
ax1.set_ylabel("level (dB re strongest harmonic)")
fig.text(0.355, 0.75, "×", fontsize=26, color=ORANGE, ha="center")
fig.text(0.683, 0.75, "=", fontsize=26, color=ORANGE, ha="center")
ax4 = fig.add_subplot(gs[1, :])
seg = x[3200:3200 + 480]
ax4.plot(np.arange(480) / FS * 1000, seg / np.abs(seg).max(), color=BLUE, lw=1.4)
pk = [p * 160 + np.argmax(np.abs(seg[p * 160:(p + 1) * 160])) for p in range(3)]   # strongest kick per period
for p in pk:
    ax4.axvline(p / 16, color=MUTED, lw=0.8, ls=":")
ax4.annotate("", xy=(pk[2] / 16, 1.08), xytext=(pk[1] / 16, 1.08), arrowprops=dict(arrowstyle="<->", color=ORANGE))
ax4.text((pk[1] + pk[2]) / 32, 1.13, "one pitch period T0 = 10 ms  →  F0 = 100 Hz", ha="center", color=ORANGE)
ax4.set_ylim(-1.2, 1.3)
ax4.set_xlabel("time (ms)")
ax4.set_ylabel("amplitude")
ax4.set_title("Waveform of the synthetic /ɑ/ (30 ms): each glottal closure 'kicks' the tract, "
              "which rings at its formants and decays until the next kick", color=INK, fontsize=10.5)
style(ax4)
save(fig, "06_source_filter_vowel.png")

# ------------------------------------------- 4. pitch vs vowel: what changes what
fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True, sharey=True)
for i, v in enumerate(("ɑ", "i")):
    for j, F0x in enumerate((100, 200)):
        ax = axes[i, j]
        y = vowel(VOWELS[v], F0=F0x)
        f, S = spectrum_db(y[2000:6000])
        ref = S.max()
        ax.plot(f, S - ref, color=BLUE, lw=0.9)
        ax.plot(f, envelope_db(VOWELS[v], F0x, f) - ref, color=ORANGE, ls="--", lw=1.5)
        for F in VOWELS[v]:
            ax.axvline(F, color=MUTED, ls=":", lw=1)
        ax.set_title(f"/{v}/ at F0 = {F0x} Hz: harmonics {F0x} Hz apart", color=INK, fontsize=10.5)
        ax.set_xlim(0, 4000)
        ax.set_ylim(-80, 5)
        style(ax)
for ax in axes[1]:
    ax.set_xlabel("frequency (Hz)")
for ax in axes[:, 0]:
    ax.set_ylabel("dB re strongest harmonic")
fig.suptitle("Change the pitch (left → right): the comb spacing changes, the envelope stays.  "
             "Change the vowel (top → bottom): the envelope changes.", color=INK, fontsize=11)
save(fig, "06_pitch_vs_vowel.png")

# ------------------------------------------- 5. voiced vs unvoiced
rng = np.random.default_rng(0)
noise = rng.standard_normal(int(0.5 * FS))
b_s, a_s = resonator(5000, 1500)
s_sound = lfilter([1, -1], [1], lfilter(b_s, a_s, noise))   # crude /s/: noise + high resonance
v = vowel(VOWELS["ɑ"], F0=100)


def zcr(x):
    return np.mean(np.abs(np.diff(np.sign(x))) > 0)


fig, axes = plt.subplots(2, 2, figsize=(12, 6.4))
for col, (name, sig, colr) in enumerate((("voiced /ɑ/ (vocal folds vibrate)", v, BLUE),
                                        ("unvoiced /s/-like hiss (folds apart, turbulence)", s_sound, ORANGE))):
    seg = sig[4000:4480] / np.abs(sig[4000:4480]).max()
    axes[0, col].plot(np.arange(480) / FS * 1000, seg, color=colr, lw=1.2)
    axes[0, col].set_title(name, color=INK, fontsize=10.5)
    axes[0, col].set_xlabel("time (ms)")
    axes[0, col].text(0.99, 0.04, f"zero-crossing rate = {zcr(sig[2000:6000]):.3f} per sample",
                      transform=axes[0, col].transAxes, ha="right", fontsize=9, color=INK,
                      bbox=dict(fc="white", ec=GRID))
    f, S = spectrum_db(sig[2000:6000] / np.abs(sig[2000:6000]).max())
    axes[1, col].plot(f, S, color=colr, lw=0.8)
    axes[1, col].set_xlim(0, 8000)
    axes[1, col].set_ylim(-90, -10)
    axes[1, col].set_xlabel("frequency (Hz)")
    axes[1, col].set_ylabel("level (dB)")
    axes[1, col].set_title("periodic: harmonic comb, energy below 3.5 kHz" if col == 0 else
                           "aperiodic: no harmonics, energy mostly above 3 kHz", color=INK, fontsize=10.5)
for ax in axes.flat:
    style(ax)
save(fig, "06_voiced_unvoiced.png")

# ------------------------------------------- 6. measuring pitch by autocorrelation
seg = x[2000:2000 + 640]                      # 40 ms frame of /ɑ/ at 100 Hz
seg = seg - seg.mean()
ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
ac /= ac[0]
lo, hi = FS // 400, FS // 60                  # search 60..400 Hz
lag = lo + np.argmax(ac[lo:hi])
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(np.arange(640) / FS * 1000, seg, color=BLUE, lw=1.2)
axes[0].set_title("a 40 ms frame of /ɑ/", color=INK, fontsize=11)
axes[0].set_xlabel("time (ms)")
axes[1].plot(np.arange(len(ac)), ac, color=BLUE, lw=1.4)
axes[1].axvspan(lo, hi, color=AQUA, alpha=0.12, label="search range 60-400 Hz")
axes[1].plot(lag, ac[lag], "o", color=ORANGE, ms=9)
axes[1].annotate(f"peak at lag {lag} samples\nF0 = {FS} / {lag} = {FS / lag:.0f} Hz", (lag, ac[lag]),
                 xytext=(lag + 40, ac[lag] - 0.05), color=INK, fontsize=10)
axes[1].set_xlim(0, 500)
axes[1].set_xlabel("lag k (samples)")
axes[1].set_ylabel("normalised autocorrelation")
axes[1].set_title("autocorrelation: the signal matches itself one period later", color=INK, fontsize=11)
axes[1].legend(frameon=False, loc="lower right", fontsize=9)
for ax in axes:
    style(ax)
save(fig, "06_autocorr_pitch.png")

print("wrote", sorted(p for p in os.listdir(OUT) if p.startswith("06_")))
print("ZCR voiced %.3f unvoiced %.3f, autocorr lag %d -> %.1f Hz" %
      (zcr(v[2000:6000]), zcr(s_sound[2000:6000]), lag, FS / lag))
