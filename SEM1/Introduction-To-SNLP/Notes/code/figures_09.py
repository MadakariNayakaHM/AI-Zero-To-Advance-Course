"""Figures for Note 09 (speech feature extraction). Writes ../images/09_*.png.

Everything is implemented from scratch with numpy/scipy (no librosa):
a synthetic utterance, framing, windows, STFT, spectrograms, the cepstrum,
the mel scale, a mel filterbank and the full MFCC pipeline.
Run:  python3 figures_09.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import lfilter, butter

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white",
                     "axes.titlesize": 10.5, "axes.titlecolor": INK})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=130)
    plt.close(fig)
    print("wrote", name)

# ---------------------------------------------------------------------------
# 1. The synthetic utterance: /ɑ/ (F0 125 Hz) | silence | /s/-like noise | /i/ (F0 160 Hz)
# ---------------------------------------------------------------------------
FS = 16000

def vowel(formants, f0, dur, fs=FS, bws=(60, 90, 120)):
    """Glottal pulse train -> glottal low-pass (two poles at 0.95) -> formant resonators
    -> lip radiation (1 - 0.98 z^-1). Net spectral tilt is about -6 dB per octave, as in real voiced speech."""
    n = int(round(fs * dur))
    e = np.zeros(n)
    e[:: int(round(fs / f0))] = 1.0                       # one impulse per pitch period
    g = lfilter([1.0], [1.0, -1.9, 0.9025], e)              # (1 - 0.95 z^-1)^-2: spectral tilt
    y = g
    for F, B in zip(formants, bws):                         # two-pole resonator per formant
        r, th = np.exp(-np.pi * B / fs), 2 * np.pi * F / fs
        y = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], y)
    y = lfilter([1.0, -0.98], [1.0], y)                     # lip radiation: +6 dB/octave
    return y / np.max(np.abs(y))

def fade(x, fs=FS, ms=5):
    k = int(fs * ms / 1000)
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    x = x.copy(); x[:k] *= w; x[-k:] *= w[::-1]
    return x

def make_utterance(fs=FS, seed=0):
    rng = np.random.default_rng(seed)
    a = 0.8 * fade(vowel((730, 1090, 2440), 125, 0.35, fs))           # 0.00-0.35 s
    sil = 0.002 * rng.standard_normal(int(0.15 * fs))                  # 0.35-0.50 s
    b, aa = butter(4, 4000, btype="high", fs=fs)
    s = lfilter(b, aa, rng.standard_normal(int(0.15 * fs)))
    s = 0.25 * fade(s / np.max(np.abs(s)))                             # 0.50-0.65 s
    i = 0.7 * fade(vowel((270, 2290, 3010), 160, 0.35, fs))           # 0.65-1.00 s
    return np.concatenate([a, sil, s, i])

# ---------------------------------------------------------------------------
# 2. The MFCC pipeline, step by step
# ---------------------------------------------------------------------------
def pre_emphasis(x, alpha=0.97):
    return np.append(x[0], x[1:] - alpha * x[:-1])

def frame_signal(x, L=400, H=160):
    n_frames = 1 + (len(x) - L) // H
    idx = np.arange(L)[None, :] + H * np.arange(n_frames)[:, None]
    return x[idx]

def hamming(N):
    n = np.arange(N)
    return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))

def hann(N):
    n = np.arange(N)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / (N - 1))

def power_spectrum(frames, nfft=512):
    return np.abs(np.fft.rfft(frames, n=nfft, axis=-1)) ** 2

def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, float) / 700.0)

def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, float) / 2595.0) - 1.0)

def mel_filterbank(n_mels=26, nfft=512, fs=FS, fmin=0.0, fmax=None):
    fmax = fs / 2 if fmax is None else fmax
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fk = np.arange(nfft // 2 + 1) * fs / nfft
    H = np.zeros((n_mels, len(fk)))
    for m in range(n_mels):
        lo, c, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (fk - lo) / (c - lo)
        down = (hi - fk) / (hi - c)
        H[m] = np.maximum(0.0, np.minimum(up, down))
    return H, edges

def dct_matrix(M, K):
    """Orthonormal DCT-II: c_k = a_k * sum_m y_m cos(pi k (2m+1) / (2M))."""
    k = np.arange(K)[:, None]; m = np.arange(M)[None, :]
    C = np.sqrt(2.0 / M) * np.cos(np.pi * k * (2 * m + 1) / (2 * M))
    C[0] /= np.sqrt(2.0)
    return C

def deltas(c, N=2):
    T = c.shape[0]
    p = np.pad(c, ((N, N), (0, 0)), mode="edge")
    num = sum(n * (p[N + n: N + n + T] - p[N - n: N - n + T]) for n in range(1, N + 1))
    return num / (2 * sum(n * n for n in range(1, N + 1)))

def mfcc_pipeline(x, fs=FS, L=400, H=160, nfft=512, n_mels=26, n_mfcc=13, alpha=0.97):
    y = pre_emphasis(x, alpha)
    fr = frame_signal(y, L, H)
    win = fr * hamming(L)
    P = power_spectrum(win, nfft)
    FB, _ = mel_filterbank(n_mels, nfft, fs)
    E = P @ FB.T
    logE = 10 * np.log10(np.maximum(E, 1e-10))
    C = logE @ dct_matrix(n_mels, n_mfcc).T
    return dict(pre=y, frames=fr, windowed=win, power=P, fbank=FB, mel=E, logmel=logE, mfcc=C)

def stft_db(x, L, H, nfft, fs=FS, window=hamming):
    fr = frame_signal(x, L, H) * window(L)
    S = np.abs(np.fft.rfft(fr, n=nfft, axis=-1)) ** 2
    t = (np.arange(fr.shape[0]) * H + L / 2) / fs
    f = np.arange(nfft // 2 + 1) * fs / nfft
    return t, f, 10 * np.log10(S + 1e-10).T

if __name__ == "__main__":
    x = make_utterance()
    t = np.arange(len(x)) / FS

    # 09_synthetic_signal
    fig, ax = plt.subplots(2, 1, figsize=(10, 4.6))
    ax[0].plot(t, x, color=BLUE, lw=0.6)
    for (a, b, lab) in [(0, .35, "voiced /ɑ/  (F0 125 Hz)"), (.35, .5, "silence"),
                        (.5, .65, "unvoiced /s/-like"), (.65, 1.0, "voiced /i/  (F0 160 Hz)")]:
        ax[0].axvline(b, color=MUTED, lw=0.8, ls=":")
        ax[0].text((a + b) / 2, 0.95, lab, ha="center", va="top", fontsize=9, color=INK)
    ax[0].set(xlim=(0, 1), ylim=(-1, 1.05), xlabel="time (s)", ylabel="amplitude",
              title="The synthetic test utterance used throughout (16 kHz, 1 s = 16 000 samples)")
    z = (t >= 0.10) & (t < 0.14)
    ax[1].plot(1000 * t[z], x[z], color=BLUE, lw=1)
    for k in range(5):
        ax[1].axvline(100 + 8 * k, color=ORANGE, lw=0.8, ls="--")
    ax[1].set(xlabel="time (ms)", ylabel="amplitude",
              title="Zoom on 100-140 ms of /ɑ/: the pattern repeats every 8 ms (one pitch period, 1/125 Hz)")
    save(fig, "09_synthetic_signal.png")

    # 09_quasi_stationary: two 40 ms segments of /ɑ/ and one of /i/
    fig, ax = plt.subplots(2, 3, figsize=(12, 4.8))
    for j, (t0, lab) in enumerate([(0.10, "/ɑ/ 100-140 ms"), (0.20, "/ɑ/ 200-240 ms"), (0.80, "/i/ 800-840 ms")]):
        s = x[int(t0 * FS): int((t0 + .04) * FS)]
        ax[0, j].plot(np.arange(len(s)) / FS * 1000, s, color=BLUE, lw=0.8)
        ax[0, j].set(title=f"time domain: {lab}", xlabel="time in segment (ms)")
        Sp = np.abs(np.fft.rfft(s * hamming(len(s)), 1024))
        ax[1, j].plot(np.arange(513) * FS / 1024, 20 * np.log10(Sp + 1e-9), color=ORANGE, lw=0.8)
        ax[1, j].set(xlim=(0, 4000), ylim=(-40, 50), xlabel="frequency (Hz)", ylabel="dB", title="its spectrum")
    fig.suptitle("Quasi-stationary: two pieces of the same vowel look alike; a different vowel does not", color=INK)
    save(fig, "09_quasi_stationary.png")

    # 09_framing
    fig, ax = plt.subplots(figsize=(10, 4.2))
    seg = (t < 0.07)
    ax.plot(1000 * t[seg], x[seg], color=MUTED, lw=0.5)
    cols = [BLUE, ORANGE, AQUA, VIOLET]
    for k in range(4):
        s0 = 10 * k
        nn = np.arange(400)
        ax.plot(s0 + nn / 16, hamming(400) * 1.0 - 2.4 - 0.25 * k, color=cols[k], lw=1.4)
        yk = 1.2 + 0.45 * k
        ax.annotate("", xy=(s0 + 25, yk), xytext=(s0, yk),
                    arrowprops=dict(arrowstyle="<->", color=cols[k], lw=1.2))
        ax.text(s0 + 25.8, yk, f"frame {k}: {s0}-{s0 + 25} ms", ha="left", va="center", fontsize=8.5, color=INK)
    ax.set(xlim=(0, 70), ylim=(-3.5, 3.0), xlabel="time (ms)", yticks=[],
           title="Framing: 25 ms frames every 10 ms (hop 10 ms, overlap 15 ms); a Hamming window per frame")
    save(fig, "09_framing.png")

    # 09_vus_spectra: voiced / unvoiced / silence, linear and log magnitude
    fig, ax = plt.subplots(3, 3, figsize=(12, 7))
    for j, (t0, lab) in enumerate([(0.20, "voiced (/ɑ/)"), (0.55, "unvoiced (/s/-like)"), (0.40, "silence")]):
        s = x[int(t0 * FS): int(t0 * FS) + 480]
        ax[0, j].plot(np.arange(480) / 16, s, color=BLUE, lw=0.7)
        ax[0, j].set(title=f"{lab}: 30 ms waveform", xlabel="ms", ylim=(-1, 1))
        Sp = np.abs(np.fft.rfft(s * hamming(480), 1024)); f = np.arange(513) * FS / 1024
        ax[1, j].plot(f, Sp, color=ORANGE, lw=0.7)
        ax[1, j].set(title="linear magnitude", xlabel="Hz", ylim=(0, 60))
        ax[2, j].plot(f, 20 * np.log10(Sp + 1e-9), color=AQUA, lw=0.7)
        ax[2, j].set(title="log magnitude (dB)", xlabel="Hz", ylim=(-60, 45))
    save(fig, "09_vus_spectra.png")

    # 09_rect_sinc: rect of length T and its transform T*sinc
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for T, c in [(0.010, ORANGE), (0.030, BLUE)]:
        tt = np.linspace(-0.03, 0.03, 2001)
        ax[0].plot(1000 * tt, (np.abs(tt) <= T / 2).astype(float), color=c, lw=1.6, label=f"T = {int(T*1000)} ms")
        ff = np.linspace(-300, 300, 3001)
        ax[1].plot(ff, T * np.sinc(ff * T) * 1000, color=c, lw=1.4, label=f"T = {int(T*1000)} ms: zeros at ±{1/T:.1f} Hz")
    ax[0].set(xlabel="time (ms)", title="rectangular window rect(t/T)", ylim=(-0.1, 1.2)); ax[0].legend(frameon=False)
    ax[1].axhline(0, color=GRID, lw=0.8)
    ax[1].set(xlabel="frequency (Hz)", ylabel="× 10⁻³", title="its Fourier transform T·sinc(fT): longer window = narrower peak")
    ax[1].legend(frameon=False, fontsize=9)
    save(fig, "09_rect_sinc.png")

    # 09_true_vs_convolved: 200 Hz sine, 30 ms vs 250 ms, fs = 4 kHz, rectangular window
    fs4 = 4000
    fig, ax = plt.subplots(2, 2, figsize=(11, 5.2))
    for j, D in enumerate([0.030, 0.250]):
        n = np.arange(int(D * fs4)); s = np.sin(2 * np.pi * 200 * n / fs4)
        X = np.abs(np.fft.rfft(s, 65536)); f = np.arange(32769) * fs4 / 65536   # fine grid so the true peak top is hit
        ax[0, j].plot(f, X, color=BLUE, lw=0.9)
        ax[0, j].set(xlim=(0, 2000), title=f"{int(D*1000)} ms of a 200 Hz sine ({len(n)} samples): linear |X|, peak {X.max():.0f}")
        ax[1, j].plot(f, 20 * np.log10(X + 1e-6), color=ORANGE, lw=0.8)
        ax[1, j].set(xlim=(0, 2000), ylim=(-60, 60), xlabel="frequency (Hz)", title="log magnitude (dB)")
    fig.suptitle("True spectrum = one line at 200 Hz; what we see = that line convolved with the window's sinc", color=INK)
    save(fig, "09_true_vs_convolved.png")

    # 09_window_size: the same vowel analysed with 5, 30 and 300 ms windows
    v = vowel((730, 1090, 2440), 125, 0.5)
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True)
    for j, ms in enumerate([5, 30, 300]):
        L = int(FS * ms / 1000); s = v[1000:1000 + L] * hamming(L)
        Sp = np.abs(np.fft.rfft(s, 16384)); f = np.arange(8193) * FS / 16384
        ax[j].plot(f, 20 * np.log10(Sp / Sp.max() + 1e-9), color=[ORANGE, BLUE, AQUA][j], lw=0.8)
        ax[j].set(xlim=(0, 4000), ylim=(-70, 3), ylabel="dB", title=f"{ms} ms Hamming window ({L} samples)")
    ax[2].set_xlabel("frequency (Hz)")
    fig.suptitle("Window size: 5 ms shows only the envelope, 30 ms shows harmonics, 300 ms shows very sharp harmonics", color=INK)
    save(fig, "09_window_size.png")

    # 09_window_functions: shapes and log spectra (240 samples, as on slide 12)
    N = 240
    wins = [("rectangular", np.ones(N), MUTED), ("Hamming", hamming(N), BLUE), ("Hann (Hanning)", hann(N), ORANGE)]
    fig, ax = plt.subplots(2, 3, figsize=(12, 5.2))
    for j, (nm, w, c) in enumerate(wins):
        ax[0, j].plot(np.arange(N), w, color=c, lw=1.4); ax[0, j].set(ylim=(0, 1.1), title=f"{nm} (N = {N})", xlabel="n")
        W = np.abs(np.fft.rfft(w, 8192)); fn = np.arange(4097) / 8192
        ax[1, j].plot(fn, 20 * np.log10(W / W[0] + 1e-9), color=c, lw=0.8)
        ax[1, j].set(xlim=(0, 0.5), ylim=(-100, 3), xlabel="normalised frequency (cycles/sample)",
                     ylabel="dB re peak", title=f"|W| in dB (peak |W(0)| = {W[0]:.1f})")
    save(fig, "09_window_functions.png")

    # 09_narrow_wide
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for j, (ms, lab) in enumerate([(5, "wideband: 5 ms window"), (50, "narrowband: 50 ms window")]):
        L = int(FS * ms / 1000)
        tt, ff, S = stft_db(x, L, 16, 2048)
        ax[j].pcolormesh(tt, ff, S, shading="auto", cmap="Greys", vmin=S.max() - 70, vmax=S.max())
        ax[j].set(ylim=(0, 4000), ylabel="Hz", title=lab)
    ax[1].set_xlabel("time (s)")
    fig.suptitle("Wideband shows vertical stripes (each glottal pulse); narrowband shows horizontal lines (each harmonic)", color=INK)
    save(fig, "09_narrow_wide.png")

    # 09_cepstrum
    s = v[2000:2000 + 640] * hamming(640)                      # 40 ms of /ɑ/
    X = np.fft.rfft(s, 1024)
    logmag = np.log(np.abs(X) + 1e-12)
    c = np.fft.irfft(logmag, 1024)
    q = np.arange(1024) / FS * 1000
    lift = c.copy(); lift[30:-29] = 0
    env = np.fft.rfft(lift, 1024).real
    pk = 40 + np.argmax(c[40:400])
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    f = np.arange(513) * FS / 1024
    ax[0].plot(f, logmag, color=BLUE, lw=0.8, label="log |X(f)|")
    ax[0].plot(f, env, color=ORANGE, lw=2, label="keep only low quefrencies (< 30 samples)")
    ax[0].set(xlim=(0, 4000), xlabel="frequency (Hz)", ylabel="natural log", title="log spectrum = envelope (slow) + harmonics (fast ripple)")
    ax[0].legend(frameon=False, fontsize=9)
    ax[1].plot(q[:400], c[:400], color=BLUE, lw=0.9)
    ax[1].annotate(f"pitch peak at {q[pk]:.2f} ms\n→ F0 = {FS/pk:.0f} Hz", xy=(q[pk], c[pk]), xytext=(q[pk] + 4, 0.3),
                   arrowprops=dict(arrowstyle="->", color=INK), fontsize=9.5)
    ax[1].axvspan(0, 30 / 16, color=ORANGE, alpha=0.15)
    ax[1].text(2.1, -0.25, "← vocal tract (low quefrency)", fontsize=8.5, color=INK, va="bottom")
    ax[1].set(ylim=(-0.3, 0.6), xlabel="quefrency (ms)", title="real cepstrum of 40 ms of /ɑ/ (F0 = 125 Hz)")
    save(fig, "09_cepstrum.png")

    # 09_mel_scale
    fig, ax = plt.subplots(figsize=(8, 4))
    ff = np.linspace(0, 8000, 801)
    ax.plot(ff, hz_to_mel(ff), color=BLUE, lw=2, label="Mel(f) = 2595 log10(1 + f/700)")
    ax.plot(ff, ff, color=MUTED, lw=1, ls="--", label="mel = Hz (for comparison)")
    for fv in [500, 1000, 2000, 4000, 8000]:
        ax.plot(fv, hz_to_mel(fv), "o", color=ORANGE, ms=6)
        ax.annotate(f"{fv} Hz → {hz_to_mel(fv):.1f}", (fv, hz_to_mel(fv)), textcoords="offset points", xytext=(6, -14), fontsize=8.5)
    ax.set(xlim=(0, 8200), ylim=(0, 3200), xlabel="frequency (Hz)", ylabel="mel",
           title="The mel scale: nearly straight up to about 1 kHz, then it bends (log-like)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "09_mel_scale.png")

    # 09_mel_filterbank
    FB, edges = mel_filterbank(26, 512, FS)
    fk = np.arange(257) * FS / 512
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for m in range(26):
        ax.plot(fk, FB[m], color=BLUE if m % 2 == 0 else ORANGE, lw=1)
    ax.set(xlim=(0, 8000), xlabel="frequency (Hz)", ylabel="weight",
           title="26 triangular mel filters, 0-8000 Hz, NFFT = 512: narrow at low frequency, wide at high frequency")
    save(fig, "09_mel_filterbank.png")

    # 09_dct_basis
    C = dct_matrix(26, 13)
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for k, c_ in zip([0, 1, 2, 3, 12], [MUTED, BLUE, ORANGE, AQUA, VIOLET]):
        ax.plot(np.arange(26), C[k], "o-", ms=3, lw=1.2, color=c_, label=f"k = {k}")
    ax.set(xlabel="mel filter index m", ylabel="DCT weight",
           title="DCT-II basis rows: row k is a cosine with k half-cycles across the 26 filters")
    ax.legend(frameon=False, ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, "09_dct_basis.png")

    # 09_mfcc_pipeline: one frame (frame 20 = 200-225 ms of /ɑ/) through every stage
    R = mfcc_pipeline(x)
    k = 20
    fig, ax = plt.subplots(3, 2, figsize=(12, 9))
    seg = x[k * 160: k * 160 + 400]
    ax[0, 0].plot(np.arange(400) / 16, seg, color=MUTED, lw=0.8, label="original")
    ax[0, 0].plot(np.arange(400) / 16, R["frames"][k], color=BLUE, lw=0.8, label="pre-emphasised")
    ax[0, 0].set(title="1-2. pre-emphasis + frame blocking (frame 20: 200-225 ms)", xlabel="ms"); ax[0, 0].legend(frameon=False, fontsize=9)
    ax[0, 1].plot(np.arange(400) / 16, R["windowed"][k], color=BLUE, lw=0.8)
    ax[0, 1].plot(np.arange(400) / 16, hamming(400) * np.abs(R["frames"][k]).max(), color=ORANGE, lw=1.2, ls="--", label="Hamming shape")
    ax[0, 1].set(title="3. windowing: ends tapered to 0.08", xlabel="ms"); ax[0, 1].legend(frameon=False, fontsize=9)
    Praw = power_spectrum(seg * hamming(400))
    ax[1, 0].plot(fk, 10 * np.log10(Praw + 1e-10), color=MUTED, lw=0.7, label="without pre-emphasis")
    ax[1, 0].plot(fk, 10 * np.log10(R["power"][k] + 1e-10), color=BLUE, lw=0.8, label="with pre-emphasis")
    ax[1, 0].set(title="4-5. DFT (512 points) → power spectrum, 257 bins", xlabel="Hz", ylabel="dB"); ax[1, 0].legend(frameon=False, fontsize=9)
    ax[1, 1].bar(np.arange(26), R["mel"][k], color=BLUE, width=0.8)
    ax[1, 1].set(title="6. mel filterbank energies (26 numbers, linear)", xlabel="filter m")
    ax[2, 0].bar(np.arange(26), R["logmel"][k], color=ORANGE, width=0.8)
    ax[2, 0].set(title="7. log: 10·log10(energy) in dB", xlabel="filter m")
    ax[2, 1].bar(np.arange(13), R["mfcc"][k], color=AQUA, width=0.8)
    ax[2, 1].axhline(0, color=MUTED, lw=0.6)
    ax[2, 1].set(title="8. DCT → 13 MFCCs (c0 ... c12)", xlabel="coefficient k")
    save(fig, "09_mfcc_pipeline.png")

    # 09_mel_spectrogram_mfcc
    tt, ff, S = stft_db(pre_emphasis(x), 400, 160, 512)
    D1 = deltas(R["mfcc"])
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    tc = (np.arange(R["mfcc"].shape[0]) * 160 + 200) / FS
    ax[0].pcolormesh(tc, ff, S, shading="auto", cmap="Greys", vmin=S.max() - 80); ax[0].set(ylabel="Hz", title="linear-frequency power spectrogram in dB (257 bins × 98 frames)")
    ax[1].pcolormesh(tc, np.arange(26), R["logmel"].T, shading="auto", cmap="Blues", vmin=R["logmel"].max() - 80)
    ax[1].set(ylabel="mel filter", title="log-mel spectrogram (26 × 98)")
    ax[2].pcolormesh(tc, np.arange(13), R["mfcc"][:, :].T, shading="auto", cmap="RdBu_r",
                     vmin=-np.abs(R["mfcc"][:, 1:]).max(), vmax=np.abs(R["mfcc"][:, 1:]).max())
    ax[2].set(ylabel="k", title="MFCCs (13 × 98; colour scale set by c1-c12, so c0 saturates)")
    lim = np.abs(D1[:, 1:]).max()
    ax[3].pcolormesh(tc, np.arange(13), D1.T, shading="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[3].set(ylabel="k", xlabel="time (s)", title="delta MFCCs (N = 2): non-zero only where the sound changes")
    save(fig, "09_mel_spectrogram_mfcc.png")
