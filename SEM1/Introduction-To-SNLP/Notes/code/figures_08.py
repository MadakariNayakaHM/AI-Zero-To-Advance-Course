"""Figures for Note 08 (speech acquisition and the nature of the speech signal).

Writes ../images/08_*.png and prints every number quoted in the note.
Uses numpy, scipy and matplotlib only.

Run:  python3 figures_08.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import lfilter, butter, sosfilt, decimate, welch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, INK, MUTED, RED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#c0392b"
plt.rcParams.update({"font.size": 11, "figure.facecolor": "white"})


# ---------------------------------------------------------------- helpers
def quantise(x, bits):
    """Uniform mid-rise quantiser with 2**bits levels covering [-1, 1)."""
    L = 2 ** bits
    step = 2.0 / L
    idx = np.clip(np.floor(x / step), -L // 2, L // 2 - 1)
    return (idx + 0.5) * step


def snr_db(clean, noisy):
    err = noisy - clean
    return 10 * np.log10(np.sum(clean ** 2) / np.sum(err ** 2))


def resonator(x, f, bw, fs):
    """Two-pole resonator (one formant) with centre f and bandwidth bw, unity gain at DC scaled."""
    r = np.exp(-np.pi * bw / fs)
    th = 2 * np.pi * f / fs
    return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)


def synth_vowel(dur, fs, f0=125, formants=((700, 80), (1220, 90), (2600, 120))):
    """Voiced sound: impulse train -> glottal pulse shaping -> formant resonators -> lip radiation."""
    n = int(dur * fs)
    src = np.zeros(n)
    src[:: int(round(fs / f0))] = 1.0
    y = lfilter([1], [1, -0.98], lfilter([1], [1, -0.98], src))   # glottal pulse shaping (smooth pulses)
    for f, bw in formants:
        y = resonator(y, f, bw, fs)
    y = lfilter([1, -1], [1], y)          # lip radiation: a simple high-pass (first difference)
    return y / np.max(np.abs(y))


def synth_fricative(dur, fs, rng, lo=3500):
    """Unvoiced /s/-like sound: white noise, high-passed above `lo` Hz."""
    n = int(dur * fs)
    sos = butter(6, lo, btype="highpass", fs=fs, output="sos")
    y = sosfilt(sos, rng.standard_normal(n))
    return y / np.max(np.abs(y))


def make_utterance(fs=16000, seed=0):
    """silence 0.3 s | voiced 0.4 s | unvoiced 0.3 s | silence 0.2 s."""
    rng = np.random.default_rng(seed)
    parts = [
        ("silence", 0.002 * rng.standard_normal(int(0.3 * fs))),
        ("voiced", 0.8 * synth_vowel(0.4, fs)),
        ("unvoiced", 0.3 * synth_fricative(0.3, fs, rng)),
        ("silence", 0.002 * rng.standard_normal(int(0.2 * fs))),
    ]
    x = np.concatenate([p for _, p in parts])
    labels = np.concatenate([[name] * len(p) for name, p in parts])
    return x, labels


def frames(x, flen, hop):
    n = 1 + (len(x) - flen) // hop
    idx = np.arange(flen)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def short_time_energy(x, flen, hop):
    return np.sum(frames(x, flen, hop) ** 2, axis=1)


def zcr(x, flen, hop):
    """Fraction of adjacent sample pairs whose signs differ, per frame."""
    fr = np.sign(frames(x, flen, hop))
    fr[fr == 0] = 1
    return np.mean(fr[:, 1:] != fr[:, :-1], axis=1)


# ---------------------------------------------------------------- figure 1: sampling a sine (slide 23 numbers)
def fig_aliasing():
    t = np.linspace(0, 2, 4001)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, fs, title in [(axes[0], 10, "fs = 10 Hz  (> 2 x 2 Hz = 4 Hz): samples trace the 2 Hz wave"),
                          (axes[1], 3, "fs = 3 Hz  (< 4 Hz): the same samples fit a 1 Hz wave, aliasing")]:
        ts = np.arange(0, 2 + 1e-9, 1 / fs)
        ax.plot(t, np.cos(2 * np.pi * 2 * t), color=BLUE, lw=1.6, label="true signal: cos(2π·2·t)")
        if fs == 3:
            ax.plot(t, np.cos(2 * np.pi * 1 * t), color=ORANGE, lw=1.6, ls="--", label="alias: cos(2π·1·t)")
        ax.stem(ts, np.cos(2 * np.pi * 2 * ts), linefmt=INK, markerfmt="o", basefmt=" ", label=f"samples at {fs} Hz")
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("amplitude")
        ax.legend(loc="upper right", fontsize=9)
        ax.set_ylim(-1.3, 1.6)
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "08_aliasing_sine.png"), dpi=130)
    plt.close(fig)
    # identical samples check
    ts = np.arange(0, 2 + 1e-9, 1 / 3)
    print("max |cos(2pi2t) - cos(2pi1t)| at fs=3 Hz samples:",
          np.max(np.abs(np.cos(2 * np.pi * 2 * ts) - np.cos(2 * np.pi * 1 * ts))))


# ---------------------------------------------------------------- figure 2: alias frequency by FFT
def alias_freq(f, fs):
    """Frequency (0..fs/2) at which a real tone of frequency f appears after sampling at fs."""
    r = f % fs
    return min(r, fs - r)


def fig_fold():
    fs = 10000
    fin = np.linspace(0, 20000, 2001)
    fa = [alias_freq(f, fs) for f in fin]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(fin / 1000, np.array(fa) / 1000, color=BLUE, lw=2)
    ax.axhline(fs / 2000, color=MUTED, ls=":", lw=1)
    ax.axvline(fs / 2000, color=RED, ls="--", lw=1)
    ax.text(fs / 2000 + 0.15, 0.3, "Nyquist frequency fs/2 = 5 kHz", color=RED, fontsize=9)
    for f in (3000, 7000, 13000, 17000):
        ax.plot(f / 1000, alias_freq(f, fs) / 1000, "o", color=ORANGE)
        ax.annotate(f"{f/1000:g} kHz → {alias_freq(f, fs)/1000:g} kHz", (f / 1000, alias_freq(f, fs) / 1000),
                    textcoords="offset points", xytext=(4, 8), fontsize=9)
    ax.set_xlabel("true tone frequency (kHz)")
    ax.set_ylabel("frequency seen after sampling (kHz)")
    ax.set_title("Frequency folding at fs = 10 kHz: every tone lands somewhere in 0 to 5 kHz")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "08_frequency_folding.png"), dpi=130)
    plt.close(fig)
    # FFT check of the worked example: 7 kHz tone at fs = 10 kHz
    n = 10000
    x = np.cos(2 * np.pi * 7000 * np.arange(n) / fs)
    spec = np.abs(np.fft.rfft(x))
    print("FFT peak of a 7 kHz tone sampled at 10 kHz:", np.fft.rfftfreq(n, 1 / fs)[np.argmax(spec)], "Hz")
    print("alias of 2 Hz at fs = 3 Hz:", alias_freq(2, 3), "Hz")


# ---------------------------------------------------------------- figure 3: quantisation
def fig_quantisation():
    t = np.linspace(0, 1, 2000, endpoint=False)
    x = 0.999 * np.sin(2 * np.pi * 2 * t)
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.5), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    for j, b in enumerate((1, 2, 3)):
        q = quantise(x, b)
        axes[0, j].plot(t, x, color=MUTED, lw=1, label="analog")
        axes[0, j].plot(t, q, color=BLUE, lw=1.6, label=f"{b}-bit ({2**b} levels)")
        for lev in (np.arange(2 ** b) + 0.5) * (2 / 2 ** b) - 1:
            axes[0, j].axhline(lev, color=ORANGE, lw=0.5, ls=":")
        axes[0, j].set_title(f"b = {b} bit{'s' if b > 1 else ''}\nq = {2**b} levels, step Δ = {2/2**b:g}")
        axes[0, j].legend(fontsize=8, loc="lower left")
        axes[1, j].plot(t, q - x, color=RED, lw=1)
        axes[1, j].set_ylim(-0.55, 0.55)
        axes[1, j].set_xlabel("time (s)")
    axes[0, 0].set_ylabel("amplitude")
    axes[1, 0].set_ylabel("error e = Q(x) − x")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "08_quantisation_levels.png"), dpi=130)
    plt.close(fig)


def fig_snr():
    n = 200000
    x = 0.999 * np.sin(2 * np.pi * 0.0123457 * np.arange(n) + 0.3)   # full-scale sine, frequency not a ratio of small integers
    bits = np.arange(1, 17)
    meas = np.array([snr_db(x, quantise(x, b)) for b in bits])
    theory = 6.02 * bits + 1.76
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(bits, theory, color=MUTED, lw=2, label="formula 6.02·b + 1.76 dB")
    ax.plot(bits, meas, "o", color=BLUE, label="measured (full-scale sine)")
    ax.set_xlabel("bits per sample b")
    ax.set_ylabel("SNR (dB)")
    ax.set_xticks(bits)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("Every extra bit buys about 6 dB of signal-to-quantisation-noise ratio")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "08_snr_vs_bits.png"), dpi=130)
    plt.close(fig)
    print("bits | measured SNR | formula")
    for b, m, th in zip(bits, meas, theory):
        print(f"{b:4d} | {m:7.2f} | {th:7.2f}")


# ---------------------------------------------------------------- figure 4: resampling a fricative
def fig_fricative_rates():
    fs = 16000
    rng = np.random.default_rng(1)
    s = synth_fricative(0.5, fs, rng)
    f16 = np.fft.rfftfreq(len(s), 1 / fs)
    P16 = np.abs(np.fft.rfft(s)) ** 2
    frac_above_4k = P16[f16 > 4000].sum() / P16.sum()
    good = decimate(s, 2, ftype="fir", zero_phase=True)    # anti-alias filter, then keep every 2nd sample
    bad = s[::2]                                            # no filter: just drop samples

    def psd_db(v, rate):
        f, p = welch(v, fs=rate, nperseg=512)               # averaged (smooth) power spectrum
        return f, 10 * np.log10(p / ref + 1e-15)

    ref = welch(s, fs=fs, nperseg=512)[1].max()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    axes[0].plot(*psd_db(s, fs), color=BLUE)
    axes[0].axvline(4000, color=RED, ls="--", lw=1)
    axes[0].set_title("/s/-like noise at fs = 16 kHz\n(shown up to 8 kHz)")
    axes[1].plot(*psd_db(good, 8000), color=AQUA)
    axes[1].set_title("resampled to 8 kHz WITH anti-alias filter\n(energy above 4 kHz is simply gone)")
    axes[2].plot(*psd_db(bad, 8000), color=ORANGE)
    axes[2].set_title("8 kHz by dropping samples, NO filter\n(4 to 8 kHz folds back into 0 to 4 kHz)")
    for ax in axes:
        ax.set_xlabel("frequency (Hz)")
        ax.grid(alpha=0.3)
        ax.set_ylim(-100, 5)
    axes[0].set_ylabel("power (dB, relative)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "08_fricative_resampling.png"), dpi=130)
    plt.close(fig)
    pg = np.sum(good ** 2) / len(good)
    pb = np.sum(bad ** 2) / len(bad)
    ps = np.sum(s ** 2) / len(s)
    print(f"/s/ energy above 4 kHz: {100*frac_above_4k:.2f} %")
    print(f"mean power kept: with filter {100*pg/ps:.2f} %, without filter {100*pb/ps:.2f} %")


# ---------------------------------------------------------------- figure 5: source-filter
def fig_source_filter():
    fs = 16000
    n = int(0.04 * fs)
    src = np.zeros(n)
    src[:: fs // 125] = 1.0
    v = synth_vowel(0.04, fs)
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    t = np.arange(n) / fs * 1000
    axes[0, 0].stem(t, src, linefmt=BLUE, markerfmt=" ", basefmt=" ")
    axes[0, 0].set_title("source: pulse train, one every 8 ms (F0 = 125 Hz)")
    axes[0, 1].plot(t, v, color=BLUE)
    axes[0, 1].set_title("output: vowel-like waveform (same 8 ms period)")
    for ax in axes[0]:
        ax.set_xlabel("time (ms)")
    long = synth_vowel(1.0, fs)
    f = np.fft.rfftfreq(len(long), 1 / fs)
    P = 20 * np.log10(np.abs(np.fft.rfft(long * np.hanning(len(long)))) + 1e-9)
    P -= P.max()
    axes[1, 0].plot(f, P, color=BLUE, lw=0.6)
    axes[1, 0].set_xlim(0, 4000)
    axes[1, 0].set_ylim(-90, 5)
    axes[1, 0].set_title("spectrum: harmonics every 125 Hz")
    axes[1, 1].plot(f, P, color=BLUE, lw=0.6)
    for F, yy in ((700, -60), (1220, -10), (2600, -10)):
        axes[1, 1].axvline(F, color=ORANGE, ls="--", lw=1)
        axes[1, 1].text(F + 60, yy, f"{F} Hz", color=ORANGE, fontsize=9)
    axes[1, 1].set_xlim(0, 8000)
    axes[1, 1].set_ylim(-90, 5)
    axes[1, 1].set_title("envelope peaks = formants (vocal-tract resonances)")
    for ax in axes[1]:
        ax.set_xlabel("frequency (Hz)")
    axes[1, 0].set_ylabel("dB (relative)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "08_source_filter.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- figure 6: energy and ZCR
def fig_energy_zcr():
    fs = 16000
    x, labels = make_utterance(fs)
    flen, hop = int(0.025 * fs), int(0.010 * fs)
    E = short_time_energy(x, flen, hop)
    Z = zcr(x, flen, hop)
    centre = (np.arange(len(E)) * hop + flen / 2) / fs
    starts = np.arange(len(E)) * hop
    first, last = labels[starts], labels[starts + flen - 1]
    lab_frames = np.where(first == last, first, "mixed")     # frames that straddle a boundary are "mixed"
    colors = {"silence": MUTED, "voiced": BLUE, "unvoiced": ORANGE}
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    t = np.arange(len(x)) / fs
    axes[0].plot(t, x, color=INK, lw=0.5)
    for a, b, name in [(0, 0.3, "silence"), (0.3, 0.7, "voiced"), (0.7, 1.0, "unvoiced"), (1.0, 1.2, "silence")]:
        for ax in axes:
            ax.axvspan(a, b, color=colors[name], alpha=0.10)
        axes[0].text((a + b) / 2, 0.9, name, ha="center", color=colors[name], weight="bold")
    axes[0].set_ylabel("amplitude")
    axes[0].set_ylim(-1.05, 1.1)
    axes[0].set_title("Synthetic utterance (fs = 16 kHz): 25 ms frames, 10 ms hop")
    axes[1].plot(centre, E, color=BLUE)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("short-time energy")
    axes[2].plot(centre, Z, color=ORANGE)
    axes[2].set_ylabel("zero-crossing rate\n(crossings per sample)")
    axes[2].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "08_energy_zcr.png"), dpi=130)
    plt.close(fig)
    print("frames:", len(E), "frame length", flen, "hop", hop)
    for name in ("silence", "voiced", "unvoiced"):
        m = lab_frames == name
        print(f"{name:9s} frames fully inside: {m.sum()}")
        print(f"{name:9s} mean energy {E[m].mean():.4g}   mean ZCR {Z[m].mean():.4f}  ({Z[m].mean()*fs:.0f} crossings/s)")


if __name__ == "__main__":
    fig_aliasing()
    fig_fold()
    fig_quantisation()
    fig_snr()
    fig_fricative_rates()
    fig_source_filter()
    fig_energy_zcr()
    print("figures written to", os.path.abspath(OUT))
