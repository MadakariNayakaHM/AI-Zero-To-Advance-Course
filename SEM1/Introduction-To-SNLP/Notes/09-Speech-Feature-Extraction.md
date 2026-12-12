# 09 · Speech Feature Extraction: From Waveform to MFCCs

> **Course:** Introduction to Speech and Natural Language Processing · speech part by Dr. Jagabandhu Mishra · IIIT Dharwad
>
> **Deck:** `5_intro_SNLP.pptx.pdf` ("Intro to SNLP, Lecture 5: Speech Feature Extraction", 24 slides). **Slide numbers in this note are PDF page numbers** (one slide per page; the deck has no printed slide numbers).
>
> **Status:** Based on the slides (no class transcript yet). Sections 2–16 follow the deck in order. Most slides are pictures or equations, so every slide was rendered and read as an image. Where the deck assumes something it never explains (the DFT, decibels, pre-emphasis, the DCT, deltas), this note fills it in and tags it 🟡 or 🔴. [Note 08](08-Speech-Acquisition-and-Signal-Nature.md) covers the recap topics on slide 2 (acquisition, sampling, quantization, voiced/unvoiced/silence); this note only gives one-line refreshers.
>
> **Code:** notebook [`code/09_feature_extraction_deep_dive.ipynb`](code/09_feature_extraction_deep_dive.ipynb) (Parts A–N; a full MFCC pipeline written from scratch in numpy/scipy, with a plot at every stage). Figures: [`code/figures_09.py`](code/figures_09.py). Every number in this note is printed by one of the two. The pipeline was cross-checked against librosa 1.0.1 (§17).
>
> **Difficulty tags:** 🟢 core / on the slides · 🟡 needs practice / exam-standard · 🔴 beyond the slides

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Recap and the Vocabulary You Need](#2-recap-and-the-vocabulary-you-need-)
3. [Speech Is Quasi-Stationary](#3-speech-is-quasi-stationary-)
4. [From Time to Frequency: the DFT and the FFT](#4-from-time-to-frequency-the-dft-and-the-fft-)
5. [Short-Term Processing: Frames, Hop and Overlap](#5-short-term-processing-frames-hop-and-overlap-)
6. [Linear vs Log Magnitude](#6-linear-vs-log-magnitude-)
7. [Voiced, Unvoiced and Silence in the Spectrum](#7-voiced-unvoiced-and-silence-in-the-spectrum-)
8. [Window Length: the Time-Frequency Trade-off](#8-window-length-the-time-frequency-trade-off-)
9. [Window Shape: Rectangular, Hamming and Hann](#9-window-shape-rectangular-hamming-and-hann-)
10. [The Spectrogram](#10-the-spectrogram-)
11. [Wideband vs Narrowband Spectrograms](#11-wideband-vs-narrowband-spectrograms-)
12. [Why Cepstral Analysis? Source and Filter](#12-why-cepstral-analysis-source-and-filter-)
13. [The Cepstrum](#13-the-cepstrum-)
14. [The Mel Scale](#14-the-mel-scale-)
15. [The MFCC Pipeline, Block by Block](#15-the-mfcc-pipeline-block-by-block-)
16. [Mel Spectrogram vs Linear vs MFCC, and Deep Learning](#16-mel-spectrogram-vs-linear-vs-mfcc-and-deep-learning-)
17. [From-Scratch Implementation and the librosa Cross-Check](#17-from-scratch-implementation-and-the-librosa-cross-check-)
18. [Beyond the Slides: LPC, Pitch Tracking, Normalisation](#18-beyond-the-slides-lpc-pitch-tracking-normalisation-)
19. [Slide Corrections](#19--slide-corrections)
20. [Real-World Case Studies](#20-real-world-case-studies-)
21. [Common Confusions](#21-️-common-confusions)
22. [Exam / Interview Questions](#22--exam--interview-questions)
23. [Practice Problems](#23--practice-problems)
24. [Cheat Sheet](#24--cheat-sheet)
25. [Go Deeper: Curated Links](#25--go-deeper-curated-links)

---

## 1. Big Picture

A microphone gives a computer a long list of numbers: 16 000 of them per second of speech at a typical sampling rate. Those numbers are a poor input for a speech recogniser. They change completely if the speaker moves the microphone, speaks louder, or simply has a different voice, even when the *word* is the same.

**Feature extraction** turns the waveform into a short list of numbers every 10 ms that keeps what matters for the task (which sound is being made) and throws away what does not (loudness, exact waveform shape, often the pitch). The lecture builds the most famous such feature, the **MFCC** (mel-frequency cepstral coefficient), one idea at a time.

> **Analogy.** A doctor does not store a patient's entire body; they write down a few measurements: height, weight, blood pressure, temperature. Those few numbers are enough to decide a lot. MFCCs are the "vital signs" of a 25 ms slice of speech: 13 numbers instead of 400 samples.

```mermaid
flowchart LR
    A["Waveform<br/>16 000 numbers/s"] --> B["Pre-emphasis<br/>boost highs"]
    B --> C["Frame blocking<br/>25 ms every 10 ms"]
    C --> D["Windowing<br/>Hamming"]
    D --> E["DFT / FFT<br/>→ power spectrum"]
    E --> F["Mel filterbank<br/>26 bands"]
    F --> G["log( )"]
    G --> H["DCT<br/>keep 13"]
    H --> I["MFCC vector<br/>+ deltas = 39"]
    G -. "stop here" .-> J["Log-mel spectrogram<br/>(deep learning input)"]
```

The deck's route to that diagram (slide 20) is a chain of "why" questions, and this note follows it:

| Question | Answer | Slides |
|---|---|---|
| Why not use the waveform directly? | The useful information is in the **frequencies**, which you cannot see in the waveform | 4 |
| Why not one Fourier transform of the whole recording? | Speech changes every few tens of ms, so analyse **short frames** (the STFT) | 3, 4, 7, 8 |
| Why log? | Loud components hide quiet ones on a linear scale | 5, 6 |
| How long should a frame be, and what shape? | A trade-off between time and frequency detail; a tapered window (Hamming) | 9–12 |
| How do we look at all frames at once? | The **spectrogram** | 13–15 |
| How do we separate the voice source from the vocal tract? | The **cepstrum** (log turns multiplication into addition) | 16–18 |
| How do we mimic the ear? | The **mel scale** and a mel filterbank | 19 |
| Put it all together | The **MFCC** pipeline; mel spectrograms for deep learning | 20–23 |

> 💡 **The single most important idea:** the *vocal tract shape* (which decides the sound /a/, /i/, /s/…) shows up as the **smooth outline (envelope)** of a short-time spectrum. Every step of MFCC extraction is designed to keep that smooth outline, on an ear-like frequency scale, in as few numbers as possible.

---

## 2. Recap and the Vocabulary You Need 🟢

**Slide 1** is the title ("Intro to SNLP, Lecture 5, Speech Feature Extraction", Dr. Jagabandhu Mishra). **Slide 2** recaps the previous lecture: speech acquisition, sampling, quantization, speech production, and voiced, unvoiced and silence regions. [Note 08](08-Speech-Acquisition-and-Signal-Nature.md) covers them in full; here are the terms this note uses, each in one line.

| Term | Meaning | Example |
|---|---|---|
| **Signal / waveform** | Air-pressure variation over time, as recorded by a microphone | the blue curve in the figure below |
| **Sample** $`x[n]`$ | One number of the digitised waveform; n is the sample index 0, 1, 2, … | $`x[0] = 0.12`$ |
| **Sampling rate** $`f_s`$ | Samples per second, in **hertz (Hz)** = "per second" | 16 000 Hz = 16 kHz |
| **Sample spacing** | $`1/f_s`$ | 1/16 000 s = 62.5 µs |
| **Frequency** f | How many times per second a pattern repeats, in Hz | a 125 Hz tone repeats every 8 ms |
| **Period** | Time for one repetition, $`1/f`$ | 1/125 Hz = 8 ms |
| **Nyquist frequency** | $`f_s/2`$: the highest frequency a sampled signal can represent | 8000 Hz at 16 kHz |
| **Amplitude** | Size of the signal at an instant | between −1 and +1 here |
| **Voiced** sound | The vocal folds vibrate, giving a repeating (periodic) waveform | vowels, /m/, /z/ |
| **Fundamental frequency F0** | How many times per second the vocal folds open and close; heard as **pitch** | typically 90–155 Hz for adult men, 165–255 Hz for adult women |
| **Unvoiced** sound | No fold vibration; air hisses through a narrow gap, giving noise | /s/, /f/, /sh/ |
| **Silence** | No speech; only background noise | pauses, closures before /p/, /t/, /k/ |
| **Formant** | A resonance of the vocal tract: a frequency region the mouth amplifies | F1 ≈ 730 Hz, F2 ≈ 1090 Hz for /ɑ/ |
| **Spectrum** | How much of each frequency a signal contains | §4 |

**The test signal used throughout.** Real recordings cannot be shipped in the notebook, so it synthesises a 1-second utterance at 16 kHz: a vowel /ɑ/ ("father") with F0 = 125 Hz, 150 ms of silence, 150 ms of an /s/-like hiss, and a vowel /i/ ("beet") with F0 = 160 Hz. Each vowel is made exactly the way the body makes it ([Note 01 §6.2](01-Information-Layers-of-SNLP.md#62-acoustic-phonetics-the-sourcefilter-model-) explains this source–filter idea): a train of clicks, one per vocal-fold cycle, passed through three resonators at the vowel's formant frequencies.

![The synthetic utterance: vowel /ɑ/, silence, hiss, vowel /i/; the zoom shows the waveform repeating every 8 ms](images/09_synthetic_signal.png)

*Figure: the test utterance (notebook Part A). The zoom shows one important fact: a voiced sound repeats every pitch period, here 1/125 Hz = 8 ms.*

---

## 3. Speech Is Quasi-Stationary 🟢

**Slide 3** introduces the key property that the whole lecture rests on.

**Intuition.** Watch a film of someone speaking, one frame at a time. Within a single 1/40-second frame the mouth barely moves. Across a whole second it moves a lot. The sound behaves the same way.

**Definitions.**

- A signal is **stationary** if its frequency content (its "statistical character") does **not change with time**. A steady whistle is close to stationary.
- Speech is **not** stationary: every new sound (/k/, /æ/, /t/ in "cat") has a different frequency content.
- Speech is **quasi-stationary** ("almost stationary"): over a short stretch of about **10–30 ms** the vocal tract barely moves, so the frequency content is roughly constant.

The slide shows a 0.5 s utterance, two 40 ms segments from it, and their spectra. Both segments look alike in time (the same repeating pattern) and in frequency (the same strong peak near 450 Hz). The figure below repeats the experiment on the synthetic signal: two 40 ms pieces of /ɑ/ have the same spectrum, while a piece of /i/ does not.

![Two 40 ms pieces of the same vowel have the same spectrum; a different vowel has a different spectrum](images/09_quasi_stationary.png)

**Worked example 3.1 (how many pitch periods fit in a frame?).** A frame must be long enough to contain a few pitch periods (so the harmonics show up) but short enough that the mouth has not moved.

- Male voice, F0 = 125 Hz: period = 1/125 s = 8 ms. A 25 ms frame holds 25/8 = **3.125 periods**.
- Female voice, F0 = 200 Hz: period = 5 ms. A 25 ms frame holds **5 periods**.
- A 300 ms "frame" would cover several different sounds, which breaks quasi-stationarity.

This is why almost every speech system uses frames of **20–30 ms**.

> **Reading the slide-3 spectra.** Their frequency axis runs from 0 to 8000 Hz and the peak near 450 Hz has a mirror image near 7550 Hz. That mirror image is not real content. The recording was sampled at 8 kHz, so only 0–4000 Hz is meaningful; a DFT's upper half is always a mirror image of its lower half (§4.4).

---

## 4. From Time to Frequency: the DFT and the FFT 🟢

**Slide 4** says: frequency components are not directly visible in the time domain, so we need a frequency-domain (Fourier) representation. The deck then uses the DFT and FFT without defining them. Here they are from zero.

### 4.1 The idea: every signal is a sum of sine waves 🟢

**Analogy.** A chord played on a piano is several notes at once. Your ear hears the chord, but a trained musician can name the separate notes. The **Fourier transform** is that musician: it takes a mixed signal and reports **which frequencies are present and how strongly**.

- **Time domain:** the signal as amplitude vs time (the waveform).
- **Frequency domain:** the same signal as strength vs frequency (the **spectrum**).
- **Magnitude spectrum** $`\lvert X \rvert`$: how strong each frequency is.
- **Phase spectrum** $`\angle X`$: where each sine wave starts in its cycle. Speech features almost always ignore phase.

### 4.2 The Discrete Fourier Transform (DFT) 🟡

For N samples $`x[0], \dots, x[N-1]`$:

```math
X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-j 2\pi k n / N}, \qquad k = 0, 1, \dots, N-1
```

- $`X[k]`$ is a **complex number** whose size $`\lvert X[k] \rvert`$ says how much of frequency "bin" k the signal contains.
- $`j = \sqrt{-1}`$, and $`e^{-j\theta} = \cos\theta - j\sin\theta`$ (Euler's formula). So the DFT multiplies the signal by a cosine and a sine of frequency k and adds up the products: a big sum means "the signal looks like this frequency".
- Bin k corresponds to the real frequency

```math
f_k = \frac{k\, f_s}{N}\ \text{Hz}, \qquad \text{bin spacing } \Delta f = \frac{f_s}{N}
```

**Worked example 4.1 (a 4-point DFT by hand).** Take $`x = [1, 2, 3, 4]`$, N = 4. Then $`e^{-j2\pi kn/4} = (-j)^{kn}`$, which only takes the values 1, −j, −1, j.

- k = 0: every factor is 1, so $`X[0] = 1 + 2 + 3 + 4 = 10`$ (bin 0 is just the sum, the "DC" or average part).
- k = 1: factors $`1, -j, -1, j`$, so $`X[1] = 1 - 2j - 3 + 4j = -2 + 2j`$.
- k = 2: factors $`1, -1, 1, -1`$, so $`X[2] = 1 - 2 + 3 - 4 = -2`$.
- k = 3: factors $`1, j, -1, -j`$, so $`X[3] = 1 + 2j - 3 - 4j = -2 - 2j`$.

Result $`X = [10,\ -2+2j,\ -2,\ -2-2j]`$, the same as `np.fft.fft([1,2,3,4])` (notebook Part C). *Check:* $`X[3]`$ is the complex conjugate of $`X[1]`$, as it must be for a real signal (§4.4).

**Worked example 4.2 (a pure tone lands in one bin).** $`x = [1, 0, -1, 0]`$ is a cosine that completes one cycle in 4 samples, i.e. frequency $`f_s/4`$. Its DFT is $`[0, 2, 0, 2]`$: energy only in bin 1 (and its mirror, bin 3). At $`f_s`$ = 16 kHz, bin 1 of a 4-point DFT is 1 × 16 000/4 = 4000 Hz.

### 4.3 The FFT: the same answer, much faster 🟢

The **Fast Fourier Transform (FFT)** is an algorithm, not a different transform. It computes exactly the DFT, but by splitting the sum into halves again and again it needs about $`N \log_2 N`$ operations instead of $`N^2`$.

| N | Direct DFT ≈ N² | FFT ≈ N log₂N | Speed-up |
|--:|--:|--:|--:|
| 400 | 160 000 | 3 458 | 46.3× |
| 512 | 262 144 | 4 608 | 56.9× |

FFTs are fastest when N is a power of 2, which is why a 400-sample frame is usually **zero-padded** to 512 (112 zeros are appended). Zero-padding does not add information; it just evaluates the spectrum at more closely spaced frequencies. With $`f_s`$ = 16 kHz and N = 512: bin spacing = 16 000/512 = **31.25 Hz**.

### 4.4 Why only half the bins are kept 🟢

For a real signal, $`X[N-k]`$ is the complex conjugate of $`X[k]`$, so $`\lvert X[N-k] \rvert = \lvert X[k] \rvert`$: the upper half of the spectrum mirrors the lower half around $`f_s/2`$. Only bins $`0 \dots N/2`$ carry information: for N = 512 that is **257 bins**, covering 0 to 8000 Hz. This is the mirror image visible on slide 3.

---

## 5. Short-Term Processing: Frames, Hop and Overlap 🟢

**Slide 4** (continued): an ordinary Fourier transform of a whole recording mixes every sound together and says nothing about *when* each frequency occurred. The fix is the **Short-Time (or Short-Term) Fourier Transform (STFT)**: cut the signal into short overlapping pieces and take a DFT of each.

**Slide 7** is the standard STFT diagram: input signal → overlapping windows → windowed segments → FFT of each segment → a sequence of spectra ("FFT output 1, 2, 3, …").

![Framing: four 25 ms frames starting every 10 ms, each with its own Hamming window](images/09_framing.png)

**Definitions** (the slide-7 labels).

| Term | Symbol | Meaning | Typical value |
|---|---|---|---|
| **Frame / window length** | L | Length of each piece | 25 ms (400 samples at 16 kHz) |
| **Hop length / frame shift / stride** | H | How far the next frame starts after the current one | 10 ms (160 samples) |
| **Overlap length** | L − H | How much two neighbouring frames share | 15 ms (240 samples, 60%) |
| **FFT length** | NFFT | DFT size; ≥ L, zero-padded | 512 |

**Why overlap?** Each frame will be tapered to zero at its edges (§9). Without overlap, whatever happens near a frame boundary would be almost ignored. Overlap makes every instant fall near the middle of some frame. The analogy is a row of security cameras whose fields of view overlap, so no spot is a blind spot.

**Number of frames.** Frame i covers samples $`iH`$ to $`iH + L - 1`$. The last frame must fit inside the signal, so for a signal of $`N_s`$ samples:

```math
\text{frames} = 1 + \left\lfloor \frac{N_s - L}{H} \right\rfloor
```

($`\lfloor \cdot \rfloor`$ means "round down".)

**Worked example 5.1 (frames in 1 s at 16 kHz, 25 ms window, 10 ms hop).**

1. Samples: $`N_s = 16\,000 \times 1 = 16\,000`$.
2. Frame length: $`L = 0.025 \times 16\,000 = 400`$ samples. Hop: $`H = 0.010 \times 16\,000 = 160`$ samples.
3. Overlap: 400 − 160 = 240 samples = 15 ms, which is 240/400 = **60%** of a frame.
4. Frames: $`1 + \lfloor (16\,000 - 400)/160 \rfloor = 1 + \lfloor 97.5 \rfloor = 1 + 97 =`$ **98 frames**.

*Sanity check:* a 10 ms hop gives "about 100 frames per second". It is 98 rather than 100 because the last 25 ms frame must fit inside the second. Libraries that pad half a frame at each end (librosa's default `center=True`) give $`1 + \lfloor 16\,000/160 \rfloor = 101`$ frames instead. Both are correct conventions; say which one you use.

**Worked example 5.2 (10 seconds).** $`1 + \lfloor (160\,000 - 400)/160 \rfloor = 1 + 997 =`$ **998 frames**.

**Slide 8** shows the result for a whole 3.3 s sentence: the waveform, and below it a **3-D plot** of the short-time magnitude spectrum, with time shift on one axis, frequency (0–4 kHz) on another, and magnitude as height. Each slice along the frequency axis is the spectrum of one frame. Section 10 flattens this 3-D picture into the spectrogram.

---

## 6. Linear vs Log Magnitude 🟢

**Slide 5:** in speech, large-magnitude frequency components dominate a linear magnitude plot and hide the small ones. Taking the **logarithm** of the magnitude compresses the range so both large and small components are visible.

**Analogy.** Plot the heights of a mouse (5 cm) and a giraffe (500 cm) on one linear axis: the mouse is a dot on the floor. On a log axis both are clearly visible, 2 "decades" apart. Speech spectra are like this: vowel harmonics below 1 kHz can be a thousand times stronger in amplitude than the components at 3–4 kHz, which still matter for recognising the sound.

**Decibels (dB).** The standard log unit.

```math
\text{amplitude in dB} = 20 \log_{10} \frac{A}{A_{\text{ref}}}, \qquad \text{power in dB} = 10 \log_{10} \frac{P}{P_{\text{ref}}}
```

Power is amplitude squared, which is why the factor changes from 20 to 10: both formulas give the same dB value for the same signal.

**Worked example 6.1.**

- Amplitude ratio 1000: $`20 \log_{10} 1000 = 20 \times 3 = 60`$ dB.
- Power ratio 1000: $`10 \log_{10} 1000 = 30`$ dB.
- Amplitude ratio 2: $`20 \log_{10} 2 = 6.02`$ dB (so "+6 dB" means "twice the amplitude").

On a linear plot, a component 60 dB below the peak is 1/1000 of the peak's height, invisible. On a dB plot it is simply 60 units lower. The middle and bottom rows of the next figure show this.

---

## 7. Voiced, Unvoiced and Silence in the Spectrum 🟢

**Slide 6** shows 35 ms of voiced speech, unvoiced speech and silence, each with its linear and log magnitude spectrum. The same experiment on the synthetic signal:

![Waveforms, linear spectra and log spectra of voiced, unvoiced and silence segments](images/09_vus_spectra.png)

| | Voiced (/ɑ/) | Unvoiced (/s/) | Silence |
|---|---|---|---|
| Waveform | repeats every pitch period, large | random-looking, smaller | tiny, random |
| Linear spectrum | peaks below about 1.5 kHz, regularly spaced (harmonics) | weak, spread above 3–4 kHz | almost flat zero |
| Log spectrum | harmonic "comb" under a smooth envelope with formant bumps, falling with frequency | rising towards high frequencies, no comb | flat, low level |
| Energy of 30 ms (notebook Part D) | **44.93** | **2.361** | **0.0017** |
| Zero-crossing rate | **0.094** | **0.701** | 0.491 |

🟡 **Two simple measurements** (not on the slide, but they explain the slide's pictures and are the classic voiced/unvoiced/silence detector):

- **Short-time energy** $`E = \sum_n x[n]^2`$ over the frame: large for voiced, medium for unvoiced, tiny for silence.
- **Zero-crossing rate (ZCR):** the fraction of neighbouring sample pairs whose signs differ. High-frequency noise (/s/) crosses zero very often; a low-pitched vowel rarely does. Silence also has a high ZCR (it is noise), but its energy is tiny, so the pair (energy, ZCR) separates all three.

The slide's linear spectra show exactly the problem of §6: the unvoiced and silence spectra look almost empty on a linear scale, but their log spectra clearly show where their energy is.

---

## 8. Window Length: the Time-Frequency Trade-off 🟡

Slides 9–11 answer "how long should a frame be?". The answer depends on a basic fact of Fourier analysis.

### 8.1 A short piece of a signal smears its spectrum (slide 9) 🟡

Cutting a frame out of a signal is the same as multiplying the signal by a **rectangular window**: 1 inside the frame, 0 outside. Slide 9 shows the rectangle of length T and its Fourier transform:

```math
\text{rect}\!\left(\frac{t}{T}\right) \;\longleftrightarrow\; T\, \frac{\sin(\pi f T)}{\pi f T}
```

- The right-hand side is a **sinc** function: a tall central peak (the **main lobe**) with smaller ripples on each side (the **sidelobes**).
- Its first zeros are at $`f = \pm 1/T`$. So the main lobe is $`2/T`$ wide.
- **A longer window gives a narrower main lobe.** A 10 ms rectangle has its first zeros at ±100 Hz; a 30 ms rectangle at ±33.3 Hz.

![A 10 ms and a 30 ms rectangle and their sinc-shaped transforms](images/09_rect_sinc.png)

> **Spread out in one domain ⇔ localised in the other.** This is the same rule slide 17 states, and it is the heart of every trade-off in this note.

### 8.2 True vs convolved spectra (slide 10) 🟡

**Multiplying in time = convolving (smearing) in frequency.** So the spectrum we compute is the true spectrum **convolved with the window's transform**. (**Convolution** of a spectrum with a shape means: replace every spectral line by a copy of that shape, scaled by the line's height, and add the copies up. A single thin line therefore turns into one copy of the sinc.) Slide 10 demonstrates it with a 200 Hz sine:

- The **true** spectrum of an endless 200 Hz sine is a single infinitely thin line at 200 Hz.
- 30 ms of it gives a wide sinc-shaped peak with many sidelobes.
- 250 ms of it gives a very narrow, very tall peak.

![30 ms vs 250 ms of a 200 Hz sine: wide vs narrow peak](images/09_true_vs_convolved.png)

**Worked example 8.1** (the slide does not state its sampling rate; its axis ends at 2 kHz, which suggests 4 kHz, and the peak heights below confirm it; notebook Part F reproduces it):

- 30 ms × 4000 Hz = 120 samples. The peak height of the DFT of a unit sine is about N/2 = **60** (computed: 60.1). The main lobe's zeros are at 200 ± 1/0.030 = 200 ± **33.3 Hz**.
- 250 ms = 1000 samples. Peak about N/2 = **500** (computed: 500.0). Zeros at 200 ± 1/0.25 = 200 ± **4 Hz**.

The slide's two linear plots peak near 60 and near 500, matching these numbers. The longer window does not change the sine; it changes how sharply we can *see* it.

### 8.3 Effect of window size on speech (slide 11) 🟡

Slide 11 takes a voiced segment with windows of **5 ms, 30 ms and 300 ms** and plots the log spectrum of each:

![The same vowel analysed with 5, 30 and 300 ms windows](images/09_window_size.png)

| Window | What you see | Good for |
|---|---|---|
| 5 ms (shorter than one 8 ms pitch period) | a smooth curve: only the **envelope** (formants), no harmonics | precise timing; formants |
| 30 ms (about 4 periods) | separate **harmonics** every 125 Hz under the envelope | pitch and formants together |
| 300 ms | very sharp harmonics, but in real speech F0 and the vowel change over 300 ms, so the picture mixes several sounds | not used for speech features |

**The trade-off in one sentence:** a short window gives **good time resolution, poor frequency resolution**; a long window gives the reverse. You cannot have both at once. (This is the signal-processing form of the uncertainty principle.) Speech features compromise at 20–30 ms.

---

## 9. Window Shape: Rectangular, Hamming and Hann 🟡

**Slide 12** compares three window shapes of the same length: rectangular ("rs"), Hamming ("hm") and Hanning ("hn"), with their linear and log spectra.

**Intuition.** A rectangular window cuts the signal abruptly. Those sudden jumps at the frame edges are themselves "frequencies" that were never in the speech, and they appear as large sidelobes that leak energy all over the spectrum (**spectral leakage**). A **tapered** window fades the frame in and out smoothly, which removes the jumps and shrinks the sidelobes. The price is a slightly wider main lobe.

**Definitions** (n = 0, 1, …, N − 1, where N is the window length in samples):

```math
w_{\text{rect}}[n] = 1, \qquad
w_{\text{Hamming}}[n] = 0.54 - 0.46 \cos\!\left(\frac{2\pi n}{N-1}\right), \qquad
w_{\text{Hann}}[n] = 0.5 - 0.5 \cos\!\left(\frac{2\pi n}{N-1}\right)
```

The windowed frame is $`x_w[n] = x[n]\, w[n]`$.

**Worked example 9.1 (a 5-point Hamming window).** N = 5, so $`2\pi n/(N-1) = \pi n/2`$.

| n | $`\cos(\pi n/2)`$ | Hamming $`0.54 - 0.46\cos`$ | Hann $`0.5 - 0.5\cos`$ |
|:-:|:-:|:-:|:-:|
| 0 | 1 | 0.54 − 0.46 = **0.08** | 0 |
| 1 | 0 | **0.54** | 0.5 |
| 2 | −1 | 0.54 + 0.46 = **1.00** | 1 |
| 3 | 0 | **0.54** | 0.5 |
| 4 | 1 | **0.08** | 0 |

So Hamming never quite reaches zero (its ends are 0.08); Hann does.

![Rectangular, Hamming and Hann windows of 240 samples and their log spectra](images/09_window_functions.png)

**Numbers for N = 240** (30 ms at 8 kHz, the slide's length; notebook Part E):

| Window | Peak $`\lvert W(0) \rvert`$ = sum of the window | First zero of main lobe | Highest sidelobe | 3-dB main-lobe width |
|---|--:|--:|--:|--:|
| Rectangular | 240.00 | 1.000/N | **−13.26 dB** | 0.886/N |
| Hamming | 129.14 | 2.018/N | **−42.66 dB** | 1.307/N |
| Hann | 119.50 | 2.009/N | −31.47 dB | 1.448/N |

(Widths are in cycles per sample; multiply by $`f_s`$ for Hz.) The slide's linear plots peak at about 240, 130 and 120, matching the first column.

**How to read the table.**

- Hamming's sidelobes are **about 30 dB lower** than the rectangle's: leakage drops by a factor of about 30 in amplitude. This is why the slide-20 MFCC diagram, and almost every speech toolkit, uses Hamming.
- The main lobe is **about twice as wide** as the rectangle's (first zero at 2/N instead of 1/N): frequency detail is slightly blurrier. That is the price of the taper.
- Hann's sidelobes start higher than Hamming's (−31.5 dB) but **fall away much faster** with frequency, which is why the slide's Hann log spectrum slopes steeply downward. Either is fine for speech.

**Real-world use.** Kaldi, HTK and the Whisper front end all apply a tapered window to every frame (Hamming, Hann or the similar "Povey" window).

---

## 10. The Spectrogram 🟢

### 10.1 STFT formulas (slide 13) 🟡

Slide 13 writes the STFT and then says: convert the 3-D plot of slide 8 into a 2-D picture with amplitude shown as **intensity** (darkness or colour). That 2-D picture is the **spectrogram**, "a visual or image representation of speech".

The slide's formulas have a missing window and a sign error (§19). The standard forms are:

```math
X(n, \omega) = \sum_{m=-\infty}^{\infty} x[m]\, w[n - m]\, e^{-j\omega m}
```

```math
X(n, k) = \sum_{m=0}^{L-1} x[nH + m]\, w[m]\, e^{-j 2\pi k m / N_{\text{FFT}}}, \qquad k = 0, 1, \dots, N_{\text{FFT}} - 1
```

- n = frame number (or time shift); m = sample index inside the sum; ω = angular frequency in radians per sample; k = frequency bin.
- $`w`$ = the window (Hamming); H = hop; L = frame length.
- The **spectrogram** is $`S(n, k) = \lvert X(n, k) \rvert^2`$, usually shown in dB: $`10 \log_{10} S`$.

### 10.2 Building one (slide 14) 🟢

Slide 14 builds a spectrogram from a grid of **time-frequency (tf) bins**.

**Worked example 10.1 (the slide's numbers).** Speech band 0–4 kHz (so $`f_s`$ = 8 kHz), 20 frequency bins, frame size = frame shift = 20 ms.

1. Frequency bin width: 4000/20 = **200 Hz**.
2. Time bin width: the frame shift, **20 ms**. So each tf bin is 200 Hz × 20 ms.
3. One second gives 1/0.020 = **50** frames, so the grid has 50 × 20 = **1000** tf bins per second.
4. A 20 ms frame at 8 kHz is 160 samples; a 160-point DFT has bins every 8000/160 = 50 Hz, so each 200 Hz band collects **4** DFT bins.
5. For each frame: compute the STFT magnitude, sum (or average) it inside each 200 Hz band, convert to an intensity, and paint the cell. Repeat for all frames.

Real spectrograms use overlapping frames (shift < size) and many more, narrower frequency bins, but the recipe is the same.

**How to read a spectrogram.** Time runs left to right, frequency bottom to top, darkness = energy. Vowels show dark horizontal bands (formants) plus fine structure from the pitch; fricatives such as /s/ show a dark smear at high frequency; silence is white. The bottom panels of the figure in §11 are examples.

---

## 11. Wideband vs Narrowband Spectrograms 🟡

**Slide 15** shows one utterance as (a) a waveform, (b) a spectrogram with fine vertical stripes, (c) a spectrogram with fine horizontal lines, and defines:

- **Wideband:** the analysis filter's frequency band is wide and the time window is short (about **5 ms**).
- **Narrowband:** the frequency band is narrow and the time window is long (about **50 ms**).

![Wideband (5 ms) and narrowband (50 ms) spectrograms of the synthetic utterance](images/09_narrow_wide.png)

**Why the two look so different.** Each frame's DFT acts like a bank of band-pass filters whose bandwidth is set by the window's main lobe (§8–9). For a Hamming window of length T, the main lobe is $`4/T`$ wide from null to null and about $`1.30/T`$ wide at its −3 dB points (the −3 dB point is where the power has fallen to half).

**Worked example 11.1 (F0 = 125 Hz, period 8 ms).**

| | Wideband, T = 5 ms | Narrowband, T = 50 ms |
|---|---|---|
| Pitch periods in one window | 5/8 = **0.625** | 50/8 = **6.25** |
| Hamming main lobe, null to null (4/T) | **800 Hz** | **80 Hz** |
| Hamming 3-dB bandwidth (1.30/T) | **260 Hz** | **26 Hz** |
| Harmonics 125 Hz apart resolved? | **No** (bandwidth ≫ 125 Hz) | **Yes** (80 Hz < 125 Hz) |
| What appears | **vertical striations**: each frame sees either a glottal pulse or the gap between pulses, so energy rises and falls every 8 ms | **horizontal lines**: one line per harmonic, at 125, 250, 375, … Hz |
| Formants | clear, as broad dark bands | present as the darker harmonics |
| Best for | timing, formants, segment boundaries | pitch (F0) and intonation |

(The bandwidth numbers are printed by notebook Part F.) In the figure, the /ɑ/ region of the wideband plot shows stripes 8 ms apart and the /i/ region stripes 6.25 ms apart (F0 = 160 Hz); the narrowband plot shows harmonic lines 125 Hz and 160 Hz apart instead. The narrowband plot also blurs the boundaries between sounds, because each 50 ms window straddles them.

The traditional name for the wideband spectrogram comes from analogue spectrographs that used a band-pass filter about 300 Hz wide (wideband) or about 45 Hz wide (narrowband). Feature extraction for ASR uses 20–30 ms, in between.

---

## 12. Why Cepstral Analysis? Source and Filter 🟡

**Slide 16** sets up the problem that the cepstrum solves.

**The source–filter model** ([Note 01 §6.2](01-Information-Layers-of-SNLP.md#62-acoustic-phonetics-the-sourcefilter-model-); [Note 06](06-Speech-Processing-Motivation-and-Production.md)). Speech is produced in two stages:

- the **source** (excitation) $`e(t)`$: a pulse train from the vocal folds (voiced) or turbulent noise (unvoiced);
- the **system** (filter) $`h(t)`$: the vocal tract, whose shape decides which frequencies are amplified (the formants).

The speech signal is the source passed through the system, which in signal-processing terms is a **convolution**:

```math
x(t) = e(t) * h(t)
```

(the $`*`$ here means convolution: each source pulse launches a copy of the vocal tract's response, and the copies add up).

**Analogy.** The source is a trumpet player's buzzing lips; the system is the trumpet. The same buzz through a trumpet and through a trombone sounds different. To recognise *which instrument*, you want the instrument's response, not the buzz.

**Why that is hard** (the slide's argument):

- To recognise *what* is said, we want $`h`$ (the vocal-tract shape, i.e. the phoneme); for *who* or *what pitch*, we also want $`e`$. So we need to **separate** them.
- Ordinary **deconvolution** ("divide out" the known system) is impossible: we know neither $`e`$ nor $`h`$, only their mixture $`x`$.
- The slide says **blind deconvolution** is also not possible, "as there is no provision for applying different excitation signals": we cannot ask the speaker to repeat the sound with a known test excitation. (This is stated too strongly; see §19.)
- So we need "a different approach": that is the cepstrum.

---

## 13. The Cepstrum 🟡

### 13.1 The idea (slide 17) 🟡

Two facts combine:

1. **Convolution in time becomes multiplication in frequency:** $`X(f) = E(f)\, H(f)`$.
2. **The logarithm turns multiplication into addition:** $`\log(ab) = \log a + \log b`$. So

```math
\log \lvert X(f) \rvert = \log \lvert E(f) \rvert + \log \lvert H(f) \rvert
```

Now the source and the system are **added**, and added things can be pulled apart by a linear operation, provided they occupy different "regions".

They do. Look at a log spectrum of a vowel (the blue curve below):

- $`\log \lvert H(f) \rvert`$, the vocal tract, is a **slowly varying** curve: a few broad formant bumps across 4 kHz.
- $`\log \lvert E(f) \rvert`$, the pitch harmonics, is a **fast ripple**: a peak every F0 Hz.

Slide 17's last bullets give the tool: "spread out in one domain leads to localisation in the other", "a sine wave in the time domain is one point in the frequency domain", "an impulse in one domain maps to a constant line in the other". Treat the log spectrum as if it were a signal and take *its* Fourier transform: the slow envelope lands near zero, and the fast, regular ripple lands at one specific place.

### 13.2 The equations (slide 18) 🟡

Slide 18 goes from the Fourier pair to the cepstrum. Written cleanly (the slide's versions drop several j's, see §19):

```math
X(f) = \int_{-\infty}^{\infty} x(t)\, e^{-j 2\pi f t}\, dt, \qquad x(t) = \int_{-\infty}^{\infty} X(f)\, e^{j 2\pi f t}\, df
```

The slide then rewrites the speech signal step by step. In words (symbols: $`E`$ and $`H`$ are the spectra of the source and the vocal tract, $`\lvert\cdot\rvert`$ is the magnitude, $`\angle`$ the phase angle):

1. **Inverse transform:** $`x(t)`$ is rebuilt from its spectrum $`X`$.
2. **Split into magnitude and phase:** every complex number can be written as size × direction, $`X = \lvert X \rvert\, e^{j \angle X}`$.
3. **Insert the source–filter model:** $`X = E\,H`$, so the magnitude is $`\lvert E H \rvert`$.
4. **Drop the phase:** the slide's $`x_m(t)`$ is the signal rebuilt from the magnitude $`\lvert E H \rvert`$ alone.
5. **Take the log before transforming back:** the slide's $`x_c(t)`$ is rebuilt from $`\log \lvert E H \rvert = \log\lvert E\rvert + \log\lvert H\rvert`$. This $`x_c`$ is the **cepstrum**.

In clean notation, write $`X(f) = \lvert X(f) \rvert\, e^{j \angle X(f)}`$ (magnitude times phase). Dropping the phase and replacing the magnitude by its log gives the **real cepstrum**:

```math
c(\tau) = \int_{-\infty}^{\infty} \log \lvert X(f) \rvert\, e^{j 2\pi f \tau}\, df
\qquad \text{(discrete: } c[n] = \text{IDFT}\{\log \lvert X[k] \rvert\}\text{)}
```

**Funny names.** The cepstrum's independent variable τ has units of **time** but lives in a "frequency of the spectrum" world, so it is called **quefrency**. Bogert, Healy and Tukey (1963) coined these anagrams: **cepstrum** (from spectrum), **quefrency** (frequency), **liftering** (filtering), **rahmonic** (harmonic).

### 13.3 What the cepstrum shows 🟡

![Log spectrum with its smooth envelope, and the cepstrum with a pitch peak at about 8 ms](images/09_cepstrum.png)

- **Low quefrencies** (the first 1–2 ms): the vocal tract envelope. Keeping only these and transforming back gives the smooth orange curve on the left: the formants without the harmonics. Keeping low quefrencies is called **liftering**.
- **A peak at quefrency = one pitch period** (and smaller ones at 2, 3 periods): the source. Its position gives F0.

**Worked example 13.1 (pitch from the cepstrum; notebook Part H).** Synthetic /ɑ/ with F0 = 125 Hz at 16 kHz, 40 ms Hamming frame, 1024-point DFT.

1. Expected peak: one period = 16 000/125 = 128 samples = 8 ms.
2. Search for the highest cepstral value between quefrencies 16 000/400 = 40 and 16 000/60 = 266 samples (F0 between 60 and 400 Hz).
3. Peak found at **127 samples** = 127/16 000 s = **7.94 ms**, so F0 = 16 000/127 = **125.98 Hz**, within 1 Hz of the truth (one sample of quefrency is the resolution).
4. Same for /i/ (F0 = 160 Hz, period 100 samples): peak at exactly **100 samples** = 6.25 ms → **160.00 Hz**.

**Where it is used.** Cepstral pitch detection (Noll, 1967) is a classic pitch tracker; the low-quefrency part of the cepstrum is exactly what MFCCs keep (§15.7).

---

## 14. The Mel Scale 🟢

**Slide 19:** the mel scale maps physical frequency to **perceived pitch**. It is (roughly) linear below 1 kHz and logarithmic above, and the conversion is

```math
\text{Mel}(f) = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right)
```

with f in Hz. The inverse (solve for f) is

```math
f = 700 \left(10^{\,m / 2595} - 1\right)
```

**Intuition.** The ear is a frequency analyser that is very fine at low frequencies and coarse at high ones. You easily hear the difference between 100 Hz and 200 Hz (an octave). Between 4000 Hz and 4100 Hz you hear almost no difference, even though the gap in Hz is the same. The mel scale stretches the low frequencies and squashes the high ones so that **equal steps in mel sound like equal steps in pitch**. The name comes from "melody" (Stevens, Volkmann and Newman, 1937).

**Worked example 14.1 (1000 Hz, every step).**

1. $`f/700 = 1000/700 = 1.428571`$.
2. $`1 + 1.428571 = 2.428571`$.
3. $`\log_{10} 2.428571 = 0.385351`$.
4. $`2595 \times 0.385351 =`$ **999.99 mel**.

So 1000 Hz ≈ 1000 mel: the constants 2595 and 700 were chosen to make 1000 Hz map to 1000 mel.

**Worked example 14.2 (the inverse: 1500 mel).** $`1500/2595 = 0.578035`$; $`10^{0.578035} = 3.784728`$; $`3.784728 - 1 = 2.784728`$; × 700 = **1949.31 Hz**.

**Conversion table** (notebook Part I):

| f (Hz) | 0 | 100 | 200 | 500 | 700 | 1000 | 2000 | 4000 | 8000 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| mel | 0 | 150.49 | 283.23 | 607.45 | 781.17 | 999.99 | 1521.36 | 2146.06 | 2840.02 |

![The mel curve against the straight line mel = Hz](images/09_mel_scale.png)

**What the table shows.**

- **Low end is stretched:** 100 → 200 Hz is 132.7 mel apart. **High end is squashed:** 4000 → 4100 Hz is only 23.7 mel apart, about 5.6 times less for the same 100 Hz.
- Doubling the frequency from 4000 to 8000 Hz adds only 694 mel; the top half of the spectrum (4–8 kHz) is only about a quarter of the mel range (2146 → 2840 out of 2840).
- The slope (mel per Hz) is 1.610 at 0 Hz, 0.663 at 1 kHz, 0.240 at 4 kHz and 0.130 at 8 kHz. So the curve is not exactly linear below 1 kHz (§19); it is *close to* linear there and close to logarithmic above.

**Same formula, different look.** Since $`\log_{10} a = \ln a / \ln 10`$ and 2595/ln 10 = 1126.99, the formula is also written $`\text{Mel}(f) = 1127 \ln(1 + f/700)`$, as in Jurafsky & Martin. Both give 999.99 mel at 1000 Hz. (Other mel variants exist, such as the Slaney formula used by default in librosa, which is exactly linear below 1 kHz. This note uses the slide's formula, called the "HTK" mel.)

---

## 15. The MFCC Pipeline, Block by Block 🟢

**Slide 20** gives the block diagram: Speech sample → **Pre-emphasis → Frame blocking → Windowing → DFT → Power spectrum → Mel-filter warping → Log(.) → Inverse DCT** → Feature vectors. It adds: "Output from Log(.) energy values used to construct Mel-Spectrogram." MFCC extraction "replicates human perception using a nonlinear filter bank (mel scale)".

This section walks one frame of the synthetic /ɑ/ (frame 20, 200–225 ms) through every block with the standard settings:

| Setting | Value |
|---|---|
| Sampling rate | 16 000 Hz |
| Pre-emphasis coefficient α | 0.97 |
| Frame / hop | 25 ms / 10 ms = 400 / 160 samples |
| Window | Hamming |
| NFFT | 512 (257 bins, 31.25 Hz apart) |
| Mel filters | 26, from 0 to 8000 Hz, triangular |
| Log | $`10 \log_{10}`$ (dB) |
| DCT | type II, orthonormal, keep 13 (c0–c12) |

![One frame through every stage: pre-emphasis, window, power spectrum, mel energies, log, MFCC](images/09_mfcc_pipeline.png)

### 15.1 Pre-emphasis 🟡

**Why.** Voiced speech loses about 6 dB of energy per octave as frequency rises (the glottal pulse is smooth, so its high harmonics are weak). Left alone, the high-frequency formants would be tiny numbers next to the low ones. Pre-emphasis is a simple **high-pass filter** that tilts the spectrum back up, like turning up the treble on a stereo.

```math
y[n] = x[n] - \alpha\, x[n-1], \qquad \alpha \approx 0.95\text{–}0.97, \qquad y[0] = x[0]
```

Each output sample is "this sample minus 97% of the previous one". Slowly varying (low-frequency) signals change little from sample to sample, so they mostly cancel; fast-changing (high-frequency) signals survive.

**Worked example 15.1.** $`x = [1, 2, 3, 2, 1]`$, α = 0.97:

- $`y[0] = 1`$
- $`y[1] = 2 - 0.97 \times 1 = 1.03`$
- $`y[2] = 3 - 0.97 \times 2 = 1.06`$
- $`y[3] = 2 - 0.97 \times 3 = -0.91`$
- $`y[4] = 1 - 0.97 \times 2 = -0.94`$

**Its frequency response.** The filter's gain at frequency f is $`\lvert 1 - \alpha e^{-j2\pi f/f_s} \rvert`$. At 16 kHz with α = 0.97:

| f (Hz) | 0 | 500 | 1000 | 2000 | 4000 | 8000 |
|---|--:|--:|--:|--:|--:|--:|
| Gain | 0.0300 | 0.1954 | 0.3855 | 0.7544 | 1.3932 | 1.9700 |
| dB | −30.46 | −14.18 | −8.28 | −2.45 | +2.88 | +5.89 |

At DC (f = 0) the gain is $`1 - \alpha = 0.03`$; at the Nyquist frequency it is $`1 + \alpha = 1.97`$. The spectrum is tilted by about 36 dB from bottom to top. (In the pipeline figure the "with pre-emphasis" curve is lower everywhere because the synthetic vowel has almost no energy above 3 kHz; what is seen up there is leakage from the strong low-frequency harmonics, which pre-emphasis also reduces.)

### 15.2 Frame blocking 🟢

Cut the pre-emphasised signal into 400-sample frames every 160 samples (§5). For the 1-second test signal: a matrix of **98 frames × 400 samples**.

### 15.3 Windowing 🟢

Multiply each frame by the 400-point Hamming window (§9): $`x_w[n] = y[n]\, w[n]`$. The window is 0.08 at the ends and 1.0 in the middle (0.99999 at n = 199 and 200, because N = 400 is even and the exact centre 199.5 falls between them).

### 15.4 DFT 🟢

Zero-pad each windowed frame to 512 samples and take a 512-point FFT; keep bins 0–256 (§4).

### 15.5 Power spectrum 🟢

```math
P[k] = \lvert X[k] \rvert^2, \qquad k = 0, \dots, 256
```

Squaring the magnitude gives **power** (energy per bin). Some texts divide by NFFT ("periodogram estimate"); that only multiplies every value by a constant, which after the log becomes a constant shift that only changes c0. Result: 98 × 257.

### 15.6 Mel filterbank ("mel-filter warping") 🟢

**Idea.** Group the 257 linearly spaced bins into a few bands that are **narrow at low frequencies and wide at high frequencies**, the way the ear does. Each band is a **triangle**; the band's output is the weighted sum of the power under it.

**Building the filters (26 filters, 0–8000 Hz).**

1. Convert the range to mel: $`\text{Mel}(0) = 0`$, $`\text{Mel}(8000) = 2840.02`$.
2. Place M + 2 = **28 points equally spaced in mel**: step 2840.02/27 = **105.19 mel**.
3. Convert the 28 points back to Hz. They are the filter edges:

| Edge index | 0 | 1 | 2 | 3 | 4 | … | 9 | 10 | … | 25 | 26 | 27 |
|---|--:|--:|--:|--:|--:|:-:|--:|--:|:-:|--:|--:|--:|
| Hz | 0 | 68.5 | 143.7 | 226.2 | 316.8 | … | 921.5 | 1080.1 | … | 6518.6 | 7224.7 | 8000 |

4. **Filter m** (m = 0 … 25) starts at edge m, peaks (weight 1) at edge m + 1 and ends at edge m + 2. At the frequency $`f_k`$ of FFT bin k its weight is

```math
H_m(f_k) = \max\!\left(0,\ \min\!\left(\frac{f_k - f_{m}}{f_{m+1} - f_{m}},\ \frac{f_{m+2} - f_k}{f_{m+2} - f_{m+1}}\right)\right)
```

(the rising side, the falling side, and never below zero).

5. **Filter output** for each frame: $`E_m = \sum_k H_m(f_k)\, P[k]`$.

![26 triangular mel filters from 0 to 8000 Hz](images/09_mel_filterbank.png)

**Numbers that show the "ear-like" spacing** (notebook Part J):

- Filter 0 spans 0–143.7 Hz (only **4** FFT bins with non-zero weight); filter 25 spans 6518.6–8000 Hz, 1481.4 Hz wide (**48** bins).
- **9 of the 26** filters have their centre below 1 kHz, although 0–1 kHz is only one-eighth of the 0–8 kHz range.

**Worked example 15.2 (which filters see 1000 Hz?).** 1000 Hz is FFT bin 1000/31.25 = 32. It lies between edge 9 (921.46 Hz) and edge 10 (1080.08 Hz), so two filters overlap there:

- Filter 8 (edges 776.97, 921.46, 1080.08), falling side: $`(1080.08 - 1000)/(1080.08 - 921.46) = 80.08/158.62 =`$ **0.505**.
- Filter 9 (edges 921.46, 1080.08, 1254.2), rising side: $`(1000 - 921.46)/158.62 =`$ **0.495**.

The two weights add to 1: neighbouring triangles always share each frequency between them.

> **Two common ways to place the triangles.** This note evaluates each triangle at the exact bin frequencies (as librosa does). Many tutorials first round each edge to an FFT bin index, $`\lfloor (N_{\text{FFT}}+1) f / f_s \rfloor`$, giving edges at bins 0, 2, 4, 7, 10, … 256 here. The results differ slightly; both are "MFCCs". Kaldi and HTK have further small differences (Kaldi's defaults, for example, start the filterbank at 20 Hz and use 23 filters).

### 15.7 Log 🟢

```math
\ell_m = 10 \log_{10}(E_m) \quad \text{(dB)}
```

**Why log here?** Three reasons:

1. **Perception:** loudness is heard roughly logarithmically (§6).
2. **Dynamic range:** frame 20's 26 energies run from 0.0024 to 171.12, a ratio of 70 504 to 1; in dB they run from −26.15 to +22.33, a spread of only 48.5 units.
3. **Source–filter separation (the cepstral idea, §13):** after the log, a gain change or a fixed microphone colouring becomes an *added constant* rather than a multiplication, which later steps can remove by subtraction.

A tiny floor (here $`10^{-10}`$) is applied before the log so that an empty band never gives $`\log 0 = -\infty`$. Natural log is also common (Kaldi and HTK use it); it only scales every value by the same factor, since $`10 \log_{10} E = 4.343 \ln E`$.

**The 26 log energies of all frames, stacked side by side, are the log-mel spectrogram** (slide 20's last line).

### 15.8 DCT → MFCCs 🟢

The final block applies the **Discrete Cosine Transform** to the M = 26 log energies of each frame and keeps the first 13 outputs.

**Intuition.** The 26 log energies, read across the filters, form a curve: the spectral envelope on a mel scale. The DCT describes that curve as a sum of cosines: c0 is its average level, c1 its overall tilt (more low or more high energy), c2 its curvature, and higher $`c_k`$ ever finer wiggles. Keeping only the first 13 keeps the **smooth outline** (the vocal tract) and throws away the fine wiggles (leftover pitch harmonics and noise). This is exactly the "keep low quefrencies" liftering of §13, done on a mel scale. That is why the result is called a mel-frequency **cepstral** coefficient.

![The first DCT basis rows: constant, half a cosine, a full cosine, …](images/09_dct_basis.png)

**Formula (orthonormal DCT-II):**

```math
c_k = a_k \sum_{m=0}^{M-1} \ell_m \cos\!\left(\frac{\pi k (2m + 1)}{2M}\right), \qquad
a_0 = \sqrt{\frac{1}{M}},\quad a_{k \ge 1} = \sqrt{\frac{2}{M}}, \qquad k = 0, 1, \dots, 12
```

**Worked example 15.3 (a 4-point DCT by hand).** $`\ell = [10, 8, 4, 2]`$, M = 4. The cosine angles are $`\pi k(2m+1)/8`$.

- k = 0: all cosines are 1, $`a_0 = \sqrt{1/4} = 0.5`$, so $`c_0 = 0.5 \times (10 + 8 + 4 + 2) =`$ **12**.
- k = 1: cosines of π/8, 3π/8, 5π/8, 7π/8 are 0.9239, 0.3827, −0.3827, −0.9239; $`a_1 = \sqrt{2/4} = 0.7071`$. So $`c_1 = 0.7071 \times (9.239 + 3.061 - 1.531 - 1.848) = 0.7071 \times 8.922 =`$ **6.3086**. Positive: the curve falls from low to high filters (a tilt).
- k = 2: cosines of π/4, 3π/4, 5π/4, 7π/4 are 0.7071, −0.7071, −0.7071, 0.7071; $`c_2 = 0.7071 \times 0.7071 \times (10 - 8 - 4 + 2) = 0.5 \times 0 =`$ **0**: no "bowl" shape.
- k = 3: $`c_3 =`$ **−0.4483** (notebook Part L).

**Frame 20's MFCCs** (notebook Part K): c0 … c12 = −42.80, 60.98, −27.40, −34.67, −15.27, −3.63, 9.36, 8.05, −5.21, −4.02, 2.89, −3.17, −6.40. The large positive c1 says "much more energy in the low mel bands than in the high ones", which is true of /ɑ/.

> **Why "Inverse DCT" on slide 20?** The cepstrum is an *inverse* Fourier transform of a log spectrum (§13), so the block plays the role of an inverse transform. But the operation that every toolkit applies is the ordinary **DCT-II**, which is what slide 22 calls it ("MFCC applies DCT"). For real, even-symmetric data the DCT and its inverse are both cosine sums, so the naming is a convention, not a different computation.

**Why the DCT and not just keep the 26 log energies?** Neighbouring mel bands overlap, so their log energies are strongly **correlated**. The DCT approximately **decorrelates** them, which suited the Gaussian mixture models (with diagonal covariance matrices) used in classic recognisers; it also **compresses** them (13 numbers instead of 26).

### 15.9 A complete pipeline you can do by hand 🟡

Small enough for an exam: $`f_s`$ = 8 kHz, NFFT = 16 (bins every 8000/16 = 500 Hz: 0, 500, …, 4000 Hz; 9 bins), **3** mel filters from 0 to 4000 Hz, and a made-up power spectrum $`P = [0, 4, 16, 9, 4, 1, 1, 0.25, 0]`$.

1. **Mel range:** $`\text{Mel}(4000) = 2146.06`$. Five equally spaced mel points (M + 2 = 5): 0, 536.52, 1073.03, 1609.55, 2146.06.
2. **Back to Hz:** edges **0, 426.80, 1113.84, 2219.77, 4000 Hz**.
3. **Weights.** Filter 1 = (0, 426.80, 1113.84); filter 2 = (426.80, 1113.84, 2219.77); filter 3 = (1113.84, 2219.77, 4000).
   - Filter 1 at 500 Hz (falling side): $`(1113.84 - 500)/(1113.84 - 426.80) = 613.84/687.03 = 0.8935`$. At 1000 Hz: $`113.84/687.03 = 0.1657`$.
   - Filter 2 at 500 Hz (rising): $`(500 - 426.80)/687.03 = 0.1065`$; at 1000 Hz: 0.8343; at 1500 Hz (falling): $`(2219.77 - 1500)/(2219.77 - 1113.84) = 719.77/1105.93 = 0.6508`$; at 2000 Hz: 0.1987.
   - Filter 3 at 1500, 2000, 2500, 3000, 3500 Hz: 0.3492, 0.8013, 0.8426, 0.5617, 0.2809.
4. **Energies:**
   - $`E_1 = 0.8935 \times 4 + 0.1657 \times 16 = 3.574 + 2.651 =`$ **6.2249**
   - $`E_2 = 0.1065 \times 4 + 0.8343 \times 16 + 0.6508 \times 9 + 0.1987 \times 4 =`$ **20.4274**
   - $`E_3 = 0.3492 \times 9 + 0.8013 \times 4 + 0.8426 \times 1 + 0.5617 \times 1 + 0.2809 \times 0.25 =`$ **7.8222**
5. **Log (dB):** $`10\log_{10}`$ gives **7.9413, 13.1021, 8.9333**.
6. **DCT** (M = 3; rows $`[0.5774, 0.5774, 0.5774]`$, $`[0.7071, 0, -0.7071]`$, $`[0.4082, -0.8165, 0.4082]`$):
   - $`c_0 = 0.5774 \times (7.9413 + 13.1021 + 8.9333) =`$ **17.3071**
   - $`c_1 = 0.7071 \times (7.9413 - 8.9333) =`$ **−0.7014** (slightly more energy at the top than the bottom)
   - $`c_2 = 0.4082 \times 7.9413 - 0.8165 \times 13.1021 + 0.4082 \times 8.9333 =`$ **−3.8088** (negative: a peak in the middle band)

*Sanity check:* c2 is the largest of c1, c2 in size because the log energies form a hump (low, high, low), which is exactly what the k = 2 cosine (+, −, +) measures with a negative sign.

### 15.10 Deltas: adding how the features change 🟡

The slides stop at the static MFCCs. Real recognisers add their **rate of change** over time, because how a sound moves (a formant gliding in a diphthong, a burst after a stop) is very informative.

```math
d_t = \frac{\sum_{n=1}^{N} n\, (c_{t+n} - c_{t-n})}{2 \sum_{n=1}^{N} n^2}
```

- $`c_t`$ = one MFCC coefficient at frame t; N = how many frames on each side (usually 2).
- With N = 2 the denominator is $`2(1^2 + 2^2) = 10`$.
- At the edges the first and last frames are repeated so that $`c_{t-n}`$ and $`c_{t+n}`$ exist.
- This is the slope of the best-fitting straight line through the 2N + 1 frames.

**Worked example 15.4.** Coefficient values over five frames: $`c = [1, 2, 4, 7, 11]`$. At the middle frame (t = 2):

```math
d_2 = \frac{1 \times (7 - 2) + 2 \times (11 - 1)}{10} = \frac{5 + 20}{10} = 2.5
```

All five deltas (edges padded): [0.7, 1.5, 2.5, 2.5, 1.8].

Applying the same formula to the deltas gives **delta-deltas** (acceleration). **13 MFCCs + 13 Δ + 13 ΔΔ = 39 numbers per frame**, the classic ASR feature vector. In the bottom panel of the figure in §16, the deltas are near zero inside each steady sound and large only at the boundaries.

**Data rate:** the 1 s waveform is 16 000 numbers; its 39-dimensional MFCC features are 98 × 39 = 3 822 numbers; a 400-sample frame is summarised by 13 static numbers, a compression of about 31 : 1.

---

## 16. Mel Spectrogram vs Linear vs MFCC, and Deep Learning 🟢

![Linear spectrogram, log-mel spectrogram, MFCCs and delta MFCCs of the test utterance](images/09_mel_spectrogram_mfcc.png)

*Figure (notebook Part K): the four representations of the same second of speech. 257 linear bins become 26 mel bands become 13 cepstral coefficients.*

### 16.1 Mel spectrogram vs linear spectrogram (slide 21)

| Linear spectrogram | Mel spectrogram |
|---|---|
| Equally spaced frequency bins (31.25 Hz each here) | Perceptually spaced bands (narrow low, wide high) |
| 257 values per frame | 26–128 values per frame |
| Spends most of its numbers on 4–8 kHz, where little phonetic information lies | Spends its numbers where the ear (and phoneme identity) is most sensitive |

The slide's claims: the mel spectrogram gives **better speech discrimination** and a **more compact representation** for learning algorithms. Both follow from the table: fewer, better-placed numbers.

### 16.2 Mel spectrogram vs MFCC (slide 22)

| Log-mel spectrogram | MFCC |
|---|---|
| Keeps the band-by-band (time-frequency) structure | Applies a DCT, mixing all bands into each coefficient |
| Neighbouring bands are correlated | Coefficients roughly decorrelated |
| Keeps fine spectral detail (within the mel resolution) | **Discards fine spectral detail** (keeps 13 of 26) |
| A 2-D image (bands × frames) | One short vector per frame (stacked over time, also a matrix) |

### 16.3 Mel spectrograms in deep learning (slide 23)

- **Compatible with CNNs:** a log-mel spectrogram is an image (frequency × time), so convolutional networks designed for images apply directly.
- **Preserves local time-frequency patterns:** a formant transition is a local diagonal stroke; a CNN filter can learn to detect it. The DCT of MFCCs spreads that local pattern over all coefficients, which breaks this locality.
- **Works well with data augmentation:** you can hide random frequency bands or time stretches of the image (SpecAugment, §20.2).
- **Enables end-to-end learning:** the network learns everything after the log-mel stage itself, instead of relying on the hand-designed DCT step.

Slide 24, the last, is a closing "Thank you" slide with no content.

**Rule of thumb today:** classic GMM-HMM systems and small models use **MFCC + Δ + ΔΔ**; neural ASR (Whisper and most others) uses **log-mel spectrograms** (80 or 128 bands); some models go further and learn directly from the waveform (wav2vec 2.0 and similar self-supervised models).

---

## 17. From-Scratch Implementation and the librosa Cross-Check 🟡

The notebook implements every block with numpy only: `pre_emphasis`, `frame_signal`, `hamming`, `power_spectrum`, `hz_to_mel` / `mel_to_hz`, `mel_filterbank`, `dct_matrix`, `deltas`. The core is short:

```python
y      = pre_emphasis(x, 0.97)                      # 1
frames = frame_signal(y, L=400, H=160)              # 2   -> (98, 400)
win    = frames * hamming(400)                      # 3
P      = np.abs(np.fft.rfft(win, n=512)) ** 2       # 4-5 -> (98, 257)
E      = P @ mel_filterbank(26, 512, 16000)[0].T    # 6   -> (98, 26)
logE   = 10 * np.log10(np.maximum(E, 1e-10))        # 7   -> log-mel spectrogram
mfcc   = logE @ dct_matrix(26, 13).T                # 8   -> (98, 13)
feats  = np.hstack([mfcc, deltas(mfcc), deltas(deltas(mfcc))])   # (98, 39)
```

**Cross-check.** The same signal was run through librosa 1.0.1 (installed separately; the notebook itself does not need it and skips Part N if librosa is missing) with matching settings: `htk=True` (the slide's mel formula), `norm=None` (triangles of height 1), `fmin=0`, `fmax=8000`, `n_fft=512`, `win_length=400`, `hop_length=160`, the same Hamming array, `center=False`, `power=2.0`, `power_to_db(…, ref=1.0, amin=1e-10, top_db=None)` and `mfcc(…, dct_type=2, norm="ortho")`. One subtlety: librosa's frames are `n_fft` = 512 samples long with the 400-sample window centred inside them, so 56 zeros were prepended to the signal to line its frames up with these.

| Compared | Maximum difference (float64) | With librosa's default float32 filterbank |
|---|--:|--:|
| Mel filterbank weights (26 × 257) | **0** (identical) | 3.0 × 10⁻⁸ |
| Mel energies (98 × 26) | relative 1.3 × 10⁻¹³ | relative 3.5 × 10⁻⁸ |
| Log-mel (dB) | 5.8 × 10⁻¹³ dB | 1.5 × 10⁻⁷ dB |
| MFCCs (98 × 13; values up to 154.4) | **2.4 × 10⁻¹³** | 1.3 × 10⁻⁷ |
| Our DCT vs `scipy.fft.dct(type=2, norm="ortho")` | 1.1 × 10⁻¹³ | n/a |
| Deltas vs `librosa.feature.delta(width=5)`, interior frames | 3.6 × 10⁻¹⁴ | n/a |

In other words, the from-scratch pipeline and librosa agree to floating-point rounding. Two expected differences are not errors: (1) **delta edges** (the first and last two frames) differ, because librosa fits the edges by interpolation while this note repeats the edge frame (HTK style); (2) librosa's **default** `librosa.feature.mfcc(y=…)` gives different numbers unless you change its defaults, because it uses the Slaney mel formula, area-normalised filters, a Hann window, `center=True` padding (101 frames instead of 98) and a dB floor of 80 dB below the peak.

---

## 18. Beyond the Slides: LPC, Pitch Tracking, Normalisation 🔴

These topics often appear alongside MFCCs in speech courses and textbooks; they are not on the slides.

- **Linear Predictive Coding (LPC).** Predict each sample from the previous p samples, $`\hat{x}[n] = \sum_{i=1}^{p} a_i\, x[n-i]`$, choosing the $`a_i`$ to minimise the prediction error. The resulting all-pole filter $`1/(1 - \sum a_i z^{-i})`$ is a model of the vocal tract, so its peaks are the formants. A rule of thumb is p ≈ $`f_s`$/1000 + 2 (18 at 16 kHz). LPC was the basis of speech coding in mobile phones and of formant trackers. The **LPC cepstrum** and **PLP** (perceptual linear prediction) are LPC-based alternatives to MFCCs.
- **Pitch tracking.** Besides the cepstral method (§13), the **autocorrelation** method finds the lag at which a frame best matches a shifted copy of itself; modern trackers (YIN, pYIN, RAPT) refine this idea. Pitch matters for tonal languages, emotion, speaker recognition and text-to-speech.
- **Cepstral mean (and variance) normalisation (CMN/CMVN).** A microphone or telephone channel multiplies the spectrum by a fixed response $`G(f)`$. After the log it becomes an *added constant* in every frame, and after the DCT a constant added to every MFCC vector. Subtracting the per-utterance mean of each coefficient removes it. This is the practical pay-off of "log turns multiplication into addition".
- **Energy and c0.** Many systems replace c0 by the frame's log energy (HTK's "MFCC_E"); Kaldi's `--use-energy` option does the same.
- **Liftering.** HTK and Kaldi scale the MFCCs by $`1 + \frac{Q}{2}\sin(\pi k / Q)`$ (Q = 22 by default) so that higher coefficients, which are naturally small, have a comparable range.

---

## 19. 📝 Slide Corrections

Each was checked against the rendered slide image. Slide numbers are PDF page numbers.

1. **Slide 13, both STFT formulas.** The slide writes $`X(\omega, n) = \sum_n x(n) e^{j\omega n}`$ and $`X(k, n) = \sum_{n=0}^{N-1} x(n) e^{j 2\pi kn/N}`$. Three problems: (a) the **window is missing**, so as written they are just the ordinary Fourier transform/DFT of the whole signal and nothing is "short-time"; (b) the same letter n is used as the **summation variable and as the time-shift argument**, so the result cannot depend on n; (c) the exponent should be **negative**, $`e^{-j\omega n}`$ (the positive sign is the inverse transform). Correct forms are in §10.1: $`X(n, \omega) = \sum_m x[m]\, w[n-m]\, e^{-j\omega m}`$.
2. **Slide 18, Fourier pair.** $`X(j\omega) = \int x(t)\, e^{-2\pi f t}\, dt`$ is missing the **j** in the exponent (as written it is a growing/decaying exponential, not a Fourier kernel); it should be $`e^{-j 2\pi f t}`$. The inverse $`x(t) = \frac{1}{2\pi}\int X(j\omega)\, e^{2\pi f t}\, dt`$ integrates over **dt instead of dω** (it must integrate over frequency), again lacks j, and mixes ω with f: correct is $`\frac{1}{2\pi}\int X(j\omega)\, e^{j\omega t}\, d\omega`$, or equivalently $`\int X(f)\, e^{j2\pi ft}\, df`$ with no 1/2π. The phase factor $`e^{\angle X(j\omega)}`$ should be $`e^{j\angle X(j\omega)}`$. The same three slips repeat in the lines for $`x_m(t)`$ and $`x_c(t)`$; the correct real cepstrum is $`c(\tau) = \int \log\lvert X(f)\rvert\, e^{j2\pi f\tau}\, df`$ (§13.2).
3. **Slide 19, "linear below 1 kHz and logarithmic above".** The formula $`2595\log_{10}(1 + f/700)`$ is one smooth curve, not linear-then-log. It is only *approximately* linear below 1 kHz: Mel(500) = 607.45, not 500, and the slope falls from 1.61 mel/Hz at 0 Hz to 0.66 at 1 kHz. Say "approximately linear at low frequencies and approximately logarithmic at high frequencies". (The Slaney mel variant *is* exactly linear below 1 kHz, but it is a different formula.)
4. **Slide 20, "Inverse DCT".** Every toolkit applies the ordinary DCT-II to the log mel energies, and slide 22 itself says "MFCC applies DCT". The word "inverse" reflects the cepstrum's definition as an inverse transform of a log spectrum (§15.8); it does not mean a different computation.
5. **Slide 22, "Mel spectrogram is 2D; MFCCs are 1D vectors".** This compares an utterance-level object with a frame-level one. Per frame, both are 1-D vectors (26–128 log-mel values vs 13 MFCCs); per utterance, both are 2-D matrices (bands × frames vs coefficients × frames). The real differences are that MFCCs are decorrelated and truncated (and lose the local band structure). Likewise "Mel spectrogram preserves **full** time-frequency structure" is too strong: the mel spectrogram has already discarded the phase and merged 257 bins into 26–128 bands.
6. **Slide 16, "Blind deconvolution is also not possible".** Blind deconvolution means separating two convolved signals when *both* are unknown, which is exactly the speech situation, and it is possible under assumptions. Cepstral analysis itself is the classic example: it is called **homomorphic deconvolution** in the literature (Oppenheim and Schafer), which also qualifies slide 17's "decomposition without deconvolution". The slide's real point is that there is no *direct* inverse filter, because neither the source nor the system is known.
7. **Slide 3, spectra plotted to 8000 Hz.** The 40 ms segments' spectra show 0–8000 Hz with a mirror peak near 7550 Hz for the real peak near 450 Hz. With an 8 kHz sampling rate, everything above 4000 Hz is the mirror image of the lower half (§4.4); only 0–4 kHz should be read. The bullet "Stationarity: Frequency characteristics not changes with time" defines stationarity correctly, but speech itself is only **quasi-stationary** (as the figure's label says).
8. **Slide 9, sinc convention.** $`T\,\text{sinc}(\pi T f)`$ is right if sinc means $`\sin(x)/x`$ (unnormalised). With the normalised sinc used by numpy and many textbooks, $`\text{sinc}(x) = \sin(\pi x)/(\pi x)`$, the same transform is written $`T\,\text{sinc}(fT)`$. Both have zeros at ±1/T, as the slide's figure shows.
9. **Typos and wording.** "Voice, unvoiced and Silence" → **Voiced**, unvoiced and silence (slide 2); "not changes" → does not change (slide 3); "freameshift" → frame shift and "4 kHz message frequency" → 4 kHz signal bandwidth (slide 14); "Spreadout" → spread out (slide 17).

No hyperlinks appear on the slides apart from the instructor's e-mail address on slide 1, so there are no slide links to check.

---

## 20. Real-World Case Studies 🟢

### 20.1 OpenAI Whisper: a log-mel spectrogram front end

Whisper, OpenAI's multilingual speech recogniser (Radford et al., 2022), uses exactly the front end of §15 up to the log, then lets a Transformer do the rest. In the paper's words: "All audio is re-sampled to 16,000 Hz, and an 80-channel log-magnitude Mel spectrogram representation is computed on 25-millisecond windows with a stride of 10 milliseconds." Its released code sets `N_FFT = 400` and `HOP_LENGTH = 160` (exactly the 400/160 samples of §5), works on 30-second chunks, i.e. **3000 frames** per input, and builds its mel filters with librosa. The later large-v3 model uses **128** mel bins instead of 80. There is no DCT: this is the slide-23 "mel spectrogram in deep learning" route.

### 20.2 SpecAugment: augmenting the mel spectrogram like an image

Google's SpecAugment (Park et al., Interspeech 2019) augments training data by editing the **filter-bank (log-mel) features directly**: warping them in time, **masking blocks of frequency channels** and masking blocks of time steps. Applied to Listen, Attend and Spell models it reached 6.8% word error rate on LibriSpeech test-other without a language model, state of the art at the time. This is slide 23's "works well with data augmentation": hiding a band of a mel spectrogram is natural, while hiding "MFCC c5" has no physical meaning.

### 20.3 Kaldi: MFCCs in a classic ASR toolkit

The Kaldi toolkit's documentation describes its `compute-mfcc-feats` program step by step: typically 25 ms frames shifted by 10 ms; optional dithering, pre-emphasis and DC-offset removal; a window such as Hamming; FFT and power spectrum; energies in, for example, **23** triangular bins equally spaced on the mel scale; log; cosine transform keeping, for example, **13** coefficients; optional liftering. Deltas are added by a separate program (`add-deltas`), and cepstral mean and variance normalisation (CMVN, §18) is applied in the recipes. Every block of slide 20 appears in that list.

### 20.4 The original MFCC paper

Davis and Mermelstein ("Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences", *IEEE Trans. ASSP* 28(4), 1980, DOI 10.1109/TASSP.1980.1163420) compared mel-frequency cepstrum coefficients with linear-frequency cepstra, LPC-based features and reflection coefficients for word recognition, and found the mel-frequency cepstrum best. That result is why MFCCs became the default speech feature for the next three decades.

---

## 21. ⚠️ Common Confusions

| Confusion | Reality |
|---|---|
| "The FFT is a different transform from the DFT." | The FFT is a fast **algorithm** that computes exactly the DFT (46× fewer operations for N = 400). |
| "Zero-padding 400 samples to 512 improves frequency resolution." | It only samples the same smeared spectrum more finely (31.25 Hz grid instead of 40 Hz). Resolution is set by the **window length** (main lobe ≈ 4/T for Hamming). |
| "A longer window is always better." | Better frequency detail, worse time detail; beyond about 30 ms the sound itself changes (§8). |
| "Wideband means the spectrogram covers more frequencies." | It means each analysis **filter** is wide (short window). Both kinds cover the same frequency range. |
| "Vertical stripes in a wideband spectrogram are noise." | Each stripe is one glottal pulse; their spacing is the pitch period. |
| "Hamming and Hann are the same window." | Hamming: 0.54 − 0.46 cos, ends at 0.08, highest sidelobe −42.7 dB. Hann: 0.5 − 0.5 cos, ends at 0, sidelobe −31.5 dB but falling faster. |
| "Pre-emphasis removes noise." | It is a fixed high-pass tilt (+5.9 dB at 8 kHz, −30.5 dB at DC for α = 0.97) that balances the spectrum. It does nothing special to noise. |
| "The mel scale is linear below 1 kHz, exactly." | Not with the HTK formula on the slide: Mel(500) = 607.45. It is approximately linear there. |
| "Mel filters are equally wide." | Equally spaced **in mel**; in Hz they grow from 143.7 Hz (first) to 1481.4 Hz (last). |
| "Quefrency is a frequency." | It has units of **time** (seconds/ms). A pitch of 125 Hz gives a cepstral peak at 8 ms. |
| "MFCC c0 is the most important coefficient." | c0 is the frame's overall log level (loudness); it depends on microphone gain and is often replaced by log energy or normalised away. The shape information is in c1–c12. |
| "MFCCs keep pitch information." | Truncating the DCT to 13 coefficients removes most pitch harmonics; pitch is tracked separately if needed. |
| "librosa gives different MFCCs, so my code is wrong." | Check the defaults: Slaney mel, area-normalised filters, Hann window, `center=True`, an 80 dB floor. With matched settings the results agree to about 10⁻¹³ (§17). |
| "The log-mel spectrogram and MFCCs carry the same information." | MFCCs keep only the first 13 DCT coefficients, so fine spectral detail is lost; the log-mel spectrogram keeps it. |

---

## 22. 📝 Exam / Interview Questions

<details>
<summary><b>Q1.</b> Why is speech analysed in short frames? What frame length and shift are typical, and why?</summary>

Speech is non-stationary but quasi-stationary: over about 10–30 ms the vocal tract barely moves, so the spectrum is roughly constant. A frame must contain a few pitch periods (a 25 ms frame holds 3.1 periods at F0 = 125 Hz) yet be short enough to stay within one sound. Typical: 20–30 ms frames (25 ms) with a 10 ms shift, i.e. about 100 frames per second and 60% overlap.

</details>

<details>
<summary><b>Q2.</b> Write the Hamming window and state why it is preferred to a rectangular window.</summary>

$`w[n] = 0.54 - 0.46\cos(2\pi n/(N-1))`$, n = 0 … N − 1. The rectangular window's abrupt edges cause sidelobes as high as −13.3 dB (spectral leakage); Hamming's taper lowers the highest sidelobe to −42.7 dB. The cost is a main lobe about twice as wide (first zero at 2/N instead of 1/N).

</details>

<details>
<summary><b>Q3.</b> Distinguish wideband and narrowband spectrograms.</summary>

Wideband: short window (about 5 ms), wide analysis bandwidth (Hamming 5 ms: 800 Hz null to null). Good time resolution; shows formants as broad bands and individual glottal pulses as vertical striations; harmonics are not resolved. Narrowband: long window (about 50 ms), narrow bandwidth (80 Hz). Good frequency resolution; resolves individual harmonics as horizontal lines (pitch), but blurs timing.

</details>

<details>
<summary><b>Q4.</b> Explain how the cepstrum separates source and system.</summary>

Speech = source convolved with vocal-tract response; in frequency, $`X = EH`$. Taking the log of the magnitude gives $`\log\lvert X\rvert = \log\lvert E\rvert + \log\lvert H\rvert`$, a sum. The vocal-tract part varies slowly with frequency and the harmonic part ripples fast, so an inverse Fourier transform puts the vocal tract at low quefrency and the pitch at a peak at quefrency = one pitch period. Keeping the low quefrencies (liftering) gives the envelope; the peak location gives F0.

</details>

<details>
<summary><b>Q5.</b> Write the mel-scale formula. Convert 2000 Hz.</summary>

$`\text{Mel}(f) = 2595\log_{10}(1 + f/700)`$. 2000/700 = 2.857143; 1 + that = 3.857143; log₁₀ = 0.586266; × 2595 = **1521.36 mel**.

</details>

<details>
<summary><b>Q6.</b> Draw and explain the MFCC block diagram.</summary>

Pre-emphasis (y[n] = x[n] − 0.97x[n−1], boosts high frequencies) → frame blocking (25 ms / 10 ms) → windowing (Hamming) → DFT (512-point FFT) → power spectrum (|X|², 257 bins) → mel filterbank (26 triangular filters equally spaced in mel; weighted sums) → log (compress range; turns gain into an additive constant) → DCT (decorrelate, keep 13 = smooth envelope) → MFCC vector, usually extended with Δ and ΔΔ to 39 dimensions.

</details>

<details>
<summary><b>Q7.</b> Why take the log before the DCT, not after?</summary>

The cepstral idea needs the log first: it converts the product of source and filter spectra (and any channel gain) into a sum, so the DCT (a linear operation) can separate slow (envelope) from fast (harmonic) components, and a constant channel effect becomes an additive constant removable by mean normalisation. The log also matches loudness perception and compresses the dynamic range.

</details>

<details>
<summary><b>Q8.</b> Why are mel spectrograms, not MFCCs, used with CNNs and Transformers?</summary>

The log-mel spectrogram keeps local time-frequency structure (each value is one band at one time), so convolution filters can detect local patterns such as formant transitions, and augmentations like frequency masking are meaningful. The DCT in MFCCs mixes all bands into every coefficient, destroying locality, and discards detail a large network can exploit. Decorrelation, MFCCs' main advantage, was needed for diagonal-covariance GMMs, not for neural networks.

</details>

<details>
<summary><b>Q9.</b> What do deltas add, and how are they computed?</summary>

They describe how each coefficient changes over time (dynamics such as formant transitions), which static frames miss. $`d_t = \sum_{n=1}^{N} n(c_{t+n} - c_{t-n}) / (2\sum n^2)`$, typically N = 2 (denominator 10): the slope of a least-squares line through 5 frames. Applying it twice gives delta-deltas; 13 + 13 + 13 = 39 features.

</details>

<details>
<summary><b>Q10.</b> What is the time-frequency trade-off? Illustrate with a sine wave.</summary>

Analysing T seconds multiplies the signal by a window, which convolves the true spectrum with the window's transform, whose main lobe width is proportional to 1/T. A 200 Hz sine analysed over 30 ms shows a peak with zeros at 200 ± 33.3 Hz; over 250 ms, at 200 ± 4 Hz. Longer windows resolve frequencies better but cannot localise changes in time.

</details>

---

## 23. 📝 Practice Problems

24 problems: 🟢 basic · 🟡 exam-standard · 🔴 beyond the slides. Every number was computed in Python (notebook and figure script).

<details>
<summary><b>P1 🟢 (MCQ).</b> Speech is best described as: (a) stationary, (b) quasi-stationary over 10–30 ms, (c) stationary over several seconds, (d) periodic everywhere.</summary>

**(b).** Its spectrum changes from sound to sound (not stationary, so not (a) or (c)), but is roughly constant over 10–30 ms. Only voiced parts are (nearly) periodic, and unvoiced sounds and silence are not, so (d) is wrong.

</details>

<details>
<summary><b>P2 🟢.</b> A 2-second recording at 8 kHz is split into 20 ms frames with a 10 ms shift. How many samples per frame, what hop, and how many frames?</summary>

L = 0.020 × 8000 = **160** samples; H = 0.010 × 8000 = **80** samples. $`N_s = 16\,000`$. Frames = $`1 + \lfloor (16\,000 - 160)/80 \rfloor = 1 + \lfloor 198 \rfloor =`$ **199**.

</details>

<details>
<summary><b>P3 🟢.</b> Convert 300 Hz and 3000 Hz to mel. How many times larger is the mel value of 3000 Hz than that of 300 Hz?</summary>

Mel(300) = 2595 log₁₀(1 + 300/700) = 2595 log₁₀(1.428571) = 2595 × 0.154902 = **401.97 mel**. Mel(3000) = 2595 log₁₀(5.285714) = 2595 × 0.723104 = **1876.45 mel**. Ratio 1876.45/401.97 = **4.67**, although the Hz ratio is 10: the mel scale compresses high frequencies.

</details>

<details>
<summary><b>P4 🟢.</b> Which frequency (Hz) corresponds to 1500 mel? To 500 mel?</summary>

$`f = 700(10^{m/2595} - 1)`$. 1500 mel: 10^0.578035 = 3.784728 → 700 × 2.784728 = **1949.31 Hz**. 500 mel: 10^0.192678 = 1.558397 → 700 × 0.558397 = **390.88 Hz**.

</details>

<details>
<summary><b>P5 🟢.</b> fs = 8000 Hz and a 256-point FFT. What is the bin spacing, how many bins are kept, and which bin is 1 kHz?</summary>

Δf = 8000/256 = **31.25 Hz**; bins kept 256/2 + 1 = **129** (0 to 4000 Hz); 1000/31.25 = bin **32**.

</details>

<details>
<summary><b>P6 🟢.</b> Compute the 9-point Hamming window.</summary>

$`w[n] = 0.54 - 0.46\cos(2\pi n/8) = 0.54 - 0.46\cos(\pi n/4)`$. cos values: 1, 0.7071, 0, −0.7071, −1, … → w = **0.08, 0.2147, 0.54, 0.8653, 1.0, 0.8653, 0.54, 0.2147, 0.08**. (e.g. n = 1: 0.54 − 0.46 × 0.7071 = 0.54 − 0.3253 = 0.2147.)

</details>

<details>
<summary><b>P7 🟢.</b> Apply pre-emphasis with α = 0.95 to x = [2, 4, 4, 2].</summary>

y[0] = 2; y[1] = 4 − 0.95 × 2 = **2.1**; y[2] = 4 − 0.95 × 4 = **0.2**; y[3] = 2 − 0.95 × 4 = **−1.8**. So y = [2, 2.1, 0.2, −1.8]. The steady part (4, 4) almost vanishes; the changes survive.

</details>

<details>
<summary><b>P8 🟡.</b> For the pre-emphasis filter with α = 0.97 at fs = 16 kHz, find the gain in dB at 0 Hz, 1 kHz and 8 kHz.</summary>

Gain = $`\lvert 1 - 0.97 e^{-j2\pi f/f_s}\rvert`$. 0 Hz: 1 − 0.97 = 0.03 → 20 log₁₀ 0.03 = **−30.46 dB**. 1 kHz: angle 2π/16 = 22.5°; $`\lvert 1 - 0.97(\cos 22.5° - j\sin 22.5°)\rvert = \sqrt{(1 - 0.8962)^2 + 0.3712^2} = 0.3855`$ → **−8.28 dB**. 8 kHz: 1 + 0.97 = 1.97 → **+5.89 dB**.

</details>

<details>
<summary><b>P9 🟡.</b> For the 26-filter bank (0–8000 Hz, NFFT = 512, fs = 16 kHz), how far apart are the filter centres in mel, and what are the first three edges in Hz?</summary>

Mel(8000) = 2840.02; 28 points → spacing 2840.02/27 = **105.19 mel**. Edges: 0 mel → **0 Hz**; 105.19 mel → 700(10^(105.19/2595) − 1) = **68.5 Hz**; 210.37 mel → **143.7 Hz**. So filter 0 spans 0–143.7 Hz with its peak at 68.5 Hz.

</details>

<details>
<summary><b>P10 🟡.</b> A cepstrum computed at 16 kHz has its pitch peak at quefrency index 80. What is the quefrency in ms and the F0? Is the speaker more likely male or female?</summary>

80/16 000 s = **5 ms**; F0 = 1/0.005 = **200 Hz**. 200 Hz is inside the typical adult female range (165–255 Hz) and above the typical adult male range (90–155 Hz).

</details>

<details>
<summary><b>P11 🟡.</b> Repeat the hand pipeline of §15.9 (same 3 filters, fs = 8 kHz, NFFT = 16) with P = [0, 1, 4, 9, 16, 9, 4, 1, 0].</summary>

Weights (from §15.9): F1: 0.8935 @500, 0.1657 @1000. F2: 0.1065 @500, 0.8343 @1000, 0.6508 @1500, 0.1987 @2000. F3: 0.3492 @1500, 0.8013 @2000, 0.8426 @2500, 0.5617 @3000, 0.2809 @3500.

- E1 = 0.8935 × 1 + 0.1657 × 4 = **1.5562**
- E2 = 0.1065 × 1 + 0.8343 × 4 + 0.6508 × 9 + 0.1987 × 16 = **12.4806**
- E3 = 0.3492 × 9 + 0.8013 × 16 + 0.8426 × 9 + 0.5617 × 4 + 0.2809 × 1 = **26.0742**

dB: **1.9207, 10.9624, 14.1621**. DCT: c0 = 0.5774 × 27.0452 = **15.6146**; c1 = 0.7071 × (1.9207 − 14.1621) = **−8.6560**; c2 = 0.4082 × 1.9207 − 0.8165 × 10.9624 + 0.4082 × 14.1621 = **−2.3849**. The strongly negative c1 says the energy rises towards the higher bands (the spectrum peaks at 2000 Hz, inside filter 3's range).

</details>

<details>
<summary><b>P12 🟢.</b> Compute the orthonormal DCT-II of [5, 5, 5, 5]. What does the result tell you?</summary>

c0 = √(1/4) × 20 = **10**; every other $`c_k`$ = √(2/4) × 5 × (sum of 4 cosines that cancel) = **0**. A flat log-mel curve has only an average level (c0) and no shape. Hence: adding a constant to every log energy (a gain change) changes only c0.

</details>

<details>
<summary><b>P13 🟢.</b> A coefficient takes values [3, 3, 3, 5, 7] over five frames. Compute the delta at the middle frame (N = 2).</summary>

$`d_2 = [1 \times (5 - 3) + 2 \times (7 - 3)]/10 = (2 + 8)/10 =`$ **1.0**. (All five with edge padding: [0, 0.4, 1.0, 1.2, 1.0].)

</details>

<details>
<summary><b>P14 🟢.</b> How many numbers describe a 10-second utterance at 16 kHz as (a) raw samples, (b) 39-dimensional MFCC+Δ+ΔΔ features with a 25 ms / 10 ms framing?</summary>

(a) **160 000**. (b) 1 + ⌊(160 000 − 400)/160⌋ = **998** frames × 39 = **38 922** numbers, about 4.1 times fewer, and much more useful.

</details>

<details>
<summary><b>P15 🟡.</b> Design a 10-filter mel bank from 0 to 4000 Hz. Give the mel spacing and all edges in Hz.</summary>

Mel(4000) = 2146.06; 12 points → spacing 2146.06/11 = **195.10 mel**. Edges (Hz): **0, 132.3, 289.6, 476.6, 699.0, 963.4, 1277.8, 1651.6, 2096.1, 2624.6, 3252.9, 4000**. First filter 0–289.6 Hz wide (289.6 Hz); last 2624.6–4000 Hz (1375.4 Hz): 1375.4/289.6 = about **4.75** times wider.

</details>

<details>
<summary><b>P16 🟢 (MCQ).</b> Which window has the lowest highest-sidelobe level: (a) rectangular, (b) Hann, (c) Hamming?</summary>

**(c) Hamming**, −42.7 dB, vs Hann −31.5 dB and rectangular −13.3 dB (N = 240).

</details>

<details>
<summary><b>P17 🟡.</b> Two sinusoids at 1000 Hz and 1030 Hz are analysed with a 20 ms rectangular window. Will the spectrum show two separate peaks? What window length would you need?</summary>

A 20 ms rectangle's main lobe has zeros at ±1/0.02 = ±50 Hz, so each peak is 100 Hz wide at its base; two peaks 30 Hz apart merge into one. To separate them you need the main-lobe half-width 1/T below about 30 Hz: T > 1/30 s ≈ 33.3 ms for a rectangle, and about twice that (T > 2/30 s ≈ 66.7 ms) for a Hamming window, whose first zero is at 2/T.

</details>

<details>
<summary><b>P18 🟡.</b> Slide 14 style: a 0–4 kHz spectrogram uses 100 Hz frequency bins and 20 ms frames with a 10 ms shift. For a 2.5 s utterance, how many frequency bins, frames and tf cells?</summary>

Frequency bins 4000/100 = **40**. Frames 1 + ⌊(2.5 − 0.020)/0.010⌋ = 1 + 248 = **249**. Cells 40 × 249 = **9 960**.

</details>

<details>
<summary><b>P19 🟢.</b> Convert to dB: (a) a power ratio of 10⁶, (b) an amplitude ratio of 0.001, (c) an amplitude ratio of 2.</summary>

(a) 10 log₁₀ 10⁶ = **60 dB**. (b) 20 log₁₀ 0.001 = **−60 dB**. (c) 20 log₁₀ 2 = **6.02 dB**.

</details>

<details>
<summary><b>P20 🟡.</b> In the 26-filter bank of §15.6, the 1000 Hz FFT bin belongs to which filters, with what weights?</summary>

1000 Hz lies between edges 9 (921.46 Hz) and 10 (1080.08 Hz). Filter 8 (776.97, 921.46, 1080.08), falling side: (1080.08 − 1000)/158.62 = **0.505**. Filter 9 (921.46, 1080.08, 1254.2), rising side: (1000 − 921.46)/158.62 = **0.495**. They sum to 1.

</details>

<details>
<summary><b>P21 🔴.</b> Show that 2595 log₁₀(1 + f/700) and 1127 ln(1 + f/700) are the same formula, and check at 1000 Hz.</summary>

$`\log_{10} a = \ln a / \ln 10`$, so $`2595\log_{10} a = (2595/\ln 10)\ln a = (2595/2.302585)\ln a = 1126.99\ln a`$. At 1000 Hz: ln 2.428571 = 0.887303; × 1127 = **999.99** mel; and 2595 × 0.385351 = **999.99** mel.

</details>

<details>
<summary><b>P22 🟡 (long).</b> A colleague's MFCCs differ from librosa's default `librosa.feature.mfcc(y=…)` output. List the settings to check before concluding either is wrong.</summary>

Mel formula (HTK 2595 log₁₀(1+f/700) vs librosa's default Slaney; `htk=True`); filter normalisation (`norm=None` = peak 1 vs default `"slaney"` area normalisation); window type (Hamming vs librosa's default Hann) and symmetric vs periodic form; frame alignment and padding (`center=True` pads and gives 101 frames for 1 s, vs 98; librosa centres a shorter window inside `n_fft`); n_fft, win_length, hop; fmin/fmax; power vs magnitude spectrum; pre-emphasis (librosa does not apply it inside `mfcc`); log base and floor (`power_to_db` uses 10 log₁₀ with `top_db=80` clipping by default); DCT type and normalisation; liftering; float32 vs float64. With all matched, §17 shows agreement to about 10⁻¹³.

</details>

<details>
<summary><b>P23 🔴 (derivation).</b> A telephone channel multiplies every frame's spectrum by a fixed response G(f). Show that, in MFCCs, this adds the same vector to every frame, and give a way to remove it.</summary>

The power spectrum becomes $`\lvert G(f)\rvert^2 P_t(f)`$. If G is roughly constant across each mel filter, each filter energy becomes $`g_m E_{t,m}`$, with $`g_m`$ the filter's average of $`\lvert G\rvert^2`$. After the log: $`\log g_m + \log E_{t,m}`$, a constant vector added to every frame. The DCT is linear, so the MFCCs become $`c_t + \text{DCT}(\log g)`$, again the same vector for every t. Subtracting the per-utterance mean of each coefficient (**cepstral mean normalisation**) removes it, at the cost of also removing the speech's own long-term average.

</details>

<details>
<summary><b>P24 🟡 (long).</b> Explain, with numbers, why a 25 ms Hamming window at 16 kHz is a reasonable compromise for MFCC extraction.</summary>

Time: 25 ms is within the 10–30 ms quasi-stationary range and, with a 10 ms hop, gives about 100 frames/s, enough to follow fast events like stop bursts. Frequency: the Hamming main lobe is 4/0.025 = 160 Hz wide null to null and about 52 Hz at −3 dB, comfortably finer than the narrowest mel filter used for speech (the first filters are about 140–160 Hz wide), so the mel energies are not limited by the window. Pitch: it holds 3.1 periods of a 125 Hz voice and 5 of a 200 Hz voice, so the spectrum is stable from frame to frame; the harmonics this resolves are then smoothed away by the wide mel filters and the DCT truncation, which is intended. Size: 400 samples, padded to a 512-point FFT (31.25 Hz bins).

</details>

---

## 24. 🧾 Cheat Sheet

| Step | Formula / value | Worked number (16 kHz) |
|---|---|---|
| Frames | $`1 + \lfloor (N_s - L)/H \rfloor`$ | 1 s, 400/160 → **98** |
| DFT bin | $`f_k = k f_s / N`$ | NFFT 512 → 31.25 Hz, 257 bins |
| dB | 20 log₁₀(amplitude), 10 log₁₀(power) | ×1000 amplitude = 60 dB |
| Rectangle ↔ sinc | zeros at ±1/T | 30 ms → ±33.3 Hz |
| Hamming | $`0.54 - 0.46\cos(2\pi n/(N-1))`$ | ends 0.08; sidelobe −42.7 dB; first zero 2/N |
| Hann | $`0.5 - 0.5\cos(2\pi n/(N-1))`$ | ends 0; sidelobe −31.5 dB |
| Wideband / narrowband | ~5 ms / ~50 ms | Hamming 800 Hz / 80 Hz null to null |
| Cepstrum | IDFT of log\|X\| | F0 125 Hz → peak at 8 ms |
| Mel | $`2595\log_{10}(1 + f/700)`$ = 1127 ln(1 + f/700) | 1000 Hz → 999.99; 8000 Hz → 2840.02 |
| Inverse mel | $`700(10^{m/2595} - 1)`$ | 1500 mel → 1949.31 Hz |
| Pre-emphasis | $`y[n] = x[n] - 0.97x[n-1]`$ | −30.5 dB at DC, +5.9 dB at 8 kHz |
| Mel filterbank | 26 triangles, M+2 points equally spaced in mel | spacing 105.19 mel; 143.7 Hz → 1481.4 Hz wide |
| DCT-II | $`c_k = a_k\sum_m \ell_m\cos(\pi k(2m+1)/(2M))`$ | keep 13 |
| Deltas | $`\sum n(c_{t+n} - c_{t-n})/(2\sum n^2)`$ | N = 2 → divide by 10 |
| Final vector | 13 + 13 Δ + 13 ΔΔ | 39 per frame |

```python
import numpy as np
def mfcc(x, fs=16000, L=400, H=160, nfft=512, M=26, K=13, a=0.97):
    y = np.append(x[0], x[1:] - a * x[:-1])                                 # pre-emphasis
    n = 1 + (len(y) - L) // H
    fr = y[np.arange(L)[None] + H * np.arange(n)[:, None]]                  # frames
    fr = fr * (0.54 - 0.46 * np.cos(2 * np.pi * np.arange(L) / (L - 1)))    # Hamming
    P = np.abs(np.fft.rfft(fr, nfft)) ** 2                                  # power spectrum
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    e = 700 * (10 ** (np.linspace(0, mel(fs / 2), M + 2) / 2595) - 1)       # filter edges
    fk = np.arange(nfft // 2 + 1) * fs / nfft
    FB = np.array([np.maximum(0, np.minimum((fk - e[m]) / (e[m+1] - e[m]),
                                            (e[m+2] - fk) / (e[m+2] - e[m+1]))) for m in range(M)])
    logE = 10 * np.log10(np.maximum(P @ FB.T, 1e-10))                       # log-mel
    k, m = np.arange(K)[:, None], np.arange(M)[None]
    D = np.sqrt(2 / M) * np.cos(np.pi * k * (2 * m + 1) / (2 * M)); D[0] /= np.sqrt(2)
    return logE @ D.T                                                       # (frames, 13)
```

| Situation | Use |
|---|---|
| GMM-HMM, small models, speaker ID baselines | MFCC + Δ + ΔΔ (39), with CMVN |
| CNN / Transformer ASR (Whisper) | 80 or 128 log-mel bands, 25 ms / 10 ms |
| Pitch, intonation, tonal languages | narrowband view; cepstral or autocorrelation pitch tracker |
| Looking at formants and segment boundaries | wideband spectrogram |

---

## 25. 📚 Go Deeper: Curated Links

| What | Why | Link |
|---|---|---|
| Textbook chapter | Jurafsky & Martin, SLP3 Ch. 15 *Phonetics and Speech Feature Extraction*: windowing, DFT, mel scale, log mel spectrum | [SLP3 Ch. 15 (PDF)](https://web.stanford.edu/~jurafsky/slp3/15.pdf) |
| Next step | SLP3 Ch. 16 *Automatic Speech Recognition*, which consumes these features | [SLP3 Ch. 16 (PDF)](https://web.stanford.edu/~jurafsky/slp3/16.pdf) |
| Fourier intuition | 3Blue1Brown, *But what is the Fourier Transform? A visual introduction.* | [YouTube](https://www.youtube.com/watch?v=spUNpyF58BY) |
| Mel spectrograms | Valerio Velardo (The Sound of AI), *Mel Spectrograms Explained Easily* | [YouTube](https://www.youtube.com/watch?v=9GHCiiDLHQ4) |
| MFCCs | Valerio Velardo, *Mel-Frequency Cepstral Coefficients Explained Easily* | [YouTube](https://www.youtube.com/watch?v=4_SH2nfbQZ8) |
| Step-by-step tutorial | Haytham Fayek, *Speech Processing for Machine Learning: Filter banks, MFCCs and what's in-between* | [haythamfayek.com](https://haythamfayek.com/2016/04/21/speech-processing-for-machine-learning.html) |
| Integer-bin filterbank version | Practical Cryptography, *Mel Frequency Cepstral Coefficient (MFCC) tutorial* | [practicalcryptography.com](http://practicalcryptography.com/miscellaneous/machine-learning/guide-mel-frequency-cepstral-coefficients-mfccs/) |
| Open textbook | Aalto University, *Introduction to Speech Processing*: cepstrum, mel-cepstrum and MFCCs | [speechprocessingbook.aalto.fi](https://speechprocessingbook.aalto.fi/representations/melcepstrum/) |
| Windows reference | Wikipedia, *Window function* (Hamming, Hann and many more, with sidelobe levels) | [Wikipedia](https://en.wikipedia.org/wiki/Window_function) |
| Cepstrum history | Wikipedia, *Cepstrum* (Bogert, Healy & Tukey; quefrency, liftering) | [Wikipedia](https://en.wikipedia.org/wiki/Cepstrum) |
| Toolkit docs | Kaldi, *Feature extraction* (MFCC, filterbank and PLP computation) | [kaldi-asr.org](https://kaldi-asr.org/doc/feat.html) |
| Whisper | Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (log-mel front end) and its `audio.py` | [arXiv 2212.04356](https://arxiv.org/abs/2212.04356) · [code](https://github.com/openai/whisper/blob/main/whisper/audio.py) |
| SpecAugment | Park et al., Interspeech 2019 | [arXiv 1904.08779](https://arxiv.org/abs/1904.08779) |
| librosa | the reference Python audio library used for the cross-check | [GitHub](https://github.com/librosa/librosa) |
| Classic paper | Davis & Mermelstein (1980), *IEEE Trans. ASSP* 28(4): 357–366, DOI 10.1109/TASSP.1980.1163420 | (library access) |
| Classic textbooks | Rabiner & Schafer, *Theory and Applications of Digital Speech Processing*; Oppenheim & Schafer, *Discrete-Time Signal Processing* (homomorphic deconvolution) | (library) |

---

⬅️ [08 · Speech Acquisition and Signal Nature](08-Speech-Acquisition-and-Signal-Nature.md) · [SNLP Index](README.md)
