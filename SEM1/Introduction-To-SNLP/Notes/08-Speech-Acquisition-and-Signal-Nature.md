# 08 · Speech Acquisition and the Nature of the Speech Signal

> **Course:** Introduction to Speech and Natural Language Processing · speech part by Dr. Jagabandhu Mishra · IIIT Dharwad
>
> **Deck:** `4_intro_SNLP.pptx.pdf`, "Intro to SNLP, Lecture 4: Speech acquisition and Nature of Speech Signal" (24 slides). **Slide numbers in this note are PDF page numbers** (one slide per page; the deck has no printed slide numbers).
>
> **Status:** Based on the slides (no class transcript). Sections 2, 4–9, 12–13, 17–18 and 20 follow the deck in order (slide 24 is "Thank You"). Sections 3, 10, 11, 14, 15, 16 and 19 add what the deck shows in pictures but never explains (what sound is, the Nyquist theorem, aliasing, the 6.02·b + 1.76 dB rule, bit rates, short-time stationarity, short-time energy and zero-crossing rate); these parts are tagged 🟡 or 🔴. Slide 23's exam question is solved in §20.
>
> **Written for beginners.** No signal processing is assumed, only school maths. Each idea starts with an everyday picture, then the definition (every symbol explained where it appears), then a small example worked by hand, then where it is used in practice.
>
> **Figures and numbers:** figures by [`code/figures_08.py`](code/figures_08.py); every number is printed by the notebook [`code/08_speech_acquisition_deep_dive.ipynb`](code/08_speech_acquisition_deep_dive.ipynb) (numpy 2.4.6, scipy 1.18.0; all signals are synthesised, nothing is downloaded).
>
> **Difficulty tags:** 🟢 core / on the slides · 🟡 needs practice / exam-standard · 🔴 beyond the slides
>
> **Builds on:** [Note 01 §6](01-Information-Layers-of-SNLP.md#6-layer-1-phonetics-) (phonetics, formants, the source–filter model), [Note 06](06-Speech-Processing-Motivation-and-Production.md) (speech production: vowels and consonants) and [Note 07](07-Designing-Spoken-LLMs.md) (spoken LLMs, speech tokens, speech encoders).

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Where This Lecture Fits: The Recap Slide](#2-where-this-lecture-fits-the-recap-slide-)
3. [Sound from Zero: Pressure Waves, Frequency, Amplitude, Decibels](#3-sound-from-zero-pressure-waves-frequency-amplitude-decibels-)
4. [The Acquisition Chain: From Air to Bits](#4-the-acquisition-chain-from-air-to-bits-)
5. [The Ear and the Microphone](#5-the-ear-and-the-microphone-)
6. [Playback: The Loudspeaker](#6-playback-the-loudspeaker-)
7. [Analog, Discrete-Time and Digital Signals](#7-analog-discrete-time-and-digital-signals-)
8. [Sampling: Taking Snapshots](#8-sampling-taking-snapshots-)
9. [The Sampling Process: Impulse Train and Sample-and-Hold](#9-the-sampling-process-impulse-train-and-sample-and-hold-)
10. [The Nyquist Theorem](#10-the-nyquist-theorem-)
11. [Aliasing: When Sampling Lies](#11-aliasing-when-sampling-lies-)
12. [Choosing the Sampling Rate: Vowels, Fricatives, Music](#12-choosing-the-sampling-rate-vowels-fricatives-music-)
13. [Quantisation and Bit Resolution](#13-quantisation-and-bit-resolution-)
14. [Quantisation Noise and the 6 dB-per-Bit Rule](#14-quantisation-noise-and-the-6-db-per-bit-rule-)
15. [Bit Rates and File Sizes](#15-bit-rates-and-file-sizes-)
16. [The Nature of the Speech Signal: Non-Stationary but Short-Time Stationary](#16-the-nature-of-the-speech-signal-non-stationary-but-short-time-stationary-)
17. [Broad Segmentation: Voiced, Unvoiced and Silence](#17-broad-segmentation-voiced-unvoiced-and-silence-)
18. [Speech as Signal and System: The Source–Filter Model](#18-speech-as-signal-and-system-the-sourcefilter-model-)
19. [Telling the Three Apart: Short-Time Energy and Zero-Crossing Rate](#19-telling-the-three-apart-short-time-energy-and-zero-crossing-rate-)
20. [The Slide-23 Questions, Solved](#20-the-slide-23-questions-solved-)
21. [Slide Corrections](#21--slide-corrections)
22. [Real-World Case Studies](#22-real-world-case-studies-)
23. [Common Confusions](#23-️-common-confusions)
24. [Exam / Interview Questions](#24--exam--interview-questions)
25. [Practice Problems](#25--practice-problems)
26. [Cheat Sheet](#26--cheat-sheet)
27. [Go Deeper: Curated Links](#27--go-deeper-curated-links)

---

## 1. Big Picture

A computer cannot store a voice. It can only store a **list of numbers**. This lecture is about how a voice becomes that list, and what the list looks like once we have it.

```mermaid
flowchart LR
    A["Speaker<br/>(lungs, vocal folds,<br/>mouth)"] -->|"pressure waves<br/>in air"| B["Microphone<br/>(acoustic → electric)"]
    B -->|"continuous voltage<br/>(analog signal)"| C["Anti-alias<br/>low-pass filter"]
    C --> D["Sampler<br/>(fs snapshots per second)"]
    D -->|"discrete-time<br/>samples"| E["Quantiser<br/>(round to 2^b levels)"]
    E -->|"digital signal<br/>001010010…"| F["Computer:<br/>ASR, spoken LLM,<br/>storage"]
    F -->|"numbers"| G["DAC + loudspeaker<br/>(electric → acoustic)"]
```

The two knobs that decide quality and cost are:

| Knob | Plain meaning | Too small gives | Typical speech value |
|---|---|---|---|
| **Sampling rate** fs | snapshots per second | lost high sounds (/s/, /sh/) and **aliasing** (fake tones) | 16,000 per second (16 kHz) |
| **Bit depth** b | how finely each snapshot is measured | **quantisation noise** (hiss, distortion) | 16 bits per snapshot |

The second half of the lecture looks at the resulting list of numbers and finds that speech is made of three kinds of stretch: **voiced** (vocal folds buzzing, like vowels), **unvoiced** (hissing air, like /s/) and **silence**. Two very cheap measurements, **short-time energy** and **zero-crossing rate**, are enough to tell them apart.

> 💡 **The single most important idea:** sampling at fs can only represent frequencies up to **fs/2**. Anything above fs/2 is not just lost: it comes back disguised as a lower frequency (aliasing) unless it is filtered out first.

---

## 2. Where This Lecture Fits: The Recap Slide 🟢

**Slide 1** is the title page: *Intro to SNLP, Lecture 4, Speech acquisition and Nature of Speech Signal*, by Jagabandhu Mishra.

**Slide 2 (Recap)** lists what the previous speech lectures covered, next to a picture of a **voice AI calling agent** (source printed on the slide: [majazisoft.com, "What is a Voice AI Calling Agent"](https://majazisoft.com/what-is-a-voice-ai-calling-agent-vapi-ai-full-beginner-friendly-guide/)).

| Recap bullet | Where it is explained |
|---|---|
| LLM (token, transformer) | [Note 07](07-Designing-Spoken-LLMs.md). A **token** is the small unit (a word piece) an LLM reads and writes; a **transformer** is the neural network architecture behind LLMs. |
| End-to-end spoken LLM; speech token; speech encoder; tasks of spoken LLMs | [Note 07](07-Designing-Spoken-LLMs.md) |
| Speech production; units of speech: vowels and consonants | [Note 06](06-Speech-Processing-Motivation-and-Production.md) |
| **Speech acquisition and processing?** | **This note** |

The picture shows the five steps of a phone-based voice agent:

1. **Caller dials and speaks.** The telephony layer (the gateway to the phone network) routes the call to the agent.
2. **Speech-to-Text (STT), "the ears":** the caller's audio is transcribed in real time.
3. **LLM, "the brain":** it reads the text and decides what to say.
4. **Text-to-Speech (TTS), "the voice":** the reply is turned into audio.
5. **Caller hears the AI**, and the cycle repeats.

The question mark on the last recap bullet is the point of this lecture: step 2 assumes the voice has already become numbers. How does that happen, and what do those numbers look like? Note that this agent works over the **telephone network**, which samples at 8 kHz; §12 and §22 show why that matters.

---

## 3. Sound from Zero: Pressure Waves, Frequency, Amplitude, Decibels 🟡

The deck assumes this background; here it is from zero.

### 3.1 What sound is

**Analogy.** Push a slinky spring at one end. Each coil pushes the next, a region of squeezed coils travels along, and then a region of stretched coils follows. No coil travels the whole length; only the **squeeze** travels.

Sound is the same thing in air. When you speak, your vocal folds and mouth push air molecules, which push their neighbours, so regions of slightly **higher pressure** (compression) and slightly **lower pressure** (rarefaction) travel outward at the **speed of sound**, c ≈ 343 metres per second in air at 20 °C. Slide 3 calls this **acoustic energy (air particle movement)**.

- The changes are tiny. Normal air pressure is 101,325 pascals (Pa). Conversational speech is commonly quoted at about 60 dB SPL (defined in §3.3), which is a pressure wiggle of only 0.02 Pa, about 2 parts in 10 million of the air pressure (0.02 / 101,325 = 1.97 × 10⁻⁷).
- A plot of "pressure at one point against time" is a **waveform**. Every waveform in the deck (slides 8, 10, 12, 15, 18, 19, 21, 22) is such a plot, after the microphone has turned pressure into voltage and the computer has turned voltage into numbers.

### 3.2 Frequency, period, wavelength, amplitude

| Term | Symbol and unit | Meaning | Everyday picture |
|---|---|---|---|
| **Period** | T, seconds | time for one full cycle of a repeating wave | time between two swings of a playground swing |
| **Frequency** | f = 1/T, **hertz (Hz)** = cycles per second | how many cycles per second | swings per second |
| **Wavelength** | λ = c / f, metres | distance between two compressions in the air | distance between two crests on a pond |
| **Amplitude** | A | size of the pressure wiggle | how hard you push the swing |

Higher frequency is heard as **higher pitch**; larger amplitude is heard as **louder**. Humans hear roughly 20 Hz to 20,000 Hz (20 kHz; k = kilo = 1000), and the upper limit falls with age.

**Worked example 3.1 (period and wavelength).** A 1000 Hz tone:

- period T = 1 / 1000 s = **1 ms** (millisecond, a thousandth of a second);
- wavelength λ = 343 / 1000 = **0.343 m**.

For 100 Hz (close to a male voice's pitch): T = 10 ms, λ = 3.43 m. For 8000 Hz (the hiss of /s/): T = 0.125 ms, λ = 0.0429 m (notebook Part A).

**A pure tone** (one frequency) is a sine wave:

```math
x(t) = A \sin(2\pi f t + \phi)
```

Here t is time in seconds, A the amplitude, f the frequency in Hz and φ (phi) the **phase**, the starting point of the cycle. Real sounds are **sums** of many such sine waves. Listing how strong each frequency is gives the **spectrum** (plural spectra). The tool that computes it is the **Fourier transform** (FT); a computer uses a fast version called the FFT. Every "Magnitude Spectrum" plot on the slides is the output of an FFT: frequency on the x-axis, strength on the y-axis.

### 3.3 Decibels

Sound strengths span a huge range, so they are compared on a **logarithmic** scale, the **decibel (dB)**:

```math
\text{dB} = 10 \log_{10}\!\left(\frac{P_1}{P_2}\right) = 20 \log_{10}\!\left(\frac{A_1}{A_2}\right)
```

P₁, P₂ are **powers** (energy per second); A₁, A₂ are **amplitudes**. Power grows with amplitude squared, which is why the second form has 20 instead of 10.

**Worked example 3.2.**

- Power ratio 100 → 10 log₁₀ 100 = 10 × 2 = **20 dB**.
- Amplitude ratio 2 → 20 log₁₀ 2 = 20 × 0.30103 = **6.02 dB**. Remember this one: it is the "6 dB per bit" of §14.
- **dB SPL** (sound pressure level) uses the reference pressure 20 µPa (micropascals), roughly the quietest sound a young ear hears. 60 dB SPL → amplitude ratio 10^(60/20) = 1000 → 1000 × 20 µPa = **0.02 Pa**, the number used in §3.1.

The y-axes "Spectral amplitude (dB)" on slides 10, 11, 13, 19 and 21 use this scale: every 20 dB up means 10 times larger amplitude.

---

## 4. The Acquisition Chain: From Air to Bits 🟢

**Slide 3** gives the whole lecture in four bullets:

1. **Acoustic → analog electrical:** a **transducer**, the **microphone**. (A transducer is any device that converts one form of energy into another.)
2. **Electrical → acoustic:** a transducer, the **speaker**.
3. **Analog → discrete-time signal:** **sampling**, controlled by the **sampling frequency**.
4. **Discrete-time → digital:** **quantisation**, controlled by the **bit resolution**.

The slide's picture is the chain: *sound source* (a person talking) → *acoustic propagation* (the curved lines: pressure waves spreading through air) → *microphone* (acoustic → electric) → *ADC hardware* (analog-to-digital converter: continuous waveform → samples) → *digital audio* "001010010…". A second panel shows **acoustic energy (air particle movement)** → microphone → **electrical energy (electron movement)**.

| Stage | Input | Output | Defined by |
|---|---|---|---|
| Microphone | pressure p(t) | voltage v(t), continuous in time and value | its sensitivity and frequency response |
| Sampling | v(t) | v(nTs): one value every Ts seconds | sampling rate fs = 1/Ts |
| Quantisation | v(nTs), any real value | one of 2^b allowed values, stored as b bits | bit depth b |

In a real sound card, sampling and quantisation happen inside one chip, the ADC. In a laptop or phone, the microphone, the anti-alias filter (§11) and the ADC are all built in; your code just receives the numbers.

---

## 5. The Ear and the Microphone 🟢

**Slide 4** compares two receivers of the same acoustic sound.

**Top: the ear.** The sound wave enters the outer ear (pinna and auditory canal) and vibrates the **eardrum** (tympanic membrane). Three tiny bones (malleus, incus, stapes) pass the vibration to the inner ear (cochlea; the semicircular canals next to it handle balance), where hair cells turn it into nerve signals. The ear is nature's transducer: pressure in, electrical nerve signals out.

**Bottom: the moving-coil (dynamic) microphone.**

1. The acoustic sound **vibrates a diaphragm**, a thin, light membrane, exactly like an eardrum.
2. The diaphragm is attached to a **coil** of wire sitting in the field of a **magnet** (the S and N poles in the picture). "Diaphragm moves coils."
3. A wire moving in a magnetic field has a voltage induced in it (**Faraday's law of induction**). So the coil's motion becomes a voltage on the **electrical output leads**.
4. Result: an **electrical signal** whose shape follows the pressure wave. It is **analog**: smooth and continuous, with infinitely many possible values.

**Analogy.** The diaphragm is a sail and the coil is a bicycle dynamo: the more the wind (sound) pushes, the more voltage comes out.

🔴 **Other microphone types** (beyond the slides): **condenser** microphones use the diaphragm as one plate of a capacitor, so motion changes the capacitance and hence a voltage (studio microphones). **MEMS** microphones are tiny silicon condenser microphones; they are the ones in phones, laptops and smart speakers. All of them do the same job: pressure in, voltage out.

---

## 6. Playback: The Loudspeaker 🟢

**Slide 5** runs the chain backwards: **electrical energy (electron movement)** → speaker → **acoustic energy (air particle movement)**. The right-hand diagram of a **moving-coil speaker**:

1. The audio voltage arrives on the **electrical input leads** and flows through a **coil** sitting in a **magnet**'s field.
2. A current in a magnetic field feels a force (the motor effect), so "electrical input moves coils within magnetic field".
3. The coil is glued to the **diaphragm (speaker cone)**: "coils vibrate diaphragm".
4. The cone pushes the air, sending out the acoustic sound.

It is the microphone run in reverse; in fact a small dynamic speaker can work as a crude microphone. Before the speaker, the computer's numbers must be turned back into a smooth voltage by a **DAC** (digital-to-analog converter). For a voice agent (slide 2), step 4 (TTS) produces numbers and the DAC plus speaker produce the sound the caller hears.

---

## 7. Analog, Discrete-Time and Digital Signals 🟢

**Slide 9** shows the most useful diagram in the deck: one analog signal turned into a digital one by two different routes.

```mermaid
flowchart TB
    A["analog signal x(t)<br/>continuous time, continuous value"] -->|"sampling"| B["time-discrete signal x[k]<br/>discrete time, continuous value"]
    A -->|"quantisation"| C["quantised signal x_Q(t)<br/>continuous time, discrete value"]
    B -->|"quantisation"| D["digital signal x_Q[k]<br/>discrete time, discrete value"]
    C -->|"sampling"| D
```

| Signal | Time axis | Value axis | Picture on slide 9 | Example |
|---|---|---|---|---|
| **Analog** x(t) | continuous (any instant) | continuous (any value) | smooth curve | voltage from a microphone |
| **Discrete-time** x[k] | only at instants k·Ts | any value | stems (lollipops) of any height | samples before rounding |
| **Quantised** x_Q(t) | continuous | only allowed levels | staircase | a rounded but unsampled voltage |
| **Digital** x_Q[k] | only at instants k·Ts | only allowed levels | stems whose tops sit on dashed level lines | a WAV file |

**Notation.** Round brackets, x(t), mean a function of continuous time t. Square brackets, x[k] or x[n], mean the k-th (or n-th) number in a list. The link between them is x[n] = x(nTs).

**Analogy.** A film camera does both steps to a moving scene: it takes 24 frames per second (sampling in time) and each frame stores colours from a limited palette (quantisation in value).

The order does not matter for the final result (both routes meet at the bottom of the diagram), but real ADCs sample first and quantise second.

---

## 8. Sampling: Taking Snapshots 🟢

**Slide 6 (Analog to Discrete)** shows a microphone feeding a waveform drawn on a grid with binary codes (0000 … 1011) down the side, and a yellow-filled curve S(t) with blue dots S_i at instants t = 0, 1, …, 13. The dots are the **samples**: the only values the computer will keep.

**Analogy.** Measuring the temperature of a room once every hour. Between the readings, you do not know what happened; you only have the list of readings.

**Definitions.**

- **Sampling period** (sampling interval) **Ts**: time between two samples, in seconds (slide 7: "Sampling Interval Ts").
- **Sampling rate** (sampling frequency) **fs = 1/Ts**: samples per second, in Hz.
- The n-th sample is x[n] = x(n·Ts), for n = 0, 1, 2, …

**Worked example 8.1.**

- fs = 16 kHz → Ts = 1 / 16,000 s = **62.5 µs** (microseconds).
- fs = 8 kHz → Ts = **125 µs**; fs = 44.1 kHz → Ts = **22.676 µs** (notebook Part A).
- A 25 ms stretch of speech at 16 kHz contains 0.025 × 16,000 = **400 samples**. This "400" reappears in §19 and in Whisper (§22).

---

## 9. The Sampling Process: Impulse Train and Sample-and-Hold 🟢

**Slide 7** gives two views of the same operation.

### 9.1 The mathematical view: multiplying by an impulse train

The left diagram has three panels:

- **Modulating signal** x(t): the analog input, a smooth wave over 0–2 s (also labelled X(s), its Laplace transform, a frequency-domain description you can ignore here).
- **Carrier signal** δ(t): a row of equally spaced, very tall, very thin spikes, one every Ts. Each spike is an **impulse** (the Dirac delta, δ). A row of them is an **impulse train**.
- **Output signal** x*(t): the product. Wherever a spike sits, the output is a spike whose height equals x at that instant; everywhere else the output is zero. So x*(t) keeps exactly the samples.

```math
x^{*}(t) = x(t)\cdot \sum_{n=-\infty}^{\infty} \delta(t - nT_s) = \sum_{n=-\infty}^{\infty} x(nT_s)\,\delta(t - nT_s)
```

Here $`\delta(t - nT_s)`$ is a spike at time $`nT_s`$, and the sum $`\sum_n`$ adds one spike per sample. The names "modulating" and "carrier" come from radio: sampling is like amplitude modulation of a pulse carrier by the signal.

🔴 **Why this view is useful.** Multiplying by a spike train in time is the same as **copying the spectrum** every fs Hz in frequency. The copies sit at 0, ±fs, ±2fs, … If the original spectrum is wider than fs/2, neighbouring copies overlap. That overlap is aliasing (§11), and it is the cleanest proof of the Nyquist theorem (§10).

### 9.2 The hardware view: the sample-and-hold circuit

The right diagram is a **sample-and-hold circuit**: analog input (AI) → buffer amplifier → a **switch** driven by a **control signal** (C) → a **holding capacitor** → output buffer → analog output (AO).

- When the switch closes, the capacitor charges to the input voltage (**sample**).
- When the switch opens, the capacitor keeps that voltage steady (**hold**) for the converter to measure it calmly.
- Closing the switch every Ts seconds produces the samples.

**Analogy.** A photographer who opens the shutter briefly, then holds up the photo long enough for someone to measure it.

---

## 10. The Nyquist Theorem 🟡

The slides use the result (slide 10: "After sampling we can only see the signal frequency from −fs/2 to fs/2"; slide 23's questions) without naming it. Here it is.

**Intuition.** To know that a wave goes up and down, you must catch it at least once going up and once going down in every cycle: **at least two samples per cycle**. Fewer than that and a fast wave can look like a slow one.

**The theorem (Nyquist–Shannon sampling theorem).** If a signal contains **no frequencies above** $`f_{\max}`$ (it is **band-limited**), then it can be **perfectly reconstructed** from its samples if

```math
f_s > 2 f_{\max}
```

- $`f_s`$ = sampling rate (Hz);
- $`f_{\max}`$ = the highest frequency present in the signal (Hz);
- $`2 f_{\max}`$ is called the **Nyquist rate** (the minimum sampling rate for this signal);
- $`f_s / 2`$ is called the **Nyquist frequency** (the highest frequency a given sampling rate can represent).

Do not mix the two up: the Nyquist **rate** is a property of the signal; the Nyquist **frequency** is a property of the sampler.

**Worked example 10.1.**

| Signal | f_max | Nyquist rate 2f_max | Is fs enough? |
|---|---|---|---|
| telephone speech (band-limited to 3400 Hz) | 3400 Hz | 6800 Hz | fs = 8000 Hz > 6800 Hz ✓ |
| wideband speech (up to 7000 Hz) | 7000 Hz | 14,000 Hz | fs = 16,000 Hz ✓ |
| full human hearing | 20,000 Hz | 40,000 Hz | fs = 44,100 Hz ✓ |
| slide 23's signal | 2 Hz | 4 Hz | fs = 10 Hz ✓; fs = 3 Hz ✗ |

**Why "strictly greater".** At exactly fs = 2f, a sine could be sampled exactly at its zero crossings, giving all zeros. That is why the condition is ">" and why practical systems leave a margin (CD audio: 44.1 kHz for a 20 kHz band).

🔴 **How reconstruction works.** The perfect rebuild draws a **sinc** pulse (sin(πx)/(πx)) centred on each sample, scaled by the sample's value, and adds them all up (Whittaker–Shannon interpolation). A DAC approximates this with a "hold" plus a smoothing low-pass filter. The video by Xiph in §27 shows this on real lab equipment.

**Real-world.** Every audio standard is a Nyquist decision: telephone 8 kHz for a 300–3400 Hz band (§22), ASR 16 kHz for speech up to about 8 kHz, CDs 44.1 kHz for hearing up to 20 kHz.

---

## 11. Aliasing: When Sampling Lies 🟡

### 11.1 The picture

**Analogy: the wagon-wheel effect.** In films, a fast-spinning car wheel can look as if it turns slowly, or even backwards. The camera's 24 frames per second are too few for the fast rotation, so our eyes connect the dots into the wrong, slower motion. Sampling does the same with sound.

![A 2 Hz cosine sampled at 10 Hz and at 3 Hz](images/08_aliasing_sine.png)

*Top: sampled at 10 Hz (5 samples per cycle), the dots clearly trace the 2 Hz wave. Bottom: sampled at 3 Hz (1.5 samples per cycle), the dots 1, −0.5, −0.5, 1, … fit a 1 Hz wave (orange) exactly. From the samples alone, nobody can tell which wave was recorded. This is the signal of the slide-23 question.*

**Definition.** **Aliasing** is the appearance, after sampling, of a frequency component at a wrong, lower frequency (its **alias**) because the original frequency was above fs/2. The alias is indistinguishable from a real tone at that frequency, so it cannot be removed afterwards.

### 11.2 The folding rule

For a real tone of frequency f sampled at fs, the frequency seen after sampling is:

```math
f_{\text{alias}} = \left| f - k f_s \right|, \quad \text{with the integer } k \text{ chosen so that } 0 \le f_{\text{alias}} \le \frac{f_s}{2}
```

A step-by-step recipe that always works:

1. Compute r = f mod fs (the remainder after removing whole multiples of fs).
2. If r ≤ fs/2, the alias is r. Otherwise the alias is fs − r.

**Why it works.** A sample of a cosine at frequency f is $`\cos(2\pi f n / f_s)`$. Adding a whole multiple of fs to f adds a whole multiple of 2π·n to the angle, which changes nothing; and cos is symmetric, cos(−θ) = cos θ, so f and fs − f also give identical samples.

![Frequency folding at 10 kHz](images/08_frequency_folding.png)

*The input frequency (x-axis) is folded back and forth between 0 and fs/2 like a paper fan. At fs = 10 kHz, tones at 3, 7, 13 and 17 kHz all end up at 3 kHz.*

### 11.3 Worked example: a 7 kHz tone sampled at 10 kHz

1. Nyquist frequency = 10,000 / 2 = 5000 Hz. Since 7000 > 5000, the tone will alias.
2. r = 7000 mod 10,000 = 7000.
3. r = 7000 > 5000, so the alias = 10,000 − 7000 = **3000 Hz**.
4. **Proof with the samples.** The n-th sample is $`\cos(2\pi \cdot 7000 \cdot n / 10000) = \cos(2\pi \cdot 0.7 n)`$. Since $`0.7 n = n - 0.3 n`$ and a whole number of turns $`2\pi n`$ changes nothing, this equals $`\cos(-2\pi \cdot 0.3 n) = \cos(2\pi \cdot 0.3 n)`$, which is exactly the n-th sample of a 3000 Hz tone.
5. **Check with the computer.** The notebook (Part B) samples a 7 kHz cosine at 10 kHz for one second and takes the FFT: the peak is at **3000.0 Hz**. The largest difference between the 7 kHz and the 3 kHz sample sequences is 1.2 × 10⁻¹¹ (pure rounding error).

More examples from the notebook:

| True f | fs | f mod fs | Seen at |
|---|---|---|---|
| 5000 Hz | 8000 Hz | 5000 > 4000 | 8000 − 5000 = **3000 Hz** |
| 6000 Hz | 8000 Hz | 6000 > 4000 | **2000 Hz** |
| 9000 Hz | 16,000 Hz | 9000 > 8000 | **7000 Hz** |
| 13,000 Hz | 10,000 Hz | 3000 ≤ 5000 | **3000 Hz** |
| 25,000 Hz | 44,100 Hz | 25,000 > 22,050 | **19,100 Hz** |
| 2 Hz | 3 Hz | 2 > 1.5 | **1 Hz** |

### 11.4 The cure: the anti-aliasing filter

Since an alias cannot be removed after sampling, it must be prevented **before** sampling: a **low-pass filter** (it passes low frequencies and blocks high ones) removes everything above fs/2. This **anti-aliasing filter** sits in every ADC, and every good resampling routine (for example `scipy.signal.decimate` or `resample_poly`) applies one in software.

**Worked example 11.2 (resampling a fricative).** A synthetic /s/ (white noise kept above 3.5 kHz) at fs = 16 kHz has **89.35 %** of its energy above 4 kHz (notebook Part C). Converting it to 8 kHz:

![Resampling a fricative from 16 kHz to 8 kHz with and without an anti-alias filter](images/08_fricative_resampling.png)

- **With** the anti-alias filter, only **8.18 %** of the power survives: the 4–8 kHz part is honestly gone (the 10.65 % that was below 4 kHz, minus what the filter's sloping edge trims).
- **Without** the filter (just dropping every second sample), **98.83 %** of the power is still there, but the 4–8 kHz hiss has **folded into 0–4 kHz**, making a flat, wrong spectrum. The /s/ has become a different sound.

---

## 12. Choosing the Sampling Rate: Vowels, Fricatives, Music 🟢

**Slide 8 (Significance of Sampling)** states the rule of thumb:

> **8 kHz for vowel-like sounds, 16 kHz for fricative-like sounds and 44 kHz for music.**

The slide's pictures explain why:

- **Left, top:** a 32 ms voiced segment (it repeats about every 4.5 ms: seven big downward dips in 32 ms, so the pitch is roughly 1 / 0.0045 ≈ 220 Hz, read from the axes) and its spectrum from 0 to 4 kHz. The spectrum shows evenly spaced peaks (harmonics of the **fundamental frequency**, the repetition rate) under a smooth envelope with bumps (the **formants**, resonances of the mouth; Note 01 §6). Most of the energy is below 4 kHz, so 8 kHz sampling (Nyquist frequency 4 kHz) keeps it.
- **Left, bottom:** a 32 ms unvoiced segment: noise with no repetition. Its spectrum rises towards 3 kHz and is cut off near 4 kHz, so this sound's energy continues above what this plot can show.
- **Right:** power spectra of a **trumpet**, a **piano** and their **mixture** up to 18,000 Hz. The trumpet has strong harmonics spread all the way up; the piano is concentrated in the lowest few kHz. Music needs the whole hearing range, hence 44.1 kHz.

A **fricative** is a consonant made by forcing air through a narrow gap, producing turbulent hiss: /s/, /sh/, /f/, /h/. Their energy sits mostly between about 3 and 8 kHz, so 16 kHz sampling (Nyquist frequency 8 kHz) is needed to keep them.

**Slide 10 (Speech Signal Sampled at 44.1 kHz)** shows the waveform of the Hindi word **SAKSHAAT** (साक्षात्; the plot spans 800 ms and the bursts of energy are the syllables) and magnitude spectra of four of its sounds, all plotted from 0 to 22,050 Hz (= 44,100 / 2):

| Sound | What the spectrum shows |
|---|---|
| /s/ | a peak near 4 kHz, energy up to about 7 kHz, then flat noise floor |
| /sh/ | similar, peak a little lower (near 3.5 kHz) |
| /a/, /aa/ | energy concentrated below about 1 kHz, falling steadily; small bumps (formants) below 4 kHz |

The red line says: *after sampling we can only see the signal frequency from −fs/2 to fs/2, and the FT of a real signal is even.* The first half is the Nyquist frequency again. The second half means the spectrum for negative frequencies is a mirror image of the positive side, so plots show only 0 to fs/2. (Strictly, the **magnitude** is even; see §21.)

**Slide 11** compares the **same four sounds** at 44.1 kHz, **16 kHz** (x-axis 0–8000 Hz) and **8 kHz** (x-axis 0–4000 Hz):

- **Vowels /a/ and /aa/** look much the same at all three rates: their important structure lies below 4 kHz.
- **Fricatives /s/ and /sh/** change a lot. At 16 kHz the main peak (about 3.5–4 kHz) is still inside the plot. At 8 kHz the plot ends at 4 kHz, right where their main energy starts, so the spectrum just climbs towards the right edge: the defining part of the sound is outside the window.

This is exactly what the notebook's synthetic /s/ shows in §11.4, and it is why telephone calls make "s" and "f" hard to tell apart, and why ASR systems standardise on 16 kHz.

---

## 13. Quantisation and Bit Resolution 🟢

### 13.1 The idea

**Analogy.** A ruler marked only in whole centimetres. Every length must be written as the nearest mark; the leftover (up to half a centimetre) is lost. A ruler with millimetre marks loses less.

After sampling, each sample is still a real number with infinitely many digits. A computer stores a fixed number of **bits** per sample, so it must round each value to the nearest of a finite set of **quantisation levels**. That rounding is **quantisation** (slide 9).

### 13.2 Levels and step size

**Slide 9:** "No. of quantisation levels q = 2ⁿ, n = number of bits in the binary word (bit resolution)", and "n = 8 ⇒ q = 2⁸ = 256". (This note writes the number of bits as b; the slides use n, which is also used for the sample index, so b avoids a clash.)

```math
q = 2^{b}, \qquad \Delta = \frac{x_{\max} - x_{\min}}{q} = \frac{2 X_m}{2^{b}}
```

- q = number of levels;
- b = bits per sample (**bit depth** or **bit resolution**);
- the input range is from $`-X_m`$ to $`+X_m`$ (full scale), here $`X_m = 1`$;
- Δ (delta) = **step size**, the gap between neighbouring levels.

| b | q = 2^b | Δ on a range of −1 to 1 |
|---|---|---|
| 1 | 2 | 1 |
| 2 | 4 | 0.5 |
| 3 | 8 | 0.25 |
| 8 | 256 | 0.0078125 |
| 16 | 65,536 | 0.0000305 (3.05 × 10⁻⁵) |
| 24 | 16,777,216 | 1.19 × 10⁻⁷ |

### 13.3 Worked example: quantising one sample with 3 bits

Range −1 to 1, b = 3, so q = 8 levels and Δ = 2 / 8 = 0.25. The quantiser used here is **mid-rise**: the range is cut into 8 bins of width 0.25 and each value is replaced by the **centre** of its bin, so the levels are ±0.125, ±0.375, ±0.625, ±0.875.

1. Input x = 0.6.
2. Bin index = floor(0.6 / 0.25) = floor(2.4) = 2 (floor = round down).
3. Output = (2 + 0.5) × 0.25 = **0.625**.
4. Error = 0.625 − 0.6 = **0.025**. Every error is at most Δ/2 = 0.125 in size.
5. What gets stored is the bin number as a 3-bit binary word. The signed index runs from −4 to 3; adding 4 numbers the bins 0 to 7 from the bottom, so index 2 becomes 2 + 4 = 6 = **110** in binary.

![Quantising a sine with 1, 2 and 3 bits](images/08_quantisation_levels.png)

*Top: a sine (grey) and its quantised version (blue staircase); dotted lines are the allowed levels. Bottom: the error. More bits → more levels → a smaller, more noise-like error.*

### 13.4 What the slides show: SAKSHAAT at 8, 4 and 1 bit

**Slide 12 (Bit Resolution)** plots the SAKSHAAT waveform at 16 bits (top of each pair) and at **n = 8, 4 and 1** bits (bottom):

- **n = 8:** visually identical to 16 bits.
- **n = 4:** only 16 levels. Quiet parts are crushed onto a few levels, and around the silences there is a thick band of **steps** where small values flip between the two levels nearest zero.
- **n = 1:** only 2 levels (plotted as 0 and 1). Every sample is just "above or below the middle". Even the silent parts, where tiny background noise flips its sign, become full-size jumps, so the plot is a solid block: the word is unrecognisable.

**Slide 13 (Spectra with Bit Resolution)** shows the /s/ and /a/ spectra (0–8000 Hz) at 16 bits against 8, 4 and 1 bits. At 8 bits they match closely; at 4 bits the dips are filled in by a raised noise floor (the high-frequency end of /a/ rises from about −25 dB to about −5 dB); at 1 bit the floor rises further, so the /s/ hump near 4 kHz stands only about 10–15 dB above it and the /a/ envelope is barely visible. Quantisation error behaves like **added noise spread across all frequencies**, which raises the "floor" of the spectrum. §14 measures how much.

---

## 14. Quantisation Noise and the 6 dB-per-Bit Rule 🟡

The deck shows the damage done by too few bits; this section puts a number on it.

### 14.1 The model

**Signal-to-noise ratio (SNR)** compares the power of the wanted signal with the power of the error:

```math
\text{SNR}_{\text{dB}} = 10 \log_{10}\!\left(\frac{P_{\text{signal}}}{P_{\text{noise}}}\right)
```

The **power** of a signal is the average of its square. Assume:

1. The input is a **full-scale sine**, $`x(t) = X_m \sin(2\pi f t)`$, filling the range $`-X_m`$ to $`+X_m`$ exactly.
2. The quantisation error e is **uniformly spread** between $`-\Delta/2`$ and $`+\Delta/2`$ and unrelated to the signal. This holds well when there are many levels and the signal is busy.

### 14.2 The derivation, step by step

**Step 1: signal power.** The average of $`\sin^2`$ over a cycle is 1/2 (because $`\sin^2\theta = \tfrac{1}{2}(1 - \cos 2\theta)`$ and the cosine averages to zero). So

```math
P_{\text{signal}} = \frac{X_m^2}{2}
```

**Step 2: noise power.** For e uniform on $`[-\Delta/2, \Delta/2]`$, the probability density is $`1/\Delta`$ on that interval, so

```math
P_{\text{noise}} = \int_{-\Delta/2}^{\Delta/2} e^2 \,\frac{1}{\Delta}\, de = \frac{1}{\Delta}\left[\frac{e^3}{3}\right]_{-\Delta/2}^{\Delta/2} = \frac{1}{\Delta}\cdot\frac{2}{3}\cdot\frac{\Delta^3}{8} = \frac{\Delta^2}{12}
```

**Step 3: substitute the step size** $`\Delta = 2X_m / 2^{b}`$, so $`\Delta^2 = 4X_m^2 / 2^{2b}`$:

```math
P_{\text{noise}} = \frac{4 X_m^2}{12 \cdot 2^{2b}} = \frac{X_m^2}{3 \cdot 2^{2b}}
```

**Step 4: the ratio.** $`X_m`$ cancels:

```math
\frac{P_{\text{signal}}}{P_{\text{noise}}} = \frac{X_m^2 / 2}{X_m^2 / (3 \cdot 2^{2b})} = \frac{3}{2}\cdot 2^{2b}
```

**Step 5: convert to dB** using $`\log(ab) = \log a + \log b`$ and $`\log 2^{2b} = 2b \log 2`$:

```math
\text{SNR}_{\text{dB}} = 10\log_{10}\frac{3}{2} + 2b \cdot 10\log_{10} 2 = 1.7609 + b \cdot 6.0206 \approx 6.02\,b + 1.76 \ \text{dB}
```

because $`10\log_{10} 1.5 = 1.7609`$ and $`20\log_{10} 2 = 6.0206`$ (notebook Part D).

**Meaning:** **every extra bit adds about 6 dB of SNR**, because it halves Δ, which halves the error amplitude, and halving an amplitude is 6.02 dB (Worked example 3.2).

### 14.3 Checking the formula by measurement

The notebook quantises a full-scale sine (200,000 samples) at 1 to 16 bits and measures the SNR directly:

![Measured SNR against the formula](images/08_snr_vs_bits.png)

| b | measured SNR (dB) | 6.02 b + 1.76 (dB) | difference |
|---|---|---|---|
| 1 | 6.45 | 7.78 | −1.33 |
| 2 | 12.82 | 13.80 | −0.98 |
| 4 | 25.37 | 25.84 | −0.47 |
| 8 | 49.89 | 49.92 | −0.03 |
| 12 | 74.00 | 74.00 | +0.00 |
| 16 | 98.08 | 98.08 | +0.00 |

From about 6 bits upward the formula is within 0.22 dB; from 11 bits it matches to 0.02 dB. At 1–4 bits it is too optimistic, because assumption 2 fails: with so few levels the error is a smooth, repeating shape that follows the signal (look at the error panels in §13.3), not uniform noise. The notebook also checks assumption 2 at 8 bits: the measured error variance is 5.1162 × 10⁻⁶ against Δ²/12 = 5.0863 × 10⁻⁶, and the error never exceeds Δ/2 = 0.00391.

**Worked example 14.1.**

- 8 bits: 6.02 × 8 + 1.76 = 48.16 + 1.76 = **49.92 dB**.
- 16 bits: 6.02 × 16 + 1.76 = 96.32 + 1.76 = **98.08 dB** (CD audio).
- 24 bits: 6.02 × 24 + 1.76 = 144.48 + 1.76 = **146.24 dB** (studio recording).

**Caveat for speech.** Speech is not a full-scale sine: it is mostly much quieter than its loudest peaks. A signal 20 dB below full scale gets 20 dB less SNR from the same quantiser. This is why the telephone network uses **companding** (µ-law and A-law, in G.711, §22): a logarithmic curve gives small values finer steps than large ones, so quiet talkers do not lose as much SNR as they would with 8 uniform bits. 🔴

---

## 15. Bit Rates and File Sizes 🟡

**Intuition.** Every second, the ADC produces fs numbers, each b bits long, for each **channel** (1 for mono, 2 for stereo). Multiply.

```math
R = f_s \times b \times C \quad \text{bits per second}, \qquad \text{size} = \frac{R \times \text{duration}}{8} \ \text{bytes}
```

- R = **bit rate** in bits per second (bit/s);
- C = number of channels;
- 8 bits = 1 byte; 1 kbit/s = 1000 bit/s; 1 MB = 10⁶ bytes; 1 MiB = 2²⁰ = 1,048,576 bytes.

This is uncompressed **PCM** (pulse-code modulation: one quantised number per sample, stored as is), the format inside a WAV file.

**Worked example 15.1 (four standard formats, notebook Part E).**

| Use | fs | b | C | Bit rate | One minute |
|---|---|---|---|---|---|
| telephone (G.711) | 8000 | 8 | 1 | 8000 × 8 = **64,000 bit/s** = 64 kbit/s | 480,000 bytes |
| ASR / wideband speech | 16,000 | 16 | 1 | **256,000 bit/s** = 256 kbit/s | 1,920,000 bytes |
| audio CD | 44,100 | 16 | 2 | 44,100 × 16 × 2 = **1,411,200 bit/s** | 10,584,000 bytes (10.58 MB = 10.09 MiB) |
| studio | 48,000 | 24 | 2 | **2,304,000 bit/s** | 17,280,000 bytes |

**Worked example 15.2 (a WAV file).** 10 s at 16 kHz, 16-bit mono: 16,000 × 16 × 10 / 8 = **320,000 bytes** of samples. A standard WAV file adds a 44-byte header, so the notebook's file written with `scipy.io.wavfile` is exactly **320,044 bytes**.

**Worked example 15.3 (a training corpus).** LibriSpeech's three training sets hold 100 + 360 + 500 = 960 hours of 16 kHz speech. Uncompressed at 16 bits: 960 × 3600 × 16,000 × 2 = **110.592 GB**. The archives on openslr.org total 6.3 + 23 + 30 = 59.3 GB because they are stored as FLAC, a **lossless** compressed format (it shrinks the file without changing a single sample).

---

## 16. The Nature of the Speech Signal: Non-Stationary but Short-Time Stationary 🟡

The deck's title promises "the nature of the speech signal". Slides 14–22 show it in pictures; this section names the two properties behind all of them.

**Intuition.** Listen to a sentence: the sound changes all the time, from vowel to hiss to pause. But listen to any 20 ms of it and the sound is roughly steady, because the tongue, lips and vocal folds cannot move far in 20 ms.

**Definitions.**

- A signal is **stationary** if its statistical character (its average loudness, its spectrum) does not change over time. A steady hum is stationary.
- Speech is **non-stationary**: its loudness and spectrum change from one sound to the next, every few tens of milliseconds. A single spectrum of a whole sentence mixes everything together and is nearly useless.
- But speech is **short-time stationary** (also called **quasi-stationary**): over a short **frame** of about **10–30 ms**, the vocal tract is nearly frozen, so the frame can be treated as stationary.

**Consequence: short-time analysis.** Every speech-processing method cuts the signal into short, overlapping frames and analyses each frame separately:

- **frame length** typically 20–30 ms (25 ms is the most common choice);
- **frame shift** (hop) typically 10 ms, so neighbouring frames overlap.

**Worked example 16.1.** At fs = 16 kHz, 25 ms frames with a 10 ms hop:

- frame length = 0.025 × 16,000 = **400 samples**; hop = 0.010 × 16,000 = **160 samples**;
- number of frames in 1 s (16,000 samples) = 1 + floor((16,000 − 400) / 160) = 1 + floor(97.5) = **98 frames**.

Feature extraction ([Note 09](09-Speech-Feature-Extraction.md)) computes one feature vector per frame; the energy and ZCR of §19 are the simplest such features.

---

## 17. Broad Segmentation: Voiced, Unvoiced and Silence 🟢

**Slide 14** defines three kinds of region:

| Region | Slide definition | Plain meaning | Examples |
|---|---|---|---|
| **Voiced** | produced by voiced excitation (**vibration of the vocal folds**) | the vocal folds buzz, giving a repeating (periodic) waveform | vowels /a/, /i/; nasals /m/, /n/; voiced consonants like /z/, /v/ |
| **Unvoiced** | produced by unvoiced excitation (**burst, frication, aspiration**) | the vocal folds are apart; air noise makes the sound | /s/, /sh/, /f/, /h/; the burst of /p/, /t/, /k/ |
| **Silence** | **absence of any type of excitation** | no sound is being produced | pauses between words; the closure before a stop like /p/ |

The three unvoiced mechanisms:

- **Burst:** the sudden release of air pressure built up behind a closure, the "pop" of /p/, /t/, /k/.
- **Frication:** air forced through a narrow gap becomes turbulent and hisses: /s/, /sh/, /f/.
- **Aspiration:** a puff of breathy air after a stop release, as in the /h/-like puff of English "pin" (and in Hindi aspirated stops such as /pʰ/).

**Slide 15** shows a real waveform split by red dashed lines into **Silence** (0 to about 450 on the x-axis: almost flat), **Voiced** (about 450 to 1290: large, slow, clearly repeating swings) and **Unvoiced** (about 1290 to 2000: dense, fast, random-looking swings whose biggest peaks are about as tall as the voiced ones, but which die down towards the end, so their average energy is lower). (The x-axis has no unit label; see §21.) The three regions look different to the eye, and §19 turns that difference into two numbers.

**Slides 18–19 (voiced).** Slide 18 shows a smooth, periodic input entering the "speech production system" and a more complex but still periodic output. Below it, a textbook figure: the **glottal volume velocity** (air flow through the vocal folds, in cc/s) is a train of rounded pulses (one per opening of the vocal folds, about every 7 ms in the figure, read from its 0–30 ms axis), and the **mouth sound pressure** that results is a ringing waveform that repeats with the same period.

Slide 19 shows a voiced segment of 400 samples and its spectrum (0–8000 Hz, so the recording was at 16 kHz):

- The big peaks are at about samples 75, 178, 283 and 388: a period of (388 − 75) / 3 = **104.3 samples** = 104.3 / 16,000 s = **6.52 ms**, so the **fundamental frequency** (pitch) is about 16,000 / 104.3 = **153 Hz** (read from the plot).
- Between peaks, the waveform rings with smaller wiggles: these are the vocal-tract resonances (formants).
- The spectrum is strong (+20 to +30 dB) below 1 kHz and falls to about −30 dB above 4.5 kHz: voiced energy is concentrated at **low frequencies**.

**Slides 20–21 (unvoiced).** Slide 20: a noise-like input passes through the speech production system and comes out as noise with a different "colour". Slide 21: 25 ms of the sound /sh/. The waveform never repeats; its spectrum is low below 1.5 kHz and has its main hump between about 2.5 and 5 kHz (peak near 3.5 kHz): unvoiced energy is concentrated at **high frequencies**.

**Slide 22 (silence).** Left: the waveforms of **/apa/**, **/aTa/** (with the retroflex /ʈ/ of Hindi ट) and **/ata/** (dental /t/ of त). Each shows a short first vowel, then a flat stretch (about 2,200–2,400 samples in /apa/ and /aTa/, read from the axes), then the stop release and the second vowel. The flat stretch is the **stop closure**: the lips or tongue block the air completely, so there is no excitation. Silence is therefore not only "pauses between words"; it is part of the sound /p/ or /t/ itself, and its duration helps listeners identify the stop. Right: the sentence "Do not ask me to walk like that" before and after **removing silent regions**: the plotted signal shrinks from about 38,500 samples to about 28,200 samples (read from the axes), because the pauses between the words are cut out and the speech bursts are packed together. The short silences at the very start (about 3,700 samples) and end are kept in both plots. This is what a **voice activity detector** (VAD) does in practice (§22).

---

## 18. Speech as Signal and System: The Source–Filter Model 🟢

**Slide 16** shows two drawings of the vocal apparatus.

- **Left, anatomy:** nasal cavity; hard palate and **velum** (soft palate) with the uvula; **buccal (oral) cavity**; lips, teeth and tongue; epiglottis; ventricular folds; **vocal folds**; trachea (windpipe) and oesophagus (food pipe).
- **Right, an engineering model:** **muscle force** squeezes the **lungs** (an air supply), air rises through the **trachea**, passes the **vocal cords** (folds), enters the **pharyngeal cavity** (throat), and then either the **oral cavity** (shaped by the **tongue hump**) to the **mouth output**, or, when the **velum** is lowered, also the **nasal cavity** to the **nose output** (for /m/, /n/).

**Slide 17** turns this into a **signal-and-system** view:

- A **system** takes an input (**excitation**) and produces an output (**response**). The **speech production system** takes an excitation and produces speech.
- The block diagram: **Excitation (source)** on the left, **signal shaping (filter)** on the right.
  - Source for voiced sounds: an **impulse generator** followed by **pulse shaping** (to make glottal-like pulses), times an **amplification factor** (loudness).
  - Source for unvoiced sounds: a **noise generator**, times its own amplification factor.
  - A **voiced/unvoiced switch** picks one of the two.
  - Filter: the **vocal tract H(z)**, a **time-variant filter** (its resonances move as the tongue and lips move), followed by **lip emission**, which acts as a **high-pass filter** (it boosts high frequencies). H(z) is the filter's transfer function; the z just means it is written for sampled signals.

**Analogy.** A guitar string (source) gives a buzz with many harmonics; the guitar body (filter) makes some of them louder. Change the body's shape and the same string sounds different. In speech, the vocal folds are the string and the mouth is a body whose shape changes all the time.

This model was introduced in [Note 01 §6.2](01-Information-Layers-of-SNLP.md#62-acoustic-phonetics-the-sourcefilter-model-) (with formants of a uniform tube). Here is the same model built in code (notebook Part F): a 125 Hz pulse train (smoothed into glottal-like pulses) through three resonators at 700, 1220 and 2600 Hz, then a first difference for lip radiation.

![Source-filter synthesis of a vowel](images/08_source_filter.png)

*Top: the source repeats every 8 ms (125 Hz); the output repeats with the same period but rings in between, just like slides 18–19. Bottom: the spectrum is a comb of harmonics every 125 Hz (the source) whose heights follow an envelope with peaks at the formants (the filter).*

The notebook recovers the pitch from the waveform by **autocorrelation** (comparing the signal with shifted copies of itself; the best match is one period later): the peak is at lag **128 samples** → 128 / 16,000 = 8.00 ms → **125.0 Hz**, exactly the source's rate.

**Why it matters.** The model separates **who/how** (pitch, from the source) from **what** (the vowel, from the filter). Speech features such as MFCCs ([Note 09](09-Speech-Feature-Extraction.md)) try to keep the filter and discard the source; pitch trackers do the opposite; speech codecs in phones transmit the two separately.

---

## 19. Telling the Three Apart: Short-Time Energy and Zero-Crossing Rate 🟡

Slides 15–22 show that the three regions **look** different. Two classical per-frame measurements turn the look into numbers. Both are computed on short frames (§16).

### 19.1 Short-time energy (STE)

**Intuition.** How loud is this frame? Square every sample (so negative and positive both count) and add.

```math
E_m = \sum_{n=0}^{N-1} x_m[n]^2
```

- m = frame number; $`x_m[n]`$ = the n-th sample of frame m; N = samples per frame (400 for 25 ms at 16 kHz).

**Worked example 19.1.** A 6-sample frame 0.1, −0.2, 0.3, 0, −0.1, 0.2:

E = 0.01 + 0.04 + 0.09 + 0 + 0.01 + 0.04 = **0.19**.

### 19.2 Zero-crossing rate (ZCR)

**Intuition.** How "busy" (high-pitched) is this frame? Count how often the waveform crosses the zero line. A slow wave crosses rarely; hiss crosses constantly.

```math
Z_m = \frac{1}{N-1} \sum_{n=1}^{N-1} \mathbb{1}\big[\text{sgn}(x_m[n]) \ne \text{sgn}(x_m[n-1])\big]
```

- sgn(x) = +1 if x ≥ 0, −1 if x < 0 (the **sign**);
- $`\mathbb{1}[\cdot]`$ = 1 if the condition inside is true, 0 otherwise;
- so $`Z_m`$ is the fraction of neighbouring pairs whose signs differ: crossings **per sample**. Multiply by fs for crossings **per second**.

**Worked example 19.2.** Frame 3, −1, 2, −2, 1, 1, −3, 2. Signs: + − + − + + − +. The 7 neighbouring pairs: (+,−) yes, (−,+) yes, (+,−) yes, (−,+) yes, (+,+) no, (+,−) yes, (−,+) yes → **6 crossings**, ZCR = 6 / 7 = **0.857** per sample.

**Worked example 19.3 (a pure tone).** A sine crosses zero twice per cycle, so f cycles per second give 2f crossings per second, or 2f / fs per sample. A 125 Hz tone at 16 kHz: 2 × 125 / 16,000 = **0.0156** per sample (250 per second); a 3000 Hz tone: 2 × 3000 / 16,000 = **0.375** per sample. The notebook measures 0.0156 and 0.3750 (Part G). So ZCR is a rough "dominant frequency" meter: low for voiced sounds (energy below 1 kHz), high for fricatives (energy above 3 kHz).

### 19.3 Running both on a synthetic utterance

The notebook builds 1.2 s at 16 kHz: 0.3 s silence (very faint noise), 0.4 s voiced (the vowel of §18), 0.3 s unvoiced (an /s/-like hiss above 3.5 kHz), 0.2 s silence. Frames: 25 ms, hop 10 ms, 118 frames in total.

![Short-time energy and ZCR across silence, voiced and unvoiced regions](images/08_energy_zcr.png)

Averages over the frames that lie entirely inside one region (notebook Part G):

| Region | frames | mean energy | mean ZCR (per sample) | crossings per second |
|---|---|---|---|---|
| silence | 46 | 0.00158 | 0.4975 | 7961 |
| voiced | 38 | 17.18 | 0.0939 | 1503 |
| unvoiced | 28 | 3.08 | 0.6812 | 10,899 |

Reading the table:

- **Voiced:** highest energy, lowest ZCR.
- **Unvoiced:** medium energy, highest ZCR.
- **Silence:** energy about 2,000 times lower than unvoiced and about 11,000 times lower than voiced (3.08 / 0.00158 = 1949; 17.18 / 0.00158 = 10,873). Its ZCR is high (faint random noise crosses zero about half the time), so **ZCR alone cannot separate silence from unvoiced speech**; energy must be checked first.

**A two-threshold rule.** "If E < 0.1 → silence; else if ZCR < 0.3 → voiced; else unvoiced." It labels all **112** frames that lie inside one region correctly (**100.0 %**); the 6 frames that straddle a boundary are left out. On real recordings the thresholds must be tuned to the noise level, the classes overlap more (voiced fricatives like /z/ have both voicing and hiss), and practical systems add more features; the classic two-feature start is due to Rabiner and Sambur (1975) for endpoint detection. 🔴

| Region | Energy | ZCR | Periodic? | Energy concentrated |
|---|---|---|---|---|
| Voiced | high | low | yes (pitch period 2.5–10 ms) | below about 1 kHz (formants up to about 4 kHz) |
| Unvoiced | low to medium | high | no | above about 2.5 kHz |
| Silence | very low | varies (noise) | no | nowhere (noise floor) |

---

## 20. The Slide-23 Questions, Solved 🟢

**Slide 23:** *A signal has a maximum frequency component of 2 Hz and is sampled at 10 Hz.*

**(a) If a linear 16-bit quantiser is used, what is the bit rate?**

R = fs × b = 10 samples/s × 16 bits/sample = **160 bit/s**. (A *linear* quantiser means equally spaced levels, as in §13; one channel is assumed.)

**(b) Can the original signal be recovered?**

Nyquist rate = 2 × f_max = 2 × 2 = 4 Hz. Since fs = 10 Hz > 4 Hz, **yes**: the samples determine the signal exactly (up to quantisation error, which at 16 bits gives an SNR near 98 dB for a full-scale sine). Figure §11.1 (top) shows 5 samples per cycle tracing the wave.

**(c) If instead fs = 3 Hz, can it still be recovered? What is the bit rate?**

fs = 3 Hz < 4 Hz, so **no**: the 2 Hz component aliases. Its alias: 2 mod 3 = 2 > 1.5 (the Nyquist frequency), so it appears at 3 − 2 = **1 Hz**. The samples of cos(2π·2t) at t = 0, 1/3, 2/3, … are 1, −0.5, −0.5, 1, … , identical to those of cos(2π·1t) (§11.1, bottom; the notebook finds a largest difference of 4.1 × 10⁻¹⁵). Bit rate = 3 × 16 = **48 bit/s**. The saving of 112 bit/s buys a signal that is simply wrong.

---

## 21. 🔧 Slide Corrections

Checked against the slide images.

1. **Slide 10, red line: "FT of Real Signal is even."** Only the **magnitude** is even. For a real signal the Fourier transform is **conjugate-symmetric**, $`X(-f) = X^{*}(f)`$: the magnitude is even, $`\lvert X(-f)\rvert = \lvert X(f)\rvert`$, and the phase is odd. The FT itself is even (and then also real) only if the signal is both real and even in time. The conclusion the slide draws, that plotting 0 to fs/2 is enough, is correct.
2. **Slide 11, title "Speech Signal Sampled at 44.1 kHz".** The slide compares 44.1 kHz, **16 kHz and 8 kHz** (its own captions say so). A fitting title is "The same sounds at different sampling rates".
3. **Slide 8: "44 kHz for music".** The standard rates are **44.1 kHz** (audio CD) and 48 kHz (video and professional audio). The reason is the Nyquist theorem: hearing extends to about 20 kHz, so fs must exceed 40 kHz.
4. **Slide 22, right-hand plots: axes mislabelled.** Both are time waveforms of the sentence "Do not ask me to walk like that", but the x-axis says "Frequency(Hz)" and the y-axis "Spectral amplitude (dB)". The x-axis is the **sample index (time)** and the y-axis is **amplitude**: the curves swing symmetrically above and below zero, word by word, exactly like the time waveforms on the left of the same slide, and the bottom plot is the top one with the pauses cut out.
5. **Slide 15: the x-axis (0 to 2000) has no unit**, so the durations of the silence, voiced and unvoiced regions cannot be read. It is most likely the sample index.
6. **Slide 7: carrier labelled δ(t).** A single δ(t) is one spike at t = 0. The carrier drawn is an **impulse train**, $`\sum_n \delta(t - nT_s)`$ (often written $`\delta_{T}(t)`$), as in §9.1.
7. **Slide 9: "q = 2ⁿ, n no. of bits" (notation note, not an error).** The formula is correct, but n is also the usual name of the sample index (x[n]). Writing b for the bit count, as this note does, avoids confusing "n bits" with "sample n".
8. **Typos:** "Hard palade" and "Soft palade" → **palate** (slide 16).

---

## 22. Real-World Case Studies 🟢

### 22.1 The telephone network: 8 kHz, 8 bits, 64 kbit/s

ITU-T Recommendation **G.711**, "Pulse code modulation (PCM) of voice frequencies", is the digital telephone standard. It passes the band **300–3400 Hz**, samples at **8000 Hz** and stores **8 bits** per sample, giving **64 kbit/s** (8000 × 8). The 8 bits use **µ-law** (primarily North America and Japan) or **A-law** (most other countries) companding, so quiet speech gets finer steps (§14). Consequences for this lecture:

- Nyquist: 3400 Hz < 4000 Hz = fs/2 ✓.
- Fricatives: much of the energy of /s/ lies at and above 4 kHz (slides 10–11, §12), so on a phone line /s/ and /f/ lose the part of the spectrum that tells them apart.
- The voice agent of slide 2 receives exactly this audio: its STT model must work on 8 kHz input.

### 22.2 HD voice: G.722 at 16 kHz

ITU-T **G.722**, "7 kHz audio-coding within 64 kbit/s", samples at **16 kHz** and passes **50–7000 Hz** in the same 64 kbit/s as G.711, thanks to compression. It is the codec behind "HD voice" on VoIP and many mobile networks. Doubling the sampling rate brings the fricatives back (§12): it is the 16 kHz row of slide 11 put into practice.

### 22.3 Audio CD: 44.1 kHz, 16 bits, stereo

The **Compact Disc Digital Audio** (Red Book) standard uses PCM at **44,100 Hz** and **16 bits**, stereo, originally up to 74 minutes per disc. That is the music row of slide 8: fs/2 = 22,050 Hz covers human hearing (20 kHz) with room for the anti-alias filter to roll off; 16 bits give 6.02 × 16 + 1.76 = 98.08 dB of SNR for a full-scale sine; the bit rate is 1,411,200 bit/s (§15).

### 22.4 Modern ASR: Whisper resamples everything to 16 kHz

OpenAI's open-source Whisper speech recogniser fixes, in its source file `whisper/audio.py`, `SAMPLE_RATE = 16000`, `N_FFT = 400`, `HOP_LENGTH = 160` and `CHUNK_LENGTH = 30`. In this note's language: all input is **resampled to 16 kHz** (with an anti-alias filter, §11.4); frames are **400 samples = 25 ms** with a **160-sample = 10 ms hop** (§16); and audio is processed in 30 s chunks = 30 × 16,000 = **480,000 samples**. The 16 kHz choice is the fricative argument of slides 8 and 11, and training corpora such as **LibriSpeech** (about 1000 hours of 16 kHz read English speech) use the same rate (§15).

### 22.5 Voice activity detection: the WebRTC VAD

The voice activity detector of the WebRTC project (the real-time audio/video stack used for calls in web browsers; Python wrapper `py-webrtcvad`) accepts **16-bit mono PCM** at **8000, 16000, 32000 or 48000 Hz**, and judges frames of **10, 20 or 30 ms**, one decision per frame. That is the short-time, frame-by-frame idea of §16–§19 turned into a product: drop the silent frames (slide 22) before sending audio over the network or to an ASR engine, saving bandwidth and compute.

---

## 23. ⚠️ Common Confusions

| Confusion | Reality |
|---|---|
| "Nyquist rate and Nyquist frequency are the same." | Nyquist **rate** = 2 f_max, the minimum sampling rate a **signal** needs. Nyquist **frequency** = fs/2, the highest frequency a **sampler** can represent. |
| "Frequencies above fs/2 are just lost." | Worse: without an anti-alias filter they **fold back** as false lower frequencies (aliasing) and corrupt the band you keep. |
| "Aliasing can be removed after sampling." | No. An alias is indistinguishable from a genuine tone at that frequency. It must be prevented by filtering **before** sampling or resampling. |
| "Sampling at exactly 2 f_max is enough." | The theorem needs fs **>** 2 f_max; at exactly 2 f_max a sine can be sampled at its zeros. Real systems leave margin (44.1 kHz for 20 kHz). |
| "Higher sampling rate gives a more accurate value for each sample." | Sampling rate decides **which frequencies** are captured. **Bit depth** decides how accurately each value is stored. They are independent knobs. |
| "Doubling the bits doubles the SNR." | Each extra **bit** adds about 6 dB. Going from 8 to 16 bits adds 48 dB (an amplitude ratio of 256), not a factor of 2. |
| "6.02 b + 1.76 dB is the SNR of any recording at b bits." | Only for a **full-scale sine** with many levels. Quieter signals get less; at 1–4 bits the formula overestimates (§14.3). |
| "Silence has zero ZCR." | Real silence contains faint noise whose ZCR can be high. Silence is recognised by its **very low energy**. |
| "Unvoiced means silent." | Unvoiced means the **vocal folds are not vibrating**; /s/ is unvoiced but clearly audible. Silence means no excitation at all. |
| "Voiced/unvoiced is the same as vowel/consonant." | Many consonants are voiced (/m/, /n/, /z/, /b/). Vowels are (normally) voiced, but voicing is about the vocal folds, not the vowel/consonant split. |
| "A spectrum of a whole sentence describes the speech." | Speech is non-stationary; a whole-sentence spectrum blurs every sound together. Analyse short frames (10–30 ms). |
| "8 kHz is enough for speech." | It is enough for **intelligible vowels** (telephone), but fricatives lose the part of their spectrum from about 4 kHz upwards; ASR and HD voice use 16 kHz. |

---

## 24. 📝 Exam / Interview Questions

<details>
<summary><b>Q1.</b> Name the four stages of speech acquisition and playback listed on slide 3.</summary>

(1) Acoustic → analog electrical, by a transducer (microphone). (2) Electrical → acoustic, by a transducer (speaker). (3) Analog → discrete-time, by sampling (set by the sampling frequency). (4) Discrete-time → digital, by quantisation (set by the bit resolution).

</details>

<details>
<summary><b>Q2.</b> State the Nyquist sampling theorem and define the Nyquist rate and the Nyquist frequency.</summary>

A signal band-limited to f_max (no components above f_max) can be reconstructed exactly from samples taken at fs > 2 f_max. Nyquist rate = 2 f_max (property of the signal). Nyquist frequency = fs/2 (property of the sampler, the highest representable frequency).

</details>

<details>
<summary><b>Q3.</b> What is aliasing, and how is it prevented?</summary>

When a component above fs/2 is sampled, its samples are identical to those of a lower frequency (its alias, found by folding about multiples of fs/2), so it appears as a false low-frequency component that cannot be removed later. It is prevented with an analog low-pass (anti-aliasing) filter before the ADC, or a digital low-pass filter before down-sampling.

</details>

<details>
<summary><b>Q4.</b> Why is 16 kHz preferred to 8 kHz for speech recognition?</summary>

8 kHz keeps only 0–4 kHz. Vowels survive (their key structure is below 4 kHz), but fricatives like /s/ and /sh/ have their main peak at about 3.5–4 kHz and energy up to about 7 kHz (slides 10–11), so at 8 kHz everything from the peak upwards is lost and they become hard to distinguish. 16 kHz keeps 0–8 kHz, which contains almost all speech information, at modest cost (256 kbit/s at 16 bits).

</details>

<details>
<summary><b>Q5.</b> Derive the SNR of a b-bit uniform quantiser for a full-scale sine.</summary>

Signal power X_m²/2. Step Δ = 2X_m/2^b. Error uniform on [−Δ/2, Δ/2] → noise power Δ²/12 = X_m²/(3·2^{2b}). Ratio = (3/2)·2^{2b}. In dB: 10 log₁₀ 1.5 + 20 b log₁₀ 2 = 1.76 + 6.02 b dB (§14.2).

</details>

<details>
<summary><b>Q6.</b> Define voiced, unvoiced and silence regions and give one acoustic property that distinguishes each.</summary>

Voiced: excited by vocal-fold vibration; periodic, high energy, low ZCR, energy at low frequencies. Unvoiced: excited by burst, frication or aspiration noise; aperiodic, lower energy, high ZCR, energy at high frequencies. Silence: no excitation; very low energy.

</details>

<details>
<summary><b>Q7.</b> Explain the source–filter model of slide 17.</summary>

Speech = excitation passed through a filter. The source is either a pulse train (impulse generator + pulse shaping, for voiced sounds) or a noise generator (unvoiced), chosen by a voiced/unvoiced switch and scaled by a gain. The filter is the vocal tract H(z), time-varying because the articulators move, followed by lip radiation, which acts as a high-pass filter. Pitch comes from the source; vowel identity from the filter.

</details>

<details>
<summary><b>Q8.</b> Why is speech analysed in 20–30 ms frames?</summary>

Speech is non-stationary (its spectrum changes from sound to sound) but short-time stationary: the articulators barely move in 10–30 ms, so a frame of that length has a well-defined spectrum. It is also long enough to contain at least two pitch periods (a 100 Hz voice has a 10 ms period). A 10 ms hop tracks changes smoothly.

</details>

<details>
<summary><b>Q9.</b> What do slides 12–13 show about bit resolution?</summary>

At 8 bits the SAKSHAAT waveform and the /s/, /a/ spectra look like the 16-bit versions. At 4 bits quiet parts are crushed onto a few levels and the spectral noise floor rises, filling in the dips. At 1 bit (2 levels) only the sign survives: the waveform becomes a solid block, even silence becomes full-scale noise, and the spectra are nearly flat. Quantisation error acts as added broadband noise, about 6 dB more per bit removed.

</details>

<details>
<summary><b>Q10.</b> Explain sampling as multiplication by an impulse train, and the sample-and-hold circuit.</summary>

x*(t) = x(t) · Σ δ(t − nTs) keeps only the values x(nTs), as weighted spikes (slide 7, left). In the frequency domain this copies the spectrum every fs, which is why components above fs/2 overlap the copies (aliasing). In hardware, a switch driven by a control signal briefly connects the input to a capacitor (sample), then opens so the capacitor holds the voltage steady for the converter (hold).

</details>

---

## 25. 📝 Practice Problems

<details>
<summary><b>P1 🟢 (MCQ).</b> A signal has components up to 5 kHz. Which is the lowest of these sampling rates that avoids aliasing? (a) 5 kHz (b) 8 kHz (c) 10 kHz (d) 11.025 kHz</summary>

The Nyquist rate is 2 × 5 = 10 kHz and the theorem needs fs **> 10 kHz**. (a) and (b) are below it; (c) is exactly 10 kHz, which is not strictly greater. Answer: **(d) 11.025 kHz**.

</details>

<details>
<summary><b>P2 🟢 (numerical).</b> At fs = 22,050 Hz, what is the sampling period, and what is the highest frequency that can be represented?</summary>

Ts = 1 / 22,050 = 4.535 × 10⁻⁵ s = **45.35 µs**. Nyquist frequency = 22,050 / 2 = **11,025 Hz**.

</details>

<details>
<summary><b>P3 🟢 (numerical).</b> How many quantisation levels do 4-bit, 12-bit and 24-bit quantisers have?</summary>

q = 2^b: 2⁴ = **16**, 2¹² = **4096**, 2²⁴ = **16,777,216**.

</details>

<details>
<summary><b>P4 🟢 (numerical).</b> Compute the uncompressed bit rate and the size of a 3-minute mono recording at 16 kHz, 16 bits.</summary>

R = 16,000 × 16 × 1 = **256,000 bit/s**. Size = 256,000 × 180 / 8 = **5,760,000 bytes** (5.76 MB). As a WAV file: 5,760,044 bytes.

</details>

<details>
<summary><b>P5 🟡 (numerical).</b> A 6 kHz tone is sampled at 8 kHz without a filter. At what frequency does it appear? What about a 9 kHz tone?</summary>

Nyquist frequency 4 kHz. 6000 mod 8000 = 6000 > 4000 → alias = 8000 − 6000 = **2000 Hz**. 9000 mod 8000 = 1000 ≤ 4000 → alias = **1000 Hz**.

</details>

<details>
<summary><b>P6 🟡 (numerical).</b> At fs = 10 kHz, list all tone frequencies below 30 kHz that would appear at 2 kHz.</summary>

They are k·fs ± 2 kHz: **2, 8, 12, 18, 22, 28 kHz**. Check 18 kHz: 18,000 mod 10,000 = 8000 > 5000 → 10,000 − 8000 = 2000 ✓.

</details>

<details>
<summary><b>P7 🟢 (short).</b> Explain why slide 11's /s/ spectrum at 8 kHz rises towards the right-hand edge, while /a/ looks similar at all three rates.</summary>

At 8 kHz the spectrum can only show 0–4 kHz. /s/ has its main energy from about 4 kHz upwards (slide 10: peak near 4 kHz, energy to about 7 kHz), so the plot ends just as the sound's energy begins: it only shows the rising lower edge. /a/ has its harmonics and formants below 4 kHz, which all three rates capture.

</details>

<details>
<summary><b>P8 🟡 (numerical).</b> Using 6.02 b + 1.76, how many bits are needed for an SNR of at least 80 dB on a full-scale sine?</summary>

6.02 b + 1.76 ≥ 80 → b ≥ (80 − 1.76) / 6.02 = 78.24 / 6.02 = 12.997. So **b = 13** (13 bits give 6.02 × 13 + 1.76 = 80.02 dB; 12 bits give 74.00 dB). The notebook measures 80.04 dB at 13 bits.

</details>

<details>
<summary><b>P9 🟡 (numerical).</b> A 16-bit full-scale sine gives 98.08 dB. A speech signal whose power is 30 dB below that of a full-scale sine is quantised with the same 16 bits. What SNR does it get? How many bits would restore 98 dB?</summary>

The noise power Δ²/12 is fixed by the quantiser, so lowering the signal power by 30 dB lowers the SNR by 30 dB: 98.08 − 30 = **68.08 dB**. To gain back 30 dB you need 30 / 6.02 = 4.98 → **5 more bits (21 bits)**. This is why quiet recordings waste bits and why companding exists.

</details>

<details>
<summary><b>P10 🟢 (numerical).</b> With a 3-bit mid-rise quantiser on −1 to 1 (levels ±0.125, ±0.375, ±0.625, ±0.875), quantise x = −0.3 and x = 0.95. Give the errors.</summary>

Δ = 0.25. For −0.3: floor(−0.3 / 0.25) = floor(−1.2) = −2 → (−2 + 0.5) × 0.25 = **−0.375**, error −0.075. For 0.95: floor(3.8) = 3 → (3.5) × 0.25 = **0.875**, error −0.075. Both are within Δ/2 = 0.125.

</details>

<details>
<summary><b>P11 🟢 (numerical).</b> Short-time energy and ZCR of the frame 0.5, 0.4, −0.1, −0.3, 0.2, 0.1.</summary>

E = 0.25 + 0.16 + 0.01 + 0.09 + 0.04 + 0.01 = **0.56**. Signs + + − − + +: pairs (+,+) no, (+,−) yes, (−,−) no, (−,+) yes, (+,+) no → 2 crossings in 5 pairs, ZCR = **0.4** per sample.

</details>

<details>
<summary><b>P12 🟡 (numerical).</b> A frame at 16 kHz has ZCR 0.05 per sample. If it were a pure tone, what would its frequency be? Is the frame more likely voiced or unvoiced?</summary>

ZCR = 2f / fs → f = ZCR × fs / 2 = 0.05 × 16,000 / 2 = **400 Hz**. A low dominant frequency → most likely **voiced**.

</details>

<details>
<summary><b>P13 🟢 (numerical).</b> How many 25 ms frames with a 10 ms hop does a 3 s recording at 16 kHz contain?</summary>

Samples = 48,000; frame = 400; hop = 160. Frames = 1 + floor((48,000 − 400) / 160) = 1 + floor(297.5) = **298**.

</details>

<details>
<summary><b>P14 🟡 (numerical).</b> On slide 19, peaks repeat every 104.3 samples at 16 kHz. What is F0? What would the period in samples be at 8 kHz?</summary>

Period = 104.3 / 16,000 = 6.52 ms → F0 = 1 / 0.00652 = **153 Hz**. The period in time does not change; at 8 kHz it spans 0.00652 × 8000 = **52.2 samples**.

</details>

<details>
<summary><b>P15 🟢 (MCQ).</b> Which is an unvoiced excitation according to slide 14? (a) vocal-fold vibration (b) frication (c) nasal resonance (d) silence</summary>

**(b) frication.** The unvoiced excitations are burst, frication and aspiration. (a) is voiced; (c) is a filter effect, not an excitation; (d) is the absence of excitation.

</details>

<details>
<summary><b>P16 🟡 (short).</b> In /apa/ (slide 22), why is there silence in the middle of a word?</summary>

/p/ is a stop: the lips close completely and air pressure builds up behind them. During the closure no air escapes and the vocal folds usually stop vibrating, so there is no excitation: silence. The closure ends with a burst (unvoiced) and the second /a/ (voiced). So a single word contains all three regions.

</details>

<details>
<summary><b>P17 🟡 (short).</b> A student down-samples a 16 kHz recording to 8 kHz by keeping every second sample. What goes wrong and how should it be done?</summary>

Content between 4 and 8 kHz is not removed but folds into 0–4 kHz (aliasing): /s/ hiss turns into false lower-frequency noise. The notebook's /s/ keeps 98.83 % of its power after naive dropping, all of it in the wrong place. The correct way is to low-pass filter below 4 kHz first, then drop samples (`scipy.signal.decimate` or `resample_poly`), which leaves 8.18 % of the power, honestly confined to 0–4 kHz.

</details>

<details>
<summary><b>P18 🟢 (numerical).</b> What is the bit rate of 48 kHz, 24-bit stereo? How long a recording fits in 1 GB (10⁹ bytes)?</summary>

R = 48,000 × 24 × 2 = **2,304,000 bit/s** = 288,000 bytes/s. 10⁹ / 288,000 = **3472.2 s ≈ 57.9 minutes**.

</details>

<details>
<summary><b>P19 🟡 (numerical).</b> Show that cos(2π·7000·n/10000) and cos(2π·3000·n/10000) are equal for every integer n.</summary>

7000/10000 = 0.7 and 0.7n = n − 0.3n. Since cos is 2π-periodic, cos(2π(n − 0.3n)) = cos(−2π·0.3n), and since cos is even, this is cos(2π·0.3n) = cos(2π·3000·n/10000). ∎ The notebook confirms a largest difference of 1.2 × 10⁻¹¹ over 10,000 samples.

</details>

<details>
<summary><b>P20 🟢 (short).</b> Compare a moving-coil microphone and a moving-coil speaker.</summary>

Both have a diaphragm attached to a coil in a magnet's field. In the microphone, sound moves the diaphragm and coil, and motion in the field induces a voltage (acoustic → electrical). In the speaker, a current in the coil feels a force in the field, which moves the cone and pushes air (electrical → acoustic). They are the same transducer run in opposite directions.

</details>

<details>
<summary><b>P21 🔴 (long).</b> Explain, using the impulse-train view of sampling, why sampling creates copies of the spectrum and why that leads to the Nyquist condition.</summary>

An impulse train with spacing Ts is periodic, so it is a sum of complex sinusoids at frequencies 0, ±fs, ±2fs, … (its Fourier series), all with the same weight 1/Ts. Multiplying x(t) by e^{j2πkfs t} shifts its spectrum by k·fs. So x*(t) has spectrum (1/Ts) Σₖ X(f − k fs): copies of X(f) centred at every multiple of fs. If X(f) is zero outside (−f_max, f_max), the copies do not overlap when fs − f_max > f_max, i.e. fs > 2 f_max. Then an ideal low-pass filter with cut-off fs/2 keeps only the original copy and recovers x(t) exactly. If fs < 2 f_max, the copies overlap and the overlapping parts add up: frequencies near fs − f land on f. That overlap is aliasing.

</details>

<details>
<summary><b>P22 🔴 (long).</b> Why does the 6.02 b + 1.76 formula overestimate the SNR at 1–2 bits? Use the notebook's numbers.</summary>

The derivation assumes the error is uniform on ±Δ/2 and independent of the signal. With 2 levels (1 bit), the error on a sine is a smooth, signal-shaped curve (§13.3 figure), not random. For a full-scale sine with levels ±0.5, the error x − 0.5 sign(x) has mean square 0.5 − 2·0.5·(2/π) + 0.25 = 0.75 − 2/π = 0.1134, against Δ²/12 = 1/12 = 0.0833. Its power is larger than the model's, so the SNR is lower: 10 log₁₀(0.5 / 0.1134) = 6.44 dB (the notebook's sine of amplitude 0.999 measures 6.45 dB) vs 7.78 dB predicted. As b grows, the error becomes noise-like and the formula becomes exact (within 0.02 dB from 11 bits up).

</details>

<details>
<summary><b>P23 🟡 (long).</b> Design a simple voiced/unvoiced/silence classifier and say what can go wrong on real speech.</summary>

Frame the signal (25 ms, 10 ms hop). For each frame compute energy E and ZCR Z. Rule: if E is below a threshold set from the first few frames (assumed background) → silence; else if Z is low (below about 0.3 per sample at 16 kHz) → voiced; else → unvoiced. On the notebook's synthetic signal this labels all 112 interior frames correctly. On real speech: background noise raises silence energy (thresholds must adapt); voiced fricatives (/z/, /v/) are both periodic and noisy; low-energy voiced sounds at word ends may fall below the energy threshold; frames straddling boundaries are mixed. Practical VADs add more features (spectral shape, periodicity, pitch) or use trained classifiers, and smooth decisions over time.

</details>

---

## 26. 🧾 Cheat Sheet

| Quantity | Formula | Speech example |
|---|---|---|
| period, frequency | T = 1/f | 125 Hz → 8 ms |
| wavelength | λ = c/f, c = 343 m/s | 1 kHz → 0.343 m |
| sampling period | Ts = 1/fs | 16 kHz → 62.5 µs |
| Nyquist condition | fs > 2 f_max | 8 kHz phone ≥ 2 × 3400 Hz |
| Nyquist frequency | fs/2 | 16 kHz → 8 kHz |
| alias of f | r = f mod fs; alias = r if r ≤ fs/2 else fs − r | 7 kHz at 10 kHz → 3 kHz |
| quantisation levels | q = 2^b | 8 bits → 256 |
| step size | Δ = 2X_m / 2^b | 16 bits on ±1 → 3.05 × 10⁻⁵ |
| quantisation noise power | Δ²/12 | |
| SNR (full-scale sine) | 6.02 b + 1.76 dB | 16 bits → 98.08 dB |
| bit rate | R = fs · b · C | 16 kHz, 16 bit, mono → 256 kbit/s |
| file size | R · seconds / 8 bytes (+44 for WAV) | 10 s → 320,044 bytes |
| frame / hop | 25 ms / 10 ms | 400 / 160 samples at 16 kHz |
| short-time energy | E = Σ x[n]² | voiced ≫ unvoiced ≫ silence |
| zero-crossing rate | fraction of sign changes; tone: 2f/fs | voiced low, unvoiced high |

**Standard rates:** 8 kHz/8-bit (telephone, G.711) · 16 kHz/16-bit (ASR, HD voice) · 44.1 kHz/16-bit stereo (CD) · 48 kHz/24-bit (studio).

**Three regions:** voiced = vocal folds vibrate, periodic, high E, low ZCR · unvoiced = burst/frication/aspiration, noisy, high ZCR · silence = no excitation, very low E.

```python
import numpy as np
from scipy.signal import resample_poly

def alias_freq(f, fs):
    r = f % fs
    return min(r, fs - r)

def quantise(x, bits):                        # mid-rise, range [-1, 1)
    L = 2 ** bits; step = 2 / L
    return (np.clip(np.floor(x / step), -L // 2, L // 2 - 1) + 0.5) * step

def frames(x, flen=400, hop=160):             # 25 ms / 10 ms at 16 kHz
    n = 1 + (len(x) - flen) // hop
    return x[np.arange(flen)[None, :] + hop * np.arange(n)[:, None]]

def ste(x):  return np.sum(frames(x) ** 2, axis=1)
def zcr(x):
    s = np.sign(frames(x)); s[s == 0] = 1
    return np.mean(s[:, 1:] != s[:, :-1], axis=1)

x16 = np.random.default_rng(0).standard_normal(16000)   # 1 s at 16 kHz
x8 = resample_poly(x16, up=1, down=2)                     # 16 -> 8 kHz WITH anti-alias filter
print(alias_freq(7000, 10000), len(frames(x16)), len(x8))  # 3000 98 8000
```

---

## 27. 📚 Go Deeper: Curated Links

| What | Why | Link |
|---|---|---|
| Textbook chapter | Jurafsky & Martin, *Speech and Language Processing* (3rd ed. draft), Ch. 15 "Phonetics and Speech Feature Extraction": §15.4 covers sampling, the Nyquist frequency, quantisation, 8 vs 16 kHz and µ-law | [SLP3 Ch. 15 (PDF)](https://web.stanford.edu/~jurafsky/slp3/15.pdf) |
| Video | Xiph.Org, "Digital Show & Tell": sampling, quantisation, dither and band-limiting demonstrated on real analog lab equipment; the best visual explanation of why sampled audio is not a staircase | [xiph.org/video/vid2.shtml](https://xiph.org/video/vid2.shtml) |
| Reference | Nyquist–Shannon sampling theorem, with the spectrum-copies proof | [Wikipedia](https://en.wikipedia.org/wiki/Nyquist%E2%80%93Shannon_sampling_theorem) |
| Reference | Aliasing, including the wagon-wheel effect and folding | [Wikipedia](https://en.wikipedia.org/wiki/Aliasing) |
| Reference | Quantisation, with the 6.02 b + 1.76 dB derivation | [Wikipedia](https://en.wikipedia.org/wiki/Quantization_(signal_processing)) |
| Standard | ITU-T G.711: PCM of voice frequencies (8 kHz, 8-bit, µ-law/A-law) | [itu.int](https://www.itu.int/rec/T-REC-G.711) |
| Standard | ITU-T G.722: 7 kHz audio coding within 64 kbit/s (16 kHz wideband) | [itu.int](https://www.itu.int/rec/T-REC-G.722) |
| Code | Whisper's audio front end: 16 kHz, 400-sample frames, 160-sample hop | [openai/whisper `audio.py`](https://github.com/openai/whisper/blob/main/whisper/audio.py) |
| Code | WebRTC voice activity detector for Python | [py-webrtcvad](https://github.com/wiseman/py-webrtcvad) |
| Dataset | LibriSpeech: about 1000 h of 16 kHz read English speech | [openslr.org/12](https://www.openslr.org/12) |
| Books | L. R. Rabiner and R. W. Schafer, *Digital Processing of Speech Signals* (1978) and *Theory and Applications of Digital Speech Processing* (2010): the standard texts for sampling, short-time energy, ZCR and the source–filter model | (library) |
| Paper | L. R. Rabiner and M. R. Sambur, "An Algorithm for Determining the Endpoints of Isolated Utterances", *Bell System Technical Journal* 54(2), 1975: energy + ZCR endpoint detection | (library) |

---

⬅️ [07 · Designing Spoken LLMs](07-Designing-Spoken-LLMs.md) · [SNLP Index](README.md) · ➡️ [09 · Speech Feature Extraction](09-Speech-Feature-Extraction.md)
