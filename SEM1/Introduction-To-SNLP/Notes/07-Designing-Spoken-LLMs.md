# 07 · Designing Spoken LLMs: Cascades, Speech Tokens and Adapters

> **Course:** Introduction to Speech and Natural Language Processing · speech part taught by Dr. Jagabandhu Mishra · IIIT Dharwad
>
> **Deck:** `Lecture 7.pdf` (30 slides). The deck itself is titled *"Intro to SNLP, Lecture 2: Design of Spoken LLM"*, because it is the second lecture of the speech part of the course. **Slide numbers in this note are PDF page numbers** (one slide per page; the slides carry no number footer).
>
> **Status:** Based on the slides; there is no class transcript for this lecture. Sections 2–20 follow the deck in order. Several slides are a title plus a picture or a few short bullets, so the note fills in what the deck assumes (what a token, an LLM, a transformer, latency, an encoder and an adapter are). Anything beyond the slides is tagged 🔴.
>
> **Code:** figures come from [`code/figures_07.py`](code/figures_07.py); the toy experiments are in [`code/07_spoken_llm_deep_dive.ipynb`](code/07_spoken_llm_deep_dive.ipynb) (Parts A–G). **Every model in the code is a toy** built with numpy and scikit-learn: no real ASR, LLM or TTS is run. Every number quoted from the code is a real output of that notebook.
>
> **Difficulty tags:** 🟢 core / on the slides · 🟡 needs practice / exam-standard · 🔴 beyond the slides
>
> **Builds on:** [Note 06](06-Speech-Processing-Motivation-and-Production.md) (why speech processing, applications, speech production). For the transformer in depth, see [MLP Note 12](../../Machine-Learning-Paradigms/Notes/12-Transformers-Explained.md); for BPE tokenisation, [SNLP Note 02 §12.1](02-Lexical-Processing-Part-1.md#121-bpe-byte-pair-encoding); for k-means, [MLP Note 05](../../Machine-Learning-Paradigms/Notes/05-Unsupervised-Learning-Clustering.md).

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Where This Lecture Fits (Slides 1–2)](#2-where-this-lecture-fits-slides-12-)
3. [The Traditional Pipelined Dialogue System (Slide 3)](#3-the-traditional-pipelined-dialogue-system-slide-3-)
4. [Five Waves of Conversational AI (Slide 4)](#4-five-waves-of-conversational-ai-slide-4-)
5. [The Goal: One Spoken Model, Like a Human (Slides 5–6)](#5-the-goal-one-spoken-model-like-a-human-slides-56-)
6. [The Ear: Automatic Speech Recognition (Slide 7)](#6-the-ear-automatic-speech-recognition-slide-7-)
7. [The Brain: Text LLMs (Slides 8–10)](#7-the-brain-text-llms-slides-810-)
8. [Inside a Text LLM: Tokens, Transformer, Generation (Slides 11–14)](#8-inside-a-text-llm-tokens-transformer-generation-slides-1114-)
9. [The Mouth: Text-to-Speech (Slides 15–16)](#9-the-mouth-text-to-speech-slides-1516-)
10. [The Cascaded Spoken LLM and the Class Demo (Slides 17–18)](#10-the-cascaded-spoken-llm-and-the-class-demo-slides-1718-)
11. [Drawbacks of the Cascade: Errors and Delay (Slide 19)](#11-drawbacks-of-the-cascade-errors-and-delay-slide-19-)
12. [Can We Build a Speech LLM Directly? (Slide 20)](#12-can-we-build-a-speech-llm-directly-slide-20-)
13. [Tokens in Speech (Slide 21)](#13-tokens-in-speech-slide-21-)
14. [The Speech Encoder (Slides 22–23)](#14-the-speech-encoder-slides-2223-)
15. [Spoken LLM with an Adapter (Slide 24)](#15-spoken-llm-with-an-adapter-slide-24-)
16. [Audio Flamingo 3: A Real Adapter-Based Model (Slide 25)](#16-audio-flamingo-3-a-real-adapter-based-model-slide-25-)
17. [Cascaded vs End-to-End: The Trade-offs](#17-cascaded-vs-end-to-end-the-trade-offs-)
18. [Challenges at the Input (Slide 26)](#18-challenges-at-the-input-slide-26-)
19. [Challenges in Understanding and Response (Slides 27–28)](#19-challenges-in-understanding-and-response-slides-2728-)
20. [The Future of Spoken LLMs (Slides 29–30)](#20-the-future-of-spoken-llms-slides-2930-)
21. [Slide Corrections](#21--slide-corrections)
22. [Real-World Case Studies](#22-real-world-case-studies-)
23. [Common Confusions](#23-️-common-confusions)
24. [Exam / Interview Questions](#24--exam--interview-questions)
25. [Practice Problems](#25--practice-problems)
26. [Cheat Sheet](#26--cheat-sheet)
27. [Go Deeper: Curated Links](#27--go-deeper-curated-links)

---

## 1. Big Picture

A **spoken LLM** is a computer system you can *talk* to and that *talks back*: you ask a question aloud, it answers aloud. Think of a voice assistant on a phone, a talking health-care helper, or a voice mode of a chatbot.

The lecture asks one design question: **how do you build one?** There are three answers, and the whole lecture is about moving from the first towards the third.

```mermaid
flowchart LR
    subgraph A["1. Cascade (slides 17-19)"]
        a1["speech"] --> a2["ASR<br/>(ear)"] --> a3["text LLM<br/>(brain)"] --> a4["TTS<br/>(mouth)"] --> a5["speech"]
    end
    subgraph B["2. Encoder + adapter + LLM (slides 22-25)"]
        b1["speech"] --> b2["speech encoder"] --> b3["adapter"] --> b4["text LLM"] --> b5["text, then TTS"]
    end
    subgraph C["3. End-to-end speech-to-speech (slide 29)"]
        c1["speech tokens in"] --> c2["one spoken LM"] --> c3["speech tokens out"]
    end
```

| Design | Idea in one line | Main strength | Main weakness |
|---|---|---|---|
| **Cascade** | Chain three separate systems: speech → text → text → speech | Easy to build from ready-made parts | Errors pass down the chain; delays add up; tone and emotion are lost in the text |
| **Encoder + adapter** | Feed speech *vectors* (not text) straight into a text LLM through a small trainable "bridge" | The LLM hears more than words; only a small part needs training | Still needs a separate voice for the output in most systems |
| **End-to-end** | One model that takes speech tokens in and produces speech tokens out | Lowest delay; can keep tone, laughter, interruptions | Needs far more data and computation |

> 💡 **The single most important idea:** text is already chopped into a small set of symbols, but speech is a continuous wave. Almost every design choice in this lecture is about **how to turn continuous speech into something an LLM can read**, and how to do it **without losing information or adding delay**.

---

## 2. Where This Lecture Fits (Slides 1–2) 🟢

**Slide 1** is the title: *Intro to SNLP, Lecture 2, Design of Spoken LLM*, by Dr. Jagabandhu Mishra. ("Lecture 2" counts lectures in the speech half of the course; the file is the seventh deck overall.)

**Slide 2 (Recap)** lists what the previous speech lecture covered (see [Note 06](06-Speech-Processing-Motivation-and-Production.md)):

- **Speech production:** how lungs, vocal folds and the vocal tract make sound.
- **Why speech processing:** speech is the most natural way humans communicate.
- **Applications:** bio-medical (detecting disease from the voice), biometric (recognising *who* is speaking) and communication (voice bots).
- **Spoken LLM** and its **tasks:** understanding speech, speaking, and multi-turn chat (a conversation of several back-and-forth turns).

This lecture takes the last two bullets and asks how such a system is *designed*.

---

## 3. The Traditional Pipelined Dialogue System (Slide 3) 🟢

**Slide 3** shows the classic diagram from Zue & Glass (2000), *Conversational interfaces: advances and challenges*. A person wearing a headset talks to a machine made of separate boxes.

**Analogy.** Think of an old-style office where your request is passed from desk to desk: a typist writes down what you said, a clerk works out what you want, a manager looks it up in the files, a writer drafts the answer, and a reader reads it back to you. Each desk does one job.

| Box on the slide | What it does | Example: "Will it rain in Dharwad tomorrow?" |
|---|---|---|
| **Speech recognition** | Turns the sound into words | "will it rain in dharwad tomorrow" |
| **Language understanding** | Turns the words into a meaning | intent = weather, city = Dharwad, day = tomorrow |
| **Semantic frame** | The meaning written as a filled-in form (a *frame* with *slots*) | `{intent: rain_forecast, city: Dharwad, date: tomorrow}` |
| **Discourse context** | Remembers earlier turns, so "and the day after?" can be understood | stores city = Dharwad for the next question |
| **Dialogue manager** | Decides what to do next: answer, ask a clarifying question, or look something up | "look up the forecast" |
| **Database** | Where the facts live | weather table |
| **Language generation** | Writes the reply sentence | "Yes, light rain is expected tomorrow." |
| **Speech synthesis** | Speaks the reply | audio |
| **Graphs & tables** | A screen output, for answers better shown than spoken | a forecast chart |

The arrows between speech recognition and language understanding go **both ways**, and discourse context feeds both: knowing the topic helps the recogniser guess the right words.

**The slide's caveat: "only in constraint scenario".** Each box was hand-built for one **domain** (one topic area, such as weather or flight booking). The semantic frame has a fixed set of slots. Ask the weather system about cricket scores and it has no slot for that. This is why such systems worked only in *structured, domain-specific* settings.

**Real-world example.** The same MIT group built JUPITER, a telephone service that answered weather questions using this kind of pipeline (Zue et al., 2000, *JUPITER: a telephone-based conversational interface for weather information*, IEEE Transactions on Speech and Audio Processing).

> 🔗 The *cascaded spoken LLM* of §10 is this same pipeline with the middle boxes (understanding, context, manager, generation) replaced by **one text LLM**.

---

## 4. Five Waves of Conversational AI (Slide 4) 🟢

**Slide 4** is a figure from Schöbel et al. (2024), *Charting the evolution and future of conversational agents: a research agenda along five waves and new frontiers*. A **conversational agent (CA)** is any program you can hold a conversation with: a chatbot (text) or a voice assistant (speech). The figure shows research maturity growing in five waves.

| Wave | Period on the figure | Nickname | What was typical | Landmark on the figure |
|---|---|---|---|---|
| 1st | 1950s–1970s | "zero hour wave" | Simple scripted CAs, "Turing-proof" (judged by whether they pass for a human), statistical methods, NLP and text methods, scripted emotions | ELIZA (1966) |
| 2nd | 1980s–1990s | "explore wave" | "AI" and AIML (a markup language for writing chatbot rules), pattern recognition, embodied and affective CAs | A.L.I.C.E. (1995) |
| 3rd | 2000s | "kick-off wave" | Frameworks, the term "CA" established, experimental use, real-world use, big-tech attention | IBM Watson (2006) |
| 4th | 2010s | "hype wave" | "AI lite", omnipresent and **voice-based** CAs, advanced NLP, "CA hype", ontology and semantics | Apple Siri (2011), Amazon Alexa (2014), Google Assistant (2016) |
| 5th | 2020s | "AI wave" | "True" AI, full automation, NLU (natural language understanding) and kNN, adaptable, self-learning and autonomous CAs, LLMs with 100B+ parameters | OpenAI ChatGPT (2022) |

A red vertical line at 2010 splits the "1st age of CAs" from the "2nd age of CAs". The voice assistants of the 4th wave (Siri, Alexa) were mostly **cascades** with hand-designed understanding modules; the 5th wave replaced those modules with LLMs. This lecture is about bringing the 5th-wave LLM back to **voice**.

**Words to know.** ELIZA (Weizenbaum, MIT) imitated a psychotherapist with simple pattern-matching rules: it had no understanding at all, yet people confided in it. A *parameter* is one adjustable number inside a model; "100B+ LLMs" means models with more than 100 billion such numbers.

---

## 5. The Goal: One Spoken Model, Like a Human (Slides 5–6) 🟢

**Slide 5 (How to design)** shows the dream: a spoken **instruction** (grey waveform) goes into a single box, **Spoken LM**, labelled **"Universal model"**, and a spoken answer (green waveform) comes out. One model, speech in, speech out, any task.

**Slide 6 (Human speech understanding)** shows how *we* do it, with three pictures:

| Picture | Human organ | Job | Machine equivalent (slides 7–16) |
|---|---|---|---|
| 👂 ear with sound waves | ear (and auditory system) | hears and recognises words | **ASR**, automatic speech recognition |
| 🧠 head with brain | brain | understands and thinks of a reply | **text LLM** |
| 🗣️ face speaking | mouth and vocal tract | speaks the reply | **TTS**, text-to-speech |

This **"human analogous"** split is the simplest way to design a spoken LLM: build an ear, a brain and a mouth separately, then connect them. Slides 7–16 introduce each part; slide 17 joins them.

> ⚠️ The analogy is a teaching aid, not biology. The human ear does not first write down a transcript; the brain receives rich sound information (tone, emotion, who is speaking). §11.3 shows that this difference is exactly what the cascade loses.

---

## 6. The Ear: Automatic Speech Recognition (Slide 7) 🟢

**Slide 7:** *ASR converts speech to text.* A waveform goes into a box labelled ASR, and chat bubbles (text) come out.

**Intuition.** ASR is a stenographer: it listens and types what it hears. It does not need to understand the meaning, only to get the words right.

**Definitions.**

- **Waveform:** the recording itself, a long list of numbers giving air-pressure (microphone voltage) at each instant. At a **sampling rate** of 16,000 Hz (16 kHz) there are 16,000 numbers per second. (Hz, hertz, means "per second".)
- **Transcript:** the text that was spoken.
- **Word error rate (WER):** the standard score for ASR. Line up the system's output (the **hypothesis**) with the correct transcript (the **reference**) using the fewest edits, then count:

```math
\text{WER} = \frac{S + D + I}{N}
```

where $`S`$ = number of **substituted** words (wrong word), $`D`$ = number of **deleted** words (missed), $`I`$ = number of **inserted** words (extra), and $`N`$ = number of words in the reference. The alignment is exactly the minimum edit distance of [SNLP Note 03](03-Minimum-Edit-Distance.md), computed on words instead of letters.

**Worked example.** Reference: *call the nurse now* ($`N = 4`$). Hypothesis: *call a nurse*.

| Reference | call | the | nurse | now |
|---|---|---|---|---|
| Hypothesis | call | a | nurse | (missing) |
| Edit | ✓ | S | ✓ | D |

$`S = 1`$, $`D = 1`$, $`I = 0`$, so $`\text{WER} = (1 + 1 + 0)/4 = 2/4 = 0.5`$, i.e. 50%.

Because insertions are counted, WER can be **above 100%**: reference *yes*, hypothesis *yes yes yes* gives $`I = 2`$, $`N = 1`$, WER = 200%.

**Where it is used.** Dictation on phones, YouTube auto-captions, meeting transcription, and the first stage of every cascaded voice assistant. The class demo (slide 18) uses **Whisper**, an ASR model from OpenAI trained on 680,000 hours of labelled audio from the internet (Radford et al., 2022).

---

## 7. The Brain: Text LLMs (Slides 8–10) 🟢

**Slide 8:** *Text LLM: dialog formulation.* Text goes in (chat bubbles), text comes out. The LLM's job in a voice system is to **formulate the dialogue**: read what the user said and write a good reply.

### What is a language model?

**Intuition.** Your phone keyboard suggests the next word as you type: after "good" it offers "morning". That is a tiny **language model (LM)**: a model that gives the probability of the next piece of text given the text so far.

**Definition.** For a sequence of tokens $`w_1, w_2, \dots, w_n`$ (a token is a word or piece of a word, §8.1), a language model gives

```math
P(w_t \mid w_1, w_2, \dots, w_{t-1})
```

read as "the probability that the next token is $`w_t`$, given all the tokens before it". A **large** language model (LLM) is a language model with billions of parameters, trained on a huge amount of text (a large share of the public web, books and code). With enough size and data, "predict the next token" turns into the ability to answer questions, translate, summarise and chat.

### Four generations (slide 9)

**Slide 9** reproduces Fig. 2 of Zhao et al., *A Survey of Large Language Models* (2023): task-solving ability grows over four generations of LMs.

| Generation | Era on the figure | Label on the figure | Typical models | What it could do |
|---|---|---|---|---|
| **Statistical LM** | 1990s | Specific task helper | n-gram models (count how often word sequences occur); statistical methods, probability estimation | Assist in specific tasks (e.g. speech recognition, spelling) |
| **Neural LM** | 2013 | Task-agnostic feature learner | word2vec; NPLM and NLPS (abbreviations used by the survey for two early neural-LM papers) | Static word representations, neural context modelling; solve typical NLP tasks |
| **Pre-trained LM** | 2018 | Transferable NLP task solver | ELMo, BERT, GPT-1/2 | Context-aware representations; pre-train once, fine-tune per task; solve various NLP tasks |
| **LLM** | 2020 | General-purpose task solver | GPT-3/4, ChatGPT, Claude | Scaling language models, prompt-based completion; solve various real-world tasks |

The red caption on slides 9 and 10, *"Usage are limited for hand free interaction"*, makes the lecture's point: all of these are **text** models. You must type to use them, which is impossible while driving, cooking, or for people who cannot read or type. Speech removes that barrier.

### What LLMs are used for (slide 10)

**Slide 10** (an image credited to Clockwise Software) is a word cloud of common LLM tasks: answering questions, text generation, text translation, conversational tasks, document summarisation, text classification, plus sentiment analysis, intelligent chatbots, content creation, virtual assistants, communication, data analysis, content localisation, spam filtering, content categorisation and creative tasks. A spoken LLM should be able to do all of these **by voice**.

---

## 8. Inside a Text LLM: Tokens, Transformer, Generation (Slides 11–14) 🟡

**Slide 11 (Basic components)** names the three ingredients of every text LLM:

1. **Text encoding:** turn text into numbers (tokens, then vectors).
2. **Transformer (self / cross attention):** the neural network that reads the whole sequence.
3. **Autoregressive text generation:** produce the answer one token at a time.

```mermaid
flowchart LR
    T["text"] --> Tok["tokenizer<br/>(BPE)"] --> IDs["token IDs<br/>e.g. 31 42 31"] --> Emb["embedding<br/>lookup"] --> Tr["transformer<br/>blocks"] --> P["probabilities<br/>for next token"] --> S["pick one token"]
    S -- "append and repeat" --> Tr
```

### 8.1 Tokens and text encoding (slide 12)

**Intuition.** A child reading an unfamiliar long word splits it into chunks they know: "un-break-able". A tokenizer does the same: it splits text into pieces from a fixed list (the **vocabulary**) and replaces each piece by its number in that list.

**Definitions.**

- **Byte:** a computer stores text as bytes, numbers from 0 to 255. In the UTF-8 standard, each English letter is 1 byte; each Devanagari letter is 3 bytes. (Notebook Part A: *hello* = 5 characters = 5 bytes; *नमस्ते* = 6 characters = 18 bytes.)
- **Token:** one piece from the vocabulary. It may be a whole word ("speech"), part of a word ("spee"), a single character or a single byte.
- **Token ID:** the piece's position in the vocabulary, an integer such as 31.
- **Byte-pair encoding (BPE):** the usual way to build the vocabulary. Start from single bytes. Find the pair of neighbouring pieces that occurs most often in a training text, glue it into one new piece, and repeat a fixed number of times (Sennrich et al., 2016). Full worked example: [SNLP Note 02 §12.1](02-Lexical-Processing-Part-1.md#121-bpe-byte-pair-encoding).
- **Embedding:** the LLM keeps a table with one vector (a list of, say, 4,096 numbers) per token ID. Looking up the ID gives the vector the transformer actually works with. See [MLP Note 12 §4](../../Machine-Learning-Paradigms/Notes/12-Transformers-Explained.md#4-step-1-of-the-input-word-embeddings-slide-5-).

**Reading slide 12.** A **byte sequence** of 7 coloured boxes (blue, green, pink, grey, yellow, blue, green) passes through **BPE** and becomes a **token sequence** of 3 boxes with IDs **31, 42, 31**:

- the pair *blue + green* occurs twice, and has been merged into one token with ID **31**, used at both ends;
- *pink + grey + yellow* has been merged into one token, ID **42**.

So 7 bytes become 3 tokens. Why those merges and not others? The second bullet says *"In a given dataset: text encoding"*: the merges are learned from the frequencies in the **training dataset**, so the same tokenizer gives different splits on a different dataset.

**Worked example (notebook Part A).** Training BPE for 6 merges on the toy corpus *speech speech speak spoken speech token tokens spoken speak* learns the merges s+p → sp, sp+e → spe, o+k → ok, ok+e → oke, oke+n → oken, spe+e → spee. The new word *speechtoken* is then split into **spee | c | h | t | oken**, five tokens with IDs 8, 1, 2, 9, 4 in that toy vocabulary.

### 8.2 The transformer (slide 13)

**Slide 13** shows the transformer from Vaswani et al. (2017), *Attention is all you need*: an **encoder** (left red box) and a **decoder** (right red box).

**Intuition.** To understand the word "bank" in "I sat on the river bank", you look back at "river". **Attention** lets every token look at every other token and decide which ones matter for it.

| Part on the slide | Plain meaning |
|---|---|
| **Embeddings** | Token IDs → vectors (§8.1) |
| **Positional encoding** ⊕ | Adds information about *where* each token is, because attention alone ignores order |
| **Multi-head attention** (encoder) | **Self-attention:** each input token gathers information from all input tokens; "multi-head" = several attention patterns in parallel |
| **Masked multi-head attention** (decoder) | Self-attention over the output so far, with future tokens hidden ("masked") so the model cannot peek ahead |
| **Multi-head attention** (decoder, arrow from encoder) | **Cross-attention:** each output token looks at the *encoder's* outputs. This is how a decoder "listens" to another sequence |
| **MLPs** | A small feed-forward network applied to each position separately |
| **Add & Norm** | A shortcut connection plus normalisation, which keeps training stable |
| **Linear + Softmax** | Turns the final vector into one probability per vocabulary token |

Self-attention vs cross-attention is the distinction named on slide 11, and it matters for speech: Whisper (slide 25, left panel) uses **cross-attention** from a text decoder into an audio encoder. In the original transformer, each red box is stacked 6 times; the slide draws one copy. The full step-by-step treatment, with a worked attention example, is in [MLP Note 12 §6](../../Machine-Learning-Paradigms/Notes/12-Transformers-Explained.md#6-self-attention-from-scratch-slides-78-) and [§13.2](../../Machine-Learning-Paradigms/Notes/12-Transformers-Explained.md#132-cross-attention-encoder-decoder-attention).

Modern chat LLMs (GPT, Llama, Qwen, Phi) are **decoder-only**: they keep only the right-hand box (without cross-attention) and treat the prompt and the answer as one sequence ([MLP Note 12 §16](../../Machine-Learning-Paradigms/Notes/12-Transformers-Explained.md#16-three-families-encoder-only-decoder-only-encoder-decoder-slide-20-)).

### 8.3 Autoregressive generation and the Transformer Explainer (slide 14)

**Slide 14** is a screenshot of the **Transformer Explainer** website (Cho et al., 2024), which runs a small real LLM, GPT-2, in the browser. The prompt is *"My name"*. You can see:

- the two input tokens *My* and *name* turned into embeddings;
- inside **Transformer Block 1**, multi-head self-attention, with each token split into a **Query (Q)**, **Key (K)** and **Value (V)** vector; the panel shows *Head 1 of 12*;
- an **MLP** step, then *"11 more identical Transformer Blocks"* (so 12 blocks in total);
- the output **probabilities** for the next token: **"is" 95.65%**, **"'s" 2.95%**, then "," and "was" at under 0.01% and "and", "isn", "has", ... shown as 0%;
- controls for **temperature** (set to 0.8) and **sampling** (top-k with k = 4).

**Autoregressive** means "regressing on itself": each new token is chosen, **appended to the input**, and the whole model runs again to choose the next one. "My name" → "is" → "My name is" → "John" → ... and so on until an end token.

**From scores to probabilities.** The last layer gives one score $`z_i`$ (a **logit**) per vocabulary token $`i`$. **Softmax** turns them into probabilities, after dividing by a **temperature** $`T`$:

```math
p_i = \frac{e^{z_i / T}}{\sum_{j} e^{z_j / T}}
```

Here $`e \approx 2.718`$ is Euler's number and the sum in the denominator runs over all tokens $`j`$ in the vocabulary, so the $`p_i`$ add up to 1.

**Worked example.** Three candidate tokens with logits $`z = (2, 1, 0)`$ and $`T = 1`$:

- $`e^{2} = 7.389`$, $`e^{1} = 2.718`$, $`e^{0} = 1`$;
- sum $`= 7.389 + 2.718 + 1 = 11.107`$;
- $`p = (7.389/11.107,\ 2.718/11.107,\ 1/11.107) = (0.6652,\ 0.2447,\ 0.0900)`$.

With $`T = 0.5`$ the logits double to (4, 2, 0) and $`p = (0.8668, 0.1173, 0.0159)`$: sharper, more predictable. With $`T = 2`$ they halve and $`p = (0.5065, 0.3072, 0.1863)`$: flatter, more random. **Top-k** keeps only the $`k`$ most likely tokens, re-normalises them to sum to 1, and samples among them.

Notebook Part B repeats this with toy logits for the slide's candidates (is, 's, was, and): at $`T = 0.8`$ it gives is = 0.9847, 's = 0.0124, was = 0.0019, and = 0.0010. These logits are invented, not GPT-2's.

**Why this matters for speech.** The LLM produces its answer **one token at a time**. That is slow for a long answer (latency, §11.2), but it also means the beginning of the answer is ready early: a speaking system can start talking before the LLM has finished writing (streaming).

---

## 9. The Mouth: Text-to-Speech (Slides 15–16) 🟢

**Slides 15–16:** *TTS converts text to speech.* Chat bubbles go into a TTS box and a waveform comes out; slide 16 adds the speaking-face icon (the "mouth" of slide 6).

**Intuition.** TTS is a newsreader: given a script, it reads it aloud with a natural voice.

**What TTS has to decide** that the text does not say:

- **pronunciation** (how to say "read": /riːd/ or /rɛd/? how to say "Dr." or "2026"?);
- **prosody**: the melody, rhythm and stress of speech, i.e. pitch going up for a question, pauses at commas, emphasis on the important word;
- **voice**: which speaker (male or female, accent, age).

**Typical modern TTS** has two steps: (1) text → an acoustic picture of speech (e.g. a mel spectrogram, a time-frequency picture covered in later notes); (2) a **vocoder** turns that picture into a waveform. **VITS** (Kim et al., 2021), used in the class demo, does both steps in one end-to-end network.

**Where it is used.** Screen readers for blind users, navigation voices, audiobook narration, railway announcements, and the last stage of every cascaded voice bot.

---

## 10. The Cascaded Spoken LLM and the Class Demo (Slides 17–18) 🟢

**Slide 17** joins the three parts:

```mermaid
flowchart LR
    U["user speech"] --> ASR["ASR<br/>speech to text<br/>(ear)"] --> LLM["Text LM<br/>text to text<br/>(brain)"] --> TTS["TTS<br/>text to speech<br/>(mouth)"] --> R["spoken reply"]
```

- **ASR:** automatic speech recognition (speech → text);
- **Text LM:** a text-based large language model (text → text);
- **TTS:** text-to-speech synthesis (text → speech).

This is called a **cascade**: like water falling down a series of steps, the output of each stage is the input of the next. It is the "human analogous" design of slide 6.

### The class demo (slide 18)

**Slide 18** shows a **health-care assistant** built as a cascade and run on a laptop, with a photo of the code in an editor. Its parts:

| Slide text | What it is |
|---|---|
| **ASR: Whisper** | OpenAI's open-source speech recogniser (Radford et al., 2022) |
| **TTS: VCTK/VITS** | **VITS** is the TTS model (Kim et al., 2021). **VCTK** is not a model but a **dataset**: about 44,000 short clips read by 109 native English speakers with various accents (as described in the VITS paper). "VCTK/VITS" means a VITS voice trained on VCTK, so it can speak in many voices. |
| **LLM: phi-2.Q4** | **Phi-2** is Microsoft's small LLM with 2.7 billion parameters. **Q4** means its weights are **quantised** to about 4 bits each (file names such as `phi-2.Q4_K_M.gguf`; GGUF is the file format read by llama.cpp, a popular program for running LLMs on ordinary computers), so it fits and runs on an ordinary laptop. |

**What quantisation buys (worked example).** Each parameter is one number. Stored at 16 bits (2 bytes) each, 2.7 billion parameters need $`2.7 \times 10^{9} \times 2 = 5.4 \times 10^{9}`$ bytes = 5.4 GB. At exactly 4 bits (half a byte) each they need $`2.7 \times 10^{9} \times 0.5 = 1.35 \times 10^{9}`$ bytes = 1.35 GB, a quarter of the size. (Real Q4 files are somewhat larger, because some layers keep more bits and the file stores scaling factors.) The price is a small loss of accuracy.

**What the code on the slide shows.** The readable lines (in a function `listen_and_transcribe()`) include a comment *"Final silence detection (based on VAD)"*, a check `if time.time() - last_speech_time > FINAL_SILENCE_SEC` that prints *"Final silence detected, ending ASR"*, and then *"Final ASR (target speaker only)"* calling `asr.transcribe(asr_buffer, beam_size=5, language="en")`. In words:

1. a **voice activity detector (VAD)** watches the microphone;
2. when the user has been silent for a fixed time, the system decides the user has finished (**endpointing**);
3. only then is the whole recorded buffer sent to Whisper;
4. Whisper decodes with **beam search** of width 5 (it keeps the 5 best partial transcripts at each step instead of only the best one).

Step 2 is itself a source of delay: the system must *wait* for silence before it can even start (§11.2, §18).

---

## 11. Drawbacks of the Cascade: Errors and Delay (Slide 19) 🟡

**Slide 19** names two drawbacks: **error propagation** and **"delay of each system will be added"**. A third, just as important, is implied by slide 20 and stated by OpenAI (§11.3): text throws information away.

### 11.1 Error propagation

**Intuition: the telephone game.** Children whisper a message down a line; each child mishears a little, and the last child announces something absurd. Nobody downstream can fix a mistake made upstream, because they never heard the original.

In a cascade the LLM **never hears the audio**; it only reads the ASR's text. If ASR writes "fever" as "four", the LLM answers a question about the number four.

**The arithmetic.** If stage $`k`$ is correct with probability $`p_k`$ and the stages fail independently, the chance that the whole chain is correct is the product:

```math
P(\text{all correct}) = p_1 \times p_2 \times p_3
```

**Worked example (toy numbers).** ASR gets the sentence right 90% of the time, the LLM answers correctly 95% of the time given correct text, TTS speaks intelligibly 98% of the time: $`0.90 \times 0.95 \times 0.98 = 0.8379`$. Three "good" components give a system that fails about one time in six.

Errors also compound **inside** ASR: at a WER of 10%, a 7-word command is transcribed with no error at all with probability $`0.9^{7} = 0.4783`$, less than half the time.

**Toy experiment (notebook Part C).** A toy health-care assistant has 5 intents (book appointment, medicine reminder, report symptom, emergency, cancel appointment). Its "LLM" is a scikit-learn bag-of-words logistic-regression classifier trained on clean commands (average 6.07 words). A fake ASR replaces each word with a random vocabulary word with probability equal to the WER.

![Toy cascade: intent accuracy and exact-transcript rate against simulated WER](images/07_error_propagation.png)

| Simulated WER | Transcript exactly right | Intent still correct |
|---|---|---|
| 0.00 | 1.000 | 1.000 |
| 0.10 | 0.558 | 0.991 |
| 0.30 | 0.135 | 0.908 |
| 0.60 | 0.005 | 0.659 |

Two lessons. (1) Errors do propagate: intent accuracy falls from 1.000 to 0.659 as WER rises. (2) The downstream stage can be **robust** to some errors: at WER 0.30 only 13.5% of transcripts are perfect, yet 90.8% of intents survive, because one key word ("ambulance", "cancel") is often enough. Real LLMs are similar: small ASR slips are often harmless, but a slip on the key word (a drug name, a number) is fatal.

### 11.2 Latency: the delays add up

**Definition.** **Latency** (or response delay) is the time from the moment the user **stops speaking** to the moment the system **starts speaking**.

**Why it matters: humans are fast.** Stivers et al. (2009) measured turn-taking in natural conversations in 10 languages, timing how quickly people answer yes/no questions. In every language the most common gap between one person finishing and the next starting was between 0 and 200 ms (milliseconds; 1 ms = 0.001 s), and the median across languages was 100 ms. A system that takes 3 seconds feels broken; users repeat themselves or talk over it.

**The arithmetic.** In a cascade without overlap each stage waits for the previous one, so

```math
T_{\text{cascade}} = T_{\text{VAD}} + T_{\text{ASR}} + T_{\text{LLM}} + T_{\text{TTS}}
```

where $`T_{\text{VAD}}`$ is the silence the system waits for before deciding the user has finished, and the other three are the processing times of each stage.

**Worked example (invented stage times, notebook Part D).** Wait for silence 0.50 s; ASR 0.40 s; LLM first token 0.30 s, then 60 more tokens at 0.02 s each = 1.20 s; TTS for the whole reply 0.60 s. Total $`= 0.50 + 0.40 + 0.30 + 1.20 + 0.60 = 3.00`$ s.

**Streaming** lets the stages overlap: TTS starts speaking as soon as the LLM has written its first few words. If speaking can start after 10 tokens (0.20 s) and TTS needs 0.15 s for its first chunk of audio, the time to first audio is $`0.50 + 0.40 + 0.30 + 0.20 + 0.15 = 1.55`$ s. Better, but the fixed costs (waiting for silence, full ASR, LLM start-up) remain.

![Toy latency budget and published response times](images/07_latency.png)

The right panel shows real published numbers (measured in different ways, so compare them only roughly): OpenAI reports that its earlier ChatGPT Voice Mode, a pipeline of three models, had average latencies of **2.8 s** (with GPT-3.5) and **5.4 s** (with GPT-4); GPT-4o, one end-to-end model, responds in **320 ms** on average. Kyutai's end-to-end Moshi reports **200 ms** in practice.

**Not only the averages add.** If the stage times vary randomly and independently, their variances also add, so the total is more variable than any one stage. With standard deviations 0.10, 0.10, 0.40 and 0.15 s, the total's standard deviation is $`\sqrt{0.10^2 + 0.10^2 + 0.40^2 + 0.15^2} = \sqrt{0.2025} = 0.45`$ s. (The notebook's simulation of 100,000 conversations, with stage times clipped at zero, gives 0.451 s, and a 95th-percentile total of 3.745 s.)

### 11.3 What text throws away

The same sentence *"Great."* can be happy, sarcastic or exhausted. The words are identical; the **tone** differs. Information carried by *how* something is said rather than *what* is said is called **paralinguistic** information: emotion, emphasis, speaking rate, who is speaking, background sounds, laughter.

A cascade turns speech into plain text after the first stage, so the LLM **never sees** any of it, and the TTS can only guess an emotion from the words. OpenAI's description of its old pipeline says exactly this: the main model "can't directly observe tone, multiple speakers, or background noises, and it can't output laughter, singing, or express emotion."

---

## 12. Can We Build a Speech LLM Directly? (Slide 20) 🟡

**Slide 20** asks whether we can train an LLM **directly on speech, like text**, and lists why that is hard:

| Slide bullet | Meaning |
|---|---|
| **Directly like text?** | Could we just replace text tokens by "speech tokens" and train the same way? (§13) |
| **Speech has more information than text (variation)** | The same word is never spoken the same way twice: different speakers, accents, speeds, emotions, microphones, background noise. The model must learn all this variation, not just the words. |
| **Speaking is different, text is fixed** | "Hello" typed is always the same 5 letters. "Hello" spoken by 1,000 people gives 1,000 different waveforms. |
| **More data and more computation** | Speech is long: 10 seconds of speech is 160,000 numbers at 16 kHz, and still hundreds of tokens after compression, versus about 30–40 text tokens (§13.4). Longer sequences cost more to train on. |
| **To start with: text LLM and better interaction with speech may be the way** | Practical route: keep a strong text LLM and improve how speech gets into it (encoder + adapter, §14–15). |

The diagram at the bottom of slide 20 is the cascade again, as the starting point.

---

## 13. Tokens in Speech (Slide 21) 🟡

**Slide 21** puts text and speech side by side:

- **Text:** byte sequence → **BPE** → token sequence **31 42 31** (as on slide 12).
- **Speech:** waveform → **???** → token sequence **3 77 23 4**.

The red caption: *"Text is discrete whereas speech is continuous (man made vs natural)."* The question mark is the topic of this section: **what goes in place of BPE for speech?**

### 13.1 Discrete vs continuous

**Intuition.** A staircase vs a ramp. On a staircase you can only stand on step 1, 2, 3 (**discrete**: a countable set of separate values). On a ramp you can stand at any height (**continuous**). Text is a staircase: writing systems are man-made, with a fixed alphabet. Speech is a ramp: air pressure can take any value at any instant, because it is a natural physical signal.

An LLM's output layer is a softmax over a **fixed list** of tokens (§8.3). It cannot output "any real number". So to model speech the same way, we must first turn the ramp into a staircase: **discretise** it.

### 13.2 From waveform to speech tokens, step by step

```mermaid
flowchart LR
    W["waveform<br/>16,000 numbers/s"] --> Fr["cut into frames<br/>25 ms long, every 10 ms"] --> Fe["feature vector<br/>per frame"] --> KM["nearest of K<br/>cluster centres"] --> Tk["one token ID<br/>per frame"] --> Dd["optional: merge<br/>repeated IDs"]
```

1. **Frames.** Speech changes slowly compared to the sampling rate, so it is cut into short overlapping windows called **frames**, typically 25 ms long, starting every 10 ms (a 10 ms **hop**). At 16 kHz a 25 ms frame holds $`0.025 \times 16000 = 400`$ samples and the hop is 160 samples. One second gives 100 frames.
2. **Features.** Each frame becomes a short vector describing its sound, e.g. the energy in each of 24 frequency bands (a **log mel filterbank**, covered in Note 09). Or, in modern systems, the frame vectors come from a neural **speech encoder** (§14).
3. **Clustering.** Collect frame vectors from a lot of speech and run **k-means** ([MLP Note 05](../../Machine-Learning-Paradigms/Notes/05-Unsupervised-Learning-Clustering.md)) with $`K`$ clusters. The $`K`$ cluster centres form a **codebook**.
4. **Tokenise.** Each new frame gets the ID of its nearest centre:

```math
z_t = \arg\min_{k \in \{1, \dots, K\}} \lVert \mathbf{x}_t - \boldsymbol{\mu}_k \rVert^2
```

where $`\mathbf{x}_t`$ is the feature vector of frame $`t`$, $`\boldsymbol{\mu}_k`$ is the centre of cluster $`k`$, $`\lVert \cdot \rVert^2`$ is the squared distance, and $`z_t`$ is the resulting token. These IDs are called **discrete units** or **speech tokens**.

5. **De-duplicate (optional).** A vowel lasting 200 ms gives 20 identical tokens in a row. Collapsing runs ("5 5 5 12 12 7" → "5 12 7") shortens the sequence; the GSLM work below used this.

**Hand-worked example.** Three cluster centres in 2-D: $`\boldsymbol{\mu}_0 = (1, 1)`$, $`\boldsymbol{\mu}_1 = (4, 2)`$, $`\boldsymbol{\mu}_2 = (2, 5)`$. A frame has features $`\mathbf{x} = (3, 2)`$. Squared distances: to $`\boldsymbol{\mu}_0`$: $`(3-1)^2 + (2-1)^2 = 4 + 1 = 5`$; to $`\boldsymbol{\mu}_1`$: $`(3-4)^2 + (2-2)^2 = 1 + 0 = 1`$; to $`\boldsymbol{\mu}_2`$: $`(3-2)^2 + (2-5)^2 = 1 + 9 = 10`$. The smallest is 1, so the frame's token is **1**.

### 13.3 Toy experiment: k-means speech tokens (notebook Part E)

Synthetic vowels /i/, /a/, /u/ and silence were generated for two toy "voices" (pitch F0 = 110 Hz and 210 Hz; F0, the **fundamental frequency**, is how many times per second the vocal folds vibrate). Each frame got 24 log mel-band energies; k-means with $`K = 4`$ was fitted on those 787 frames. Then a **new** utterance in a third voice (F0 = 160 Hz) was tokenised.

![Waveform, frame features and k-means tokens for a synthetic utterance](images/07_speech_tokens.png)

- The new utterance has 123 frames, so 123 tokens (one every 10 ms).
- After merging repeats the sequence is **1, 2, 0, 3, 1**, which reads as **silence, i, a, u, silence**: exactly what was spoken.
- 98.4% of its frames got the token of the right sound, even though k-means never saw this voice.

**What happens with more clusters** (same data):

| K | Homogeneity (each token holds one sound) | Completeness (each sound uses one token) |
|---|---|---|
| 4 | 0.933 | 0.922 |
| 8 | 0.942 | 0.740 |
| 16 | 0.958 | 0.507 |

With $`K = 8`$, k-means split /i/ and /u/ **by voice**. For /u/: one token holds 80 frames, all /u/, and 78 of them come from the 210 Hz voice; another token holds 85 frames (82 of them /u/), and 84 of them come from the 110 Hz voice. /i/ is split the same way (70 of 71 frames from the 210 Hz voice in one token, 67 of 70 from the 110 Hz voice in another). The tokens started encoding **who** was speaking, not only **what** was said. Real systems face the same trade-off: more units keep more detail (speaker, prosody) but make the "language" of units bigger and less word-like.

### 13.4 Real speech tokenisers (🔴 beyond the slides)

| Kind | Example | How tokens are made | Rate |
|---|---|---|---|
| **Semantic units** (capture mostly *what* is said) | HuBERT (Hsu et al., 2021) | k-means on MFCC features (mel-frequency cepstral coefficients, a classic hand-designed description of each frame, covered in Note 09; 100 clusters) to make training targets, then k-means with 500 clusters on HuBERT's own learned features | 50 per second (one per 20 ms) |
| **Generative spoken LM on units** | GSLM (Lakhotia et al., 2021) | k-means units from CPC (contrastive predictive coding, another self-supervised encoder), wav2vec 2.0 or HuBERT features, with 50, 100 or 200 units; repeated units are removed | 100 per second with CPC (one per 10 ms); 50 per second with wav2vec 2.0 or HuBERT (one per 20 ms), before removing repeats |
| **Acoustic codec tokens** (capture *how* it sounds, enough to rebuild the audio) | SoundStream, EnCodec, Mimi | A neural audio **codec** (compressor) with **residual vector quantisation**: several codebooks, each encoding what the previous ones missed | Mimi: 12.5 frames/s × 8 codebooks |

**How much information is that? (bit rate)** A token chosen from $`K`$ possibilities carries $`\log_2 K`$ bits. At $`f`$ tokens per second the bit rate is

```math
R = f \times \log_2 K
```

- HuBERT-style units, $`f = 50`$, $`K = 500`$: $`R = 50 \times 8.966 = 448.3`$ bits/s.
- Mimi: 12.5 frames/s × 8 codebooks × $`\log_2 2048 = 11`$ bits $`= 1100`$ bits/s = 1.1 kbps, the figure in the Moshi paper.
- Raw 16-bit audio at 16 kHz: $`16000 \times 16 = 256{,}000`$ bits/s, about 571 times the HuBERT-unit rate.

**Sequence length for 10 seconds of speech** (notebook Part F):

![Number of items for 10 seconds of speech](images/07_token_rates.png)

The Moshi paper notes that English speech corresponds to about 3 to 4 text tokens per second; 50 speech units per second is 12.5 to 16.7 times as many. This is the "more computation" of slide 20.

---

## 14. The Speech Encoder (Slides 22–23) 🟡

### 14.1 Slide 22: speech → vectors

- **"Speech to representation / vector space mapping."** A **speech encoder** turns audio into a sequence of vectors (one every 10–20 ms), each a point in a **vector space** where similar sounds land close together. A **representation** is just "the numbers the model uses to describe the input".
- **"Traditional features vs learned features."**

| | Traditional (hand-designed) features | Learned features |
|---|---|---|
| Examples | MFCC, log mel filterbank energies (Note 09) | Outputs of Whisper's encoder, wav2vec 2.0, HuBERT |
| Made by | Fixed formulas based on how hearing works | A neural network trained on huge amounts of audio |
| Strength | Cheap, interpretable, need no training | Capture phonetic and even word-level information; robust to noise and speakers |
| Analogy | Describing a face by measured distances (eye gap, nose length) | A friend who has seen millions of faces and just "knows" |

**Learned features come from two kinds of training.**

- **Supervised:** Whisper's encoder was trained, together with a text decoder, to output transcripts (680,000 hours). Its encoder vectors therefore carry what is needed to recover words. Front end: audio at 16 kHz → 80-channel log mel spectrogram with 25 ms windows every 10 ms → two convolution layers, the second with stride 2 → transformer blocks. So 30 s of audio gives $`30 / 0.010 = 3000`$ mel frames and $`3000 / 2 = 1500`$ encoder vectors (50 per second). Whisper Large's vectors have 1,280 numbers each.
- **Self-supervised:** wav2vec 2.0 and HuBERT learn from **unlabelled** audio by hiding parts of it and predicting them, the same "fill in the blank" trick as BERT (see [MLP Note 09](../../Machine-Learning-Paradigms/Notes/09-Neural-Networks-and-Self-Supervised-Learning.md)). No transcripts needed.

### 14.2 Slide 23: from speech vectors to the LLM

Slide 23 lists the ways of connecting a speech encoder to a text LLM. Read each bullet as one design option:

| Bullet | Meaning |
|---|---|
| **Speech representation to text representation mapping** | Learn a function that moves speech vectors into the same space as the LLM's text embeddings, so the LLM can read them as if they were (unusual) words. This is the adapter of §15. |
| **Continuous to discrete mapping** / **Discretise speech representation** | Turn encoder vectors into token IDs (§13) and add them to the LLM's vocabulary as new "words". Examples: SpeechGPT; GSLM. |
| **"Generative flow methods enables of to mapping connectors"** | The sentence on the slide is garbled (§21). The key word is **connectors**: the trainable modules (adapters, projectors) that map one representation into another. |
| **Fine-tuning the entire pipeline with speech representation** | After the connector works, also update the encoder and/or the LLM on speech data, so all parts adapt to each other. |

---

## 15. Spoken LLM with an Adapter (Slide 24) 🟡

**Slide 24** is the design the lecture calls **"the most common approach for spoken LLMs"**:

```mermaid
flowchart BT
    W["speech waveform"] --> E["speech encoder"]
    E --> V["sequence of vectors"]
    V --> A["adapter (trained)"]
    A --> L["text LLM (frozen)"]
    I["text instruction<br/>e.g. 'Summarise this'"] --> L
    L --> O["output text"]
```

On the slide the **adapter** has a 🔥 (flame) icon and the **text LLM** a ❄️ (snowflake) icon. These icons are a common convention: 🔥 = **trainable** (its parameters are updated during training), ❄️ = **frozen** (its parameters are kept fixed).

**Intuition: an interpreter.** A brilliant professor (the LLM) speaks only "text-embedding language". A sound engineer (the speech encoder) describes audio in "speech-vector language". Instead of re-educating the professor, you hire a small **interpreter** (the adapter) who translates the engineer's descriptions into words the professor understands. Only the interpreter needs training.

**Definition.** An **adapter** (also called a projector or connector) is a small neural network $`A`$ that maps each encoder output vector $`\mathbf{h}_t`$ (dimension $`d_{\text{enc}}`$) to a vector $`\mathbf{a}_t`$ of the LLM's embedding size $`d_{\text{LLM}}`$. The simplest adapter is one linear layer:

```math
\mathbf{a}_t = W \mathbf{h}_t + \mathbf{b}
```

with weight matrix $`W`$ of size $`d_{\text{LLM}} \times d_{\text{enc}}`$ and bias vector $`\mathbf{b}`$ of size $`d_{\text{LLM}}`$. Real adapters are often a small two-layer network, and they usually also **shorten** the sequence by pooling (averaging) or stacking neighbouring frames, because the LLM pays for every input vector.

The adapted vectors are placed in the LLM's input **next to the embeddings of the text instruction**, and the LLM processes them all together. To the LLM they look like extra "words" it has learned to interpret.

**Worked example (sizes).** Whisper-style encoder: $`d_{\text{enc}} = 1280`$, 50 vectors per second. LLM: Qwen2.5-7B, hidden size $`d_{\text{LLM}} = 3584`$.

- One linear layer: $`1280 \times 3584 + 3584 = 4{,}587{,}520 + 3{,}584 = 4{,}591{,}104`$ parameters, which is $`4{,}591{,}104 / 7 \times 10^{9} = 0.0656\%`$ of a 7-billion-parameter model.
- 30 s of audio → 1500 encoder vectors → pooling with stride 2 (average each pair) → **750** vectors given to the LLM.

**Why freeze the LLM?**

1. **Cost.** Training 4.6 million parameters is far cheaper than training 7 billion.
2. **Keep its knowledge.** Training the whole LLM on speech data could make it forget skills learned from text (**catastrophic forgetting**).
3. **Less data.** A small adapter can be trained with much less paired speech-text data.

When the LLM itself must change a little, a common trick is **LoRA** (Hu et al., 2021): keep the original weights frozen and train small low-rank "add-on" matrices. Audio Flamingo 3 uses LoRA in one stage (§16). For transfer learning in general, see [MLP Note 11](../../Machine-Learning-Paradigms/Notes/11-Transfer-Learning.md).

**Toy experiment (notebook Part G).** Frozen "encoder" = log-mel features through a fixed random projection to 16 numbers, then stride-2 pooling. Frozen "LLM" = a fixed table of 32-number embeddings for the words *i, a, u, silence*; it reads each input vector as the nearest word embedding. Only the adapter, one linear layer of $`16 \times 32 + 32 = 544`$ parameters, is trained (ridge regression). On the new 160 Hz utterance (123 frames → 61 pooled vectors), the frozen "LLM" reads the correct word for **98.4%** of the vectors; with a random untrained adapter instead, only 62.3% (and 45.9% of those vectors are silence anyway). The bridge is what makes the frozen parts usable together.

**Where it is used.** SALMONN, Qwen-Audio and Audio Flamingo 3 all follow this encoder → adapter → LLM pattern.

---

## 16. Audio Flamingo 3: A Real Adapter-Based Model (Slide 25) 🟡

**Slide 25** (titled "Flamingo 3 Architecture"; the model is **Audio Flamingo 3**, AF3, from NVIDIA, Goel et al. 2025) reproduces the paper's overview figure. AF3 is a **large audio-language model**: it understands speech, non-speech sounds and music, and can answer by voice.

**Right side: the model at work.**

```mermaid
flowchart BT
    W["audio, in 30 s windows"] --> AW["AF-Whisper<br/>(audio encoder)"]
    AW --> AD["Audio Adaptor"]
    AD --> LLM["Large Language Model<br/>(Qwen2.5-7B)"]
    Q["text turn: 'Can you tell me what is unusual about the audio?'"] --> LLM
    H["Chat History"] --> LLM
    LLM --> T["text tokens: 'The audio has a ...'"]
    T --> TTS["Streaming TTS"]
    TTS --> V["Voice Output"]
    T --> H
```

| Component on the slide | What the paper says it does |
|---|---|
| **AF-Whisper** | One audio encoder for speech, sound and music, built from Whisper. Audio is processed in non-overlapping 30-second windows; features come out at 50 Hz with 1,280 numbers each, then a pooling layer with stride 2 halves the rate. |
| **Audio Adaptor** | Maps the encoder's vectors into the LLM's text-embedding space; the results are used as a prompt alongside the text instruction. |
| **Large Language Model** | Qwen2.5-7B, a 7-billion-parameter decoder-only LLM. |
| **Chat History** | Earlier turns are fed back, enabling **multi-turn, multi-audio chat** (turn 2 on the slide: *"Can you compare it to this audio?"* with a second recording). |
| **On-demand thinking** | If the prompt asks *"Please think and reason before you respond"*, the model writes out reasoning before answering. |
| **Streaming TTS** | A decoder-only transformer that produces audio tokens as the LLM's text tokens arrive, so speech starts before the full answer is written. The paper reports a time to first token of 0.15 s for this TTS. |

**Left side: how AF-Whisper is trained.** Each training clip gets three descriptions: what is **said** (speech transcript), what **sounds** occur ("A man gives a speech on a stage, as the crowd cheers and claps along") and what **music** there is ("No audible music"). A GPT model merges them into one rich caption ("A man addresses the audience on stage amidst cheering and clapping, and says 'This was the India's top wheelchair ...'"). The Whisper encoder plus a transformer decoder (connected by **cross-attention**, §8.2) is then trained to output that caption token by token. So one encoder learns speech, sound and music together.

**Top: the five-stage curriculum.** The timeline shows which parts are trainable (🔥) or frozen (❄️) in each stage (AF-W = AF-Whisper, Adapt. = adaptor):

| Stage | Name | What is trained (from the paper) |
|---|---|---|
| 1 | Pre-training (alignment) | **Only the adaptor**; encoder and LLM frozen (exactly slide 24) |
| 2 | Encoder tuning | Encoder and adaptor; LLM still frozen |
| 3 | Full fine-tuning | The whole model, on reasoning-focused audio question-answer data |
| 3.5 | Context extension and thinking | LoRA adapters on the LLM, for long audio and on-demand reasoning |
| 4 | Chat and voice-to-voice training | The whole model, on multi-turn chat data |

**Why it matters for this lecture.** AF3 is the adapter design of slide 24 scaled up, with a streaming TTS bolted on to make it a talking system. It is not fully end-to-end: the LLM still "thinks" in text tokens, and a separate TTS speaks them.

---

## 17. Cascaded vs End-to-End: The Trade-offs 🟡

The lecture moves from the cascade (slides 17–19) to the adapter design (slides 22–25) and points to speech-to-speech models as the future (slide 29). This section compares them side by side. (🔴 The details of end-to-end models go beyond the slides.)

**Three families.**

1. **Cascade:** ASR → text LLM → TTS. Text is the only thing passed between stages.
2. **Adapter-based (speech in, text out):** speech encoder → adapter → LLM → text, plus a TTS for voice output. The LLM "hears" encoder vectors, not a transcript. Examples: SALMONN, Qwen-Audio, Audio Flamingo 3.
3. **End-to-end speech-to-speech:** one model reads and writes speech tokens directly. Examples: GPT-4o (trained "end-to-end across text, vision, and audio", per OpenAI), Moshi (generates codec tokens and models the user's and its own speech as parallel streams), SpeechGPT (adds discrete speech units to an LLM's vocabulary).

| Criterion | Cascade | Adapter-based | End-to-end |
|---|---|---|---|
| **Build effort** | Lowest: plug in existing ASR, LLM, TTS | Medium: train an adapter (and maybe more) | Highest: train a new model on huge speech data |
| **Data needed** | None beyond the parts | Paired speech–text data for the adapter | Very large amounts of speech |
| **Error propagation** | Yes: ASR errors reach the LLM | Reduced: no hard transcript decision in the middle | Lowest: no intermediate text bottleneck |
| **Tone, emotion, speaker, background sounds** | Lost at the ASR stage | Can be heard by the LLM | Can be heard and produced |
| **Latency** | Highest: stages add up | Lower, but TTS still follows the LLM | Lowest (Moshi: 200 ms in practice) |
| **Interruptions, overlapping speech** | Hard: needs explicit turns | Hard | Possible in full-duplex models like Moshi |
| **Debugging and control** | Easiest: you can read the transcript and fix one module | Medium | Hardest: one black box |
| **Swap in a better part** | Easy (e.g. a new ASR for a new language) | Medium | Retrain |
| **Reuse of text LLM knowledge** | Full | Full (LLM frozen or lightly tuned) | Must be preserved carefully, often by starting from a text LLM (Moshi does) |

**Rule of thumb.** For a narrow product built quickly, where reliability and inspectability matter (a hospital helpline, a bank IVR, i.e. an interactive voice response phone menu), a cascade is a sensible start. For natural, fast, emotional conversation, the field is moving to adapter-based and end-to-end models.

**Full-duplex** (🔴): a *half-duplex* system works like a walkie-talkie, one side at a time. A *full-duplex* system, like a phone call, can listen and speak at the same time, so it can handle interruptions ("no, wait...") and back-channels ("mm-hmm"). Moshi is described by its authors as the first real-time full-duplex spoken LLM.

---

## 18. Challenges at the Input (Slide 26) 🟡

**Slide 26** lists what can go wrong **before** the model even understands anything.

### 18.1 "How to know when speech starts?": speech activity detection (SAD)

**Speech activity detection** (SAD), also called **voice activity detection** (VAD), labels each short frame as *speech* or *non-speech*. A spoken LLM needs it to know when to start listening and, just as importantly, when the user has **finished** (endpointing, §10).

**Intuition.** A doorbell camera that only starts recording when someone is at the door.

**Simplest method: an energy threshold.** Speech frames are louder than silence. Compute each frame's energy in decibels (dB, a logarithmic loudness scale) and call it speech if it is above a threshold.

**Worked example.** Ten 10 ms frames with energies (dB) −62, −60, −31, −25, −28, −58, −61, −27, −26, −63 and threshold −45 dB. Frames 3, 4, 5, 8, 9 are above −45, so they are speech; the rest are silence. Speech runs from 20 to 50 ms and from 70 to 90 ms (counting frame 1 as 0–10 ms). The 20 ms gap between them is a short pause *inside* the utterance, not the end of the turn. A real system therefore waits for a minimum silence (say 300 ms) before declaring "finished"; that wait is pure added latency.

Energy thresholds fail in noise (a fan is loud but not speech), so practical VADs (for example the open-source Silero VAD) are small neural networks.

### 18.2 Background speech → LLM hallucination

If someone else is talking in the background, or a TV is on, the ASR or the speech encoder may pick up their words, and the LLM will answer a question nobody asked. Worse, models can **hallucinate**: output fluent text that was never said. A study of Whisper (Koenecke et al., 2024) found that roughly 1% of transcriptions contained entire hallucinated phrases or sentences, that 38% of those hallucinations included explicit harms, and that hallucinations were more common for speakers with longer non-vocal pauses (as with aphasia). Long silences and background audio are exactly where the input stage must be careful.

### 18.3 Speaker detection, language detection, separation

- **Speaker detection / diarisation:** *who* is speaking? The class demo transcribes the "target speaker only" (slide 18). A health assistant should respond to the patient, not to the TV.
- **Language detection:** *which language* is being spoken, so the right ASR model or setting is used (the demo hard-codes `language="en"`).
- **Speaker or language separation:** pull apart overlapping voices into separate streams.

### 18.4 Speech enhancement

**Speech enhancement** removes noise and echo (fans, traffic, room reverberation) before recognition, like cleaning a smudged photograph before reading it.

---

## 19. Challenges in Understanding and Response (Slides 27–28) 🟡

### 19.1 Understanding (slide 27)

| Challenge | What it means | Example |
|---|---|---|
| **Code-switching (Indian languages)** | Switching languages inside one sentence or conversation | *"Kal ki meeting cancel kar do"* (Hindi–English: "cancel tomorrow's meeting"). An English-only or Hindi-only ASR fails on half the words. |
| **Emotions** | Recognising the speaker's feeling from the voice | "I'm fine" said in tears is not fine. A health assistant must notice distress. |
| **Language, accent** | The same language sounds different across regions | English spoken in Dharwad, Glasgow and Texas; ASR trained mostly on one accent does worse on others. |
| **Speech characteristic understanding** | Answering questions *about* the voice itself: acoustic features, speaking rate, speaker identity, gender, disease, and an **explanation** of the judgement | "Does this cough sound like asthma, and why?" links to the bio-medical applications of Note 06. |

**Real data on code-switching.** The MUCS 2021 challenge (Diwan et al., 2021) provided about 600 hours of transcribed speech in seven Indian languages, including Hindi–English and Bengali–English code-switched data; its baseline code-switching system had a WER of 32.45% on the test set.

### 19.2 Response (slide 28)

- **Empathy:** the reply should fit the user's state: calm and gentle to a worried patient, brief to someone in a hurry. This needs both understanding emotion (input) and *expressing* it (TTS with controllable tone), which is why text-only cascades struggle (§11.3).
- **Delay:** see §11.2. A correct answer that arrives 5 seconds late still feels wrong in a conversation.

---

## 20. The Future of Spoken LLMs (Slides 29–30) 🟢

**Slide 29** lists four directions:

1. **Speech-to-speech mapping instead of a text LLM:** the end-to-end family of §17, where speech is never forced through text.
2. **More computation ("Quantum may be the future"):** speech models need much more compute than text models (§13.4). The slide's mention of quantum computing is the lecturer's speculation about the long term; today's spoken LLMs are trained on ordinary GPU clusters (Audio Flamingo 3 lists 128 A100 GPUs in its training settings).
3. **Task-specific spoken LLMs:** smaller models specialised for one job (like the health-care demo) rather than one universal model.
4. **Application areas:** biometric (voice identity), biomedical (voice-based diagnosis), communication (voice bots, translation), EduTech (spoken tutors, language learning).

**Slide 30:** *Thank you.*

---

## 21. 🔍 Slide Corrections

Each item was checked against the rendered slide.

| Slide | On the slide | Correction / clarification |
|---|---|---|
| 1 | "Lecture 2" | The deck file is `Lecture 7.pdf`; "Lecture 2" counts only the speech-part lectures. Not an error, but worth knowing when matching files to lectures. |
| 2 | "multi tern chat" | **Multi-turn** chat. |
| 3 | "Only in constraint scenario" | "Only in **constrained** scenarios" (the pipeline works only in narrow, pre-defined domains). |
| 9, 10 | "Usage are limited for hand free interaction" | "Usage **is** limited for **hands-free** interaction." |
| 9 | Figure with no source line | It is Fig. 2 of Zhao et al., *A Survey of Large Language Models* (2023). "NPLM" and "NLPS" are the survey's abbreviations for two early neural-LM papers (*A neural probabilistic language model*; *Natural language processing (almost) from scratch*). |
| 13 | Encoder and decoder each drawn once | In Vaswani et al. (2017) each block is stacked N = 6 times; "MLPs" is the paper's "Feed Forward" layer. |
| 18 | "TTS: VCTK/VITS" | **VITS** is the TTS model; **VCTK** is the multi-speaker English **dataset** it was trained on (about 44,000 clips from 109 speakers), not a second model. |
| 18 | "LLM: phi-2.Q4" | Phi-2 (2.7 billion parameters) quantised to 4-bit weights, e.g. the GGUF file `phi-2.Q4_K_M.gguf`. |
| 20 | "more information then text"; "Text is fix" | "more information **than** text"; "text is **fixed**". |
| 23 | "Generative flow methods enables of to mapping connectors" | Garbled. The intended point is that **connectors** (adapters / projectors) map speech representations into the LLM's input space (§14.2). |
| 25 | "Flamingo 3 Architecture" | The model is **Audio Flamingo 3** (NVIDIA, Goel et al., 2025). Plain "Flamingo" is a different model: DeepMind's 2022 **visual** language model (Alayrac et al.). |
| 26 | "speech activity detection (SAD)" | Correct; the demo code on slide 18 uses the more common name **VAD** (voice activity detection) for the same thing. |
| 29 | "Quantum may be the future" | An opinion about the future, not an established fact; current spoken LLMs are trained on GPUs. |

The deck has no hyperlink annotations; the only URL printed on a slide (slide 14, `https://poloclub.github.io/transformer-explainer/`) works.

---

## 22. Real-World Case Studies 🟢

### Case 1: ChatGPT Voice Mode, from cascade to end-to-end (OpenAI, 2024)

OpenAI's announcement of GPT-4o describes the earlier Voice Mode as **"a pipeline of three separate models"**: one transcribes audio to text, GPT-3.5 or GPT-4 writes a text reply, a third converts the text to audio. Average latencies were **2.8 s** (GPT-3.5) and **5.4 s** (GPT-4), and the main model "can't directly observe tone, multiple speakers, or background noises, and it can't output laughter, singing, or express emotion." GPT-4o was trained as **one model end-to-end** across text, vision and audio and responds to audio in **as little as 232 ms, with an average of 320 ms**. This one product shows all three drawbacks of slide 19 and §11.3, and the fix of slide 29.

### Case 2: Moshi, a full-duplex spoken LLM (Kyutai, 2024)

The Moshi paper starts from the same complaint as slide 19: pipelines of VAD, ASR, text dialogue and TTS have "a latency of several seconds", lose non-linguistic information, and need strict speaker turns. Moshi instead generates speech as tokens of a neural audio codec (Mimi: 12.5 frames per second, 8 codebooks of 2,048 entries, 1.1 kbps), models the user's and its own speech as parallel streams, and first predicts time-aligned text tokens as an "inner monologue". Reported latency: **160 ms in theory, 200 ms in practice**, inside the range of human turn-taking gaps. It starts from a text LLM backbone, the "start with a text LLM" idea of slide 20.

### Case 3: Whisper hallucinations (Koenecke et al., FAccT 2024)

"Careless Whisper" evaluated OpenAI's Whisper and found that roughly **1%** of transcriptions contained entire hallucinated phrases or sentences, **38%** of which contained explicit harms (violence, false associations, false authority). Hallucinations were more frequent for speakers with aphasia, who have longer non-vocal pauses. For a cascaded assistant (like the slide-18 demo, which uses Whisper), invented text at stage 1 becomes a confident wrong answer at stage 2: error propagation with real consequences in health care.

### Case 4: Code-switching ASR for Indian languages (MUCS 2021)

The Multilingual and Code-Switching ASR challenge (Diwan et al., 2021) released about **600 hours** of transcribed speech in seven Indian languages: Hindi, Marathi, Odia, Tamil, Telugu and Gujarati for the multilingual task, plus Hindi–English and Bengali–English code-switched sets (Bengali appears only in code-switched form). Baseline WERs were **30.73%** (multilingual) and **32.45%** (code-switching). Feed such a transcript into a cascade and roughly one word in three reaching the LLM is wrong, which is the slide-27 challenge in numbers.

### Case 5: Audio Flamingo 3 (NVIDIA, 2025)

The model on slide 25. Trained only on open-source audio data, it reports state-of-the-art results on over 20 audio understanding and reasoning benchmarks, handles audio up to 10 minutes long, multi-turn multi-audio chat and voice-to-voice interaction, and follows the adapter recipe of slide 24 in its first training stage (§16).

---

## 23. ⚠️ Common Confusions

| Confusion | Clarification |
|---|---|
| "A spoken LLM is just ASR + ChatGPT + TTS." | That is one design (the cascade). Adapter-based and end-to-end designs feed speech information to the model without a transcript in the middle. |
| "VCTK is a TTS model." | VCTK is a **dataset** of English speakers; VITS is the model (slide 18). |
| "Flamingo 3 on slide 25 is DeepMind's Flamingo." | It is NVIDIA's **Audio** Flamingo 3; DeepMind's Flamingo (2022) is a vision-language model. |
| "Speech tokens are like words." | A speech token covers 10–80 ms of sound; many tokens make one phoneme, and a token may also encode speaker or pitch (the K = 8 result of §13.3). |
| "More clusters always give better speech tokens." | More clusters keep more detail but split the same sound across speakers (completeness fell from 0.922 at K = 4 to 0.507 at K = 16 in the toy). The right K depends on the task (GSLM found that which of 50, 100 or 200 units works best depends on the task and the encoder). |
| "Frozen means the model is not used." | A frozen model still runs on every input; only its parameters are not updated during training. |
| "The adapter is a big part of the model." | It is tiny: one 1280 → 3584 linear layer is 0.0656% of a 7B LLM. |
| "Streaming removes latency." | Streaming hides the time the LLM and TTS take for the *rest* of the answer; waiting for end of speech, ASR and the LLM's first token still add up. |
| "Low WER means the assistant understands." | The toy shows intent can survive high WER, and real ASR can have low average WER but hallucinate whole sentences on 1% of inputs. WER measures transcription, not understanding. |
| "End-to-end is always better." | It is faster and more expressive but costs much more data and compute, and is harder to debug and control (§17). |
| "SAD and VAD are different things." | Same task, two names: deciding which frames contain speech. |

---

## 24. 🎯 Exam / Interview Questions

<details>
<summary><b>Q1.</b> Draw the cascaded spoken LLM and map each block to a human organ.</summary>

Speech → ASR (ear: hears and recognises words) → text LLM (brain: understands and composes a reply) → TTS (mouth: speaks) → speech. Slides 6 and 17.

</details>

<details>
<summary><b>Q2.</b> Give the two drawbacks of the cascade named on slide 19, and one more.</summary>

(1) **Error propagation:** ASR mistakes are passed to the LLM, which cannot recover them because it never hears the audio. (2) **Added delay:** each stage waits for the previous one, so latencies add. (3) **Information loss:** tone, emotion, speaker identity and background sounds are discarded when speech becomes plain text.

</details>

<details>
<summary><b>Q3.</b> Why can't we use BPE directly on speech?</summary>

BPE merges frequent neighbouring symbols from a **finite alphabet** (bytes). Speech is a continuous signal with no alphabet: no two recordings of a word are identical. It must first be discretised (frames → features → k-means or a codec quantiser) to get symbols; only then can frequency-based merging or language modelling be applied.

</details>

<details>
<summary><b>Q4.</b> Explain the roles of the speech encoder, adapter and LLM on slide 24, and which are trained.</summary>

The **encoder** turns audio into a sequence of vectors. The **adapter** maps those vectors into the LLM's embedding space (and often shortens the sequence). The **LLM** reads them together with the text instruction and generates text. In the basic recipe only the adapter is trained (🔥); the LLM is frozen (❄️), and usually the encoder too at first.

</details>

<details>
<summary><b>Q5.</b> What is the difference between self-attention and cross-attention?</summary>

In **self-attention** the queries, keys and values all come from the same sequence, so each token gathers information from the other tokens of its own sequence. In **cross-attention** the queries come from one sequence (e.g. the text decoder) and the keys and values from another (e.g. the audio encoder's outputs), so one sequence "listens" to the other. Whisper's decoder uses cross-attention into the audio encoder.

</details>

<details>
<summary><b>Q6.</b> What does "autoregressive" mean, and why does it matter for latency?</summary>

The model generates one token, appends it to its input, and runs again for the next. A reply of $`n`$ tokens needs $`n`$ steps, so long replies take longer. Streaming systems start speaking after the first few tokens instead of waiting for all $`n`$.

</details>

<details>
<summary><b>Q7.</b> Define WER and compute it for reference "call the nurse now", hypothesis "call a nurse".</summary>

$`\text{WER} = (S + D + I)/N`$. One substitution (the → a), one deletion (now), no insertions, $`N = 4`$: WER = 2/4 = 50%.

</details>

<details>
<summary><b>Q8.</b> List the input challenges for a spoken LLM.</summary>

Detecting when speech starts and ends (SAD/VAD); background speech from other speakers or languages, which can make the LLM respond to the wrong content or hallucinate; identifying or separating speakers and languages; enhancing noisy or reverberant speech (slide 26).

</details>

<details>
<summary><b>Q9.</b> When would you still choose a cascade over an end-to-end model?</summary>

When you must build quickly from available parts, have little speech training data, need to inspect and log the transcript (audits in health care or banking), or want to swap a component (a better ASR for a new language) without retraining everything.

</details>

<details>
<summary><b>Q10.</b> Why do spoken LLMs need "more data and more computation" than text LLMs?</summary>

Speech varies far more than text (speakers, accents, emotions, noise), so more data is needed to cover the variation; and speech sequences are much longer (50 units per second vs about 3–4 text tokens per second), so each training example costs more computation.

</details>

---

## 25. 📝 Practice Problems

25 problems: 🟢 basic · 🟡 exam-standard · 🔴 beyond the slides. Every number was computed in Python (see the notebook for the toy experiments).

<details>
<summary><b>P1 🟢 (MCQ).</b> In the Zue & Glass pipeline (slide 3), which module converts the recognised words into a semantic frame? (a) Dialogue manager (b) Language understanding (c) Language generation (d) Discourse context</summary>

**(b) Language understanding.** It turns words into a meaning (the semantic frame with slots). The dialogue manager then decides what to do with it; language generation writes the reply; discourse context remembers previous turns.

</details>

<details>
<summary><b>P2 🟢 (MCQ).</b> In the "human analogous" cascade, the brain corresponds to: (a) ASR (b) TTS (c) Text LLM (d) VAD</summary>

**(c) Text LLM.** Ear = ASR, brain = text LLM, mouth = TTS (slides 6 and 17).

</details>

<details>
<summary><b>P3 🟢 (numerical).</b> A cascade waits 0.3 s of silence, then ASR takes 0.35 s, the LLM 1.1 s and TTS 0.45 s, with no overlap. What is the response latency?</summary>

Latencies add: $`0.3 + 0.35 + 1.1 + 0.45 = 2.2`$ s. That is 22 times the 100 ms median human gap between turns.

</details>

<details>
<summary><b>P4 🟢 (numerical).</b> ASR is right 92% of the time, the LLM 90% given correct text, TTS 97%. Assuming independence, how often is the whole cascade right?</summary>

$`0.92 \times 0.90 \times 0.97 = 0.80316`$, about 80.3%: roughly one failure in five, though each part alone fails at most one time in ten.

</details>

<details>
<summary><b>P5 🟢 (numerical).</b> At WER 5%, 10% and 20% (substitution errors, independent per word), what is the probability that an 8-word command is transcribed perfectly?</summary>

$`0.95^{8} = 0.6634`$; $`0.90^{8} = 0.4305`$; $`0.80^{8} = 0.1678`$. Even a "good" 5% WER leaves one command in three with at least one error.

</details>

<details>
<summary><b>P6 🟡 (numerical).</b> Compute the WER for reference "book an appointment for tomorrow" and hypothesis "book an apartment for to morrow".</summary>

Alignment: book ✓, an ✓, appointment → apartment (S), for ✓, tomorrow → to (S), + morrow (I). $`S = 2`$, $`D = 0`$, $`I = 1`$, $`N = 5`$. WER $`= 3/5 = 0.6`$ = 60%. (The minimum word edit distance is 3.) Note that "apartment" would send a booking LLM in a completely wrong direction.

</details>

<details>
<summary><b>P7 🟢 (short).</b> Slide 12 turns 7 bytes into the tokens 31, 42, 31. Explain why 31 appears twice, and why the merges depend on "a given dataset".</summary>

The byte pair blue + green appears at the start and at the end, and BPE has merged that pair into one vocabulary entry with ID 31, so both occurrences get 31. Pink + grey + yellow were merged into entry 42. BPE learns its merges by counting which pairs are most frequent in a **training dataset**; a different dataset gives different counts, so different merges and a different vocabulary.

</details>

<details>
<summary><b>P8 🟡 (numerical).</b> Logits for three tokens are (2, 1, 0). Compute the softmax probabilities at T = 1, T = 0.5 and T = 2.</summary>

$`T = 1`$: $`e^{2}, e^{1}, e^{0} = 7.389, 2.718, 1`$, sum 11.107 → **(0.6652, 0.2447, 0.0900)**.

$`T = 0.5`$: logits become (4, 2, 0): $`e^{4} = 54.598`$, $`e^{2} = 7.389`$, $`e^{0} = 1`$, sum 62.987 → **(0.8668, 0.1173, 0.0159)**.

$`T = 2`$: logits become (1, 0.5, 0): $`2.718, 1.649, 1`$, sum 5.367 → **(0.5065, 0.3072, 0.1863)**.

Lower T sharpens, higher T flattens.

</details>

<details>
<summary><b>P9 🟢 (short).</b> With top-k sampling, k = 2, and the T = 1 probabilities of P8, what are the sampling probabilities?</summary>

Keep the top two (0.6652, 0.2447), sum 0.9100 (to 4 decimals), re-normalise: $`0.6652/0.9100 = 0.7311`$ and $`0.2447/0.9100 = 0.2689`$ (computed from the unrounded probabilities; equivalently $`e^{2}/(e^{2}+e^{1}) = 7.389/10.107 = 0.7311`$). The third token can no longer be chosen.

</details>

<details>
<summary><b>P10 🟢 (numerical).</b> A frame is 25 ms long with a 10 ms hop at 16 kHz. How many samples per frame and per hop? How many frames in 2 seconds (ignore the edge)?</summary>

Frame: $`0.025 \times 16000 = 400`$ samples. Hop: $`0.010 \times 16000 = 160`$ samples. Frames per second: $`1/0.010 = 100`$, so about 200 in 2 s. (Exactly, frames that fit fully: $`\lfloor (32000 - 400)/160 \rfloor + 1 = 198`$.)

</details>

<details>
<summary><b>P11 🟢 (numerical).</b> Cluster centres (1, 1), (4, 2), (2, 5) with IDs 0, 1, 2. Tokenise the frames (3, 2), (1, 2) and (2, 4).</summary>

(3, 2): squared distances 5, 1, 10 → **1**.
(1, 2): $`(0)^2 + 1^2 = 1`$; $`3^2 + 0^2 = 9`$; $`1^2 + 3^2 = 10`$ → **0**.
(2, 4): $`1 + 9 = 10`$; $`4 + 4 = 8`$; $`0 + 1 = 1`$ → **2**.
Token sequence: 1, 0, 2.

</details>

<details>
<summary><b>P12 🟢 (short).</b> De-duplicate the token sequence 5 5 5 12 12 7 7 7 7 5. By what factor does the length shrink?</summary>

Collapse runs: **5 12 7 5**. Length 10 → 4, a factor of 2.5. The final 5 stays because it is a new run (the sound came back after 7).

</details>

<details>
<summary><b>P13 🟡 (numerical).</b> Compute the bit rate of discrete units at 50 Hz with K = 50, K = 100 and K = 500. Compare with raw 16-bit, 16 kHz audio.</summary>

$`R = f \log_2 K`$: $`50 \times 5.644 = 282.2`$ bits/s; $`50 \times 6.644 = 332.2`$ bits/s; $`50 \times 8.966 = 448.3`$ bits/s. Raw audio: $`16000 \times 16 = 256{,}000`$ bits/s, which is 571 times the K = 500 rate. Units throw away most of the detail needed to reproduce the exact sound, keeping mostly *what* was said.

</details>

<details>
<summary><b>P14 🟡 (numerical).</b> Mimi encodes 24 kHz audio with downsampling strides 4, 5, 6, 8 and a final stride 2. Find its frame rate, its bit rate with 8 codebooks of 2,048 entries, and the number of tokens in 5 minutes.</summary>

Total stride $`4 \times 5 \times 6 \times 8 \times 2 = 1920`$, so $`24000/1920 = 12.5`$ frames/s. Each codebook entry carries $`\log_2 2048 = 11`$ bits: $`12.5 \times 8 \times 11 = 1100`$ bits/s = 1.1 kbps. Tokens per second $`= 12.5 \times 8 = 100`$; in 300 s: **30,000** tokens (the figure in the Moshi paper).

</details>

<details>
<summary><b>P15 🟡 (numerical).</b> Whisper's encoder gives 50 vectors per second; Audio Flamingo 3 pools with stride 2. How many vectors reach the LLM for a 2.5-minute clip and for a 10-minute clip?</summary>

25 vectors per second after pooling. 2.5 min = 150 s → $`150 \times 25 = 3750`$. 10 min = 600 s → $`600 \times 25 = 15{,}000`$. Compare: 10 minutes of speech at 3–4 text tokens per second is 1,800–2,400 text tokens.

</details>

<details>
<summary><b>P16 🟡 (numerical).</b> Count the parameters of (a) a linear adapter 1024 → 4096; (b) a two-layer MLP adapter 1280 → 3584 → 3584 (with biases).</summary>

(a) $`1024 \times 4096 + 4096 = 4{,}194{,}304 + 4{,}096 = 4{,}198{,}400`$.
(b) Layer 1: $`1280 \times 3584 + 3584 = 4{,}591{,}104`$. Layer 2: $`3584 \times 3584 + 3584 = 12{,}845{,}056 + 3{,}584 = 12{,}848{,}640`$. Total **17,439,744**, still only 0.25% of a 7B LLM.

</details>

<details>
<summary><b>P17 🟢 (short).</b> On slide 24, what do the flame and snowflake icons mean, and why freeze the LLM?</summary>

🔥 = trainable (updated during training), ❄️ = frozen (fixed). Freezing the LLM saves compute (millions instead of billions of trainable parameters), protects its text knowledge from being overwritten (catastrophic forgetting), and needs less paired speech-text data.

</details>

<details>
<summary><b>P18 🟡 (numerical).</b> Non-streaming: wait 0.3 s, ASR 0.5 s, LLM writes 20 tokens at 0.08 s each, TTS of the whole reply 0.8 s. Streaming: TTS starts after the first 5 tokens and needs 0.2 s for its first audio chunk. Compute both times to first audio.</summary>

Non-streaming: $`0.3 + 0.5 + 20 \times 0.08 + 0.8 = 0.3 + 0.5 + 1.6 + 0.8 = 3.2`$ s.
Streaming: $`0.3 + 0.5 + 5 \times 0.08 + 0.2 = 0.3 + 0.5 + 0.4 + 0.2 = 1.4`$ s. Streaming saves 1.8 s, but 0.8 s of waiting and ASR remains.

</details>

<details>
<summary><b>P19 🟡 (numerical).</b> Three independent stages have latency standard deviations 0.1 s, 0.2 s and 0.3 s. What is the standard deviation of the total?</summary>

Variances add: $`0.01 + 0.04 + 0.09 = 0.14`$; standard deviation $`= \sqrt{0.14} = 0.374`$ s. Larger than any single stage's, so a cascade is also less **predictable**.

</details>

<details>
<summary><b>P20 🟡 (numerical).</b> Frame energies (dB), 10 ms each: −62, −60, −31, −25, −28, −58, −61, −27, −26, −63. Threshold −45 dB. Which frames are speech? If the system needs 100 ms of silence to end a turn, when can it decide the user has finished?</summary>

Speech frames: 3, 4, 5, 8, 9 (above −45). The 2-frame (20 ms) gap after frame 5 is shorter than 100 ms, so it is a pause within the turn. The last speech frame ends at 90 ms; the system must observe silence until 90 + 100 = **190 ms** before ending the turn (it needs more audio than these 10 frames to decide). That 100 ms wait adds directly to latency.

</details>

<details>
<summary><b>P21 🟡 (short).</b> In the toy experiment, at WER 0.30 only 13.5% of transcripts were perfect, yet intent accuracy was 90.8%. Explain, and say what this means for a real assistant.</summary>

The classifier relies on a few key words ("ambulance", "cancel", "remind"); most corrupted words are not key words, and the remaining words still point to the right intent. In a real assistant, many ASR errors are harmless, but an error on the crucial word (a drug name, a dose, a date) changes the meaning completely, so average WER alone does not tell you whether the system is safe.

</details>

<details>
<summary><b>P22 🔴 (short).</b> In the k-means toy, K = 8 gave tokens that split /u/ and /i/ by the voice's pitch. Is that good or bad for a spoken LLM?</summary>

It depends on the task. For understanding *what* was said, splitting a sound by speaker is bad: the LM sees two "words" for one sound and needs more data. For tasks about *how* or *who* (speaker identity, emotion, regenerating the same voice), keeping that information is good. This is why systems use both **semantic** units (HuBERT-style) and **acoustic** codec tokens (Mimi, EnCodec).

</details>

<details>
<summary><b>P23 🟢 (short).</b> Name the three parts of the slide-18 demo and correct the TTS entry.</summary>

ASR: Whisper. LLM: Phi-2 quantised to 4 bits (phi-2.Q4). TTS: VITS, trained on the VCTK multi-speaker dataset; VCTK is the data, not a model.

</details>

<details>
<summary><b>P24 🟡 (numerical).</b> Phi-2 has 2.7 billion parameters. Compare its storage at 16 bits and at exactly 4 bits per parameter.</summary>

16 bits = 2 bytes: $`2.7 \times 10^{9} \times 2 = 5.4 \times 10^{9}`$ bytes = 5.4 GB. 4 bits = 0.5 bytes: $`2.7 \times 10^{9} \times 0.5 = 1.35 \times 10^{9}`$ bytes = 1.35 GB, a factor of 4 smaller, which is why the demo can run on a laptop.

</details>

<details>
<summary><b>P25 🔴 (long).</b> A hospital wants a Kannada–English voice assistant for patients by phone. Compare a cascade with an adapter-based design and recommend one.</summary>

**Cascade** (Kannada/English ASR → text LLM → TTS): quick to build from existing parts, transcripts can be logged and audited (important for medical safety), and each part can be replaced. But code-switching (slide 27) is hard for ASR, ASR errors on drug names propagate, latency adds up over a phone line, and the LLM cannot hear distress in the voice (slide 28, empathy).

**Adapter-based** (speech encoder → adapter → LLM, plus streaming TTS): the LLM receives acoustic information (emotion, hesitation), there is no single hard transcript decision, and only the adapter needs training first. But it needs paired Kannada–English speech–text data, is harder to audit, and still needs TTS.

**Recommendation:** start with a cascade, with a strong VAD, a code-switching-capable ASR, transcript logging and confirmation of critical items ("Did you say paracetamol, 500 mg?"), because safety and auditability matter most. Collect consented call data, then move to an adapter-based model once enough paired data exists, keeping a transcript side-channel for audits.

</details>

---

## 26. 🧾 Cheat Sheet

**Three designs**

| | Path | + | − |
|---|---|---|---|
| Cascade | speech → ASR → text LLM → TTS → speech | easy, modular, inspectable | errors propagate, delays add, tone lost |
| Encoder + adapter | speech → encoder → adapter (🔥) → LLM (❄️) → text (→ TTS) | LLM hears acoustics; cheap to train | needs paired data; TTS still separate |
| End-to-end | speech tokens → one model → speech tokens | lowest latency, expressive, full-duplex possible | huge data and compute; hard to debug |

**Formulas**

| Quantity | Formula |
|---|---|
| Word error rate | $`\text{WER} = (S + D + I)/N`$ |
| Softmax with temperature | $`p_i = e^{z_i/T} / \sum_j e^{z_j/T}`$ |
| Cascade accuracy (independent) | $`p_1 \times p_2 \times p_3`$ |
| Cascade latency (no overlap) | $`T_{\text{VAD}} + T_{\text{ASR}} + T_{\text{LLM}} + T_{\text{TTS}}`$ |
| Speech token | $`z_t = \arg\min_k \lVert \mathbf{x}_t - \boldsymbol{\mu}_k \rVert^2`$ |
| Token bit rate | $`R = f \log_2 K`$ |
| Linear adapter size | $`d_{\text{enc}} \times d_{\text{LLM}} + d_{\text{LLM}}`$ |

**Numbers worth remembering** (all sourced in the note)

| | |
|---|---|
| Human turn gap | mode 0–200 ms in each of 10 languages, median 100 ms |
| ChatGPT old Voice Mode (cascade) | 2.8 s (GPT-3.5), 5.4 s (GPT-4) average |
| GPT-4o (end-to-end) | 232 ms minimum, 320 ms average |
| Moshi | 160 ms theoretical, 200 ms practical |
| Whisper | 680,000 h training audio; 50 encoder vectors/s; Large width 1,280 |
| HuBERT | 50 units/s; k-means with 100, then 500 clusters |
| Mimi | 12.5 Hz × 8 codebooks × 2,048 entries = 1.1 kbps |
| Text | about 3–4 tokens per second of speech |

**Slide 26–28 challenges in one line:** know when speech starts/ends (VAD), ignore background speakers, detect speaker and language, clean the audio; understand code-switching, emotion, accent and voice characteristics; reply with empathy and without delay.

```python
# minimal speech tokenizer: frames -> log-mel features -> k-means IDs -> collapse repeats
import numpy as np
from sklearn.cluster import KMeans
def tokenize(feats, km):                  # feats: (n_frames, n_features)
    ids = km.predict(feats)
    return [int(t) for i, t in enumerate(ids) if i == 0 or t != ids[i - 1]]
# km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(training_frames)
```

---

## 27. 📚 Go Deeper: Curated Links

**Papers cited on the slides**

* Zue & Glass, ["Conversational interfaces: advances and challenges"](https://doi.org/10.1109/5.880078), *Proceedings of the IEEE* 88(8), 1166–1180 (2000): slide 3's pipeline.
* Schöbel, Schmitt, Benner, Saqr, Janson & Leimeister, ["Charting the evolution and future of conversational agents: a research agenda along five waves and new frontiers"](https://doi.org/10.1007/s10796-023-10375-9), *Information Systems Frontiers* 26(2), 729–754 (2024, open access): slide 4's five waves.
* Zhao et al., ["A Survey of Large Language Models"](https://arxiv.org/abs/2303.18223) (2023): source of slide 9's figure (Fig. 2).
* Vaswani et al., ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) (2017): slide 13.
* [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) (slide 14) and its paper, Cho et al., ["Transformer Explainer: Learning LLM Transformers with Interactive Visual Explanation and Experimentation"](https://arxiv.org/abs/2408.04619) (2024).
* Goel et al., ["Audio Flamingo 3: Advancing Audio Intelligence with Fully Open Large Audio Language Models"](https://arxiv.org/abs/2507.08128) (2025) and [code](https://github.com/NVIDIA/audio-flamingo): slide 25.

**The class demo's parts (slide 18)**

* Radford et al., ["Robust Speech Recognition via Large-Scale Weak Supervision"](https://arxiv.org/abs/2212.04356) (Whisper, 2022) and [openai/whisper](https://github.com/openai/whisper).
* Kim, Kong & Son, ["Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech"](https://arxiv.org/abs/2106.06103) (VITS, 2021) and [jaywalnut310/vits](https://github.com/jaywalnut310/vits).
* [microsoft/phi-2](https://huggingface.co/microsoft/phi-2) model card and the [quantised GGUF files](https://huggingface.co/TheBloke/phi-2-GGUF) (Q4 variants).

**Tokens and the transformer**

* Sennrich, Haddow & Birch, ["Neural Machine Translation of Rare Words with Subword Units"](https://arxiv.org/abs/1508.07909) (BPE, 2016).
* Jay Alammar, ["The Illustrated Transformer"](https://jalammar.github.io/illustrated-transformer/).
* 3Blue1Brown, ["Transformers, the tech behind LLMs | Deep Learning Chapter 5"](https://www.youtube.com/watch?v=wjZofJX0v4M) (video).
* Andrej Karpathy, ["[1hr Talk] Intro to Large Language Models"](https://www.youtube.com/watch?v=zjkBMFhNj_g) (video).
* Jurafsky & Martin, [*Speech and Language Processing*](https://web.stanford.edu/~jurafsky/slp3/) (3rd ed. draft, free): chapters on LLMs, transformers, ASR and TTS.

**Speech tokens and encoders (🔴)**

* Baevski et al., ["wav2vec 2.0"](https://arxiv.org/abs/2006.11477) (2020); Hsu et al., ["HuBERT"](https://arxiv.org/abs/2106.07447) (2021).
* Lakhotia et al., ["Generative Spoken Language Modeling from Raw Audio"](https://arxiv.org/abs/2102.01192) (GSLM, 2021).
* Zeghidour et al., ["SoundStream: An End-to-End Neural Audio Codec"](https://arxiv.org/abs/2107.03312) (2021); Défossez et al., ["High Fidelity Neural Audio Compression"](https://arxiv.org/abs/2210.13438) (EnCodec, 2022); Borsos et al., ["AudioLM"](https://arxiv.org/abs/2209.03143) (2022).

**Spoken and audio LLMs (🔴)**

* Tang et al., ["SALMONN"](https://arxiv.org/abs/2310.13289) (2023); Chu et al., ["Qwen-Audio"](https://arxiv.org/abs/2311.07919) (2023); Zhang et al., ["SpeechGPT"](https://arxiv.org/abs/2305.11000) (2023).
* Défossez et al., ["Moshi: a speech-text foundation model for real-time dialogue"](https://arxiv.org/abs/2410.00037) (2024) and [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi).
* OpenAI, ["Hello GPT-4o"](https://openai.com/index/hello-gpt-4o/) (2024): the cascade-to-end-to-end story with latency numbers.
* Hu et al., ["LoRA: Low-Rank Adaptation of Large Language Models"](https://arxiv.org/abs/2106.09685) (2021).
* Alayrac et al., ["Flamingo: a Visual Language Model for Few-Shot Learning"](https://arxiv.org/abs/2204.14198) (2022): the vision model that Audio Flamingo is named after.
* Surveys: ["WavChat: A Survey of Spoken Dialogue Models"](https://arxiv.org/abs/2411.13577) (2024); ["Recent Advances in Speech Language Models: A Survey"](https://arxiv.org/abs/2410.03751) (2024); ["On The Landscape of Spoken Language Models: A Comprehensive Survey"](https://arxiv.org/abs/2504.08528) (2025).

**Challenges (slides 26–28)**

* Stivers et al., ["Universals and cultural variation in turn-taking in conversation"](https://pmc.ncbi.nlm.nih.gov/articles/PMC2705608/), *PNAS* (2009): human response gaps.
* Koenecke et al., ["Careless Whisper: Speech-to-Text Hallucination Harms"](https://arxiv.org/abs/2402.08021) (FAccT 2024).
* Diwan et al., ["Multilingual and code-switching ASR challenges for low resource Indian languages"](https://arxiv.org/abs/2104.00235) (MUCS 2021).
* [Silero VAD](https://github.com/snakers4/silero-vad): an open-source neural voice activity detector.

---

⬅️ [06 · Speech Processing: Motivation, Applications and Speech Production](06-Speech-Processing-Motivation-and-Production.md) · [SNLP Index](README.md) · ➡️ [08 · Speech Acquisition and the Nature of the Speech Signal](08-Speech-Acquisition-and-Signal-Nature.md)
