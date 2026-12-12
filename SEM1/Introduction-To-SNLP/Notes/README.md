# Introduction to Speech & Natural Language Processing

> Dr. Krishnendu Ghosh (NLP) · Dr. Jagabandhu Mishra (speech) · IIIT Dharwad · Semester 1 · 1-credit elective

## Notes

| # | Topic | Lecture | Notebook |
|:-:|:--|:--|:--|
| 01 | [What is SNLP? The Information Layers of Language](01-Information-Layers-of-SNLP.md) | Lectures 0–1 | [deep dive](code/01_language_layers_deep_dive.ipynb) |
| 02 | [Lexical Processing, Part 1](02-Lexical-Processing-Part-1.md) | Lecture 2 · 30 Sep | [deep dive](code/02_lexical_deep_dive.ipynb) |
| 03 | [Lexical Processing, Part 2: Minimum Edit Distance](03-Minimum-Edit-Distance.md) | Lecture 3 | [deep dive](code/03_edit_distance_deep_dive.ipynb) |
| 04 | [Syntactic Processing: Constituency & Dependency Parsing](04-Syntactic-Processing-Parsing.md) | Lecture 4 | [deep dive](code/04_parsing_deep_dive.ipynb) |
| 05 | [Semantic Processing: Word Senses, WordNet & Word Similarity](05-Semantic-Processing.md) | Lecture 5 | [deep dive](code/05_semantic_deep_dive.ipynb) |
| 06 | [Speech Processing: Motivation, Applications & Speech Production](06-Speech-Processing-Motivation-and-Production.md) | Speech Lecture 1 (`1_Intro_SNLP`, `3_intro_SNLP`) | [deep dive](code/06_speech_production_deep_dive.ipynb) |
| 07 | [Designing Spoken LLMs](07-Designing-Spoken-LLMs.md) | Speech Lecture 2 (`Lecture 7.pdf`) | [deep dive](code/07_spoken_llm_deep_dive.ipynb) |
| 08 | [Speech Acquisition & the Nature of the Speech Signal](08-Speech-Acquisition-and-Signal-Nature.md) | Speech Lecture 4 (`4_intro_SNLP`) | [deep dive](code/08_speech_acquisition_deep_dive.ipynb) |
| 09 | [Speech Feature Extraction: Spectrograms, Mel Scale & MFCC](09-Speech-Feature-Extraction.md) | Speech Lecture 5 (`5_intro_SNLP`) | [deep dive](code/09_feature_extraction_deep_dive.ipynb) |

Each note has worked examples, a bank of practice problems with full solutions, and a cheat sheet. Notes 01–02 also have real-world case studies; Notes 03–04 walk through every slide example step by step (DP tables, the CKY chart, the arc-eager trace). Notes 05–09 are written for complete beginners: intuition first, every symbol defined, every slide explained (including the picture-only ones), and every number computed in the notebooks (the MFCC pipeline in Note 09 is built from scratch and matches librosa).

**Class examples notebook:** [lexical processing, hands-on](code/lexical_processing_hands_on.ipynb) covers types & tokens, Heaps' law, stemming vs lemmatization, a toy morphological parser, sentence segmentation, tokenizer comparison, BPE from scratch, an ambiguous parse tree and word senses.

**Coming up:** n-grams · Word2Vec, GloVe · ASR & TTS · POS & NER

## Assessment

| Component | Weight | Date |
|:--|--:|:--|
| Quizzes (12) | 36% | after each lecture |
| Theoretical assignment 1 | 12% | 14 Oct |
| Theoretical assignment 2 | 12% | 9 Dec |
| Project formulation | 20% | presentation 23 Dec |
| Attendance | 20% | — |

## Worth knowing about the slide examples

- *"The cat chased the cat"* has 3 types only after lower-casing; case-sensitive, it has 4.
- WordNet lemmatizes *better* → *good*, but keeps *best* as *best*.
- The single Porter rule ATIONAL → ATE gives *relate*; the full Porter stemmer then drops the final *e* (step 5a), giving *relat*.
- The CKY chart writes `V → tanks 0.1`, but the grammar (and the chart's own VP → V 0.03) use **0.3**.
- *people fish with rods* only parses because of the rule `NP → e` (an empty object NP).
- On the *Adding Backtrace* slide, LEFT and DOWN are swapped: coming from the left is an **insertion**, from below a **deletion**.
- The slides call the substitution-cost-2 version "Levenshtein"; most libraries use cost 1 under that name, so say which costs you use.
- **Semantics (Note 05):** the *pathlen* bullet "ranges from 0 to 1" belongs to sim_path; the IC tree shows P(entity) = 0.395 although P(root) should be 1 (the figure comes from Lin 1998, which used an older WordNet); Lin's formula is missing a parenthesis; slide 38 computes cosines from raw counts although slide 37 says PPMI.
- **Speech production (Note 06):** the speech-chain figure is originally from Denes & Pinson, *The Speech Chain* (1963); the IIT Madras common-label-set link on the production deck is dead (the note gives working sources).
- **Spoken LLMs (Note 07):** "Flamingo 3" is NVIDIA's *Audio* Flamingo 3; VCTK is a dataset and VITS is the model.
- **Speech acquisition (Note 08):** only the *magnitude* of the Fourier transform of a real signal is even; the slide titled "Sampled at 44.1 kHz" also shows 16 and 8 kHz; the standard music rates are 44.1 and 48 kHz.
- **Feature extraction (Note 09):** the STFT formula on slide 13 has no window, reuses n for two things and has the wrong exponent sign; the Fourier pair on slide 18 is missing j and integrates over the wrong variable; the block labelled "Inverse DCT" is the ordinary DCT-II.

## Textbooks

Jurafsky & Martin, [*Speech and Language Processing*](https://web.stanford.edu/~jurafsky/slp3/) (3rd ed., free) · Bird, Klein & Loper, [*Natural Language Processing with Python*](https://www.nltk.org/book/) · Benesty et al., *Springer Handbook of Speech Processing*
