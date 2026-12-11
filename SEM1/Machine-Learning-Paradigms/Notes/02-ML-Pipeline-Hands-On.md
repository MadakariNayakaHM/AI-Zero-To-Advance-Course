# 02 · The ML Pipeline, Hands-On (Sentiment Demo + Iris)

> **Course:** Machine Learning Paradigms (DS602) · Dr. Sunil Saumya · IIIT Dharwad
>
> **Lecture:** 3 October 2026 (Week 1, 1 h 18 min)
>
> **Sources:** the Oct 3 class transcript; the two Colab notebooks run in class, the [sentiment demo](https://colab.research.google.com/drive/15KHj6RVI4O_5LmLipq5fGQdak7nnjVbK) (linked from slides 13–17 of the introduction deck) and the [iris demo "Demo-Supervised Learning"](https://colab.research.google.com/drive/1m3W-ctbfzRUzl4mytiyAAhCMCkNSVNge) (linked from slide 5 of the regression deck); slides 1–5 of `MLP_Unit_1_Supervised_Learning_Regression.pdf` (supervised learning definition). The rest of that deck is [Note 03](03-Supervised-Learning-Regression.md).
>
> **Status:** Sections 2–14 follow the class. The class ran the sentiment demo first (Sections 2–9), then went to the slides (Section 10), then the iris demo (Section 11) and set the homework (Section 14). Questions asked in class are answered where their topic is, so two sections sit out of time order: the fine-tuning question (Section 13) was asked at 00:55, in the Q&A after the sentiment demo, and the seed question (Section 12) came after the homework was set. The [timeline](#11-what-happened-in-class-timeline) shows where each moment went. Sections 15–20 explain the theory behind what the demo used without explaining (logistic regression, metrics, ROC, cross-validation, scaling, TF-IDF); they are tagged 🟡/🔴 because they go beyond this lecture, and later notes (04, 05) link to them.
>
> **Written for beginners.** No machine learning or statistics is assumed. Each idea starts with an everyday picture, then the formula (every symbol explained), then a small example worked by hand, then where it is used in practice. [Section 1.2](#12-background-you-need-one-line-refreshers) has one-line refreshers on the maths used.
>
> **Notebooks:** [`code/02_ml_pipeline_hands_on.ipynb`](code/02_ml_pipeline_hands_on.ipynb) re-creates both class demos and solves the `load_digits` homework. [`code/02_pipeline_deep_dive.ipynb`](code/02_pipeline_deep_dive.ipynb) runs the same pipeline on 2,000 real movie reviews (TF-IDF, cross-validation, ROC/PR, thresholds, leakage, logistic regression from scratch); see [Section 22](#22-deep-dive-notebook-real-sentiment-classification-).
>
> **Figures:** [`code/figures_02_beginner.py`](code/figures_02_beginner.py) (class-demo boundary, Pearson examples, iris t-SNE, k-fold) and [`code/figures_02.py`](code/figures_02.py) (sigmoid/loss, threshold/ROC/PR). Every number in this note was checked in Python (scikit-learn 1.9.0, NLTK 3.10); both notebooks were re-executed and reproduce their saved outputs exactly.
>
> **Difficulty tags:** 🟢 core / shown in class · 🟡 needs practice / exam-standard · 🔴 beyond the lecture
>
> ⚠️ **Corrections:** a few things said or shown in class need fixing (the confusion-matrix cell names, how the tokenizer splits text, which noun tags are counted, what the Pearson example showed, the seed analogy, whether `.values` is required, mislabelled plot axes, and scaling before the split in the iris Colab). [Section 23](#23-️-slide-and-demo-corrections) lists each one with the evidence.

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Toolkit: The Python Libraries](#2-toolkit-the-python-libraries-)
3. [Step 1: Data](#3-step-1-data-)
4. [Step 2: Feature Extraction (Hand-Crafted)](#4-step-2-feature-extraction-hand-crafted-)
5. [Feature Selection & Pearson Correlation](#5-feature-selection--pearson-correlation-)
6. [Step 3: Training (fit)](#6-step-3-training-fit-)
7. [Step 4: Testing (predict)](#7-step-4-testing-predict-)
8. [Step 5: Evaluation: Accuracy & Confusion Matrix](#8-step-5-evaluation-accuracy--confusion-matrix-)
9. [Decision Boundary](#9-decision-boundary-)
10. [Supervised Learning: Formal Definition (slides 1–5)](#10-supervised-learning-formal-definition-)
11. [Iris Demo: Full Pipeline with train_test_split](#11-iris-demo-full-pipeline-with-train_test_split-)
12. [Random Seed & Reproducibility](#12-random-seed--reproducibility-)
13. [Training vs Fine-tuning](#13-training-vs-fine-tuning-)
14. [Homework: load_digits](#14-homework-load_digits-)
15. [Logistic Regression: Theory and Proofs](#15-logistic-regression-theory-and-proofs-)
16. [Classification Metrics in Depth](#16-classification-metrics-in-depth-)
17. [ROC, AUC, PR Curves and Choosing the Threshold](#17-roc-auc-pr-curves-and-choosing-the-threshold-)
18. [Train/Validation/Test, Cross-Validation and Leakage](#18-trainvalidationtest-cross-validation-and-leakage-)
19. [Feature Scaling: The Maths](#19-feature-scaling-the-maths-)
20. [Text as Numbers: Bag-of-Words and TF-IDF](#20-text-as-numbers-bag-of-words-and-tf-idf-)
21. [Worked Examples](#21-worked-examples-)
22. [Deep-Dive Notebook: Real Sentiment Classification](#22-deep-dive-notebook-real-sentiment-classification-)
23. [Slide and Demo Corrections](#23-️-slide-and-demo-corrections)
24. [Real-World Case Studies](#24-real-world-case-studies-)
25. [Professor Emphasised](#25--professor-emphasised)
26. [Common Confusions](#26-️-common-confusions)
27. [Exam / Interview Questions](#27--exam--interview-questions)
28. [Practice Problems](#28--practice-problems)
29. [Cheat Sheet](#29--cheat-sheet)
30. [Go Deeper: Curated Links](#30--go-deeper-curated-links)

---

## 1. Big Picture

The first lecture ([Note 01](01-Introduction-to-ML-Paradigms.md)) was theory: what machine learning is and what the paradigms (supervised, unsupervised, reinforcement…) are. This lecture did something different: **before learning any algorithm properly, it ran one complete machine-learning project from start to finish**, twice. Once on five product reviews (is a review positive or negative?), once on 150 iris flowers (which species is this flower?). The point is to have a mental "frame" so that every later topic has an obvious place to sit.

**Everyday picture.** Think of baking a cake from a recipe. You gather ingredients (data), prepare them (wash, chop, measure: pre-processing and feature extraction), bake (training), taste a slice (testing), and judge it (evaluation). Every recipe has these stages even though the ingredients change. Every ML project in this course has the same stages even though the dataset and algorithm change.

```mermaid
flowchart LR
    L["Import libraries"] --> D["Load data"]
    D --> P["Pre-process and<br/>extract features"]
    P --> S["Select features:<br/>X (inputs), y (labels)"]
    S --> T["Train<br/>model.fit(X_train, y_train)"]
    T --> PR["Predict<br/>model.predict(X_test)"]
    PR --> E["Evaluate<br/>accuracy, confusion matrix"]
```

> *"This is the pipeline we are going to follow all the time."* Every hands-on in this course (at least for the conventional ML methods) repeats these steps with a different dataset or algorithm.

> 💡 **The one idea to remember:** the model only ever sees **numbers**. Most of the work in a pipeline is turning the real thing (a sentence, a flower, an image) into a row of numbers, and then making sure the *same* conversion is used when the model is tested.

### 1.1 What happened in class (timeline)

| Time | What was done | Where in this note |
|---|---|---|
| 00:03–00:08 | Opened the Colab notebook; imports; "use libraries once you know the maths" | [Section 2](#2-toolkit-the-python-libraries-) |
| 00:08–00:11 | Training data built as a dictionary, shown as a DataFrame; "is a DataFrame needed for ML?" | [Section 3](#3-step-1-data-) |
| 00:12–00:31 | History of hand-crafted features; NLTK, tokenizer, POS tagger; lambda functions | [Section 4](#4-step-2-feature-extraction-hand-crafted-) |
| 00:32–00:36 | Picking 2 features "for visual clarity"; question on comparing feature sets → Pearson correlation | [Section 5](#5-feature-selection--pearson-correlation-) |
| 00:36–00:42 | `.values`, `fit`, "why is logistic *regression* a classifier?" | [Section 6](#6-step-3-training-fit-) |
| 00:42–00:46 | Test data; same features; never use test labels; `predict` | [Section 7](#7-step-4-testing-predict-) |
| 00:46–00:49 | 20% accuracy; confusion matrix; "must labels be in the same format?" | [Section 8](#8-step-5-evaluation-accuracy--confusion-matrix-) |
| 00:49–00:53 | Decision-boundary plot | [Section 9](#9-decision-boundary-) |
| 00:53–00:58 | Q&A: who chooses features (domain experts), fine-tuning, Pearson's target, features for healthcare | Sections [4](#features-are-domain-specific), [5](#5-feature-selection--pearson-correlation-), [13](#13-training-vs-fine-tuning-) |
| 00:58–01:01 | Slides: formal definition of supervised learning | [Section 10](#10-supervised-learning-formal-definition-) |
| 01:01–01:13 | Iris demo: load, t-SNE plot, scaling, 80/20 split, train, predict | [Section 11](#11-iris-demo-full-pipeline-with-train_test_split-) |
| 01:13–01:14 | Homework: repeat with `load_digits` | [Section 14](#14-homework-load_digits-) |
| 01:14–01:18 | Q&A: how does the split decide? what is a seed? | Sections [11](#traintest-split), [12](#12-random-seed--reproducibility-) |

### 1.2 Background you need (one-line refreshers)

| Idea | One-line refresher | Tiny example |
|---|---|---|
| **Vector** | An ordered list of numbers. One data point = one vector (one number per feature). | A review described by (word count, verb count) = (7, 3) |
| **Matrix, shape** | A table of numbers. Shape (rows, columns). In ML, **rows = data points, columns = features**. | 5 reviews × 2 features → shape (5, 2) |
| **Mean** $`\bar{x}`$ | Add up, divide by how many. | Mean of 7, 7, 4, 6, 5 = 29/5 = 5.8 |
| **$`e`$ and $`\ln`$** | $`e \approx 2.71828`$. $`\ln`$ ("natural log") undoes $`e^{(\cdot)}`$: $`\ln(e^{a}) = a`$. | $`\ln 4 = 1.3863`$, so $`e^{1.3863} = 4`$ |
| **Probability** | A number from 0 (impossible) to 1 (certain). | P(review is positive) = 0.76 |
| **Function** $`f`$ | A rule: input in, output out. | $`f(x) = 2x + 1`$, so $`f(3) = 7`$ |
| **Derivative** (🔴 parts only) | The slope of a function: how fast the output changes when the input moves a tiny bit. | Slope of $`x^2`$ at $`x = 3`$ is $`2\cdot 3 = 6`$ |
| **$`\sum`$** | "Add up all of these". $`\sum_{i=1}^{3} x_i = x_1 + x_2 + x_3`$. | $`\sum`$ of (2, 4, 6) = 12 |

---

## 2. Toolkit: The Python Libraries 🟢

### Everyday picture

A carpenter does not forge their own hammer before building a table. Python **libraries** are ready-made toolboxes written by others: you `import` them and use their tools. The professor's rule: **first understand the maths of an algorithm; after that, use the library.** Re-writing an algorithm from scratch is good for understanding but not required. (These notes still show from-scratch versions in the 🔴 parts, for understanding.)

### Where the code ran: Google Colab

**Colab** is a free, browser-based Python notebook from Google. A **notebook** is a page of **cells**: you type code into a cell, run it, and the output appears right below. It is linked to your Google Drive (you can read files stored there), but this demo needed no files: the data was typed into the notebook itself. Students asked where the notebook was; it is linked from the slides (links in the header above).

### The libraries

| Library | What it is for | Used in the demo for |
|---|---|---|
| **pandas** | Tables of data (`DataFrame`) | Holding the reviews and their features |
| **NumPy** | Arrays (vectors, matrices) and fast maths | The model's input (`.values` turns a table into an array) |
| **matplotlib / seaborn** | Drawing plots | Decision-boundary plot, t-SNE plot, confusion-matrix heatmap |
| **scikit-learn** (`sklearn`) | Ready-made ML algorithms, datasets, metrics | `LogisticRegression`, `accuracy_score`, `confusion_matrix`, `load_iris`, `train_test_split`, `StandardScaler` |
| **NLTK** (Natural Language Toolkit) | Tools for processing text | `word_tokenize` (split text into words), `pos_tag` (label each word noun/verb/…) |

The class imports, exactly as in the sentiment Colab:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression      # the model
from sklearn.metrics import accuracy_score, confusion_matrix   # ways to score it
from nltk import pos_tag, word_tokenize                  # text tools
import nltk
```

`sklearn.metrics` holds the **metrics**: numbers that measure how good a trained model is. The professor promised (and later notes deliver) the details of accuracy and the confusion matrix; [Section 8](#8-step-5-evaluation-accuracy--confusion-matrix-) introduces them.

### `import` vs `nltk.download` (asked in class)

- `import nltk` loads the **library's code** (the program).
- `nltk.download("punkt")` downloads **data files** that the code needs: a trained tokenizer model, a trained part-of-speech tagger. NLTK is huge, so it does not ship every model; you fetch only what you use.

Analogy: installing a translation app (`import`) vs downloading the French language pack inside the app (`download`). Colab starts every session fresh, so the download must be repeated once per session; without it you get a `LookupError`. Many libraries are pre-installed in Colab and need only `import`; these NLTK data files are not.

```python
nltk.download("punkt"); nltk.download("punkt_tab")   # tokenizer (punkt_tab is the name in newer NLTK versions)
nltk.download("averaged_perceptron_tagger_eng")      # English part-of-speech tagger ("_eng" = English)
```

The professor noted that one of `punkt` / `punkt_tab` is usually enough; which one depends on your NLTK version, so downloading both is the safe choice.

---

## 3. Step 1: Data 🟢

### Everyday picture

No ingredients, no cake. *"Data is important for any machine learning model to train. Without data, it is difficult to start."* If data exists, you **load** it (from a file, a database, a built-in dataset); if not, you **collect** it. Here the professor simply typed five reviews into the notebook.

### The training data

The data is written as a Python **dictionary** (`{ key: list_of_values }`), one key per column, then turned into a pandas **DataFrame** (a table):

```python
train_data = {
    "Review Text": ["Worst product ever, broke in a day.",
                    "Absolutely love it! Works perfectly as expected.",
                    "Decent quality, but overpriced.",
                    "Amazing value for money, very satisfied.",
                    "Late delivery and poor support."],
    "Votes":  [3, 15, 5, 20, 4],
    "Rating": [1.0, 5.0, 3.0, 5.0, 2.0],
    "Label":  [0, 1, 0, 1, 0],            # 1 = positive review, 0 = negative review
}
train_df = pd.DataFrame(train_data)
```

| (index) | Review Text | Votes | Rating | Label |
|---|---|---|---|---|
| 0 | Worst product ever, broke in a day. | 3 | 1.0 | 0 |
| 1 | Absolutely love it! Works perfectly as expected. | 15 | 5.0 | 1 |
| 2 | Decent quality, but overpriced. | 5 | 3.0 | 0 |
| 3 | Amazing value for money, very satisfied. | 20 | 5.0 | 1 |
| 4 | Late delivery and poor support. | 4 | 2.0 | 0 |

These are the same five reviews as the slides of the first lecture. Reading the table:

- **Each row is one data point** (one review). Each column is one property of it.
- **Inputs:** Review Text, Votes, Rating. **Output (label):** Label, the thing we want to predict. Because the correct answer is given for every row, this is **supervised learning**; because the answer is a category (0 or 1), it is **classification**.
- `Votes` and `Rating` are **already numbers**, so they need no processing.
- `Review Text` is **unstructured text**. *"The computer cannot understand text."* It must be turned into numbers first: that is Step 2.
- The 0, 1, 2, 3, 4 index column is **added by pandas**; it was not in the dictionary and is not part of the data.

### Is a DataFrame required for ML? (asked in class)

No. *"It has nothing to do with machine learning. It is only how you are organising and representing the data."* A DataFrame is a convenient table for **humans** to read. Inside, models work on **arrays** of numbers; scikit-learn also accepts a DataFrame directly and converts it for you, so the `.values` in the class code ([Section 6](#6-step-3-training-fit-)) is a habit, not a requirement. Asked "is `train_df` a variable, and of what type?": yes, a variable holding the whole dataset; its type is `pandas.DataFrame`, which is "a table only".

---

## 4. Step 2: Feature Extraction (Hand-Crafted) 🟢→🟡

### Everyday picture

To describe a person to a friend you say "tall, short hair, wears glasses": a few measurable properties instead of the whole person. A **feature** is one such measurable property of a data point, written as a number. **Feature extraction** = turning raw data (a sentence) into a short list of numbers (its features).

### Why hand-crafted features? A bit of history

| Era | Typical data size | How features were made |
|---|---|---|
| Before about 2010 | Hundreds of rows ("100 data points, 500 data points") | **Domain experts** read the data and designed features: linguists for text, doctors for medical data |
| Now (deep learning) | Millions to trillions of rows (internet, social media) | Raw text/image/audio is converted to a **vector** (embedding) and the network learns useful features by itself |

Manual feature design is still valid, but it does not scale: for huge data *"the feature extraction will take years and years, and that is the bottleneck."* That is why deep learning automated it. The class starts with hand-crafted features anyway, because you can **see** exactly what the model receives.

### The three features

The professor chose three simple features (*"there could be any other features"*: entropy, i.e. how much information the text carries, or anything related to the problem):

| Feature | How it is computed |
|---|---|
| `word_count` | `len(x.split())`: split the sentence at spaces, count the pieces |
| `noun_count` | Tokenise → POS-tag → count tokens whose tag starts with `NN` |
| `verb_count` | Tokenise → POS-tag → count tokens whose tag starts with `VB` |

Each feature is a whole number, so each review becomes 3 numbers. The next three sub-sections explain the tools.

### Tokenisation: cutting text into pieces

**Intuition.** Before you can count nouns you must know where one word ends and the next begins. A **tokenizer** cuts text into units called **tokens** (usually words and punctuation marks).

- `"Late delivery and poor support.".split()` → `['Late', 'delivery', 'and', 'poor', 'support.']`: 5 pieces; the full stop stays glued to "support".
- `word_tokenize("Late delivery and poor support.")` → `['Late', 'delivery', 'and', 'poor', 'support', '.']`: 6 tokens; the full stop is its own token.
- `word_tokenize("John's big idea")` → `['John', "'s", 'big', 'idea']`: the possessive `'s` becomes its own token.

So a tokenizer is smarter than `.split()`: it also separates punctuation and pieces like `'s` and `n't` (see the correction in [Section 23](#23-️-slide-and-demo-corrections)). Tokenizers are everywhere in language processing; the large language models you have heard of also start with a tokenizer (theirs cut text into sub-word pieces).

### POS tagging: labelling each word's grammatical role

**Intuition.** In school grammar every word has a **part of speech** (noun, verb, adjective…). A **POS (part-of-speech) tagger** is a trained model that labels each token with a short code. NLTK uses the Penn Treebank codes. The professor's example (it is the example from NLTK's own documentation):

```python
print(pos_tag(word_tokenize("John's big idea isn't all that bad.")))
```

```text
[('John', 'NNP'), ("'s", 'POS'), ('big', 'JJ'), ('idea', 'NN'), ('is', 'VBZ'), ("n't", 'RB'), ('all', 'PDT'), ('that', 'DT'), ('bad', 'JJ'), ('.', '.')]
```

| Tag | Meaning | Tag | Meaning |
|---|---|---|---|
| NN | noun, singular ("idea") | VB | verb, base form ("love") |
| NNS | noun, plural | VBD | verb, past tense ("broke") |
| NNP | proper noun ("John") | VBZ | verb, 3rd person singular present ("is", "Works") |
| JJ | adjective ("big") | VBN / VBG | past participle ("expected") / -ing form ("working") |
| DT | determiner ("that", "a") | RB | adverb ("ever", "n't") |
| POS | possessive ending ("'s") | PDT | pre-determiner ("all") |

> 💡 All noun tags start with `NN` (NN, NNS, NNP, NNPS) and all verb tags start with `VB` (VB, VBD, VBG, VBN, VBP, VBZ). That is why the code tests `tag.startswith("NN")` rather than one particular tag: it catches every kind of noun.

### Lambda functions and `.apply`

`df["Review Text"].apply(lambda x: len(x.split()))`

- `lambda x: <expression>` is a **small function without a name**. *"Whatever is on the left of the colon is your input, whatever is on the right is your output."* `lambda x: len(x.split())` means "given a sentence `x`, return its number of words".
- `.apply(...)` runs that function on **every row of the column, one at a time** (*"it also acts like an iterator"*): the first review goes in as `x`, then the second, and so on, for 5 rows or 5 million.

In the noun counter, `sum(1 for _, tag in pos_tag(word_tokenize(x)) if tag.startswith("NN"))` reads: "for every (word, tag) pair produced by the tagger, add 1 if the tag starts with NN". A student asked about the name `tag`: it is just a loop variable, like `i` in `for i in ...`; any name works. The `_` is the conventional name for a value we do not use (the word itself).

```python
def add_features(df):
    df["word_count"] = df["Review Text"].apply(lambda x: len(x.split()))
    df["noun_count"] = df["Review Text"].apply(
        lambda x: sum(1 for _, tag in pos_tag(word_tokenize(x)) if tag.startswith("NN")))
    df["verb_count"] = df["Review Text"].apply(
        lambda x: sum(1 for _, tag in pos_tag(word_tokenize(x)) if tag.startswith("VB")))
    return df

train_df = add_features(train_df)    # adds three new columns to the table
```

(In the class Colab the three lines were written out directly for `train_df` and again for `test_df`; wrapping them in one function guarantees the same steps are used for both.)

### Worked example: one review by hand

Review 4: "Late delivery and poor support."

1. `split()` gives 5 pieces → **word_count = 5**.
2. `word_tokenize` gives `Late | delivery | and | poor | support | .`
3. `pos_tag` gives `Late/JJ, delivery/NN, and/CC, poor/JJ, support/NN, ./.`
4. Tags starting with NN: delivery, support → **noun_count = 2**. Tags starting with VB: none → **verb_count = 0**.

### Result on the training data

| Review | word_count | noun_count | verb_count | Label |
|---|---|---|---|---|
| Worst product ever, broke in a day. | 7 | 3 | 1 | 0 |
| Absolutely love it! Works perfectly as expected. | 7 | 0 | 3 | 1 |
| Decent quality, but overpriced. | 4 | 2 | 1 | 0 |
| Amazing value for money, very satisfied. | 6 | 2 | 1 | 1 |
| Late delivery and poor support. | 5 | 2 | 0 | 0 |

These match the class Colab and the companion notebook exactly (NLTK 3.10).

> 🔍 **Taggers make mistakes.** Running the tagger shows, for example, `Worst/NNP` and `Decent/NNP` (capitalised first words mistaken for proper nouns, so "Worst product … day" counts 3 nouns) and `Amazing/VBG` (counted as a verb). A feature is only as good as the tool that computes it. Hand-crafted features inherit every error of the tools behind them.

### Features are domain-specific

Asked in class: *"Why nouns and verbs?"* Because the inputs are English sentences and everyone understands parts of speech; *"I did not decide it; it was completely random"* (one possible experiment). And for other domains? For **healthcare** records, nouns and verbs play no role: the **symptoms**, lab values and age are the features (*"if the patient has these symptoms, then he has this disease"*). Who decides? *"The people who are coming from that domain"*: a computer-science professor should not decide which medical measurements matter. **The domain decides the features.**

---

## 5. Feature Selection & Pearson Correlation 🟡

### Using only two features

The Colab comment says *"use only 2 features for visual clarity"*. The demo trains on `word_count` and `verb_count` only. The choice was **random**; the only reason for picking **two** is that we can draw at most 2-D (or 3-D) pictures, and the decision-boundary plot comes later. For training alone you could use all features (`X_train = train_df[all_feature_columns].values`).

### Which features are worth keeping? (asked in class)

A student asked: *can we train with two features, compare with another pair, and keep going?* Yes, *"but that may not be an efficient approach"*: with 100 features there are 4,950 pairs alone, and every combination means another round of training. A cheaper first step is to measure, **for each feature separately**, how strongly it moves together with the target. The professor's tool: the **Pearson correlation coefficient**. It *"identifies which input features have a strong linear relationship with the target variable"*; weak features can be discarded and the model retrained on the rest. (Asked afterwards: the "target variable" here is the label column.)

### Everyday picture

On hot days an ice-cream shop sells more. Plot temperature against sales and the dots rise from left to right, roughly along a straight line. Correlation is a single number that says **how closely two quantities move together along a straight line, and in which direction**.

![Four scatter plots: perfect line r = +1, downward trend r = -0.93, pure noise r = 0.04, perfect parabola r = 0](images/02_pearson_examples.png)

*From [`code/figures_02_beginner.py`](code/figures_02_beginner.py). The last panel is the warning: $`y`$ is completely determined by $`x`$, yet $`r = 0`$, because the relation is a curve, not a line.*

### Formula

For $`n`$ data points with feature values $`x_1, \dots, x_n`$ and target values $`y_1, \dots, y_n`$:

```math
r_{x,y} = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2}\,\sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}} \in [-1, 1]
```

- $`\bar{x}`$, $`\bar{y}`$: the means of the two columns.
- $`x_i - \bar{x}`$: how far point $`i`$ is above (+) or below (−) the average feature value; same for $`y`$.
- **Numerator:** add up the products. If above-average $`x`$ usually comes with above-average $`y`$ (and below with below), the products are mostly positive and the sum is large and positive.
- **Denominator:** divides by the spread of each column, so $`r`$ has no units and always lies between −1 and +1.

| r | Meaning |
|---|---|
| ≈ +1 | Strong positive straight-line relation (one goes up, the other goes up) |
| ≈ −1 | Strong negative straight-line relation (one goes up, the other goes down) |
| ≈ 0 | No **straight-line** relation (there may still be a curved one) |

### Worked example: verb_count vs label on the 5 training reviews

$`x`$ = verb_count = (1, 3, 1, 1, 0); $`y`$ = label = (0, 1, 0, 1, 0).

1. Means: $`\bar{x} = 6/5 = 1.2`$, $`\bar{y} = 2/5 = 0.4`$.
2. Deviations: $`x_i - \bar{x}`$ = (−0.2, 1.8, −0.2, −0.2, −1.2); $`y_i - \bar{y}`$ = (−0.4, 0.6, −0.4, 0.6, −0.4).
3. Products: 0.08, 1.08, 0.08, −0.12, 0.48. Sum = **1.6**.
4. Squared deviations: $`\sum (x_i-\bar{x})^2 = 0.04 + 3.24 + 0.04 + 0.04 + 1.44 = 4.8`$; $`\sum (y_i-\bar{y})^2 = 3(0.16) + 2(0.36) = 1.2`$.
5. $`r = 1.6 / \sqrt{4.8 \times 1.2} = 1.6/\sqrt{5.76} = 1.6/2.4 = `$ **0.6667**.

The same calculation for every column (checked with `DataFrame.corr()`):

| Column | r with Label |
|---|---|
| Votes | 0.9684 |
| Rating | 0.9186 |
| verb_count | 0.6667 |
| noun_count | −0.6667 |
| word_count | 0.4901 |

Two lessons: (1) with only 5 rows these numbers are very unreliable; one changed review would change them a lot. (2) `Rating` correlates strongly with the label simply because the rating *is* the customer's opinion; whether you may use it depends on whether it will be known at prediction time (a question we return to as **leakage** in [Section 18.4](#184-a-taxonomy-of-data-leakage)).

### A larger example: iris (from the companion notebook)

Correlation of each iris measurement with the species number 0/1/2 ([Section 11](#11-iris-demo-full-pipeline-with-train_test_split-) introduces the dataset):

```text
petal width   0.957   ← most useful
petal length  0.949
sepal length  0.783
sepal width  -0.427   ← weakest
```

### Where it is used

Quick screening of hundreds of columns in tabular data (finance, sensor logs, medical records) before building a model; a correlation heatmap is one of the first plots in most data analyses.

> ⚠️ **Limits (beyond the lecture):**
>
> - Pearson only detects **straight-line** relations. $`y = x^2`$ on symmetric data gives $`r = 0`$ even though $`y`$ depends completely on $`x`$ (figure above).
> - Correlation with a **categorical** target only makes sense for a 0/1 target or when the class numbers have a natural order (iris happens to be ordered by flower size).
> - Two features can be useless alone but powerful together (XOR-like patterns), and two strongly correlated features may carry the same information twice.
> - Better tools: mutual information, model-based importance, L1 regularisation, recursive feature elimination ([scikit-learn feature selection](https://scikit-learn.org/stable/modules/feature_selection.html)).
> - The numerator $`\sum (x_i-\bar{x})(y_i - \bar{y})`$ is the same as in the **least-squares slope** of [Note 03](03-Supervised-Learning-Regression.md). The two are linked: $`m = r \cdot \frac{s_y}{s_x}`$ ($`s`$ = standard deviation).

---

## 6. Step 3: Training (fit) 🟢

### Preparing X and y

```python
FEATURES = ["word_count", "verb_count"]
X_train = train_df[FEATURES].values    # inputs  → 2-D array, shape (5, 2): 5 samples, 2 features
y_train = train_df["Label"].values     # outputs → 1-D array, shape (5,)
```

```text
X_train = [[7 1]      y_train = [0 1 0 1 0]
           [7 3]
           [4 1]
           [6 1]
           [5 0]]
```

- **Rows = data points (samples), columns = features.** Keep this convention for everything in the course.
- `X` (capital) = the feature matrix (inputs); `y` (small) = the label vector (outputs). This is the standard naming.
- `.values` converts the DataFrame into a NumPy array, *"the format in which the model accepts the input"*. Same numbers, different container. (Asked in class: it does not change anything "according to the model"; it only converts the data.) In fact scikit-learn would also accept `train_df[FEATURES]` itself and learn exactly the same weights ([Section 23](#23-️-slide-and-demo-corrections), item 8).
- A student asked about the size of training vs test data; with 5 rows it does not matter yet. The split question is answered in the iris demo ([Section 11](#traintest-split)).

### Training = learning from input–output pairs

```python
model = LogisticRegression()      # an untrained model with default settings
model.fit(X_train, y_train)       # learn from BOTH inputs and labels
```

**Intuition.** `fit` is the "study" phase: the model looks at the 5 (input, answer) pairs and adjusts its internal numbers until its guesses on these examples are as good as it can make them. Because the labels are given, this is **supervised** learning; because they are categories (0/1), it is **classification**.

### "Logistic *regression*" does classification?! (asked in class)

Yes: *"It does the classification. It doesn't do regression."* The full reason is mathematical (later lectures, and [Section 15](#15-logistic-regression-theory-and-proofs-)). Here is the beginner version.

**Everyday picture.** A bank officer gives every loan application a **score**: points for income, points off for debts. A high score means "very likely to repay", a very low score "very unlikely". Then a **cut-off** turns the score into a yes/no decision. Logistic regression does exactly this in three steps:

1. **Score.** Multiply each feature by a weight and add a constant (the bias): $`z = w_1 x_1 + w_2 x_2 + b`$. A **weight** $`w_j`$ says how much feature $`j`$ pushes towards "positive"; the **bias** $`b`$ is the starting point. In vector form $`z = w^\top x + b`$ (the "$`w^\top x`$" is just shorthand for $`w_1x_1 + w_2x_2 + \dots`$).
2. **Squash into a probability.** The **sigmoid** function $`\sigma`$ turns any score into a number between 0 and 1:

```math
P(y=1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}
```

   Large positive $`z`$ → probability near 1; large negative $`z`$ → near 0; $`z = 0`$ → exactly 0.5. (Read $`P(y=1 \mid x)`$ as "the probability that the label is 1, given the features $`x`$".)
3. **Threshold.** Predict class 1 if the probability is at least 0.5, otherwise class 0:

```math
\hat{y} = \begin{cases}1 & \text{if } P(y=1\mid x) \ge 0.5\\ 0 & \text{otherwise}\end{cases}
```

   ($`\hat{y}`$, "y-hat", always means *the model's prediction*, as opposed to the true $`y`$.)

The word "regression" is there because step 1 is a linear regression on a transformed scale (the "log-odds"); [Section 15.1](#151-from-probability-to-log-odds) derives this.

**What the class model learnt** (from the notebook; the Colab gives the same):

```text
weights = [0.382, 0.650], bias = -3.453
→ P(positive) = σ(0.382·word_count + 0.650·verb_count − 3.453)
```

**Worked example.** Training review 2, "Absolutely love it! Works perfectly as expected.", has (word_count, verb_count) = (7, 3).

1. Score: $`z = 0.382 \times 7 + 0.650 \times 3 - 3.453 = 2.674 + 1.950 - 3.453 = 1.171`$.
2. Probability: $`\sigma(1.171) = 1/(1 + e^{-1.171}) = 1/(1 + 0.310) = 0.7633`$.
3. 0.7633 ≥ 0.5 → predict **1 (positive)**. Correct.

Both weights are positive, so this model believes "more words and more verbs ⇒ more positive". With 5 training rows that belief is a coincidence, not knowledge about English ([Section 9](#9-decision-boundary-) shows the consequence). All five training reviews are worked in [WE2](#we2-sigmoid-predictions-with-the-class-demo-weights).

**Where it is used.** Logistic regression is the standard first model for yes/no questions: spam or not, loan default or not, disease or not, click or not. [Section 24](#24-real-world-case-studies-) has case studies.

---

## 7. Step 4: Testing (predict) 🟢

### Everyday picture

A student who memorised last year's question paper is tested on **new** questions to see whether they actually learnt. A model is tested on **test data**: examples that were *not* used in training.

### The class test data

The class Colab used five new reviews (the slides did not contain them; they are taken from the Colab):

| Test review | Label | word_count | noun_count | verb_count |
|---|---|---|---|---|
| Terrible item, stopped working in a week. | 0 | 7 | 2 | 2 |
| Superb! Highly recommended to everyone. | 1 | 5 | 3 | 1 |
| Not bad, does what it's supposed to. | 0 | 7 | 0 | 3 |
| Loved it, great quality and fast delivery. | 1 | 7 | 2 | 1 |
| Awful experience, wouldn’t buy again. | 0 | 5 | 2 | 2 |

(Features computed with the same code, NLTK 3.10. The last review uses a curly apostrophe ’, which the tokenizer splits oddly into `wouldn | ’ | t`, so its counts are a little off. Real text is messy.)

In code, exactly as in the Colab (its test table has a `Rating` column but no `Votes`; the model uses neither):

```python
test_data = {
    "Review Text": ["Terrible item, stopped working in a week.",
                    "Superb! Highly recommended to everyone.",
                    "Not bad, does what it's supposed to.",
                    "Loved it, great quality and fast delivery.",
                    "Awful experience, wouldn’t buy again."],
    "Rating": [1.0, 5.0, 3.0, 5.0, 1.0],
    "Label":  [0, 1, 0, 1, 0],
}
test_df = add_features(pd.DataFrame(test_data))   # the SAME feature code as for training
```

### Two rules

**Rule 1: the same pipeline on test data.** Apply the *exact same* feature extraction and select the *same* features as in training. *"At the test time, you can't change the system. Whatever you decided at the train time … you have to follow the same."* A model trained on `[word_count, verb_count]` that is given three columns stops with an error (wrong number of columns). Given `[noun_count, rating]` instead, which is also two columns, it runs without complaint and silently gives nonsense, because it treats noun_count as if it were word_count.

**Rule 2: never feed test labels to the model.** *"In reality, the test data will never have this label, because test data is something which will come tomorrow. It is future data."* We keep labels for our test set **only to score the model afterwards**.

```python
X_test = test_df[["word_count", "verb_count"]].values
y_test = test_df["Label"].values         # kept aside for evaluation only
y_pred = model.predict(X_test)           # inputs ONLY (compare: fit(X, y) used both)
```

```text
y_pred = [1 0 1 0 0]
y_test = [0 1 0 1 0]
```

| | `fit` | `predict` |
|---|---|---|
| Phase | Training | Testing / inference (using the model) |
| Receives | `X_train` **and** `y_train` | `X_test` only |
| Returns | The trained model | Predicted labels |

**Worked example.** Test review 2, "Superb! Highly recommended to everyone.", has (5, 1): $`z = 0.382(5) + 0.650(1) - 3.453 = 1.910 + 0.650 - 3.453 = -0.893`$, $`\sigma(-0.893) = 0.2905 < 0.5`$ → predicted **0**. The true label is 1, so this is a mistake: a short review with one verb looks "negative" to a model that only sees length and verb count.

**Where it is used.** Every deployed model only ever runs `predict`: a spam filter classifying today's e-mail, a bank scoring a new applicant. Training happened earlier, offline.

---

## 8. Step 5: Evaluation: Accuracy & Confusion Matrix 🟢→🟡

### The class result

The model predicted `1 0 1 0 0` against the truth `0 1 0 1 0`. Going one by one: wrong, wrong, wrong, wrong, right. Only the last review is correct, so a student asked *"can we say this model is 20% accurate?"* Yes: **accuracy = 1/5 = 20%**. (The companion notebook's Part A uses its own five test reviews and gets 40%.)

### Accuracy

```math
\text{Accuracy} = \frac{\text{number of correct predictions}}{\text{total number of predictions}}
```

Counting by eye works for 5 rows; for thousands, `accuracy_score(y_test, y_pred)` *"does mathematically whatever you have done manually"*. It returned 0.2.

### Confusion matrix: *where* is the model wrong?

Accuracy says *how often* the model is wrong, not *in which way*. For two classes there are four possible outcomes for each prediction. Call class 1 "positive" and class 0 "negative":

| | **Predicted 0 (negative)** | **Predicted 1 (positive)** |
|---|---|---|
| **Actually 0 (negative)** | **TN** (true negative): correct ✅ | **FP** (false positive): a *false alarm* ❌ |
| **Actually 1 (positive)** | **FN** (false negative): a *miss* ❌ | **TP** (true positive): correct ✅ |

Memory aid: the second word (positive/negative) is **what the model said**; the first word (true/false) is **whether it was right**.

Analogy: a smoke alarm. TP = fire and it rings; TN = no fire, silent; FP = it rings because of toast (false alarm); FN = fire and it stays silent (the dangerous miss).

**Worked example (the class result).** Pair each truth with its prediction:

| Review | True | Predicted | Outcome |
|---|---|---|---|
| 1 | 0 | 1 | FP |
| 2 | 1 | 0 | FN |
| 3 | 0 | 1 | FP |
| 4 | 1 | 0 | FN |
| 5 | 0 | 0 | TN |

Counts: TN = 1, FP = 2, FN = 2, TP = 0. scikit-learn printed:

```text
Confusion Matrix:
 [[1 2]
 [2 0]]
```

> ⚠️ **Layout warning (correction of what was said in class):** scikit-learn's `confusion_matrix(y_true, y_pred)` puts **rows = actual class, columns = predicted class**, with classes in sorted order 0, 1. That gives `[[TN, FP], [FN, TP]]`, so **the top-left cell is TN, not TP**. In class the four numbers 1, 2, 2, 0 were read as "true positive, true negative, false positive, false negative"; for this output they are TN = 1, FP = 2, FN = 2, TP = 0. Many textbooks put TP top-left (positive class first), which is where the confusion comes from. Always check the axis labels. (The professor said the full treatment comes with the classification lectures: [Note 04](04-Supervised-Learning-Classification.md).)

### Must the labels be in the same format? (asked in class)

Yes, for the comparison. If the model predicts 0/1, the true labels must also be 0/1, not True/False or "pos"/"neg"; otherwise nothing matches. And the format is under our control: logistic regression's raw output is a **probability**, which it **thresholds** at 0.5 into 0/1 (`model.predict_proba(X_test)` shows the raw probabilities: 0.627, 0.290, 0.763, 0.468, 0.439 for the class test reviews).

### 🔴 Accuracy can lie: the majority-class trap

Suppose a model predicts **0 for everything**. On the class test set (3 negatives, 2 positives) it would score **60%**, three times the real model, while having learnt nothing. The companion notebook's TF-IDF challenge does exactly this. On imbalanced data the trap gets worse: if 0.1% of transactions are fraud, "always predict not-fraud" scores 99.9% and catches nothing. That is why we also need:

```math
\text{Precision} = \frac{TP}{TP+FP}, \quad \text{Recall} = \frac{TP}{TP+FN}, \quad F_1 = \frac{2\cdot\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}
```

- **Precision:** when the model says "positive", how often is it right? (Of the alarms, how many were real fires?)
- **Recall:** of the real positives, how many did the model catch? (Of the real fires, how many rang the alarm?)
- **F1:** one number that is high only when both are high.

For the class result, TP = 0, so precision, recall and F1 are all 0. Full treatment in [Section 16](#16-classification-metrics-in-depth-), worked numbers in [WE1](#we1-all-metrics-from-three-confusion-matrices).

---

## 9. Decision Boundary 🟡

### Everyday picture

A map of two countries has a border. Every point on the map is in one country or the other. A classifier draws a similar border in **feature space** (the 2-D plane whose axes are the two features): every possible (word_count, verb_count) pair falls on the "positive" side or the "negative" side. That border is the **decision boundary**.

![The class demo: training reviews as circles, test reviews as crosses, background shaded by predicted class, dashed boundary line](images/02_class_demo_boundary.png)

*Re-drawn from the class Colab with [`code/figures_02_beginner.py`](code/figures_02_beginner.py). Circles = training reviews, crosses = test reviews, colour = true class (red positive, blue negative). Shading = what the model predicts there. Crosses are nudged slightly so overlapping points stay visible.*

### The boundary of logistic regression is a straight line

The model predicts positive exactly when $`P \ge 0.5`$, i.e. when the score $`z \ge 0`$. So the border is where $`z = 0`$:

```math
0.382\,\text{word\_count} + 0.650\,\text{verb\_count} - 3.453 = 0
```

That is the equation of a **straight line** (in 3 or more dimensions it becomes a flat plane, called a **hyperplane**). Solving for verb_count: $`\text{verb\_count} = (3.453 - 0.382\,\text{word\_count})/0.650`$.

**Worked example.** For a 7-word review the line sits at $`(3.453 - 2.674)/0.650 = 1.20`$ verbs. So 7-word reviews with 2 or more verbs land on the positive side, those with 0 or 1 verb on the negative side. For a 5-word review the line is at 2.37, so a 5-word review needs 3 verbs to be called positive. That is why the test reviews (7, 2), (7, 3) were called positive and (5, 1), (7, 1), (5, 2) negative.

### Reading the class plot

- *"Essentially, if the model is good and 100% accurate, the blue and red should be separated into different regions."* Every red point would sit in the red region and every blue point in the blue region.
- **Class result:** red and blue points are mixed in both regions, so *"the model will always make mistakes"* (20% on the test set; even on the training set one positive review, (6, 1), is on the wrong side).

**Why so poor?** Only **5 training examples**, and **word count and verb count carry almost no sentiment information**: "Worst product ever, broke in a day." and "Absolutely love it! Works perfectly as expected." both have 7 words. Better features (the words themselves, [Section 20](#20-text-as-numbers-bag-of-words-and-tf-idf-)) and much more data are needed; the deep-dive notebook gets 87% that way ([Section 22](#22-deep-dive-notebook-real-sentiment-classification-)).

### Multi-class boundaries (iris preview)

With three classes, *"one line cannot separate all the three classes; one line may separate one class from the other two."* You need **several boundaries**: for example one line splits setosa from the rest, another splits versicolor from virginica, giving three regions. scikit-learn's `LogisticRegression` handles more than two classes automatically ([Section 15.10](#1510-more-than-two-classes-preview)).

---

## 10. Supervised Learning: Formal Definition 🟢

After the demo the professor returned to the slides (slides 1–5 of `MLP_Unit_1_Supervised_Learning_Regression.pdf`): *"I thought I'll show you the demo first, so that when we return to the slides as theory, you will not have much difficulty."*

**Slides 1–4** are the title slide (dated 3 October 2026), a list of good resources, the outline (Supervised Learning → Regression → Classification → Additional learning material) and the section title. The resources on slide 2:

- Duda and Hart, *Pattern Classification*, Wiley, 2001.
- C. M. Bishop, *Neural Networks for Pattern Recognition*, 1995.
- B. Yegnanarayana, *Artificial Neural Networks*, PHI, 1999.
- C. M. Bishop, *Pattern Recognition and Machine Learning (PRML)*, Springer, 2006.
- A. Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, O'Reilly, 2019.
- [scikit-learn: Machine Learning in Python](https://scikit-learn.org/stable/)

### Slide 5: the definition

**Everyday picture.** A child learns fruit names from a parent pointing: "apple", "banana", "apple". Each example comes with its answer. Later the child names a fruit they have never seen before. Learning from (example, answer) pairs is **supervised learning**; the answers are the "supervision".

The slide:

- Given input–output data **pairs** with labels.
- **Input:** $`X = \{\bar{x}_1, \bar{x}_2, \dots, \bar{x}_N\}`$ and **Output:** $`Y = \{\bar{y}_1, \bar{y}_2, \dots, \bar{y}_N\}`$.
- $`(\bar{x}_i, \bar{y}_i)`$ form pairs. In layman's terms: a **labelled dataset**.
- Each input has a target output.
- Use this input–output relationship for modelling, i.e. training an ML model.
- Hands-on using the iris dataset: classification (the [Demo-Supervised Learning](https://colab.research.google.com/drive/1m3W-ctbfzRUzl4mytiyAAhCMCkNSVNge) link, [Section 11](#11-iris-demo-full-pipeline-with-train_test_split-)).
- **Rule:** *in an ML task, if a labelled dataset is available, then go for supervised learning.*

Every symbol:

- $`N`$: the number of data points (rows).
- $`\bar{x}_i`$: the $`i`$-th data point. The **bar** means it is a vector, a list of feature values. *"These are all rows, not columns"*: $`\bar{x}_1`$ is the first row of the table. In the review demo, $`\bar{x}_2 = (7, 3)`$.
- $`\bar{y}_i`$: the label of the $`i`$-th data point. In the review demo $`y_2 = 1`$. (For ordinary classification and regression each label is a single number, so the bar on $`y`$ is not essential; it matters when the output itself is a vector.)
- $`(\bar{x}_i, \bar{y}_i)`$: one input–output pair; the dataset is $`N`$ such pairs.

**What "training" means mathematically.** We want a function $`f`$ (the model) such that $`f(\bar{x}_i) \approx \bar{y}_i`$ for the training pairs and, crucially, $`f(\bar{x}_{\text{new}}) \approx \bar{y}_{\text{new}}`$ for **unseen** data. Doing well on unseen data is called **generalisation**; it is the whole point. (The class demo fitted 4 of 5 training reviews but only 1 of 5 test reviews: poor generalisation.)

### Two kinds of supervised learning

| | Regression | Classification |
|---|---|---|
| Output type | A continuous number | A category from a fixed list |
| Example with the review data | Predict how many **votes** a review gets (next lecture) | Predict **sentiment** 0/1 (this demo) |
| Other examples | House price, temperature, salary | Spam/not spam, disease/healthy, digit 0–9, iris species |
| Typical training loss | Mean squared error | Cross-entropy (log loss) |
| Typical metrics | MSE, RMSE, MAE, R² | Accuracy, precision, recall, F1 |

The same table can give either problem: it depends on which column you choose as the output. ➡️ Regression in depth: [Note 03](03-Supervised-Learning-Regression.md); classification: [Note 04](04-Supervised-Learning-Classification.md).

---

## 11. Iris Demo: Full Pipeline with train_test_split 🟢→🟡

*"Once you have understood the overall workflow, the things will look very easy."* The second Colab ([Demo-Supervised Learning](https://colab.research.google.com/drive/1m3W-ctbfzRUzl4mytiyAAhCMCkNSVNge)) repeats the pipeline on a famous built-in dataset.

### The dataset

- Introduced by the British statistician and biologist **R. A. Fisher in 1936** (the measurements were collected by the botanist Edgar Anderson). It is the "hello world" of classification.
- **150 samples** (rows), **4 features** (sepal length, sepal width, petal length, petal width, all in cm), **3 classes** (*setosa*, *versicolor*, *virginica*: three species of iris flower), 50 of each. (The **sepal** is the green leaf-like part under the petals.)
- Built into scikit-learn, so there is nothing to download: `from sklearn.datasets import load_iris`. scikit-learn ships several such datasets (`load_digits` is another).
- **Synonyms:** *"target, output, label: these are all interchangeable terms."*

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

iris = load_iris()
X, y = iris.data, iris.target            # X: shape (150, 4); y: 150 numbers, each 0, 1 or 2
feature_names = iris.feature_names       # ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
target_names = iris.target_names         # ['setosa' 'versicolor' 'virginica']
```

`y` is stored **sorted**: 50 zeros (setosa), then 50 ones (versicolor), then 50 twos (virginica). (The Colab also stored the names in a variable `z`; asked why the names were stored twice: *"you can ignore the z"*.)

All 4 features are already numbers, so **no feature extraction** is needed. The label is a category, so this is **supervised, multi-class classification**. The Colab then puts `X` and `y` into a DataFrame (150 rows × 5 columns: 4 features + target) only to look at it, and prints the average measurements per species:

| Species | Mean petal length (cm) | Mean sepal length (cm) |
|---|---|---|
| setosa | 1.462 | 5.006 |
| versicolor | 4.260 | 5.936 |
| virginica | 5.552 | 6.588 |

Petal length alone already separates the species well, which matches the high correlation of the petal features in [Section 5](#5-feature-selection--pearson-correlation-).

### t-SNE plot: seeing 4-D data in 2-D

**Intuition.** You cannot draw 4 axes on paper. **t-SNE** (t-distributed Stochastic Neighbour Embedding) is a method that places every flower as a dot on a 2-D page, trying to keep flowers that were **neighbours** in 4-D close together on the page. Like a seating plan that keeps friends at the same table, it preserves "who is near whom", not exact distances.

![Iris drawn in 2-D with t-SNE: setosa a separate island, versicolor and virginica close together](images/02_iris_tsne.png)

*Same settings as the class Colab (perplexity 30, learning rate 200, random_state 42). From [`code/figures_02_beginner.py`](code/figures_02_beginner.py).*

*Setosa* forms its own island; *versicolor* and *virginica* sit next to each other and are harder to separate. *"It has nothing to do with the model."* The model is trained on the original 4 features; the plot is only for our eyes.

> ⚠️ t-SNE is for **visualisation only**: the gap between far-apart groups and the size of each group are not meaningful, and different settings give different-looking pictures. See ["How to use t-SNE effectively"](https://distill.pub/2016/misread-tsne/).

### Pre-processing: StandardScaler (preview)

**Intuition.** If one feature is measured in thousands (salary in rupees) and another in units (age in years), the big-number feature can dominate some models just because of its units. **Standardising** rescales every feature to a common scale:

```math
z = \frac{x - \mu}{\sigma}
```

- $`x`$: the original value; $`\mu`$ (mu): the mean of that feature; $`\sigma`$ (sigma): its standard deviation (the typical distance of values from the mean). This $`\sigma`$ is a number, not the sigmoid function $`\sigma(z)`$ of [Section 6](#6-step-3-training-fit-); by convention the same Greek letter is used for both, and the context tells them apart.
- $`z`$: how many standard deviations $`x`$ is above (+) or below (−) the mean. After scaling, each feature has mean 0 and standard deviation 1.

**Worked example.** Iris petal length has mean 3.758 cm and standard deviation 1.759 cm over all 150 flowers. A setosa petal of 1.4 cm becomes $`z = (1.4 - 3.758)/1.759 = -1.34`$: "1.34 standard deviations shorter than average".

The professor deferred the details (*"we'll talk about that later, what is this StandardScaler"*); [Section 19](#19-feature-scaling-the-maths-) has them. One rule matters already: **fit the scaler on the training data only**, then apply those same $`\mu, \sigma`$ to the test data. The class Colab scaled all 150 rows *before* splitting, which lets test-set information "leak" into training. Here it changes nothing (accuracy is 1.0 either way), but it is a habit to avoid ([Section 23](#23-️-slide-and-demo-corrections), [Section 18.4](#184-a-taxonomy-of-data-leakage)).

### Train/test split

The review demo had separate test reviews. Iris is one table of 150 rows, so we must **split** it ourselves: *"I don't have train data separately from the test data."*

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

- `test_size=0.2` → **80/20**: 120 flowers to learn from, 30 held out to evaluate honestly.
- It returns four arrays: training inputs, test inputs, training labels, test labels.
- **How does it decide which rows go where? (asked in class)** *"It first shuffles the data, … then randomly selects 80% for training and 20% for testing."* Shuffling matters because iris is stored sorted by class. Without shuffling, the last 30 rows (the test set) would be **all virginica**, and the training set would contain only 20 virginica.
- `random_state=42` fixes the shuffle so it is the same every run ([Section 12](#12-random-seed--reproducibility-)).

### Train, predict, evaluate

```python
model = LogisticRegression()
model.fit(X_train, y_train)               # same call as in the review demo
y_pred = model.predict(X_test)            # predictions are now 0, 1 or 2
print(accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=target_names))
```

**Class Colab result:** accuracy **1.0** (all 30 test flowers right). The 30 test flowers happened to be 10 setosa, 9 versicolor, 11 virginica. `classification_report` printed precision, recall and F1 of 1.00 for every class, and a seaborn heatmap of the confusion matrix (rows "Actual", columns "Predicted") showed all 30 on the diagonal. (Multi-class reports are explained in [Section 16.4](#164-multi-class-averaging).)

**Companion notebook (Part B):** splits with `stratify=y` and fits the scaler on the training part only; accuracy **0.9333** (28 of 30). The difference is just *which* 30 flowers ended up in the test set; [Section 12](#12-random-seed--reproducibility-) shows how much that matters.

`stratify=y` (beyond the class) keeps the class proportions equal in both parts: exactly 40/40/40 training and 10/10/10 test flowers.

### Common split ratios

| Data size | Typical split |
|---|---|
| Small (hundreds) | 80/20, or better, **k-fold cross-validation** |
| Medium | 70/15/15 train / validation / test |
| Huge (millions) | 98/1/1 is enough (1% of a million is still 10,000 test rows) |

The **validation** set is a second held-out part, used to make choices (settings, features) without touching the test set. The **test** set is used only once, at the very end. Cross-validation and leakage are covered in [Section 18](#18-trainvalidationtest-cross-validation-and-leakage-).

---

## 12. Random Seed & Reproducibility 🟡

### The problem

Shuffling is random, so each run gives a different split and a slightly different accuracy. *"I don't want my model to give different accuracy at different times."*

### Everyday picture

A music app's shuffle seems random, but suppose you could type a "shuffle code" so that the same code always produces the same song order. Share the code with a friend and they hear the same order. A **seed** is that code.

### What a seed really is

Computers produce "random" numbers with a **deterministic formula** (they are **pseudo-random**): each number is computed from the previous one. The **seed** is the **starting value** of that formula. **Same seed → same sequence of "random" numbers → same shuffle → same split → same results.**

**Q (class): what is a seed? Must it be less than 150?** No. *"The seed value has no connection with the data points."* `random_state=42` and `random_state=2026` both work for 150 rows; the seed is just an ID for one particular random sequence. (42 is popular only as a joke from *The Hitchhiker's Guide to the Galaxy*.)

> 🔍 **Correction of the class analogy:** in class the seed was compared to "how many times you shuffle the dice before throwing". It is closer to fixing the **exact way** the dice are shuffled, so that the same throw happens every time. The seed does not control "how much" randomness there is; it makes the randomness **repeatable**.

From the companion notebook (iris, 80/20 split, no stratify, logistic regression):

```text
seed= 0  first test row: [5.8, 2.8, 5.1, 2.4]  accuracy=1.000
seed= 1  first test row: [5.8, 4.0, 1.2, 0.2]  accuracy=0.967
seed=42  first test row: [6.1, 2.8, 4.7, 1.2]  accuracy=1.000
seed=42  first test row: [6.1, 2.8, 4.7, 1.2]  accuracy=1.000   ← identical: reproducible
```

Seed 42 twice gives the identical split and accuracy. Seeds 0 and 1 give different splits and different accuracies.

💡 Because accuracy changes with the seed, **one split gives a noisy estimate**. **Cross-validation** ([Section 18.2](#182-k-fold-cross-validation)) averages over several splits.

**Where it is used.** Research papers report their seeds so others can reproduce results; companies fix seeds so that a model retrained tomorrow can be compared fairly with today's.

---

## 13. Training vs Fine-tuning 🟡

A student asked whether the model could "decide the features" and then be **fine-tuned** to perform better. The professor separated the two ideas.

### Everyday picture

A doctor first trains for years in general medicine (training). Later they spend a shorter time specialising in cardiology, building on what they already know (fine-tuning). Nobody specialises before the general training.

| | Training | Fine-tuning |
|---|---|---|
| Starts from | Fresh (random or default) parameters | An **already trained** model |
| When | First | **Always after** at least one round of training |
| Data | The original task's data | New data for the new or changed task (usually less) |
| Example | Train a sentiment model on positive/negative reviews | Adapt it to also predict **neutral**, using new labelled neutral examples |

*"You have never trained the model for neutral, so it will never give you the neutral case."* A model can only output classes it has seen in training. Fine-tuning on new labelled data teaches it the new case. *"Fine-tuning always comes after the training."* ([Note 11: Transfer Learning](11-Transfer-Learning.md) does this properly.)

**Where it is used.** Almost every modern language or image model is a large pre-trained model fine-tuned for a specific job (a bank's complaint classifier, a hospital's X-ray model).

---

## 14. Homework: load_digits 🟢

> *"Practise this whole notebook, and along with load_iris, do the exercise for load_digits (or any other dataset from scikit-learn). We will come back to this notebook in the next class."*

**About the dataset.** 1,797 small images of handwritten digits 0–9. *"If all of us write 0, 1, 2 in our own style, a system has to identify which digit is written."* Each image is **8×8 pixels**; each pixel's darkness is a number from 0 to 16. Laying the 64 pixel numbers out in one row ("flattening") gives **64 features** per image. **10 classes** (the digits). The professor asked students to first read the dataset description: how many classes, what they are.

**Steps:** swap `load_iris` for `load_digits` and keep the rest of the pipeline. Try it yourself first; the full solution is Part C of the [companion notebook](code/02_ml_pipeline_hands_on.ipynb).

**Notebook solution:** stratified 80/20 split (seed 42), StandardScaler fitted on train, logistic regression (`max_iter=2000`) → **accuracy 0.9722** (350 of 360 test images). The notebook also shows the confused digits: with seed 42, most errors are 8 ↔ 1 (6 of the 10 mistakes).

**Extensions to try:**

1. Swap `LogisticRegression` for `KNeighborsClassifier` or `SVC` and compare.
2. Train on only 10% of the data. How does accuracy change?
3. Plot the misclassified images. Would *you* have got them right?

**Where it is used.** Reading handwritten postal codes and bank cheques was one of the first large commercial uses of machine learning (the MNIST dataset, a bigger 28×28 version, became the standard benchmark).

---

## 15. Logistic Regression: Theory and Proofs 🟡→🔴

Section 6 used logistic regression as a black box. This section opens the box.

> 🧭 **How to read this section.** Sections 15.1–15.5 need only the refreshers in [Section 1.2](#12-background-you-need-one-line-refreshers) ($`e`$, $`\ln`$, probability, and the idea of a slope). Sections 15.6–15.8 are 🔴, and 15.9–15.10 are previews: read them after the classification lectures ([Note 04](04-Supervised-Learning-Classification.md)) if they feel heavy now. Each subsection starts with an **In plain words** paragraph that gives the idea without formulas.

Everything here is standard textbook material (Jurafsky & Martin, Ch. "Logistic Regression"; Bishop, Ch. 4); the full lecture treatment comes in the classification unit, so the proofs are marked 🔴 where they go beyond what was shown in class.

### 15.1 From probability to log-odds

**In plain words.** A straight-line formula like $`w^\top x + b`$ can produce any number, −1,000 or +1,000. A probability must stay between 0 and 1. So instead of predicting the probability directly, we predict a stretched version of it that *can* be any number, and convert back. Betting language gives the stretch: "odds of 4 to 1" means the event is 4 times as likely to happen as not.

A probability $`p \in (0, 1)`$ cannot be modelled directly by a linear function $`w^\top x + b`$, because a line takes every value in $`(-\infty, \infty)`$. Two transformations stretch $`p`$ onto the whole real line:

1. **Odds:** $`\text{odds} = \frac{p}{1-p} \in (0, \infty)`$. A probability of 0.8 is odds of 4 ("4 to 1").
2. **Log-odds (logit):** $`\text{logit}(p) = \ln\frac{p}{1-p} \in (-\infty, \infty)`$. For $`p = 0.8`$, $`\ln 4 = 1.3863`$; for $`p = 0.2`$, $`\ln 0.25 = -1.3863`$ (symmetric).

**Modelling assumption.** The log-odds of the positive class is linear in the features:

```math
\ln\frac{p}{1-p} = w^\top x + b = z
```

**Derivation of the sigmoid.** Solve for $`p`$:

```math
\begin{aligned}
\frac{p}{1-p} &= e^{z} \\
p &= e^{z}(1-p) = e^{z} - p\,e^{z} \\
p\,(1 + e^{z}) &= e^{z} \\
p &= \frac{e^{z}}{1+e^{z}} = \frac{1}{1+e^{-z}} = \sigma(z)
\end{aligned}
```

So the sigmoid is not an arbitrary "squashing" choice: it is exactly the inverse of the logit. This is why the method is called logistic **regression**: it is a linear regression on the log-odds scale.

**Interpreting a weight.** Raise feature $`x_j`$ by 1 with everything else fixed. The log-odds rise by $`w_j`$, so the odds are **multiplied by** $`e^{w_j}`$. In the class demo, $`w_{\text{verb}} = 0.650`$ gives $`e^{0.650} = 1.9155`$: each extra verb nearly doubles the odds of "positive". $`w_{\text{word}} = 0.382`$ gives a factor $`e^{0.382} = 1.4652`$ per extra word. (With 5 training rows these weights mean nothing about English; the interpretation rule is what matters.)

### 15.2 Properties of the sigmoid

**In plain words.** The sigmoid is an S-shaped "dimmer switch": far left it is fully off (0), far right fully on (1), and in the middle it changes smoothly, passing exactly 0.5 at $`z = 0`$.

![Sigmoid, its derivative, and the per-sample cross-entropy loss](images/02_sigmoid_bce.png)

*From [`code/figures_02.py`](code/figures_02.py). Left: the sigmoid. Middle: its slope, largest (0.25) at $`z = 0`$. Right: the per-sample loss explained in [Section 15.4](#154-binary-cross-entropy-from-maximum-likelihood).*

| Property | Statement | Why it matters |
|---|---|---|
| Range | $`0 < \sigma(z) < 1`$ | Output is a valid probability |
| Midpoint | $`\sigma(0) = 0.5`$ | Threshold 0.5 ⇔ $`z = 0`$ |
| Symmetry | $`\sigma(-z) = 1 - \sigma(z)`$ | $`P(y=0)`$ has the same form |
| Monotone | $`z_1 < z_2 \Rightarrow \sigma(z_1) < \sigma(z_2)`$ | Ranking by $`z`$ = ranking by $`p`$ (so ROC-AUC is the same for both) |
| Derivative | $`\sigma'(z) = \sigma(z)\,(1-\sigma(z)) \le 0.25`$ | Makes the gradient of the loss very simple |

**Proof of the derivative.**

```math
\sigma'(z) = \frac{d}{dz}\,(1+e^{-z})^{-1} = \frac{e^{-z}}{(1+e^{-z})^2} = \underbrace{\frac{1}{1+e^{-z}}}_{\sigma(z)}\cdot\underbrace{\frac{e^{-z}}{1+e^{-z}}}_{1-\sigma(z)}
```

The second factor is $`1 - \sigma(z)`$ because $`1 - \frac{1}{1+e^{-z}} = \frac{e^{-z}}{1+e^{-z}}`$. The product $`s(1-s)`$ is maximised at $`s = 0.5`$, giving 0.25.

**Proof of the symmetry.** $`1 - \sigma(z) = \frac{e^{-z}}{1+e^{-z}} = \frac{1}{e^{z}+1} = \sigma(-z)`$ (multiply top and bottom by $`e^{z}`$).

### 15.3 The decision boundary is a hyperplane

**In plain words.** The border between the two predicted classes is where the model is exactly 50/50. Because the score is a weighted sum, that border is always flat: a line in 2-D, a plane in 3-D ([Section 9](#9-decision-boundary-) showed it for the class demo).

Because $`\sigma`$ is monotone with $`\sigma(0) = 0.5`$:

```math
\hat{y} = 1 \iff \sigma(w^\top x + b) \ge 0.5 \iff w^\top x + b \ge 0
```

The set $`\{x : w^\top x + b = 0\}`$ is a line in 2-D, a plane in 3-D, a **hyperplane** in general. Three consequences:

- **Any threshold gives a parallel hyperplane.** $`\sigma(z) \ge t \iff z \ge \ln\frac{t}{1-t}`$. Changing $`t`$ shifts the boundary but never rotates or bends it. For $`t = 0.9`$ the boundary is $`w^\top x + b = \ln 9 = 2.1972`$.
- **Confidence grows with distance.** The signed distance from $`x`$ to the boundary is $`\frac{w^\top x + b}{\lVert w\rVert}`$, where $`\lVert w\rVert = \sqrt{w_1^2 + w_2^2 + \dots}`$ is the length of the weight vector. Far from the boundary $`\lvert z\rvert`$ is large and $`p`$ is near 0 or 1; on the boundary $`p = 0.5`$.
- **Logistic regression cannot draw curved boundaries** in the original features. XOR-shaped data defeats it unless non-linear features (products, squares, n-grams, embeddings) are added. This links back to the class plot: with `word_count` and `verb_count` no straight line separates the 5 reviews.

### 15.4 Binary cross-entropy from maximum likelihood

**In plain words.** How do we score a probability forecaster? A weather forecaster who said "90% rain" on a day it rained did well; one who said "1% rain" on that day did terribly. **Maximum likelihood** picks the weights that make the labels we actually observed as probable as possible. Taking $`-\ln`$ of each probability turns this into a **loss** (a penalty to minimise): small when the model gave the true label a high probability, huge when it was confidently wrong.

**Tiny example first.** Two reviews: a positive one the model gives $`p = 0.8`$, and a negative one it gives $`p = 0.3`$ (so it gives "negative" probability 0.7). The probability of seeing exactly these two labels is $`0.8 \times 0.7 = 0.56`$. The loss is the average of $`-\ln 0.8 = 0.2231`$ and $`-\ln 0.7 = 0.3567`$, i.e. 0.2899. Better weights would raise 0.56 and lower 0.2899. The formulas below just write this for $`n`$ reviews.

Each label is a coin flip whose bias depends on $`x`$: $`y_i \sim \text{Bernoulli}(p_i)`$ with $`p_i = \sigma(w^\top x_i + b)`$. The probability of the observed label can be written in one line, because the exponent switches the right factor on:

```math
P(y_i \mid x_i) = p_i^{\,y_i}\,(1-p_i)^{\,1-y_i} \qquad (y_i = 1 \Rightarrow p_i,\quad y_i = 0 \Rightarrow 1-p_i)
```

**Assumption:** the $`n`$ samples are independent. Then the likelihood is a product ($`\prod`$ means "multiply all of these", just as $`\sum`$ means "add"), and the log turns it into a sum:

```math
\begin{aligned}
L(w,b) &= \prod_{i=1}^{n} p_i^{\,y_i}(1-p_i)^{\,1-y_i} \\
\ln L(w,b) &= \sum_{i=1}^{n} \big[\,y_i \ln p_i + (1-y_i)\ln(1-p_i)\,\big]
\end{aligned}
```

Maximising $`\ln L`$ is the same as minimising its negative average, the **binary cross-entropy (log loss)**:

```math
J(w,b) = -\frac{1}{n}\sum_{i=1}^{n} \big[\,y_i \ln p_i + (1-y_i)\ln(1-p_i)\,\big]
```

**Behaviour of one term.** For a positive example the loss is $`-\ln p`$: 0.1054 at $`p = 0.9`$, 0.6931 at $`p = 0.5`$, 4.6052 at $`p = 0.01`$. Confident mistakes are punished without bound, which is exactly what a probability model should do.

**Why not mean squared error?** With $`p = \sigma(z)`$, the MSE gradient carries an extra factor $`\sigma'(z)`$, which is almost 0 when $`\lvert z\rvert`$ is large. A confidently wrong prediction then learns almost nothing ("vanishing gradient"), and the MSE surface in $`w`$ is not convex. Cross-entropy cancels that factor (next subsection).

### 15.5 The gradient

**In plain words.** Picture standing on a hillside in fog, wanting to reach the valley floor (the lowest loss). You cannot see the valley, but you can feel which way the ground slopes under your feet. The **gradient** is that slope: it points uphill, so you take a small step the opposite way, and repeat. The step size is the **learning rate** $`\eta`$ (eta). This is **gradient descent** ([Note 03](03-Supervised-Learning-Regression.md) treats it in depth for regression).

**Notation.** $`\frac{\partial \ell}{\partial z}`$ ("partial derivative") is the slope of $`\ell`$ when only $`z`$ moves and everything else is held fixed. The **gradient** $`\nabla_{w} J`$ is the list of partial derivatives $`\big(\frac{\partial J}{\partial w_1}, \frac{\partial J}{\partial w_2}, \dots\big)`$, one per weight. $`X`$ is the data matrix (one row per sample), $`X^\top`$ is its transpose (rows and columns swapped), and $`p - y`$ is the vector of errors $`p_i - y_i`$.

**Step 1: derivative with respect to z for one sample.** Using $`\frac{dp}{dz} = p(1-p)`$ (proved in Section 15.2):

```math
\begin{aligned}
\ell &= -\big[y\ln p + (1-y)\ln(1-p)\big] \\
\frac{\partial \ell}{\partial z} &= -\Big[\frac{y}{p} - \frac{1-y}{1-p}\Big]\,p(1-p) = -\big[y(1-p) - (1-y)p\big] = p - y
\end{aligned}
```

**Step 2: chain rule.** Since $`z = w^\top x + b`$, $`\frac{\partial z}{\partial w_j} = x_j`$ and $`\frac{\partial z}{\partial b} = 1`$. Averaging over samples:

```math
\nabla_{w} J = \frac{1}{n}\sum_{i=1}^{n} (p_i - y_i)\,x_i = \frac{1}{n}X^\top(p - y), \qquad \frac{\partial J}{\partial b} = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i)
```

This is **the same form as linear regression's MSE gradient** (Note 03), with prediction $`p_i`$ in place of $`\hat{y}_i`$: error times input. Each sample pushes $`w`$ in the direction of $`x_i`$, weighted by how wrong it was.

**Gradient descent update** (learning rate $`\eta`$): $`w \leftarrow w - \eta\,\nabla_{w}J`$, $`b \leftarrow b - \eta\,\partial J/\partial b`$. Worked numerically in WE6 below and in notebook Part J (checked against finite differences).

### 15.6 Convexity: one global minimum 🔴

**In plain words.** The loss surface of logistic regression is shaped like a **bowl**, with one lowest point and no other dips to get trapped in. So walking downhill always ends at the best answer.

Differentiate the gradient once more to get the matrix of second derivatives $`H`$ (the **Hessian**; it measures the curvature of the surface). With $`S = \text{diag}\big(p_1(1-p_1), \dots, p_n(1-p_n)\big)`$:

```math
H = \nabla^2_{w} J = \frac{1}{n}X^\top S X, \qquad v^\top H v = \frac{1}{n}\sum_{i=1}^{n} p_i(1-p_i)\,(x_i^\top v)^2 \ \ge 0 \quad \text{for every } v
```

Every term is a non-negative weight times a square, so $`H`$ is positive semi-definite and $`J`$ is **convex**. Hence any point where the gradient is zero is a global minimum, and gradient descent with a small enough step cannot get stuck in a bad local minimum. Notebook Part L confirms this: plain gradient descent and scikit-learn's L-BFGS solver reach the same intercept (0.3432) and weights that agree to about 0.01, with identical test accuracy (0.9591).

### 15.7 Why there is no closed-form solution 🔴

**In plain words.** For straight-line regression there is a formula that gives the best weights in one go. For logistic regression no such formula exists, so the computer must walk downhill step by step (that is what `fit` is doing inside).

For linear regression, setting the gradient to zero gives linear equations, $`X^\top X w = X^\top y`$, solved in one step (normal equation, Note 03). For logistic regression the stationarity condition is

```math
\sum_{i=1}^{n}\big(\sigma(w^\top x_i + b) - y_i\big)\,x_i = 0
```

and $`w`$ sits inside the non-linear $`\sigma`$ in every term. There is no algebraic way to isolate $`w`$, so the minimum is found **iteratively**: gradient descent, Newton's method (which for this loss is called IRLS, iteratively re-weighted least squares, $`w \leftarrow w - H^{-1}\nabla J`$), or quasi-Newton methods such as L-BFGS (scikit-learn's default `solver="lbfgs"`).

### 15.8 Separable data: the weights run away 🔴

**In plain words.** If some straight line already separates the two classes perfectly, the model can always lower its loss a little more by becoming *more confident* (making the weights bigger, which makes the S-curve steeper). It never stops: the "best" weights are infinitely large.

**Claim.** If some $`(w, b)`$ classifies every training point correctly, the unregularised loss has **no minimiser**; its infimum (greatest lower bound) is 0 and is approached only as $`\lVert w\rVert \to \infty`$.

**Proof.** Write labels as $`s_i = 2y_i - 1 \in \{-1, +1\}`$; then the per-sample loss is $`\ln(1 + e^{-s_i z_i})`$. Perfect separation means the margins $`m_i = s_i(w^\top x_i + b)`$ are all positive. Scaling the parameters by $`c > 1`$ gives loss $`\frac{1}{n}\sum_i \ln(1 + e^{-c\,m_i})`$, which is strictly decreasing in $`c`$ and tends to 0 as $`c \to \infty`$. So the loss gets arbitrarily close to 0. But every term $`\ln(1 + e^{-s_i z_i})`$ is strictly positive, so no finite $`(w, b)`$ has loss 0. A minimum would have to be 0, and 0 is never reached: no finite minimiser exists. ∎

In practice the solver stops at a huge $`\lVert w\rVert`$ and outputs probabilities of exactly 0 or 1. Text data with 100,000+ TF-IDF features is almost always separable, which is one reason regularisation is on by default.

### 15.9 Regularisation and the parameter C

**In plain words.** Attach a rubber band from every weight to zero. The data pulls the weights to fit the training examples; the rubber band pulls them back to keep the model simple and calm. $`C`$ sets how strong the data's pull is compared with the rubber band.

scikit-learn minimises (L2 penalty, the default):

```math
\min_{w,b}\ \frac{1}{2}\lVert w\rVert^2 + C\sum_{i=1}^{n}\ln\!\big(1 + e^{-s_i(w^\top x_i + b)}\big)
```

- $`C`$ is the **inverse** regularisation strength. Small $`C`$: the penalty dominates, weights are pulled toward 0, the model is simpler (risk of underfitting). Large $`C`$: the data term dominates (risk of overfitting).
- The penalty makes the objective **strictly convex**, so the minimiser exists and is unique even for separable data (fixes 15.8).
- An **L1** penalty uses $`\lVert w\rVert_1 = \lvert w_1\rvert + \lvert w_2\rvert + \dots`$ instead and drives many weights exactly to 0, which performs feature selection (beyond syllabus here). In scikit-learn 1.8 and later it is set with `l1_ratio=1` and a solver that supports it (`solver="saga"` or `"liblinear"`); older versions used `penalty="l1"`, which now gives a deprecation warning.
- $`C`$ is a hyperparameter, so it is chosen by cross-validation. Notebook Part C on movie reviews: $`C = 0.1, 1, 10, 100`$ gives mean CV accuracy 0.8387, 0.8588, 0.8738, 0.8781.
- 🔴 Bayesian reading: L2 regularisation is maximum a posteriori estimation with a Gaussian prior on $`w`$.

### 15.10 More than two classes (preview)

**In plain words.** With three classes (iris), give every class its own score and turn the three scores into three probabilities that add up to 1. The class with the largest probability wins.

With $`K`$ classes, each class gets its own score $`z_k = w_k^\top x + b_k`$, and the **softmax** turns scores into probabilities: $`P(y = k \mid x) = \frac{e^{z_k}}{\sum_{j} e^{z_j}}`$. The loss becomes categorical cross-entropy, $`-\ln P(y = \text{true class} \mid x)`$. For $`K = 2`$ softmax reduces to the sigmoid of $`z_1 - z_0`$. This is what `LogisticRegression` did on iris (Section 11).

---

## 16. Classification Metrics in Depth 🟡

**In plain words.** [Section 8](#8-step-5-evaluation-accuracy--confusion-matrix-) introduced accuracy, the confusion matrix, precision and recall. Different metrics answer different questions, and the right one depends on **which mistake costs more**: a missed cancer (false negative) or a real e-mail sent to spam (false positive). Every metric below is built from the same four counts.

### 16.1 Every metric from four counts

All binary metrics below are ratios of the four cells $`TP, FP, FN, TN`$ ($`n`$ = total, $`P = TP + FN`$ actual positives, $`N = FP + TN`$ actual negatives).

| Metric (synonyms) | Formula | Question it answers |
|---|---|---|
| Accuracy | $`\frac{TP+TN}{n}`$ | What fraction of all predictions are right? |
| Precision (PPV) | $`\frac{TP}{TP+FP}`$ | When the model says "positive", how often is it right? |
| Recall (sensitivity, TPR, hit rate) | $`\frac{TP}{TP+FN}`$ | Of the real positives, how many did we catch? |
| Specificity (TNR) | $`\frac{TN}{TN+FP}`$ | Of the real negatives, how many did we correctly clear? |
| False positive rate (fall-out) | $`\frac{FP}{FP+TN} = 1 - \text{spec}`$ | How often is a negative raised as an alarm? |
| Negative predictive value | $`\frac{TN}{TN+FN}`$ | When the model says "negative", how often is it right? |
| F1 | $`\frac{2PR}{P+R} = \frac{2TP}{2TP+FP+FN}`$ | One number balancing precision and recall |
| F-beta | $`\frac{(1+\beta^2)PR}{\beta^2P+R}`$ | Like F1, but recall counts $`\beta`$ times as much |
| Balanced accuracy | $`\frac{\text{recall} + \text{specificity}}{2}`$ | Accuracy as if the classes were equally frequent |
| MCC (Matthews) | $`\frac{TP\cdot TN - FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}`$ | Correlation between prediction and truth, in [−1, 1] |

(In the F-formulas, $`P`$ and $`R`$ are precision and recall.)

**Memory hook.** Precision and recall share the numerator $`TP`$. Precision divides by the **predicted** positives (column of the confusion matrix), recall by the **actual** positives (row).

### 16.2 Why F1 uses the harmonic mean

**Derivation of the count form.** Substitute $`P = \frac{TP}{TP+FP}`$ and $`R = \frac{TP}{TP+FN}`$:

```math
F_1 = \frac{2PR}{P+R} = \frac{2\,\frac{TP^2}{(TP+FP)(TP+FN)}}{\frac{TP(TP+FN) + TP(TP+FP)}{(TP+FP)(TP+FN)}} = \frac{2TP}{2TP+FP+FN}
```

So F1 ignores $`TN`$ completely: it is a score about the positive class only.

**Why harmonic?** For positive numbers, harmonic ≤ geometric ≤ arithmetic mean, with equality only when $`P = R`$. The harmonic mean is dragged toward the **smaller** value. A useless "flag everything" classifier on a 1%-positive problem has $`P = 0.01, R = 1`$: arithmetic mean 0.505 (looks fine), F1 $`= \frac{2(0.01)(1)}{1.01} = 0.0198`$ (correctly terrible). Also, F1 is the reciprocal of the average of the reciprocals: $`\frac{1}{F_1} = \frac{1}{2}\big(\frac{1}{P} + \frac{1}{R}\big)`$.

**F-beta.** $`F_\beta = \frac{(1+\beta^2)\,TP}{(1+\beta^2)\,TP + \beta^2 FN + FP}`$. A false negative is weighted $`\beta^2`$ times as much as a false positive. $`F_2`$ suits screening (misses are worse); $`F_{0.5}`$ suits spam filtering (false alarms are worse).

### 16.3 Precision depends on prevalence; recall does not

Let $`\pi`$ = fraction of positives (prevalence). By Bayes' rule,

```math
\text{Precision} = P(y=1 \mid \hat{y}=1) = \frac{\text{recall}\cdot\pi}{\text{recall}\cdot\pi + (1-\text{specificity})(1-\pi)}
```

Recall and specificity are properties of the classifier on each class separately, so they do not change when the class mix changes. Precision mixes the two classes, so the **same classifier** has lower precision when positives become rarer. Example (recall 0.90, specificity 0.95): precision is 0.6667 at $`\pi = 0.10`$, 0.1538 at $`\pi = 0.01`$ and 0.0829 at $`\pi = 0.005`$. This is the base-rate effect behind the medical case study in [Section 24](#24-real-world-case-studies-).

### 16.4 Multi-class averaging

For $`K`$ classes, compute precision, recall and F1 **per class** (one-vs-rest), then average:

- **Macro:** plain mean over classes. Every class counts equally, so small classes matter.
- **Weighted:** mean weighted by class support.
- **Micro:** pool all TP, FP, FN first. For single-label multi-class problems, micro-F1 = micro-precision = micro-recall = **accuracy** (every wrong prediction is one FP for some class and one FN for another).

`classification_report` prints all of these (see notebook Part D; it also prints per-class rows, where "recall of class neg" is the specificity of class pos).

---

## 17. ROC, AUC, PR Curves and Choosing the Threshold 🟡→🔴

**In plain words.** The 0.5 threshold is like the sensitivity dial on a smoke alarm. Turn it down (low threshold) and the alarm rings for every bit of toast: it catches every fire (high recall) but with many false alarms (low precision). Turn it up and it stays quiet more often: fewer false alarms, more missed fires. A **curve** shows what happens at every dial position at once, so models can be compared without picking a threshold first.

A logistic model outputs a **score** $`p`$. The confusion matrix exists only after a threshold $`t`$ is chosen. Curves summarise **all thresholds at once**.

![Precision, recall and F1 versus threshold; ROC and PR curves on synthetic scores with 10% positives](images/02_threshold_roc_pr.png)

*Synthetic scores, 900 negatives and 100 positives, produced by `code/figures_02.py`. Raising $`t`$ trades recall for precision; F1 peaks in between. ROC-AUC is 0.902; the PR baseline is the prevalence 0.1.*

### 17.1 ROC curve

Sort samples by score and lower $`t`$ from $`+\infty`$ to $`-\infty`$. At each $`t`$, plot $`(\text{FPR}, \text{TPR})`$. The curve starts at $`(0, 0)`$ (nothing flagged) and ends at $`(1, 1)`$ (everything flagged). Each positive passed moves it **up** by $`1/P`$, each negative moves it **right** by $`1/N`$.

- The diagonal TPR = FPR is a random scorer.
- A perfect scorer goes straight up to $`(0, 1)`$ and then right.
- A curve below the diagonal means the scores are inverted.

### 17.2 AUC equals a ranking probability 🔴

**Theorem.** ROC-AUC = probability that a randomly chosen positive gets a higher score than a randomly chosen negative (ties count ½):

```math
\text{AUC} = \frac{1}{P\cdot N}\sum_{i:\,y_i=1}\ \sum_{j:\,y_j=0}\Big(\mathbb{1}[s_i > s_j] + \tfrac{1}{2}\,\mathbb{1}[s_i = s_j]\Big)
```

Here $`s_i`$ is the score of sample $`i`$, $`P`$ and $`N`$ are the numbers of positives and negatives, and $`\mathbb{1}[\text{condition}]`$ is 1 when the condition is true and 0 otherwise.

**Proof sketch.** The curve moves right by $`1/N`$ exactly once per negative $`j`$. That horizontal step happens at height $`\text{TPR} = \frac{\#\{\text{positives with } s_i > s_j\}}{P}`$, so it adds a rectangle of area $`\frac{1}{N}\cdot\frac{\#\{i : s_i > s_j\}}{P}`$. Summing over all negatives counts the correctly ordered (positive, negative) pairs and divides by $`P\cdot N`$. A tie makes the step diagonal and contributes half a rectangle. ∎

Consequences:

- AUC uses **only the ranking**. Any monotone transform of the scores (for example $`z`$ instead of $`p`$) gives the same AUC. It says nothing about whether the probabilities are calibrated.
- AUC does not depend on prevalence, because TPR and FPR are each computed within one class.
- Notebook Part E verifies the theorem on 400 test reviews: the pairwise count and `roc_auc_score` both give 0.9546.
- In credit scoring the same number is reported as the **Gini coefficient** $`= 2\,\text{AUC} - 1`$.

### 17.3 Precision–recall curve and average precision

Plot precision against recall as $`t`$ varies. The random baseline is a horizontal line at the **prevalence** $`\pi`$ (a random flagger is right $`\pi`$ of the time), not 0.5. **Average precision** summarises it as $`\text{AP} = \sum_k (R_k - R_{k-1})\,P_k`$, the precision at each threshold weighted by the recall gained.

**When to prefer PR over ROC.** When positives are rare, FPR stays tiny even with many false alarms (its denominator $`N`$ is huge), so ROC looks optimistic. Precision exposes those false alarms directly. Notebook Part K: with 9% positive reviews the test ROC-AUC is 0.8668 but AP is only 0.4958.

### 17.4 Choosing the threshold

The threshold is a **decision**, not a property of the model. Four principled ways:

1. **Equal costs, calibrated probabilities:** $`t = 0.5`$ minimises the expected error rate.
2. **Cost-based (derivation).** Let a false negative cost $`C_{FN}`$ and a false positive $`C_{FP}`$ (correct decisions cost 0). For a sample with probability $`p`$ of being positive, predicting "negative" has expected cost $`p\,C_{FN}`$ and predicting "positive" has expected cost $`(1-p)\,C_{FP}`$. Predict positive when it is cheaper:

```math
(1-p)\,C_{FP} < p\,C_{FN} \iff p > t^{*} = \frac{C_{FP}}{C_{FP} + C_{FN}}
```

With $`C_{FN} = 20, C_{FP} = 1`$ (missed disease), $`t^{*} = 1/21 = 0.0476`$. With $`C_{FP} = 10, C_{FN} = 1`$ (real e-mail lost in spam), $`t^{*} = 10/11 = 0.9091`$. Equal costs give 0.5, recovering rule 1.

3. **Constraint-based:** "the lowest threshold that keeps precision ≥ 0.90" (notebook Part F picks $`t = 0.540`$) or "recall ≥ 0.95".
4. **Metric-maximising:** the $`t`$ that maximises F1 or $`F_\beta`$ (notebook Part K picks $`t = 0.2117`$ on 9%-positive data).

**Rule:** choose $`t`$ on **validation or out-of-fold** predictions, never on the test set. The threshold is a hyperparameter, and tuning it on test data is test-set leakage (Section 18.4).

---

## 18. Train/Validation/Test, Cross-Validation and Leakage 🟡

**In plain words.** Studying for an exam: the textbook exercises are the **training set**, the mock tests you use to decide what to revise are the **validation set**, and the final exam is the **test set**. If you see the final exam paper in advance (**leakage**), your mark no longer shows what you know.

### 18.1 Three sets, three jobs

| Set | Used for | Touched |
|---|---|---|
| Training | Fitting parameters ($`w, b`$; TF-IDF vocabulary and IDF; scaler mean and std) | Many times |
| Validation | Choosing hyperparameters ($`C`$, threshold, features, model family) | Many times |
| Test | One final, unbiased estimate of performance on new data | **Once** |

**Why the test set must be used only once.** Each evaluation is a noisy estimate. If 20 models are compared on the same test set and the best one is reported, the reported score is the *maximum of 20 noisy numbers*, which is biased upward ("winner's curse"). Once a decision has been made by looking at the test score, that set has become a validation set.

### 18.2 k-fold cross-validation

![One hold-out split vs 5-fold cross-validation, drawn as coloured blocks](images/02_kfold.png)

*From [`code/figures_02_beginner.py`](code/figures_02_beginner.py). In 5-fold CV the model is trained 5 times; each time a different fifth is held out for scoring.*

When data is small, a single validation split is wasteful and noisy (Section 12 showed iris accuracy moving from 0.967 to 1.000 with the seed). **k-fold CV** fixes both:

1. Shuffle, then split the training data into $`k`$ equal folds.
2. For $`i = 1, \dots, k`$: train on the other $`k-1`$ folds, evaluate on fold $`i`$, obtaining score $`s_i`$.
3. Report $`\bar{s} = \frac{1}{k}\sum_i s_i`$ and the spread $`\text{sd} = \sqrt{\frac{1}{k}\sum_i (s_i - \bar{s})^2}`$.

Every sample is used for validation exactly once and for training $`k-1`$ times. The cost is $`k`$ model fits. Typical values are $`k = 5`$ or 10; $`k = n`$ is leave-one-out (LOOCV), nearly unbiased but expensive and high-variance.

> 💡 **Two kinds of "std".** scikit-learn's `cv_results_["std_test_score"]` and `np.std` use the population formula (divide by $`k`$). The sample formula divides by $`k-1`$. The *standard error of the mean* is $`\text{sd}/\sqrt{k}`$, smaller still. Fold scores are not independent (training folds overlap), so all of these are rough, but they show whether a 0.5% difference between two models is meaningful (usually not).

### 18.3 Stratified k-fold

Plain k-fold can, by chance, give a fold with very few positives. **Stratified** k-fold splits each class separately so every fold keeps the overall class proportions. With 1,000 samples and 5% positives, an 80/20 stratified split puts exactly 40 positives in training and 10 in test. It is scikit-learn's default for classifiers when `cv` is an integer, and it is essential for imbalanced or small data. Related splitters:

- **GroupKFold:** all rows from one patient, user or product stay in the same fold.
- **TimeSeriesSplit:** always train on the past and validate on the future.
- **Nested CV** 🔴: an inner CV loop tunes hyperparameters, an outer loop estimates the performance of the whole tuning procedure.

### 18.4 A taxonomy of data leakage

**Leakage** = any information at training or model-selection time that will not be available when the model is used for real. It makes validation scores optimistic, sometimes wildly.

| Type | What happens | Example | Fix |
|---|---|---|---|
| Pre-processing leakage | Scaler, imputer or TF-IDF vocabulary/IDF fitted on all data before the split | Test means and stds shape the training inputs | Split first; put pre-processing inside a `Pipeline` |
| Feature-selection leakage | Features chosen using labels of all rows | Notebook Part I-2: pure noise scores 0.880 ± 0.081 instead of the honest 0.520 ± 0.075 | Do selection inside each CV fold |
| Target leakage | A feature is a consequence of the label | "refund_issued" when predicting "complaint"; a lab test ordered only after diagnosis | Ask "would I know this at prediction time?" |
| Temporal leakage | Random split on time-ordered data | Training on next month's prices to predict this month | Out-of-time split, `TimeSeriesSplit` |
| Group/duplicate leakage | The same entity (or a near-copy) appears in train and test | Same patient's scans, reposted reviews | `GroupKFold`, de-duplication |
| Test-set reuse | Hyperparameters or threshold tuned on the test set | Picking the threshold that maximises test F1 | Tune on validation or out-of-fold predictions |

Notebook Part I-1 shows the mild case: scaling before the split changed accuracy on 2 of 20 seeds (mean 0.9749 vs 0.9743), because the mean of feature 0 moved only from 14.1044 (train) to 14.1273 (all rows). The harm is not the size of the difference; it is that the number is no longer an honest estimate. Kapoor and Narayanan (2023) traced leakage in hundreds of published ML papers across many scientific fields.

---

## 19. Feature Scaling: The Maths 🟡

**In plain words.** If one feature is a person's income in rupees (tens of thousands) and another is their age in years (tens), a model that treats all numbers alike will think income matters far more, purely because of its units. Scaling puts every feature on a comparable ruler. The iris demo used `StandardScaler` ([Section 11](#pre-processing-standardscaler-preview)).

### 19.1 Three scalers

| Scaler | Formula (statistics from **train only**) | Result on train | Robust to outliers? |
|---|---|---|---|
| Standardisation (`StandardScaler`) | $`z = \frac{x - \mu}{\sigma}`$ | Mean 0, std 1 | No (mean and std are pulled by outliers) |
| Min-max (`MinMaxScaler`) | $`x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}`$ | Range [0, 1] | No (one extreme value squeezes the rest) |
| Robust (`RobustScaler`) | $`x' = \frac{x - \text{median}}{\text{IQR}}`$ | Median 0, IQR 1 | Yes |

**Proof that standardised data has mean 0 and variance 1.** $`\bar{z} = \frac{1}{n}\sum_i\frac{x_i-\mu}{\sigma} = \frac{1}{\sigma}\big(\bar{x} - \mu\big) = 0`$. $`\text{Var}(z) = \frac{1}{n}\sum_i\frac{(x_i-\mu)^2}{\sigma^2} = \frac{\sigma^2}{\sigma^2} = 1`$. (scikit-learn uses the population $`\sigma`$, dividing by $`n`$.)

**Test data can leave the training range.** With min-max fitted on a training range [20, 80], a test value of 95 maps to $`(95-20)/60 = 1.25`$. This is correct behaviour, not a bug: the test set must be transformed with the training parameters.

### 19.2 Why scaling matters for logistic regression

1. **Optimisation.** Gradient descent moves every weight with one learning rate. If one feature is in thousands (income) and another in units (age), the loss surface is a long thin valley and gradient descent zig-zags (same picture as the MSE contours in Note 03). Standardising makes the valley rounder and convergence faster.
2. **Regularisation.** The penalty $`\frac{1}{2}\lVert w\rVert^2`$ treats all weights equally. A feature measured in metres needs a weight 1,000 times larger than the same feature in millimetres, so it would be penalised much more. Scaling makes the penalty unit-free.
3. **Distance-based models** (kNN, SVM with RBF kernel, k-means) are dominated by the feature with the largest numbers unless features are scaled.

### 19.3 An invariance result 🔴

**Claim.** Without regularisation, standardising features does not change logistic regression's predictions (only its weights).

**Proof.** Let $`x'_j = (x_j - \mu_j)/\sigma_j`$. Given any $`(w, b)`$ in original units, define $`w'_j = w_j\sigma_j`$ and $`b' = b + \sum_j w_j\mu_j`$. Then

```math
w'^\top x' + b' = \sum_j w_j\sigma_j\frac{x_j-\mu_j}{\sigma_j} + b + \sum_j w_j\mu_j = \sum_j w_j x_j + b = w^\top x + b
```

Every model in one parametrisation has an exact twin in the other with the same $`z`$ for every input, so the minimum loss and the predictions coincide. ∎ With L2 regularisation the twin has a different penalty ($`\sum_j w_j^2\sigma_j^2`$ instead of $`\sum_j w_j^2`$), so the regularised solutions, and predictions, differ. That is why scaling matters in practice.

**Sparse text features.** TF-IDF matrices are sparse (most entries 0). Subtracting the mean would make every entry non-zero and blow up memory, so text pipelines use **row L2-normalisation** (built into `TfidfVectorizer`) instead of `StandardScaler`, or `StandardScaler(with_mean=False)`.

---

## 20. Text as Numbers: Bag-of-Words and TF-IDF 🟡

**In plain words.** Instead of three hand-picked counts, describe a review by **which words it contains**. Words that appear in nearly every review ("the", "product") say little; rare, specific words ("broke", "superb") are like fingerprints and get more weight.

The class demo turned a review into 2 numbers (word and verb counts) and scored 20%. The standard first upgrade is to let **every word be a feature**.

### 20.1 Bag-of-words (BoW)

Fix a vocabulary $`V`$ of $`\lvert V\rvert`$ words learnt from the **training** documents. Document $`d`$ becomes a vector in $`\mathbb{R}^{\lvert V\rvert}`$ (a list of $`\lvert V\rvert`$ numbers, one per vocabulary word) whose entry for term $`t`$ is the count $`\text{tf}(t, d)`$. Order is thrown away: "not good, bad" and "bad, not good" are identical bags. **n-grams** recover some order by also counting word pairs ("not good", "the best"); notebook Part G shows "the best" and "the worst" among the strongest features.

### 20.2 TF-IDF

Raw counts over-weight words such as "the", "movie" or "film" that appear in almost every review. **Inverse document frequency** down-weights them. With $`N`$ documents and $`\text{df}(t)`$ = number of documents containing $`t`$:

```math
\text{idf}_{\text{classic}}(t) = \ln\frac{N}{\text{df}(t)}, \qquad \text{idf}_{\text{sklearn}}(t) = \ln\frac{1+N}{1+\text{df}(t)} + 1
```

```math
\text{tfidf}(t, d) = \text{tf}(t, d)\cdot\text{idf}(t), \qquad v_d \leftarrow \frac{v_d}{\lVert v_d\rVert_2}
```

**Why each piece is there:**

- **ln N/df:** a term in every document gets $`\ln 1 = 0`$ (it cannot distinguish documents); a rare term gets a large weight. Information-theoretically, $`-\ln\frac{\text{df}}{N}`$ is the "surprise" of seeing the term in a random document.
- **+1 inside (smoothing):** behaves as if one extra document contained every term once, so a vocabulary term with $`\text{df} = 0`$ (possible when you pass a fixed `vocabulary=` list) cannot cause division by zero.
- **+1 outside:** keeps terms that appear in every document from being zeroed out completely.
- **L2 normalisation:** long and short reviews become comparable, and the dot product of two normalised vectors is their **cosine similarity**.
- **Sublinear tf** (`sublinear_tf=True`): uses $`1 + \ln\text{tf}`$ so that the 10th "great" adds less than the 1st. The notebook uses it.

### 20.3 Limitations

- No meaning: "excellent" and "superb" are unrelated dimensions (embeddings, Week 6+, fix this).
- Negation and sarcasm are only partly handled by bigrams.
- Very high-dimensional and sparse: the notebook vocabulary has 116,452 unigrams and bigrams for 1,600 reviews, so regularisation is essential (Section 15.8).
- The vocabulary is fixed at training time; new slang becomes invisible (out-of-vocabulary).

---

## 21. Worked Examples 🟡

### WE1. All metrics from three confusion matrices

**(a) Balanced, decent model.** $`TP = 40, FN = 10, FP = 5, TN = 45`$, $`n = 100`$.

- Accuracy $`= (40+45)/100 = 0.85`$
- Precision $`= 40/(40+5) = 40/45 = 0.8889`$
- Recall $`= 40/(40+10) = 0.80`$
- Specificity $`= 45/(45+5) = 0.90`$; FPR $`= 0.10`$
- F1 $`= \frac{2\cdot 40}{2\cdot 40 + 5 + 10} = 80/95 = 0.8421`$
- $`F_2 = \frac{5\,(0.8889)(0.80)}{4(0.8889) + 0.80} = \frac{3.5556}{4.3556} = 0.8163`$ (pulled toward recall, the lower value); $`F_{0.5} = 0.8696`$ (pulled toward precision)
- Balanced accuracy $`= (0.80 + 0.90)/2 = 0.85`$; MCC $`= \frac{40\cdot45 - 5\cdot10}{\sqrt{45\cdot50\cdot50\cdot55}} = \frac{1750}{2487.5} = 0.7035`$

*Sanity check:* classes are balanced (50/50), so accuracy and balanced accuracy agree, as they should.

**(b) The class demo.** True `[0,1,0,1,0]`, predicted `[1,0,1,0,0]`: $`TP = 0, FN = 2, FP = 2, TN = 1`$.

- Accuracy $`= 1/5 = 0.20`$; precision $`= 0/2 = 0`$; recall $`= 0/2 = 0`$; F1 $`= 0`$
- Specificity $`= 1/3 = 0.3333`$; balanced accuracy $`= (0 + 0.3333)/2 = 0.1667`$
- MCC $`= \frac{0\cdot 1 - 2\cdot 2}{\sqrt{2\cdot 2\cdot 3\cdot 3}} = \frac{-4}{6} = -0.6667`$

*Sanity check:* negative MCC and balanced accuracy below 0.5 mean the model is **worse than random**; flipping its outputs would score 0.8. With 5 training rows and uninformative features this is noise, not a systematic inversion.

**(c) Imbalanced: fraud detection.** 1,000 transactions, 10 frauds. $`TP = 8, FN = 2, FP = 40, TN = 950`$.

- Accuracy $`= 958/1000 = 0.958`$, which is *lower* than the 0.990 of "always predict not-fraud"
- Precision $`= 8/48 = 0.1667`$: only 1 alert in 6 is real
- Recall $`= 8/10 = 0.80`$; specificity $`= 950/990 = 0.9596`$
- F1 $`= \frac{16}{16 + 40 + 2} = 16/58 = 0.2759`$; $`F_2 = 0.4545`$; $`F_{0.5} = 0.1980`$
- Balanced accuracy $`= (0.80 + 0.9596)/2 = 0.8798`$; MCC $`= 0.3536`$

*Sanity check:* the trivial "never fraud" model has accuracy 0.990 but recall 0, F1 $`= 0/(0+0+10) = 0`$ and balanced accuracy 0.5; its precision and MCC are undefined (0/0; scikit-learn reports 0). Our model is far more useful despite lower accuracy. Accuracy ranks them the wrong way round. (All values checked in notebook Part M.)

### WE2. Sigmoid predictions with the class-demo weights

$`w = (0.382, 0.650)`$ for (`word_count`, `verb_count`), $`b = -3.453`$.

| Review (wc, vc) | $`z = 0.382\,wc + 0.650\,vc - 3.453`$ | $`p = \sigma(z)`$ | $`\hat{y}`$ | True |
|---|---|---|---|---|
| (7, 1) | 2.674 + 0.650 − 3.453 = −0.129 | 0.4678 | 0 | 0 |
| (7, 3) | 2.674 + 1.950 − 3.453 = 1.171 | 0.7633 | 1 | 1 |
| (4, 1) | 1.528 + 0.650 − 3.453 = −1.275 | 0.2184 | 0 | 0 |
| (6, 1) | 2.292 + 0.650 − 3.453 = −0.511 | 0.3750 | 0 | 1 |
| (5, 0) | 1.910 + 0 − 3.453 = −1.543 | 0.1761 | 0 | 0 |

Training accuracy = 4/5. **Decision boundary:** $`0.382\,wc + 0.650\,vc = 3.453`$, i.e. $`vc = (3.453 - 0.382\,wc)/0.650`$. For a 7-word review, $`vc > 0.779/0.650 = 1.1985`$, so it needs at least 2 verbs to be called positive.

*Sanity check:* the first row has $`z`$ just below 0 and $`p`$ just below 0.5, consistent with $`\sigma(0) = 0.5`$. The model is essentially "long and verb-rich ⇒ positive", which explains its 20% on the class test set.

### WE3. TF-IDF by hand (3 documents)

Corpus: $`d_1`$ = "good movie good plot", $`d_2`$ = "bad movie", $`d_3`$ = "good acting bad plot". $`N = 3`$. Vocabulary (alphabetical): acting, bad, good, movie, plot.

**Step 1: document frequencies.** acting 1; bad 2; good 2; movie 2; plot 2.

**Step 2: IDF (scikit-learn smooth).** $`\text{idf}(\text{acting}) = \ln\frac{4}{2} + 1 = 0.6931 + 1 = 1.6931`$; every other term $`= \ln\frac{4}{3} + 1 = 0.2877 + 1 = 1.2877`$. (Classic IDF would give $`\ln 3 = 1.0986`$ and $`\ln 1.5 = 0.4055`$.)

**Step 3: tf × idf.** $`d_1`$ has good ×2, movie ×1, plot ×1:

```math
\begin{aligned}
d_1 &: (0,\ 0,\ 2\times1.2877,\ 1.2877,\ 1.2877) = (0,\ 0,\ 2.5754,\ 1.2877,\ 1.2877)\\
d_2 &: (0,\ 1.2877,\ 0,\ 1.2877,\ 0)\\
d_3 &: (1.6931,\ 1.2877,\ 1.2877,\ 0,\ 1.2877)
\end{aligned}
```

**Step 4: L2 norms.** $`\lVert d_1\rVert = \sqrt{2.5754^2 + 1.2877^2 + 1.2877^2} = \sqrt{6.6327 + 1.6582 + 1.6582} = 3.1542`$; $`\lVert d_2\rVert = 1.2877\sqrt{2} = 1.8211`$; $`\lVert d_3\rVert = \sqrt{1.6931^2 + 3(1.2877^2)} = 2.8002`$.

**Step 5: normalise.**

| | acting | bad | good | movie | plot |
|---|---|---|---|---|---|
| $`d_1`$ | 0 | 0 | 0.8165 | 0.4082 | 0.4082 |
| $`d_2`$ | 0 | 0.7071 | 0 | 0.7071 | 0 |
| $`d_3`$ | 0.6047 | 0.4599 | 0.4599 | 0 | 0.4599 |

*Sanity checks:* each row has length 1 (e.g. $`0.8165^2 + 2(0.4082^2) = 1.000`$). "acting", the rarest word, gets the largest weight in $`d_3`$. Cosine similarities: $`d_1\cdot d_3 = 0.5632`$ (share "good", "plot"), $`d_1\cdot d_2 = 0.2887`$ (share only "movie"). Matches `TfidfVectorizer` exactly (notebook Part B).

### WE4. Standardisation and min-max scaling

Training feature: $`x = (2, 4, 4, 4, 5, 5, 7, 9)`$.

- Mean $`\mu = 40/8 = 5`$.
- Squared deviations: 9, 1, 1, 1, 0, 0, 4, 16; sum 32; population variance $`32/8 = 4`$; $`\sigma = 2`$. (Sample std $`= \sqrt{32/7} = 2.1381`$; `StandardScaler` uses 2.)
- $`z = (x - 5)/2 = (-1.5, -0.5, -0.5, -0.5, 0, 0, 1, 2)`$.
- A **test** value 11 maps to $`(11 - 5)/2 = 3.0`$ using the training $`\mu, \sigma`$.
- Min-max with train min 2, max 9: $`x' = (x - 2)/7 = (0, 0.2857, 0.2857, 0.2857, 0.4286, 0.4286, 0.7143, 1)`$. Test value 11 → $`9/7 = 1.2857`$ (outside [0, 1], and that is fine).

*Sanity check:* the z-values sum to 0 and their squares sum to 8 = n, so mean 0 and variance 1.

### WE5. 5-fold cross-validation: mean ± std

Fold accuracies: 0.80, 0.85, 0.90, 0.75, 0.85.

- Mean $`= 4.15/5 = 0.83`$.
- Deviations: −0.03, 0.02, 0.07, −0.08, 0.02. Squares: 0.0009, 0.0004, 0.0049, 0.0064, 0.0004; sum 0.0130.
- Population std $`= \sqrt{0.0130/5} = \sqrt{0.0026} = 0.0510`$; sample std $`= \sqrt{0.0130/4} = 0.0570`$.
- Report: **0.83 ± 0.05**.

Real case (notebook Part C, best model): folds 0.8938, 0.8625, 0.8656, 0.8781, 0.8906 → **0.8781 ± 0.0127**. A rival model scoring 0.8738 (the $`C = 10`$ row) is within one std, so the choice between $`C = 10`$ and $`C = 100`$ is not clear-cut.

*Sanity check:* the mean lies between the smallest and largest folds, and the std is smaller than half the range ($`(0.90 - 0.75)/2 = 0.075`$).

### WE6. One gradient-descent step for logistic regression

Data (notebook Part J): $`x_1 = (1,2), x_2 = (2,1), x_3 = (3,3), x_4 = (0,1)`$, $`y = (0, 0, 1, 1)`$. Start $`w = (0.5, -0.5), b = 0`$, $`\eta = 0.1`$.

**Forward pass.** $`z = (0.5 - 1,\ 1 - 0.5,\ 1.5 - 1.5,\ 0 - 0.5) = (-0.5, 0.5, 0, -0.5)`$, so $`p = (0.3775, 0.6225, 0.5, 0.3775)`$.

**Loss.** $`-\ln(1-0.3775) = 0.4740`$, $`-\ln(1-0.6225) = 0.9742`$, $`-\ln 0.5 = 0.6931`$, $`-\ln 0.3775 = 0.9742`$. Mean $`J = 0.7788`$.

**Errors.** $`p - y = (0.3775, 0.6225, -0.5, -0.6225)`$.

**Gradients.**

```math
\begin{aligned}
\frac{\partial J}{\partial w_1} &= \tfrac{1}{4}\big(1(0.3775) + 2(0.6225) + 3(-0.5) + 0(-0.6225)\big) = \tfrac{0.1225}{4} = 0.0306\\
\frac{\partial J}{\partial w_2} &= \tfrac{1}{4}\big(2(0.3775) + 1(0.6225) + 3(-0.5) + 1(-0.6225)\big) = \tfrac{-0.745}{4} = -0.1862\\
\frac{\partial J}{\partial b} &= \tfrac{1}{4}\big(0.3775 + 0.6225 - 0.5 - 0.6225\big) = -0.0306
\end{aligned}
```

**Update.** $`w = (0.5 - 0.00306,\ -0.5 + 0.01862) = (0.4969, -0.4814)`$, $`b = 0.0031`$. New loss **0.7753** (< 0.7788).

*Sanity check:* the loss fell, and the finite-difference gradient in Part J agrees to 4 decimals.

### WE7. ROC-AUC by hand

Scores sorted high to low with labels: 0.9 (+), 0.8 (+), 0.7 (−), 0.6 (+), 0.55 (−), 0.4 (+), 0.3 (−), 0.2 (−). $`P = 4, N = 4`$, 16 pairs.

**Pair counting.** Positive 0.9 beats all 4 negatives; 0.8 beats 4; 0.6 beats 0.55, 0.3, 0.2 (3); 0.4 beats 0.3, 0.2 (2). Total 13, so $`\text{AUC} = 13/16 = 0.8125`$.

**Curve check.** Walking down the list, the ROC points are (0,0) → (0,0.25) → (0,0.5) → (0.25,0.5) → (0.25,0.75) → (0.5,0.75) → (0.5,1) → (0.75,1) → (1,1). Area = $`0.25(0.5) + 0.25(0.75) + 0.5(1) = 0.125 + 0.1875 + 0.5 = 0.8125`$ ✓.

**Thresholds.**

| t | TP | FP | Precision | Recall |
|---|---|---|---|---|
| 0.85 | 1 | 0 | 1.000 | 0.25 |
| 0.65 | 2 | 1 | 0.667 | 0.50 |
| 0.50 | 3 | 2 | 0.600 | 0.75 |
| 0.35 | 4 | 2 | 0.667 | 1.00 |

Precision is **not** monotone in $`t`$ (0.600 then 0.667), while recall is. Average precision for these scores is 0.8542.

### WE8. Base rates and screening (Bayes)

A test has sensitivity 0.90 and specificity 0.95; prevalence 1%. Per 10,000 people: 100 sick → 90 TP, 10 FN; 9,900 healthy → 495 FP, 9,405 TN. Precision (PPV) $`= 90/(90+495) = 0.1538`$. **Only 15% of positive results are true.** The same test at 10% prevalence has PPV 0.6667 (Section 16.3).

*Sanity check:* FP = 0.05 × 9,900 = 495 is five times TP, which is why PPV is far below sensitivity.

---

## 22. Deep-Dive Notebook: Real Sentiment Classification 🟡

**Notebook:** [`code/02_pipeline_deep_dive.ipynb`](code/02_pipeline_deep_dive.ipynb) (executed; every movie-review, breast-cancer and "notebook Part …" number in Sections 15–22 comes from it). It runs the **same five-step pipeline** as the class, on the NLTK `movie_reviews` corpus (Pang & Lee, 2004: 1,000 positive + 1,000 negative film reviews, mean 746 words). Figures for Sections 15 and 17 come from [`code/figures_02.py`](code/figures_02.py).

| Part | What it does | Key output |
|---|---|---|
| A | Load corpus; stratified 80/20 split, test locked away | 1,600 train / 400 test, 50% positive each |
| B | TF-IDF by hand on 3 documents vs `TfidfVectorizer` | Identical (WE3) |
| C | Pipeline(TF-IDF 1–2-grams, LR); stratified 5-fold grid over $`C`$ | Best $`C = 100`$: CV accuracy 0.8781 ± 0.0127, ROC-AUC 0.9489 ± 0.0090 |
| D | Refit on all train; evaluate once on test | Accuracy 0.8725; CM `[[172, 28], [23, 177]]` |
| E | ROC and PR curves; AUC as pair ranking | ROC-AUC 0.9546, AP 0.9605 |
| F | Threshold from out-of-fold predictions (precision ≥ 0.90 policy) | $`t = 0.540`$; test precision 0.8832, recall 0.8700 |
| G | Largest weights | Positive: "great", "the best", "excellent"; negative: "bad" (−8.38), "worst", "boring" |
| H | 9%-positive variant | At $`t = 0.5`$ the balanced model finds only 2 of 30 positives (acc 0.9152) |
| I | Leakage demos | Scaling before split: tiny effect; selection before split: noise scores 0.880 vs honest 0.520 |
| J | One gradient step by hand | WE6, checked with finite differences |
| K | Imbalanced done right | OOF F1-optimal $`t = 0.2117`$: test recall 0.60, F1 0.5070 (was 0.1250) |
| L | Full gradient descent vs scikit-learn ($`C = 1`$) | Same intercept 0.3432, same test accuracy 0.9591 |
| M | Re-computes WE1, WE2, WE4, WE5, WE7 | All match |

**Code walkthrough: the whole leak-free pipeline in a few lines.**

```python
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict

pipe = make_pipeline(TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True),
                     LogisticRegression(max_iter=2000))
skf  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(pipe, {"logisticregression__C": [0.1, 1, 10, 100]}, cv=skf).fit(X_train, y_train)
p_oof = cross_val_predict(grid.best_estimator_, X_train, y_train, cv=skf,
                          method="predict_proba")[:, 1]   # choose the threshold from these
```

Three design points: (1) TF-IDF lives **inside** the pipeline, so each CV fold learns its own vocabulary and IDF (no pre-processing leakage); (2) the folds are **stratified**; (3) the threshold is picked from **out-of-fold** probabilities, and the test set is used once at the end.

**From 20% to 87%.** Same algorithm, same pipeline. The gain comes from (a) 1,600 instead of 5 training documents and (b) features that carry sentiment (the words) instead of length counts. This is the class's point about features made concrete.

---

## 23. ⚠️ Slide and Demo Corrections

This lecture was mostly a live demo, so most items below are about what was **said** or **run** in class rather than the slides. Each was checked by re-running the two class Colabs (downloaded from the deck links) and the companion notebook in Python (scikit-learn 1.9.0, NLTK 3.10).

1. **Confusion-matrix cell names (00:47).** The printed matrix `[[1 2] [2 0]]` was read as "true positive, true negative, false positive, false negative". scikit-learn's layout is rows = actual, columns = predicted, classes sorted 0, 1, i.e. `[[TN, FP], [FN, TP]]`. Correct reading: **TN = 1** (review 5), **FP = 2** (reviews 1 and 3), **FN = 2** (reviews 2 and 4), **TP = 0**. Computed by hand in [Section 8](#8-step-5-evaluation-accuracy--confusion-matrix-).
2. **"The tokenizer uses the white space as a separator" (00:25).** That describes `str.split()`, not `word_tokenize`. NLTK's tokenizer also splits off punctuation and clitics: `word_tokenize("Late delivery and poor support.")` gives 6 tokens (the "." is separate), and `"John's"` becomes `John | 's`, exactly as the class's own tag output shows. (The `word_count` feature does use `split()`, so it counts "support." as one word.)
3. **"Just for the example, I am considering here only one tag, NNP" (00:28).** The code actually runs `tag.startswith('NN')`, which counts **every** noun tag (NN, NNS, NNP, NNPS). The counts in the tables (e.g. 3 nouns in "Worst product ever, broke in a day.": Worst/NNP, product/NN, day/NN) come from this rule.
4. **Seed analogy (01:16–01:17).** The seed was said to have *"to do with how much randomness you want to bring in the data"* and was likened to "how many times you shuffle the dice". A seed is the **starting value** of a pseudo-random number generator: it fixes the exact sequence of "random" numbers, so the same shuffle happens every time. It does not set an amount of shuffling or of randomness ([Section 12](#12-random-seed--reproducibility-)).
5. **Axis labels of the decision-boundary plot (sentiment Colab, last cell).** The code labels the axes `plt.xlabel('Rating')` and `plt.ylabel('Word Count')`, but the plotted columns are `X_train[:, 0]` = **word_count** and `X_train[:, 1]` = **verb_count**. The re-drawn plot in [Section 9](#9-decision-boundary-) uses the correct labels.
6. **Scaling before splitting (iris Colab).** `X_scaled = scaler.fit_transform(X)` is applied to all 150 rows, and only then `train_test_split(X_scaled, …)`. The scaler's mean and standard deviation therefore include the test flowers (pre-processing leakage, [Section 18.4](#184-a-taxonomy-of-data-leakage)). On iris it makes no difference (accuracy 1.0 both ways with seed 42), but the correct order is split first, then `StandardScaler().fit(X_train)`, as in the companion notebook.
7. **Pearson example (00:35).** *"It gives you: word count is more important and noun count has no importance"* was an illustration of what the output could look like, not a computed result. On the five training reviews, $`r`$(word_count, label) = 0.4901 and $`r`$(noun_count, label) = −0.6667: noun count has the *stronger* (negative) linear relation. With 5 rows neither number means much ([Section 5](#5-feature-selection--pearson-correlation-)).
8. **"Model accepts array or list as an input", so the DataFrame must be converted with `.values` (00:37).** scikit-learn models also accept a pandas DataFrame directly and convert it internally. `LogisticRegression().fit(train_df[["word_count", "verb_count"]], y_train)` learns exactly the same weights (0.382, 0.650) as the `.values` version. `.values` is harmless, but not required ([Section 6](#6-step-3-training-fit-)).

**Minor points (not errors):**

- **"Data set is available somewhere in the scikit-learn website" (01:04).** `load_iris` and `load_digits` read small files that are installed with scikit-learn itself (`sklearn/datasets/data/iris.csv`, `digits.csv.gz`), so they work offline. Only the `fetch_*` loaders (for example `fetch_20newsgroups`) download data from the internet.

- **Slide 5** writes the pairs as $`(\bar{x}_1, \bar{y}_1)`$; the general pair is $`(\bar{x}_i, \bar{y}_i)`$ for $`i = 1, \dots, N`$. The bar on $`\bar{y}`$ allows vector outputs; for the classification and regression in this course each $`y_i`$ is a single number.
- **Test labels in the sentiment Colab:** "Not bad, does what it's supposed to." is labelled 0 (negative), though most readers would call it neutral or mildly positive. Real labels are often debatable; that is one reason the professor's fine-tuning example adds a **neutral** class ([Section 13](#13-training-vs-fine-tuning-)).
- **Unused variable:** the iris Colab stores the target names in both `z` and `target_names`; `z` is never used (as the professor confirmed).

Everything else re-ran exactly as shown in class: training features (7,3,1), (7,0,3), (4,2,1), (6,2,1), (5,2,0); weights (0.382, 0.650), bias −3.453; test predictions `[1 0 1 0 0]`; accuracy 0.2; iris Colab accuracy 1.0 with the same 30 predictions.

---

## 24. Real-World Case Studies 🟡

Each case maps the five pipeline steps of this lecture (data → features → train → predict → evaluate) onto a real system, and shows which metric and which leakage risk matter there.

### Case 1: E-mail spam filtering (precision first)

- **Pipeline mapping.** Data: e-mails labelled by users' "Report spam"/"Not spam" clicks. Features: tokens of subject and body (bag-of-words), sender reputation, links, headers. Model: Paul Graham's 2002 essay *A Plan for Spam* popularised word-probability (naive Bayes) filters; production systems now combine linear models and neural networks. Google states that Gmail blocks more than 99.9% of spam, phishing and malware.
- **Metric choice.** A false positive (a job offer sent to the spam folder) is far worse than a false negative (one spam in the inbox). With $`C_{FP} = 10\,C_{FN}`$ the cost-optimal threshold is $`10/11 = 0.909`$ (Section 17.4), so the filter acts only when very sure; $`F_{0.5}`$ or "recall at precision ≥ 0.999" are the natural targets.
- **Leakage and drift.** Spammers adapt (misspellings, images instead of text), so a model validated on last year's mail overestimates today's performance: validate out-of-time and retrain continuously.

### Case 2: Credit scoring (interpretable logistic regression)

- **Why logistic regression.** Banks need to explain each decision to customers and regulators (for example, adverse-action reasons under US fair-lending rules). A linear log-odds model gives each feature an additive, explainable contribution.
- **Scorecards.** The log-odds are rescaled to points: $`\text{score} = \text{offset} + \text{factor}\cdot\ln(\text{odds of good})`$ with $`\text{factor} = \text{PDO}/\ln 2`$ ("points to double the odds"). With PDO = 20 and score 600 at odds 50:1: factor $`= 20/0.6931 = 28.854`$, offset $`= 600 - 28.854\ln 50 = 487.12`$; odds 100:1 → 620, odds 25:1 → 580. Consumer scores such as FICO (range 300–850) follow the same idea.
- **Evaluation.** Defaults are rare (a few percent), so accuracy is useless; the industry reports **Gini = 2·AUC − 1** (AUC 0.75 → Gini 0.50) and validates **out-of-time** to avoid temporal leakage. Features such as "number of collection calls" can be target leakage if they occur after the default.

### Case 3: Medical screening (recall first, and Bayes)

- **Metric choice.** Missing a cancer (FN) can cost a life; a false alarm costs a follow-up test and anxiety. With $`C_{FN} = 20\,C_{FP}`$ the optimal threshold is $`1/21 = 0.048`$: flag anyone with even a 5% estimated risk. Sensitivity (recall) and $`F_2`$ are the headline metrics.
- **The base-rate trap (WE8).** A screen with sensitivity 0.90 and specificity 0.95 at 1% prevalence has PPV 0.15: most positives are false. That is why screening is a **two-stage** process: a cheap, high-recall screen, then a precise confirmatory test (biopsy, PCR) on the flagged few.
- **Leakage hazards.** Scans from the same patient in train and test (use `GroupKFold`); hospital-specific artefacts (a scanner model or a ruler in the image) that correlate with the label in one dataset but not elsewhere.

### Case 4: Amazon review sentiment (the class demo at scale)

- **The data.** The class's toy table (review text, votes, rating, label) mirrors real product reviews. The widely used *Amazon Review Polarity* benchmark (Zhang, Zhao & LeCun, 2015) has 3.6 million training and 400,000 test reviews, built by labelling 1–2-star reviews negative and 4–5-star reviews positive and dropping 3-star ones. Labels come free from star ratings (**weak supervision**), exactly like the `rating` column in the class data.
- **Baseline.** TF-IDF n-grams + logistic regression (this note's notebook) is still the standard first model: fast, interpretable (top words), and strong; deep models are compared against it.
- **What goes wrong.** Negation ("not bad"), sarcasm, domain shift (a model trained on book reviews misreads "unpredictable" for electronics), and duplicated reviews across products (group leakage). Product teams usually care about **recall on negative reviews** to route complaints to support quickly.

---

## 25. 🎓 Professor Emphasised

1. **The pipeline:** libraries → data → pre-process/feature extraction → train → test/predict → evaluate. You'll repeat this all course.
2. Text must be converted to **numbers** (features or vectors).
3. **Feature extraction** used to be done by domain experts; deep learning automated it because data became huge.
4. At test time, use the **same features/pre-processing** as at training time.
5. **Never use test labels for prediction.** Real test data is future data with no labels.
6. `fit(X, y)` for training; `predict(X)` for testing.
7. **Pearson correlation** helps select features with strong linear relationships to the target.
8. **Seed = reproducibility** of random splits.
9. **Fine-tuning always comes after training.**
10. Practise the notebook and the `load_digits` exercise. They come back in the next class.
11. **Understand the maths first, then use the library**; writing from scratch is optional, for understanding.
12. **Features are decided by the domain** (linguists for text, doctors for medical data); today deep learning learns them from huge data.
13. **Supervised learning = labelled input–output pairs**; if labelled data is available, go for supervised learning.

---

## 26. ⚠️ Common Confusions

| Confusion | Clarification |
|---|---|
| DataFrame is an ML concept | It's just a table structure (pandas); models work on arrays of numbers, and scikit-learn converts a DataFrame for you |
| `import` = `download` | `import` loads code; `nltk.download` fetches model/data files |
| Logistic regression = regression | It's a **classifier** (probability → threshold) |
| Top-left of sklearn's confusion matrix = TP | For labels `[0,1]` it's **TN** (`[[TN, FP], [FN, TP]]`) |
| Higher accuracy = good model | Check class balance and the confusion matrix |
| Seed must be < number of rows | Seed is unrelated to data size |
| t-SNE plot shows what the model sees | It's only a 2-D visualisation of 4-D data |
| Scale using all data before splitting | Fit scalers on **train only** (avoid data leakage) |
| `noun_count` with tag `NNP` only | Use `startswith("NN")` to capture all noun types |
| `word_tokenize` = `split()` | The tokenizer also separates punctuation and pieces like `'s`, `n't` |
| `.values` changes the data for the model | It only converts the table into an array; the numbers are identical |
| Logistic regression outputs 0/1 directly | It outputs a probability; `predict` thresholds it at 0.5 (`predict_proba` shows the probability) |
| Fine-tuning = training | Fine-tuning always starts from an already trained model |
| A model trained on pos/neg can say "neutral" | It can only output classes it was trained on |
| The sigmoid is an arbitrary squashing function | It is the exact inverse of the log-odds (Section 15.1) |
| Logistic regression can be solved like OLS in one step | No closed form; it is solved iteratively, but the loss is convex (Sections 15.6–15.7) |
| Large `C` = strong regularisation | `C` is the **inverse** strength: small `C` = strong penalty |
| Precision and recall are fixed properties of a model | Both depend on the threshold; precision also depends on prevalence |
| AUC 0.5 on the PR curve is the random baseline | ROC baseline is AUC 0.5; PR baseline is the prevalence |
| Tune the threshold on the test set | Tune it on validation / out-of-fold predictions |
| `fit_transform` TF-IDF on all documents, then CV | Put the vectoriser inside a `Pipeline` so each fold learns its own vocabulary |
| A 0.4% CV difference means one model is better | Compare it with the fold std (e.g. ± 0.013) |

---

## 27. 📝 Exam / Interview Questions

<details>
<summary><b>Q1.</b> List the steps of a typical supervised ML pipeline.</summary>

Import libraries → load/collect data → clean & pre-process (feature extraction / vectorisation, scaling) → split into train/test → train (`fit`) → predict on test (`predict`) → evaluate (accuracy, confusion matrix…) → (deploy, monitor).

</details>

<details>
<summary><b>Q2.</b> Why must the same feature extraction be applied at train and test time?</summary>

The model learned weights for specific input dimensions in a specific representation. A different representation means the input space is different, so predictions are meaningless (or the call errors on shape mismatch).

</details>

<details>
<summary><b>Q3.</b> A model predicts [1,0,1,0,0] for true labels [0,1,0,1,0]. Compute accuracy and the confusion matrix (sklearn layout).</summary>

Correct: only index 4 → accuracy = 1/5 = 0.2. TN: actual 0 & predicted 0 = 1 (idx 4); FP: actual 0 & predicted 1 = 2 (idx 0, 2); FN: actual 1 & predicted 0 = 2 (idx 1, 3); TP = 0. Matrix `[[1, 2], [2, 0]]`.

</details>

<details>
<summary><b>Q4.</b> Why is logistic regression called "regression" if it classifies?</summary>

It fits a linear model to the log-odds of the positive class, then passes it through a sigmoid to get a probability, which is thresholded to give a class.

</details>

<details>
<summary><b>Q5.</b> What is the purpose of `random_state` in `train_test_split`?</summary>

It seeds the pseudo-random shuffle so that the split (and results) are reproducible across runs.

</details>

<details>
<summary><b>Q6.</b> Why might 95% accuracy be a bad result?</summary>

If 95% of samples belong to one class, a model that always predicts that class gets 95% while being useless. Use precision, recall, F1 and the confusion matrix.

</details>

<details>
<summary><b>Q7.</b> What does Pearson correlation measure, and what is one limitation for feature selection?</summary>

Strength and direction of the linear relationship between two variables (−1 to 1). It misses non-linear relationships and feature interactions.

</details>

<details>
<summary><b>Q8.</b> What is the difference between <code>fit</code> and <code>predict</code>, and what does each receive?</summary>

`fit(X_train, y_train)` is training: it receives inputs **and** labels and returns the trained model. `predict(X_test)` is testing/inference: it receives inputs only and returns predicted labels. Test labels are kept aside and used only afterwards, to compute metrics.

</details>

<details>
<summary><b>Q9.</b> Why were hand-crafted features standard before about 2010, and why are they rare in deep learning today?</summary>

Datasets were small (hundreds of rows), so a domain expert could read the data and design features. With millions of rows and raw text/images/audio, manual design would take years; deep networks take the raw data as vectors and learn useful features automatically.

</details>

<details>
<summary><b>Q10.</b> Iris: number of samples, features, classes? Why is shuffling essential before splitting it?</summary>

150 samples, 4 features, 3 classes (50 each). The data is stored sorted by class, so an unshuffled 80/20 split would put only one class in the test set.

</details>

---

## 28. 📝 Practice Problems

Difficulty: 🟢 basic · 🟡 exam-standard · 🔴 challenging / beyond syllabus. Every answer was computed in Python (notebook Part M and the scripts behind this note). Problems P26–P28 use the class demo directly and are the best place to start.

<details>
<summary><b>P1 🟢 (MCQ).</b> For labels [0, 1], scikit-learn's <code>confusion_matrix(y_true, y_pred)</code> returns which layout? (a) [[TP, FP], [FN, TN]] (b) [[TN, FP], [FN, TP]] (c) [[TN, FN], [FP, TP]] (d) [[TP, FN], [FP, TN]]</summary>

**(b).** Rows are actual classes, columns are predicted classes, both in sorted order 0, 1. Row 0 (actual negative): predicted 0 → TN, predicted 1 → FP. Row 1 (actual positive): FN, TP. Option (c) is the transpose (rows = predicted), the layout of some textbooks.

</details>

<details>
<summary><b>P2 🟢 (MCQ).</b> A cancer screen must miss as few patients as possible. Which metric should be maximised first? (a) precision (b) specificity (c) recall (d) accuracy</summary>

**(c) Recall** $`= TP/(TP+FN)`$: it falls only when positives are missed (FN). Precision and specificity penalise false alarms instead, and accuracy is dominated by the many healthy people.

</details>

<details>
<summary><b>P3 🟢.</b> Compute σ(0), σ(2), σ(−2). What is σ(2) + σ(−2), and why?</summary>

$`\sigma(0) = 1/(1+1) = 0.5`$. $`\sigma(2) = 1/(1+e^{-2}) = 1/1.1353 = 0.8808`$. $`\sigma(-2) = 1/(1+e^{2}) = 1/8.3891 = 0.1192`$. Sum $`= 1`$ by the symmetry $`\sigma(-z) = 1 - \sigma(z)`$ (Section 15.2).

</details>

<details>
<summary><b>P4 🟢.</b> A model says P(positive) = 0.8. Give the odds and the log-odds. What z produces it?</summary>

Odds $`= 0.8/0.2 = 4`$. Log-odds $`= \ln 4 = 1.3863`$. Since $`z`$ is the log-odds, $`z = 1.3863`$; check: $`\sigma(1.3863) = 1/(1 + 0.25) = 0.8`$ ✓.

</details>

<details>
<summary><b>P5 🟡.</b> y_true = [1,1,1,0,0,0,0,1,0,1], y_pred = [1,0,1,0,1,0,0,1,0,0]. Find TP, FP, FN, TN, accuracy, precision, recall, specificity and F1.</summary>

Go position by position: (1,1) TP, (1,0) FN, (1,1) TP, (0,0) TN, (0,1) FP, (0,0) TN, (0,0) TN, (1,1) TP, (0,0) TN, (1,0) FN.

- TP = 3, FN = 2, FP = 1, TN = 4 (total 10 ✓)
- Accuracy $`= 7/10 = 0.70`$; precision $`= 3/4 = 0.75`$; recall $`= 3/5 = 0.60`$; specificity $`= 4/5 = 0.80`$
- F1 $`= \frac{2\cdot3}{2\cdot3 + 1 + 2} = 6/9 = 0.6667`$

sklearn: `confusion_matrix` → `[[4, 1], [2, 3]]`.

</details>

<details>
<summary><b>P6 🟢.</b> Precision 0.6, recall 0.9. Compute F1 and compare with the arithmetic mean.</summary>

F1 $`= \frac{2(0.6)(0.9)}{0.6 + 0.9} = 1.08/1.5 = 0.72`$. Arithmetic mean $`= 0.75`$. F1 is lower because the harmonic mean is pulled toward the smaller value (0.6).

</details>

<details>
<summary><b>P7 🟡.</b> Precision 0.5, recall 0.8. Compute F1, F2 and F0.5. Which is largest and why?</summary>

- F1 $`= 2(0.4)/1.3 = 0.6154`$
- F2 $`= \frac{5(0.5)(0.8)}{4(0.5) + 0.8} = 2/2.8 = 0.7143`$
- F0.5 $`= \frac{1.25(0.5)(0.8)}{0.25(0.5) + 0.8} = 0.5/0.925 = 0.5405`$

F2 is largest because it weights recall (the larger value, 0.8) more; F0.5 is pulled toward precision (0.5).

</details>

<details>
<summary><b>P8 🟡.</b> Labels y = [1, 0, 1, 0], predicted probabilities p = [0.9, 0.2, 0.6, 0.4]. Compute the binary cross-entropy.</summary>

Per sample: $`-\ln 0.9 = 0.1054`$; $`-\ln(1-0.2) = -\ln 0.8 = 0.2231`$; $`-\ln 0.6 = 0.5108`$; $`-\ln(1-0.4) = -\ln 0.6 = 0.5108`$. Sum $`= 1.3502`$; mean **0.3375** (`sklearn.metrics.log_loss` agrees). The two "barely right" predictions (0.6 and 0.4) contribute most.

</details>

<details>
<summary><b>P9 🟡.</b> w = (2, −1), b = −1. Write the decision boundary and classify (1, 0), (0, 1) and (1, 1) with probabilities.</summary>

Boundary: $`2x_1 - x_2 - 1 = 0 \iff x_2 = 2x_1 - 1`$.

- (1, 0): $`z = 2 - 0 - 1 = 1`$, $`p = \sigma(1) = 0.7311`$ → class 1.
- (0, 1): $`z = 0 - 1 - 1 = -2`$, $`p = 0.1192`$ → class 0.
- (1, 1): $`z = 2 - 1 - 1 = 0`$, $`p = 0.5`$: exactly on the boundary (scikit-learn's `predict` returns class 0 when $`z = 0`$ because it uses $`z > 0`$; with the rule $`p \ge 0.5`$ it is class 1, a tie either way).

</details>

<details>
<summary><b>P10 🟡.</b> A training feature has mean 50 and std 10; its training min and max are 20 and 80. Standardise test values 65 and 30, and min-max scale a test value 95.</summary>

$`z(65) = (65 - 50)/10 = 1.5`$; $`z(30) = (30-50)/10 = -2.0`$. Min-max: $`(95 - 20)/(80 - 20) = 75/60 = 1.25`$. The value lies outside [0, 1]; that is correct, because the test set must use the training parameters (refitting on test would be leakage).

</details>

<details>
<summary><b>P11 🟡.</b> Corpus: "the cat sat", "the dog sat", "the cat ran", "a bird flew". Using scikit-learn's smooth IDF, compute idf for "the", "cat", "bird", and the normalised TF-IDF vector of document 1.</summary>

$`N = 4`$. df(the) = 3, df(cat) = 2, df(sat) = 2, df(bird) = 1.

- idf(the) $`= \ln(5/4) + 1 = 1.2231`$
- idf(cat) = idf(sat) $`= \ln(5/3) + 1 = 1.5108`$
- idf(bird) $`= \ln(5/2) + 1 = 1.9163`$

Document 1 (each term once): raw (the, cat, sat) = (1.2231, 1.5108, 1.5108); norm $`= \sqrt{1.4961 + 2.2826 + 2.2826} = 2.4620`$; normalised (0.4968, 0.6137, 0.6137), all other entries 0. "the" gets the smallest weight because it is the most common. (Default `TfidfVectorizer` would drop the one-letter word "a"; the computation used a token pattern that keeps it, which does not affect document 1.)

</details>

<details>
<summary><b>P12 🟡.</b> 10-fold CV accuracies: 0.91, 0.88, 0.93, 0.86, 0.90, 0.89, 0.92, 0.87, 0.90, 0.94. Report mean ± std (population), the sample std and the standard error.</summary>

Mean $`= 9.00/10 = 0.90`$. Deviations: 0.01, −0.02, 0.03, −0.04, 0, −0.01, 0.02, −0.03, 0, 0.04; squares sum to 0.0060. Population std $`= \sqrt{0.0006} = 0.0245`$; sample std $`= \sqrt{0.0060/9} = 0.0258`$; standard error $`= 0.0258/\sqrt{10} = 0.0082`$. Report **0.900 ± 0.024**.

</details>

<details>
<summary><b>P13 🟡.</b> Positive scores {0.8, 0.6, 0.4}, negative scores {0.7, 0.3, 0.2}. Compute ROC-AUC by pair counting.</summary>

9 (positive, negative) pairs. 0.8 beats all three negatives (3); 0.6 beats 0.3 and 0.2 (2); 0.4 beats 0.3 and 0.2 (2). Total 7, so AUC $`= 7/9 = 0.7778`$ (`roc_auc_score` agrees).

</details>

<details>
<summary><b>P14 🟡.</b> A disease has prevalence 2%. A test has sensitivity 95% and specificity 90%. What fraction of positive results are true positives? What is the NPV?</summary>

Per 10,000 people: 200 sick → 190 TP, 10 FN; 9,800 healthy → 980 FP, 8,820 TN. PPV $`= 190/(190 + 980) = 0.1624`$. NPV $`= 8820/(8820 + 10) = 0.9989`$. A negative result is very reassuring; a positive one means only a 16% chance of disease, so confirmatory testing is needed.

</details>

<details>
<summary><b>P15 🟢.</b> 1,000 samples with 5% positives are split 80/20 with stratify=y. How many positives are in each part? What could happen without stratification on a tiny dataset?</summary>

50 positives in total → 40 in training, 10 in test. Without stratification the count in the test set is random; for small data a split could contain very few (even zero) positives, making recall undefined and every metric noisy.

</details>

<details>
<summary><b>P16 🟡.</b> One sample x = (1, 2), y = 1. Start at w = (0, 0), b = 0, η = 0.5. Do one gradient step and report the loss before and after.</summary>

$`z = 0`$, $`p = 0.5`$, loss $`= -\ln 0.5 = 0.6931`$. Error $`p - y = -0.5`$. Gradients: $`\nabla_w = (p-y)x = (-0.5, -1.0)`$, $`\partial_b = -0.5`$. Update: $`w = (0 + 0.25,\ 0 + 0.5) = (0.25, 0.5)`$, $`b = 0.25`$. New $`z = 0.25 + 1.0 + 0.25 = 1.5`$, $`p = 0.8176`$, loss $`= 0.2014`$. The prediction moved toward the label, as it should.

</details>

<details>
<summary><b>P17 🟡.</b> Identify the leak (if any) in each: (a) TF-IDF fitted on all 2,000 reviews, then 5-fold CV; (b) hospital readmission model with feature "discharge_summary_length"; (c) predicting next month's sales with a random 80/20 split of daily rows; (d) threshold chosen to maximise F1 on the test set; (e) scaler fitted on the training fold only inside a Pipeline.</summary>

(a) **Pre-processing leakage**: vocabulary and IDF saw the validation folds. Put `TfidfVectorizer` inside the pipeline. (b) Possibly **target leakage**, if the summary is written after the outcome is known or reflects it; check what is known at prediction time. (c) **Temporal leakage**: the model trains on days after the days it is tested on; use an out-of-time split. (d) **Test-set reuse**: the reported F1 is optimistic; choose the threshold on validation or out-of-fold predictions. (e) No leak; this is the correct procedure.

</details>

<details>
<summary><b>P18 🟡.</b> A 3-class confusion matrix (rows actual, columns predicted) is [[45, 3, 2], [4, 38, 8], [1, 6, 43]]. Compute per-class precision, recall, F1, macro-F1 and accuracy. What is micro-F1?</summary>

Column sums (predicted): 50, 47, 53. Row sums (actual): 50, 50, 50.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| 0 | 45/50 = 0.9000 | 45/50 = 0.90 | 0.9000 |
| 1 | 38/47 = 0.8085 | 38/50 = 0.76 | 0.7835 |
| 2 | 43/53 = 0.8113 | 43/50 = 0.86 | 0.8350 |

Macro-F1 $`= (0.9000 + 0.7835 + 0.8350)/3 = 0.8395`$. Accuracy $`= (45 + 38 + 43)/150 = 126/150 = 0.84`$. Micro-F1 = accuracy = **0.84** for single-label multi-class problems (Section 16.4).

</details>

<details>
<summary><b>P19 🔴 (derivation).</b> Prove σ′(z) = σ(z)(1 − σ(z)) and use it to show that for binary cross-entropy ∂ℓ/∂z = p − y.</summary>

Derivative: $`\sigma'(z) = \frac{e^{-z}}{(1+e^{-z})^2} = \sigma(z)\cdot\frac{e^{-z}}{1+e^{-z}} = \sigma(z)(1 - \sigma(z))`$.

Loss: $`\ell = -[y\ln p + (1-y)\ln(1-p)]`$ with $`p = \sigma(z)`$. Chain rule:

```math
\frac{\partial \ell}{\partial z} = -\Big[\frac{y}{p} - \frac{1-y}{1-p}\Big]p(1-p) = -\big[y(1-p) - (1-y)p\big] = -\big[y - yp - p + yp\big] = p - y
```

Since $`\partial z/\partial w_j = x_j`$, $`\partial\ell/\partial w_j = (p - y)x_j`$, giving $`\nabla_w J = \frac{1}{n}X^\top(p - y)`$.

</details>

<details>
<summary><b>P20 🔴 (proof).</b> Show that the binary cross-entropy of logistic regression is convex in w.</summary>

From P19, $`\nabla_w J = \frac{1}{n}\sum_i (p_i - y_i)x_i`$. Differentiating $`p_i = \sigma(w^\top x_i)`$ again gives $`\nabla_w p_i = p_i(1-p_i)x_i`$, so

```math
H = \frac{1}{n}\sum_{i} p_i(1-p_i)\,x_i x_i^\top, \qquad v^\top H v = \frac{1}{n}\sum_i p_i(1-p_i)\,(x_i^\top v)^2 \ge 0
```

because $`0 < p_i < 1`$ and squares are non-negative. A twice-differentiable function with a positive semi-definite Hessian everywhere is convex, so every stationary point is a global minimum. (The labels $`y_i`$ do not appear in $`H`$.)

</details>

<details>
<summary><b>P21 🔴 (proof).</b> Show that if the training data is linearly separable, unregularised logistic regression has no finite maximum-likelihood solution. How does C fix this?</summary>

Use labels $`s_i \in \{-1, +1\}`$, per-sample loss $`\ln(1 + e^{-s_i z_i})`$. Separable means some $`(w, b)`$ has margins $`m_i = s_i(w^\top x_i + b) > 0`$ for all $`i`$. For $`c > 1`$, the loss at $`(cw, cb)`$ is $`\frac{1}{n}\sum_i\ln(1 + e^{-c\,m_i})`$, strictly smaller than at $`c = 1`$ and tending to 0 as $`c \to \infty`$. Since the loss is always positive, no finite point attains the infimum 0. With L2 regularisation the objective $`\frac{1}{2}\lVert w\rVert^2 + C\sum_i\ell_i`$ grows without bound as $`\lVert w\rVert \to \infty`$ and is strictly convex, so a unique finite minimiser exists; smaller $`C`$ keeps $`\lVert w\rVert`$ smaller.

</details>

<details>
<summary><b>P22 🔴 (derivation).</b> A missed disease costs 20 units, a false alarm 1 unit. Derive the optimal threshold on a calibrated probability p. Then do the same for a spam filter where losing a real e-mail costs 10 and letting spam through costs 1.</summary>

Predict positive when the expected cost of doing so is lower: $`(1-p)\,C_{FP} < p\,C_{FN} \iff p > \frac{C_{FP}}{C_{FP} + C_{FN}}`$.

- Disease: $`C_{FN} = 20, C_{FP} = 1`$ → $`t^{*} = 1/21 = 0.0476`$.
- Spam ("positive" = spam): a false positive moves a real mail to spam, $`C_{FP} = 10`$; a false negative lets spam in, $`C_{FN} = 1`$ → $`t^{*} = 10/11 = 0.9091`$.

Equal costs give 0.5. The derivation assumes calibrated probabilities; if they are not, choose $`t`$ empirically on validation data.

</details>

<details>
<summary><b>P23 🔴 (proof).</b> Show that standardising the features does not change the predictions of unregularised logistic regression, but does change those of L2-regularised logistic regression.</summary>

For $`x'_j = (x_j - \mu_j)/\sigma_j`$, map $`w'_j = w_j\sigma_j`$, $`b' = b + \sum_j w_j\mu_j`$. Then $`w'^\top x' + b' = w^\top x + b`$ for every $`x`$ (Section 19.3), and the map is invertible, so the two parametrisations describe the same set of models with the same losses; the minimiser's predictions agree. With L2 regularisation the penalty in original units is $`\sum_j w_j^2`$ but for the twin it is $`\sum_j w_j^2\sigma_j^2`$: features with large $`\sigma_j`$ are penalised more in one parametrisation than in the other, so the optimum moves and predictions change.

</details>

<details>
<summary><b>P24 🟡 (long answer).</b> Notebook Part H/K: on 9%-positive data, a class-weighted model has test accuracy 0.9152 and recall 0.0667 at t = 0.5, and accuracy 0.8939, recall 0.60, F1 0.5070 at t = 0.2117. Which threshold is better, and how should t have been chosen?</summary>

The second. At $`t = 0.5`$ the model finds 2 of 30 positives (F1 0.1250); "always negative" would score accuracy 0.9091, almost the same. At $`t = 0.2117`$ it finds 18 of 30 with precision 0.4390 (18 of 41 flags correct); accuracy falls slightly because 23 negatives are now flagged, but F1 quadruples. The threshold was selected as the F1-maximiser of **out-of-fold** training predictions (Part K), so the test numbers remain an honest estimate. The ROC-AUC (0.8668) is the same at both thresholds: the ranking did not change, only the operating point.

</details>

<details>
<summary><b>P25 🟢 (MCQ).</b> On a dataset with 2% positives, what precision does a random classifier achieve, and hence what is the baseline of the PR curve? (a) 0.5 (b) 0.02 (c) 0.98 (d) depends on the threshold</summary>

**(b) 0.02.** A random flagger's alerts are a random sample of the data, so 2% of them are positive at any threshold. The PR-curve baseline is the prevalence, unlike the ROC baseline (the diagonal, AUC 0.5).

</details>

<details>
<summary><b>P26 🟢.</b> On the 5 training reviews, word_count = (7, 7, 4, 6, 5) and label = (0, 1, 0, 1, 0). Compute the Pearson correlation by hand.</summary>

1. Means: $`\bar{x} = 29/5 = 5.8`$, $`\bar{y} = 0.4`$.
2. Deviations: $`x_i - \bar{x}`$ = (1.2, 1.2, −1.8, 0.2, −0.8); $`y_i - \bar{y}`$ = (−0.4, 0.6, −0.4, 0.6, −0.4).
3. Products: −0.48, 0.72, 0.72, 0.12, 0.32; sum = 1.4.
4. $`\sum(x_i-\bar{x})^2 = 1.44 + 1.44 + 3.24 + 0.04 + 0.64 = 6.8`$; $`\sum(y_i-\bar{y})^2 = 1.2`$.
5. $`r = 1.4/\sqrt{6.8 \times 1.2} = 1.4/\sqrt{8.16} = 1.4/2.8566 = `$ **0.4901**.

A weak-to-moderate positive relation; verb_count (0.6667, Section 5) is more strongly related to the label on these 5 rows.

</details>

<details>
<summary><b>P27 🟢.</b> The class model is P(positive) = σ(0.382·word_count + 0.650·verb_count − 3.453). Classify the test reviews (7, 2) "Terrible item, stopped working in a week." and (7, 1) "Loved it, great quality and fast delivery.". Are they right?</summary>

- (7, 2): $`z = 2.674 + 1.300 - 3.453 = 0.521`$, $`p = \sigma(0.521) = 0.6274 \ge 0.5`$ → predicted **1**. True label 0: a **false positive**.
- (7, 1): $`z = 2.674 + 0.650 - 3.453 = -0.129`$, $`p = 0.4678 < 0.5`$ → predicted **0**. True label 1: a **false negative** (a near miss, just below 0.5).

The negative review has more verbs ("stopped", "working"), so this length-and-verbs model calls it positive. The features do not capture sentiment.

</details>

<details>
<summary><b>P28 🟢.</b> Iris (50 flowers per class) is split with <code>train_test_split(X, y, test_size=0.2, stratify=y)</code>. How many flowers of each class are in the training and test sets? What would the test set contain if you took the last 20% of rows without shuffling?</summary>

Test: 20% of 150 = 30 flowers; stratified means 10 of each class. Training: 120 flowers, 40 of each class. Without shuffling, the last 30 rows of the sorted dataset are all **virginica**, so the test set would contain one class only and the training set only 20 virginica.

</details>

---

## 29. 🧾 Cheat Sheet

```python
# THE pipeline (memorise)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler().fit(X_tr)                       # fit on TRAIN only
model = LogisticRegression(max_iter=1000).fit(sc.transform(X_tr), y_tr)
y_pred = model.predict(sc.transform(X_te))
print(accuracy_score(y_te, y_pred)); print(confusion_matrix(y_te, y_pred))
```
- Rows = samples, columns = features; `X` = inputs, `y` = labels.
- Text → features (word/noun/verb counts via NLTK) or vectors (TF-IDF, embeddings).
- `fit(X, y)` trains; `predict(X)` infers (no labels).
- Accuracy = correct/total; sklearn confusion matrix = `[[TN, FP], [FN, TP]]`.
- Seed → reproducible split. Shuffle before splitting.
- Pearson r ∈ [−1, 1] measures linear association → quick feature screening.
- Logistic regression: score $`z = w^\top x + b`$ → probability $`\sigma(z)`$ → class (≥ 0.5 ⇒ 1).
- Same features and pre-processing at train and test time; scaler/vectoriser fitted on **train only**.

**Formulas to remember (deep dive):**

| Item | Formula |
|---|---|
| Sigmoid and log-odds | $`p = \sigma(z) = \frac{1}{1+e^{-z}}`$, $`z = \ln\frac{p}{1-p}`$, $`\sigma' = \sigma(1-\sigma)`$ |
| Cross-entropy | $`J = -\frac{1}{n}\sum_i [y_i\ln p_i + (1-y_i)\ln(1-p_i)]`$ |
| Gradient | $`\nabla_w J = \frac{1}{n}X^\top(p-y)`$, $`\partial J/\partial b = \frac{1}{n}\sum_i(p_i - y_i)`$ |
| Precision / recall / specificity | $`\frac{TP}{TP+FP}`$ / $`\frac{TP}{TP+FN}`$ / $`\frac{TN}{TN+FP}`$ |
| F1 / F-beta | $`\frac{2TP}{2TP+FP+FN}`$ / $`\frac{(1+\beta^2)PR}{\beta^2P+R}`$ |
| AUC | $`P(s_{+} > s_{-})`$; Gini $`= 2\,\text{AUC}-1`$ |
| Cost-optimal threshold | $`t^{*} = \frac{C_{FP}}{C_{FP}+C_{FN}}`$ |
| TF-IDF (sklearn) | $`\text{tf}\cdot\big(\ln\frac{1+N}{1+\text{df}}+1\big)`$, then L2-normalise rows |
| Standardise | $`z = (x-\mu_{\text{train}})/\sigma_{\text{train}}`$ |

- Leakage checklist: split first; all fitting inside a `Pipeline`; group and time-aware splits; test set used once.

**50–100 word class summary (template):**
> We implemented a complete supervised ML pipeline in Colab. For review sentiment, we extracted hand-crafted text features (word, noun and verb counts) using NLTK tokenisation and POS tagging, trained a logistic regression classifier with fit(), predicted unseen reviews with predict(), and evaluated using accuracy and a confusion matrix; poor features and tiny data gave only 20% accuracy. We then classified the Iris dataset using train_test_split (80/20 with a random seed for reproducibility) and discussed Pearson correlation for feature selection. Homework: repeat with load_digits.

---

## 30. 📚 Go Deeper: Curated Links

| Topic | Why | Link |
|---|---|---|
| Confusion matrix | Clear visual explanation of TP/TN/FP/FN | [StatQuest — The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o) |
| Logistic regression intuition | Preview of the classification lectures | [StatQuest — Logistic Regression](https://www.youtube.com/watch?v=yIYKR4sgzI8) |
| Pearson correlation | Formula + intuition + pitfalls | [StatQuest — Pearson's Correlation](https://www.youtube.com/watch?v=xZ_z8KWkhXE) |
| t-SNE | What the iris plot is doing | [StatQuest — t-SNE](https://www.youtube.com/watch?v=NEaUSP4YerM) · [Distill — How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) |
| Cross-validation | Fixes the "accuracy depends on seed" issue | [StatQuest — Cross Validation](https://www.youtube.com/watch?v=fSytzGwwBVw) · [sklearn docs](https://scikit-learn.org/stable/modules/cross_validation.html) |
| POS tagging with NLTK | Full tag list + tagging theory | [NLTK Book, Ch. 5 — Categorizing and Tagging Words](https://www.nltk.org/book/ch05.html) |
| Data leakage & pitfalls | Why "fit scaler on train only" | [sklearn — Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) |
| Scaling & pre-processing | StandardScaler and friends | [sklearn — Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html) |
| Feature selection | Beyond Pearson | [sklearn — Feature selection](https://scikit-learn.org/stable/modules/feature_selection.html) |
| API references | Functions used in class | [`train_test_split`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html) · [`LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) · [`confusion_matrix`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html) · [`load_iris`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html) · [`load_digits`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) |
| Iris dataset origin | Fisher's 1936 data | [UCI ML Repository — Iris](https://archive.ics.uci.edu/dataset/53/iris) |
| Practice | Short hands-on course | [Kaggle Learn — Intro to Machine Learning](https://www.kaggle.com/learn/intro-to-machine-learning) |
| ROC and AUC | The curve and the area, step by step | [StatQuest — ROC and AUC, Clearly Explained!](https://www.youtube.com/watch?v=4jRBRDbJemM) · [Google ML Crash Course — ROC and AUC](https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc) |
| Logistic regression via MLE | Where cross-entropy comes from | [StatQuest — Logistic Regression Details Pt 2: Maximum Likelihood](https://www.youtube.com/watch?v=BfKanl1aSG0) · [Jurafsky & Martin, *Speech and Language Processing* (logistic regression chapter)](https://web.stanford.edu/~jurafsky/slp3/) |
| All sklearn metrics | Precision, recall, F-beta, AP, MCC, averaging | [sklearn — Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html) |
| BoW and TF-IDF | `CountVectorizer`, `TfidfVectorizer`, smoothing | [sklearn — Text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html) |
| Stratified CV | API and options | [`StratifiedKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html) |
| Leakage in research | Leakage audit across 17 fields | [Kapoor & Narayanan (2023), arXiv:2207.07048](https://arxiv.org/abs/2207.07048) |
| Class Colabs | The two notebooks run in class (sentiment demo; iris "Demo-Supervised Learning") | [Sentiment demo](https://colab.research.google.com/drive/15KHj6RVI4O_5LmLipq5fGQdak7nnjVbK) · [Iris demo](https://colab.research.google.com/drive/1m3W-ctbfzRUzl4mytiyAAhCMCkNSVNge) |
| Datasets used | Movie reviews (notebook) and Amazon polarity (case study) | [Pang & Lee — Movie Review Data](https://www.cs.cornell.edu/people/pabo/movie-review-data/) · [Zhang, Zhao & LeCun (2015), arXiv:1509.01626](https://arxiv.org/abs/1509.01626) |
| Spam filtering history | Word-probability spam filter | [Paul Graham — A Plan for Spam (2002)](https://paulgraham.com/spam.html) |

---
⬅️ [01 · Introduction](01-Introduction-to-ML-Paradigms.md) · [MLP Index](README.md) · ➡️ [03 · Supervised Learning: Regression](03-Supervised-Learning-Regression.md)
