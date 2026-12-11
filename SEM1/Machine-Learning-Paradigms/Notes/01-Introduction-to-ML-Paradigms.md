# 01 · Introduction to Machine Learning Paradigms

> **Course:** Machine Learning Paradigms (DS602) · Dr. Sunil Saumya · IIIT Dharwad
>
> **Lecture:** 1 October 2026 (Week 1), recorded in two parts.
>
> **Decks:** `01_MLP_Introduction.pdf` (dated 1 Oct 2026, 15 slides / 19 PDF pages) and `MLP_Course_Plan_Sep2026.pdf` (9 pages). **Slide numbers** in this note are the deck's own footer numbers ("n / 15"). Slides 1–13 equal their PDF page; slide 13 is then built up over PDF pages 13–17, so slide 14 = PDF page 18 and slide 15 = PDF page 19.
>
> **Transcripts:** `Class-Transcribe/Machine Learning Paradigms.pdf` is **part 1** (started 6:43 PM, 45 min): it begins in the middle of slide 4 and ends at the ChatGPT example for self-supervised learning (slide 9). `Class-Transcribe/Machine Learning Paradigms.txt` is **part 2** (7:30 PM, 23 min): generative learning, a long Q&A, then slides 10–13. Part 1 has three short gaps where the recording dropped (10:20–12:11, 26:29–28:22, 36:39–38:12); part 2 loses about a minute (13:13–14:17) in the middle of a question on pre-processing. The third file in that folder (3 Oct) belongs to [Note 02](02-ML-Pipeline-Hands-On.md).
>
> **Status:** Sections 2–12 follow the lecture in order and cover every slide and every class question. Sections 13–19 are deep-dive material that goes beyond the slides (tagged 🟡/🔴); read them after the core.
>
> **Written for beginners.** No prior machine learning assumed. Each idea starts with an everyday picture, then the definition (every symbol explained), then a small example worked by hand, then where it is used.
>
> **Code and figures:** notebook [`code/01_paradigms_hands_on.ipynb`](code/01_paradigms_hands_on.ipynb), figures from [`code/figures_01.py`](code/figures_01.py). Every number in this note was checked in Python (NumPy 2.4, scikit-learn 1.9.0, SciPy 1.18, SymPy 1.14); the notebook was re-executed end to end and every output quoted here matches. Every complete code block in this note was run and its exact output is shown under it; the three-line `if-else` rule in Section 3 is a fragment (Practice Problem P26 runs it), and the short blocks in Section 19 are marked as excerpts from the notebook.
>
> **Difficulty tags:** 🟢 core / on the slides · 🟡 needs practice / exam-standard · 🔴 beyond the slides
>
> ⚠️ **Important:** slide 4's `if-else` rule puts a student with exactly 60 marks in the **third** division, and slides 6 and 13 use **opposite** codes for positive/negative. [Section 20](#20-️-slide-corrections) lists every correction.

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [What is Machine Learning? (Slides 2–3)](#2-what-is-machine-learning-slides-23-)
3. [Conventional Programming vs Machine Learning (Slide 4)](#3-conventional-programming-vs-machine-learning-slide-4-)
4. [When to Use (and NOT Use) ML (Slide 5)](#4-when-to-use-and-not-use-ml-slide-5-)
5. [Case Study: Why Rule-Based Sentiment Analysis Fails (Slide 6)](#5-case-study-why-rule-based-sentiment-analysis-fails-slide-6-)
6. [Algorithm vs Model vs Code](#6-algorithm-vs-model-vs-code-)
7. [Two Phases: Training & Testing](#7-two-phases-training--testing-)
8. [Data Must Become Numbers: Features, Vectors, Embeddings](#8-data-must-become-numbers-features-vectors-embeddings-)
9. [The Learning Paradigms (Slides 7–9)](#9-the-learning-paradigms-slides-79-)
10. [Paradigm Comparison & How to Choose (Slides 10–11)](#10-paradigm-comparison--how-to-choose-slides-1011-)
11. [The ML Workflow and Our First Case Study (Slides 12–14)](#11-the-ml-workflow-and-our-first-case-study-slides-1214-)
12. [Data Drift & Why Models Degrade](#12-data-drift--why-models-degrade-)
13. [Each Paradigm as an Optimisation Problem](#13-each-paradigm-as-an-optimisation-problem-)
14. [Inductive Bias and the No-Free-Lunch Theorem](#14-inductive-bias-and-the-no-free-lunch-theorem-)
15. [ML vs Rules as a Cost/Benefit Decision](#15-ml-vs-rules-as-a-costbenefit-decision-)
16. [Drift: Formal Definitions and Detection Statistics](#16-drift-formal-definitions-and-detection-statistics-)
17. [Classifying Real Scenarios by Paradigm](#17-classifying-real-scenarios-by-paradigm-)
18. [Real-World Case Studies](#18-real-world-case-studies-)
19. [Code Walkthrough: the Hands-On Notebook](#19-code-walkthrough-the-hands-on-notebook-)
20. [Slide Corrections](#20-️-slide-corrections)
21. [Professor Emphasised](#21--professor-emphasised)
22. [Common Confusions](#22-️-common-confusions)
23. [Exam / Interview Questions](#23--exam--interview-questions)
24. [Practice Problems](#24--practice-problems)
25. [Cheat Sheet](#25--cheat-sheet)
26. [Go Deeper: Curated Links](#26--go-deeper-curated-links)

---

## 1. Big Picture

This course is about **the different ways a machine can learn from data**. Each "way" is called a **paradigm** (a standard pattern or approach).

Here is the whole first lecture in one sentence: *instead of a person writing the rules, we show the computer examples and let it find the rules itself; how we can do that depends on what kind of examples we have.*

The same problem (say, *"is this Amazon review positive or negative?"*) can be solved by different paradigms depending on **what data you have** (every example has its answer? none do? only a few do? no dataset at all, only a world to act in?) and **what problem you are solving**.

```mermaid
flowchart LR
    A["Problem + the data you have"] --> B{"Does each example<br/>come with its answer (label)?"}
    B -->|"Yes, all of them"| S["Supervised"]
    B -->|"None of them"| U["Unsupervised"]
    B -->|"Only a few"| SS["Semi-supervised"]
    B -->|"No, but answers can be<br/>cut out of the data itself"| SSL["Self-supervised"]
    A --> C{"No dataset, but the machine<br/>can act and get feedback?"}
    C -->|"Yes"| RL["Reinforcement learning"]
```

> 💡 **The one idea to remember:** in conventional programming a human writes the rules; in machine learning the machine **extracts the rules (patterns, thresholds) from data**. Everything else in this course is about *how* it does that under different data situations.

### 1.1 The words you need first 🟢

The lecture uses these words constantly. Learn them now; each is explained again where it first matters.

| Word | Plain meaning | Example from this lecture |
|---|---|---|
| **Data point** (row, example, sample) | one thing we have information about | one student, one product review |
| **Feature** (input, attribute, column) | one measured property of a data point | a student's total marks; the number of nouns in a review |
| **Label** (output, target, class) | the answer we want the machine to predict | the student's division (1, 2, 3); review sentiment (0/1) |
| **Dataset** | a table of data points, one per row | the 5-student marks table on slide 4 |
| **Labelled data** | every row has its label filled in | reviews that a human has marked positive/negative |
| **Rule / pattern / threshold** | the logic that turns inputs into the output | "total ≥ 60 → first division" |
| **Algorithm** | a general recipe for finding rules from data | logistic regression, k-means (Section 6) |
| **Model** | what you get after running the algorithm on data: the learned rule | "total > 60 → first" found from the 5 rows (Section 3) |
| **Training** | the learning step: the model looks at examples and adjusts itself | Section 7 |
| **Testing** (prediction, inference) | using the trained model on new, unseen data | Section 7 |

The professor said in class: *"Output and label, I'll be using it interchangeably, but both are same."*

### 1.2 The course plan (`MLP_Course_Plan_Sep2026.pdf`) 🟢

**Course facts (plan p. 2):** Machine Learning Paradigms, code **DS602**, credits **3-0-0-0-3** (written as L-T-P-S-C on the plan: 3 lecture hours, 3 credits). **Prerequisites:** basic linear algebra, probability, statistics and programming.

**Objectives (p. 3):** introduce diverse learning paradigms from foundational to emerging; build conceptual and practical understanding through datasets and algorithms; explore advanced paradigms such as meta-learning, multimodal and generative learning; give hands-on experience with industry-standard tools.

**Learning outcomes (p. 3):** differentiate the ML paradigms; implement paradigm-specific algorithms on real datasets; use state-of-the-art tools; design solutions with advanced paradigms such as zero-shot and multimodal learning.

**Structure (p. 4):** Unit 1 foundational and classic paradigms · Unit 2 advanced paradigms · Unit 3 emerging paradigms.

**Tentative schedule (p. 5), with the case studies of p. 6:**

| Week | Topic | Focus (as printed) |
|---|---|---|
| 1 | Introduction to ML paradigms | Ice-breakers, overview, key terminologies (this note) |
| 2–3 | Supervised & unsupervised learning | Regression, classification, clustering. Case studies: linear regression for house prices (scikit-learn); k-means for image segmentation (scikit-learn, Matplotlib) |
| 4 | Semi-supervised & active learning | Label propagation, uncertainty sampling |
| 5 | Self-supervised learning | Contrastive learning (SimCLR) |
| 6 | Reinforcement learning | Q-learning and OpenAI Gym |
| 7 | Transfer learning | Fine-tuning ResNet |
| 8 | Generative learning | Transformer, language modelling |
| 9 | Zero-shot, one-shot, few-shot | Siamese networks |
| 10 | Continual learning | Progressive neural nets |
| 11 | Multimodal learning | Cross-modal attention, VQA (visual question answering) |
| 12 | Meta-learning | MAML |
| 13 | Other emerging paradigms | State-of-the-art exploration, student presentations |
| 14 | Wrap-up & final projects | Reviews, evaluations, demos |

The plan is "tentative": the actual lectures took longer (see the [MLP index](README.md) for what was covered when), and page 4's week ranges do not match this table (Section 20).

**Evaluation (pp. 7–8):**

| Component | Weight | Details |
|---|---|---|
| Attendance | 10% | at least 75% needed to sit the end-sem; 75–90% → 4%, 90–95% → 8%, 95–100% → 10% |
| Class notes | 10% | a 50–100 word summary per class; full credit if submitted within 1 day, 5% if later but before the deadline |
| Project | 15% | |
| Assignments | 20% | implementing algorithms and analysing results |
| Quiz | 10% | one quiz, in week 4; theory and algorithm fundamentals |
| Mid-sem exam | 15% | weeks 1–7 |
| End-sem exam | 20% | weeks 1–14 |

Engagement components (attendance, notes, project) total 35%; assessment components 65%.

> 💡 **Tip:** the Cheat Sheet at the end of each note ([Section 25](#25--cheat-sheet) here) ends with a 50–100 word summary you can adapt for the class-notes component.

---

## 2. What is Machine Learning? (Slides 2–3) 🟢

### Everyday picture

How did you learn to tell a ripe mango from an unripe one? Nobody gave you a rulebook ("if the skin is yellow above 73% and it gives 2 mm under the thumb…"). You saw many mangoes, tasted some, got some wrong, and your brain worked out the pattern. **Machine learning is getting a computer to learn a pattern from examples in the same way**, instead of being handed the rule.

### Definition (slide 3)

* The term **"Machine Learning"** was coined by **Arthur Samuel**, an MIT alumnus, in **1959**. He built a checkers (draughts) program that got better by playing games, including against itself, until it played better than Samuel himself.
* ML grew out of **statistical learning** (using statistics to find patterns in data) and **pattern recognition** (teaching computers to recognise shapes, sounds, characters).
* **Goal:** make computers **learn from data without being explicitly programmed** with the rules.

Slide 3's picture puts the two approaches side by side:

```mermaid
flowchart LR
    subgraph C3["Conventional approach (slide 3)"]
      DI1["Data / input"] --> X1["+"]
      PR1["Program"] --> X1
      X1 --> OUT1["Output"]
    end
    subgraph M3["Machine learning approach (slide 3)"]
      DI2["Data / input"] --> X2["+"]
      OU2["Output"] --> X2
      X2 -->|"Algorithm"| PR2["Program"]
    end
```

In conventional programming you supply the data and the program, and get the output. In machine learning you supply the data **and the output** (examples of right answers), and an algorithm produces the "program": the rules. Slide 4 repeats this picture with marks and divisions, and calls the produced program **"Rules"**.

### A more formal definition (Tom Mitchell, 1997) 🟡

Not on the slides, but the standard textbook definition and a common exam question:

> A program is said to **learn** from experience **E** with respect to some task **T** and performance measure **P**, if its performance at T, as measured by P, improves with experience E.

In plain words: name the job (T), name the examples (E), name the score (P). Learning = the score goes up as the examples pile up.

| Example | Task T | Experience E | Performance P |
|---|---|---|---|
| Spam filter | classify an email as spam / not spam | emails that users have marked as spam | % of emails classified correctly |
| Review sentiment | label a review positive / negative | reviews already labelled | accuracy (% correct) |
| Self-driving car | drive safely | driving episodes (actions and what happened) | reward for safety and efficiency |

### Where ML sits (from the Q&A)

```
Artificial Intelligence (AI): any technique that makes machines act intelligently
 └── Machine Learning (ML): AI that learns its rules from data
      └── Neural Networks / Deep Learning: ML with many-layered "neural" models
           └── Large Language Models (LLMs), Generative AI (ChatGPT, etc.)
```

Professor (Q&A, part 2): *"LLM is a neural network. A neural network is machine learning. And machine learning is a part of AI."* Asked "GenAI is deep machine learning, right? Deep neural network?", he agreed: generative AI is built on **deep** neural networks (networks with many layers; [Note 09](09-Neural-Networks-and-Self-Supervised-Learning.md) builds one from scratch).

### The reading list (slide 2)

Duda & Hart, *Pattern Classification* (Wiley, 2001) · C. M. Bishop, *Neural Networks for Pattern Recognition* (1995) · B. Yegnanarayana, *Artificial Neural Networks* (PHI, 1999) · C. M. Bishop, *Pattern Recognition and Machine Learning* ("PRML", Springer, 2006) · A. Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (O'Reilly, 2019) · the [scikit-learn documentation](https://scikit-learn.org/stable/). For a beginner, Géron is the friendliest; Bishop's PRML is the most mathematical.

---

## 3. Conventional Programming vs Machine Learning (Slide 4) 🟢

### Everyday picture

*Conventional:* your grandmother gives you her written recipe; you follow it exactly. *Machine learning:* you are given 50 plates of her finished dish and the ingredients that went into each, and you must work out the recipe yourself. Same kitchen, opposite direction.

### The slide example: computing a student's Division

| Quiz I (/15) | Quiz II (/15) | Mid Sem (/30) | End Sem (/40) | **Total (Input)** | **Division (Label)** |
|---|---|---|---|---|---|
| 12 | 15 | 10 | 30 | 67 | 1 |
| 15 | 15 | 18 | 33 | 81 | 1 |
| 5 | 5 | 21 | 22 | 53 | 2 |
| 2 | 5 | 10 | 25 | 42 | 3 |
| 7 | 12 | 25 | 25 | 69 | 1 |

Each row is one student (a data point). The **Total** is the input (it adds up to 100: 15 + 15 + 30 + 40; every row's total checks out). The **Division** is the label.

**Conventional approach:** a human writes the rules. The usual Indian convention, which the professor quoted, is 60% and above → first division, 45–60% → second, below 45% → third:

```python
if total >= 60:   division = "first"
elif total >= 45: division = "second"
else:             division = "third"
```

(The slide's own version writes `totalMarks > 60` and `totalMarks < 60`, which accidentally sends a student with exactly 60 to the third division. Run it with 60 and see; [Section 20](#20-️-slide-corrections) has the details. The version above is the corrected one.)

**ML approach:** give the machine the `(total, division)` pairs plus a learning algorithm. The machine **discovers the thresholds itself**.

```mermaid
flowchart LR
    subgraph CONV["Conventional approach"]
      D1["Input: totalMarks = 58"] --> P1["Rules written by a human<br/>(if-else)"] --> O1["Output: second"]
    end
    subgraph ML["Machine learning approach"]
      D2["Inputs: totalMarks"] --> A2["Algorithm"]
      L2["Labels: first / second / third"] --> A2
      A2 --> R2["Learned rules = the MODEL"]
    end
```

The slide's caption for the right half: *"It learns by finding patterns in data."*

> 🎯 **The fundamental difference (professor's words):** *"Rule extraction, program extraction, or threshold identification: the machine does, rather than we as human beings were doing in the conventional approach."*

### Worked example: let an algorithm find the thresholds 🟢

A **decision tree** is a learning algorithm that looks for the best "is the input ≤ some number?" questions. Give it the five students and nothing else:

```python
from sklearn.tree import DecisionTreeClassifier, export_text

totals    = [[67], [81], [53], [42], [69]]   # input: one column (slide 4)
divisions = [1, 1, 2, 3, 1]                  # label: division

model = DecisionTreeClassifier(random_state=0).fit(totals, divisions)
print(export_text(model, feature_names=["total"]))
print(model.predict([[58], [60], [75], [30]]))
```

Output:

```
|--- total <= 60.00
|   |--- total <= 47.50
|   |   |--- class: 3
|   |--- total >  47.50
|   |   |--- class: 2
|--- total >  60.00
|   |--- class: 1

[2 2 1 3]
```

Step by step, what happened:

1. Nobody typed 60 or 45. The algorithm sorted the totals (42, 53, 67, 69, 81) and placed each cut **half-way between neighbouring students of different divisions**: (53 + 67)/2 = **60** and (42 + 53)/2 = **47.5**.
2. The first cut is exactly the human rule's 60. The second (47.5) is not 45, because no student in the data scored between 42 and 53, so the data cannot tell the machine where in that gap the true line is.
3. New students: 58 → 2, 60 → 2, 75 → 1, 30 → 3. Note that 60 → second: the learned rule says "> 60 is first", while the true rule says "≥ 60". With five examples, the machine cannot know which side of 60 a student with exactly 60 belongs to.

**Lesson:** the machine really does extract the rule, but it can only be as good as the examples it saw. More data near the boundaries would pin them down (this idea returns in Section 7 and, formally, in Section 13.1).

The professor added two points in class:

* If the totals were out of 40 instead of 100, a hand-written rule would have to be rewritten, but the same algorithm would simply find new thresholds from the new data.
* Thresholds can be **absolute** (fixed 60%) or **relative** (based on how the class performed, like grading on a curve). A learned rule naturally adapts to the data it sees.

### "If there is no program, what is ML?" (asked in class)

A student asked whether ML means there is no program. Answer: we still **write code** (to load the data, call the algorithm, print results). What we *don't* write is **the pattern / rule / threshold**. *"Code is different and identifying the pattern [is different]… threshold identification in the data, we don't do manually, machine does for us."* And yes, the algorithm must be supplied as an input too: in practice we call a library (such as scikit-learn) where the algorithms are already implemented.

---

## 4. When to Use (and NOT Use) ML (Slide 5) 🟢

### Everyday picture

You would not hire a data scientist to tell you that water boils at 100 °C; the rule is known. You *might* hire one to predict which of your customers will leave next month, because nobody can write that rule down.

### Rule of thumb (slide 5)

* **Rules are simple and can be hand-coded → DON'T use ML.**
* **Data is high-dimensional, or rules are hard to define → USE ML.**

"High-dimensional" just means **many input columns** (features). One column = 1 dimension; five columns = 5 dimensions.

### Case 1: one-dimensional, simple → no ML needed

`Total → Division`. One input column; you can eyeball the threshold. ML *could* be used, but, in the professor's words, *"it will come with huge cost. Cost in terms of preparing the data, … training your machine learning models."* A three-line `if-else` is cheaper and fully explainable. The slide calls this **rule-based**.

### Case 2: high-dimensional → ML suitable

Each row describes a piece of text by five numbers; the class is 0 or 1 (slide 5, all 7 rows):

| Nouns | Verbs | Entropy | Difficult Words | Lex Diversity | Class |
|---|---|---|---|---|---|
| 8 | 7 | 0.169 | 12 | 0.964 | 1 |
| 25 | 19 | 0.059 | 23 | 0.667 | 1 |
| 19 | 8 | 0.087 | 15 | 0.769 | 1 |
| 42 | 21 | 0.044 | 31 | 0.629 | 1 |
| 169 | 94 | 0.013 | 126 | 0.492 | 1 |
| 71 | 28 | 0.030 | 64 | 0.664 | 0 |
| 39 | 23 | 0.042 | 31 | 0.651 | 1 |

What the columns mean (the slide does not say; these are standard text-statistics features): **Nouns, Verbs** = how many of each word type; **Entropy** = a number measuring how unpredictable the word choice is; **Difficult Words** = words outside a list of common easy words; **Lex(ical) Diversity** = distinct words ÷ total words (1.0 means no word repeats).

Why hand-coding fails here (professor's reasons):

1. **Several conditions interact.** The class depends on a *combination* of 5 columns, not one. The professor's analogy: *"If tomorrow there is no rain, AND I get a vehicle on time, then I'll reach college at 9."* No single condition decides.
2. **The values are continuous and unbounded.** `Nouns` can be anything from 0 to infinity; `Entropy` is a decimal. There are infinitely many candidate thresholds, so you cannot search them by hand. *"Identifying the threshold is extremely difficult. And that's where machine learning is suitable."*

Try it: look at the one class-0 row (71 nouns, 28 verbs …). Can you write one rule that separates it from all six class-1 rows and would still work on the next 10,000 rows? That is the difficulty.

### Worked example: counting candidate rules

Suppose for each column you only consider 10 possible thresholds. A rule picks one threshold per column, so the number of different rules is $`10 \times 10 \times \dots`$, once per column:

| Columns *d* | Candidate rules $`10^d`$ |
|---|---|
| 1 (Case 1) | 10 |
| 5 (Case 2) | 100,000 |
| 100 (normal for text) | $`10^{100}`$, more than the number of atoms in the universe |

A human can check 10 rules; nobody can check $`10^{100}`$. Learning algorithms search this space cleverly using **optimisation** (step-by-step improvement of a score, such as gradient descent in [Note 03](03-Supervised-Learning-Regression.md)).

### 🔴 Deeper: the curse of dimensionality

High dimensions also break our geometric intuition. In many dimensions, **all points end up roughly the same distance apart**, so "nearest" stops meaning much. Measure it: put 500 random points in a cube with *d* dimensions and compare the nearest and farthest neighbour of one point.

```python
import numpy as np

rng = np.random.default_rng(0)
for d in [2, 10, 100, 1000]:
    X = rng.random((500, d))                       # 500 random points in a d-dimensional unit cube
    dist = np.linalg.norm(X[1:] - X[0], axis=1)    # distances from point 0 to the other 499
    print(f"d={d:5d}  nearest={dist.min():6.2f}  farthest={dist.max():6.2f}  farthest/nearest={dist.max()/dist.min():5.2f}")
```

Output:

```
d=    2  nearest=  0.01  farthest=  0.94  farthest/nearest=67.13
d=   10  nearest=  0.58  farthest=  1.92  farthest/nearest= 3.32
d=  100  nearest=  3.63  farthest=  4.95  farthest/nearest= 1.36
d= 1000  nearest= 12.29  farthest= 13.62  farthest/nearest= 1.11
```

In 2-D the farthest point is 67× farther than the nearest; in 1000-D only 1.11×. This is called the **curse of dimensionality**. It is one more reason why human rule-writing fails in high dimensions, and it matters for distance-based methods such as k-means and DBSCAN ([Note 05](05-Unsupervised-Learning-Clustering.md), [Note 06](06-Unsupervised-Learning-DBSCAN.md)).

### Real-world decision examples

| Problem | ML? | Why |
|---|---|---|
| GST calculation on an invoice | ❌ | the law gives an exact formula |
| Grade → division | ❌ | fixed thresholds |
| Sorting a list | ❌ | an exact algorithm exists |
| Detecting fraudulent UPI transactions | ✅ | hundreds of signals, and the patterns change constantly |
| Diagnosing diabetic retinopathy from eye images | ✅ | every pixel is a dimension: millions of them |
| Predicting a house price | ✅ | many interacting factors (area, location, age …) |

Section 15 turns this rule of thumb into a cost calculation.

---

## 5. Case Study: Why Rule-Based Sentiment Analysis Fails (Slide 6) 🟢

### The task

**Sentiment analysis** = deciding whether a piece of text expresses a positive or negative opinion. Slide 6: *predict whether a product review is Positive (0) or Negative (1).*

| ID | Rating | Review Text | Class |
|---|---|---|---|
| 0 | 1 | Worst product...power bank started to burn...what can I do... | 1 |
| 2 | 1 | Don't buy...used product...full heating problem... | 1 |
| 3 | 1 | It is the worst product...DISSAPOINTED...stopped working | 1 |
| 4 | 4 | Didn't expect much...very satisfied with the product... | 0 |
| 5 | 1 | Worked well...then stopped working...cheated from Amazon | 0 |

**Rating** is the star rating (1–5, a discrete number); **Review Text** is **unstructured** data: no fixed format, with "...", capitals, misspellings ("DISSAPOINTED"), short forms and emojis. ID 1 is simply not in the sample.

> ⚠️ **Label codes are arbitrary.** On this slide **1 = negative, 0 = positive**. In the transcript the professor said the opposite (*"class 1, which may be the positive, or class 0, which is negative"*), and slide 13's case study also uses **1 = positive, 0 = negative**. Neither is wrong; a label is just a code. Always check which convention a dataset uses. Also notice row 5 ("cheated from Amazon", rating 1) is labelled **0 = positive** under this slide's own code: that looks like a **label-noise** example. Real datasets contain wrong labels too.

**Why it matters (from the lecture):** e-commerce sites receive thousands of reviews per product. Classifying them lets new customers see at a glance whether a product is good and make an informed decision, and lets companies drill down to which **part** of a product people like or dislike ("battery: negative, camera: positive"). That finer version is called **Aspect-Based Sentiment Analysis (ABSA)**.

### Three ways to solve it

1. **Manual (human experts such as linguists):** the most accurate, but impossible at Amazon scale: *"we don't have that much manpower."*
2. **Rule-based (a keyword dictionary):** `if review contains "worst", "disappointed", "didn't", "don't" → negative`. This is the conventional approach.
3. **Machine learning:** learn the sentiment signal from labelled examples.

### Worked example: run the professor's keyword rule on the slide's reviews

The professor's dictionary in class was *worst, disappointed, didn't ("DINT"), don't*. Code it and test it on the five rows:

```python
reviews = [  # (ID, review text, true class) from slide 6; 1 = negative, 0 = positive
    (0, "Worst product...power bank started to burn...what can I do...", 1),
    (2, "Don't buy...used product...full heating problem...", 1),
    (3, "It is the worst product...DISSAPOINTED...stopped working", 1),
    (4, "Didn't expect much...very satisfied with the product...", 0),
    (5, "Worked well...then stopped working...cheated from Amazon", 0),
]
negative_words = ["worst", "disappointed", "didn't", "don't"]   # the professor's dictionary

for rid, text, true in reviews:
    hits = [w for w in negative_words if w in text.lower()]
    pred = 1 if hits else 0
    print(rid, "pred", pred, "true", true, "OK " if pred == true else "WRONG", hits)
```

Output:

```
0 pred 1 true 1 OK  ['worst']
2 pred 1 true 1 OK  ["don't"]
3 pred 1 true 1 OK  ['worst']
4 pred 1 true 0 WRONG ["didn't"]
5 pred 0 true 0 OK  []
```

Reading the result row by row:

* **Row 3:** "disappointed" never matched, because the reviewer misspelt it "DISSAPOINTED". The rule was saved only by "worst".
* **Row 4:** "Didn't expect much … very satisfied" is **positive**, but "didn't" triggered the negative rule. One innocent word flipped the answer.
* **Row 5:** the rule says positive and the label agrees, but the review clearly reads negative ("stopped working… cheated"). The rule is "right" only because the label is probably wrong.

Score: 4/5 = 80% on five hand-picked rows, and two of the four "successes" are luck. On thousands of new reviews it would do much worse.

### Why rule-based fails (slide 6 plus the professor's list)

| Problem | Example |
|---|---|
| The dictionary is never complete | 1,000 reviews today, 10,000 tomorrow, with new words: "this phone is mid" |
| **Sarcasm** | "Great, it died in 2 days. Just great." (contains "great", but negative) |
| **Mixed sentiment** | "Camera is awesome, battery is worst." |
| Long, unstructured, noisy text | "...", typos, short forms, capitals |
| Emojis carry meaning | removing 😍 or 😡 throws away the sentiment signal |
| **Language is contextual** | "This movie was *sick*!" (positive among young people); the same word can appear in positive or negative reviews |
| Different readers, different readings | *"When you read, you can have one meaning. When I read, I can get some other meaning."* |

### Why ML is suitable (slide 6)

* It **learns patterns and sentiment signals from training data** rather than from hand-written rules.
* It **works with vectorised data** (text turned into lists of numbers such as TF-IDF or embeddings: Section 8).
* It **scales** better to large, varied collections of text.

How it finds the pattern is, in the professor's words, *"what this whole course is about."*

---

## 6. Algorithm vs Model vs Code 🟢

A frequently confused trio; students asked about it four times in class.

### Everyday picture

A **recipe** in a cookbook (algorithm), the **dish** you actually cooked with today's ingredients (model), and your **kitchen and utensils** (code) are three different things.

| Term | Meaning | Analogy | Example from this lecture |
|---|---|---|---|
| **Algorithm** | a *series of steps* to solve a task; theory / maths, independent of any dataset | the recipe | "Decision tree: repeatedly split the data at the threshold that best separates the classes" |
| **Model** | the algorithm **after it has been trained on data**: it now holds specific learned numbers (**parameters**) | the dish you cooked | "total > 60 → first; 47.5 < total ≤ 60 → second; else third" (Section 3) |
| **Code** | the implementation (Python, scikit-learn) that runs the algorithm on data to produce a model | the kitchen | `DecisionTreeClassifier().fit(totals, divisions)` |

Professor: *"Algorithm is a series of steps to solve a particular task."* And when asked whether linear regression is an algorithm or a model: *"It's an algorithm which we convert into a model… because model can take the data, run on it, gets trained and give you the result. Algorithm is only: what is linear regression, what are the steps. It's like theory and implementation."* To the question "by algorithm you mean some kind of code?": *"No, algorithm is not a code."*

**The linear-regression example, made concrete.** Take the five reviews of this deck's case study (slide 13, Section 11). The regression deck later uses the same five reviews with their votes (3, 15, 5, 20, 4) as the output and each review's word count (7, 8, 4, 7, 5, as that deck prints them) as the input.

* **Algorithm:** linear regression, "find the straight line $`\text{votes} = m \times \text{words} + c`$ that misses the data as little as possible", where a miss is measured as (predicted votes − actual votes)², added up over all rows ($`m`$ = slope, how many extra votes per extra word; $`c`$ = intercept, where the line crosses 0 words). These steps are the same for any dataset.
* **Model:** running that algorithm on these five reviews gives $`m = 29.6/10.8 = 2.74`$ and $`c = -7.59`$, i.e. the trained model **votes ≈ 2.74 × words − 7.59**. A 6-word review gets the prediction $`2.74 \times 6 - 7.59 = 8.85`$ votes.
* **Code:** for example `np.polyfit(words, votes, 1)` or scikit-learn's `LinearRegression().fit(...)`, which both return 2.7407 and −7.5926.

Different data would give the same algorithm different numbers, i.e. a different model. The full hand calculation is in [Note 03, Section 6](03-Supervised-Learning-Regression.md#6-worked-example--slide-correction-), which also shows that the regression slide's own answer (votes = 4.41 × words − 18.00) is an arithmetic error: that line misses the data more (average squared miss 36.44) than the correct one (30.41).

**Classification algorithms named in class** (classification = predicting a category such as positive/negative): **Logistic Regression** ([Note 04](04-Supervised-Learning-Classification.md)), **Support Vector Machine (SVM)**, **Neural Networks** ([Note 09](09-Neural-Networks-and-Self-Supervised-Learning.md)). All three can be trained on the same data; each would produce a different model.

---

## 7. Two Phases: Training & Testing 🟢

> *"The most important part: this machine learning algorithms or models … works in two phases."*

### Everyday picture

To drive, you first **learn** with an instructor on practice roads, then you **drive alone** on roads you have never seen. A good driver handles the new roads; someone who only memorised the practice route does not.

| Phase | What happens | Human analogy |
|---|---|---|
| **Training (learning)** | the model sees input–output examples and adjusts itself | learning to drive with an instructor |
| **Testing (inference / prediction)** | the model predicts on **new, unseen** data | driving alone on a new road |

* **Conventional software has no training phase:** you write the code once; every input goes straight to an output.
* In ML we **validate** (check) the model by testing it on data it **did not see during training**. That is how we know it learned the *pattern* and did not just memorise the examples.

```mermaid
flowchart LR
    TD[("Training data<br/>inputs + labels")] --> TR["Training"] --> MOD["Trained model"]
    NEW[("New / test data<br/>inputs only")] --> MOD --> PRED["Predictions"]
    PRED -.->|"compare with the true labels"| EV["Evaluation"]
```

### Worked example: perfect in training, 60% on new students

Train the decision tree of Section 3 on the five slide-4 students, then test it on five new students whose true division follows the real rule (≥ 60 first, ≥ 45 second):

```python
from sklearn.tree import DecisionTreeClassifier

# Phase 1, training: the five students on slide 4
model = DecisionTreeClassifier(random_state=0).fit([[67], [81], [53], [42], [69]], [1, 1, 2, 3, 1])
print("training accuracy:", model.score([[67], [81], [53], [42], [69]], [1, 1, 2, 3, 1]))

# Phase 2, testing: five NEW students, true division from the real rule (>= 60 first, >= 45 second)
new_totals = [[72], [50], [46], [30], [60]]
true_div   = [1, 2, 2, 3, 1]
print("predictions:", model.predict(new_totals), " truth:", true_div)
print("test accuracy:", model.score(new_totals, true_div))
```

Output:

```
training accuracy: 1.0
predictions: [1 2 3 3 2]  truth: [1, 2, 2, 3, 1]
test accuracy: 0.6
```

**Accuracy** = correct predictions ÷ total predictions. Training: 5/5 = 100%. Testing: 72 ✓, 50 ✓, 46 ✗ (predicted 3 because the learned cut is 47.5, not 45), 30 ✓, 60 ✗ (predicted 2 because the learned rule is "> 60"). So 3/5 = **60%**.

The training score said "perfect"; only the test on unseen data revealed the two wrong boundaries. **That is why the test phase exists.** ([Note 02](02-ML-Pipeline-Hands-On.md) does this properly with `train_test_split`.)

---

## 8. Data Must Become Numbers: Features, Vectors, Embeddings 🟡

> *"Machine doesn't understand ABCD. Machine only understands numbers."*

### Everyday picture

You may read English, Hindi and Kannada, but a page of Chinese is just shapes to you until someone translates it. Raw text is "Chinese" to a computer; we must translate it into the only language it reads: **numbers**. The professor used exactly this analogy.

Everything (text, image, audio, video) must be converted into numbers before a model can learn from it:

| Data type | How it becomes numbers |
|---|---|
| Image | already a **matrix** (grid) of pixel values, e.g. 28×28 numbers for a small grey image, 224×224×3 for colour |
| Text | hand-crafted **features** (word count, noun count) **or** a **vector** (TF-IDF, word embeddings) |
| Speech | turned into frequency features over time (spectrogram, MFCC) → vectors |
| Video | a sequence of image frames → stacks of matrices |

A **vector** is simply an ordered list of numbers, such as `[1, 0, 1, 0, 0, 1]`.

### Two approaches

```mermaid
flowchart LR
    T["Raw text"] -->|"Approach 1: feature engineering<br/>classic ML"| F["Hand-crafted features<br/>word count, noun count, entropy"] --> M1["ML model"]
    T -->|"Approach 2: representation learning<br/>deep learning"| V["Vector / embedding<br/>learned automatically"] --> M2["Neural network"]
```

1. **Feature extraction (manual):** a **domain expert** decides which features matter (a linguist for text, a doctor for medical records). The five columns of slide 5's Case 2 are such features. This is the usual route in classic ML, when datasets were small.
2. **Automatic (deep learning):** convert the raw input to a vector and let a neural network learn the useful features itself. *"Both the work machine itself does."* This is needed now because data come in millions or billions of rows, where manual feature design does not scale.

### Worked example: turning three reviews into vectors (bag of words)

The simplest text vector is the **bag of words**: list every word that occurs (the **vocabulary**), then count how often each appears in each review.

```python
import numpy as np

docs = ["worst product ever", "love this product", "worst worst service"]
vocab = sorted({w for d in docs for w in d.split()})
print(vocab)
vecs = np.array([[d.split().count(w) for w in vocab] for d in docs])
print(vecs)

def cosine(u, v):
    return u @ v / (np.linalg.norm(u) * np.linalg.norm(v))

print(round(cosine(vecs[0], vecs[1]), 3), round(cosine(vecs[0], vecs[2]), 3), round(cosine(vecs[1], vecs[2]), 3))
```

Output:

```
['ever', 'love', 'product', 'service', 'this', 'worst']
[[1 0 1 0 0 1]
 [0 1 1 0 1 0]
 [0 0 0 1 0 2]]
0.333 0.516 0.0
```

Each review is now a vector with 6 numbers, one per vocabulary word. "worst worst service" has a 2 in the "worst" position.

**Comparing vectors: cosine similarity.** Vectors have a **direction**, and the angle between two vectors tells you how alike they are. The **cosine similarity** is

```math
\cos(u, v) = \frac{u \cdot v}{\lVert u\rVert\,\lVert v\rVert}
```

where $`u \cdot v`$ (the **dot product**) = multiply matching entries and add, and $`\lVert u\rVert`$ (the **length**) = square root of the sum of squared entries. It is 1 when the vectors point the same way and 0 when they share nothing.

By hand, review 1 vs review 3: dot product = only "worst" is shared, $`1 \times 2 = 2`$; lengths $`\sqrt{1+1+1} = 1.732`$ and $`\sqrt{1+4} = 2.236`$; cosine $`= 2/(1.732 \times 2.236) = 0.516`$. Review 1 vs review 2 share only "product": $`1/(1.732 \times 1.732) = 0.333`$. Reviews 2 and 3 share nothing: 0.

So the two complaints are the most similar pair. Bag of words already captures something useful, but it ignores word order and meaning ("not good" and "good" look alike), which is why better vectors (TF-IDF, embeddings) exist. Note 02 builds hand-crafted features for this task, and [Note 11](11-Transfer-Learning.md) explains learned word embeddings.

### Vector vs embedding

* The professor: *"Embedding is a vector. Both are interchangeable. For now, let us understand embedding = vector… there is a meaning behind [the name]; we'll talk about that also."*
* The nuance (beyond the slides): an **embedding** is a *learned*, dense (mostly non-zero) vector in which **geometry carries meaning**: words or sentences with similar meaning end up close together. The classic example: `vec("king") − vec("man") + vec("woman") ≈ vec("queen")`.

> ⚠️ **Class confusion clarified:** a student asked whether the 0/1 class column is "the vector". No: *"Classification is for the output. Vectorisation is for the input."* The review text becomes a vector; the label (0/1) is the output we predict.

### Bits and hardware

The machine ultimately stores everything as 0s and 1s, but *"that part we will not get involved. It is a part of hardware."* As ML practitioners we work at the level of numbers and vectors.

### Does the hardware change what is learned? (asked in class)

Q: *Does learning depend on whether we use a quantum or a classical computer?*
A: **What is learned depends on the data and the algorithm only.** Hardware (CPU, GPU, TPU, quantum) affects **speed / latency** and how much data you can practically process: *"Machine has to do with the latency and all other things."*

> 🔴 *Fine print:* in practice, floating-point rounding and the order of parallel operations on GPUs can cause tiny numerical differences between machines, but conceptually the professor's statement holds.

---

## 9. The Learning Paradigms (Slides 7–9) 🟢

### Before the paradigms: ML in action (slide 7)

Slide 7 lists where ML already works around you (the professor: *"everywhere nowadays… in our day-to-day life, like YouTube, machine learning is working at the back end"*):

| Domain (slide 7) | Application | What the model does |
|---|---|---|
| Healthcare | disease detection | flags disease in scans or patient records |
| Finance | credit scoring, fraud detection | predicts the risk that a loan defaults; flags suspicious transactions |
| Retail | product recommendations | suggests items similar to what you bought or viewed |
| Manufacturing | predictive maintenance | predicts that a machine will fail soon from its sensor readings |
| Daily life | Google Maps, Netflix, Amazon | travel-time prediction; "because you watched…"; "customers also bought…" |

### Why "paradigms"?

The course is named *Paradigms* because there are **multiple ways to make a machine learn**. *"The task is to make the machine learn from the data… we can make the machine learn from the data in multiple ways. That is what we say a paradigm."* Which way you use depends on the data situation and on the problem. Slide 8 pictures the three main ones:

```mermaid
flowchart LR
    subgraph SUP["Supervised"]
      I1["Input"] --> M1["Model"] --> O1["Output (known during training)"]
    end
    subgraph UNS["Unsupervised"]
      I2["Input"] --> M2["Model<br/>(no output given)"]
    end
    subgraph RLB["Reinforcement"]
      AG(("Agent")) -->|"Action"| ENV["Environment"]
      ENV -->|"Observation / reward"| AG
    end
```

### 9.1 Supervised Learning 🟢

**Everyday picture:** a student solving practice problems with the answer key at the back of the book. After each attempt, the key says how far off you were.

* **Data:** input–output **pairs** $`(x_i, y_i)`$, where $`x_i`$ is the input of the $`i`$-th example (e.g. a review) and $`y_i`$ its correct output (e.g. 1 = positive). Such a dataset is called **labelled**. Slide 9: *learns a function from labelled input-output pairs* (a **function** = a rule that turns each input into an output).
* **Why "supervised":** the true label acts like a **supervisor** (teacher). If the model says class 0 but the truth is 1, the error tells it to correct itself.
  * Professor's example: the model says $`2 \times 2 = 3`$; the target 4 tells it *"you are off by 1 unit, adjust"*. When it outputs 4, it is doing right.
  * Like a teacher correcting you in class, or parents guiding you at home.
* **The most popular, most reliable and easiest** paradigm, but it needs labels, and **labels cost money** (someone has to annotate every example by hand).
* **Two flavours:** **regression** (the output is a continuous number, like a price: [Note 03](03-Supervised-Learning-Regression.md)) and **classification** (the output is a category, like positive/negative: [Note 04](04-Supervised-Learning-Classification.md)).
* **Examples:** house-price prediction, spam detection, disease diagnosis from X-rays, the review-sentiment task with the Class column.

### 9.2 Unsupervised Learning 🟢

**Everyday picture:** sorting a box of mixed buttons when nobody tells you the categories. You discover groups (by colour, size, number of holes) yourself.

* **Data:** inputs only, **no labels**. Slide 9: *finds hidden patterns or structures in unlabelled data.*
* **Goal:** find **hidden structure**, most often **clusters** (groups of similar items).
* Professor's example: take the review table and **delete the Class column**. You can still group similar reviews into clusters, but *"I cannot prove whether this cluster is correct… because there is no ground truth"* (no true labels to compare with). There are other ways to measure how *good* a cluster is (for example the silhouette score, [Note 05](05-Unsupervised-Learning-Clustering.md)), but you cannot say "this cluster is class 0".
* **Professor's healthcare example:** a hospital hands you thousands of patient PDF files, with no labels, and asks you to group the patients by disease (cancer, liver problems, sinus…). That is clustering.
* **Why it is common:** labels come with a cost (*"someone has labelled it… we have millions of data, trillions of data. Who will label that? It will take years."*), so often you only have unlabelled data and still want to learn from it.
* **Examples:** customer segmentation, grouping news articles, anomaly detection, image segmentation. Algorithms named in class: **k-means** and **hierarchical clustering** (Notes 05–06).

### 9.3 Reinforcement Learning (RL) 🟢

**Everyday picture:** learning to ride a bicycle. Nobody gives you a dataset; you try, wobble, fall (bad), stay up (good), and slowly your body learns what works.

* **Data:** none up front! *"In the first case we had input-output both. In the second case only input. Third case, we don't have anything."* An **agent** learns by **acting** in an **environment** and receiving **rewards** (good) or **penalties** (bad). Slide 9: *learns by interacting with an environment to maximise cumulative rewards* ("cumulative" = added up over time).
* **Professor's example: an autonomous car**
  * **Agent** = the car (the learner that acts).
  * **Environment** = *"everything other than the agent"*: roads, traffic lights, pedestrians, other cars.
  * **State** = the current situation, e.g. "traffic light is green".
  * **Actions** = the choices available: {stop, accelerate, maintain speed}.
  * **Reward / penalty** = computed from goals such as **safety** (crossed the signal safely → reward) and **efficiency** (crawling at 10 km/h on a green light with 10 cars behind → penalty). One action can be rewarded for safety and penalised for efficiency at the same time; the agent combines them into an aggregate score.
  * Initially, the probabilities of the three actions may be **uniform** (each 1/3 ≈ 0.33). With experience, rewards shift these probabilities. This learned mapping from state to action probabilities is the **policy**.
* Human analogy: the driving instructor's rules ("neutral, then first gear…") help at the start, but you really learn by **acting and observing the outcome**. Success goes into memory; a mistake (or an accident) makes you avoid that action in that situation.

```mermaid
flowchart LR
    AG(("Agent")) -->|"action a_t"| ENV["Environment"]
    ENV -->|"next state s_t+1 and reward r_t+1"| AG
```

#### Worked example: how rewards reshape a policy (illustrative)

Suppose that after many green lights the car's average reward for each action is: stop −1 (inefficient), maintain speed +1 (safe and efficient), accelerate −5 (sometimes unsafe). One simple way to turn average rewards into probabilities is the **softmax**: raise $`e \approx 2.718`$ to each reward, then divide each result by their sum (so the probabilities are positive and add up to 1).

```python
import numpy as np

actions = ["stop", "maintain speed", "accelerate"]
avg_reward = np.array([-1.0, 1.0, -5.0])     # illustrative averages after many green lights
prob = np.exp(avg_reward) / np.exp(avg_reward).sum()
for a, p in zip(actions, prob):
    print(f"{a:15s} {p:.3f}")
```

Output:

```
stop            0.119
maintain speed  0.879
accelerate      0.002
```

By hand: $`e^{-1} = 0.368`$, $`e^{1} = 2.718`$, $`e^{-5} = 0.0067`$; sum 3.093; so 0.368/3.093 = 0.119, 2.718/3.093 = 0.879, 0.0067/3.093 = 0.002. The policy started at 0.33 / 0.33 / 0.33 and now strongly prefers "maintain speed" on green. (Real RL algorithms such as Q-learning, Section 13.5, are more careful, but the idea is the same.)

* **Who designs the states, actions and rewards?** (asked in class) Humans set up the initial framework (which actions exist, which goals give reward). Asked whether humans stay involved, the professor noted that multi-agent ("agentic") AI systems can now run fully autonomously, *"but that is never, never recommended."*
* 🔴 The full formal version (Markov decision processes, discounted return, the Bellman equation, Q-learning) with worked numbers is in [Section 13.5](#135-reinforcement-learning--maximise-return-in-a-markov-decision-process).

### 9.4 Semi-Supervised Learning 🟢

**Everyday picture:** a teacher marks 3 of your 100 practice answers. You use those 3 to understand the marking style, then check the other 97 by comparing them with the marked ones.

* **Data:** a **few labelled** + **many unlabelled** examples. Slide 9: *learns from a small amount of labelled data with a large amount of unlabelled data.*
* **Lecture example:** you collect 1 lakh (100,000) tweets for sentiment analysis but can only afford to label 100 of them (0.1%). Semi-supervised learning uses **both** the 100 labelled and the 99,900 unlabelled tweets. (In class he first called this situation "self-supervised", then corrected himself to semi-supervised; the two are different, see 9.5.)
* **Intuition:** the unlabelled data reveal the *shape* of the data (where the clusters are); the few labels tell you *which* cluster is which. One technique, **label propagation**, spreads the known labels to nearby unlabelled points ([Note 07](07-Semi-Supervised-Learning.md); a worked example is in Section 13.3).

### 9.5 Self-Supervised Learning (SSL) 🟢

**Everyday picture:** a fill-in-the-blank exercise you make yourself from any book: cover a word, guess it, uncover it to check. The book provides both the question and the answer; no teacher needed.

* **Data:** no human labels, but we **create the supervision from the input itself**. Slide 9: *automatically generates labels from data itself to learn useful representations* (a **representation** = a useful vector description of the input, Section 8).
* **Professor's example (ChatGPT-style next-word prediction):** ChatGPT generates text one word at a time: first word, then the second, then the third. To learn that, take any sentence, e.g. *"finds hidden pattern or structure in unlabelled data"*, and cut it into (input → output) pairs:

| Input (context) | Output (label) |
|---|---|
| finds | hidden |
| finds hidden | pattern |
| finds hidden pattern | or |
| finds hidden pattern or | structure |
| … | … |

  The professor built the first three pairs aloud; the fourth row continues the same pattern. The full 8-word sentence gives $`8 - 1 = 7`$ pairs (every word except the first is once the "next word").
  Asked how we know these generated labels are correct: *"We are not generating the label. It is the label which we are using from the input itself… so it has to be correct."* The label is **part of the raw data**, so it is always right, and no human is needed.

* **Unsupervised vs self-supervised (asked in class):**
  * *Unsupervised:* take the data **as it is** and find groups. *"In data itself, I'm not doing any change."*
  * *Self-supervised:* **transform** the data to create input→output pairs, then train exactly like supervised learning. *"We create supervision from the data, and then we feed it as input-output."*
* **Examples:** large language models (GPT predicts the next word; BERT predicts a hidden word), and in images, **SimCLR** (two randomly cropped/recoloured copies of the same photo should get similar vectors: [Note 10](10-Contrastive-Learning.md)). The professor added that contrastive learning *"can also be sometimes self-supervised or semi-supervised"*: SimCLR-style contrastive learning is self-supervised; a variant that also uses labels ("supervised contrastive learning") exists. [Note 09](09-Neural-Networks-and-Self-Supervised-Learning.md) builds a self-supervised dataset from a sentence in detail.
* **Generative learning evolved from self-supervised learning** (part 2 opened with this).

### 9.6 Generative Learning 🟢

**Everyday picture:** after reading thousands of Kannada poems, you can write a new one in the same style.

* Slide 9: *learns to model and generate new data similar to the training data* (images, text). It learns what typical data look like (the **data distribution**: how likely each possible example is) so that it can **produce new samples**: text (GPT), images (Stable Diffusion, DALL·E), music, code.
* The professor described generative learning as *"also a kind of self-supervised learning"*: a next-word predictor (Section 9.5) can generate text by predicting a word, appending it, and repeating ([Note 12](12-Transformers-Explained.md)).

### 9.7 Meta, Multimodal, Continual Learning (and two more you will meet) 🟢

Slide 9's last bullet bundles three paradigms; the course plan adds transfer and active learning. One line each, so that the names are not a mystery later:

| Paradigm | One-liner | Example |
|---|---|---|
| **Meta-learning** | "learning to learn": get good at adapting to *new tasks* quickly from a few examples | MAML (course plan, week 12): after training on many small tasks, a model learns to recognise a new set of handwritten characters from 5 examples each |
| **Multimodal** | fuse several data types | visual question answering: image + question → answer; GPT-4o (text + image + audio) |
| **Continual** | keep learning over time without forgetting old knowledge | a spam filter that keeps adapting to new spam |
| **Transfer** | reuse a model trained on one task for another | fine-tune an ImageNet-trained ResNet to detect plant diseases ([Note 11](11-Transfer-Learning.md)) |
| **Active** | the model asks a human to label the *most useful* examples | label only the X-rays the model is least sure about ([Note 08](08-Active-Learning.md)) |

### 9.8 Combining paradigms: the ChatGPT story 🟡

Asked in class: *"Can self-supervised learning come under RL?"* → **No, they are different paradigms, but real systems combine them.** *"LLMs [are] initially trained with the self-supervised case. But then people also use reinforcement learning through human feedback, where ChatGPT asks you: you like this response? Thumbs up, thumbs down."*

```mermaid
flowchart LR
    A["1. Pre-training<br/>SELF-SUPERVISED<br/>next-word prediction on internet text"] --> B["2. Supervised fine-tuning<br/>SUPERVISED<br/>human-written ideal answers"] --> C["3. RLHF<br/>REINFORCEMENT LEARNING<br/>from human feedback 👍👎"]
```

**RLHF** = Reinforcement Learning from Human Feedback: human preferences become the reward. The thumbs-up / thumbs-down you click is a source of such feedback. Asked whether that feedback is "fine-tuning", the professor said yes, *"but more like a reinforcement"* one.

**Fine-tuning (defined in class):** take an already trained model that does one task and train it further so it does another (or a related) task. There are several ways: full fine-tuning (retrain everything), using the trained model only as a **feature extractor** (keep it fixed and train a small new part on top), adding feedback signals (the 👍👎), adding new data. The professor's example in the next class: a model trained for positive/negative can be fine-tuned, with new labelled examples, to also predict *neutral*. Details: [Note 02](02-ML-Pipeline-Hands-On.md) (training vs fine-tuning) and [Note 11](11-Transfer-Learning.md). Section 18.3 tells the real InstructGPT/ChatGPT story with numbers.

### 9.9 The lecture's summary of the paradigms

*"The ultimate job is to make the machine learn from the data. Without data you cannot imagine [ML]. The exception is reinforcement learning, where you can have some policy to start with without having the data."* The data you get differ every time (with supervision, without it, partly with it), so you pick the paradigm that fits; and in every paradigm the machine **first learns, then predicts** (the two phases of Section 7).

---

## 10. Paradigm Comparison & How to Choose (Slides 10–11) 🟢

### The comparison table (slide 10)

| Paradigm | Needs labels? | Learns from | Example task |
|---|---|---|---|
| Supervised | Yes | Labelled data | Predicting house prices |
| Unsupervised | No | Unlabelled | Customer segmentation |
| Semi-supervised | Partially | Mixed *(few labelled + many unlabelled)* | Text classification |
| Self-supervised | No (uses self) *(makes its own labels from the data)* | Structure | Contrastive image learning *(also LLM pre-training)* |
| Reinforcement | No labels | Rewards *(from an environment)* | Game playing, robotics |
| Generative | Yes/No | Patterns *(the data distribution)* | Text/image generation |

*(Italic parts are our explanations; everything else is the slide's wording.)*

### Why so many paradigms? (slide 11)

* Different problems need different learning approaches.
* Some need labels, some don't.
* Some learn in stages (pre-train, then fine-tune), others adapt continuously (continual learning).
* A shift from *data-centric* ML (just add more data) to *context-aware* ML (match the method to the situation).
* The professor's addition: *"It is not always about the accuracy. It's about the cost, the manpower, latency, memory… every paradigm has its own pros and cons."*

### 🎯 How to choose (professor): **the problem statement decides, not the data alone**

A student asked: with lots of unlabelled images, how do I know whether to use self-supervised or semi-supervised learning? *"It depends on the problem statement. Data is not always sufficient to identify the paradigm."*

| Problem | Suitable paradigm |
|---|---|
| Cat vs dog classification | Supervised (label 100–200 images; the machine learns the pattern) |
| Find and segment unknown objects in an image | Unsupervised (supervision may not work) |
| Generate new images | Self-supervised / generative (supervision will not work) |
| Robot learning to walk *(added example)* | Reinforcement |
| Medical images: 50 labelled, 50,000 unlabelled *(added example)* | Semi-supervised (or self-supervised pre-training + fine-tuning) |

The first three rows are the professor's answers in class; the last two are added for practice.

Section 17 practises this on 12 real scenarios.

---

## 11. The ML Workflow and Our First Case Study (Slides 12–14) 🟢

### The pipeline (slide 12)

A **pipeline** (workflow) is the sequence of stages every ML project goes through, *"the pipeline which we are going to follow for the entire course."*

```mermaid
flowchart TD
    A["1. Data collection<br/>scraping, crawling, APIs, Kaggle"] --> B["2. Cleaning and pre-processing<br/>remove noise, convert to numbers / vectors"]
    B --> C["3. Model<br/>understand the maths, then train"]
    C --> D["4. Evaluation<br/>test on unseen data"]
    D --> E["5. Deployment<br/>serve in production and monitor"]
    E -.->|"drift detected (Section 12)"| A
```

(The slide shows the five boxes; the dotted feedback arrow is added here because of the drift discussion in Section 12.)

| Stage | What it means | In this course? |
|---|---|---|
| Data collection | writing scrapers or crawlers, calling APIs, downloading datasets | ❌ mostly use public datasets |
| Cleaning / pre-processing / vectorisation | fixing messy data and converting it to numbers | ✅ *"we'll invest good time"* |
| Model (maths + code) | understanding the algorithm mathematically, then coding and training it | ✅ the core focus |
| Evaluation | measuring performance on unseen data | ✅ |
| Deployment | running the model as a live service | ❌ covered in later semesters |

*"Mostly these are the 3 blocks: cleaning, model, evaluation."*

### Pre-processing depends on the problem (Q&A)

* There is no universal recipe. *"What is the problem you are solving? It all depends on that."* Example: emojis. **Remove** them for topic classification; **keep** them for sentiment analysis.
* Modern LLM products do a lot of automatic pre-processing before your text reaches the model: **tokenisation** (cutting text into pieces and replacing each by an ID number), wrapping your query in a fixed **system-prompt template**, **safety filtering** (detecting jailbreak attempts, i.e. prompts designed to trick the model into breaking its rules), and converting token IDs back into words at the output. Autocomplete suggestions use the same machinery.

### Our first case study (slide 13)

**Problem statement:** *given product reviews along with votes and rating, predict whether the sentiment of the review is positive (1) or negative (0).*

| Review Text | Votes | Rating | Sentiment |
|---|---|---|---|
| Worst product ever, broke in a day. | 3 | 1.0 | 0 |
| Absolutely love it! Works perfectly as expected. | 15 | 5.0 | 1 |
| Decent quality, but overpriced. | 5 | 3.0 | 0 |
| Amazing value for money, very satisfied. | 20 | 5.0 | 1 |
| Late delivery and poor support. | 4 | 2.0 | 0 |

* **Inputs (features):** Review Text (unstructured, so it must be converted to numbers), Votes (an integer), Rating (a decimal number). *"Whatever is given"* is an input; whether to use all three is our choice.
* **Output (label):** Sentiment, **0 = negative, 1 = positive** (the opposite code from slide 6).
* **The output is categorical** (a category, not a quantity) → this is a **classification** problem, specifically **binary** classification (two classes).
* Which paradigm? Every row has its label → **supervised** learning (Section 9.1).
* The same five reviews come back in the regression lecture ([Note 03](03-Supervised-Learning-Regression.md)), where **Votes** becomes the output to predict: same data, different problem statement, different task (regression instead of classification). Section 6 above shows the model that lecture learns.

The slide's **Demo-Classification** button links to the professor's Colab notebook ([Google Colab link from the deck](https://colab.research.google.com/drive/15KHj6RVI4O_5LmLipq5fGQdak7nnjVbK#scrollTo=CZdQBVHaL41v); it may need IIIT Dharwad access). The demo was run in the next class: the full walkthrough of this pipeline is **[Note 02](02-ML-Pipeline-Hands-On.md)**.

### Let's discuss (slide 14)

The deck closes with two reflection questions. Suggested answers you can adapt:

* **"Where do you see ML fitting into your domain?"** Pick a task with many inputs and no clean rule. Hospital IT: predicting which patients will need a blood transfusion (supervised, labels from past records). Banking: fraud scoring (supervised + anomaly detection). Teaching: grouping students by learning pattern (unsupervised).
* **"What excites or worries you about this course?"** Excitement: one problem can be attacked in many ways. Worry: labels are costly, models degrade over time (Section 12), and much of the maths is new (Sections 13–16 are the gentle introduction).

Slide 15 is the "Thank You!" slide.

---

## 12. Data Drift & Why Models Degrade 🟡

*(Asked in class in part 1, just before slide 7. Kept here, after the pipeline, because it is about what happens after deployment.)*

A classmate working in a hospital IT team, with ML models in production for blood-transfusion requirement, acute kidney disease and cardiac-arrest prediction, asked: *"The predictions get deteriorating over time. How is data drift and degradation of models generally handled?"*

### Everyday picture

A cricket coach who learned the game in the 1990s gives advice tuned to Test matches. T20 arrives, the game changes, and the advice slowly gets worse, even though the coach did not change. The **world** changed.

**Professor's explanation:** the **nature of data changes over time**. Your writing style in 10th grade ≠ at graduation ≠ in the internet era ≠ now, when many people write with AI assistance. A sentiment model trained 5 years ago now sees very different text, *"same domain, same place, [but] completely different."* This change is called **data drift**.

**Solution:** *"You just can't say that I have developed a model today and it will run forever."* Monitor the deployed model; when it degrades, **retrain** it on recent data, or train it from scratch again, or use **continual learning** (a paradigm in this course). There is **no fixed expiry** (6 months? 1 year?): you find out by monitoring. That is partly why we see model versions (GPT-4, GPT-5…). Even the big LLM makers, who have *"exhausted the data of the whole internet"*, keep retraining in new ways.

### 🔴 Beyond the slides: three kinds of drift

Notation (only for this table): $`X`$ = the inputs, $`Y`$ = the label. $`P(X)`$ = how often each kind of input appears. $`P(Y \mid X)`$ (read "probability of Y given X") = the true input→label relationship. $`P(Y)`$ = how common each label is.

| Type | What changes | Example |
|---|---|---|
| **Data / covariate drift** | the inputs $`P(X)`$ | a new phone camera makes photos look different; COVID-era patients are a different mix |
| **Concept drift** | the relationship $`P(Y \mid X)`$ | "sick" used to mean ill; now it also means "awesome" |
| **Label (prior) drift** | how common each output is, $`P(Y)`$ | the fraud rate jumps during festival sales |

**How industry handles it:** monitor input statistics and live accuracy (once true labels arrive, often with a delay); set alerts on a distribution distance (e.g. PSI or the KS test); scheduled retraining; training on a sliding window of recent data; continual learning. Formal definitions, the PSI and KS formulas with worked numbers, and a real hospital example are in [Section 16](#16-drift-formal-definitions-and-detection-statistics-) and [Section 18.2](#182-a-medical-model-degraded-by-drift-the-epic-sepsis-model).

---

## 13. Each Paradigm as an Optimisation Problem 🟡→🔴

> **Deep dive.** Everything from here to Section 19 goes beyond the Week-1 slides. Read Sections 1–12 first. Each paradigm gets its own lecture later; this section shows, side by side, *what each one is actually trying to do*, which is the cleanest way to answer *"how is paradigm A different from paradigm B?"* in an exam.

### Everyday picture

Every learner is trying to make some **score** as good as possible, like a student trying to minimise mistakes on practice papers or a shopkeeper trying to maximise profit. Training = adjusting the model's numbers (**parameters**) step by step to improve that score. The score is called the **objective** (or **loss**, when lower is better). What changes from paradigm to paradigm is **where the score's information comes from**: human labels, the shape of the data, the data itself, or rewards from an environment.

| Paradigm | Signal comes from | Objective (what is optimised) |
|---|---|---|
| Supervised | human labels $`y_i`$ | minimise the average loss $`\frac{1}{n}\sum_i \ell(f(x_i), y_i)`$ (ERM, 13.1) |
| Unsupervised | geometry / density of $`x`$ | minimise within-cluster distance, or maximise likelihood $`\sum_i \log p_\theta(x_i)`$ (13.2) |
| Semi-supervised | few labels + shape of the unlabelled data | supervised loss on the labelled points + a smoothness penalty over all points (13.3) |
| Self-supervised | labels manufactured from $`x`$ itself | supervised loss on a pretext task (next word, hidden word, contrastive) (13.4) |
| Reinforcement | a scalar reward from the environment | maximise the expected discounted return $`\mathbb{E}_\pi[G_0]`$ (13.5) |

### 13.0 Notation you need for Sections 13–16

| Symbol | Read as | Meaning, with a tiny example |
|---|---|---|
| $`\sum_{i=1}^{n} a_i`$ | "sum of $`a_i`$ for $`i`$ from 1 to $`n`$" | $`a_1 + a_2 + \dots + a_n`$; e.g. $`\sum_{i=1}^{3} i = 6`$ |
| $`\frac{1}{n}\sum_i a_i`$ | "average of the $`a_i`$" | (2 + 4 + 6)/3 = 4 |
| $`x_i, y_i`$ | "x-i, y-i" | input and label of the $`i`$-th example |
| $`f(x)`$ or $`h(x)`$ | "f of x" | the model's prediction for input $`x`$ |
| $`\ell(\hat{y}, y)`$ | "loss of y-hat and y" | how bad prediction $`\hat{y}`$ is when the truth is $`y`$; e.g. squared error $`(\hat{y}-y)^2`$: (3 − 4)² = 1 |
| $`\arg\min_{h} F(h)`$ | "the h that minimises F" | not the smallest value, but **which** $`h`$ gives it; $`\arg\min_x (x-2)^2 = 2`$ |
| $`P(A)`$, $`P(A \mid B)`$ | "probability of A", "probability of A given B" | $`P(\text{rain} \mid \text{clouds})`$ = chance of rain on a cloudy day |
| $`\mathbb{E}[X]`$ | "expected value of X" | the long-run average; a fair die has $`\mathbb{E} = 3.5`$ |
| $`e^{x}`$, $`\ln x`$ | "e to the x", "natural log of x" | $`e \approx 2.718`$; $`\ln`$ undoes $`e^{x}`$: $`\ln e^{2} = 2`$, $`\ln 1 = 0`$ |
| $`\lvert \mathcal{H}\rvert`$ | "size of H" | number of hypotheses (candidate models) in the set $`\mathcal{H}`$ |
| $`x \in S`$ | "x in S" | $`x`$ is a member of set $`S`$ |
| $`\gamma, \alpha, \tau, \varepsilon, \delta, \lambda`$ | gamma, alpha, tau, epsilon, delta, lambda | Greek letters used as constants; each is defined where it appears |

### 13.1 Supervised learning = Empirical Risk Minimisation (ERM)

**Everyday picture.** You prepare for an exam by practising on **past papers**. Your score on the past papers is the *empirical risk* (measured on the examples you have). Your score on the *real* exam is the *true risk*. You can only practise on past papers and hope the real exam is similar. ERM is exactly that: do as well as possible on the examples you have.

**Set-up and assumptions.**

1. Pairs $`(x, y)`$ are drawn **independently** from one fixed but unknown distribution $`P(X, Y)`$ (the **i.i.d. assumption**: "independent and identically distributed", i.e. past papers and the real exam come from the same examiner, and one question does not affect another). Drift (Sections 12 and 16) is exactly the violation of "fixed".
2. We choose a **hypothesis class** $`\mathcal{H}`$: the set of candidate models we allow (all straight lines, all thresholds, all neural networks of a given shape …).
3. A **loss function** $`\ell(\hat{y}, y) \ge 0`$ measures how bad a prediction is: squared error $`(\hat{y}-y)^2`$ for regression, or **0-1 loss** $`\mathbf{1}[\hat{y} \ne y]`$ for classification (1 if wrong, 0 if right), or cross-entropy ([Note 04](04-Supervised-Learning-Classification.md)).

The quantity we really care about is the **true risk**, the expected loss on future data:

```math
R(h) = \mathbb{E}_{(x,y)\sim P}\big[\ell(h(x), y)\big]
```

We cannot compute it because $`P`$ is unknown. We only have $`n`$ examples, so we minimise the **empirical risk** (the average loss on those examples) instead:

```math
\hat{R}_n(h) = \frac{1}{n}\sum_{i=1}^{n} \ell(h(x_i), y_i), \qquad \hat{h} = \arg\min_{h \in \mathcal{H}} \hat{R}_n(h)
```

The hat on $`\hat{R}_n`$ means "estimated from data"; $`\hat{h}`$ is the chosen model.

**Why this is reasonable: an analogy first.** Toss a coin 10 times and you might see 70% heads; toss it 10,000 times and you will see very close to 50%. Averages over many samples settle near the true value (the **law of large numbers**). So for any *fixed* $`h`$, $`\hat{R}_n(h)`$ approaches $`R(h)`$ as $`n`$ grows.

**The catch.** $`\hat{h}`$ is *chosen using the same data*. If you try many hypotheses, one of them may look good on your sample purely by luck (buy enough lottery tickets and one wins). So we need the convergence to hold for **all** $`h \in \mathcal{H}`$ at once. For a finite class with a loss between 0 and 1, **Hoeffding's inequality** (a precise version of "averages settle near the truth") plus a **union bound** ("the chance that at least one of several bad events happens is at most the sum of their chances") gives: with probability at least $`1-\delta`$ (e.g. 95% if $`\delta = 0.05`$), for every $`h \in \mathcal{H}`$,

```math
R(h) \le \hat{R}_n(h) + \sqrt{\frac{\ln\lvert\mathcal{H}\rvert + \ln(1/\delta)}{2n}}
```

*Proof sketch.* Hoeffding: for one fixed $`h`$, $`P\big(R(h) - \hat{R}_n(h) > \epsilon\big) \le e^{-2n\epsilon^2}`$. Union bound over $`\lvert\mathcal{H}\rvert`$ hypotheses: the probability that **any** of them deviates by more than $`\epsilon`$ is at most $`\lvert\mathcal{H}\rvert e^{-2n\epsilon^2}`$. Set this equal to $`\delta`$ and solve for $`\epsilon`$: $`\epsilon = \sqrt{(\ln\lvert\mathcal{H}\rvert + \ln(1/\delta))/(2n)}`$. ∎

Three lessons hidden in that one formula:

* More data ($`n \uparrow`$) shrinks the gap between training and test error like $`1/\sqrt{n}`$ (4× the data halves the gap).
* A richer hypothesis class ($`\lvert\mathcal{H}\rvert \uparrow`$) widens the gap: **overfitting** (fitting the training data's quirks instead of the pattern) is the price of flexibility, but it grows only logarithmically.
* Zero training error says nothing by itself; the bound is what turns training error into a promise about test error. This is the formal version of the professor's "test on data the model has not seen" (Section 7).

#### Worked Example 13.1: ERM learns the "first division" threshold from the slide table

**Data (slide 4, Section 3):** totals $`67, 81, 53, 42, 69`$ with divisions $`1, 1, 2, 3, 1`$. Learn the rule "first division if and only if total ≥ t" with 0-1 loss. Here $`\mathcal{H}`$ = all such threshold rules, one per value of $`t`$.

**Step 1: write the empirical risk for each candidate t.** Three rows (67, 81, 69) are first division; two (53, 42) are not.

| Threshold t | Predicted "first" for | Mistakes | $`\hat{R}_5(t)`$ |
|---|---|---|---|
| 45 | 67, 81, 53, 69 | 53 wrongly "first" | 1/5 = 0.2 |
| 53 | 67, 81, 53, 69 | 53 wrongly "first" | 0.2 |
| 55 | 67, 81, 69 | none | 0.0 |
| 60 | 67, 81, 69 | none | 0.0 |
| 67 | 67, 81, 69 | none | 0.0 |
| 68 | 81, 69 | 67 missed | 0.2 |
| 70 | 81 | 67 and 69 missed | 0.4 |

**Step 2: find the minimisers.** Every $`t`$ with $`53 < t \le 67`$ has zero empirical risk. ERM alone **cannot** choose among them.

**Step 3: break the tie with an inductive bias** (a built-in preference, Section 14). A *maximum-margin* rule (the idea behind SVMs) puts the threshold half-way between the closest opposite-class points: $`t = (53 + 67)/2 = 60`$. That happens to equal the true rule. Doing the same for "second vs third" gives $`(42 + 53)/2 = 47.5`$, whereas the true rule is 45. (These are exactly the cuts the decision tree found in Section 3.)

**Step 4: how much should we trust a 5-row result?** Take $`\lvert\mathcal{H}\rvert = 100`$ candidate integer thresholds and $`\delta = 0.05`$. Then $`\ln 100 = 4.605`$ and $`\ln(1/0.05) = \ln 20 = 2.996`$, so the bound's gap is

```math
\sqrt{\frac{4.605 + 2.996}{2 \times 5}} = \sqrt{0.760} = 0.872 \quad (n = 5), \qquad \sqrt{\frac{7.601}{2000}} = 0.0617 \quad (n = 1000)
```

**Sanity check:** with 5 rows the guarantee is almost useless (the bound only promises a true error below 0 + 0.872 = 87%). That matches what we saw: five rows cannot pin the boundaries down (the learned 47.5 is not the true 45), and the test accuracy in Section 7 was only 60%. With 1,000 rows the guarantee tightens to about 6 percentage points. The numbers are reproduced in the notebook, Part B.

### 13.2 Unsupervised learning = fit the geometry or the density

**Everyday picture.** Placing $`K`$ bus stops in a town so that the total walking distance from every house to its nearest stop is as small as possible. The houses are the data points; the stops are cluster centres.

There is no $`y`$, so the objective must be defined on $`x`$ alone. Two common families:

**(a) Clustering objective (k-means, [Note 05](05-Unsupervised-Learning-Clustering.md)).** Choose $`K`$ centres $`\mu_1, \dots, \mu_K`$ ($`\mu`$ = "mu", a centre point) and an assignment $`c(i)`$ of each point $`i`$ to one centre, to minimise the **within-cluster sum of squares (SSE)**:

```math
J(c, \mu) = \sum_{i=1}^{n} \big\lVert x_i - \mu_{c(i)} \big\rVert^2
```

$`\lVert x_i - \mu\rVert^2`$ is the squared distance between point $`x_i`$ and centre $`\mu`$. Two facts make the k-means algorithm work, each with a one-line reason:

* For fixed centres, $`J`$ is minimised by assigning every point to its **nearest** centre (each term is minimised separately).
* For fixed assignments, $`J`$ is minimised by setting each centre to the **mean** (average) of its points. Calculus: $`\frac{\partial}{\partial \mu_k}\sum_{i: c(i)=k}\lVert x_i - \mu_k\rVert^2 = -2\sum_{i: c(i)=k}(x_i - \mu_k) = 0 \Rightarrow \mu_k = \bar{x}_k`$ (the slope is zero exactly at the average).

Alternating the two steps can never increase $`J`$, and there are finitely many assignments, so the algorithm stops (at a local, not necessarily the best possible, minimum).

**(b) Density objective (Gaussian mixtures, generative models).** Choose the parameters $`\theta`$ ("theta") of a probability model $`p_\theta`$ to maximise the **log-likelihood** $`\sum_i \log p_\theta(x_i)`$, i.e. make the observed data as probable as possible under the model. Generative learning (Section 9.6) is this idea scaled up: a model that assigns high probability to real data can also *sample* new data.

#### Worked Example 13.2: which clustering does k-means prefer?

Points on a line: $`1, 2, 3, 10, 11, 12`$, $`K = 2`$.

* Clustering A = $`\{1,2,3\}, \{10,11,12\}`$. Means 2 and 11. SSE $`= (1+0+1) + (1+0+1) = 4`$.
* Clustering B = $`\{1,2,3,10\}, \{11,12\}`$. Means 4 and 11.5. SSE $`= (9+4+1+36) + (0.25+0.25) = 50.5`$.

(For example, in B the point 10 is $`10 - 4 = 6`$ from its mean, contributing $`6^2 = 36`$.) K-means prefers A (4 < 50.5). **Sanity check:** A is the split a human would draw; B puts 10 with points 6 units away. Computed in the notebook, Part F.

> ⚠️ **Inductive-bias warning.** SSE rewards round, similar-sized clusters. On the two-moons data in the notebook (Part A, Section 19), k-means scores an adjusted Rand index of only 0.234 because the true clusters are curved. The objective, not the algorithm's effort, is what fails.

### 13.3 Semi-supervised learning = supervised loss + "use the shape of the data"

**Everyday picture.** A rumour spreads through a friendship network: if most of your close friends believe something, you probably do too. Known labels are the few people who started the rumour; everyone else takes on the opinion of their neighbours.

Unlabelled points carry no $`y`$, so they can help only if we **assume** a link between the shape of the inputs $`P(X)`$ and the labels. The three standard assumptions:

| Assumption | Statement | When it fails |
|---|---|---|
| **Smoothness** | points close together (in a dense region) have the same label | labels change sharply inside a dense region |
| **Cluster** | points in the same cluster share a label; the decision boundary passes through **low-density** (empty) regions | classes overlap heavily (one blob, two labels) |
| **Manifold** | high-dimensional data lie near a low-dimensional surface; distances along it are what matter | data truly fill the whole space |

A typical **graph-based objective** (label propagation, [Note 07](07-Semi-Supervised-Learning.md)): build a similarity graph, a network that connects nearby points, with weights $`w_{ij}`$ (large when $`x_i`$ and $`x_j`$ are close). Then find a soft label $`f_i`$ (a number between 0 and 1) for every point:

```math
\min_{f} \; \sum_{i \in L} (f_i - y_i)^2 \;+\; \lambda \sum_{i,j} w_{ij}\,(f_i - f_j)^2
```

The first term fits the few labelled points (the set $`L`$); the second, summed over **all** pairs of points, penalises neighbours that disagree, which is the smoothness assumption written as maths. $`\lambda`$ ("lambda") sets the balance between the two. In the limit where labelled points are clamped ($`f_i = y_i`$ exactly), set the derivative with respect to an unlabelled $`f_u`$ to zero (the weights are symmetric, $`w_{ij} = w_{ji}`$, so $`f_u`$ appears in both the $`(u, j)`$ and the $`(j, u)`$ terms, which is where the 4 comes from):

```math
\frac{\partial}{\partial f_u} \sum_{i,j} w_{ij}(f_i - f_j)^2 = 4\sum_{j} w_{uj}(f_u - f_j) = 0 \;\;\Rightarrow\;\; f_u = \frac{\sum_j w_{uj} f_j}{\sum_j w_{uj}}
```

So every unlabelled point's value is the **weighted average of its neighbours** (a *harmonic function*). Label propagation is the iterative algorithm that reaches this state.

#### Worked Example 13.3: label propagation on a 5-node chain

Nodes 1–2–3–4–5 in a line, all edge weights 1. Node 1 is labelled positive ($`f_1 = 1`$), node 5 negative ($`f_5 = 0`$). Nodes 2, 3, 4 are unlabelled.

**Step 1: harmonic condition** (each unlabelled node = average of its two neighbours): $`f_2 = (f_1 + f_3)/2`$, $`f_3 = (f_2 + f_4)/2`$, $`f_4 = (f_3 + f_5)/2`$.

**Step 2: rewrite as a linear system** (multiply by 2, move unknowns left, put $`f_1 = 1`$, $`f_5 = 0`$):

```math
\begin{bmatrix} 2 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 2 \end{bmatrix} \begin{bmatrix} f_2 \\ f_3 \\ f_4 \end{bmatrix} = \begin{bmatrix} 1 \\ 0 \\ 0 \end{bmatrix}
```

**Step 3: solve.** The first equation gives $`f_3 = 2f_2 - 1`$; the third gives $`f_3 = 2f_4`$; the second is $`-f_2 + 2f_3 - f_4 = 0`$. Substitute $`f_4 = f_3/2`$ and $`f_2 = (f_3+1)/2`$: $`-(f_3+1)/2 + 2f_3 - f_3/2 = 0 \Rightarrow f_3 = 0.5`$, so $`f_2 = 0.75`$, $`f_4 = 0.25`$.

**Step 4: threshold at 0.5.** Node 2 → positive, node 4 → negative, node 3 is exactly on the boundary.

**Sanity check:** the values fall in a straight line from 1 to 0 along the chain, as "average of neighbours" must on a line; node 3, equidistant from both labels, gets 0.5. (`np.linalg.solve` in Part F prints `[0.75 0.5 0.25]`.)

### 13.4 Self-supervised learning = supervised learning on a pretext task

**Everyday picture.** The fill-in-the-blank game of Section 9.5. The game itself (the **pretext task**) is not what we care about; we care that, by playing it millions of times, the model learns how language works, and that skill is later reused for real tasks (fine-tuning, Section 9.8).

A **pretext task** manufactures $`(x, y)`$ pairs from unlabelled data; the model is trained on it with an ordinary supervised loss. The three pretext tasks you must know:

| Pretext task | Input → target | Loss | Used by |
|---|---|---|---|
| Next-token prediction (causal language modelling) | tokens $`w_1 \dots w_{t-1}`$ → $`w_t`$ | $`-\sum_t \log p_\theta(w_t \mid w_{<t})`$ | GPT family |
| Masked-token prediction (MLM) | sentence with ~15% of tokens hidden → the hidden tokens | $`-\sum_{t \in M} \log p_\theta(w_t \mid \tilde{w})`$ | BERT |
| Contrastive (instance discrimination) | two augmented views of the same image → "these match" | InfoNCE (below) | SimCLR, CLIP-style models |

Reading the losses: $`w_t`$ is the $`t`$-th word (token); $`w_{<t}`$ is all words before it; $`p_\theta(w_t \mid w_{<t})`$ is the probability the model gives to the correct next word; $`M`$ is the set of masked positions and $`\tilde{w}`$ the sentence with those positions hidden. $`-\log(\text{probability of the right answer})`$ is the **cross-entropy** loss: 0 if the model was certain and right, large if it gave the right answer a small probability. The next-token loss is exactly what the professor's table in Section 9.5 trains on: a sentence of $`T`$ tokens yields $`T-1`$ (context, next word) pairs, all with correct labels. ([Note 12](12-Transformers-Explained.md) derives it.)

**Contrastive loss (InfoNCE).** *Everyday picture:* a police line-up. You are shown your twin's photo (the **positive**) among strangers (the **negatives**) and must pick your twin. The loss is small when you pick correctly and confidently.

Embed an anchor $`z`$, its positive $`z^{+}`$ (another view of the same item) and negatives $`z^{-}_1, \dots, z^{-}_{K}`$. With cosine similarity $`s(\cdot,\cdot)`$ (Section 8) and a **temperature** $`\tau > 0`$ (a constant that controls how sharp the comparison is):

```math
\mathcal{L} = -\log \frac{\exp\big(s(z, z^{+})/\tau\big)}{\exp\big(s(z, z^{+})/\tau\big) + \sum_{k=1}^{K} \exp\big(s(z, z^{-}_k)/\tau\big)}
```

($`\exp(a)`$ is another way to write $`e^{a}`$.) The fraction is a **softmax** (Section 9.3's worked example): it turns similarities into probabilities. So the loss is simply **cross-entropy for a (K+1)-way choice** "which candidate is my positive?". Two properties follow directly:

* If all similarities are equal, the positive gets probability $`1/(K+1)`$ and the loss is $`\ln(K+1)`$: chance level.
* The loss decreases when the positive is pulled closer ($`s(z,z^{+}) \uparrow`$) or the negatives are pushed away. Smaller $`\tau`$ sharpens the softmax, so the hardest negatives dominate learning.

#### Worked Example 13.4: InfoNCE by hand

Similarities: positive 0.9, negatives 0.1 and 0.3, temperature $`\tau = 0.5`$.

**Step 1: divide by τ.** $`1.8, 0.2, 0.6`$.

**Step 2: exponentiate.** $`e^{1.8} = 6.0496`$, $`e^{0.2} = 1.2214`$, $`e^{0.6} = 1.8221`$. Sum = 9.0931.

**Step 3: probability of the positive.** $`6.0496 / 9.0931 = 0.6653`$.

**Step 4: loss.** $`-\ln 0.6653 = 0.4075`$.

**Sanity check:** chance level for 3 candidates is $`\ln 3 = 1.0986`$; our loss is well below it because the positive is the most similar. With $`\tau = 0.1`$ the same similarities give loss 0.0028 (the softmax becomes almost all-or-nothing). Both values are in the notebook, Part F; [Note 10](10-Contrastive-Learning.md) does the full SimCLR version.

### 13.5 Reinforcement learning = maximise return in a Markov Decision Process

**Everyday picture.** A board game (snakes and ladders with choices). Where you stand is the **state**; the moves you may make are **actions**; the dice add chance (**transitions**); points you collect are **rewards**; a strategy that tells you what to do on each square is a **policy**. You want the strategy that collects the most points over the whole game.

The car example (Section 9.3) is formalised as a **Markov Decision Process (MDP)**, a 5-tuple (a list of five ingredients) $`(\mathcal{S}, \mathcal{A}, P, R, \gamma)`$:

| Symbol | Meaning | Car example |
|---|---|---|
| $`\mathcal{S}`$ | set of states | light is green / red, speed, distance to the car ahead |
| $`\mathcal{A}`$ | set of actions | stop, accelerate, maintain speed |
| $`P(s' \mid s, a)`$ | transition probability: the chance of landing in state $`s'`$ after taking action $`a`$ in state $`s`$ | how the world changes after the action |
| $`R(s, a)`$ or $`r_{t+1}`$ | reward | + for crossing safely, − for crawling with 10 cars behind |
| $`\gamma \in [0, 1)`$ | discount factor ("gamma"): how much future rewards matter compared with immediate ones | |

**Markov property (the key assumption):** $`P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots) = P(s_{t+1} \mid s_t, a_t)`$. In words: the current state contains everything relevant about the past, like a chess position (how you got there does not matter for what happens next). If it does not (e.g. the state omits the car's speed), the problem is *partially observable* and harder.

**Return.** *Everyday picture:* ₹100 today is worth more to you than ₹100 in ten years. Discounting does the same to rewards: a reward $`k`$ steps in the future is multiplied by $`\gamma^k`$. The **return** from time $`t`$ is the discounted sum of all future rewards:

```math
G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k=0}^{\infty} \gamma^{k} r_{t+k+1}
```

Two facts used everywhere:

1. **Recursion:** $`G_t = r_{t+1} + \gamma\,G_{t+1}`$. *Proof:* factor $`\gamma`$ out of every term after the first: $`G_t = r_{t+1} + \gamma\,(r_{t+2} + \gamma r_{t+3} + \dots) = r_{t+1} + \gamma G_{t+1}`$. ∎
2. **Boundedness:** if every reward satisfies $`\lvert r\rvert \le R_{\max}`$ and $`\gamma < 1`$, then $`\lvert G_t\rvert \le R_{\max}\sum_k \gamma^k = R_{\max}/(1-\gamma)`$ (a geometric series: $`1 + \gamma + \gamma^2 + \dots = 1/(1-\gamma)`$). This is *why* we discount in tasks that never end: without it the sum could be infinite. The quantity $`1/(1-\gamma)`$ is the **effective horizon**, roughly how many steps ahead the agent "looks": 10 steps for $`\gamma = 0.9`$, 100 for $`\gamma = 0.99`$.

**Policy and value functions.**

* **Policy** $`\pi(a \mid s)`$ ("pi"): the probability of taking action $`a`$ in state $`s`$ (the professor's "0.33 each initially, then updated by rewards").
* **State-value** $`V^{\pi}(s) = \mathbb{E}_\pi[G_t \mid s_t = s]`$: how good it is to be in $`s`$ if you follow $`\pi`$ (the average return from there).
* **Action-value** $`Q^{\pi}(s, a) = \mathbb{E}_\pi[G_t \mid s_t = s, a_t = a]`$: how good it is to take $`a`$ in $`s`$ and follow $`\pi`$ afterwards.

**Bellman expectation equation.** *In words first:* the value of where you are = the reward you get now + the discounted value of where you land, averaged over what you might do and where you might land. Formally, start from the definition and use the recursion:

```math
\begin{aligned}
V^{\pi}(s) &= \mathbb{E}_\pi\big[r_{t+1} + \gamma G_{t+1} \mid s_t = s\big] \\
&= \sum_{a} \pi(a \mid s) \sum_{s'} P(s' \mid s, a)\Big[R(s,a,s') + \gamma\,\mathbb{E}_\pi[G_{t+1} \mid s_{t+1} = s']\Big] \\
&= \sum_{a} \pi(a \mid s) \sum_{s'} P(s' \mid s, a)\Big[R(s,a,s') + \gamma\,V^{\pi}(s')\Big]
\end{aligned}
```

The second line averages over the action $`a`$ and the next state $`s'`$ (the law of total expectation); the third uses the Markov property, so the future after $`s'`$ does not depend on how we reached $`s'`$.

For a finite MDP, stack the values of all states into a vector $`V^{\pi}`$. With $`R^{\pi}`$ the vector of expected one-step rewards and $`P^{\pi}`$ the state-to-state transition matrix under $`\pi`$ (row $`s`$ = probabilities of moving from $`s`$ to each state):

```math
V^{\pi} = R^{\pi} + \gamma P^{\pi} V^{\pi} \quad\Longrightarrow\quad V^{\pi} = (I - \gamma P^{\pi})^{-1} R^{\pi}
```

($`I`$ is the identity matrix, the matrix version of the number 1.) $`I - \gamma P^{\pi}`$ is always invertible for $`\gamma < 1`$: $`P^{\pi}`$ is a stochastic matrix (non-negative rows that sum to 1), so all its eigenvalues have $`\lvert\lambda\rvert \le 1`$, so every eigenvalue of $`\gamma P^{\pi}`$ has size at most $`\gamma < 1`$, and 1 cannot be one of them.

**Bellman optimality equation.** The best achievable value $`V^{*}`$ replaces "average over the policy's actions" by "take the best action":

```math
V^{*}(s) = \max_{a} \sum_{s'} P(s' \mid s, a)\big[R(s,a,s') + \gamma V^{*}(s')\big], \qquad Q^{*}(s,a) = \sum_{s'} P(s' \mid s, a)\big[R(s,a,s') + \gamma \max_{a'} Q^{*}(s', a')\big]
```

The optimal policy simply picks, in each state, the action with the largest $`Q^{*}`$ ("greedy"). *Why repeating the update converges:* the Bellman update $`T`$ is a $`\gamma`$-**contraction**: applying it to two different guesses $`V`$ and $`U`$ brings them at least a factor $`\gamma`$ closer, $`\lVert TV - TU\rVert_\infty \le \gamma \lVert V - U\rVert_\infty`$ (here $`\lVert\cdot\rVert_\infty`$ = the largest absolute entry). The reason: $`\lvert\max_a f(a) - \max_a g(a)\rvert \le \max_a \lvert f(a) - g(a)\rvert`$ and the transition probabilities sum to 1. By the Banach fixed-point theorem, **value iteration** $`V_{k+1} = T V_k`$ converges to the unique answer $`V^{*}`$ from any starting guess, with the error shrinking by a factor $`\gamma`$ per sweep.

**Q-learning (the RL algorithm in the course plan)** estimates $`Q^{*}`$ *without knowing* $`P`$ or $`R`$, from experienced transitions $`(s, a, r, s')`$. *Everyday picture:* updating your rating of a restaurant a little after each visit, towards how good the latest visit was.

```math
Q(s,a) \leftarrow Q(s,a) + \alpha\Big[\underbrace{r + \gamma \max_{a'} Q(s', a')}_{\text{TD target}} - Q(s,a)\Big]
```

$`\alpha`$ ("alpha", the learning rate) is how far to move each time; the **TD target** ("temporal-difference target") is a one-sample estimate of the right-hand side of the optimality equation.

#### Worked Example 13.5: a discounted return

An agent receives rewards $`-1, -1, -1, +10`$ (three costly moves, then the goal), $`\gamma = 0.9`$.

**Forward:** $`G_0 = -1 + 0.9(-1) + 0.81(-1) + 0.729(10) = -1 - 0.9 - 0.81 + 7.29 = 4.58`$.

**Backward with the recursion** (how code computes it): $`G_3 = 10`$; $`G_2 = -1 + 0.9 \times 10 = 8.0`$; $`G_1 = -1 + 0.9 \times 8 = 6.2`$; $`G_0 = -1 + 0.9 \times 6.2 = 4.58`$. ✓ Same answer.

**Effect of γ:**

| γ | G₀ | Interpretation |
|---|---|---|
| 0 | −1 | short-sighted: only the next reward counts |
| 0.5 | −0.5 | the goal reward shrinks to 10 × 0.125 = 1.25 |
| 0.9 | 4.58 | the goal is still worth the walk |
| 1 | 7 | plain sum (only safe for episodes that end) |

**Sanity check:** $`G_0`$ rises with $`\gamma`$ here because the only positive reward is the last one. (Notebook, Part C1.)

#### Worked Example 13.6: values in a tiny corridor (optimal vs random policy)

States S0 – S1 – S2 – G in a row; G is the goal (terminal, $`V(G) = 0`$). Every move costs $`-1`$; actions are left/right; moving left from S0 hits a wall and stays in S0. $`\gamma = 0.9`$.

**(a) Optimal policy "always right".** From S2 one move reaches G: $`V^{*}(S2) = -1`$. From S1: $`-1 + 0.9(-1) = -1.9`$. From S0: $`-1 + 0.9(-1.9) = -2.71`$.

**(b) Uniform random policy** (left or right with probability 0.5 each). Bellman expectation equations:

```math
\begin{aligned}
V_0 &= -1 + 0.9\,(0.5\,V_0 + 0.5\,V_1) \\
V_1 &= -1 + 0.9\,(0.5\,V_0 + 0.5\,V_2) \\
V_2 &= -1 + 0.9\,(0.5\,V_1 + 0.5 \times 0)
\end{aligned}
```

Solving (exact fractions with SymPy; the hand solution is Practice Problem P25): $`V_0 = -11600/1889 = -6.141`$, $`V_1 = -9980/1889 = -5.283`$, $`V_2 = -6380/1889 = -3.377`$.

**Sanity checks:** (i) every random-policy value is worse than the optimal one, as it must be, since $`V^{*} \ge V^{\pi}`$ for every policy; (ii) values get worse further from the goal; (iii) all values are above the floor $`-1/(1-0.9) = -10`$ (paying −1 forever). (Notebook, Part C2.)

#### Worked Example 13.7: a two-state MDP solved by the matrix formula

A fixed policy gives transitions $`P^{\pi}`$ with rows $`(0.8, 0.2)`$ and $`(0.4, 0.6)`$ (from state 1: stay with 0.8, move with 0.2), rewards $`R^{\pi} = (2, -1)`$, $`\gamma = 0.9`$.

**Step 1: equations.** $`V_1 = 2 + 0.9(0.8V_1 + 0.2V_2)`$ and $`V_2 = -1 + 0.9(0.4V_1 + 0.6V_2)`$, i.e.

```math
0.28\,V_1 - 0.18\,V_2 = 2, \qquad -0.36\,V_1 + 0.46\,V_2 = -1
```

**Step 2: Cramer's rule.** Determinant $`= 0.28 \times 0.46 - 0.18 \times 0.36 = 0.1288 - 0.0648 = 0.064`$.

$`V_1 = (2 \times 0.46 - 0.18 \times 1)/0.064 = 0.74/0.064 = 11.5625`$; $`V_2 = (0.28 \times (-1) + 0.36 \times 2)/0.064 = 0.44/0.064 = 6.875`$.

**Step 3: iterative check.** Starting from $`V = 0`$, repeating $`V \leftarrow R + \gamma P V`$ gives $`(2, -1)`$, $`(3.26, -0.82)`$, $`(4.1996, -0.2692)`$, … and reaches $`(11.5625, 6.875)`$ by iteration 200, as the contraction argument promises.

**Sanity check:** state 2 has a negative immediate reward but a positive value, because with probability 0.4 per step it moves to the rewarding state 1.

#### Worked Example 13.8: a 3-armed bandit (RL with one state)

*Everyday picture:* three restaurants near your hostel. You do not know which is best. Always going to your current favourite (**exploit**) might mean never discovering a better one; sometimes trying another (**explore**) costs a few bad meals.

Three slot-machine "arms" pay 1 with probabilities $`0.2, 0.5, 0.7`$ (unknown to the agent). A bandit is an MDP with a single state, so only exploration vs exploitation remains. **ε-greedy** ("epsilon-greedy") means: with probability $`\varepsilon`$ pick a random arm, otherwise pick the arm that has paid best so far.

* Uniform random play earns $`(0.2+0.5+0.7)/3 = 0.4667`$ per pull.
* ε-greedy with $`\varepsilon = 0.1`$, once its favourite is the best arm, earns $`0.9 \times 0.7 + 0.1 \times 0.4667 = 0.6767`$.
* The optimum (always arm 3) earns 0.7; the gap $`0.7 - 0.6767 = 0.0233`$ is the permanent **price of exploration** at a fixed $`\varepsilon`$.

**Sanity check (simulation, Part C3):** 2,000 runs × 1,000 pulls give an average of 0.677 over the last 100 pulls, choosing the best arm 93.1% of the time (theory: $`0.9 + 0.1/3 = 0.933`$).

---

## 14. Inductive Bias and the No-Free-Lunch Theorem 🔴

### 14.1 Inductive bias

**Everyday picture.** "2, 4, 6, 8, ?" Most people say 10, but 2, 4, 6, 8, 42 is also a valid sequence under some rule. You answered 10 because you *prefer* simple rules. That preference is an inductive bias.

Training data are finite; infinitely many functions fit them. **Inductive bias** is the set of assumptions a learner uses to choose among hypotheses that fit the training data equally well. Worked Example 13.1 showed it concretely: every threshold in $`53 < t \le 67`$ had zero training error, and only the max-margin *preference* picked 60.

| Learner | Its inductive bias |
|---|---|
| Linear regression | the output is (close to) a linear function of the inputs |
| k-nearest neighbours | nearby points have similar labels (smoothness) |
| k-means | clusters are compact, roughly round, similar in size |
| Decision tree | splits parallel to the axes; shorter trees preferred |
| SVM | among separating boundaries, prefer the widest margin |
| CNN (image network) | local patterns matter, and the same pattern can appear anywhere in the image |
| Semi-supervised (graph) | labels are smooth along the data graph (cluster assumption) |
| Regularisation (L2) | small weights preferred, so simpler functions |

A learner with **no** bias cannot generalise at all: it has no reason to prefer one completion of the unseen inputs over another. The next result makes that precise.

### 14.2 No-Free-Lunch (NFL) theorem: intuition and a counting proof

**Statement (Wolpert, 1996, informal).** Averaged uniformly over **all possible** target functions, every learning algorithm has the **same** expected accuracy on points outside the training set, namely 50% for binary labels. No algorithm is better than another (or than random guessing) "in general"; one is better only on problems that match its inductive bias.

#### Worked Example 14.1: counting proof on 2 yes/no inputs

**Step 1: the universe.** Inputs are $`(0,0), (0,1), (1,0), (1,1)`$. A binary target function assigns 0 or 1 to each input: $`2^4 = 16`$ possible functions.

**Step 2: training data.** We observe $`(0,0) \to 0`$, $`(0,1) \to 1`$, $`(1,0) \to 1`$.

**Step 3: which functions are still possible?** Only the label at $`(1,1)`$ is free, so exactly 2 functions are consistent: outputs $`(0,1,1,0)`$ (XOR, "exactly one input is 1") and $`(0,1,1,1)`$ (OR, "at least one input is 1").

**Step 4: any learner.** Whatever a learner predicts at $`(1,1)`$, it is right for one of the two consistent functions and wrong for the other. Averaged uniformly: 50% accuracy off the training set, *for every learner*.

**General proof sketch.** With $`m`$ unseen inputs there are $`2^m`$ consistent functions, and for each unseen input exactly half of them say 1. Any fixed prediction is therefore correct on exactly half: expected accuracy $`1/2`$, independent of the learner. ∎

**Sanity check (notebook, Part F):** enumerating all 16 functions returns exactly the two listed, with predictions $`[0, 1]`$ at $`(1,1)`$.

### 14.3 What NFL does and does not say

* It does **not** say ML is useless. Real-world targets are not uniformly random; they are smooth, structured, built from parts. Learners whose bias matches that structure win.
* It **does** justify the professor's rule "the problem statement decides the paradigm": you choose a paradigm (and an algorithm) whose assumptions match the problem.
* It explains why we **validate empirically** on held-out data (Section 7) rather than trusting any algorithm by reputation.
* Practical corollary: always compare against a simple **baseline** (majority class, mean prediction, a hand-written rule). [Note 03](03-Supervised-Learning-Regression.md) starts regression with exactly such a mean baseline.

---

## 15. ML vs Rules as a Cost/Benefit Decision 🟡

**Everyday picture.** Buying a car vs taking autos: the car costs a lot up front (build) and every month (run), but saves time on every trip. Whether it is worth it depends on how much you travel. ML is the car; rules are the autos.

The rule of thumb in Section 4 ("simple rules → don't use ML") is a special case of a cost comparison. Over a planning period, pick the option with the lower **total cost**:

```math
\text{Total cost} = \underbrace{C_{\text{build}}}_{\text{data, labels, training}} + \underbrace{C_{\text{run}}}_{\text{serving, monitoring, retraining}} + \underbrace{\sum_{\text{error types}} (\text{number of errors}) \times (\text{cost per error})}_{\text{cost of being wrong}}
```

* For **rules**, $`C_{\text{build}}`$ is a developer's time, $`C_{\text{run}}`$ is near zero, and the error term is zero if the rules are *exactly* known (GST, grade divisions).
* For **ML**, $`C_{\text{build}}`$ includes labelling (often the largest item) and $`C_{\text{run}}`$ includes drift monitoring; the payoff is a smaller error term when rules are unknown or high-dimensional.
* Non-monetary costs belong in the comparison too: explainability (regulators may require reasons), latency (speed), memory, and the risk of silent degradation.

#### Worked Example 15.1: estimating the cost of labels

**Task:** label 1,00,000 tweets for sentiment (Section 9.4's example). Assume 30 seconds per tweet, 3 annotators per tweet (a majority vote, to control label noise), ₹300 per annotator-hour.

**Step 1: annotation time.** $`100{,}000 \times 30 \times 3 = 9{,}000{,}000`$ seconds $`= 9{,}000{,}000 / 3600 = 2{,}500`$ hours.

**Step 2: money.** $`2{,}500 \times 300 = 7{,}50{,}000`$ INR (7.5 lakh).

**Step 3: the semi-supervised alternative.** Label only 1,000 tweets: $`1{,}000 \times 30 \times 3 / 3600 = 25`$ hours, i.e. ₹7,500, and let the 99,000 unlabelled tweets supply the structure.

**Sanity check:** 2,500 hours is about 1.25 person-years at 2,000 working hours per year: the professor's point that "labels cost money" in concrete terms. Whether the cheaper option is acceptable depends on how much accuracy semi-supervised learning gives up, which must be measured (the notebook's two-moons demo: 6 labels + unlabelled data matched the fully labelled model, while 6 labels alone gave 75%).

#### Worked Example 15.2: fraud screening, rules vs ML

**Two terms first.** **Recall** = the share of real frauds that get caught. **False-positive rate (FPR)** = the share of genuine transactions wrongly flagged. Every flagged transaction (real fraud or false alarm) must be reviewed by a person.

**Assumptions (illustrative numbers):** 1,000,000 transactions per month; fraud rate 0.2% (so 2,000 frauds and 998,000 genuine); average loss per missed fraud ₹20,000; reviewing a flagged transaction costs ₹50.

| | Rule engine | ML model |
|---|---|---|
| Recall | 60% | 85% |
| FPR on genuine transactions | 1.0% | 0.5% |
| Frauds caught = 2,000 × recall | 1,200 | 1,700 |
| Frauds missed | 800 | 300 |
| False alarms = 998,000 × FPR | 9,980 | 4,990 |
| Loss from missed fraud | 800 × 20,000 = 1,60,00,000 | 300 × 20,000 = 60,00,000 |
| Review cost | (1,200 + 9,980) × 50 = 5,59,000 | (1,700 + 4,990) × 50 = 3,34,500 |
| **Monthly cost of errors** | **1,65,59,000** | **63,34,500** |

**Decision:** ML saves $`1{,}65{,}59{,}000 - 63{,}34{,}500 = 1{,}02{,}24{,}500`$ INR (about ₹1.02 crore) per month in error cost. It is worth building if its own build-plus-run cost is clearly below that. For GST computation the error term of exact rules is zero, so no ML project can ever pay for itself there.

**Sanity check:** the missed-fraud line dominates both totals, which is why fraud teams optimise recall at an acceptable false-alarm rate rather than raw accuracy (a model that says "never fraud" is 99.8% accurate and useless; [Note 04](04-Supervised-Learning-Classification.md) calls this the accuracy paradox).

---

## 16. Drift: Formal Definitions and Detection Statistics 🔴

### 16.1 Definitions

Recall the notation of Section 12: $`P(X)`$ = how often each input appears, $`P(Y \mid X)`$ = the input→label relationship, $`P(Y)`$ = how common each label is. The joint distribution $`P(X, Y)`$ ("how often each (input, label) pair appears") can be split in two ways:

```math
P(X, Y) = P(X)\,P(Y \mid X) = P(Y)\,P(X \mid Y)
```

A model learns (an approximation of) $`P(Y \mid X)`$ from training-time data $`P_{\text{train}}`$. **Drift** means $`P_{\text{live}}(X, Y) \ne P_{\text{train}}(X, Y)`$. Which factor changed determines the type:

| Type | What changes | What stays | Example | Detectable without labels? |
|---|---|---|---|---|
| **Covariate (data) drift** | $`P(X)`$ | $`P(Y \mid X)`$ | a new X-ray machine gives brighter images | ✅ yes, compare input distributions |
| **Prior (label) drift** | $`P(Y)`$ | $`P(X \mid Y)`$ | flu season raises the share of positive cases | partly (the distribution of predictions shifts) |
| **Concept drift** | $`P(Y \mid X)`$ | possibly $`P(X)`$ | fraudsters change tactics; "sick" now praises | ❌ needs (delayed) labels |

Drift can also be described by its **time profile**: *sudden* (a policy change overnight), *gradual* (old and new concepts alternate for a while), *incremental* (slow continuous change, like writing style), and *recurring* (seasonal, e.g. festival sales).

**Why covariate drift alone can hurt.** Even with $`P(Y \mid X)`$ fixed, the true risk on live data averages the model's errors over the **new** input mix. If live inputs move into a region that was rare in training, the model is evaluated where it learned least. If the model is correct everywhere (the notebook's linear example, 16.4), covariate drift is harmless, which is why a drift alarm is a reason to *investigate*, not automatically to retrain.

### 16.2 Population Stability Index (PSI)

**Everyday picture.** Compare the age histogram of your customers last year with this year's. If the bars look the same, nothing changed; PSI turns "how different do the bars look?" into one number.

Split a feature (or the model's score) into bins using the training-time bin edges, typically 10 bins with equal training counts. Let $`e_i`$ be the training (**expected**) share and $`a_i`$ the live (**actual**) share in bin $`i`$, for bins $`i = 1, \dots, B`$:

```math
\text{PSI} = \sum_{i=1}^{B} (a_i - e_i)\,\ln\frac{a_i}{e_i}
```

**Property 1: PSI is a symmetrised KL divergence.** The **KL divergence** $`\text{KL}(a \Vert e) = \sum_i a_i \ln(a_i/e_i)`$ is a standard measure of how different one distribution is from another (it is 0 when they are equal). It is not symmetric, so add both directions:

```math
\text{KL}(a \,\Vert\, e) + \text{KL}(e \,\Vert\, a) = \sum_i a_i \ln\frac{a_i}{e_i} + \sum_i e_i \ln\frac{e_i}{a_i} = \sum_i a_i \ln\frac{a_i}{e_i} - \sum_i e_i \ln\frac{a_i}{e_i} = \sum_i (a_i - e_i)\ln\frac{a_i}{e_i}
```

**Property 2: PSI ≥ 0, with equality only when a = e.** Each term is $`\ge 0`$ on its own: if $`a_i > e_i`$ both factors are positive; if $`a_i < e_i`$ both are negative; if equal, the term is 0.

**Industry rule of thumb (credit-risk practice, not a statistical test):** PSI < 0.1 no significant shift; 0.1–0.25 moderate shift, investigate; > 0.25 significant shift, act (recalibrate or retrain).

**Practical catch: empty bins.** If some $`a_i = 0`$, $`\ln(a_i/e_i) = -\infty`$. Implementations replace zeros by a small $`\varepsilon`$, and the result then depends on $`\varepsilon`$ (Practice Problem P23).

#### Worked Example 16.1: PSI on five bins

Training shares $`e = (0.10, 0.20, 0.40, 0.20, 0.10)`$; live shares $`a = (0.05, 0.15, 0.35, 0.25, 0.20)`$.

| Bin | eᵢ | aᵢ | aᵢ − eᵢ | ln(aᵢ/eᵢ) | Term |
|---|---|---|---|---|---|
| 1 | 0.10 | 0.05 | −0.05 | ln 0.5 = −0.6931 | 0.0347 |
| 2 | 0.20 | 0.15 | −0.05 | ln 0.75 = −0.2877 | 0.0144 |
| 3 | 0.40 | 0.35 | −0.05 | ln 0.875 = −0.1335 | 0.0067 |
| 4 | 0.20 | 0.25 | +0.05 | ln 1.25 = 0.2231 | 0.0112 |
| 5 | 0.10 | 0.20 | +0.10 | ln 2 = 0.6931 | 0.0693 |
| | | | | **PSI** | **0.1362** |

**Interpretation:** 0.136 is in the 0.1–0.25 band: moderate shift, investigate. The last bin contributes half of the total (mass moved to high values).

**Sanity checks:** (i) $`\text{KL}(a\Vert e) = 0.0699`$ and $`\text{KL}(e\Vert a) = 0.0663`$ add up to 0.1362 ✓ (Property 1). (ii) A tiny shift $`a = (0.11, 0.19, 0.41, 0.19, 0.10)`$ gives PSI 0.0022, far below 0.1. (Notebook, Part E.)

### 16.3 Two-sample Kolmogorov–Smirnov (KS) test

**Everyday picture.** Line up last year's customers by age and this year's customers by age. At every age, compare "what fraction of last year's customers are at most this old?" with the same fraction for this year. The KS statistic is the **largest gap** between those two running fractions.

For a **continuous** feature, compare the **empirical cumulative distribution functions (CDFs)** of the training sample (size $`n`$) and the live sample (size $`m`$). The empirical CDF $`F(x)`$ is the fraction of the sample that is $`\le x`$; "sup" means the largest value over all $`x`$:

```math
D_{n,m} = \sup_{x} \big\lvert F_{\text{train}}(x) - F_{\text{live}}(x) \big\rvert, \qquad F(x) = \frac{\#\{\text{sample values} \le x\}}{\text{sample size}}
```

* **Null hypothesis $`H_0`$:** both samples come from the same distribution. (A statistical test starts from "nothing changed" and asks whether the data are surprising enough to reject that.) For large samples, reject $`H_0`$ at significance level $`\alpha`$ (e.g. 5%) if

```math
D_{n,m} > c(\alpha)\sqrt{\frac{n+m}{n\,m}}, \qquad c(\alpha) = \sqrt{-\tfrac{1}{2}\ln\tfrac{\alpha}{2}}, \quad c(0.05) = 1.358
```

* **Why it works:** under $`H_0`$, the distribution of $`D`$ does not depend on what the common distribution is (it is *distribution-free*), so one table of critical values serves every continuous feature.
* **Strength:** no binning; sensitive to any kind of difference (location, spread, shape).
* **Weakness at scale:** the critical value shrinks like $`1/\sqrt{n}`$. With $`n = m = 1000`$ it is $`1.358\sqrt{2000/10^6} = 0.0607`$, so with millions of rows even a harmless shift is "significant". In production, teams therefore alert on the **effect size** $`D`$ (or PSI) rather than on the p-value alone. (The **p-value** is the probability of seeing a difference at least this large if $`H_0`$ were true; small p → reject $`H_0`$.)

#### Worked Example 16.2: KS statistic by hand

Training sample $`x = \{1,2,3,4,5\}`$, live sample $`y = \{3,4,5,6,7\}`$.

| v | F_train(v) | F_live(v) | Gap |
|---|---|---|---|
| 1 | 0.2 | 0.0 | 0.2 |
| 2 | 0.4 | 0.0 | **0.4** |
| 3 | 0.6 | 0.2 | **0.4** |
| 4 | 0.8 | 0.4 | **0.4** |
| 5 | 1.0 | 0.6 | **0.4** |
| 6 | 1.0 | 0.8 | 0.2 |
| 7 | 1.0 | 1.0 | 0.0 |

$`D = 0.4`$. Large-sample critical value at 5%: $`1.358\sqrt{10/25} = 0.859`$; $`0.4 < 0.859`$, so we do **not** reject $`H_0`$. SciPy's exact test agrees: `ks_2samp` gives statistic 0.4, p-value 0.873.

**Sanity check:** the samples clearly differ in location (shifted by 2), but with 5 points each there is not enough evidence. Small monitoring windows miss real drift; huge windows flag trivial drift. Choosing the window size is a design decision.

### 16.4 What monitoring can and cannot see (notebook, Part E)

A logistic-regression model was trained on 2-D inputs where the true label is $`y = \mathbf{1}[x_1 + x_2 > 0]`$ (1 if $`x_1 + x_2 > 0`$, else 0), then scored on three live batches:

| Live batch | Accuracy | KS statistic on x₁ |
|---|---|---|
| No drift | 0.999 | 0.015 |
| Covariate drift (inputs shifted by +1.5) | 1.000 | 0.538 |
| Concept drift (true rule becomes $`x_1 - x_2 > 0`$) | 0.512 | 0.025 |

Covariate drift raised a loud input alarm but did no harm; concept drift destroyed accuracy while the input statistics stayed silent. **Lesson:** monitor inputs (PSI/KS) *and* outcomes (accuracy, calibration once labels arrive), and treat each alarm as a question, not an answer.

Simulated gradual shift of a standard-normal feature (bell-curve values with mean 0 and standard deviation 1; training 5,000 rows, live 2,000 rows, 10 equal-frequency bins):

| Mean shift | PSI | KS D | KS p-value |
|---|---|---|---|
| 0.00 | 0.0043 | 0.0164 | 0.83 |
| 0.05 | 0.0053 | 0.0348 | 0.062 |
| 0.10 | 0.0323 | 0.0786 | 4.1e-08 |
| 0.25 | 0.0678 | 0.1129 | 2.7e-16 |
| 0.50 | 0.2777 | 0.2260 | 2.0e-64 |
| 1.00 | 1.0442 | 0.4066 | 4.3e-212 |

A shift of 0.1 standard deviations is already "significant" for KS ($`p \approx 4 \times 10^{-8}`$) while PSI (0.03) calls it negligible; at 0.5 standard deviations both agree that action is needed.

![Training vs live histograms for three mean shifts, with PSI and KS](images/01_drift_psi_ks.png)

*Figure: one draw of the same simulation (made by `code/figures_01.py`; values differ slightly from the table because the random samples differ).*

---

## 17. Classifying Real Scenarios by Paradigm 🟡

The method: ask (1) *what is the output, and do we have it for the training examples?* (2) *is there an environment that gives rewards for actions?* (3) *can targets be cut out of the raw data itself?*

| # | Scenario | Paradigm | Justification |
|---|---|---|---|
| 1 | A bank approves loans using 10 years of applications marked "repaid / defaulted" | Supervised (classification) | every row has the true outcome label |
| 2 | Predict tomorrow's electricity demand of a city | Supervised (regression) | past demand is the continuous label for past days |
| 3 | A telecom groups 5 crore subscribers by usage pattern for marketing | Unsupervised (clustering) | no predefined groups; structure is discovered |
| 4 | Flag unusual server-log patterns no one has seen before | Unsupervised (anomaly detection) | novel attacks have no labels; "far from normal" is the signal |
| 5 | 300 radiologist-labelled chest X-rays and 1,00,000 unlabelled ones | Semi-supervised (or self-supervised pre-training + fine-tuning) | few labels, abundant unlabelled data from the same distribution |
| 6 | Pre-train a language model on all Kannada Wikipedia text | Self-supervised | next/masked-word targets come from the text itself |
| 7 | A warehouse robot learns to pick objects by trial | Reinforcement | actions change the state; success gives reward; no labelled dataset |
| 8 | Dynamic pricing that adjusts a cab fare and observes whether riders book | Reinforcement (contextual bandit) | each price is an action whose reward (booking, revenue) is observed only for the action taken |
| 9 | Generate product images for a catalogue from text descriptions | Generative (built on self-supervised pre-training) | learns the data distribution in order to sample new items |
| 10 | Compute income tax from salary slabs | **No ML** (rules) | exact rules are written in law; ML adds cost and error |
| 11 | A support chatbot fine-tuned on 5,000 curated Q&A pairs, then improved from thumbs-up/down | Self-supervised → supervised → RL (combination) | same three-stage recipe as ChatGPT (Section 9.8) |
| 12 | A spam filter that must keep up with new spam every week | Supervised + continual learning | labels come from "report spam" clicks; the concept drifts over time |

> 💡 **Exam technique:** state the paradigm **and** the deciding fact (label availability, reward signal, or self-generated target). One-word answers lose marks.

---

## 18. Real-World Case Studies 🟡

### 18.1 Recommendations: Netflix and Amazon (supervised + unsupervised + bandits)

* **Netflix Prize (2006–2009).** Netflix released 100,480,507 ratings that 480,189 users gave to 17,770 movies and offered USD 1,000,000 to the first team that beat its own rating predictor (Cinematch) by 10% in RMSE (root-mean-squared error: the typical size of a prediction error, in stars). On 21 September 2009 the prize went to *BellKor's Pragmatic Chaos*, with a 10.06% improvement. Paradigm view: predicting a star rating from (user, movie) is **supervised regression**; the winning blends relied heavily on **matrix factorisation**, which learns hidden "taste" factors for users and movies, a representation-learning idea close to unsupervised learning.
* **Business value.** Netflix's own engineers (Gomez-Uribe & Hunt, *ACM Transactions on Management Information Systems*, 2015) reported that recommendations influence about 80% of hours streamed, and estimated that personalisation and recommendations save the company more than USD 1 billion a year by reducing cancellations.
* **Amazon item-to-item collaborative filtering.** Amazon's 2003 paper (Linden, Smith & York, *IEEE Internet Computing*) described recommending items *similar to what you bought* by computing item–item similarity offline from co-purchase data. In 2017, for its 20th anniversary, *IEEE Internet Computing* chose it as the single paper in its history that had best withstood the "test of time" ([Amazon Science history](https://www.amazon.science/the-history-of-amazons-recommendation-algorithm)). Paradigm view: similarity from co-occurrence, with no explicit labels, is an **unsupervised** signal; modern systems add supervised click-prediction models and **bandit/RL** exploration (showing some new items to learn whether users like them).
* **Lesson for this course:** one product uses several paradigms. The choice depends on the sub-problem (rating prediction, similarity, exploration), exactly the professor's "problem statement decides". (Slide 7 lists Netflix and Amazon under "daily life".)

### 18.2 A medical model degraded by drift: the Epic Sepsis Model

Directly relevant to the class question on hospital models deteriorating over time (Section 12). **Sepsis** is a life-threatening reaction to infection; catching it early saves lives.

* **The model:** a proprietary sepsis-risk score built into the Epic electronic health record, used at hundreds of US hospitals; it recalculates every 15 minutes.
* **External validation (Wong et al., *JAMA Internal Medicine*, 2021):** at Michigan Medicine (27,697 patients, 38,455 hospitalisations, sepsis in 2,552 = 7%), the hospitalisation-level AUROC was **0.63** (AUROC measures how well a score ranks sick above healthy patients: 0.5 = coin flip, 1.0 = perfect). The model missed 1,709 of the 2,552 sepsis patients (67%) while alerting on 18% of all hospitalisations, creating heavy alert fatigue.
* **Drift during COVID-19 (Wong et al., *JAMA Network Open*, 2021):** across 24 hospitals, in the 3 weeks after each health system's first COVID-19 case compared with the 3 weeks before, the share of patients triggering sepsis alerts per day rose from 9% (953 of 10,159) to 21% (1,363 of 6,634). Total daily alerts rose 43% even though the hospital census fell 35%. The patient mix changed suddenly (elective surgeries were cancelled, sicker patients remained): a textbook **covariate shift** that a fixed model could not absorb.
* **Lesson:** monitor live inputs and alert rates (PSI on the score distribution would have jumped), validate locally before deployment, and plan retraining/recalibration. Accuracy reported at launch is not a lifetime guarantee.

> A related public example of drift is **Google Flu Trends**, which estimated influenza activity from search queries; Lazer et al. (*Science*, 2014) documented that it overestimated flu prevalence for 100 out of 108 weeks starting in August 2011, partly because search behaviour and Google's own search features changed under the model.

### 18.3 RLHF in ChatGPT (self-supervised → supervised → reinforcement)

* **Stage 1, self-supervised pre-training:** GPT-3 (Brown et al., 2020) is a language model with **175 billion parameters** trained by next-token prediction on web-scale text.
* **Stage 2, supervised fine-tuning (SFT):** human labellers write ideal answers to prompts; the model is fine-tuned on these demonstrations.
* **Stage 3, RL from human feedback:** labellers *rank* several model outputs; a **reward model** is trained (supervised) to predict those rankings; then the language model is optimised with RL (an algorithm called PPO) to maximise the reward model's score, with a penalty for drifting too far from the SFT model.
* **Result (Ouyang et al., *InstructGPT*, 2022):** in human evaluations, outputs of the **1.3B-parameter InstructGPT** were preferred to those of the **175B GPT-3**, despite having over 100× fewer parameters. ChatGPT was announced in November 2022 as a sibling model trained with the same recipe.
* **MDP mapping (Section 13.5):** state = prompt + text so far; action = next token; episode = one full response; reward = the reward model's score at the end. The thumbs-up/down buttons the professor mentioned are a source of preference data of this kind.

### 18.4 BERT and GPT: self-supervised pre-training at scale

* **BERT (Devlin et al., 2018):** pre-trained on BooksCorpus (800M words) and English Wikipedia (2,500M words) with two self-supervised tasks: **masked language modelling** (15% of tokens chosen; of those 80% replaced by `[MASK]`, 10% by a random token, 10% left unchanged) and next-sentence prediction. BERT-Base has 110M parameters and BERT-Large 340M. Fine-tuning the pre-trained model with one extra output layer set new state-of-the-art results on 11 NLP benchmarks at release.
* **Why 80/10/10?** `[MASK]` never appears at fine-tuning time; mixing in random and unchanged tokens forces the model to build a good representation of *every* token, not only the masked ones.
* **GPT:** next-token prediction only, which makes it a natural *generator* (Section 9.6: generative learning grew out of self-supervised learning).
* **Lesson:** the expensive, label-free stage is done once; many cheap supervised fine-tunings reuse it. This is why "self-supervised pre-training + fine-tune" is often the best answer to "50 labelled, 50,000 unlabelled" (Section 10).

### 18.5 UPI and bank fraud detection in India (supervised + unsupervised, under drift)

* **Scale:** NPCI's monthly statistics show UPI crossing 10 billion transactions per month in August 2023 and growing since. Every transaction must be risk-scored within a few hundred milliseconds, which rules out manual review except for a tiny flagged fraction.
* **Why rules alone fail:** fraud patterns (fake collect requests, QR-code scams, mule accounts) change constantly (concept drift) and depend on interactions among hundreds of signals (device, location, speed of transactions, payee history): exactly Section 4's "high-dimensional, rules hard to define". (Slide 7 lists fraud detection under finance.)
* **Typical design:** a **supervised** classifier trained on confirmed fraud labels (which arrive with a delay, after complaints and chargebacks), plus **unsupervised** anomaly scores for never-seen patterns, plus hard rules for regulatory limits. In December 2024 the Reserve Bank of India announced *MuleHunter.AI*, an AI/ML model from the Reserve Bank Innovation Hub to help banks detect mule accounts (accounts used to move stolen money).
* **Class imbalance:** in the widely used public European credit-card dataset (ULB, on Kaggle), only 492 of 284,807 transactions (0.172%) are fraud. A model that never flags anything is 99.83% "accurate", so the field reports precision, recall and PR-AUC instead (Worked Example 15.2).
* **Drift monitoring:** PSI on the model score and on key features, tracked weekly; alert spikes during festival sales (label drift) are expected and must be told apart from real attacks.

---

## 19. Code Walkthrough: the Hands-On Notebook 🟡

📓 **Notebook:** [`code/01_paradigms_hands_on.ipynb`](code/01_paradigms_hands_on.ipynb). It was re-executed from top to bottom for this note; every number in Sections 13–16 and in this section is its output. Figures come from [`code/figures_01.py`](code/figures_01.py). (The professor's own Colab demo for slide 13 is covered in [Note 02](02-ML-Pipeline-Hands-On.md).)

### Part A: one dataset, three paradigms

The data: two interleaving half-moon shapes (300 points with a little noise, `make_moons(noise=0.1)`), 240 for training and 60 for testing. The two moons are the two classes.

| Setting | Labels used | Test accuracy / agreement |
|---|---|---|
| Supervised (RBF-SVM), all labels | 240 | accuracy 1.000 |
| Supervised (RBF-SVM), few labels | 6 | accuracy 0.750 |
| Semi-supervised (`LabelPropagation`, kNN graph, k = 10) | 6 + 234 unlabelled | accuracy 1.000 |
| Unsupervised k-means (k = 2) | 0 | ARI 0.234 (best-permutation accuracy 0.743) |
| Unsupervised spectral clustering (kNN graph, 15 neighbours) | 0 | ARI 0.960 (best-permutation accuracy 0.990) |

(**RBF-SVM** = a support vector machine that can draw curved boundaries. **ARI**, the adjusted Rand index, scores how well clusters match the true classes: 1 = perfect, about 0 = random. **Best-permutation accuracy** = accuracy after naming each cluster with whichever class fits it best.)

![Same data under supervised (6 labels), k-means, spectral clustering and label propagation](images/01_paradigms_same_data.png)

What the table shows:

* **Unlabelled data helped enormously** because the moons satisfy the cluster assumption (Section 13.3): 6 labels + 234 unlabelled points matched 240 labels.
* **The unsupervised result depends on the objective's inductive bias.** K-means (compact, round clusters) cuts the moons in the wrong place; a graph-based method follows them. Spectral clustering is also sensitive to its graph: with 10 neighbours instead of 15 its ARI falls to about 0.40 (re-checked: 0.399).
* **Clusters have no names.** The unsupervised methods are scored with ARI because cluster "0" may correspond to class 1; semi-supervision supplies the names.

The core of the semi-supervised call (an excerpt from Part A; scikit-learn marks unlabelled points with `-1`; its output is the 1.000 in the table):

```python
y_semi = np.full_like(y_tr, -1)          # -1 = "no label"
y_semi[few] = y_tr[few]                  # keep only 6 labels
lp = LabelPropagation(kernel="knn", n_neighbors=10, max_iter=2000).fit(X_tr, y_semi)
lp.predict(X_te)                         # labels spread along the kNN graph
```

### Parts B–C: ERM and RL arithmetic

Part B reproduces Worked Example 13.1 (zero-error thresholds from 54 to 67 among integers; midpoint 60; second-division midpoint 47.5). Part C reproduces Worked Examples 13.5–13.8, including the bandit simulation (mean reward 0.677 over the last 100 pulls; best arm chosen 93.1% of the time).

### Part D: Q-learning on a 4×4 gridworld

States 0–15 in a 4×4 grid, start at the top-left (state 0), goal at the bottom-right (+10), a pit at state 5 (−10), −1 per move, $`\gamma = 0.9`$. Value iteration (which knows the transition rules) converges in 6 sweeps; model-free Q-learning (which only experiences moves; $`\alpha = 0.1`$, $`\varepsilon = 0.1`$, 20,000 episodes; every fourth episode starts at state 0 and the rest at a random state, so that rarely visited states also get updated) reaches the same values to within $`1.4 \times 10^{-14}`$.

![Optimal state values and actions in the 4x4 gridworld](images/01_gridworld_values.png)

**Check one value by hand:** from the start, the shortest safe path has 6 moves (5 costing −1, the last entering the goal for +10):

```math
V^{*}(0) = -1 - 0.9 - 0.81 - 0.729 - 0.6561 + 0.59049 \times 10 = -4.0951 + 5.9049 = 1.8098 \approx 1.81
```

matching the top-left cell of the figure. The core update is three lines (excerpt from Part D):

```python
a = rng.integers(4) if rng.random() < eps else int(np.argmax(Q[s]))   # epsilon-greedy
s2, r, done = step(s, a)
Q[s, a] += alpha * (r + (0.0 if done else gamma * Q[s2].max()) - Q[s, a])
```

The average undiscounted return from the start rises from 2.46 (first 100 episodes starting at state 0) to 3.87 (last 100). It stays below the optimal 5 (= −5 + 10) because the agent still explores 10% of the time.

### Part E: drift detection

Implements PSI (with the $`\varepsilon`$ fix for empty bins) and calls `scipy.stats.ks_2samp`; produces the tables in Section 16. The PSI function (excerpt):

```python
def psi(expected, actual, eps=1e-4):
    e = np.clip(np.asarray(expected, float), eps, None); a = np.clip(np.asarray(actual, float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))
```

Its outputs in the notebook: worked example 0.1362, tiny shift 0.0022, two bins 0.1695, empty-bin case 2.5256.

### Part F: small checks

InfoNCE (0.4075 and 0.0028), the chain harmonic solution (0.75, 0.5, 0.25), k-means SSE (4 vs 50.5), the No-Free-Lunch enumeration, and the labelling-cost arithmetic (2,500 hours, ₹7,50,000; ₹7,500 for 1,000 labels).

---

## 20. ⚠️ Slide Corrections

Each item was re-checked against the rendered slide images (and, where numbers are involved, in Python). Slide numbers are the deck's footer numbers.

| Where | Says | Correction |
|---|---|---|
| Slide 4 (conventional-approach box) | `if(totalMarks>60) first; else if (totalMarks>=45 && totalMarks<60) second; else third` | A total of exactly **60** satisfies neither `> 60` nor `< 60`, so it falls through to **third**. Running the slide's rule: 59.5 → second, **60 → third**, 60.5 → first. Use `totalMarks >= 60` for first and `totalMarks >= 45` for second (Section 3). |
| Slide 3 | "learn from data without being explicitly program" | typo: "explicitly **programmed**". |
| Slides 6 vs 13 | slide 6: "Positive (**0**) or Negative (**1**)"; slide 13: "positive (**1**) or negative (**0**)" | not an error in itself (labels are arbitrary codes), but the deck switches convention, and in class the professor described slide 6 with the slide-13 convention. Always state the code (Section 5). |
| Slide 6, row ID 5 | "Worked well...then stopped working...cheated from Amazon", rating 1, Class **0** | under the slide's own code 0 = positive, but the text and the 1-star rating are clearly negative: most likely a **wrong label** (label noise). |
| Slide 2 | Duda and Hart, "Pattern Classification", Wiley, 2001 | the 2001 (2nd) edition is by Duda, Hart **and Stork**. |
| Course plan, p. 4 vs p. 5 | p. 4: weeks 1–6 foundational (supervised … self-supervised), weeks 7–9 advanced (**reinforcement**, transfer, generative), weeks 10–14 emerging (**zero/few-shot**, …), weeks 15–16 final evaluation | p. 5's schedule puts reinforcement learning in **week 6**, zero/one/few-shot in **week 9**, and ends at week 14. The two pages disagree; treat both as tentative (Section 1.2). |

Not errors, but worth knowing:

* The footer counts 15 slides while the PDF has 19 pages, because slide 13 is built up over pages 13–17.
* Slide 6's sample skips ID 1, and its "DISSAPOINTED" is the reviewer's own spelling (exactly the kind of noise that breaks keyword rules, Section 5).
* Slide 3's "coined … by MIT alumnus Arthur Samuel in 1959" is the standard account (his 1959 checkers paper); Samuel did study at MIT.
* Slide 9 is titled "Other Machine Learning Paradigms" but starts by repeating slide 8's three main paradigms (supervised, unsupervised, reinforcement) before the "other" ones. Read it as an overview of all paradigms.
* Slide 13's five reviews and votes (3, 15, 5, 20, 4) are the same data the regression deck uses from its slide 8 on (Section 6 here; that deck's slide 7 misprints the votes, see [Note 03](03-Supervised-Learning-Regression.md)); the professor said in class that the data were "slightly changed" from slide 6.

---

## 21. 🎓 Professor Emphasised

1. **The fundamental difference:** in ML, the *machine* extracts rules/thresholds; in conventional programming, the *human* writes them.
2. **Don't use ML if simple hand-coded rules work**: ML comes with large data, labelling and training costs.
3. **Data is a must** for ML (RL is the exception: it can start with a policy and no dataset).
4. **ML works in two phases:** training, then testing on unseen data.
5. **Machines understand only numbers**: text, images, audio and video must be vectorised.
6. **The problem statement decides the paradigm**, not the data alone.
7. Accuracy is not everything: **cost, manpower, latency, memory** matter.
8. Label = output = target (used interchangeably).
9. Models degrade as data change: **monitor and retrain**; there is no fixed expiry date.

---

## 22. ⚠️ Common Confusions

| Confusion | Clarification |
|---|---|
| "ML means no programming" | you still write code; you don't hand-write the *decision rules* |
| Algorithm = model | algorithm = recipe; model = trained instance with learned parameters (Section 6) |
| "The label column is the vector" | vectorisation is for the **input**; the label is the output (Section 8) |
| Unsupervised = self-supervised | unsupervised uses the raw data as it is; self-supervised *creates* labels from the data |
| Self-supervised labels can be wrong | they come from the data itself (the next word), so they are always "correct" for the training task |
| Faster hardware = better model | hardware affects speed, not *what* is learned |
| Class 1 always = positive | the encoding is arbitrary; slides 6 and 13 use opposite codes |
| "100% training accuracy means the model is right" | the Section 7 tree scored 100% in training and 60% on new students; only unseen data tell the truth |
| A model trained once works forever | data drift → monitor and retrain |
| "No drift alarm on inputs means the model is fine" | concept drift changes $`P(Y \mid X)`$ and is invisible to PSI/KS on inputs; you need labels (Section 16.4) |
| "A significant KS p-value means retrain now" | with large samples tiny harmless shifts are significant; look at the effect size (D, PSI) and at model performance |
| "Zero training error means a perfect model" | many hypotheses can fit the training data (Worked Example 13.1); generalisation needs enough data and the right inductive bias |
| "Algorithm X is the best algorithm" | No-Free-Lunch: no learner wins on all problems; it wins where its bias matches the problem |
| "Discount factor γ = 1 is always fine" | only for episodes that end; for never-ending tasks the return can be infinite without γ < 1 |
| "Self-supervised = unsupervised, so no loss function" | SSL trains with an ordinary supervised loss (cross-entropy, InfoNCE) on manufactured targets |
| "RL is a kind of self-supervised learning" | different paradigms; real systems (ChatGPT) chain them (Section 9.8) |

---

## 23. 📝 Exam / Interview Questions

<details>
<summary><b>Q1.</b> Differentiate conventional programming from machine learning with an example.</summary>

Conventional: a human writes the rules (`if total >= 60: first division`); input + rules → output. ML: inputs + their outputs (labels) are given to an algorithm, which learns the rules (the model); the model then maps new inputs to outputs. Example: division calculation (rules simple → conventional) vs sentiment from review text (rules impossible to enumerate → ML).

</details>

<details>
<summary><b>Q2.</b> When should you NOT use machine learning?</summary>

When the rules are simple, known and stable (tax computation, grade thresholds, sorting). ML adds data collection, labelling, training and monitoring cost, and reduces explainability, without any benefit.

</details>

<details>
<summary><b>Q3.</b> Give 4 reasons a keyword-based sentiment system fails.</summary>

Any four of: the dictionary is never complete (new words, misspellings); sarcasm; mixed sentiment; language is contextual (the same word can be positive or negative); long, noisy, unstructured text with emojis; different readers read the same sentence differently.

</details>

<details>
<summary><b>Q4.</b> Explain the RL components using an autonomous car.</summary>

Agent = the car; environment = everything else (roads, signals, pedestrians, other cars); state = e.g. green light; actions = stop / accelerate / maintain speed; reward = + for safety, − for inefficiency (and for unsafe actions); policy = the learned probabilities of each action in each state, starting uniform (0.33 each) and updated from the rewards received.

</details>

<details>
<summary><b>Q5.</b> How is self-supervised learning different from unsupervised learning? Give an example.</summary>

Unsupervised learning finds structure in unlabelled data without altering it (k-means clustering of reviews). Self-supervised learning transforms the data into input→output pairs taken from the data itself and trains in a supervised way (next-word prediction in GPT; SimCLR's two augmented views of one image).

</details>

<details>
<summary><b>Q6.</b> Which paradigms are used to build ChatGPT?</summary>

Self-supervised pre-training (next-token prediction), supervised fine-tuning on human-written demonstrations, and reinforcement learning from human feedback (RLHF), where human preferences (rankings, 👍👎) train a reward model.

</details>

<details>
<summary><b>Q7.</b> What is data drift? How do you handle it?</summary>

A change in the data distribution (inputs, label frequencies, or the input→output relationship) after deployment, which makes accuracy degrade. Handle it by monitoring inputs and outcomes, detecting drift (PSI, KS test, live accuracy), and retraining, recalibrating or continual learning. There is no fixed expiry date.

</details>

<details>
<summary><b>Q8.</b> Classify: (a) predicting tomorrow's temperature, (b) grouping customers by purchase behaviour, (c) teaching a robot arm to grasp, (d) training on 200 labelled + 20,000 unlabelled CT scans.</summary>

(a) Supervised regression (past temperatures are labels), (b) unsupervised clustering (no groups given), (c) reinforcement learning (actions + reward, no dataset), (d) semi-supervised (few labels, many unlabelled).

</details>

<details>
<summary><b>Q9.</b> State Tom Mitchell's definition of learning and identify T, E, P for a spam filter.</summary>

A program learns from experience E with respect to task T and performance measure P if its performance at T, as measured by P, improves with E. Spam filter: T = classify emails as spam / not spam; E = emails users have marked as spam; P = % of emails classified correctly.

</details>

<details>
<summary><b>Q10.</b> Why must text be vectorised, and what are the two ways to do it?</summary>

Machines only process numbers. (1) Feature engineering: an expert designs numeric features (noun count, entropy, word count), the classic-ML route. (2) Representation learning: convert the text to a vector (TF-IDF, embeddings) and let a neural network learn the features, the deep-learning route needed at large scale.

</details>

---

## 24. 📝 Practice Problems

> 29 problems: 🟢 basic · 🟡 intermediate · 🔴 advanced. Try each before opening the solution. Every number was checked in Python (most also appear in the notebook).

<details>
<summary><b>P1 🟢 (MCQ).</b> A model is trained to predict the next word of Wikipedia sentences. Which paradigm is this? (a) Supervised (b) Unsupervised (c) Self-supervised (d) Reinforcement</summary>

**(c) Self-supervised.** The target (the next word) is cut out of the raw text itself; no human labels are involved. It is trained *like* supervised learning, but the supervision is generated from the data (Section 13.4). It is not unsupervised, because the data are transformed into input→target pairs.

</details>

<details>
<summary><b>P2 🟢 (MCQ).</b> Q-learning with Q(s,a) = 2, reward r = 1, max Q(s′,·) = 5, γ = 0.9, α = 0.1. The updated Q(s,a) is (a) 2.10 (b) 2.35 (c) 5.50 (d) 3.50</summary>

Use the update $`Q \leftarrow Q + \alpha[\text{target} - Q]`$.

1. TD target $`= r + \gamma \max_{a'} Q(s',a') = 1 + 0.9 \times 5 = 5.5`$.
2. TD error (how far off the current estimate is) $`= 5.5 - 2 = 3.5`$.
3. Move 10% of the way: $`2 + 0.1 \times 3.5 = 2.35`$.

**Answer (b).** (c) is the target itself, which would be correct only with $`\alpha = 1`$; (d) is the TD error.

</details>

<details>
<summary><b>P3 🟢 (Short).</b> Write the 5-tuple that defines an MDP and explain each element for the autonomous-car example.</summary>

$`(\mathcal{S}, \mathcal{A}, P, R, \gamma)`$:

* $`\mathcal{S}`$, states: signal colour, own speed, distance to obstacles.
* $`\mathcal{A}`$, actions: stop, accelerate, maintain speed.
* $`P(s' \mid s,a)`$, transition probabilities: how the scene changes after an action (other cars move, the light may change).
* $`R`$, reward: positive for crossing safely, negative for unsafe or inefficient behaviour (crawling at 10 km/h with 10 cars behind).
* $`\gamma`$, discount factor: how much future rewards count relative to immediate ones.

The Markov property assumes the current state summarises everything relevant from the past.

</details>

<details>
<summary><b>P4 🟢 (Numerical).</b> Rewards 0, 0, 1 arrive at t = 1, 2, 3 and the episode ends. Compute G₀ for γ = 0.95.</summary>

Multiply each reward by $`\gamma`$ to the power of how many steps away it is (0, 1, 2):
$`G_0 = 0 + 0.95 \times 0 + 0.95^2 \times 1 = 0.9025`$.

**Check (backwards):** $`G_2 = 1`$, $`G_1 = 0 + 0.95 \times 1 = 0.95`$, $`G_0 = 0 + 0.95 \times 0.95 = 0.9025`$ ✓.

</details>

<details>
<summary><b>P5 🟢 (Numerical).</b> An agent receives reward +1 at every step forever. What is its return for γ = 0.9 and γ = 0.99? What is the "effective horizon"?</summary>

The return is $`1 + \gamma + \gamma^2 + \dots`$, a geometric series with sum $`1/(1-\gamma)`$. For $`\gamma = 0.9`$: $`G = 1/0.1 = 10`$; for $`\gamma = 0.99`$: $`G = 1/0.01 = 100`$. The effective horizon $`1/(1-\gamma)`$ (10 or 100 steps) is roughly how far ahead the agent "looks": rewards much further away are discounted to almost nothing ($`0.9^{50} \approx 0.005`$).

</details>

<details>
<summary><b>P6 🟢 (Classification).</b> Name the paradigm and the deciding fact: (a) grouping songs into moods with no tags, (b) a drone learning to hover from crash/no-crash feedback, (c) 50 labelled + 50,000 unlabelled satellite images, (d) predicting a used car's price from 10,000 past sales, (e) computing EMI from a loan formula.</summary>

(a) **Unsupervised**: no labels, structure discovered. (b) **Reinforcement**: actions change the state; reward signal, no dataset. (c) **Semi-supervised** (or self-supervised pre-training + fine-tuning): few labels, many unlabelled images. (d) **Supervised regression**: each past sale has the true price, a number. (e) **No ML**: an exact formula exists, so ML would only add cost and error.

</details>

<details>
<summary><b>P7 🟡 (Numerical).</b> In state s, action a₁ gives reward 1 and moves to s′ with V(s′) = 10; action a₂ gives reward 5 and ends the episode. γ = 0.9. (i) Find V*(s). (ii) Find V^π(s) for π(a₁|s) = 0.3, π(a₂|s) = 0.7 (assume V^π(s′) = 10).</summary>

(i) Value of each action = reward now + discounted value of where you land:
$`Q(s,a_1) = 1 + 0.9 \times 10 = 10`$; $`Q(s,a_2) = 5 + 0 = 5`$ (the episode ends, so nothing follows). Best action: $`V^{*}(s) = \max(10, 5) = 10`$, choose $`a_1`$.

(ii) Average over the policy's choices: $`V^{\pi}(s) = 0.3 \times 10 + 0.7 \times 5 = 3 + 3.5 = 6.5`$.

**Check:** $`6.5 < 10`$, consistent with $`V^{\pi} \le V^{*}`$. The best action ignores the tempting immediate reward of 5.

</details>

<details>
<summary><b>P8 🟡 (Numerical).</b> A binary feature had a 50/50 split in training; live it is 70/30. Compute the PSI and interpret.</summary>

Two bins: $`e = (0.5, 0.5)`$, $`a = (0.7, 0.3)`$.

* Bin 1: $`(0.7 - 0.5)\ln(0.7/0.5) = 0.2 \times 0.3365 = 0.0673`$.
* Bin 2: $`(0.3 - 0.5)\ln(0.3/0.5) = (-0.2)(-0.5108) = 0.1022`$.
* PSI $`= 0.0673 + 0.1022 = 0.1695`$.

Between 0.1 and 0.25: **moderate shift, investigate.** Note the asymmetry: the shrinking bin contributes more, because $`\lvert\ln 0.6\rvert > \ln 1.4`$.

</details>

<details>
<summary><b>P9 🟡 (Numerical).</b> Points 1, 2, 3, 10, 11, 12 and K = 2. Compute the k-means objective for {1,2,3},{10,11,12} and for {1,2,3,10},{11,12}. Which would k-means converge to if started from centres 2 and 11?</summary>

First: means 2 and 11; squared distances $`(1+0+1) + (1+0+1)`$, SSE = **4**. Second: means 4 and 11.5; SSE $`= (9+4+1+36) + (0.25+0.25) = 50.5`$.

Starting from centres 2 and 11: the assignment step puts 1, 2, 3 with centre 2 and 10, 11, 12 with centre 11; the update step returns the same means; nothing changes, so it has converged to the first clustering (SSE 4).

</details>

<details>
<summary><b>P10 🟡 (Numerical).</b> With similarities 0.9 (positive), 0.1 and 0.3 (negatives), compute the InfoNCE loss for τ = 0.1 and compare with τ = 0.5 (loss 0.4075).</summary>

1. Divide by τ: 9, 1, 3.
2. Exponentiate: $`e^9 = 8103.08`$, $`e^1 = 2.718`$, $`e^3 = 20.09`$.
3. Probability of the positive $`= 8103.08/(8103.08 + 2.718 + 20.09) = 0.99719`$.
4. Loss $`= -\ln 0.99719 = 0.0028`$.

A lower temperature sharpens the softmax: the same similarities now look like a near-certain match, so the loss is about 145× smaller. A very small τ makes training focus almost only on the hardest negatives.

</details>

<details>
<summary><b>P11 🟡 (Numerical).</b> A fraud model always predicts "genuine". Its accuracy was measured when fraud was 0.2% of transactions. During a festival sale fraud rises to 1%. What happens to its accuracy and its recall? What kind of drift is this?</summary>

It is right on every genuine transaction and wrong on every fraud, so accuracy = share of genuine transactions: $`1 - 0.002 = 99.8\%`$ before, $`1 - 0.01 = 99.0\%`$ after. Recall (share of fraud caught) = 0% in both cases. This is **prior (label) drift**: $`P(Y)`$ changed. Lesson: on imbalanced problems accuracy hides failure; monitor recall and precision.

</details>

<details>
<summary><b>P12 🟡 (Numerical).</b> Active learning picks the 2,000 most informative X-rays to label. Each takes 30 s, 3 radiologists label each image, and the rate is ₹300 per hour. What is the labelling cost, and what fraction is it of labelling 1,00,000 images?</summary>

Time: $`2{,}000 \times 30 \times 3 = 180{,}000`$ s $`= 180{,}000/3600 = 50`$ hours. Cost: $`50 \times 300 = ₹15{,}000`$. For 1,00,000 images: $`100{,}000 \times 30 \times 3/3600 = 2{,}500`$ hours $`= ₹7{,}50{,}000`$. Fraction: $`15{,}000 / 7{,}50{,}000 = 2\%`$. (Real radiologist rates are far higher; the 2% ratio is what matters.)

</details>

<details>
<summary><b>P13 🟡 (Short).</b> Why can a KS test on input features never detect pure concept drift? What must be monitored instead?</summary>

Pure concept drift changes $`P(Y \mid X)`$ while the inputs $`P(X)`$ can stay identical. KS (and PSI) compare only input distributions, so they see no difference: in the notebook, KS gave D = 0.025 while accuracy fell to 0.512. Detecting it needs **labels**: track live accuracy / precision / recall or calibration as delayed labels arrive (chargebacks, diagnoses), or use proxy outcomes and a small stream of human-reviewed samples.

</details>

<details>
<summary><b>P14 🟡 (Numerical).</b> Training values {1, 2, 3, 4, 5}, live values {3, 4, 5, 6, 7}. Compute the KS statistic and decide at 5% using the large-sample critical value.</summary>

Empirical CDF gaps at v = 1…7: 0.2, 0.4, 0.4, 0.4, 0.4, 0.2, 0.0, so $`D = 0.4`$ (table in Worked Example 16.2). Critical value $`1.358\sqrt{(5+5)/(5 \times 5)} = 1.358 \times 0.632 = 0.859`$. Since $`0.4 < 0.859`$, do **not** reject "same distribution" (SciPy exact p-value 0.873). Five points are too few to confirm a shift of 2.

</details>

<details>
<summary><b>P15 🟡 (Numerical).</b> BERT masks 15% of a 512-token sequence, and of those replaces 80% with [MASK], 10% with a random token and leaves 10% unchanged. How many tokens fall in each group (expected values)? How many next-token training pairs does an 8-token sentence give a GPT-style model?</summary>

Selected: $`0.15 \times 512 = 76.8 \approx 77`$. [MASK]: $`0.8 \times 76.8 = 61.44`$; random: $`0.1 \times 76.8 = 7.68`$; unchanged: 7.68. The loss is computed only on the ~77 selected positions.

An 8-token sentence gives $`8 - 1 = 7`$ (context → next token) pairs, like the professor's table in Section 9.5.

</details>

<details>
<summary><b>P16 🟡 (Numerical).</b> Using the finite-class bound with |H| = 100 and δ = 0.05, compute the generalisation gap for n = 5 and n = 1000. How many samples make the gap at most 0.03?</summary>

Gap $`= \sqrt{(\ln 100 + \ln 20)/(2n)} = \sqrt{7.601/(2n)}`$.

* $`n = 5`$: $`\sqrt{7.601/10} = \sqrt{0.760} = 0.872`$.
* $`n = 1000`$: $`\sqrt{7.601/2000} = \sqrt{0.0038} = 0.0617`$.

For gap ≤ 0.03, square both sides: $`7.601/(2n) \le 0.0009 \Rightarrow n \ge 7.601/0.0018 = 4222.7`$, so **n = 4,223**.

</details>

<details>
<summary><b>P17 🔴 (Proof).</b> Prove that G_t = r_{t+1} + γ G_{t+1}, and that |G_t| ≤ R_max/(1 − γ) when |r| ≤ R_max and γ < 1.</summary>

**Recursion:** $`G_t = \sum_{k\ge0}\gamma^k r_{t+k+1} = r_{t+1} + \sum_{k\ge1}\gamma^k r_{t+k+1} = r_{t+1} + \gamma\sum_{j\ge0}\gamma^{j} r_{t+j+2} = r_{t+1} + \gamma G_{t+1}`$ (pull out the $`k=0`$ term, then substitute $`j = k - 1`$).

**Bound:** by the triangle inequality (the size of a sum is at most the sum of the sizes), $`\lvert G_t\rvert \le \sum_k \gamma^k \lvert r_{t+k+1}\rvert \le R_{\max}\sum_k\gamma^k = R_{\max}/(1-\gamma)`$, a convergent geometric series because $`0 \le \gamma < 1`$. ∎

</details>

<details>
<summary><b>P18 🔴 (Derivation).</b> Derive the Bellman expectation equation and its matrix solution. Why is I − γP^π invertible?</summary>

$`V^{\pi}(s) = \mathbb{E}_\pi[G_t \mid s_t = s] = \mathbb{E}_\pi[r_{t+1} + \gamma G_{t+1} \mid s_t = s]`$ (recursion). Average over the action $`a`$ and next state $`s'`$ (total expectation): $`= \sum_a \pi(a\mid s)\sum_{s'}P(s'\mid s,a)[R(s,a,s') + \gamma\,\mathbb{E}_\pi[G_{t+1}\mid s_{t+1}=s']]`$. By the Markov property the inner expectation is $`V^{\pi}(s')`$.

For finitely many states: $`V = R^{\pi} + \gamma P^{\pi}V \Rightarrow (I - \gamma P^{\pi})V = R^{\pi} \Rightarrow V = (I-\gamma P^{\pi})^{-1}R^{\pi}`$.

Invertibility: $`P^{\pi}`$ is row-stochastic (non-negative rows summing to 1), so every eigenvalue satisfies $`\lvert\lambda\rvert \le 1`$. Eigenvalues of $`\gamma P^{\pi}`$ have size ≤ γ < 1, so 1 is not an eigenvalue, so $`I - \gamma P^{\pi}`$ is invertible. (Equivalently, the series $`\sum_k (\gamma P^{\pi})^k`$ converges to the inverse.)

</details>

<details>
<summary><b>P19 🔴 (Proof).</b> Show that PSI = KL(a‖e) + KL(e‖a), and that PSI ≥ 0 with equality iff a = e.</summary>

$`\text{KL}(a\Vert e) + \text{KL}(e\Vert a) = \sum_i a_i\ln(a_i/e_i) + \sum_i e_i\ln(e_i/a_i) = \sum_i a_i\ln(a_i/e_i) - \sum_i e_i\ln(a_i/e_i) = \sum_i (a_i - e_i)\ln(a_i/e_i) = \text{PSI}`$ (using $`\ln(e_i/a_i) = -\ln(a_i/e_i)`$).

Non-negativity, term by term: $`\ln`$ is increasing and $`\ln 1 = 0`$, so $`a_i - e_i`$ and $`\ln(a_i/e_i)`$ always have the same sign; their product is $`\ge 0`$ and is 0 only when $`a_i = e_i`$. Hence PSI = 0 iff every bin matches. (Alternatively, each KL is ≥ 0 by Gibbs' inequality.) ∎

</details>

<details>
<summary><b>P20 🔴 (Derivation).</b> On a chain 1–2–3–4–5 with unit weights, f₁ = 1 and f₅ = 0 are clamped. Show that the harmonic solution is linear and compute f₂, f₃, f₄. What changes if node 3 is also labelled 0?</summary>

The harmonic condition $`f_u = (f_{u-1} + f_{u+1})/2`$ rearranges to $`f_{u+1} - f_u = f_u - f_{u-1}`$: equal steps, i.e. a straight line from 1 to 0 over 4 steps of −0.25. So $`f_2 = 0.75`$, $`f_3 = 0.5`$, $`f_4 = 0.25`$ (also from the 3×3 system in Worked Example 13.3).

If $`f_3 = 0`$ is also clamped, the chain splits into two independent pieces: $`f_2 = (1 + 0)/2 = 0.5`$ and $`f_4 = (0 + 0)/2 = 0`$. One extra label moves node 2 from confidently positive to undecided: labels influence their neighbourhood in the graph.

</details>

<details>
<summary><b>P21 🔴 (Numerical/Proof).</b> Yes/no functions on 3 binary inputs: how many are there? After observing the labels of 5 distinct inputs, how many remain consistent, and what is any learner's average accuracy on the 3 unseen inputs?</summary>

There are $`2^3 = 8`$ possible inputs, and each function assigns 0 or 1 to each, so $`2^8 = 256`$ functions. Five labels fix 5 outputs; the 3 unseen outputs are free: $`2^3 = 8`$ consistent functions. For each unseen input, exactly 4 of the 8 functions output 1, so any prediction is right for 4 of 8: average off-training-set accuracy **50%**, whatever the learner (No-Free-Lunch, Section 14.2).

</details>

<details>
<summary><b>P22 🔴 (Long answer).</b> A hospital's acute-kidney-injury (AKI) risk model degrades over two years. Design a drift-monitoring and response plan.</summary>

1. **Baseline:** store the training distribution of each key input (creatinine, urine output, age, medication flags) and of the model's risk score, with 10 equal-frequency bin edges.
2. **Input monitoring (weekly):** PSI per feature and on the score; KS on continuous lab values. Alert at PSI > 0.1 (investigate) and > 0.25 (act). Use effect sizes, not p-values alone, because hospital volumes make tiny shifts "significant".
3. **Data-quality checks:** a new lab analyser or a changed unit (mg/dL vs µmol/L) shows up as sudden covariate drift; fix the pipeline, not the model.
4. **Outcome monitoring:** AKI labels arrive after 48–72 h; track AUROC, recall at the alert threshold, calibration (predicted vs observed rate) and alert volume per day (the Epic sepsis case: alerts +43% during COVID-19).
5. **Response ladder:** recalibrate (cheap, fixes prior drift) → retrain on a recent sliding window → revisit the features (concept drift) → continual learning with safeguards against forgetting.
6. **Governance:** clinician review before any new version goes live, version numbering, and a shadow period where the old and new models run side by side.

</details>

<details>
<summary><b>P23 🟡 (Numerical).</b> Training shares (0.3, 0.4, 0.3); live shares (0.5, 0.5, 0). Compute PSI with zeros replaced by ε = 10⁻⁴ and renormalised. Why is the answer fragile?</summary>

1. Replace 0 by 0.0001 and divide by the new total (1.0001): $`a \approx (0.49995, 0.49995, 0.00009999)`$.
2. Terms: bin 1 $`(0.49995-0.3)\ln(1.6665) = 0.1021`$; bin 2 $`(0.49995-0.4)\ln(1.2499) = 0.0223`$; bin 3 $`(0.0001-0.3)\ln(0.0003333) = 2.4011`$.
3. PSI ≈ **2.53**.

The third term is driven by $`\ln\varepsilon`$: with a different ε the answer changes a lot (ε = 10⁻³ without renormalising gives 1.83). Both values are far above 0.25, so the decision ("major shift") is robust even though the number is not. Prefer bins wide enough that no bin is empty.

</details>

<details>
<summary><b>P24 🟡 (Numerical).</b> Fraud cost model: 1,000,000 transactions, 0.2% fraud, loss ₹20,000 per missed fraud, ₹50 per review. Model A: recall 85%, FPR 0.5%. Model B: recall 90%, FPR 2%. Which has lower monthly error cost?</summary>

Frauds = 2,000; genuine = 998,000.

A: caught 1,700, missed 300, false alarms $`0.005 \times 998{,}000 = 4{,}990`$. Cost $`= 300 \times 20{,}000 + (1{,}700 + 4{,}990) \times 50 = 60{,}00{,}000 + 3{,}34{,}500 = 63{,}34{,}500`$.

B: caught 1,800, missed 200, false alarms $`0.02 \times 998{,}000 = 19{,}960`$. Cost $`= 200 \times 20{,}000 + (1{,}800 + 19{,}960) \times 50 = 40{,}00{,}000 + 10{,}88{,}000 = 50{,}88{,}000`$.

**B is cheaper** by ₹12,46,500 despite 4× more false alarms, because a missed fraud costs 400× a review. (If review capacity is limited, 21,760 reviews a month may still be infeasible: cost models must include constraints.)

</details>

<details>
<summary><b>P25 🔴 (Numerical).</b> In the corridor S0–S1–S2–G (−1 per move, γ = 0.9, wall on the left of S0), solve the Bellman expectation equations for the uniform random policy.</summary>

With $`0.9 \times 0.5 = 0.45`$: $`V_0 = -1 + 0.45V_0 + 0.45V_1`$, $`V_1 = -1 + 0.45V_0 + 0.45V_2`$, $`V_2 = -1 + 0.45V_1`$.

1. From the third: $`V_2 = -1 + 0.45V_1`$.
2. From the first: $`0.55V_0 = -1 + 0.45V_1`$, so $`V_0 = (-1 + 0.45V_1)/0.55`$.
3. Substitute both into the second: $`V_1 = -1 + 0.45(-1 + 0.45V_1)/0.55 + 0.45(-1 + 0.45V_1)`$, i.e. $`V_1(1 - 0.36818 - 0.2025) = -1 - 0.81818 - 0.45`$, so $`V_1 = -2.26818/0.42932 = -5.2832`$.
4. Then $`V_2 = -1 + 0.45(-5.2832) = -3.3774`$ and $`V_0 = (-1 - 2.3774)/0.55 = -6.1408`$.

Exact: $`V_0 = -11600/1889`$, $`V_1 = -9980/1889`$, $`V_2 = -6380/1889`$. Compare with the optimal $`-2.71, -1.9, -1`$: random wandering costs 2–3× more.

</details>

<details>
<summary><b>P26 🟢 (Code reading).</b> Run slide 4's rule (`> 60` first; `>= 45 && < 60` second; else third) on totals 59.5, 60, 60.5, 45 and 44.9. Which answer is wrong, and how do you fix the rule?</summary>

59.5 → second; **60 → third** (60 is neither > 60 nor < 60, so it falls to `else`); 60.5 → first; 45 → second; 44.9 → third. Only 60 is wrong: by the 60%-and-above convention it should be **first**. Fix: `if total >= 60: first elif total >= 45: second else: third` (Section 20). Boundary values are exactly where hand-written rules break.

</details>

<details>
<summary><b>P27 🟢 (Rule-based).</b> With the dictionary {worst, disappointed, didn't, don't} → negative, classify: (a) "Don't hesitate, buy it, best purchase!" (b) "Terrible battery, total waste." (c) "Not the worst phone I've owned." What does this show?</summary>

(a) contains "don't" → **negative**, but the review is positive (wrong). (b) no dictionary word → **positive**, but it is negative (wrong: incomplete dictionary). (c) contains "worst" → **negative**, but it is mildly positive (wrong: negation / context). Three failure types from Section 5 in three sentences: innocent trigger words, missing vocabulary, and context.

</details>

<details>
<summary><b>P28 🟡 (Vectors).</b> Vocabulary [bad, battery, good, phone]. Write bag-of-words vectors for A = "good phone good battery", B = "bad phone", C = "good battery", and compute cos(A, B) and cos(A, C).</summary>

A = [0, 1, 2, 1], B = [1, 0, 0, 1], C = [0, 1, 1, 0].

* cos(A, B): dot $`= 0+0+0+1 = 1`$; lengths $`\sqrt{0+1+4+1} = \sqrt6 = 2.449`$ and $`\sqrt2 = 1.414`$; cos $`= 1/3.464 = `$ **0.289**.
* cos(A, C): dot $`= 0+1+2+0 = 3`$; lengths 2.449 and 1.414; cos $`= 3/3.464 = `$ **0.866**.

A is much closer to C (both praise the battery) than to B, which shares only the word "phone".

</details>

<details>
<summary><b>P29 🟢 (Two phases).</b> A model scores 98% accuracy on its 1,000 training reviews and 71% on 200 new reviews. Which number do you report, what does the gap suggest, and which phase produced each number?</summary>

Report **71%**: it is measured in the testing phase on unseen data, which is what the model will face in use. The 98% comes from the training phase on data the model has already seen. A 27-point gap suggests the model memorised details of the training reviews (**overfitting**) instead of learning the general pattern, the same effect as Section 7's tree (100% train, 60% test). Remedies: more data, a simpler model, or regularisation.

</details>

---

## 25. 🧾 Cheat Sheet

* **ML** (Samuel, 1959): computers learn patterns from data instead of being explicitly programmed. **Mitchell:** improves at task T, measured by P, with experience E.
* **Conventional:** data + rules → output. **ML:** data + outputs → rules (the model).
* **Use ML** when data are high-dimensional or rules are hard to define; **avoid** it when rules are simple (cost!).
* **Algorithm** = steps (theory); **model** = trained algorithm with learned parameters; **code** = the implementation. E.g. linear regression (algorithm) on the five reviews → votes ≈ 2.74 × words − 7.59 (model).
* Everything → **numbers / vectors** before learning (features by hand, or learned embeddings).
* **Two phases:** train → test on unseen data. Training accuracy alone proves nothing.
* **Paradigms:** supervised (labels) · unsupervised (no labels) · semi-supervised (few labels) · self-supervised (labels cut from the data) · RL (rewards from an environment) · generative · transfer · active · meta · multimodal · continual.
* **Choose the paradigm by the problem statement**; trade-offs include cost, labels, latency, memory.
* **Pipeline:** collect → clean / pre-process → model → evaluate → deploy (→ monitor drift).
* **ChatGPT:** self-supervised pre-training → supervised fine-tuning → RLHF.
* **Objectives:** supervised = ERM $`\min \frac{1}{n}\sum \ell(f(x_i), y_i)`$; k-means = min within-cluster SSE; semi-supervised = labelled loss + graph smoothness; SSL = supervised loss on a pretext task (next/masked token, InfoNCE); RL = max $`\mathbb{E}[G_0]`$.
* **RL:** MDP $`(\mathcal{S}, \mathcal{A}, P, R, \gamma)`$; $`G_t = r_{t+1} + \gamma G_{t+1}`$; Bellman $`V^{\pi} = R^{\pi} + \gamma P^{\pi}V^{\pi}`$; Q-learning moves Q towards $`r + \gamma\max_{a'}Q(s',a')`$.
* **Inductive bias** picks among hypotheses that fit equally well; **NFL**: averaged over all possible yes/no problems, every learner scores 50% off the training set.
* **ML vs rules:** compare build + run + error costs; labelling 1 lakh items at 30 s × 3 annotators ≈ 2,500 hours.
* **Drift:** covariate $`P(X)`$, prior $`P(Y)`$, concept $`P(Y \mid X)`$. **PSI** $`= \sum (a_i - e_i)\ln(a_i/e_i)`$ (< 0.1 ok, 0.1–0.25 watch, > 0.25 act); **KS** $`D = \sup \lvert F_1 - F_2\rvert`$. Input monitors cannot see concept drift.

**50–100 word class summary (template):**
> Today we learned that machine learning lets a computer discover rules from data rather than having humans hand-code them. ML is useful when data is high-dimensional and rules are hard to define (e.g., review sentiment), but unnecessary for simple threshold problems. Models work in two phases: training and testing on unseen data. We surveyed learning paradigms (supervised, unsupervised, semi-supervised, self-supervised and reinforcement learning), chosen by the problem statement and label availability, and saw the ML pipeline: collection, cleaning, modelling, evaluation, deployment.

---

## 26. 📚 Go Deeper: Curated Links

**Inside this course:** [Note 02](02-ML-Pipeline-Hands-On.md) (the slide-13 demo, train/test, fine-tuning) · [Note 03](03-Supervised-Learning-Regression.md) (regression) · [Note 04](04-Supervised-Learning-Classification.md) (classification, metrics) · [Note 05](05-Unsupervised-Learning-Clustering.md) (k-means) · [Note 07](07-Semi-Supervised-Learning.md) (label propagation) · [Note 08](08-Active-Learning.md) (active learning) · [Note 09](09-Neural-Networks-and-Self-Supervised-Learning.md) (neural networks, self-supervised datasets) · [Note 10](10-Contrastive-Learning.md) (SimCLR) · [Note 11](11-Transfer-Learning.md) (transfer, embeddings) · [Note 12](12-Transformers-Explained.md) (Transformers, GPT).

| Topic | Why read it | Link |
|---|---|---|
| ML in 15 minutes (visual) | best gentle intro: train/test, model, bias | [StatQuest: A Gentle Introduction to Machine Learning](https://www.youtube.com/watch?v=Gv9_4yMHFhI) |
| Google ML Crash Course | free, structured, interactive; covers supervised basics | [developers.google.com/machine-learning/crash-course](https://developers.google.com/machine-learning/crash-course) |
| Neural-network intuition | why "an LLM is a neural network" | [3Blue1Brown: But what is a neural network?](https://www.youtube.com/watch?v=aircAruvnKk) |
| Reinforcement learning foundations | agent, environment, reward, policy, formally | [David Silver RL Course, Lecture 1](https://www.youtube.com/watch?v=2pWv7GOvuf0) · [Sutton & Barto book (free)](http://incompleteideas.net/book/the-book-2nd.html) |
| How ChatGPT is built (SSL → SFT → RLHF) | paradigm combination explained | [Karpathy: Intro to Large Language Models (1 hr)](https://www.youtube.com/watch?v=zjkBMFhNj_g) · [Hugging Face: Illustrating RLHF](https://huggingface.co/blog/rlhf) |
| RLHF paper | research-level source | [InstructGPT (Ouyang et al., 2022)](https://arxiv.org/abs/2203.02155) |
| Embeddings / vectors for text | what "vectorised text" really means | [Jay Alammar: The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/) |
| Self-supervised / contrastive learning | the SimCLR lecture | [Lilian Weng: Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/) · [SimCLR paper](https://arxiv.org/abs/2002.05709) |
| Data / concept drift | answers the healthcare drift question in depth | [Lu et al.: Learning under Concept Drift: A Review](https://arxiv.org/abs/2004.05785) · [Google: Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) |
| Tokenisation in LLMs | the pre-processing ChatGPT does internally | [Hugging Face NLP Course: Tokenizers](https://huggingface.co/learn/nlp-course/chapter6/1) |
| MDPs and the Bellman equation | Section 13.5 in lecture form | [David Silver RL Course, Lecture 2: Markov Decision Process](https://www.youtube.com/watch?v=lfHX2hHRMVQ) |
| Self-supervised pre-training papers | sources for Sections 18.3–18.4 | [BERT (Devlin et al., 2018)](https://arxiv.org/abs/1810.04805) · [GPT-3 (Brown et al., 2020)](https://arxiv.org/abs/2005.14165) · [InfoNCE / CPC (van den Oord et al., 2018)](https://arxiv.org/abs/1807.03748) |
| RL from human preferences | the idea RLHF builds on | [Christiano et al., 2017](https://arxiv.org/abs/1706.03741) |
| Semi-supervised learning in scikit-learn | `LabelPropagation`, `LabelSpreading`, self-training | [scikit-learn: Semi-supervised learning](https://scikit-learn.org/stable/modules/semi_supervised.html) |
| KS test API | used in the notebook's drift part | [scipy.stats.ks_2samp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html) |
| Drift in a deployed clinical model | Section 18.2 source (open access) | [Wong et al., Sepsis model alerts before and during COVID-19 (JAMA Netw Open, 2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8605481/) |
| Recommendation history | Section 18.1 sources | [Netflix Prize (Wikipedia)](https://en.wikipedia.org/wiki/Netflix_Prize) · [Amazon Science: history of Amazon's recommendation algorithm](https://www.amazon.science/the-history-of-amazons-recommendation-algorithm) |
| Imbalanced fraud data to practise on | 284,807 transactions, 0.172% fraud | [Kaggle: Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |

**Course textbooks (slide 2):** Duda, Hart & Stork, *Pattern Classification* · Bishop, *PRML* (2006) · Bishop, *Neural Networks for Pattern Recognition* · Yegnanarayana, *Artificial Neural Networks* · Géron, *Hands-On ML* ([code on GitHub](https://github.com/ageron/handson-ml3)) · [scikit-learn docs](https://scikit-learn.org/stable/)

---
⬅️ [MLP Index](README.md) · ➡️ [02 · ML Pipeline Hands-On](02-ML-Pipeline-Hands-On.md)
