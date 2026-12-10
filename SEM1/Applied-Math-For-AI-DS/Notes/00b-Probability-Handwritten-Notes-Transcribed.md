# Handwritten Lecture Notes: Probability & Random Variables, Typed Transcription (pp. 1–41)

> Faithful transcription of `Class-PPT/Probability Random variables.pdf` (31 Oct – 30 Nov 2026) into Markdown + LaTeX, so it can be searched and copied. The PDF is a scan with no text layer.
>
> Lectures: **31.10.2026** (pp. 1–7: what probability is, random experiment, sample space, events, counting subsets, event space / Borel set, probability space, axioms and consequences, impossible event); **11.11.2026** (pp. 8–14: zero-probability vs impossible events, disjoint vs mutually exclusive, independence, conditional probability, prior/posterior); **16.11.2026** (pp. 15–20: Bayes' rule derivation, "late to office" example, partitions, law of total probability, Bayes' theorem, references); **21.11.2026** (pp. 21–34: random variables, examples 1–6, discrete vs continuous RVs, PMF, MCQ-score PMF plot, Bernoulli, Binomial, Geometric, equally likely, Poisson, intro to PDF); **30.11.2026** (pp. 35–41: PDF properties, Uniform, Exponential, Normal, CDF and its properties, 2nd test date 19.12.2026).
>
> Page 1 starts directly with "Probability" (dated 31.10.2026); it does not contain the end of the previous linear-algebra lecture.
>
> Content is kept as written. `[CHECK: …]` marks a suspected slip in the original; numerical checks were verified with Python (SciPy).
>
> `[CHECK: …]` items are discussed in the topic notes: pp. 1–7 in note 12, pp. 8–20 in note 13, pp. 21–32 in note 14, pp. 33–41 in note 15.
>
> The linear-algebra transcription is in [00-Handwritten-Notes-Transcribed.md](00-Handwritten-Notes-Transcribed.md); the study notes are in [README.md](README.md). This file is the raw source.


## Page 1

**31.10.2026**

**Probability:**

- Chance of an event happening in repeated expts.
- Future prediction
- Math way of measuring uncertainty
- Outcome of an activity
- Possibility of a favourable outcome from all possible outcomes
- Measure of how likely an event can occur.
- Art of quantifying uncertainty

(Page 1 starts directly with "Probability"; there is no leftover linear-algebra content on it. The list reads like answers collected from the class, in different colours.)

## Page 2

- **Random Expt:** Expt with a known set of outcomes, but what is unknown is the outcome of a specific trial apriori.

- **Sample space: $`\Omega`$** : Collection of all possible outcomes of a random expt.

**Ex: 1** R.E: Tossing a coin & Observing the face that comes up.

```math
\Omega : \{H, T\}. \;\Rightarrow\; \{\,\},\ \{H\},\ \{T\},\ \underbrace{\{H, T\}}_{\Omega}.
```

**Ex: 2** RE: Roll a six sided die & observe the face that comes up.

```math
\Omega = \{ ⚀, ⚁, ⚂, ⚃, ⚄, ⚅ \}
```
(The six faces are drawn as dot patterns 1 to 6.)

## Page 3

- Sample space must be exhaustive & Outcomes must be distinct

- **Event:** Subset of the sample space, of our interest, to which we assign a number in $`[0,1]`$ and call it the probability of the event.

```math
\Omega_1 = \{1, 2, 3, 4, 5, 6\}
```

$`A : \{1, 3, 5\}`$ $`\qquad B = \{2, 4, 6\}`$.

No. of subsets of $`\Omega_1`$ : $`2^6 = 64`$ Subsets.

| 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Y | Y | Y | Y | Y | Y |
| N | N | N | N | N | N |

(Each element is either in the subset (Y) or not (N).)

## Page 4

Listing the subsets of $`\{x_1, x_2, x_3, x_4\}`$ by binary indicator:

| $`x_1`$ | $`x_2`$ | $`x_3`$ | $`x_4`$ | subset |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | $`\{\,\}`$ |
| 0 | 0 | 0 | 1 | $`\{x_4\}`$ |
| 0 | 0 | 1 | 0 | $`\{x_3\}`$ |
| 0 | 0 | 1 | 1 | $`\{x_3, x_4\}`$ |
| 0 | 1 | 0 | 0 | $`\{x_2\}`$ |
| 0 | 1 | 0 | 1 | $`\{x_2, x_4\}`$ |
| 0 | 1 | 1 | 0 | $`\{x_2, x_3\}`$ |
| 0 | 1 | 1 | 1 | $`\{x_2, x_3, x_4\}`$ |
| 1 | 0 | 0 | 0 | $`\{x_1\}`$ |
| 1 | 0 | 0 | 1 | $`\{x_1, x_4\}`$ |
| 1 | 0 | 1 | 0 | $`\{x_1, x_3\}`$ |
| 1 | 0 | 1 | 1 | $`\{x_1, x_3, x_4\}`$ |
| 1 | 1 | 0 | 0 | $`\{x_1, x_2\}`$ |
| 1 | 1 | 0 | 1 | $`\{x_1, x_2, x_4\}`$ |
| 1 | 1 | 1 | 0 | $`\{x_1, x_2, x_3\}`$ |
| 1 | 1 | 1 | 1 | $`\{x_1, x_2, x_3, x_4\}`$ |

(Subsets colour-coded by size: 2-element sets in blue, 3-element sets in red, the full set in yellow.)

Side note: $`2^4`$. for $`x_1, x_2, \dots, x_6`$: $`2^6 = 64`$

## Page 5

Let $`\mathcal{B}`$ ($`\nearrow`$ "Checkout basket.") be a collection of subsets to which we associate probability

*[Figure: a large blob labelled $`\Omega`$ with an arrow into a box (the "basket") labelled $`\Omega`$ / $`\mathcal{B}`$ = "Event space", containing circles $`A`$, $`B`$, $`A\cup B`$, $`(A\cup B)^c`$, $`A^c`$, $`A\cap B`$, $`(A\cap B)^c`$, $`B^c`$, annotated "Subsets of our interest". An arrow labelled $`P`$ goes from the box to the interval $`[0, 1]`$ on a number line, landing at a point labelled $`p_A`$.]*

```math
P(A) = \frac{\text{No. of elements in } A}{\#\text{ of elements in } \Omega} = \frac{\text{No. of favourable outcomes}}{\text{Total no. of outcomes}}
```

$`\mathcal{B}`$ : Borel Set $`\rightarrow`$ Set of events.

$`P`$ : Function $`\quad P(A \in \mathcal{B}) = 0 \le p_A \le 1`$. $`\quad`$ ($`A`$: Event)

$`(\Omega, \mathcal{B}, P)`$ : **Probability Space.**
- $`\Omega`$ → Set of all possible outcomes
- $`\mathcal{B}`$ → collecn of events
- $`P`$ → function that maps events to the interval $`[0, 1]`$.

## Page 6

**Some Axioms of Probability:**

1. For any event $`A`$, $`P(A) \ge 0`$. $`\Rightarrow`$ Probability is non-negative
2. $`P(\Omega) = 1`$. $`\Rightarrow`$ $`\Omega`$: Event with Certainty
3. If $`A`$ & $`B`$ are disjoint $`P(A\cup B) = P(A) + P(B)`$. ($`\Rightarrow A \cap B = \emptyset`$.)

**Consequences:**

1. $`0 \le P(A) \le 1`$ for any event $`A`$.
2. $`P(A^c) = 1 - P(A)`$. $`\Rightarrow P(\emptyset) = 0`$. ($`\emptyset = \{\,\}`$.)
   - $`A \cup A^c = \Omega \Rightarrow P(\Omega) = P(A) + P(A^c) \Rightarrow P(A^c) = 1 - P(A)`$.
3. $`P(A \cup B) = P(A) + P(B) - P(A \cap B)`$

## Page 7

Prob. of nothing happening $`= 0`$.

No outcome is NEVER an outcome!

Event of no-outcome: **Impossible Event**

$`\Rightarrow \{\,\}`$ is called an impossible event.

Prob. of an impossible event $`= 0`$.

$`\Rightarrow P(\emptyset) = 0`$.

## Page 8

**11.11.2026.**

**Recall:** $`P(\emptyset) = 0`$ Impossible event.

*[Figure: a real line with shrinking intervals $`[a_1, b_1]`$, $`[a_2, b_2]`$, $`[a_3, b_3]`$, and finally $`[a_4, b_4]`$ collapsed to a single point, labelled $`a_4, a_4`$, i.e. $`[a_4, a_4]`$ (marked with a dot).]*

All impossible events have zero probability

However all zero prob. events are not impossible. (underbrace: "Rare events!")

## Page 9

- **Disjoint events:** $`A, B`$ on a Sample space.

```math
A \cap B = \emptyset \qquad P(A\cap B) = P(\emptyset) = 0
```

- **Mutually Exclusive Events:** $`A, B`$ on $`\Omega`$

```math
P(A \cap B) = 0
```

$`I_1 : (2, 3]`$, $`\quad I_2 : [3, 4)`$

*[Figure: real line $`\mathbb{R}`$ with interval $`I_1`$ from 2 (open) to 3 (closed) and $`I_2`$ from 3 (closed) to 4 (open); they share only the point 3.]*

```math
(I_1 \cap I_2) = \{3\}
```

(The interval names are written in a script that looks like "$`g_1`$, $`g_2`$"; read as $`I_1`$, $`I_2`$.)

For all practical purposes, Disjoint & M.E events are the same!

## Page 10

M.E events are a pair of events s.t occ. of one gives complete info about the non-occ. of the other.

Based on the occ. of an event, we learn/update about the non-occ. of the other. – Complete informn about the non. occ. of the other.

Two events are indep if occ. of one does not give any update about the other event $`\Rightarrow`$ No Learning

```math
P(A \cap B) = \ ?
```

## Page 11

*[Figure: a horizontal line. Left end: "M.E events", $`P(A\cap B) = 0`$, "occ. of one gives complete update about the other." Right end: "Indep Events", $`P(A\cap B) = P(A)P(B)`$, "occ. of one gives NO update about the other." The middle is braced as "Partial updates", with:]*

```math
P(A\mid B) = \frac{P(A\cap B)}{P(B)} \qquad P(B\mid A) = \frac{P(A\cap B)}{P(A)}.
```

Events that give partial update about the other.

Event $`B`$ has occured. $`\Rightarrow`$ New Sample Space $`= B`$.

*[Figure: rectangle $`\Omega`$ with two overlapping ellipses $`A`$ (orange) and $`B`$ (purple, hatched).]*

```math
P(A\mid B) = \frac{P(A\cap B)}{P(B)}
```
Prob. of $`A`$ given $`B`$.

## Page 12

```math
P(A) = \frac{\text{No. of elements in } A}{\text{No. of elements in } \Omega}
\qquad
P(A\mid B) = \frac{\;\frac{n(A\cap B)}{n(\Omega)}\;}{\frac{n(B)}{n(\Omega)}} = \frac{P(A\cap B)}{P(B)}.
```

**Conditional probabilities.**

- $`P(A\mid B) = \dfrac{P(A\cap B)}{P(B)}`$

$`P(B\mid A) = \dfrac{P(A\cap B)}{P(A)}`$

$`P(A\mid B)`$ & $`P(B\mid A)`$ : Posterior prob. / Update prob. (brace: "Prob. after the occ. of an event.")

$`P(A)`$ & $`P(B)`$ : Prior probabilities. (brace: "Are fixed once we know $`\Omega`$, & define $`A`$ & $`B`$")

## Page 13

**Revisiting indep events:** $`\Rightarrow`$ Posterior prob $`=`$ prior prob.

Occ. of one gives no update about the other.

```math
\Rightarrow\ P(A\mid B) = \frac{P(A\cap B)}{P(B)} = P(A). \qquad
P(B\mid A) = \frac{P(A\cap B)}{P(A)} = P(B)
```

```math
\boxed{P(A\cap B) = P(A)\,P(B)}
```

*[Figure: rectangle $`\Omega`$ containing ellipse $`B`$, with a small circle $`A`$ inside $`B`$.]*

Suppose if $`A`$ is a subset of $`B`$.

```math
P(B\mid A) = \frac{P(A\cap B)}{P(A)} = \frac{P(A)}{P(A)} = 1.
```

## Page 14

```math
A = A \cap \Omega. \qquad
P(A) = \frac{P(A\cap\Omega)}{1} = \frac{P(A\cap\Omega)}{P(\Omega)} = P(A\mid\Omega)
```

## Page 15

**16.11.2026**

**Recall:**

```math
P(A\mid B) = \frac{P(A\cap B)}{P(B)} \;\Rightarrow\; P(A\cap B) = P(A\mid B)\,P(B)
```
```math
P(B\mid A) = \frac{P(A\cap B)}{P(A)} \;\Rightarrow\; P(A\cap B) = P(B\mid A)\,P(A).
```
```math
\Rightarrow\ P(B\mid A)\,P(A) = P(A\mid B)\,P(B)
```
```math
\Rightarrow\ P(B\mid A) = \frac{P(A\mid B)\,P(B)}{P(A)} \qquad
P(A\mid B) = \frac{P(B\mid A)\,P(A)}{P(B)}
```

## Page 16

- $`R_1`$: Waking up late
- $`R_2`$: Early morning Breakfast issues
- $`R_3`$: Weather Issues
- $`R_4`$: Faulty Vehicle
- $`R_5`$: Forgetting official gadgets.
- $`R_6`$: Traffic
- $`R_7`$: All other reasons.

$`L`$: Event of going late to the office.

$`P(L) = \ ?`$

## Page 17

*[Figure: a rectangle ($`\Omega`$) split into vertical strips labelled $`R_0, R_1, R_2, R_3, R_4, R_5, R_6, R_7`$. An ellipse across all strips, each part hatched in a different pattern, is labelled "Event of going late. ($`L`$)".]*

```math
\hookrightarrow \Omega = \bigcup_{i=0}^{7} R_i \qquad R_i \cap R_j = \emptyset \ \text{if } i \ne j
```

$`P(L) = \ ?`$

```math
L : (L\cap R_0) \cup (L \cap R_1) \cup \dots \cup (L \cap R_7).
```

[CHECK: the figure and union start at $`R_0`$, but page 16 lists only $`R_1`$–$`R_7`$; $`R_0`$ is never defined (presumably "no particular reason / on time" or similar).]

A collection of events $`A_1, A_2 \dots A_n`$ is called a **partition** of the sample space if

```math
\bigcup_{i=1}^{n} A_i = \Omega \quad \rightarrow A_i\text{'s are COLLECTIVELY EXHAUSTIVE}
```
```math
A_i \cap A_j = \emptyset\ (=\{\,\})\quad i \ne j. \Rightarrow \text{Pairwise mutually exclusive, Disjoint}
```

## Page 18

$`P(A\cup B) = P(A) + P(B)`$ if $`A \cap B = \emptyset`$,

```math
P(L) = P\big[(L\cap R_0) \cup (L\cap R_1) \cup (L\cap R_2) \cup \dots \cup (L\cap R_7)\big]
```
(each bracketed term marked with a squiggle underneath)

```math
= P(L\cap R_0) + P(L\cap R_1) + \dots + P(L\cap R_7)
```
```math
P(L) = P(L\mid R_0)P(R_0) + P(L\mid R_1)P(R_1) + \dots + P(L\mid R_7)P(R_7).
```

```math
\boxed{P(L) = \sum_{i=1}^{n} P(L\mid R_i)\,P(R_i)}
```
**Law of total probability; Total Prob. Theorem**

[CHECK: the boxed sum runs $`i = 1`$ to $`n`$, but the expansion just above runs over $`R_0, \dots, R_7`$; for this example the limits should be $`i = 0`$ to $`7`$ (the general form with a partition $`R_1,\dots,R_n`$ is fine).]

## Page 19

```math
P(R_6\mid L) = \frac{P(R_6 \cap L)}{P(L)} = \frac{P(L\mid R_6)\,P(R_6)}{\sum_{i=1}^{n} P(L\mid R_i)\,P(R_i)}
```

```math
\boxed{P(R_6\mid L) = \frac{P(L\mid R_6)}{\sum_{i=1}^{n} P(L\mid R_i)\,P(R_i)}\; P(R_6)}
```
**Bayes' Theorem**

(Same index-limit remark as on page 18: the partition in the example is $`R_0,\dots,R_7`$.)

## Page 20

```math
\boxed{P(R_k\mid L) = \frac{P(L\mid R_k)}{\sum_{i=1}^{n} P(L\mid R_i)\,P(R_i)}\; P(R_k).}
```
**Bayes' Theorem**

```math
\boxed{\text{Posterior} = \frac{\text{Likelihood}}{\text{Evidence}}\ \text{Prior.}}
```
**Bayes' Theorem interpretn**

References:
1. Tsitsiklis, "Introduction to Probability"
2. Yates & Goodman, "A friendly intro to probability & stochastic processes"

## Page 21

**21.11.2026.**

**Random Variables:**

$`\Rightarrow`$ Used to associate rewards with outcomes of a random expt.

*[Figure: two spinning wheels, each with 8 sectors and a pointer arrow, with a curved arrow showing rotation. Left wheel sectors labelled with prizes: "iphone Latest", "MacB", "ipad", "Apple watch", "Apple TV", "pods", "10RS CB", "BLNT". Right wheel sectors labelled $`S_1, S_2, \dots, S_8`$ clockwise.]*

(Likely meanings: "10RS CB" = ₹10 cashback; "BLNT" = "Better Luck Next Time"; "pods" = AirPods; "MacB" = MacBook.)

```math
X(\omega \in \Omega) \rightarrow \text{Reward.}
```
```math
X(\omega \in \Omega) \longmapsto \mathbb{R}. \qquad X: \text{Random Variable.}
```

## Page 22

**Ex 1:** Toss a coin Once. $`X`$ is the RV that counts the number of Heads in a single toss of a coin.

```math
\Omega : \{H, T\}. \qquad X(H) = 1, \quad X(T) = 0.
```

$`X \in \{0, 1\}`$. $`\Rightarrow`$ **Range of $`X`$** $`\rightarrow`$ Set of values $`X`$ can take

$`\therefore`$ $`X`$ is map from $`\Omega`$ to $`\mathbb{R}`$. (Function)

**Ex 2:** Toss a coin thrice. $`X`$ counts the number of $`H`$ in 3 tosses.

```math
\Omega : \{TTT,\ TTH,\ THT,\ THH,\ HTT,\ HTH,\ HHT,\ HHH\}.
```

(Annotations: $`TTT`$ and $`HHH`$ each marked $`1/8`$; arrows group $`TTH, THT, HTT`$ → $`3/8`$ and $`THH, HTH, HHT`$ → $`(3/8)`$.)

## Page 23

```math
\begin{aligned}
X(TTT) &= 0 \\
X(TTH \text{ (OR) } THT \text{ (OR) } HTT) &= 1 \\
X(HHT \text{ (OR) } HTH \text{ (OR) } THH) &= 2. \\
X(HHH) &= 3
\end{aligned}
```
(Brace on the middle two lines: "info about Sequence of H & T is lost.")

Range $`R_X : \{0, 1, 2, 3\}`$.

**Ex: 3** Roll a 6 faced dice. $`X`$ describes the face that comes up.

```math
\Omega : \{ ⚀, ⚁, ⚂, ⚃, ⚄, ⚅ \}
```

## Page 24

```math
X(⚀) = 1;\ X(⚁) = 2,\ X(⚂) = 3,\ X(⚃) = 4,\ X(⚄) = 5,\ X(⚅) = 6
```

**Ex: 4:** Write an MCQ Test with 2 question & RV describes the score one gets

Rules of the test: Every Correct ans: $`1`$; Wrong ans: $`-1`$; Unattempted: $`-2`$

```math
\Omega : \{CC, CW, CU, WC, WH, WU, UC, UW, UU\}
```
[CHECK: "$`WH`$" should be "$`WW`$" (wrong on both); the table below uses W, W.]

| Q1 | C | C | C | W | W | W | U | U | U |
|---|---|---|---|---|---|---|---|---|---|
| Q2 | C | W | U | C | W | U | C | W | U |
| Score | 2 | 0 | −1 | 0 | −2 | −3 | −1 | −3 | −4 |

**Score:**

```math
X : \{-4, -3, -2, -1, 0, 2\}.
```
```math
P(X) = \{p_{-4}, p_{-3}, p_{-2}, p_{-1}, p_0, p_2\}
```
```math
P(X) = \{1/9,\ 2/9,\ 1/9,\ 2/9,\ 2/9,\ 1/9\}.
```
(These probabilities assume all 9 outcomes equally likely; this is not stated on the page. With that assumption they are correct and sum to 1.)

## Page 25

**Ex: 5:** Wait at a traffic signal & observe the vehicles crossing the signal. $`X`$ describes the number of vehicles crossing the signal.

$`R_X : \{0, 1, \dots\}`$ $`\rightarrow`$ $`X`$ takes values from countably infinite set.

**Ex: 6:** Time that I have to wait for commencing my lecture in this class. Assume the class is supposed to begin at 9:00 am. $`X`$ describes my waiting time.

$`R_X = (0, T)`$ $`\rightarrow`$ Uncountably Inf. set. Continuum.

## Page 26

- If the random variable $`X`$ takes values from a finite set or a countably infinite set, then $`X`$ is called as a **DISCRETE RV. (DRV)**.

- Ex 1, 2, 3, 4, 5 are all DRVs

- If the RV $`X`$ takes value from an interval/continuum we call $`X`$ as a **Continuous RV (CRV)**.

## Page 27

**How do we characterize a discrete random variable?**

**Probability Mass fn: PMF.**

```math
\boxed{P(X = x_k) = p_X(x_k) = p_k} \qquad 0 \le p_k \le 1.
```

$`\Rightarrow`$ Prob. of $`X`$ taking a value $`x_k`$ from its range is equal to $`p_k`$.

**Ex:** In a single toss of a coin, with $`X`$ counting the no. of $`H`$, $`R_X = \{0, 1\}`$

```math
\begin{aligned}
P(X = 0) &= p_0 = 1 - p_1 \qquad & \text{Total prob} &= p_0 + p_1 \\
P(X = 1) &= p_1 & 1 &= p_0 + p_1
\end{aligned}
```

## Page 28

**Probability Mass fn:** Exact probability model for a Discrete Random variable.

1. $`0 \le p_k \le 1`$
2. $`\sum_k p_k = 1`$
3. $`P(A) = \sum_{x_i \in A} p(x_i)`$, where $`A`$ is an event.

**Visualizing Prob. Mass function:** Ex 4 MCQ.

*[Figure: stem plot of $`p_X(k)`$ against $`x`$, axis marked $`-5, -4, -3, -2, -1, 0, 1, 2`$. Arrows (stems) of height $`1/9`$ at $`-4`$, $`2/9`$ at $`-3`$, $`1/9`$ at $`-2`$, $`2/9`$ at $`-1`$, $`2/9`$ at $`0`$, a dot (zero) at $`1`$, and $`1/9`$ at $`2`$.]*

## Page 29

**Some Common Discrete Random Variables:**

**1. Bernoulli Random Variable:** $`X \sim \text{Bernoulli}(p)`$.

Associated with a random expt with only 2 outcomes. Models success in a single trial of a random expt.

$`\Rightarrow`$ H/T, S/F, 1/0, Y/N, T/F, O/E …

Let $`X`$ model the no. of successes in a single trial of a random expt. Let $`p`$ be the probability of success.

The PMF of $`X`$ is

```math
P(X = x) = \begin{cases} p & x = 1 \\ 1 - p & x = 0. \end{cases}
```

## Page 30

**2. Binomial Random Variable:** $`X \sim \text{Bin}(n, p)`$.

Modeling the number of successes in $`n`$ independent and identically distributed trials of a Bernoulli expt. Let $`P(S) = p`$; $`P(F) = 1 - p`$.

```math
P(X = k) = \begin{cases} {}^{n}C_k\, p^k (1-p)^{n-k} & k = 0, 1, \dots, n \\ 0 & \text{Otherwise.} \end{cases}
```

Sampling with replacement $`=`$ Indep & Identically distributed

## Page 31

**3. Geometric Random Variable:** Geometric$`(p)`$.

Models the first success in $`k^{\text{th}}`$ Bernoulli trial.

Once you get the first success, stop playing.

```math
\underbrace{P(X = k)}_{\text{First Success in } k\text{-th trial}} : \begin{cases} (1-p)^{k-1}\, p & k = 1, 2, \dots \\ 0 & \text{otherwise.} \end{cases}
```

**4. Equally likely Random Variable:**

Probability of every outcome is the same as the probability of every other outcome.

```math
R_X : \{x_1, x_2, \dots, x_N\} \qquad P(X = x_i) = \frac{1}{N} \quad \text{for all } i = 1 \dots N.
```

## Page 32

**5.** Model the number of arrivals in a given interval. The arrivals must be indep. of each other.

```math
\underbrace{P(X = r)}_{r \text{ number of arrivals in a given time interval}} = e^{-\lambda} \frac{\lambda^r}{r!} \qquad r = 0, 1, \dots
```

$`\lambda`$: Average arrival rate

[CHECK: in this PMF $`\lambda`$ is the average **number** of arrivals in the given interval (rate × interval length), not the rate per unit time; the two coincide only for an interval of unit length.]

This random variable is called the **Poisson random variable**.

## Page 33

- **Continuous Random Variable (CRV).**

$`I : (1, 2)`$

$`P(1.2973125) = 0`$. $`\Rightarrow`$ No probability Mass fn.

We associate a CRV with a probability density fn (PDF) which is nothing but the probability per unit length. The PDF of the CRV $`X`$ is denoted by $`f_X(x)`$.

```math
P(x - \Delta x \le X \le x + \Delta x) = \int_{x-\Delta x}^{x+\Delta x} f_X(x)\, dx.
```
[CHECK: the integration variable is the same letter $`x`$ as the limits; strictly it should be a dummy variable, e.g. $`\int_{x-\Delta x}^{x+\Delta x} f_X(t)\,dt`$. The value is unchanged.]

## Page 34

$`\Rightarrow`$ Probability of a RV in an interval $`(x_1, x_2)`$ is the area under $`f_X(x)`$ in that interval $`(x_1, x_2)`$.

*[Figure 1: a wavy density curve $`f_X(x)`$; a thin shaded strip of width $`dx`$ around the point $`a`$, from $`a - \Delta x`$ to $`a + \Delta x`$.]*

*[Figure 2: the same kind of curve with the region between $`x_1`$ and $`x_2`$ shaded orange, labelled "Area gives the probability".]*

```math
P(x_1 \le X \le x_2) = \int_{x_1}^{x_2} f_X(x)\, dx
```

## Page 35

**30.11.2026.**

- **Probability Density fn: PDF.**

```math
f_X(x) \ge 0 \qquad P(a \le X \le b) = \int_a^b f_X(x)\, dx
```

- **Properties of PDF:** $`f_X(x)`$

(i) $`f_X(x) \ge 0`$

(ii) $`\int_{-\infty}^{\infty} f_X(x)\, dx = 1`$ $`\Rightarrow`$ Area under the probability density curve $`= 1`$

(iii) For any event $`A`$, $`P(A) = \int_{I \in A} f_X(x)\, dx`$, where $`I`$ is the interval corresp. to event $`A`$.

## Page 36

(iv) This is an exact probability model for a CRV.

- **Some common CRVs.**

**1. Uniform RV:** $`X \sim U(a, b)`$.

*[Figure: rectangle of constant height $`f_X(x)`$ from $`a`$ to $`b`$ on the $`x`$-axis.]*

$`f_X(x)`$ for $`X \sim U(a, b)`$.

Area of $`\square`$ $`= f_X(x)\,(b - a) = 1`$

```math
\Rightarrow f_X(x) = \begin{cases} \dfrac{1}{b-a} & a < x \le b \\ 0 & \text{otherwise.} \end{cases}
```

## Page 37

**2) Exponential distribution:** $`X \sim \text{Exp}(\lambda)`$.

*[Figure: $`f_X(x)`$ starting at a positive value at $`x = 0`$ and decaying towards the $`x`$-axis.]*

```math
f_X(x) = \begin{cases} \lambda e^{-\lambda x} & x \ge 0 \\ 0 & \text{otherwise.} \end{cases}
```
$`\lambda`$: Average ral. *(handwriting reads "ral.": "rate" or "val.")*

[CHECK: $`\lambda`$ is the average **rate** (the label may be a cut-off "rate"); the average **value** of $`X \sim \text{Exp}(\lambda)`$ is $`1/\lambda`$, not $`\lambda`$ (e.g. $`\lambda = 2`$ gives mean $`0.5`$).]

**3. Normal Distribn:** $`X \sim \mathcal{N}(\mu, \sigma^2)`$

$`\mu`$: Scale parameter

$`\sigma^2`$: Shape parameter $`\rightarrow`$ Spread of the RV.

[CHECK: $`\mu`$ is usually called the **location** parameter (it shifts the centre) and $`\sigma`$ the **scale** parameter (spread); the normal family has no separate shape parameter.]

## Page 38

```math
f_X(x) = \frac{1}{\sigma\sqrt{2\pi}}\, e^{-\frac{(x-\mu)^2}{2\sigma^2}} \qquad -\infty < x < \infty.
```

*[Figure: bell curve $`f_X(x)`$ centred at $`\mu`$, with dashed vertical lines at $`\mu \pm \sigma`$, $`\mu \pm 2\sigma`$, $`\mu \pm 3\sigma`$; the axis runs from $`-\infty`$ to $`\infty`$. The tails beyond $`\mu - 3\sigma`$ and $`\mu + 3\sigma`$ are each labelled "10%", with the right tail hatched.]*

[CHECK: the area beyond $`\mu + 3\sigma`$ (or below $`\mu - 3\sigma`$) is about $`0.135\%`$, not $`10\%`$. A $`10\%`$ tail starts at about $`\mu + 1.28\sigma`$. Even the tail beyond $`\mu + \sigma`$ is only about $`15.9\%`$.]

**2nd Test Date:** **19.12.2026.** (boxed)

## Page 39

- $`P(X \le a) \Rightarrow`$

```math
F_X(a) = \begin{cases} \displaystyle\sum_{x_i \le a} p_X(x_i) & \text{DRV} \\[2ex] \displaystyle\int_{-\infty}^{a} f_X(x)\, dx & \text{CRV.} \end{cases}
```

$`F_X(a) = P(X \le a)`$ — **Cumulative Distribn fn. CDF.** Common to both CRV & DRV.

*[Figure: density curve $`f_X(x)`$ with the whole area from $`-\infty`$ up to $`x = a`$ shaded orange.]*

- In DRV:

```math
F_X(x_{i+1}) - F_X(x_i) = P(X \le x_{i+1}) - P(X \le x_i) = \text{PMF}.
```
(For consecutive points of the range, this difference is $`p_X(x_{i+1})`$.)

## Page 40

In CRV: $`\dfrac{d}{dx} F_X(x) = f_X(x)`$.

- $`F_X(-\infty) = P(X \le -\infty) = 0`$.
- $`F_X(\infty) = P(X \le \infty) = 1`$
- $`P(a < X \le b)`$

*[Figure: density plot, vertical axis labelled $`F_X(x)`$ [CHECK: should be the PDF $`f_X(x)`$; the areas under it are the CDF values]; the area up to $`a`$ hatched in purple, labelled $`F_X(a)`$; the area up to $`b`$ shaded green, labelled $`F_X(b)`$; the strip between $`a`$ and $`b`$ outlined in orange.]*

```math
\begin{aligned}
X \le b &= (X \le a) \cup (a < X \le b) \\
P(X \le b) &= P\big((X \le a) \cup (a < X \le b)\big) \\
P(X \le b) &= P(X \le a) + P(a < X \le b) \\
F_X(b) &= F_X(a) + P(a < X \le b) \\
\Rightarrow P(a < X \le b) &= F_X(b) - F_X(a).
\end{aligned}
```

## Page 41

- $`F_X(x) = P(X \le x)`$ : Non decreasing function.

CDF is yet another probability Model.

1. Any sequence of non-negative real numbers can be a valid probability mass fn if the sequence elements add to 1

2. Similarly any continuous function $`f(x)`$ s.t $`f(x) \ge 0`$ and $`\int_{-\infty}^{\infty} f(x) = 1`$ is a valid probability density fn.

[CHECK: the integral is written without $`dx`$; it should read $`\int_{-\infty}^{\infty} f(x)\,dx = 1`$. Also, a density need not be continuous (e.g. the uniform PDF on page 36 has jumps); non-negative and integrating to 1 is enough.]
