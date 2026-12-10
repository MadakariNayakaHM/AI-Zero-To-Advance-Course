# 14 · Random Variables, the PMF & Discrete Distributions

> **Course:** Applied Mathematics for Data Science & AI · Dr. Arulalan Rajan
>
> **Lecture:** 21 November 2026
>
> **Sources:** handwritten notes `Probability Random variables.pdf`, pp. 21–32 ([typed transcription](00b-Probability-Handwritten-Notes-Transcribed.md#page-21)). The same lecture continues on pp. 33–34 with continuous random variables and the PDF; those pages are covered in [Note 15](15-Continuous-Random-Variables-PDF-CDF.md).
>
> **Builds on:** [Note 12](12-Probability-Foundations-Sample-Spaces-Axioms.md) (random experiment, sample space $`\Omega`$, events, the axioms of probability) and [Note 13](13-Conditional-Probability-Independence-Bayes.md) (conditional probability, independence, Bayes' theorem).
>
> **Figures:** [`code/figures_14.py`](code/figures_14.py). Every number in this note was checked in Python (NumPy, SciPy); every code block was run and its printed output is shown exactly.
>
> **Level:** 🟢 Basic → 🟡 Intermediate → 🔴 Advanced. 🔴 sections go beyond what was written on the board: they explain ideas the board uses without explaining (the "average" in the Poisson formula, where the Binomial formula comes from, sampling without replacement).

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [What Is a Random Variable? The Prize Wheel](#2-what-is-a-random-variable-the-prize-wheel-)
3. [Ex 1: One Coin Toss, and the Range of X](#3-ex-1-one-coin-toss-and-the-range-of-x-)
4. [Ex 2: Three Tosses, Counting Heads](#4-ex-2-three-tosses-counting-heads-)
5. [Ex 3: Rolling a Die](#5-ex-3-rolling-a-die-)
6. [Ex 4: The Two-Question MCQ Test](#6-ex-4-the-two-question-mcq-test-)
7. [Ex 5 and Ex 6: Counting Cars, Waiting for Class](#7-ex-5-and-ex-6-counting-cars-waiting-for-class-)
8. [Discrete vs Continuous Random Variables](#8-discrete-vs-continuous-random-variables-)
9. [The Probability Mass Function (PMF)](#9-the-probability-mass-function-pmf-)
10. [Visualising a PMF: the Stem Plot](#10-visualising-a-pmf-the-stem-plot-)
11. [Mean and Variance of a Discrete RV](#11-mean-and-variance-of-a-discrete-rv-)
12. [Bernoulli](#12-bernoulli-)
13. [Binomial](#13-binomial-)
14. [Sampling With and Without Replacement](#14-sampling-with-and-without-replacement-)
15. [Geometric](#15-geometric-)
16. [Equally Likely (Discrete Uniform)](#16-equally-likely-discrete-uniform-)
17. [Poisson](#17-poisson-)
18. [Where the Poisson Formula Comes From](#18-where-the-poisson-formula-comes-from-)
19. [Choosing the Right Distribution](#19-choosing-the-right-distribution-)
20. [Bridge to Continuous Random Variables](#20-bridge-to-continuous-random-variables-)
21. [Real-World Case Studies](#21--real-world-case-studies)
22. [Code Walkthrough](#22--code-walkthrough)
23. [Professor Emphasised](#23--professor-emphasised)
24. [Clarifications to the Board](#24-️-clarifications-to-the-board)
25. [Common Confusions](#25-️-common-confusions)
26. [Practice Problems](#26--practice-problems)
27. [Cheat Sheet](#27--cheat-sheet)
28. [Go Deeper](#28--go-deeper-curated-links)

---

## 1. Big Picture

Up to now ([Notes 12](12-Probability-Foundations-Sample-Spaces-Axioms.md)–[13](13-Conditional-Probability-Independence-Bayes.md)) probability was about **events**: "the die shows an even number", "I am late to office". Events are sets of outcomes, and working with sets gets clumsy fast. Most questions we actually care about are about **numbers**: *how many* heads, *what* score, *how many* cars, *how long* a wait.

A **random variable** is the bridge. It attaches a number to every outcome of an experiment. Once outcomes are numbers we can draw them on an axis, add them, average them, and describe the whole experiment with one function: the **probability mass function (PMF)**. A handful of PMFs turn up again and again, so they have names: Bernoulli, Binomial, Geometric, equally likely (uniform), Poisson.

```mermaid
flowchart LR
    A["Random experiment<br/>outcomes ω in Ω"] --> B["Random variable X<br/>ω → a number"]
    B --> C["Range R_X<br/>values X can take"]
    C --> D{"Range countable?"}
    D -- "yes" --> E["Discrete RV<br/>described by a PMF"]
    D -- "no, an interval" --> F["Continuous RV<br/>described by a PDF (Note 15)"]
    E --> G["Named PMFs<br/>Bernoulli, Binomial,<br/>Geometric, Uniform, Poisson"]
```

Why a data scientist cares:

| Idea from today | Where it shows up |
|---|---|
| Random variable | every feature and every label in a dataset is one: "number of purchases", "clicked or not" |
| PMF | a classifier's output (spam 0.92 / not spam 0.08) *is* a PMF over the classes |
| Bernoulli | binary labels; logistic regression; dropout masks in neural networks |
| Binomial | A/B testing (how many of 1000 visitors converted?) |
| Geometric | number of attempts until a success: retries, sales calls, levels in a game |
| Poisson | counts per time window: website hits, server requests, calls, typos per page |

---

## 2. What Is a Random Variable? The Prize Wheel 🟢

**Board, p. 21.** "Random variables are used to associate rewards with outcomes of a random experiment." The board drew two spinning wheels with 8 sectors each:

* the first with prizes: iPhone (latest), MacBook, iPad, Apple Watch, Apple TV, AirPods, ₹10 cashback, "Better Luck Next Time";
* the second with the same 8 sectors named $`S_1, S_2, \dots, S_8`$.

**Intuition.** Spinning the wheel is the random experiment. The *outcome* is which sector the pointer stops on. But the shop doesn't care about "sector 5"; it cares about *what it costs them*. So it writes a **price tag** on each sector. That price tag rule is the random variable: a fixed rule that turns each outcome into a number.

Everyday analogy: in cricket, the outcome of a ball can be "edged to slip and dropped, batters ran twice". The scorer doesn't record the story; they record **2**. The scorer's rule "story of the ball → runs" is a random variable.

**Definition.** A random variable $`X`$ on a sample space $`\Omega`$ is a function

```math
X : \Omega \to \mathbb{R}, \qquad \omega \mapsto X(\omega).
```

* $`\Omega`$ (omega) is the sample space: the set of all outcomes ([Note 12](12-Probability-Foundations-Sample-Spaces-Axioms.md#4-the-sample-space-)).
* $`\omega`$ (small omega) is one outcome, an element of $`\Omega`$.
* $`\mathbb{R}`$ is the set of real numbers.
* $`X(\omega)`$ is the number attached to the outcome $`\omega`$.

The board wrote exactly this: $`X(\omega\in\Omega)\to\text{Reward}`$, then $`X(\omega\in\Omega)\mapsto\mathbb{R}`$.

> 💡 **The name is misleading.** A random variable is **not random** (the rule is fixed) and **not a variable** (it is a function). The randomness is in *which outcome* happens; once the outcome is known, $`X`$ is just a lookup.

**Notation used from now on.**

| Symbol | Meaning |
|---|---|
| $`X, Y, Z`$ (capital) | the random variable itself: the rule |
| $`x, y, k, r`$ (small) | a particular value it can take |
| $`\{X = x\}`$ | the **event** "X came out as x" = the set of outcomes $`\{\omega : X(\omega) = x\}`$ |
| $`P(X = x)`$ | the probability of that event |

**Worked example (wheel).** Assume the 8 sectors are equally likely, so each has probability $`\tfrac18`$. Many random variables can live on the same wheel:

* $`X`$ = 1 if the prize is an Apple product, 0 otherwise. Six sectors (iPhone, MacBook, iPad, Watch, TV, AirPods) give 1, two give 0. So $`P(X = 1) = \tfrac68 = \tfrac34`$ and $`P(X = 0) = \tfrac14`$.
* $`Y`$ = cashback in rupees: $`Y = 10`$ on the cashback sector and $`Y = 0`$ on the other seven. So $`P(Y = 10) = \tfrac18`$, $`P(Y = 0) = \tfrac78`$.

Same experiment, same $`\Omega`$, two different questions, two different random variables.

---

## 3. Ex 1: One Coin Toss, and the Range of X 🟢

**Board, p. 22.** Toss a coin once. $`X`$ counts the number of heads.

```math
\Omega = \{H, T\}, \qquad X(H) = 1, \quad X(T) = 0.
```

So $`X \in \{0, 1\}`$.

**Range.** The **range** of $`X`$, written $`R_X`$, is the set of values $`X`$ can take. Here $`R_X = \{0, 1\}`$.

The board concluded: "$`\therefore X`$ is a map from $`\Omega`$ to $`\mathbb{R}`$ (function)." Each outcome is sent to exactly one number. A function may send several outcomes to the same number (next example), but never one outcome to two numbers.

---

## 4. Ex 2: Three Tosses, Counting Heads 🟢

**Board, pp. 22–23.** Toss a coin three times; $`X`$ counts the heads.

```math
\Omega = \{TTT,\ TTH,\ THT,\ THH,\ HTT,\ HTH,\ HHT,\ HHH\}
```

There are $`2^3 = 8`$ equally likely outcomes, each with probability $`\tfrac18`$ (fair coin, tosses independent: [Note 13](13-Conditional-Probability-Independence-Bayes.md#8-independent-events-)).

| Outcomes $`\omega`$ | $`X(\omega)`$ | $`P(X = x)`$ |
|---|:-:|:-:|
| TTT | 0 | 1/8 |
| TTH, THT, HTT | 1 | 3/8 |
| THH, HTH, HHT | 2 | 3/8 |
| HHH | 3 | 1/8 |

Range: $`R_X = \{0, 1, 2, 3\}`$. Check: $`\tfrac18 + \tfrac38 + \tfrac38 + \tfrac18 = 1`$.

**How the 3/8 arises, step by step.** The event $`\{X = 1\}`$ is the set $`\{TTH, THT, HTT\}`$. These three outcomes are disjoint, so by the addition axiom ([Note 12](12-Probability-Foundations-Sample-Spaces-Axioms.md#11-the-three-axioms-)) $`P(X = 1) = \tfrac18 + \tfrac18 + \tfrac18 = \tfrac38`$. In words: **the probability that $`X`$ equals a value is the total probability of all outcomes that map to it.**

**Board remark: "info about sequence of H & T is lost."** Three different outcomes all give $`X = 1`$. Knowing $`X = 1`$, you can't tell which toss was the head. A random variable usually **compresses** the outcome, keeping only what we care about. That is a feature, not a bug: the count is all we need for most questions, and it is far easier to work with than 8 strings.

---

## 5. Ex 3: Rolling a Die 🟢

**Board, pp. 23–24.** Roll a six-faced die; $`X`$ is the face that comes up.

```math
X(\text{⚀}) = 1,\ X(\text{⚁}) = 2,\ X(\text{⚂}) = 3,\ X(\text{⚃}) = 4,\ X(\text{⚄}) = 5,\ X(\text{⚅}) = 6.
```

Here the outcome is a *picture* (the dots) and $`X`$ turns it into the matching number. Nothing is lost: each face gets its own number (the map is one-to-one). $`R_X = \{1, 2, 3, 4, 5, 6\}`$ and, for a fair die, $`P(X = k) = \tfrac16`$ for each $`k`$.

---

## 6. Ex 4: The Two-Question MCQ Test 🟡

**Board, p. 24.** An MCQ test has 2 questions. $`X`$ is the score. Marking scheme:

| Answer | Marks |
|---|:-:|
| Correct (C) | +1 |
| Wrong (W) | −1 |
| Unattempted (U) | −2 |

Each question can end up C, W or U, so there are $`3 \times 3 = 9`$ outcomes:

```math
\Omega = \{CC, CW, CU, WC, WW, WU, UC, UW, UU\}
```

(The board writes "WH" for the fifth outcome; it means WW. See §24.)

**Step 1: apply the rule to every outcome.** Score = marks for Q1 + marks for Q2.

| Q1 | C | C | C | W | W | W | U | U | U |
|---|---|---|---|---|---|---|---|---|---|
| Q2 | C | W | U | C | W | U | C | W | U |
| Score | 2 | 0 | −1 | 0 | −2 | −3 | −1 | −3 | −4 |

**Step 2: collect the range.** $`R_X = \{-4, -3, -2, -1, 0, 2\}`$. A score of 1 is impossible: each question gives +1, −1 or −2, and no two of these add to 1 (with a 0-mark option, +1 and 0 would; see P6).

**Step 3: assign probabilities.** The board first names one probability per value, with the score as the subscript: $`P(X) = \{p_{-4}, p_{-3}, p_{-2}, p_{-1}, p_0, p_2\}`$. It then gives their values, $`P(X) = \{\tfrac19, \tfrac29, \tfrac19, \tfrac29, \tfrac29, \tfrac19\}`$. This silently **assumes all 9 outcomes are equally likely** (each $`\tfrac19`$), as if a student picks C, W or U for each question at random with equal chance. Under that assumption, count the outcomes for each score:

| Score $`x`$ | Outcomes | Count | $`P(X = x)`$ |
|:-:|---|:-:|:-:|
| −4 | UU | 1 | 1/9 |
| −3 | WU, UW | 2 | 2/9 |
| −2 | WW | 1 | 1/9 |
| −1 | CU, UC | 2 | 2/9 |
| 0 | CW, WC | 2 | 2/9 |
| 2 | CC | 1 | 1/9 |

Total: $`\tfrac{1+2+1+2+2+1}{9} = 1`$ ✓.

**Why the assumption matters.** A real student is not a three-sided die. If a prepared student gets each question right with probability 0.6, wrong 0.3 and leaves it 0.1 (independently), the same table gives a very different PMF: P(score 2) = 0.36 instead of 0.11 (worked out in P21). The *random variable* (the scoring rule) is the same; the *probabilities* depend on the student.

---

## 7. Ex 5 and Ex 6: Counting Cars, Waiting for Class 🟢

**Ex 5 (board, p. 25).** Stand at a traffic signal and count the vehicles crossing. $`R_X = \{0, 1, 2, \dots\}`$.

There is no largest possible count, so the range is **infinite**, but you can still **list** it: first value 0, second 1, third 2, and so on. A set you can list in this way (even if the list never ends) is called **countably infinite**.

**Ex 6 (board, p. 25).** The class is supposed to start at 9:00 am. $`X`$ is how long the instructor waits before starting. $`R_X = (0, T)`$, where $`T`$ is the longest possible wait.

Now the range is an **interval** of the real line: between any two possible waits (say 1.2 min and 1.3 min) there are infinitely many others (1.25, 1.251, …). You cannot list them all, even in a never-ending list. The board calls this an **uncountably infinite set**, a **continuum**.

> 💡 **The test:** can you write the possible values as a list "1st, 2nd, 3rd, …"? Counts (0, 1, 2, …) yes. Times, lengths, weights, temperatures: no.

---

## 8. Discrete vs Continuous Random Variables 🟢

**Board, p. 26.**

* If $`X`$ takes values from a **finite** set or a **countably infinite** set, $`X`$ is a **discrete random variable (DRV)**. Ex 1–5 are all discrete.
* If $`X`$ takes values from an **interval / continuum**, $`X`$ is a **continuous random variable (CRV)**. Ex 6 is continuous.

| | Discrete | Continuous |
|---|---|---|
| Range | finite list, or endless list | an interval of real numbers |
| Typical question | "how many?" | "how much? how long?" |
| Examples | heads in 3 tosses; MCQ score; cars at a signal; customers per hour | waiting time; height; temperature; stock price change |
| Described by | **PMF** $`p_X(x)`$ (this note) | **PDF** $`f_X(x)`$ ([Note 15](15-Continuous-Random-Variables-PDF-CDF.md)) |
| $`P(X = \text{one exact value})`$ | can be positive | always 0 |

**Careful: "infinite" does not mean "continuous".** Ex 5 has infinitely many possible values, yet it is discrete, because they can be listed.

---

## 9. The Probability Mass Function (PMF) 🟢

**Board, pp. 27–28.** "How do we characterise a discrete random variable?" Answer: by listing, for each value it can take, how likely that value is.

**Intuition.** Picture 1 kg of sand (the total probability, 1). A PMF says how to pile it at a few points on the number line: so much on 0, so much on 1, and so on. "Mass" is literal: the probability is concentrated at points, like weights on a rod.

**Definition (boxed on the board).**

```math
\boxed{P(X = x_k) = p_X(x_k) = p_k}, \qquad 0 \le p_k \le 1.
```

* $`x_k`$ is the $`k`$-th value in the range $`R_X`$.
* $`p_X`$ is the PMF; the subscript $`X`$ names which random variable it belongs to (useful when there are several, e.g. $`p_X`$ and $`p_Y`$).
* $`p_k`$ is short for $`p_X(x_k)`$.

"The probability of $`X`$ taking a value $`x_k`$ from its range is $`p_k`$."

**Board example (p. 27).** One coin toss, $`X`$ = number of heads, $`R_X = \{0, 1\}`$:

```math
P(X = 0) = p_0 = 1 - p_1, \qquad P(X = 1) = p_1, \qquad p_0 + p_1 = 1.
```

The coin need not be fair: all the board says is that the two probabilities add to 1.

**The three properties (p. 28).** A PMF is "the exact probability model for a discrete random variable", and it must satisfy:

1. $`0 \le p_k \le 1`$ for every $`k`$: a probability is never negative (axiom 1) and never more than 1 (a consequence of the axioms; [Note 12](12-Probability-Foundations-Sample-Spaces-Axioms.md#12-consequences-of-the-axioms-with-proofs-)).
2. $`\sum_k p_k = 1`$: the values in $`R_X`$ cover every outcome exactly once, so their probabilities add to $`P(\Omega) = 1`$.
3. $`P(A) = \sum_{x_i\in A} p(x_i)`$ for any event $`A`$ (a set of values): to get the probability of a set of values, add up their masses.

**Worked example (property 3).** In the MCQ test, what is the probability of a **negative** score? The event is $`A = \{-4, -3, -2, -1\}`$:

```math
P(X < 0) = \tfrac19 + \tfrac29 + \tfrac19 + \tfrac29 = \tfrac69 = \tfrac23.
```

So a random guesser ends up below zero two times in three.

**Worked example (checking a PMF).** Is $`p(k) = ck`$ for $`k = 1, 2, 3, 4`$ a valid PMF, and for which $`c`$? Property 2: $`c(1+2+3+4) = 10c = 1`$, so $`c = \tfrac{1}{10}`$. Property 1 then holds: the values are 0.1, 0.2, 0.3, 0.4.

---

## 10. Visualising a PMF: the Stem Plot 🟢

**Board, p. 28.** The MCQ PMF drawn as vertical arrows ("stems") at each value, with height equal to the probability, and a dot on the axis at $`x = 1`$ to show that score 1 has probability 0.

![Stem plot of the MCQ score PMF](images/14_mcq_pmf.png)

**Why stems and not bars or a curve?** The probability sits **only at** the listed values; between them (e.g. at score 0.5) there is nothing. A stem plot shows exactly this. A smooth curve would wrongly suggest values in between.

---

## 11. Mean and Variance of a Discrete RV 🔴

The board uses the word "average" for the Poisson parameter (p. 32) without defining it. Here is the definition, because the named distributions in §12–17 are usually described by their mean.

**Intuition.** If you repeated the experiment many times and averaged the values of $`X`$, what would you get? Each value $`x`$ turns up a fraction $`p_X(x)`$ of the time, so the long-run average is the probability-weighted sum. It is the **balance point** of the sand piles of §9.

**Definitions.**

```math
E[X] = \mu = \sum_{x \in R_X} x\, p_X(x), \qquad \operatorname{Var}(X) = \sigma^2 = \sum_{x} (x - \mu)^2 p_X(x) = E[X^2] - \mu^2.
```

* $`E[X]`$, "the expected value of $`X`$", also written $`\mu`$ (mu): the mean.
* $`\operatorname{Var}(X)`$, written $`\sigma^2`$ (sigma squared): the average squared distance from the mean. It measures spread.
* $`\sigma = \sqrt{\operatorname{Var}(X)}`$: the standard deviation, in the same units as $`X`$.

**Worked example: the MCQ score.**

```math
E[X] = \tfrac{(-4)(1) + (-3)(2) + (-2)(1) + (-1)(2) + 0(2) + 2(1)}{9} = \tfrac{-4 - 6 - 2 - 2 + 0 + 2}{9} = \tfrac{-12}{9} = -\tfrac43.
```

```math
E[X^2] = \tfrac{16(1) + 9(2) + 4(1) + 1(2) + 0(2) + 4(1)}{9} = \tfrac{44}{9}, \qquad \operatorname{Var}(X) = \tfrac{44}{9} - \tfrac{16}{9} = \tfrac{28}{9} \approx 3.11.
```

A random guesser averages −1.33 marks over the two questions. The harsh −2 for leaving a question blank is what drags the average down: with 0 marks for blanks the same random student averages exactly 0 (P6).

> Note: the mean need not be a possible value. −4/3 is not a score anyone can get, just as the average family has 2.3 children.

---

## 12. Bernoulli 🟢

**Board, p. 29.** $`X \sim \text{Bernoulli}(p)`$ (read "$`X`$ is distributed as Bernoulli with parameter $`p`$").

**Intuition.** One try at something that either works or doesn't. Any experiment with **only 2 outcomes**: H/T, success/failure, 1/0, yes/no, true/false, odd/even. Label one of them "success" and let $`X`$ count successes in a **single** trial, so $`X`$ is 1 or 0. $`p`$ is the probability of success.

```math
P(X = x) = \begin{cases} p & x = 1 \\ 1 - p & x = 0 \end{cases}
```

Compact form (one line, often used in ML): $`P(X = x) = p^x (1-p)^{1-x}`$ for $`x \in \{0, 1\}`$. Put $`x = 1`$: $`p`$. Put $`x = 0`$: $`1 - p`$.

| | Formula | $`p = 0.3`$ |
|---|---|:-:|
| Mean | $`p`$ | 0.3 |
| Variance | $`p(1-p)`$ | 0.21 |

The Apple-prize indicator on the wheel (§2) is Bernoulli(3/4). The coin of Ex 1 is Bernoulli($`p_1`$).

**Where it's used.** A binary label (fraud or not, spam or not). Logistic regression outputs $`p`$ and treats the label as Bernoulli($`p`$); its loss, binary cross-entropy, is $`-\log`$ of the compact form above.

---

## 13. Binomial 🟡

**Board, p. 30.** $`X \sim \text{Bin}(n, p)`$: the number of successes in $`n`$ **independent and identically distributed (i.i.d.)** Bernoulli trials, with $`P(S) = p`$, $`P(F) = 1 - p`$.

* **Independent:** the result of one trial doesn't change the chances of any other ([Note 13](13-Conditional-Probability-Independence-Bayes.md#8-independent-events-)).
* **Identically distributed:** every trial has the same success probability $`p`$.

```math
P(X = k) = \begin{cases} \binom{n}{k} p^k (1-p)^{n-k} & k = 0, 1, \dots, n \\ 0 & \text{otherwise} \end{cases}
```

$`\binom{n}{k}`$ (the board writes $`{}^nC_k`$), "n choose k", $`= \frac{n!}{k!(n-k)!}`$: the number of ways to choose which $`k`$ of the $`n`$ trials are the successes.

**Where the formula comes from (🔴, three pieces).** Take $`n = 3`$, $`k = 2`$:

1. One particular sequence with 2 successes, say S S F, has probability $`p \cdot p \cdot (1-p) = p^2(1-p)^1`$ (independence lets us multiply).
2. Every sequence with exactly 2 S's has this **same** probability, just multiplied in a different order: S F S, F S S.
3. There are $`\binom32 = 3`$ such sequences, and they are disjoint, so add: $`3p^2(1-p)`$.

In general: (number of arrangements) × (probability of each) $`= \binom{n}{k}p^k(1-p)^{n-k}`$.

**Check against Ex 2.** Three fair tosses is Bin(3, ½): $`P(X = k) = \binom3k \tfrac18`$, giving $`\tfrac18, \tfrac38, \tfrac38, \tfrac18`$: exactly the table in §4.

**Worked example.** A student guesses all 10 questions of a 4-option MCQ, so each answer is right with $`p = 0.25`$. Probability of exactly 3 right:

```math
\binom{10}{3}(0.25)^3(0.75)^7 = 120 \times 0.015625 \times 0.13348 = 0.2503.
```

Probability of 5 or more right (pass mark): $`\sum_{k=5}^{10}\binom{10}{k}0.25^k0.75^{10-k} = 0.0781`$. Guessing passes less than 8% of the time.

| | Formula | $`n = 10, p = 0.3`$ |
|---|---|:-:|
| Mean | $`np`$ | 3 |
| Variance | $`np(1-p)`$ | 2.1 |

The mean $`np`$ is common sense: 10 tries at 30% gives 3 successes on average.

![The five named distributions on the board, with illustrative parameters: Bernoulli(0.3), Binomial(10, 0.3), Geometric(0.3), equally likely on 1–6, Poisson(3)](images/14_named_distributions.png)

*The five named distributions on the board, drawn as stem plots with illustrative parameters: Bernoulli(0.3), Binomial(10, 0.3), Geometric(0.3), equally likely with N = 6, Poisson(3).*

---

## 14. Sampling With and Without Replacement 🔴

**Board, p. 30:** "Sampling with replacement = independent & identically distributed."

**Meaning.** Draw balls from a bag. **With replacement**, you put each ball back before the next draw: the bag is the same every time, so every draw has the same $`p`$ (identical) and no draw affects another (independent). That is exactly the Binomial set-up. **Without replacement**, each draw changes what's left in the bag, so the draws are neither independent nor identical, and the Binomial formula no longer applies exactly.

**Worked example.** A bag holds 5 red and 5 blue balls. Draw 3. Probability of exactly 2 red:

* With replacement: Bin(3, ½), $`\binom32(0.5)^2(0.5) = 0.375`$.
* Without replacement (the **hypergeometric** distribution): choose 2 of the 5 reds and 1 of the 5 blues, out of all ways to choose 3 of 10: $`\frac{\binom52\binom51}{\binom{10}3} = \frac{10\times5}{120} = 0.4167`$.

The answers differ because the bag is small. When the population is huge compared with the sample (polling 1000 people out of millions), removing a few hardly changes the bag, and the Binomial is an excellent approximation.

In ML, "sampling with replacement" is the **bootstrap**: random forests train each tree on a sample drawn with replacement from the training set.

---

## 15. Geometric 🟡

**Board, p. 31.** Geometric($`p`$): "models the first success in the $`k`$-th Bernoulli trial. Once you get the first success, stop playing."

**Intuition.** Keep rolling a die until you get a six. $`X`$ = the number of the roll on which the first six appears. You might get it immediately ($`X = 1`$) or wait a long time.

**Deriving the PMF.** For the first success to be on trial $`k`$, the first $`k-1`$ trials must all fail and trial $`k`$ must succeed. With independence:

```math
P(X = k) = \underbrace{(1-p)(1-p)\cdots(1-p)}_{k-1 \text{ failures}}\cdot p = \begin{cases} (1-p)^{k-1}p & k = 1, 2, \dots \\ 0 & \text{otherwise} \end{cases}
```

The range $`\{1, 2, 3, \dots\}`$ is countably infinite, so the Geometric is discrete with infinitely many values, like Ex 5.

**Do the probabilities add to 1?** They form a geometric series (hence the name) with ratio $`1 - p`$:

```math
\sum_{k=1}^{\infty} (1-p)^{k-1}p = p\cdot\frac{1}{1-(1-p)} = \frac{p}{p} = 1.
```

**Worked example.** Roll a fair die until a six ($`p = \tfrac16`$).

* First six on the 3rd roll: $`\left(\tfrac56\right)^2\tfrac16 = \tfrac{25}{216} = 0.1157`$.
* Need more than 3 rolls (the first 3 all miss): $`\left(\tfrac56\right)^3 = 0.5787`$.

| | Formula | $`p = 0.3`$ |
|---|---|:-:|
| Mean | $`1/p`$ | 3.33 |
| Variance | $`(1-p)/p^2`$ | 7.78 |

Mean $`1/p`$: a 1-in-6 event takes 6 tries on average.

**🔴 Memoryless.** If you have already failed 2 times, the chance you need more than 3 *further* tries is the same as at the start: $`P(X > 5 \mid X > 2) = P(X > 3) = 0.5787`$. The die doesn't remember your bad luck. (This is why "I'm due a six" is a fallacy.)

> ⚠️ **Two conventions.** Some books define the Geometric as the number of **failures before** the first success (range 0, 1, 2, …, PMF $`(1-p)^k p`$). The board counts **trials up to and including** the first success (range 1, 2, …). SciPy's `stats.geom` uses the board's convention.

---

## 16. Equally Likely (Discrete Uniform) 🟢

**Board, p. 31.** "Probability of every outcome is the same as the probability of every other outcome."

```math
R_X = \{x_1, x_2, \dots, x_N\}, \qquad P(X = x_i) = \frac1N \quad \text{for all } i = 1, \dots, N.
```

With $`N`$ equally likely values and total mass 1, each gets $`\tfrac1N`$. A fair die is the case $`N = 6`$; picking a random row from a dataset of $`N`$ rows is another.

For the values $`1, 2, \dots, N`$: mean $`\frac{N+1}{2}`$, variance $`\frac{N^2-1}{12}`$. Fair die: mean 3.5, variance $`\tfrac{35}{12} = 2.9167`$.

This is the model behind "favourable ÷ total" from [Note 12](12-Probability-Foundations-Sample-Spaces-Axioms.md#101-the-hidden-assumption-equally-likely-outcomes): that formula only works when all outcomes are equally likely.

---

## 17. Poisson 🟡

**Board, p. 32.** "Model the number of arrivals in a given interval. The arrivals must be independent of each other."

```math
P(X = r) = e^{-\lambda}\frac{\lambda^r}{r!}, \qquad r = 0, 1, 2, \dots
```

* $`r`$: the number of arrivals in the given time interval.
* $`e \approx 2.71828`$: the base of natural logarithms.
* $`r!`$ ("r factorial") $`= 1\times2\times\cdots\times r`$, with $`0! = 1`$.
* $`\lambda`$ (lambda): the board labels it "average arrival rate". **Precisely, $`\lambda`$ is the average number of arrivals in the interval you are counting over.** If arrivals come at an average rate of $`c`$ per unit time and the interval has length $`t`$, then $`\lambda = c\,t`$ (§24).

This is the **Poisson random variable**, named after Siméon Denis Poisson. It is Ex 5 (vehicles at a signal) made precise.

**Intuition.** Lots of people could arrive, each independently and each only rarely. You don't know how many will come in the next minute, but you know the average. The Poisson PMF is the answer to "given that average, how likely is each count?"

**Do the probabilities add to 1?** Using the series $`e^{\lambda} = \sum_{r=0}^\infty \frac{\lambda^r}{r!}`$:

```math
\sum_{r=0}^{\infty} e^{-\lambda}\frac{\lambda^r}{r!} = e^{-\lambda}e^{\lambda} = 1.
```

**Worked example (Ex 5 with numbers).** On average 4 vehicles cross the signal per minute. Count for one minute, so $`\lambda = 4`$.

* No vehicle at all: $`e^{-4}\frac{4^0}{0!} = e^{-4} = 0.0183`$.
* Exactly 4 vehicles: $`e^{-4}\frac{4^4}{4!} = e^{-4}\frac{256}{24} = 0.1954`$. Even the most likely count happens less than 20% of the time.
* At most 2: $`e^{-4}\left(1 + 4 + \tfrac{16}{2}\right) = 13e^{-4} = 0.2381`$.
* Count for 30 seconds instead: now $`\lambda = 4 \times 0.5 = 2`$, and $`P(\text{none}) = e^{-2} = 0.1353`$. Change the interval, change $`\lambda`$.

**A special property:** mean = variance = $`\lambda`$. If real count data has a variance much larger than its mean ("over-dispersion"), the Poisson model is wrong for it.

---

## 18. Where the Poisson Formula Comes From 🔴

Chop the interval into $`n`$ tiny slots. Make the slots so small that each holds at most one arrival, with probability $`\lambda/n`$, independently. Then the count is Bin($`n, \lambda/n`$), with mean $`n\cdot\lambda/n = \lambda`$. Now let $`n\to\infty`$:

```math
\binom{n}{r}\left(\frac{\lambda}{n}\right)^r\left(1-\frac{\lambda}{n}\right)^{n-r} = \underbrace{\frac{n(n-1)\cdots(n-r+1)}{n^r}}_{\to\,1}\cdot\frac{\lambda^r}{r!}\cdot\underbrace{\left(1-\frac{\lambda}{n}\right)^{n}}_{\to\,e^{-\lambda}}\cdot\underbrace{\left(1-\frac{\lambda}{n}\right)^{-r}}_{\to\,1} \;\longrightarrow\; e^{-\lambda}\frac{\lambda^r}{r!}.
```

So **Poisson = Binomial with very many trials, each with a tiny success probability.** The figure shows Bin($`n`$, 4/$`n`$) for $`n`$ = 10, 50, 500 closing in on Poisson(4). (Side-by-side bars are used here only so the four PMFs can be compared at each $`k`$; each bar still stands for the probability at one whole number.)

![Binomial approaching Poisson](images/14_binomial_to_poisson.png)

| $`k`$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Bin(10, 0.4) | 0.0060 | 0.0403 | 0.1209 | 0.2150 | 0.2508 | 0.2007 | 0.1115 |
| Bin(50, 0.08) | 0.0155 | 0.0672 | 0.1433 | 0.1993 | 0.2037 | 0.1629 | 0.1063 |
| Bin(500, 0.008) | 0.0180 | 0.0727 | 0.1462 | 0.1958 | 0.1962 | 0.1569 | 0.1044 |
| Poisson(4) | 0.0183 | 0.0733 | 0.1465 | 0.1954 | 0.1954 | 0.1563 | 0.1042 |

**Practical rule:** for large $`n`$ and small $`p`$ (say $`n \ge 100`$, $`np \le 10`$), replace Bin($`n, p`$) by Poisson($`\lambda = np`$). E.g. 1000 transactions, each fraudulent with probability 0.003: P(exactly 2 frauds) is 0.22415 (Binomial) vs 0.22404 (Poisson, $`\lambda = 3`$).

---

## 19. Choosing the Right Distribution 🟡

```mermaid
flowchart TD
    A["What does X count?"] --> B{"A single yes/no trial?"}
    B -- "yes" --> BE["Bernoulli(p)"]
    B -- "no" --> C{"Successes in a FIXED number n<br/>of independent trials, same p?"}
    C -- "yes" --> BI["Binomial(n, p)"]
    C -- "no" --> D{"Trials until the FIRST success?"}
    D -- "yes" --> GE["Geometric(p)"]
    D -- "no" --> E{"Events in a time or space window,<br/>independent, known average?"}
    E -- "yes" --> PO["Poisson(λ)"]
    E -- "no" --> F{"N values, all equally likely?"}
    F -- "yes" --> UN["Equally likely, 1/N"]
```

| Distribution | Parameters | Range | PMF | Mean | Variance |
|---|---|---|---|---|---|
| Bernoulli | $`p`$ | {0, 1} | $`p^x(1-p)^{1-x}`$ | $`p`$ | $`p(1-p)`$ |
| Binomial | $`n, p`$ | 0, …, n | $`\binom nk p^k(1-p)^{n-k}`$ | $`np`$ | $`np(1-p)`$ |
| Geometric | $`p`$ | 1, 2, … | $`(1-p)^{k-1}p`$ | $`1/p`$ | $`(1-p)/p^2`$ |
| Equally likely | $`N`$ | $`x_1,\dots,x_N`$ | $`1/N`$ | $`\frac{N+1}{2}`$ (values 1…N) | $`\frac{N^2-1}{12}`$ (values 1…N) |
| Poisson | $`\lambda`$ | 0, 1, 2, … | $`e^{-\lambda}\lambda^r/r!`$ | $`\lambda`$ | $`\lambda`$ |

**How they're related:** Binomial = sum of $`n`$ independent Bernoullis. Geometric = waiting for the first Bernoulli success. Poisson = Binomial with huge $`n`$ and tiny $`p`$.

---

## 20. Bridge to Continuous Random Variables 🟢

The lecture continues (p. 33) with continuous random variables like Ex 6. There is a catch: in an interval like (1, 2) there are uncountably many values, so if each had positive probability the total would be infinite. Instead **every single exact value has probability 0**: the board's example is $`P(X = 1.2973125) = 0`$, so there is **no PMF**. A continuous variable gets probability from **intervals** instead, via a **probability density function (PDF)**: area under a curve rather than height of a stem. That is [Note 15](15-Continuous-Random-Variables-PDF-CDF.md#3-why-a-continuous-rv-has-no-pmf-).

---

## 21. 🏭 Real-World Case Studies

### 21.1 Classifiers output PMFs

An image classifier's final softmax layer outputs, for a photo, something like cat 0.85 / dog 0.12 / fox 0.03. That is a PMF over the 3 classes (each between 0 and 1, sum 1): properties 1 and 2 of §9. A large language model does the same over a vocabulary of ~100,000 tokens at every step: generating text means **sampling from a PMF** again and again. The two-class case is Bernoulli, and training minimises cross-entropy, i.e. maximises the PMF's value at the true label.

### 21.2 A/B testing an online shop (Binomial)

1000 visitors see a new checkout page and 62 buy. If the old conversion rate was 5%, is 62 surprisingly high? Under the old rate the count is Bin(1000, 0.05) with mean 50 and standard deviation $`\sqrt{1000\times0.05\times0.95} = 6.9`$. 62 is about 1.7 standard deviations above 50: suggestive, not yet conclusive. Every A/B testing tool starts from this Binomial model.

### 21.3 Capacity planning (Poisson)

A server gets on average 120 requests per minute, so 2 per second. How often will one second bring more than 5 requests? With $`\lambda = 2`$, $`P(X > 5) = 1 - P(X \le 5) = 0.0166`$, about once a minute. Telecom engineers have sized exchanges this way since A. K. Erlang's work on telephone traffic (1909); call centres, hospital emergency rooms and cloud auto-scaling still use Poisson arrival models.

### 21.4 Dropout (Bernoulli)

During training, dropout multiplies each neuron's output by an independent Bernoulli(0.8) mask (keep with probability 0.8). Each mini-batch trains a slightly different random sub-network, which reduces over-fitting.

### 21.5 Retries until success (Geometric)

A network request succeeds with probability 0.9 per attempt. The number of attempts is Geometric(0.9): mean $`1/0.9 \approx 1.11`$, and the chance of needing more than 3 attempts is $`0.1^3 = 0.001`$. This is how engineers choose retry limits.

---

## 22. 💻 Code Walkthrough

```python
import numpy as np
from scipy import stats

# 1. A random variable is a function: outcome -> number (Ex 2, three tosses)
from itertools import product
omega = ["".join(t) for t in product("HT", repeat=3)]
X = {w: w.count("H") for w in omega}
pmf = {}
for w, x in X.items():
    pmf[x] = pmf.get(x, 0) + 1 / 8          # each outcome has probability 1/8
print(pmf)

# 2. The MCQ score PMF, its checks and an event probability
xs = np.array([-4, -3, -2, -1, 0, 2])
ps = np.array([1, 2, 1, 2, 2, 1]) / 9
print(ps.sum(), ps[xs < 0].sum())            # sums to 1; P(score negative)
print((xs * ps).sum())                       # average score

# 3. The named distributions in scipy.stats
print(stats.bernoulli(0.3).pmf([0, 1]))
print(stats.binom(3, 0.5).pmf([0, 1, 2, 3]))   # same as Ex 2
print(stats.binom(10, 0.25).pmf(3))            # 3 right out of 10 guesses
print(stats.geom(1 / 6).pmf(3))                # first six on the 3rd roll
print(stats.randint(1, 7).pmf(4))              # fair die: P(X = 4)
print(stats.poisson(4).pmf(0))                 # no vehicle when 4 expected

# 4. Simulation agrees with the formula
rng = np.random.default_rng(0)
heads = rng.binomial(3, 0.5, size=100_000)
print(np.bincount(heads) / len(heads))
```

Output:

```text
{3: 0.125, 2: 0.375, 1: 0.375, 0: 0.125}
1.0 0.6666666666666666
-1.3333333333333335
[0.7 0.3]
[0.125 0.375 0.375 0.125]
0.2502822875976561
0.11574074074074076
0.16666666666666666
0.01831563888873418
[0.12711 0.37387 0.37607 0.12295]
```

Part 4 simulates 100,000 rounds of three tosses: the observed fractions (0.127, 0.374, 0.376, 0.123) are close to the exact 1/8, 3/8, 3/8, 1/8. Note `stats.randint(1, 7)` means the integers 1 to 6 (the upper end is excluded, as in Python's `range`).

---

## 23. 🎓 Professor Emphasised

1. A random variable **associates a number (a reward) with each outcome** of a random experiment: $`X:\Omega\to\mathbb{R}`$, a **function**.
2. **Range** $`R_X`$ = the set of values $`X`$ can take.
3. Mapping outcomes to numbers can **lose information** (which toss was the head).
4. **Discrete RV**: values from a finite or countably infinite set (Ex 1–5). **Continuous RV**: values from an interval/continuum (Ex 6).
5. A discrete RV is characterised by its **PMF** $`P(X = x_k) = p_X(x_k) = p_k`$, the exact probability model, with $`0\le p_k\le1`$, $`\sum p_k = 1`$, $`P(A) = \sum_{x_i\in A}p(x_i)`$.
6. Visualise a PMF as a **stem plot**.
7. Five common discrete RVs: **Bernoulli** (one trial, two outcomes), **Binomial** (successes in $`n`$ i.i.d. trials; sampling with replacement), **Geometric** (first success on the $`k`$-th trial, then stop), **equally likely** ($`1/N`$ each), **Poisson** (arrivals in an interval, independent of each other).

---

## 24. ✏️ Clarifications to the Board

| Page | Written | Correct reading |
|:-:|:--|:--|
| 24 | $`\Omega = \{CC, CW, CU, WC, \mathbf{WH}, WU, \dots\}`$ | **WW** (wrong on both); the table on the same page uses W, W |
| 24 | $`P(X) = \{\tfrac19, \tfrac29, \tfrac19, \tfrac29, \tfrac29, \tfrac19\}`$ | ✓ Correct **if all 9 outcomes are equally likely**, which the board doesn't state. For a real student the probabilities differ (§6, P21) |
| 32 | $`\lambda`$: "average arrival rate" | $`\lambda`$ is the average **number** of arrivals **in the given interval** (rate × interval length). It equals the rate only when the interval is one time unit. 4 per minute counted over 30 s gives $`\lambda = 2`$, not 4 (§17) |

Everything else on pp. 21–32 checks out: the 1/8, 3/8, 3/8, 1/8 of Ex 2, the MCQ scores and range, the stem heights, the ranges of Ex 5 and Ex 6, the remark that sampling with replacement gives i.i.d. draws, and all five PMF formulas.

---

## 25. ⚠️ Common Confusions

| Confusion | Clarification |
|---|---|
| A random variable is a random number | It is a fixed **function** of the outcome. The outcome is random; the rule is not |
| $`X`$ and $`x`$ are the same | $`X`$ is the random variable; $`x`$ is one value it can take. $`P(X = x)`$ asks "how likely is $`X`$ to equal this $`x`$?" |
| Infinitely many values means continuous | No: counts 0, 1, 2, … are infinite but listable, so **discrete** (Ex 5, Poisson, Geometric) |
| Each value in the range is equally likely | Only for the equally-likely RV. In Ex 2, 1 head is three times as likely as 0 heads |
| The PMF values can be anything positive | They must be in [0, 1] **and add to 1** |
| $`P(X = 1)`$ in the MCQ example is "missing" | It is **0**: score 1 is impossible. Values outside the range have probability 0 |
| The mean must be a possible value | −4/3 is the MCQ mean but no one can score it |
| Binomial needs a fair coin | Any $`p`$; it needs a **fixed** $`n`$, **independent** trials and the **same** $`p`$ each time |
| Geometric = Binomial | Binomial fixes the number of trials and counts successes; Geometric fixes one success and counts trials |
| Poisson $`\lambda`$ is a rate per second / minute | It is the expected **count in the window you are counting over**; rescale it when the window changes |
| After many failures a success is "due" | Not for independent trials: the Geometric is memoryless |

---

## 26. 📝 Practice Problems

Difficulty: 🟢 basic · 🟡 exam-standard · 🔴 challenging / beyond syllabus. Every answer was checked in Python.

<details>
<summary><b>P1.</b> 🟢 Toss a fair coin twice; X = number of heads. Write Ω, the range and the PMF.</summary>

$`\Omega = \{HH, HT, TH, TT\}`$, each $`\tfrac14`$. $`X(TT) = 0`$, $`X(HT) = X(TH) = 1`$, $`X(HH) = 2`$. $`R_X = \{0, 1, 2\}`$; PMF $`\tfrac14, \tfrac12, \tfrac14`$. (This is Bin(2, ½).)

</details>

<details>
<summary><b>P2.</b> 🟢 Roll two fair dice; X = sum. What is the range? What is P(X = 7)?</summary>

Range $`\{2, 3, \dots, 12\}`$ (11 values). 36 equally likely outcomes; sum 7 from (1,6), (2,5), (3,4), (4,3), (5,2), (6,1): $`P(X = 7) = \tfrac{6}{36} = \tfrac16`$. Note that the 11 values are **not** equally likely.

</details>

<details>
<summary><b>P3.</b> 🟢 Is p = (0.2, 0.5, 0.4) on the values {1, 2, 3} a valid PMF?</summary>

No. Each value is in [0, 1], but $`0.2 + 0.5 + 0.4 = 1.1 \ne 1`$.

</details>

<details>
<summary><b>P4.</b> 🟢 p(k) = ck for k = 1, 2, 3, 4. Find c and P(X ≥ 3).</summary>

$`c(1+2+3+4) = 1 \Rightarrow c = \tfrac1{10}`$. $`P(X\ge3) = 0.3 + 0.4 = 0.7`$.

</details>

<details>
<summary><b>P5.</b> 🟢 In the board's MCQ example, find P(X ≥ 0) and P(X < 0).</summary>

$`P(X \ge 0) = p_0 + p_2 = \tfrac29 + \tfrac19 = \tfrac13`$. $`P(X < 0) = 1 - \tfrac13 = \tfrac23`$.

</details>

<details>
<summary><b>P6.</b> 🟡 Same two-question test, but unattempted now scores 0 (correct +1, wrong −1). All 9 outcomes equally likely. Find the PMF and the mean.</summary>

Scores: CC 2, CW 0, CU 1, WC 0, WW −2, WU −1, UC 1, UW −1, UU 0.

| x | −2 | −1 | 0 | 1 | 2 |
|---|:-:|:-:|:-:|:-:|:-:|
| P | 1/9 | 2/9 | 3/9 | 2/9 | 1/9 |

Mean $`= \tfrac{-2 -2 + 0 + 2 + 2}{9} = 0`$ (the PMF is symmetric about 0). Score 1 is now possible.

</details>

<details>
<summary><b>P7.</b> 🟢 X ~ Bernoulli(0.3). Find P(X = 0), the mean and the variance.</summary>

$`P(X = 0) = 0.7`$; mean $`p = 0.3`$; variance $`p(1-p) = 0.21`$.

</details>

<details>
<summary><b>P8.</b> 🟡 A student guesses all 10 four-option MCQs. Find P(exactly 3 right), P(at least 5 right) and the expected number right.</summary>

Bin(10, 0.25). $`P(X = 3) = \binom{10}{3}0.25^3\,0.75^7 = 120 \times 0.015625 \times 0.133484 = 0.2503`$.
$`P(X\ge5) = \sum_{k=5}^{10}\binom{10}k 0.25^k 0.75^{10-k} = 0.0781`$. Mean $`np = 2.5`$, variance $`np(1-p) = 1.875`$.

</details>

<details>
<summary><b>P9.</b> 🟡 2% of bulbs are defective, independently. In a box of 20, find P(no defective) and P(at least one).</summary>

$`P(X = 0) = 0.98^{20} = 0.6676`$. $`P(X\ge1) = 1 - 0.6676 = 0.3324`$. ("At least one" is almost always easiest as 1 − P(none).)

</details>

<details>
<summary><b>P10.</b> 🟡 Show that Bin(3, ½) gives the PMF of the board's Ex 2.</summary>

$`P(X = k) = \binom3k(\tfrac12)^k(\tfrac12)^{3-k} = \binom3k\tfrac18`$. With $`\binom30, \binom31, \binom32, \binom33 = 1, 3, 3, 1`$: $`\tfrac18, \tfrac38, \tfrac38, \tfrac18`$. ✓

</details>

<details>
<summary><b>P11.</b> 🟢 Roll a fair die until a six. P(first six on roll 3)? P(more than 3 rolls needed)?</summary>

Geometric(1/6). $`P(X = 3) = (5/6)^2(1/6) = 25/216 = 0.1157`$. $`P(X > 3) = P(\text{first three all miss}) = (5/6)^3 = 0.5787`$.

</details>

<details>
<summary><b>P12.</b> 🟡 A player makes a free throw with probability 0.7. P(first success on the 2nd attempt)? Expected attempts until the first success?</summary>

$`(0.3)(0.7) = 0.21`$. Mean $`1/p = 1/0.7 = 1.4286`$.

</details>

<details>
<summary><b>P13.</b> 🔴 For the die-until-six game, compute P(X > 5 | X > 2) and compare it with P(X > 3).</summary>

$`P(X > n) = (5/6)^n`$. $`P(X > 5 \mid X > 2) = \frac{P(X > 5)}{P(X > 2)} = \frac{(5/6)^5}{(5/6)^2} = (5/6)^3 = 0.5787 = P(X > 3)`$. Having already waited 2 rolls changes nothing: the Geometric is memoryless.

</details>

<details>
<summary><b>P14.</b> 🟢 A digit 0–9 is picked with all digits equally likely. P(X ≥ 7)? Mean?</summary>

$`P(X\ge7) = 3/10 = 0.3`$. Mean $`= (0+1+\dots+9)/10 = 4.5`$.

</details>

<details>
<summary><b>P15.</b> 🟡 A website logs on average 3 errors per hour (Poisson). For one hour, find P(no errors) and P(at most 2 errors).</summary>

$`\lambda = 3`$. $`P(0) = e^{-3} = 0.0498`$. $`P(X\le2) = e^{-3}(1 + 3 + \tfrac92) = 8.5e^{-3} = 0.4232`$.

</details>

<details>
<summary><b>P16.</b> 🟡 Same website. What is the probability of at least one error in a 20-minute window?</summary>

20 minutes is 1/3 of an hour, so $`\lambda = 3\times\tfrac13 = 1`$. $`P(X\ge1) = 1 - e^{-1} = 0.6321`$.

</details>

<details>
<summary><b>P17.</b> 🔴 1000 transactions, each fraudulent with probability 0.003, independently. Compute P(exactly 2 frauds) exactly and with the Poisson approximation.</summary>

Exact: $`\binom{1000}{2}0.003^2\,0.997^{998} = 0.22415`$. Poisson with $`\lambda = np = 3`$: $`e^{-3}\tfrac{9}{2} = 0.22404`$. They agree to 3 decimal places.

</details>

<details>
<summary><b>P18.</b> 🟡 A batch of 20 items has 4 defective. Pick 3 at random. Find P(exactly 1 defective) without replacement and with replacement.</summary>

Without (hypergeometric): $`\frac{\binom41\binom{16}{2}}{\binom{20}{3}} = \frac{4\times120}{1140} = 0.4211`$.
With (Bin(3, 0.2)): $`3\times0.2\times0.8^2 = 0.384`$. They differ because 3 out of 20 is a big fraction of the batch.

</details>

<details>
<summary><b>P19.</b> 🟡 Name the distribution: (a) number of sixes in 12 rolls; (b) emails arriving in 10 minutes; (c) whether one patient responds to a drug; (d) number of job applications until the first offer; (e) a random card's suit.</summary>

(a) Binomial(12, 1/6). (b) Poisson. (c) Bernoulli. (d) Geometric (if each application succeeds independently with the same $`p`$). (e) Equally likely with $`N = 4`$.

</details>

<details>
<summary><b>P20.</b> 🔴 Show that the Geometric and Poisson PMFs each sum to 1.</summary>

Geometric: $`\sum_{k\ge1}(1-p)^{k-1}p = p\sum_{j\ge0}(1-p)^j = p\cdot\frac{1}{1-(1-p)} = 1`$ (geometric series, valid for $`0 < p \le 1`$).
Poisson: $`\sum_{r\ge0}e^{-\lambda}\frac{\lambda^r}{r!} = e^{-\lambda}e^{\lambda} = 1`$ (Taylor series of $`e^\lambda`$).

</details>

<details>
<summary><b>P21.</b> 🟡 In the two-question test (+1 / −1 / −2), a prepared student answers each question correctly with probability 0.6, wrongly with 0.3 and leaves it with 0.1, independently. Find the PMF and the mean score.</summary>

Multiply per-question probabilities (independence) and add outcomes with the same score:

| x | Outcomes | P |
|:-:|---|:-:|
| −4 | UU: 0.1² | 0.01 |
| −3 | WU, UW: 2(0.3)(0.1) | 0.06 |
| −2 | WW: 0.3² | 0.09 |
| −1 | CU, UC: 2(0.6)(0.1) | 0.12 |
| 0 | CW, WC: 2(0.6)(0.3) | 0.36 |
| 2 | CC: 0.6² | 0.36 |

Sum = 1 ✓. Mean $`= -0.04 - 0.18 - 0.18 - 0.12 + 0 + 0.72 = 0.2`$. Same random variable as the board, different PMF.

</details>

---

## 27. 🧾 Cheat Sheet

* **Random variable:** $`X:\Omega\to\mathbb{R}`$, a function. **Range** $`R_X`$: values it can take.
* **Discrete:** finite or countably infinite range → **PMF**. **Continuous:** interval → **PDF** ([Note 15](15-Continuous-Random-Variables-PDF-CDF.md)).
* **PMF:** $`p_X(x_k) = P(X = x_k)`$; $`0\le p_k\le1`$; $`\sum p_k = 1`$; $`P(A) = \sum_{x\in A}p_X(x)`$.
* $`P(X = x)`$ = total probability of all outcomes with $`X(\omega) = x`$.
* **Mean** $`E[X] = \sum x\,p_X(x)`$; **variance** $`E[X^2] - (E[X])^2`$.

| | PMF | Mean | Var |
|---|---|---|---|
| Bernoulli($`p`$) | $`p^x(1-p)^{1-x}`$, x ∈ {0,1} | $`p`$ | $`p(1-p)`$ |
| Bin($`n,p`$) | $`\binom nk p^k(1-p)^{n-k}`$ | $`np`$ | $`np(1-p)`$ |
| Geometric($`p`$) | $`(1-p)^{k-1}p`$, k ≥ 1 | $`1/p`$ | $`(1-p)/p^2`$ |
| Equally likely | $`1/N`$ | | |
| Poisson($`\lambda`$) | $`e^{-\lambda}\lambda^r/r!`$, r ≥ 0 | $`\lambda`$ | $`\lambda`$ |

* $`\lambda`$ = expected count **in the window**: rate × window length.
* Large $`n`$, small $`p`$: Bin($`n, p`$) ≈ Poisson($`np`$).
* "At least one" = 1 − P(none).

```python
from scipy import stats
stats.binom(10, 0.25).pmf(3)      # 0.2503
stats.geom(1/6).pmf(3)            # 0.1157  (trials up to and including the 1st success)
stats.poisson(4).pmf(0)           # 0.0183
stats.binom(10, 0.25).sf(4)       # P(X >= 5) = 0.0781
```

---

## 28. 📚 Go Deeper: Curated Links

* Bertsekas & Tsitsiklis, *Introduction to Probability*, 2nd ed., ch. 2 (Discrete Random Variables): the board's main reference (Tsitsiklis, p. 20).
* Yates & Goodman, *Probability and Stochastic Processes: A Friendly Introduction for Electrical and Computer Engineers*, 3rd ed., ch. 3 (Discrete Random Variables): the board's second reference.
* MIT OCW 6.041, [*Probabilistic Systems Analysis and Applied Probability*](https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/) (Tsitsiklis's lectures; lectures 5–6 cover discrete random variables and PMFs).
* [Seeing Theory](https://seeing-theory.brown.edu/) (Brown University): interactive visual introduction; see "Probability Distributions".
* [3Blue1Brown: Binomial distributions | Probabilities of probabilities, part 1](https://www.3blue1brown.com/lessons/binomial-distributions): a visual introduction to the Binomial distribution (set-up for the Beta distribution).
* Blitzstein & Hwang, *Introduction to Probability* (free PDF at [probabilitybook.net](https://probabilitybook.net)), ch. 3–4: random variables, the named distributions, expectation.
* [SciPy `scipy.stats`](https://docs.scipy.org/doc/scipy/reference/stats.html) reference, e.g. [`scipy.stats.geom`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.geom.html) for the Geometric convention.

---
⬅️ [13 · Conditional Probability, Independence & Bayes' Theorem](13-Conditional-Probability-Independence-Bayes.md) · [Index](README.md) · [15 · Continuous Random Variables: PDF, CDF, Uniform, Exponential & Normal](15-Continuous-Random-Variables-PDF-CDF.md) ➡️
