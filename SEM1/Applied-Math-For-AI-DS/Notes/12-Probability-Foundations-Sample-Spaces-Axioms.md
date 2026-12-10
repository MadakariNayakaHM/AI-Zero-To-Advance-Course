# 12 · Probability Foundations: Sample Spaces, Events & the Axioms

> **Course:** Applied Mathematics for Data Science & AI · Dr. Arulalan Rajan
>
> **Lecture:** 31 October 2026 (the first probability lecture)
>
> **Sources:** probability handwritten notes pp. 1–7 (`Class-PPT/Probability Random variables.pdf`, typed in [00b-Probability-Handwritten-Notes-Transcribed.md](00b-Probability-Handwritten-Notes-Transcribed.md)); no transcript for this class
>
> **Figures:** [`code/figures_12.py`](code/figures_12.py). Every number in this note was checked in Python.
>
> **Assumes:** nothing. This is the first probability note; no earlier probability is needed. The set notation (∪, ∩, complement) is explained in §5.
>
> **Next class:** zero-probability events, disjoint vs mutually exclusive events, conditional probability and independence ([Note 13](13-Conditional-Probability-Independence-Bayes.md)).
>
> **Level:** 🟢 Basic → 🟡 Intermediate → 🔴 Advanced. Section 5 and parts of §8 and §12 explain things the board uses but does not explain; anything marked 🔴 goes beyond the lecture.

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [What Is Probability?](#2-what-is-probability-)
3. [Random Experiments](#3-random-experiments-)
4. [The Sample Space](#4-the-sample-space-)
5. [A Small Toolkit of Set Language](#5-a-small-toolkit-of-set-language-)
6. [Events](#6-events-)
7. [Counting Events: Why There Are 2ⁿ of Them](#7-counting-events-why-there-are-2ⁿ-of-them-)
8. [The Event Space: a Checkout Basket](#8-the-event-space-a-checkout-basket-)
9. [The Probability Function and the Probability Space](#9-the-probability-function-and-the-probability-space-)
10. [Classical Probability: Favourable over Total](#10-classical-probability-favourable-over-total-)
11. [The Three Axioms](#11-the-three-axioms-)
12. [Consequences of the Axioms, with Proofs](#12-consequences-of-the-axioms-with-proofs-)
13. [The Impossible Event](#13-the-impossible-event-)
14. [Real-World Case Studies](#14--real-world-case-studies)
15. [Code Walkthrough](#15--code-walkthrough)
16. [Professor Emphasised](#16--professor-emphasised)
17. [Clarifications to the Board](#17-️-clarifications-to-the-board)
18. [Common Confusions](#18-️-common-confusions)
19. [Practice Problems](#19--practice-problems)
20. [Cheat Sheet](#20--cheat-sheet)
21. [Go Deeper](#21--go-deeper-curated-links)

---

## 1. Big Picture

Linear algebra ([Notes 01](01-Linear-Systems-Determinant-Inverse.md)–[11](11-Orthogonal-Complements-Normal-Equations.md)) is about things that are **certain**: give a matrix a vector and you always get the same answer. Data is not like that. The same customer may or may not click an ad; the same sentence may be spoken in a hundred ways; a sensor reading wobbles every time. **Probability is the mathematics of uncertainty**: it gives every uncertain statement a number between 0 and 1, and it gives us rules for combining those numbers without contradicting ourselves.

This first lecture builds the vocabulary, one layer at a time:

```mermaid
flowchart LR
    A["Random experiment<br/>(toss a coin, roll a die)"] --> B["Sample space Ω<br/>all possible outcomes"]
    B --> C["Events<br/>subsets of Ω"]
    C --> D["Event space B<br/>the 'checkout basket' of events"]
    D --> E["Probability P<br/>event → number in [0, 1]"]
    E --> F["Three axioms<br/>and their consequences"]
```

The final object is the **probability space** $`(\Omega, \mathcal{B}, P)`$: *what can happen*, *which questions we may ask about it*, and *how likely each answer is*. Every later topic (conditional probability, Bayes' theorem, random variables, distributions) is built on top of it.

Why a data scientist cares:

| Idea from today | Where it shows up |
|---|---|
| Sample space | the set of labels a classifier can output; the vocabulary a language model chooses the next word from |
| Exhaustive & distinct outcomes | why object detectors have a "background" class; multi-class vs multi-label classification (§14.1) |
| Events as subsets | every filter on a dataset (`df[(age > 30) & (city == "Pune")]`) is an event |
| Axioms | a model's output probabilities must be ≥ 0 and add up to 1 (softmax does exactly this) |
| Complement rule | "probability of at least one failure" = 1 − "probability of no failure", used in reliability and A/B testing |
| Inclusion–exclusion | counting users who did A **or** B without double counting |

---

## 2. What Is Probability? 🟢

**Board, p.1.** The board lists seven answers to "what is probability?" (they read like answers collected from the class):

- Chance of an event happening in repeated experiments
- Future prediction
- Math way of measuring uncertainty
- Outcome of an activity
- Possibility of a favourable outcome from all possible outcomes
- Measure of how likely an event can occur
- Art of quantifying uncertainty

Each answer captures part of the idea. They fall into three classic **interpretations** of what a probability number *means*:

| Interpretation | Meaning of "P(heads) = 1/2" | Class answers that match | Good for |
|---|---|---|---|
| **Classical** (Laplace) | 1 favourable outcome out of 2 equally likely ones | "favourable outcome from all possible outcomes" | dice, cards, lotteries: symmetric games |
| **Frequency** | toss many times: about half the tosses are heads | "chance of an event happening in repeated experiments" | anything you can repeat: manufacturing defects, click rates |
| **Belief** (subjective, Bayesian) | how strongly I believe the next toss is heads | "measure of how likely", "quantifying uncertainty", "future prediction" | one-off events: "will it rain tomorrow?", "is this email spam?" |

"Outcome of an activity" describes the *thing* we attach probability to (an outcome), not the probability itself; §3 makes that precise.

**The frequency picture, seen.** Toss a fair coin again and again and track the proportion of heads so far:

![Running proportion of heads and sixes](images/12_frequency_convergence.png)

After 10 tosses the proportion of heads in this simulation was 0.2; after 100 it was 0.58; after 1000, 0.496; after 5000, 0.5004. Early on it jumps around; in the long run it settles near 1/2. (This settling is a theorem, the **law of large numbers**; it is beyond this lecture.)

> 💡 **Why define probability by rules?** These interpretations disagree about what probability *means*, but they all obey the **same three rules** (§11). That is why mathematicians define probability by its rules (axioms) rather than by one interpretation: whichever meaning you prefer, the calculations are the same.

---

## 3. Random Experiments 🟢

**Board, p.2:** *"Random Expt: Expt with a known set of outcomes, but what is unknown is the outcome of a specific trial a priori."*

Unpacking the words:

- **Experiment**: any process that produces a result: tossing a coin, rolling a die, a user visiting a web page, measuring tomorrow's temperature.
- **Trial**: one run of the experiment (one toss, one roll, one visit).
- **Outcome**: the result of one trial (heads; a 4; "clicked"; 31.2 °C).
- **A priori** (Latin, "from before"): *before the trial is run*.

So a random experiment has two features:

1. **We know the menu.** The list of possible outcomes is known in advance (heads or tails).
2. **We don't know the dish.** Which outcome *this* trial will give is unknown until it happens.

> **Analogy: a shuffled playlist.** You know exactly which 20 songs are on it (known set of outcomes), but you cannot say which song plays next (unknown outcome of a specific trial).

| Is it a random experiment? | Why |
|---|---|
| Toss a coin and note the face | ✓ outcomes known {H, T}, result unknown in advance |
| Compute 2 + 3 | ✗ the result is always 5: no uncertainty |
| Ask a random customer if they will renew | ✓ outcomes {yes, no}, answer unknown in advance |
| Measure the time until the next bus | ✓ outcomes: any time ≥ 0 (infinitely many, but known *kind*) |

---

## 4. The Sample Space 🟢

**Board, p.2:** *"Sample space $`\Omega`$: collection of all possible outcomes of a random expt."*

The symbol $`\Omega`$ is the Greek capital letter **omega**. Curly braces $`\{\ \}`$ list the members of a set.

**Ex. 1 (board).** Toss a coin and observe the face that comes up:

```math
\Omega = \{H, T\}
```

**Ex. 2 (board).** Roll a six-sided die and observe the face that comes up (the board draws the six dot patterns):

```math
\Omega = \{1, 2, 3, 4, 5, 6\}
```

### 4.1 Two rules for a valid sample space

**Board, p.3:** *"Sample space must be exhaustive & outcomes must be distinct."*

| Rule | Meaning | What goes wrong if it fails |
|---|---|---|
| **Exhaustive** | every possible result of a trial is in the list | a trial could produce something not in $`\Omega`$, so we cannot assign it any probability |
| **Distinct** (mutually exclusive) | no single trial can produce two listed outcomes at once | the same trial gets counted twice, and the probabilities add up to more than 1 |

Test with a die:

| Proposed $`\Omega`$ | Exhaustive? | Distinct? | Valid? |
|---|---|---|---|
| $`\{1, 2, 3, 4, 5, 6\}`$ | ✓ | ✓ | ✓ |
| $`\{\text{odd}, \text{even}\}`$ | ✓ | ✓ | ✓ (coarser, but valid) |
| $`\{1, 2, 3, 4, 5\}`$ | ✗ a 6 is not listed | ✓ | ✗ |
| $`\{\le 3,\ \ge 3\}`$ | ✓ | ✗ a 3 belongs to both | ✗ |

> 💡 The second row shows that **the sample space depends on what you choose to observe**. If you only record "odd or even", the sample space is $`\{\text{odd}, \text{even}\}`$. Recording the face itself gives a finer sample space, from which odd/even can always be recovered. When in doubt, record the finest detail you might need.

### 4.2 The same physical action, different sample spaces

Toss a coin **twice**:

- Record the sequence: $`\Omega = \{HH, HT, TH, TT\}`$: 4 outcomes, all equally likely for a fair coin.
- Record only the number of heads: $`\Omega = \{0, 1, 2\}`$: 3 outcomes, **not** equally likely (one head can happen in two ways, HT and TH).

Both are valid. The first is more useful for computing probabilities by counting (§10).

### 4.3 Sizes of sample spaces (a preview)

| Kind | Example | Handled in |
|---|---|---|
| Finite | coin, die, a card from a deck | this note |
| Countably infinite (can be listed 1st, 2nd, 3rd, …) | number of vehicles crossing a traffic signal: $`\{0, 1, 2, \dots\}`$ | [Note 14](14-Random-Variables-PMF-Discrete-Distributions.md#7-ex-5-and-ex-6-counting-cars-waiting-for-class-) |
| Continuum (a whole interval) | how long the lecture waits to start: any number in $`(0, T)`$, where $`T`$ is the longest possible wait | [Notes 14](14-Random-Variables-PMF-Discrete-Distributions.md)–[15](15-Continuous-Random-Variables-PDF-CDF.md) |

---

## 5. A Small Toolkit of Set Language 🟢

The board uses $`A \cup B`$, $`A \cap B`$, $`A^c`$ and $`\emptyset`$ without defining them. Here they are, with the reading that matters for probability. Let $`A`$ and $`B`$ be sets of outcomes inside $`\Omega`$.

| Symbol | Read as | Contains the outcomes that are… | Die example, $`A = \{1,3,5\}`$, $`B = \{4,5,6\}`$ (this $`B`$ is not the board's $`B`$) |
|---|---|---|---|
| $`x \in A`$ | "$`x`$ is in $`A`$" ($`x \notin A`$: "not in") | — | $`3 \in A`$, $`4 \notin A`$ |
| $`A \subseteq B`$ | "$`A`$ is a subset of $`B`$" | every member of $`A`$ is also in $`B`$ | $`\{5\} \subseteq A`$ |
| $`A \cup B`$ | "$`A`$ union $`B`$", **A or B** | in $`A`$, or in $`B`$, or in both | $`\{1,3,4,5,6\}`$ |
| $`A \cap B`$ | "$`A`$ intersect $`B`$", **A and B** | in both $`A`$ and $`B`$ | $`\{5\}`$ |
| $`A^c`$ | "complement of $`A`$", **not A** | in $`\Omega`$ but not in $`A`$ | $`\{2,4,6\}`$ |
| $`A \cap B^c`$ (also written $`A \setminus B`$) | **A but not B** | in $`A`$ and not in $`B`$ | $`\{1,3\}`$ |
| $`\emptyset`$ or $`\{\ \}`$ | the **empty set** | nothing | $`A \cap A^c = \emptyset`$ |
| $`A \cap B = \emptyset`$ | $`A`$ and $`B`$ are **disjoint** | they share no outcome | odd and even are disjoint |

**Venn diagrams** draw $`\Omega`$ as a rectangle and events as regions inside it:

![Venn diagrams of union, intersection, complement and difference](images/12_venn_operations.png)

Two facts used later:

- $`A \cup A^c = \Omega`$ and $`A \cap A^c = \emptyset`$: every outcome is either in $`A`$ or not, never both.
- **De Morgan's laws** 🔴: $`(A \cup B)^c = A^c \cap B^c`$ ("not (A or B)" = "not A and not B") and $`(A \cap B)^c = A^c \cup B^c`$. With the die sets above: $`(A\cup B)^c = \{2\}`$ and $`A^c \cap B^c = \{2,4,6\} \cap \{1,2,3\} = \{2\}`$ ✓.

> **Data-science translation.** In pandas, events are boolean masks: `|` is union (or), `&` is intersection (and), `~` is complement (not).

---

## 6. Events 🟢

**Board, p.3:** *"Event: subset of the sample space, of our interest, to which we assign a number in [0, 1] and call it the probability of the event."*

> **Analogy: an event is a yes/no question about the outcome.** "Is the face odd?" is answered *yes* by the outcomes $`\{1,3,5\}`$ and *no* by the rest. That set of yes-outcomes **is** the event.

**Board example (die):** $`\Omega_1 = \{1,2,3,4,5,6\}`$,

```math
A = \{1, 3, 5\}\ (\text{odd}), \qquad B = \{2, 4, 6\}\ (\text{even})
```

Vocabulary:

- **The event $`A`$ occurs** in a trial if the outcome of that trial is a member of $`A`$. Roll a 3: $`A`$ occurred, $`B`$ did not.
- **Simple (elementary) event**: a single outcome, such as $`\{6\}`$.
- **Compound event**: more than one outcome, such as $`A`$.
- **Sure event**: $`\Omega`$ itself. Whatever happens, it occurs.
- **Impossible event**: $`\emptyset`$. It never occurs (§13).

> ⚠️ **Outcome vs event.** The outcome $`6`$ is a *member* of $`\Omega`$; the event $`\{6\}`$ is a *subset* of $`\Omega`$. Probabilities are given to **events** (sets), so we write $`P(\{6\})`$, often shortened to $`P(6)`$.

---

## 7. Counting Events: Why There Are 2ⁿ of Them 🟢

**Board, p.2 (coin).** From $`\Omega = \{H, T\}`$ the board lists every possible event:

```math
\{\ \},\quad \{H\},\quad \{T\},\quad \{H, T\} = \Omega
```

That is 4 events: "nothing", "heads", "tails", "heads or tails".

**Board, p.3 (die).** *"No. of subsets of $`\Omega_1`$: $`2^6 = 64`$ subsets."* The board explains why with a Y/N table:

| Face | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| In the subset? | Y or N | Y or N | Y or N | Y or N | Y or N | Y or N |

To build a subset you make **one yes/no decision per element**. There are 2 choices for face 1, 2 for face 2, and so on, and the choices are independent, so the number of different subsets is

```math
\underbrace{2 \times 2 \times 2 \times 2 \times 2 \times 2}_{6\ \text{elements}} = 2^6 = 64.
```

In general, **a set with $`n`$ elements has $`2^n`$ subsets.** The collection of all of them is called the **power set**.

**Board, p.4: listing them in binary.** Write 1 for "in" and 0 for "out". For $`\{x_1, x_2, x_3, x_4\}`$, counting from 0000 to 1111 in binary lists every subset exactly once:

| $`x_1`$ | $`x_2`$ | $`x_3`$ | $`x_4`$ | subset | | $`x_1`$ | $`x_2`$ | $`x_3`$ | $`x_4`$ | subset |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | $`\{\ \}`$ | | 1 | 0 | 0 | 0 | $`\{x_1\}`$ |
| 0 | 0 | 0 | 1 | $`\{x_4\}`$ | | 1 | 0 | 0 | 1 | $`\{x_1, x_4\}`$ |
| 0 | 0 | 1 | 0 | $`\{x_3\}`$ | | 1 | 0 | 1 | 0 | $`\{x_1, x_3\}`$ |
| 0 | 0 | 1 | 1 | $`\{x_3, x_4\}`$ | | 1 | 0 | 1 | 1 | $`\{x_1, x_3, x_4\}`$ |
| 0 | 1 | 0 | 0 | $`\{x_2\}`$ | | 1 | 1 | 0 | 0 | $`\{x_1, x_2\}`$ |
| 0 | 1 | 0 | 1 | $`\{x_2, x_4\}`$ | | 1 | 1 | 0 | 1 | $`\{x_1, x_2, x_4\}`$ |
| 0 | 1 | 1 | 0 | $`\{x_2, x_3\}`$ | | 1 | 1 | 1 | 0 | $`\{x_1, x_2, x_3\}`$ |
| 0 | 1 | 1 | 1 | $`\{x_2, x_3, x_4\}`$ | | 1 | 1 | 1 | 1 | $`\{x_1, x_2, x_3, x_4\}`$ |

16 rows $`= 2^4`$; with six elements the same table would have $`2^6 = 64`$ rows (the board's side note).

**Counting by size.** The board colour-codes the subsets by how many elements they have. The number of subsets with exactly $`k`$ of the $`n`$ elements is the binomial coefficient $`\binom{n}{k}`$ ("$`n`$ choose $`k`$"):

![Number of subsets of each size for n = 4 and n = 6](images/12_subsets_by_size.png)

For $`n = 4`$: $`1 + 4 + 6 + 4 + 1 = 16`$. For $`n = 6`$: $`1 + 6 + 15 + 20 + 15 + 6 + 1 = 64`$. (These are rows of Pascal's triangle; they return in the Binomial distribution, [Note 14](14-Random-Variables-PMF-Discrete-Distributions.md#13-binomial-).)

> 💡 **Why count events at all?** It shows how fast the number of possible questions grows: a die has 64 events, two dice (36 outcomes) have $`2^{36} \approx 6.9 \times 10^{10}`$. We will never list them all, which is why we need **rules** (§11–12) that compute the probability of any event from a few basic ones.

---

## 8. The Event Space: a Checkout Basket 🟡

**Board, p.5:** *"Let $`\mathcal{B}`$ be a collection of subsets to which we associate probability."* The board nicknames $`\mathcal{B}`$ the **checkout basket** and draws it as a box holding events: $`A`$, $`B`$, $`A \cup B`$, $`(A \cup B)^c`$, $`A^c`$, $`B^c`$, $`A \cap B`$, $`(A \cap B)^c`$, labelled "subsets of our interest" and "event space".

> **Analogy.** In a shop you only pay for what is in your basket. In probability you only give a probability to the events in $`\mathcal{B}`$. Notice what the board put in the basket: once $`A`$ and $`B`$ are in, so are "not A", "A or B", "A and B" and their complements. If you can ask a question, you must also be able to ask its opposite and to combine it with other questions.

### 8.1 The rules the basket must follow

Collecting the board's picture into rules, $`\mathcal{B}`$ must:

1. **contain $`\Omega`$** (the sure event can always be asked about);
2. **be closed under complement**: if $`A \in \mathcal{B}`$ then $`A^c \in \mathcal{B}`$;
3. **be closed under union**: if $`A, B \in \mathcal{B}`$ then $`A \cup B \in \mathcal{B}`$ (🔴 in full: the union of any countable sequence $`A_1, A_2, \dots`$ of members).

Intersections come for free, by De Morgan: $`A \cap B = (A^c \cup B^c)^c`$. A collection obeying these rules is called a **σ-algebra** (sigma-algebra) or **σ-field** on $`\Omega`$; "σ" refers to the countable unions in rule 3. The members of $`\mathcal{B}`$ are exactly the **events**.

### 8.2 Examples

- **Everything:** for a coin or a die we simply take $`\mathcal{B}`$ = all subsets (the power set: 4 events for a coin, 64 for a die). It obeys every rule automatically. **For any finite sample space this is the usual choice**, and then "event" and "subset" mean the same thing.
- **The smallest basket holding "odd":** if the only question we care about is $`A = \{1,3,5\}`$, the rules force

```math
\mathcal{B} = \{\ \emptyset,\ \{1,3,5\},\ \{2,4,6\},\ \Omega\ \}.
```

  Check: $`\Omega`$ is in; the complement of each member is a member; the union of any two members is a member (e.g. $`\{1,3,5\} \cup \{2,4,6\} = \Omega`$). Four events, not 64: with only this basket we can ask "odd?" but never "is it a 6?".
- **A broken basket:** $`\{\emptyset, \{1\}, \{2\}, \{2,3,4,5,6\}, \Omega\}`$ fails: $`\{1\} \cup \{2\} = \{1,2\}`$ is missing, and so is $`\{2\}^c`$. The smallest valid basket containing $`\{1\}`$ and $`\{2\}`$ has 8 events (practice problem P14).

### 8.3 Why not always take all subsets? 🔴

When $`\Omega`$ is a whole interval of real numbers (a waiting time, a temperature), mathematicians proved that some extremely strange subsets cannot be given a "length" consistently, so they cannot have a probability either. The fix is to use a smaller basket: the **Borel σ-algebra** on the real line, built from all intervals by complements and countable unions. It contains every set you will ever meet in practice (intervals, points, their unions). This is where the board's word **"Borel"** comes from; it matters in [Notes 14](14-Random-Variables-PMF-Discrete-Distributions.md)–[15](15-Continuous-Random-Variables-PDF-CDF.md), where probabilities of intervals such as $`P(2 < X \le 3)`$ are computed.

---

## 9. The Probability Function and the Probability Space 🟢

**Board, p.5:** *"P: function."* The board draws an arrow labelled $`P`$ from an event in the basket to a point $`p_A`$ on the interval $`[0, 1]`$.

A **function** is a rule that takes an input and returns exactly one output. Here:

```math
P:\ \mathcal{B} \to [0, 1], \qquad A \mapsto P(A) = p_A, \qquad 0 \le p_A \le 1 .
```

- input: an **event** $`A`$ from the basket $`\mathcal{B}`$;
- output: its **probability** $`P(A)`$, a number from 0 (never) to 1 (certain).

> **Analogy: price tags.** Each item in the basket gets one price tag, and every price lies between 0 and 1. $`P`$ is the pricing rule.

**Board, p.5: the probability space.**

```math
(\Omega,\ \mathcal{B},\ P)
```

| Part | What it is | Question it answers |
|---|---|---|
| $`\Omega`$ | set of all possible outcomes | what can happen? |
| $`\mathcal{B}`$ | collection of events (the basket) | which questions may we ask? |
| $`P`$ | function from events to $`[0, 1]`$ | how likely is each answer? |

A complete probability model of any random experiment is a probability space. For a fair die: $`\Omega = \{1,\dots,6\}`$, $`\mathcal{B}`$ = all 64 subsets, and $`P(A) = |A|/6`$, where $`|A|`$ means "the number of elements in $`A`$".

---

## 10. Classical Probability: Favourable over Total 🟢

**Board, p.5:**

```math
P(A) = \frac{\text{No. of elements in } A}{\text{No. of elements in } \Omega} = \frac{\text{No. of favourable outcomes}}{\text{Total no. of outcomes}} = \frac{|A|}{|\Omega|}
```

"Favourable" just means "in the event we are asking about" (it need not be good news).

**Worked examples.**

1. **Odd on a die.** $`A = \{1,3,5\}`$: $`P(A) = 3/6 = 1/2`$.
2. **At least 5 on a die.** $`\{5, 6\}`$: $`P = 2/6 = 1/3`$.
3. **Sum of two dice equals 7.** List all outcomes as ordered pairs (first die, second die): $`6 \times 6 = 36`$ equally likely pairs. The favourable ones are $`(1,6), (2,5), (3,4), (4,3), (5,2), (6,1)`$: 6 of them, so $`P = 6/36 = 1/6`$.

![The 36 outcomes of two dice, and how many give each sum](images/12_two_dice.png)

### 10.1 The hidden assumption: equally likely outcomes

The formula is only correct when **every outcome in $`\Omega`$ is equally likely** (and $`\Omega`$ is finite). Two classic traps:

- **Sums are not equally likely.** If you wrote $`\Omega = \{2, 3, \dots, 12\}`$ (11 sums) and said $`P(\text{sum}=7) = 1/11`$, you would be wrong: the right panel above shows 7 arises in 6 of the 36 ways and 2 in only 1. The fix is to count in the **finer** sample space of 36 pairs, where outcomes really are equally likely.
- **Counting heads instead of sequences.** Toss two coins: is P(exactly one head) = 1/3, because the results are "0, 1 or 2 heads"? No. In $`\{HH, HT, TH, TT\}`$ one head happens twice (HT, TH), so $`P = 2/4 = 1/2`$. (A famous 18th-century version of this trap is d'Alembert's: he treated H, TH, TT as equally likely and gave 2/3 for "at least one head in two tosses"; the correct answer is 3/4.)

For a **loaded** die, or any experiment without symmetry, outcomes are not equally likely and the classical formula does not apply. We then need the general rules of §11, which only require each outcome's probability to be known: $`P(A) = \sum_{\omega \in A} P(\{\omega\})`$ (add up the probabilities of the outcomes in $`A`$; $`\omega`$, small omega, stands for a single outcome).

---

## 11. The Three Axioms 🟢

An **axiom** is a rule accepted without proof: the starting point from which everything else is proved. **Board, p.6, "Some axioms of probability":**

| # | Axiom | In words |
|---|---|---|
| 1 | $`P(A) \ge 0`$ for any event $`A`$ | probability is never negative |
| 2 | $`P(\Omega) = 1`$ | something certainly happens: $`\Omega`$ is the event with certainty |
| 3 | if $`A \cap B = \emptyset`$ then $`P(A \cup B) = P(A) + P(B)`$ | for events that cannot happen together, probabilities add |

These are the **Kolmogorov axioms** (Andrey Kolmogorov, 1933). Every interpretation in §2 obeys them, which is why they are the common foundation.

> **Analogy: one kilogram of sand.** Spread exactly 1 kg of sand over the sample space. The probability of an event is the weight of sand lying on it.
> * Axiom 1: there is no "negative sand".
> * Axiom 2: the whole space holds the whole kilogram.
> * Axiom 3: the sand on two non-overlapping regions weighs the sum of the two weights.
>
> Every consequence in §12 is obvious for sand, and that intuition is reliable.

**Axiom 3 for many events.** Applying axiom 3 repeatedly gives finite additivity: for pairwise disjoint events $`A_1, \dots, A_n`$ (no two share an outcome),

```math
P(A_1 \cup A_2 \cup \dots \cup A_n) = P(A_1) + P(A_2) + \dots + P(A_n).
```

🔴 Kolmogorov's official version requires this for a **countably infinite** sequence $`A_1, A_2, \dots`$ as well ("countable additivity"). It cannot be derived from the two-event version and is needed for sample spaces such as $`\{0, 1, 2, \dots\}`$ ([Note 14](14-Random-Variables-PMF-Discrete-Distributions.md)).

**Checking a proposed probability model.** On $`\Omega = \{a, b, c\}`$, an assignment of probabilities to single outcomes is valid exactly when every number is ≥ 0 and they add to 1:

| $`P(a)`$ | $`P(b)`$ | $`P(c)`$ | Valid? |
|---|---|---|---|
| 0.2 | 0.5 | 0.3 | ✓ |
| 0.5 | 0.3 | 0.3 | ✗ sum is 1.1, breaks axiom 2 |
| 0.7 | 0.4 | −0.1 | ✗ negative, breaks axiom 1 |

---

## 12. Consequences of the Axioms, with Proofs 🟡

The board lists three consequences (p.6). Here each is proved from the axioms only, in an order where every step uses only what came before.

### 12.1 The complement rule: $`P(A^c) = 1 - P(A)`$

**Board's proof (p.6):** $`A`$ and $`A^c`$ are disjoint and $`A \cup A^c = \Omega`$. So by axioms 3 and 2,

```math
P(A) + P(A^c) = P(A \cup A^c) = P(\Omega) = 1 \quad\Rightarrow\quad P(A^c) = 1 - P(A).
```

> 💡 **The most useful trick in probability.** When "at least one …" is hard, compute "none" and subtract from 1. Three fair coins: P(at least one head) $`= 1 - P(TTT) = 1 - \tfrac18 = \tfrac78`$.

### 12.2 The empty event: $`P(\emptyset) = 0`$

Take $`A = \Omega`$ in §12.1. Its complement is $`\Omega^c = \emptyset`$ (nothing is outside everything), so

```math
P(\emptyset) = 1 - P(\Omega) = 1 - 1 = 0 .
```

### 12.3 Probabilities are at most 1: $`0 \le P(A) \le 1`$

$`P(A) \ge 0`$ is axiom 1. For the upper bound, $`P(A) = 1 - P(A^c)`$ by §12.1, and $`P(A^c) \ge 0`$ by axiom 1, so $`P(A) \le 1`$. (The board lists this as consequence 1, but its proof needs the complement rule, so it is proved after it here.)

### 12.4 Monotonicity 🔴: if $`A \subseteq B`$ then $`P(A) \le P(B)`$

Split $`B`$ into two disjoint pieces: $`A`$ and "$`B`$ but not $`A`$", that is $`B = A \cup (B \cap A^c)`$. By axiom 3, $`P(B) = P(A) + P(B \cap A^c) \ge P(A)`$, since the second term is ≥ 0. A bigger event is never less likely. Example: $`P(\text{roll a 6}) = \tfrac16 \le P(\text{roll an even number}) = \tfrac12`$.

### 12.5 Inclusion–exclusion: $`P(A \cup B) = P(A) + P(B) - P(A \cap B)`$

**Intuition.** Adding $`P(A) + P(B)`$ counts the overlap $`A \cap B`$ **twice**, once inside $`A`$ and once inside $`B`$. Subtract it once.

**Proof** (the board states this result without proof). Cut $`A \cup B`$ into three pieces that do not overlap: "$`A`$ only" $`= A \cap B^c`$, "both" $`= A \cap B`$, "$`B`$ only" $`= B \cap A^c`$. By axiom 3:

```math
\begin{aligned}
P(A) &= P(A \cap B^c) + P(A \cap B) \\
P(B) &= P(B \cap A^c) + P(A \cap B) \\
P(A \cup B) &= P(A \cap B^c) + P(A \cap B) + P(B \cap A^c)
\end{aligned}
```

Add the first two lines: $`P(A) + P(B) = P(A \cup B) + P(A \cap B)`$. Rearrange to get the rule. ∎

**Worked example (die).** $`E`$ = even = $`\{2,4,6\}`$, $`G`$ = at least 4 = $`\{4,5,6\}`$. The overlap is $`E \cap G = \{4, 6\}`$:

```math
P(E \cup G) = \tfrac36 + \tfrac36 - \tfrac26 = \tfrac46 = \tfrac23 .
```

Check directly: $`E \cup G = \{2,4,5,6\}`$, which has 4 of the 6 outcomes ✓.

![Inclusion–exclusion on the die: the overlap {4, 6} is counted twice](images/12_inclusion_exclusion.png)

**Two useful by-products:**

- If $`A`$ and $`B`$ are disjoint, $`P(A \cap B) = P(\emptyset) = 0`$ and the rule reduces to axiom 3.
- **Union bound** 🔴: since $`P(A \cap B) \ge 0`$, $`P(A \cup B) \le P(A) + P(B)`$. It is used throughout machine-learning theory to bound "the chance that *anything* goes wrong".

**Three events** 🔴: add singles, subtract pairs, add back the triple:

```math
P(A\cup B\cup C) = P(A)+P(B)+P(C) - P(A\cap B) - P(A\cap C) - P(B\cap C) + P(A\cap B\cap C).
```

---

## 13. The Impossible Event 🟢

**Board, p.7:**

> Prob. of nothing happening = 0.<br>
> No outcome is NEVER an outcome!<br>
> Event of no-outcome: **Impossible Event**. $`\Rightarrow \{\ \}`$ is called an impossible event.<br>
> Prob. of an impossible event = 0, $`\Rightarrow P(\emptyset) = 0`$.

The idea: every trial of a random experiment produces *some* outcome (that is what "exhaustive" guarantees). So the event "no outcome at all", the empty set $`\emptyset = \{\ \}`$, can never occur. It is called the **impossible event**, and its probability is 0. This agrees with the proof in §12.2: it follows from the axioms, it is not an extra assumption.

> ⚠️ **The converse is false.** Impossible ⇒ probability 0, but probability 0 does **not** mean impossible. Pick a random real number between 0 and 1: the chance of getting *exactly* 0.5 is 0, yet 0.5 is a perfectly possible result. This is the opening topic of the next lecture ([Note 13 §3](13-Conditional-Probability-Independence-Bayes.md#3-impossible-events-vs-zero-probability-events-)), and it matters for continuous quantities ([Note 15](15-Continuous-Random-Variables-PDF-CDF.md)).

---

## 14. 🏭 Real-World Case Studies

### 14.1 Classifiers output a probability distribution

An image classifier for {cat, dog, bird} ends with a **softmax** layer, which turns raw scores into probabilities. Scores $`(2,\ 1,\ 0.1)`$ become $`(0.659,\ 0.242,\ 0.099)`$: every value is ≥ 0 (axiom 1) and they add to 1 (axiom 2). The label set is the sample space, and both of today's rules matter:

- **Exhaustive.** If a photo of a car arrives, the model still has to split its 1.0 among cat, dog and bird. This is why object detectors include a **"background"** class and production systems often add an **"other"** class.
- **Distinct.** If an image can contain a cat *and* a dog, the labels are not mutually exclusive, so a single softmax over {cat, dog} is the wrong model. **Multi-label** classifiers therefore use one yes/no probability per label (each with its own sample space {yes, no}) instead of one softmax.

### 14.2 Monte Carlo simulation: probability by repetition

When counting favourable outcomes is too hard, simulate the experiment many times and use the frequency (§2). In §15, 100 000 simulated rolls of two dice gave sum 7 with frequency 0.16775, against the exact 1/6 ≈ 0.16667. The same idea prices financial options, estimates the reliability of power grids, and lets reinforcement-learning agents estimate how good an action is.

### 14.3 Inclusion–exclusion in analytics

Out of 1000 customers, 300 bought a phone, 200 bought a phone case, 150 bought both. Then P(a random customer bought a phone or a case) $`= 0.30 + 0.20 - 0.15 = 0.35`$, not 0.50. Dashboards that add up segment sizes without removing the overlap overstate reach; the same correction appears in SQL as `COUNT(DISTINCT customer_id)` over an `OR` condition.

### 14.4 Weather forecasts and calibration

"70% chance of rain" is a belief-type probability about one particular day. It can still be checked with frequencies: over all the days a forecaster said 70%, it should have rained on about 70% of them. A forecaster (or a machine-learning model) whose stated probabilities match long-run frequencies is called **calibrated**, an idea that connects the interpretations of §2.

---

## 15. 💻 Code Walkthrough

```python
from itertools import product, combinations, chain
from fractions import Fraction
import numpy as np

# 1. Sample spaces as Python sets
coin = {"H", "T"}
die = {1, 2, 3, 4, 5, 6}
two_dice = set(product(die, repeat=2))
print(len(two_dice))

# 2. All events (subsets) of a sample space: the power set
def power_set(s):
    s = sorted(s)
    return [set(c) for c in chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))]
print([sorted(e) for e in power_set(coin)])
print(len(power_set(die)))

# 3. Classical probability: favourable / total (equally likely outcomes only)
def P(event, omega):
    return Fraction(len(event & omega), len(omega))
A = {1, 3, 5}                                   # odd
E, G = {2, 4, 6}, {4, 5, 6}                     # even, at least 4
print(P(A, die), P(die - A, die))               # P(A), P(A^c)
print(P(E | G, die), P(E, die) + P(G, die) - P(E & G, die))
seven = {o for o in two_dice if sum(o) == 7}
print(P(seven, two_dice))

# 4. Frequency view: simulate and compare
rng = np.random.default_rng(0)
rolls = rng.integers(1, 7, size=(100_000, 2))
print((rolls.sum(axis=1) == 7).mean())
```

Output:

```text
36
[[], ['H'], ['T'], ['H', 'T']]
64
1/2 1/2
2/3 2/3
1/6
0.16775
```

Notes: `Fraction` keeps answers exact (1/6, not 0.1666…); in Python sets `|` is union, `&` intersection and `-` difference, so `die - A` is the complement $`A^c`$; the two printed values on the fifth line confirm inclusion–exclusion; `rng.integers(1, 7)` draws from 1 to 6 (the upper end is excluded).

---

## 16. 🎓 Professor Emphasised

1. Probability is the **mathematical way of quantifying uncertainty**; the class's answers are different views of one idea.
2. A random experiment: the **set of outcomes is known**, the **outcome of a specific trial is not known a priori**.
3. The sample space $`\Omega`$ must be **exhaustive** and its outcomes **distinct**.
4. An **event is a subset** of $`\Omega`$, and probability is assigned to events, as a number in $`[0, 1]`$.
5. A set of $`n`$ elements has **$`2^n`$ subsets** (Y/N for each element; binary listing).
6. $`\mathcal{B}`$, the **"checkout basket"**: the collection of events we attach probabilities to, closed under complements, unions and intersections.
7. The **probability space** $`(\Omega, \mathcal{B}, P)`$: outcomes, events, and the function mapping events to $`[0, 1]`$.
8. **Three axioms**: non-negativity, $`P(\Omega) = 1`$, additivity for disjoint events.
9. **Consequences**: $`0 \le P(A) \le 1`$; $`P(A^c) = 1 - P(A)`$, hence $`P(\emptyset) = 0`$; $`P(A \cup B) = P(A) + P(B) - P(A \cap B)`$.
10. "No outcome is NEVER an outcome": $`\{\ \}`$ is the **impossible event** and has probability 0.

---

## 17. ✏️ Clarifications to the Board

| Page | Written | Correct reading |
|:-:|:--|:--|
| 2 | "apriori" | Two words: **a priori** ("before the trial") |
| 2 | $`\Omega : \{H, T\} \Rightarrow \{\ \}, \{H\}, \{T\}, \{H, T\}`$ | The ⇒ is not an implication. The list is the 4 **events** (subsets) of $`\Omega`$, not a second sample space; only the last one, $`\{H,T\}`$, is $`\Omega`$ itself (§7) |
| 3 | "Outcomes must be distinct" | Means **mutually exclusive**: no single trial can produce two listed outcomes. "No repeated entries" alone is not enough: $`\{\le 3, \ge 3\}`$ has no repeats but fails (§4.1) |
| 5 | $`P(A) = \dfrac{\#A}{\#\Omega}`$ given as *the* probability | Holds only when $`\Omega`$ is finite **and all outcomes are equally likely**; fails for a loaded die and for $`\Omega = \{2,\dots,12\}`$ (sums of two dice) (§10.1) |
| 5 | "$`\mathcal{B}`$: Borel Set → Set of events" | $`\mathcal{B}`$ is a **σ-algebra** (event space), a *collection* of sets. A "Borel set" is one member of the **Borel σ-algebra** on the real line; for a die or coin $`\mathcal{B}`$ is simply all subsets (§8) |
| 5 | $`P(A \in \mathcal{B}) = 0 \le p_A \le 1`$ | Read as: for every event $`A \in \mathcal{B}`$, $`P(A) = p_A`$ with $`0 \le p_A \le 1`$. Written literally, "$`P(A \in \mathcal{B})`$" would be the probability of a statement, and "$`= 0 \le`$" would say $`P = 0`$ (§9) |
| 6 | Axiom 3 stated for two disjoint events (under "*Some* axioms") | Repeating it gives any finite number of disjoint events; Kolmogorov's full axiom requires it for **countably many** disjoint events, which cannot be derived from the two-event version and is needed for infinite $`\Omega`$ (§11) |
| 7 | "No outcome is NEVER an outcome!" | Meaning: "*no outcome*" is never the result of a trial; every trial produces some outcome, so $`\emptyset`$ never occurs. Read word by word, the double negative could be mistaken for "every outcome eventually occurs", which is not meant (§13) |

Correct as written: all the arithmetic ($`2^4 = 16`$, $`2^6 = 64`$, the 16-row binary listing), the complement proof, the three consequences and $`P(\emptyset) = 0`$. Consequence 1 is listed before consequence 2 although its proof ($`P(A) = 1 - P(A^c) \le 1`$) uses it; that is only an ordering choice (§12.3).

---

## 18. ⚠️ Common Confusions

| Confusion | Clarification |
|---|---|
| An outcome and an event are the same thing | An outcome is one result ($`3`$); an event is a **set** of outcomes ($`\{3\}`$, $`\{1,3,5\}`$). Probabilities attach to events |
| $`\emptyset`$ and $`\{\emptyset\}`$ are the same | $`\emptyset`$ has no members; $`\{\emptyset\}`$ has one member (the empty set). The impossible event is $`\emptyset`$ |
| "Favourable / total" works for every experiment | Only for finitely many **equally likely** outcomes |
| Any list of results is a sample space | It must be **exhaustive** (nothing missing) and **mutually exclusive** (no overlaps) |
| $`P(A \cup B) = P(A) + P(B)`$ always | Only if $`A`$ and $`B`$ are disjoint; otherwise subtract $`P(A \cap B)`$ |
| A probability can be 1.2 if something is "very likely" | Never: $`0 \le P(A) \le 1`$ |
| Probability 0 means impossible | Impossible ⇒ 0, but not the reverse ([Note 13](13-Conditional-Probability-Independence-Bayes.md#3-impossible-events-vs-zero-probability-events-)) |
| Disjoint events are "independent" | Usually the opposite: if disjoint $`A`$ happens, $`B`$ *cannot*, so knowing one tells you a lot about the other. Two disjoint events that both have positive probability are never independent ([Note 13](13-Conditional-Probability-Independence-Bayes.md#8-independent-events-)) |
| The sample space is fixed by the physical action | It depends on **what you record**: two tosses give $`\{HH,HT,TH,TT\}`$ or $`\{0,1,2\}`$ |
| A long run of heads makes tails "due" | The coin has no memory; the long-run proportion settles because of *many* future tosses, not by compensating for past ones |

---

## 19. 📝 Practice Problems

Difficulty: 🟢 basic · 🟡 exam-standard · 🔴 challenging / beyond the lecture. Every answer was checked in Python.

<details>
<summary><b>P1.</b> 🟢 Write the sample space for tossing a coin twice and recording the sequence of faces. How many outcomes?</summary>

$`\Omega = \{HH, HT, TH, TT\}`$: 4 outcomes. Order matters: HT (head first) and TH (tail first) are different outcomes.

</details>

<details>
<summary><b>P2.</b> 🟢 How many events does the sample space of P1 have?</summary>

It has 4 outcomes, so $`2^4 = 16`$ subsets, i.e. 16 events (including $`\emptyset`$ and $`\Omega`$).

</details>

<details>
<summary><b>P3.</b> 🟢 Which of these are valid sample spaces for rolling a die? (a) {odd, even} (b) {1, 2, 3, 4, 5} (c) {≤ 3, ≥ 3} (d) {1, 2, 3, 4, 5, 6}</summary>

(a) valid (exhaustive and mutually exclusive, just coarse). (b) invalid: not exhaustive, 6 is missing. (c) invalid: not mutually exclusive, a 3 is in both. (d) valid.

</details>

<details>
<summary><b>P4.</b> 🟢 A fair die is rolled. Find P(the face is at least 5).</summary>

Favourable outcomes $`\{5, 6\}`$: $`P = 2/6 = 1/3`$.

</details>

<details>
<summary><b>P5.</b> 🟢 If P(A) = 0.3, what is P(not A)?</summary>

Complement rule: $`P(A^c) = 1 - 0.3 = 0.7`$.

</details>

<details>
<summary><b>P6.</b> 🟢 Can these be probabilities? (a) P(A) = −0.1 (b) P(A) = 1.2 (c) P(A) = 0</summary>

(a) No, breaks axiom 1 (non-negative). (b) No, above 1 (§12.3). (c) Yes, e.g. the impossible event.

</details>

<details>
<summary><b>P7.</b> 🟢 Two fair dice are rolled. Find P(sum = 7) and P(sum = 2).</summary>

36 equally likely ordered pairs. Sum 7: $`(1,6),(2,5),(3,4),(4,3),(5,2),(6,1)`$, so $`6/36 = 1/6`$. Sum 2: only $`(1,1)`$, so $`1/36`$.

</details>

<details>
<summary><b>P8.</b> 🟡 A student says "two dice have 11 possible sums, 2 to 12, so P(sum = 7) = 1/11." What is wrong?</summary>

The 11 sums are not equally likely, so "favourable / total" cannot be used on that sample space. Using the 36 equally likely pairs, P(sum = 7) = 6/36 = 1/6 ≈ 0.167, not 1/11 ≈ 0.091.

</details>

<details>
<summary><b>P9.</b> 🟡 Two fair coins are tossed. Is P(exactly one head) equal to 1/3?</summary>

No (the "count the heads" trap, §10.1). In $`\{HH, HT, TH, TT\}`$ exactly one head occurs in HT and TH: $`P = 2/4 = 1/2`$.

</details>

<details>
<summary><b>P10.</b> 🟡 P(A) = 0.5, P(B) = 0.4, P(A ∩ B) = 0.2. Find P(A ∪ B), P(neither), P(A but not B).</summary>

* $`P(A \cup B) = 0.5 + 0.4 - 0.2 = 0.7`$.
* $`P(\text{neither}) = P((A\cup B)^c) = 1 - 0.7 = 0.3`$.
* $`P(A \cap B^c) = P(A) - P(A \cap B) = 0.5 - 0.2 = 0.3`$.

</details>

<details>
<summary><b>P11.</b> 🟡 Can A and B be disjoint if P(A) = 0.6 and P(B) = 0.7? What is the smallest possible P(A ∩ B)?</summary>

If disjoint, $`P(A \cup B) = 0.6 + 0.7 = 1.3 > 1`$, impossible. Since $`P(A \cup B) \le 1`$, inclusion–exclusion gives $`P(A \cap B) = 0.6 + 0.7 - P(A \cup B) \ge 1.3 - 1 = 0.3`$. The smallest possible overlap is 0.3.

</details>

<details>
<summary><b>P12.</b> 🟡 One card is drawn from a standard 52-card deck (4 suits of 13 ranks; one king per suit). Find P(heart or king).</summary>

$`P(\text{heart}) = 13/52`$, $`P(\text{king}) = 4/52`$, $`P(\text{king of hearts}) = 1/52`$. Inclusion–exclusion: $`\frac{13 + 4 - 1}{52} = \frac{16}{52} = \frac{4}{13}`$.

</details>

<details>
<summary><b>P13.</b> 🟡 In a class of 60, 35 take ML, 30 take SNLP and 15 take both. A student is picked at random. Find P(takes at least one) and P(takes neither).</summary>

$`P(\text{at least one}) = \frac{35 + 30 - 15}{60} = \frac{50}{60} = \frac56`$. $`P(\text{neither}) = 1 - \frac56 = \frac16`$ (10 students).

</details>

<details>
<summary><b>P14.</b> 🟡 On a die, find the smallest event space containing {1} and {2}. How many events does it have?</summary>

The rules force all complements and unions. The space is cut into three "atoms" that cannot be split further: $`\{1\}`$, $`\{2\}`$, $`\{3,4,5,6\}`$. Every event is a union of some of these atoms, giving $`2^3 = 8`$ events: $`\emptyset`$, $`\{1\}`$, $`\{2\}`$, $`\{3,4,5,6\}`$, $`\{1,2\}`$, $`\{1,3,4,5,6\}`$, $`\{2,3,4,5,6\}`$, $`\Omega`$. (Checked in Python: closed under complement and union.)

</details>

<details>
<summary><b>P15.</b> 🟡 In the binary listing of the subsets of {x₁, x₂, x₃, x₄}, which subset does 1011 stand for, and in which row (counting from row 0) is it?</summary>

1 for $`x_1`$, 0 for $`x_2`$, 1 for $`x_3`$, 1 for $`x_4`$: the subset $`\{x_1, x_3, x_4\}`$. Binary 1011 = 8 + 2 + 1 = 11, so it is row 11 (the 12th row).

</details>

<details>
<summary><b>P16.</b> 🟡 How many subsets of {1, 2, 3, 4, 5, 6} have exactly 2 elements? Check that the counts over all sizes add to 64.</summary>

$`\binom{6}{2} = \frac{6\cdot5}{2} = 15`$. All sizes: $`1 + 6 + 15 + 20 + 15 + 6 + 1 = 64 = 2^6`$ ✓.

</details>

<details>
<summary><b>P17.</b> 🟡 Prove from the axioms that P(A) ≤ 1 for every event A.</summary>

$`A`$ and $`A^c`$ are disjoint with union $`\Omega`$, so $`P(A) + P(A^c) = P(\Omega) = 1`$ (axioms 3, 2). Since $`P(A^c) \ge 0`$ (axiom 1), $`P(A) = 1 - P(A^c) \le 1`$. ∎

</details>

<details>
<summary><b>P18.</b> 🟡 Three fair coins are tossed. Find P(at least one head).</summary>

Complement: "no head" is TTT, 1 of the $`2^3 = 8`$ equally likely outcomes. $`P = 1 - \frac18 = \frac78`$.

</details>

<details>
<summary><b>P19.</b> 🟡 On Ω = {a, b, c}, P({a}) = 0.2 and P({b}) = 0.5. Find P({c}) and P({a, c}).</summary>

The outcome probabilities must add to 1: $`P(\{c\}) = 1 - 0.2 - 0.5 = 0.3`$. $`\{a\}`$ and $`\{c\}`$ are disjoint, so $`P(\{a,c\}) = 0.2 + 0.3 = 0.5`$.

</details>

<details>
<summary><b>P20.</b> 🔴 Prove monotonicity: if A ⊆ B then P(A) ≤ P(B).</summary>

$`B = A \cup (B \cap A^c)`$, and the two pieces are disjoint. Axiom 3: $`P(B) = P(A) + P(B \cap A^c)`$. The last term is ≥ 0 by axiom 1, so $`P(B) \ge P(A)`$. ∎

</details>

<details>
<summary><b>P21.</b> 🔴 A number is chosen uniformly at random from 1 to 100. Find P(it is divisible by 2, 3 or 5).</summary>

Three-event inclusion–exclusion with counts: divisible by 2: 50; by 3: 33; by 5: 20; by 6: 16; by 10: 10; by 15: 6; by 30: 3.

```math
50 + 33 + 20 - 16 - 10 - 6 + 3 = 74 \quad\Rightarrow\quad P = 74/100 = 0.74 .
```

(A direct count in Python also gives 74.)

</details>

<details>
<summary><b>P22.</b> 🔴 Birthday problem: in a group of 23 people, find P(at least two share a birthday). Assume 365 equally likely birthdays and ignore leap years.</summary>

Complement: P(all different) $`= \frac{365}{365}\cdot\frac{364}{365}\cdots\frac{343}{365}`$ (each new person avoids all earlier birthdays). So

```math
P(\text{shared}) = 1 - \prod_{i=0}^{22}\frac{365 - i}{365} \approx 0.5073 .
```

More than a coin flip, with only 23 people: the number of *pairs*, $`\binom{23}{2} = 253`$, is large.

</details>

---

## 20. 🧾 Cheat Sheet

- **Random experiment:** known set of outcomes, unknown result of a specific trial.
- **Sample space $`\Omega`$:** all outcomes; must be **exhaustive** and **mutually exclusive**.
- **Event:** a subset of $`\Omega`$. $`\Omega`$ = sure event, $`\emptyset`$ = impossible event.
- **Set language:** $`\cup`$ or · $`\cap`$ and · $`A^c`$ not · disjoint: $`A \cap B = \emptyset`$.
- **Counting:** $`n`$ outcomes ⇒ $`2^n`$ events; exactly $`k`$ elements: $`\binom{n}{k}`$.
- **Event space $`\mathcal{B}`$ (σ-algebra):** contains $`\Omega`$, closed under complement and (countable) union. Finite $`\Omega`$: take all subsets.
- **Probability space:** $`(\Omega, \mathcal{B}, P)`$, with $`P: \mathcal{B} \to [0, 1]`$.
- **Classical:** $`P(A) = |A| / |\Omega|`$, only for finitely many equally likely outcomes.
- **Axioms:** $`P(A) \ge 0`$; $`P(\Omega) = 1`$; disjoint ⇒ $`P(A \cup B) = P(A) + P(B)`$.
- **Consequences:** $`P(A^c) = 1 - P(A)`$; $`P(\emptyset) = 0`$; $`0 \le P(A) \le 1`$; $`A \subseteq B \Rightarrow P(A) \le P(B)`$; $`P(A \cup B) = P(A) + P(B) - P(A \cap B) \le P(A) + P(B)`$.
- **Trick:** "at least one" = 1 − "none".

```python
from fractions import Fraction
import numpy as np
die = set(range(1, 7))
P = lambda ev: Fraction(len(ev), len(die))      # classical: equally likely faces
print(P({2, 4, 6}), 1 - P({6}))                 # P(even), P(not a six)
rolls = np.random.default_rng(1).integers(1, 7, 60_000)
print((rolls == 6).mean())                      # long-run frequency of a six
```

```text
1/2 5/6
0.16411666666666666
```

---

## 21. 📚 Go Deeper: Curated Links

| Topic | Why | Link |
|---|---|---|
| Interactive basics | Visual, clickable introduction to chance, outcomes and the frequency view | [Seeing Theory: Basic Probability (Brown University)](https://seeing-theory.brown.edu/basic-probability/index.html) |
| Full course | Tsitsiklis's lectures; Lecture 1 (L01) covers exactly today's material (sample spaces, axioms). Tsitsiklis is one of the course's references (board, p.20) | [MIT OCW RES.6-012: Introduction to Probability](https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/) |
| Classic MIT course | Same instructor, with problem sets and solutions | [MIT OCW 6.041: Probabilistic Systems Analysis and Applied Probability](https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/) |
| Free textbook | Blitzstein & Hwang, *Introduction to Probability*, ch. 1 (naive definition, axioms, counting) | [probabilitybook.net (free PDF)](https://probabilitybook.net/) |
| ML-oriented text | Ch. 6 (probability and distributions) in an ML context | [Mathematics for Machine Learning (free)](https://mml-book.github.io/) |
| The axioms | Statement, consequences and proofs | [Wikipedia: Probability axioms](https://en.wikipedia.org/wiki/Probability_axioms) |
| σ-algebras | The precise definition behind the "checkout basket" | [Wikipedia: σ-algebra](https://en.wikipedia.org/wiki/%CE%A3-algebra) |
| Inclusion–exclusion | The general n-event formula | [Wikipedia: Inclusion–exclusion principle](https://en.wikipedia.org/wiki/Inclusion%E2%80%93exclusion_principle) |
| Birthday problem | Many variations of P22 | [Wikipedia: Birthday problem](https://en.wikipedia.org/wiki/Birthday_problem) |
| Simulation in NumPy | The random generator used in §15 | [NumPy: Random Generator](https://numpy.org/doc/stable/reference/random/generator.html) |

---
⬅️ [11 · Orthogonal Complements & Normal Equations](11-Orthogonal-Complements-Normal-Equations.md) · [Index](README.md) · ➡️ [13 · Conditional Probability, Independence & Bayes](13-Conditional-Probability-Independence-Bayes.md)
