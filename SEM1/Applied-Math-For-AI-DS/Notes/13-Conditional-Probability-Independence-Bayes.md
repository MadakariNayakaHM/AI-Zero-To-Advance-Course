# 13 · Conditional Probability, Independence & Bayes' Theorem

> **Course:** Applied Mathematics for Data Science & AI · Dr. Arulalan Rajan
>
> **Lectures:** 11 November 2026 and 16 November 2026
>
> **Sources:** handwritten notes *Probability & Random Variables*, pp. 8–20 ([typed transcription](00b-Probability-Handwritten-Notes-Transcribed.md#page-8)); no class transcript.
>
> **Figures:** [`code/figures_13.py`](code/figures_13.py). Every number in this note was checked in Python (exact fractions where possible).
>
> **Before this:** [Note 12](12-Probability-Foundations-Sample-Spaces-Axioms.md) (random experiments, sample spaces, events, the axioms of probability). **After this:** [Note 14](14-Random-Variables-PMF-Discrete-Distributions.md) (random variables, PMF) and [Note 15](15-Continuous-Random-Variables-PDF-CDF.md) (PDF, CDF).
>
> **Level:** 🟢 Basic → 🟡 Intermediate → 🔴 Advanced. §15 (base-rate fallacy) and parts of §8 (pairwise vs mutual independence) go beyond the board.

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Quick Refresher from Note 12](#2-quick-refresher-from-note-12-)
3. [Impossible Events vs Zero-Probability Events](#3-impossible-events-vs-zero-probability-events-)
4. [Disjoint vs Mutually Exclusive](#4-disjoint-vs-mutually-exclusive-)
5. [How Much Does One Event Tell You About Another?](#5-how-much-does-one-event-tell-you-about-another-)
6. [Conditional Probability](#6-conditional-probability-)
7. [Prior and Posterior Probabilities](#7-prior-and-posterior-probabilities-)
8. [Independent Events](#8-independent-events-)
9. [Two Special Cases: Subsets and Conditioning on Ω](#9-two-special-cases-subsets-and-conditioning-on-ω-)
10. [The Multiplication Rule and Bayes' Rule](#10-the-multiplication-rule-and-bayes-rule-)
11. [Partitions](#11-partitions-)
12. [The Law of Total Probability](#12-the-law-of-total-probability-)
13. [Bayes' Theorem: the Late-to-Office Example](#13-bayes-theorem-the-late-to-office-example-)
14. [Posterior = Likelihood × Prior / Evidence](#14-posterior--likelihood--prior--evidence-)
15. [The Base-Rate Fallacy](#15-the-base-rate-fallacy-)
16. [Real-World Case Studies](#16--real-world-case-studies)
17. [Code Walkthrough](#17--code-walkthrough)
18. [Professor Emphasised](#18--professor-emphasised)
19. [Clarifications to the Board](#19-️-clarifications-to-the-board)
20. [Common Confusions](#20-️-common-confusions)
21. [Practice Problems](#21--practice-problems)
22. [Cheat Sheet](#22--cheat-sheet)
23. [Go Deeper](#23--go-deeper-curated-links)

---

## 1. Big Picture

[Note 12](12-Probability-Foundations-Sample-Spaces-Axioms.md) answered: *how likely is an event?* These two lectures answer the next, far more useful question: **how should a probability change when we learn something?**

You wake up, look out of the window and see dark clouds. The chance of rain *today* was maybe 30% a minute ago; now it feels like 80%. Nothing about the world changed: **your information** changed. Conditional probability is the mathematics of that update, and Bayes' theorem is the recipe for running it backwards ("I was late. What was the most likely reason?").

```mermaid
flowchart LR
    A["Zero probability<br/>vs impossible"] --> B["Mutually exclusive:<br/>complete update"]
    B --> C["Conditional probability<br/>P of A given B"]
    C --> D["Independent:<br/>no update"]
    C --> E["Prior → posterior"]
    E --> F["Multiplication rule<br/>and Bayes' rule"]
    F --> G["Partition of Ω"]
    G --> H["Law of total probability"]
    H --> I["Bayes' theorem<br/>posterior = likelihood × prior / evidence"]
```

Why a data scientist cares:

| Idea from these lectures | Where it shows up |
|---|---|
| Conditional probability | every classifier outputs $`P(\text{class}\mid\text{features})`$; language models output $`P(\text{next word}\mid\text{previous words})`$ |
| Independence | Naive Bayes assumes features are independent given the class; random train/test splits assume samples are independent |
| Law of total probability | computing an overall rate from per-group rates (overall defect rate from per-machine rates; mixture models) |
| Bayes' theorem | spam filters, medical diagnosis, Bayesian A/B testing, updating a model's beliefs as data arrives |
| Prior vs posterior | Bayesian machine learning; regularisation is a prior on the weights |

---

## 2. Quick Refresher from Note 12 🟢

Only four facts from [Note 12](12-Probability-Foundations-Sample-Spaces-Axioms.md) are needed here:

* A **random experiment** has a known set of possible outcomes, but we can't know in advance which one will happen.
* The **sample space** $`\Omega`$ (Greek capital omega) is the set of all possible outcomes. Rolling a die: $`\Omega = \{1,2,3,4,5,6\}`$.
* An **event** is a subset of $`\Omega`$, e.g. "even" $`= \{2,4,6\}`$. $`A\cap B`$ ("A and B") is the set of outcomes in both; $`A\cup B`$ ("A or B") is the set of outcomes in at least one; $`A^c`$ ("not A", the **complement**) is the set of outcomes not in $`A`$; $`\emptyset`$ is the empty set.
* The **axioms**: $`P(A)\ge 0`$; $`P(\Omega) = 1`$; if $`A\cap B=\emptyset`$ then $`P(A\cup B) = P(A)+P(B)`$. From these, $`P(\emptyset) = 0`$.

When all $`n(\Omega)`$ outcomes are **equally likely**, $`P(A) = \dfrac{n(A)}{n(\Omega)}`$, where $`n(\cdot)`$ means "number of elements in".

---

## 3. Impossible Events vs Zero-Probability Events 🟢→🟡

**Board, p.8.** *Recall: $`P(\emptyset) = 0`$, the impossible event. All impossible events have zero probability. However, all zero-probability events are not impossible.* The board shows intervals $`[a_1,b_1]`$, $`[a_2,b_2]`$, $`[a_3,b_3]`$ shrinking until the last one is a single point $`[a_4,a_4]`$.

**Intuition.** Throw a dart at a ruler from 0 to 1 m, every spot equally likely. What is the chance it lands on *exactly* 0.5 m, to infinitely many decimal places? There are infinitely many points, so each single point gets probability 0. Yet the dart lands *somewhere*, and that somewhere also had probability 0. So "probability 0" cannot mean "cannot happen".

**The shrinking-interval argument (the board's picture, worked out).** Pick a point uniformly at random in $`[0,1]`$. The chance of landing in an interval is its width:

| Interval around 0.5 | Width | Probability |
|---|--:|--:|
| $`[0.0,\ 1.0]`$ | 1 | 1 |
| $`[0.45,\ 0.55]`$ | 0.1 | 0.1 |
| $`[0.495,\ 0.505]`$ | 0.01 | 0.01 |
| $`[0.4995,\ 0.5005]`$ | 0.001 | 0.001 |
| $`[0.5,\ 0.5]`$ (one point) | 0 | **0** |

The point $`\{0.5\}`$ sits inside every one of these intervals, so its probability is at most every one of these numbers, so it must be 0. But 0.5 is a perfectly possible outcome.

![Shrinking intervals](images/13_shrinking_intervals.png)

| | Impossible event | Zero-probability event |
|---|---|---|
| Definition | the event contains **no outcome**: $`A = \emptyset`$ | $`P(A) = 0`$ |
| Can it happen? | never | yes, it can (it just has no "weight") |
| Example | rolling a 7 on a six-sided die | a uniform random number being exactly 0.5 |
| Relationship | impossible ⇒ probability 0 | probability 0 ⇏ impossible |

This only matters for **continuous** quantities (lengths, times, weights; [Note 15](15-Continuous-Random-Variables-PDF-CDF.md)). With finitely many outcomes, each possible outcome usually has positive probability, and then probability 0 really does mean impossible.

> 🔴 The board labels zero-probability events "**Rare events!**". Be careful with the word: in everyday and engineering use, a *rare* event has a **small positive** probability (a 1-in-a-million crash). A zero-probability event is "almost never", a stronger idea. Mathematicians say such an event happens **almost never**, and its complement **almost surely** (§19).

---

## 4. Disjoint vs Mutually Exclusive 🟡

**Board, p.9.**

* **Disjoint events:** $`A\cap B = \emptyset`$, so $`P(A\cap B) = P(\emptyset) = 0`$.
* **Mutually exclusive (M.E.) events:** $`P(A\cap B) = 0`$.
* Example: $`I_1 = (2,3]`$ and $`I_2 = [3,4)`$ on the real line. They **overlap** in exactly one point, $`I_1\cap I_2 = \{3\}`$.
* *"For all practical purposes, disjoint & M.E. events are the same!"*

**Reading the brackets.** $`(2,3]`$ means "all numbers bigger than 2 and up to and including 3": a round bracket leaves the end-point out, a square bracket keeps it in. So $`(2,3]`$ contains 3, $`[3,4)`$ contains 3, and they share that single point.

**What the board is saying.** The two definitions differ in the same way as §3:

* *Disjoint* is a statement about **sets**: no shared outcome at all.
* *Mutually exclusive* (in the board's sense) is a statement about **probability**: the shared part has probability 0.

Disjoint ⇒ mutually exclusive, always. The converse fails exactly when the overlap is a non-empty zero-probability set, like $`\{3\}`$ for a continuous random number.

**Worked example.** Let $`X`$ be a number chosen uniformly in $`[0,10]`$ (each unit of length has probability $`1/10`$).

* $`P(I_1) = P(2 < X \le 3) = 0.1`$, $`P(I_2) = P(3\le X<4) = 0.1`$.
* $`P(I_1\cap I_2) = P(X = 3) = 0`$, so they are mutually exclusive in the board's sense, though not disjoint.
* So the addition rule still works: $`P(I_1\cup I_2) = P(2<X<4) = 0.2 = 0.1 + 0.1`$.

But change the experiment: let $`X`$ be equally likely to be 2, 3 or 4 (a discrete experiment). Now $`P(I_1\cap I_2) = P(X=3) = \tfrac13 \ne 0`$: the same two sets are **not** mutually exclusive. Whether "overlap of probability 0" holds depends on the probability law, not just the sets.

> **In standard textbooks**, "mutually exclusive" is simply another name for "disjoint" ($`A\cap B=\emptyset`$). The board's finer distinction is the "almost surely disjoint" idea; it never changes a calculation, which is why the board says they are the same for all practical purposes.

---

## 5. How Much Does One Event Tell You About Another? 🟢

**Board, pp.10–11.** *Mutually exclusive events are a pair of events such that the occurrence of one gives complete information about the non-occurrence of the other. Two events are independent if the occurrence of one does not give any update about the other: no learning.* Then the board draws a line:

```mermaid
flowchart LR
    ME["Mutually exclusive<br/>P(A∩B) = 0<br/>complete update"] --- PU["Partial update<br/>P(A|B) = P(A∩B)/P(B)"] --- IND["Independent<br/>P(A∩B) = P(A)P(B)<br/>no update"]
```

**Everyday version.** Think of what learning B does to your belief in A:

| Situation | Example | What learning B tells you about A |
|---|---|---|
| Mutually exclusive | one die: A = "roll is 1", B = "roll is 2" | B happened ⇒ A **certainly did not**. Complete information |
| Partial update | one die: A = "even", B = "greater than 3" | B happened ⇒ A becomes **more likely** (from 1/2 to 2/3), but not certain |
| Independent | two coins: A = "first coin heads", B = "second coin heads" | B happened ⇒ **nothing changes**; A is still 1/2 |

The middle of the line, "partial update", is measured by **conditional probability**, the subject of the next section. The two ends are special cases: $`P(A\mid B) = 0`$ at the M.E. end, $`P(A\mid B) = P(A)`$ at the independent end.

> 🟡 **Watch out:** the line can mislead in one way. Mutually exclusive and independent are *opposite* ends, so two events with positive probabilities can **never** be both. If $`P(A)>0`$ and $`P(B)>0`$ and they are mutually exclusive, then $`P(A\cap B) = 0 \ne P(A)P(B)`$, so they are **dependent**: in fact, very strongly dependent. (Also, a partial update can push $`P(A)`$ *down* as well as up; the line is a picture of "how much you learn", not a number scale.)

---

## 6. Conditional Probability 🟢

**Board, pp.11–12.** *Event $`B`$ has occurred ⇒ new sample space $`= B`$.*

```math
P(A\mid B) = \frac{P(A\cap B)}{P(B)}\qquad\text{"probability of } A \text{ given } B\text{"}
```

**Notation.** The vertical bar $`\mid`$ is read "given". $`P(A\mid B)`$ is the probability that $`A`$ happens **when we already know** $`B`$ happened. It is only defined when $`P(B)>0`$ (you can't condition on something that can't occur).

**Intuition: zoom in.** Once you know $`B`$ happened, every outcome outside $`B`$ is ruled out. $`B`$ becomes your whole world (the "new sample space"). Inside that new world, $`A`$ can only happen through the part $`A\cap B`$. Dividing by $`P(B)`$ re-scales the new world so its total probability is 1 again.

**Board, p.12: the counting version.** With equally likely outcomes,

```math
P(A\mid B) = \frac{n(A\cap B)/n(\Omega)}{n(B)/n(\Omega)} = \frac{n(A\cap B)}{n(B)}
```

"Of the outcomes still possible, what fraction are in $`A`$?"

**Worked example 1 (one die).** $`A`$ = even $`= \{2,4,6\}`$, $`B`$ = greater than 3 $`= \{4,5,6\}`$.

1. $`A\cap B = \{4,6\}`$, so $`P(A\cap B) = 2/6`$.
2. $`P(B) = 3/6`$.
3. $`P(A\mid B) = \dfrac{2/6}{3/6} = \dfrac23`$. (Counting: 2 of the 3 remaining outcomes are even.)

Before knowing $`B`$, $`P(A) = 1/2`$. Learning "greater than 3" raised it to $`2/3`$: a partial update.

**Worked example 2 (two dice).** $`A`$ = "sum is 8", $`B`$ = "first die shows 3".

1. $`\Omega`$ has $`6\times6 = 36`$ equally likely pairs. $`A = \{(2,6),(3,5),(4,4),(5,3),(6,2)\}`$, so $`P(A) = 5/36 \approx 0.139`$.
2. $`B`$ is the 6 pairs $`(3,1),\dots,(3,6)`$. Only $`(3,5)`$ is also in $`A`$.
3. $`P(A\mid B) = \dfrac{1}{6} \approx 0.167`$.

![Conditioning shrinks the sample space](images/13_conditioning_two_dice.png)

**Conditional probability is a genuine probability.** 🟡 For a fixed $`B`$ with $`P(B)>0`$, the rule $`A\mapsto P(A\mid B)`$ satisfies all three axioms: it is $`\ge 0`$; $`P(\Omega\mid B) = P(B)/P(B) = 1`$; and for disjoint $`A_1, A_2`$, $`P(A_1\cup A_2\mid B) = P(A_1\mid B)+P(A_2\mid B)`$ (Practice P16). So every rule from [Note 12](12-Probability-Foundations-Sample-Spaces-Axioms.md) (complements, inclusion–exclusion) works inside a conditional world, e.g. $`P(A^c\mid B) = 1 - P(A\mid B)`$.

---

## 7. Prior and Posterior Probabilities 🟢

**Board, p.12.**

* $`P(A)`$ and $`P(B)`$ are **prior probabilities**: *"fixed once we know $`\Omega`$ and define $`A`$ and $`B`$."*
* $`P(A\mid B)`$ and $`P(B\mid A)`$ are **posterior** (or **updated**) probabilities: *"probability after the occurrence of an event."*

"Prior" is Latin for *before*, "posterior" for *after*: before and after the new information arrives.

| | Prior | Posterior |
|---|---|---|
| Written | $`P(A)`$ | $`P(A\mid B)`$ |
| Meaning | belief in $`A`$ before learning anything | belief in $`A`$ after learning $`B`$ happened |
| Die example (§6) | $`P(\text{even}) = 1/2`$ | $`P(\text{even}\mid >3) = 2/3`$ |
| Weather example | chance of rain today: 30% | chance of rain given dark clouds: higher |

> 🟡 "Fixed once we know $`\Omega`$" also needs the **probability law** (how likely each outcome is): a loaded die has the same $`\Omega`$ as a fair one but different priors.

---

## 8. Independent Events 🟢→🟡

**Board, p.13.** *Revisiting independent events ⇒ posterior probability = prior probability. Occurrence of one gives no update about the other.*

```math
P(A\mid B) = \frac{P(A\cap B)}{P(B)} = P(A),\qquad P(B\mid A) = \frac{P(A\cap B)}{P(A)} = P(B)
\quad\Longrightarrow\quad
\boxed{P(A\cap B) = P(A)\,P(B)}
```

**Intuition.** Two coin tosses: the coin has no memory, so knowing the first toss tells you nothing about the second. Learning $`B`$ leaves $`A`$'s probability exactly where it was.

**The official definition.** $`A`$ and $`B`$ are **independent** if $`P(A\cap B) = P(A)P(B)`$. The product form is preferred because it is symmetric and still works when $`P(A)`$ or $`P(B)`$ is 0 (where $`P(A\mid B)`$ isn't defined).

**How to test independence: compute both sides.**

| Experiment | A | B | $`P(A\cap B)`$ | $`P(A)P(B)`$ | Independent? |
|---|---|---|--:|--:|:-:|
| one die | even $`\{2,4,6\}`$ | $`>3`$ $`\{4,5,6\}`$ | $`2/6 = 1/3`$ | $`1/2\cdot1/2 = 1/4`$ | ✗ |
| one card from 52 | King | Heart | $`1/52`$ | $`\frac{4}{52}\cdot\frac{13}{52} = \frac{1}{52}`$ | ✓ |
| two dice | sum is 7 | first die is 3 | $`1/36`$ | $`\frac{6}{36}\cdot\frac{6}{36} = \frac{1}{36}`$ | ✓ |
| two dice | sum is 8 | first die is 3 | $`1/36`$ | $`\frac{5}{36}\cdot\frac{6}{36} = \frac{5}{216}`$ | ✗ |
| one die | roll is 1 | roll is 2 | 0 | $`1/36`$ | ✗ (mutually exclusive) |

The two-dice rows are a nice surprise: "sum is 7" is independent of the first die (whatever the first die shows, exactly one value of the second die makes 7), but "sum is 8" is not (if the first die is 1, a sum of 8 is impossible).

> 💡 **Independence is about probabilities, not about pictures.** In a Venn diagram, independent events must **overlap** (with positive probabilities). Events that don't overlap are mutually exclusive, which is the opposite of independent (§5).

**Useful consequence.** 🟡 If $`A`$ and $`B`$ are independent, so are $`A`$ and $`B^c`$ ("not B"):
$`P(A\cap B^c) = P(A) - P(A\cap B) = P(A) - P(A)P(B) = P(A)\,(1-P(B)) = P(A)P(B^c)`$.

**More than two events.** 🔴 Events $`A, B, C`$ are **(mutually) independent** if *every* sub-collection multiplies: $`P(A\cap B) = P(A)P(B)`$, $`P(A\cap C)=P(A)P(C)`$, $`P(B\cap C)=P(B)P(C)`$ **and** $`P(A\cap B\cap C) = P(A)P(B)P(C)`$. The pairs alone are not enough: see Practice P17, where three events are independent in pairs but not all together.

---

## 9. Two Special Cases: Subsets and Conditioning on Ω 🟢

**Board, p.13: if $`A`$ is a subset of $`B`$.** The picture shows $`A`$ drawn inside $`B`$, so whenever $`A`$ happens, $`B`$ happens too. Then $`A\cap B = A`$ and

```math
P(B\mid A) = \frac{P(A\cap B)}{P(A)} = \frac{P(A)}{P(A)} = 1 \qquad (P(A)>0)
```

"If you know you rolled a 6, you are certain you rolled an even number." The other direction is not 1: $`P(A\mid B) = P(A)/P(B)`$, e.g. $`P(6\mid\text{even}) = \frac{1/6}{1/2} = \frac13`$.

**Board, p.14: every probability is conditional on Ω.** Since $`A\subseteq\Omega`$, $`A = A\cap\Omega`$, and $`P(\Omega) = 1`$:

```math
P(A) = \frac{P(A\cap\Omega)}{1} = \frac{P(A\cap\Omega)}{P(\Omega)} = P(A\mid\Omega)
```

An "ordinary" probability is a conditional probability where the only thing you know is that *something* in $`\Omega`$ happened. Conditioning on $`B`$ just replaces $`\Omega`$ by a smaller world.

---

## 10. The Multiplication Rule and Bayes' Rule 🟢

**Board, p.15 (16 Nov).** Rearranging the definition of conditional probability two ways:

```math
P(A\mid B) = \frac{P(A\cap B)}{P(B)} \;\Rightarrow\; P(A\cap B) = P(A\mid B)\,P(B)
```
```math
P(B\mid A) = \frac{P(A\cap B)}{P(A)} \;\Rightarrow\; P(A\cap B) = P(B\mid A)\,P(A)
```

Both right-hand sides equal $`P(A\cap B)`$, so they equal each other:

```math
P(B\mid A)\,P(A) = P(A\mid B)\,P(B)
\quad\Longrightarrow\quad
\boxed{P(B\mid A) = \frac{P(A\mid B)\,P(B)}{P(A)}},\qquad
\boxed{P(A\mid B) = \frac{P(B\mid A)\,P(A)}{P(B)}}
```

**The multiplication rule** $`P(A\cap B) = P(A\mid B)P(B)`$ says: "the chance both happen = the chance B happens × the chance A then happens too". 🟡 It chains: drawing three aces in a row from a 52-card deck without putting cards back,

```math
P(\text{3 aces}) = \frac{4}{52}\cdot\frac{3}{51}\cdot\frac{2}{50} = \frac{24}{132600} = \frac{1}{5525}
```

**Bayes' rule** turns a conditional probability around. It is useful because one direction is often easy to know and the other is the one we want:

| Easy to know (from experience / data) | Want |
|---|---|
| $`P(\text{late}\mid\text{traffic})`$: how often traffic makes you late | $`P(\text{traffic}\mid\text{late})`$: you were late, was it traffic? |
| $`P(\text{positive test}\mid\text{disease})`$: test accuracy from a lab study | $`P(\text{disease}\mid\text{positive test})`$: what the patient wants to know |
| $`P(\text{word "free"}\mid\text{spam})`$: counted from labelled emails | $`P(\text{spam}\mid\text{word "free"})`$: what the filter needs |

The denominator, $`P(A)`$, is often the hard part. The next two sections show how to get it.

---

## 11. Partitions 🟢

**Board, p.17.** *A collection of events $`A_1, A_2,\dots,A_n`$ is called a **partition** of the sample space if*

```math
\bigcup_{i=1}^{n} A_i = \Omega\quad(\text{collectively exhaustive}),\qquad
A_i\cap A_j = \emptyset\ \text{ for } i\ne j\quad(\text{pairwise mutually exclusive, disjoint})
```

**Notation.** $`\bigcup_{i=1}^{n}A_i`$ is $`A_1\cup A_2\cup\dots\cup A_n`$: "at least one of them happens".

**Intuition: slicing a pizza.** The slices cover the whole pizza (exhaustive) and no two slices share any pizza (disjoint). Every outcome falls in **exactly one** slice.

| Is it a partition of $`\Omega = \{1,\dots,6\}`$? | |
|---|---|
| $`\{1,2\}, \{3,4\}, \{5,6\}`$ | ✓ |
| even, odd | ✓ (the simplest partition: $`B`$ and $`B^c`$) |
| $`\{1,2,3\}, \{3,4,5,6\}`$ | ✗ 3 is in both (not disjoint) |
| $`\{1,2\}, \{4,5,6\}`$ | ✗ 3 is in neither (not exhaustive) |

**The board's example (pp.16–17).** $`L`$ = "I go late to the office". The reasons are

| | Reason |
|---|---|
| $`R_1`$ | waking up late |
| $`R_2`$ | early-morning breakfast issues |
| $`R_3`$ | weather issues |
| $`R_4`$ | faulty vehicle |
| $`R_5`$ | forgetting official gadgets |
| $`R_6`$ | traffic |
| $`R_7`$ | all other reasons |

The picture (p.17) draws $`\Omega`$ as a rectangle cut into vertical strips $`R_0, R_1,\dots,R_7`$, with the oval $`L`$ cutting across all the strips, and writes

```math
\Omega = \bigcup_{i=0}^{7} R_i,\qquad R_i\cap R_j = \emptyset\ \text{ if } i\ne j
```

i.e. the strips form a partition. $`R_0`$ is not defined on p.16 (§19); this note reads it as **"a normal morning: nothing went wrong"**, which is what makes the strips cover all mornings, including the ones where you were on time.

> 🟡 **Modelling point.** For the reasons to be a partition they must not overlap. In real life you can wake up late *and* hit traffic. To make it a partition, read each $`R_i`$ as "the **main** thing that happened this morning", so every morning gets exactly one label.

---

## 12. The Law of Total Probability 🟡

**Board, pp.17–18.** Because the strips $`R_0,\dots,R_7`$ don't overlap, the pieces $`L\cap R_i`$ of the oval don't overlap either, and together they make up all of $`L`$:

```math
L = (L\cap R_0)\cup(L\cap R_1)\cup\dots\cup(L\cap R_7)
```

By the addition axiom for disjoint events, then the multiplication rule on each piece:

```math
P(L) = P(L\cap R_0) + P(L\cap R_1) + \dots + P(L\cap R_7)
= P(L\mid R_0)P(R_0) + P(L\mid R_1)P(R_1) + \dots + P(L\mid R_7)P(R_7)
```

```math
\boxed{P(L) = \sum_{i} P(L\mid R_i)\,P(R_i)}\qquad\text{(law of total probability / total probability theorem)}
```

(The sum runs over every block of the partition: here $`i = 0,\dots,7`$. The board writes $`\sum_{i=1}^{n}`$, the general form for a partition named $`R_1,\dots,R_n`$; see §19.)

**Intuition: a weighted average.** Your overall chance of being late is an average of "how often you're late in each kind of morning", weighted by "how common each kind of morning is".

**Worked example (small).** It rains on 30% of days. On rainy days you're late 60% of the time; on dry days 10%.

1. Partition: $`R`$ = rain, $`R^c`$ = no rain. $`P(R) = 0.3`$, $`P(R^c) = 0.7`$.
2. $`P(L) = P(L\mid R)P(R) + P(L\mid R^c)P(R^c) = 0.6\times0.3 + 0.1\times0.7 = 0.18 + 0.07 = 0.25`$.

So you are late on 25% of days overall: between 10% and 60%, nearer 10% because dry days are more common.

**Worked example (the board's eight reasons).** The board gives no numbers, so here are **illustrative** ones (they sum to 1 as a partition must):

| Block | $`P(R_i)`$ (prior) | $`P(L\mid R_i)`$ | $`P(L\cap R_i) = P(L\mid R_i)P(R_i)`$ |
|---|--:|--:|--:|
| $`R_0`$ normal morning | 0.55 | 0.02 | 0.0110 |
| $`R_1`$ woke up late | 0.10 | 0.70 | 0.0700 |
| $`R_2`$ breakfast issues | 0.05 | 0.30 | 0.0150 |
| $`R_3`$ weather | 0.06 | 0.50 | 0.0300 |
| $`R_4`$ faulty vehicle | 0.03 | 0.80 | 0.0240 |
| $`R_5`$ forgot gadgets | 0.04 | 0.60 | 0.0240 |
| $`R_6`$ traffic | 0.12 | 0.45 | 0.0540 |
| $`R_7`$ other | 0.05 | 0.25 | 0.0125 |
| **Total** | **1.00** | | $`P(L) = \mathbf{0.2405}`$ |

Note that the column $`P(L\mid R_i)`$ does **not** need to sum to 1: each entry lives in a different conditional world.

---

## 13. Bayes' Theorem: the Late-to-Office Example 🟡

**Board, pp.19–20.** Now the backwards question: *I was late. How likely is it that traffic ($`R_6`$) was the reason?*

```math
P(R_6\mid L) = \frac{P(R_6\cap L)}{P(L)} = \frac{P(L\mid R_6)\,P(R_6)}{\sum_i P(L\mid R_i)\,P(R_i)}
```

and for any block $`R_k`$ of the partition:

```math
\boxed{P(R_k\mid L) = \frac{P(L\mid R_k)}{\sum_i P(L\mid R_i)\,P(R_i)}\;P(R_k)}\qquad\text{(Bayes' theorem)}
```

The numerator comes from the multiplication rule (§10); the denominator is the law of total probability (§12).

**Step by step with the numbers from §12.** $`P(L) = 0.2405`$.

```math
P(R_6\mid L) = \frac{0.45\times0.12}{0.2405} = \frac{0.0540}{0.2405} = 0.2245
```

Doing this for every block (divide each entry of the last column of §12 by 0.2405):

| Block | Prior $`P(R_i)`$ | Posterior $`P(R_i\mid L)`$ | Change |
|---|--:|--:|---|
| $`R_0`$ normal morning | 0.55 | 0.0457 | ↓ a lot: normal mornings rarely make you late |
| $`R_1`$ woke up late | 0.10 | **0.2911** | ↑ the most likely explanation |
| $`R_2`$ breakfast | 0.05 | 0.0624 | ↑ slightly |
| $`R_3`$ weather | 0.06 | 0.1247 | ↑ doubled |
| $`R_4`$ vehicle | 0.03 | 0.0998 | ↑ more than tripled (rare, but almost always makes you late) |
| $`R_5`$ gadgets | 0.04 | 0.0998 | ↑ |
| $`R_6`$ traffic | 0.12 | 0.2245 | ↑ |
| $`R_7`$ other | 0.05 | 0.0520 | ≈ same |
| **Total** | 1 | 1 | |

![Prior vs posterior](images/13_late_prior_posterior.png)

**Reading the result.**

* The posteriors sum to 1: given that you were late, exactly one of the reasons happened.
* A reason becomes more likely when it **explains** the lateness well, i.e. when $`P(L\mid R_i)`$ is bigger than the overall rate $`P(L) = 0.2405`$. Reasons with $`P(L\mid R_i) < P(L)`$ (normal morning) become less likely.
* "Woke up late" wins because it is **both** fairly common (prior 0.10) **and** a strong cause (0.70). "Faulty vehicle" is a stronger cause (0.80) but rare (0.03), so it ends up behind.

---

## 14. Posterior = Likelihood × Prior / Evidence 🟡

**Board, p.20.**

```math
\boxed{\text{Posterior} = \frac{\text{Likelihood}}{\text{Evidence}}\times\text{Prior}}
```

Matching each word to the late-to-office formula:

| Word | Symbol | Meaning in the example |
|---|---|---|
| **Prior** | $`P(R_k)`$ | how common reason $`k`$ is, before you know anything about today |
| **Likelihood** | $`P(L\mid R_k)`$ | how well reason $`k`$ explains what you observed (being late) |
| **Evidence** | $`P(L) = \sum_i P(L\mid R_i)P(R_i)`$ | how likely the observation is overall; the same for every $`k`$ |
| **Posterior** | $`P(R_k\mid L)`$ | updated belief in reason $`k`$ after the observation |

Because the evidence is the same for every $`k`$, it only **rescales** the posteriors so they sum to 1. That's why people often write

```math
\text{posterior} \;\propto\; \text{likelihood}\times\text{prior}
```

($`\propto`$ means "proportional to"): to compare explanations, compare likelihood × prior, i.e. the last column of the §12 table.

> 💡 **Words to keep apart.** "Likelihood" here is the probability of the **data given the explanation**, $`P(L\mid R_k)`$. It is *not* the probability of the explanation. Mixing these two up has a name: the **prosecutor's fallacy** (Practice P18).

**Bayes is a learning loop.** 🟡 Today's posterior becomes tomorrow's prior. A doctor who sees one positive test updates the probability of disease; a second independent test updates it again starting from the first posterior (Practice P11). Machine learning that keeps updating a probability as data arrives is doing exactly this.

---

## 15. The Base-Rate Fallacy 🔴

*Not on the board, but it is the single most important practical lesson of Bayes' theorem.*

A disease affects **1%** of people. A test catches 99% of sick people (**sensitivity** $`P(+\mid D) = 0.99`$) and wrongly flags 5% of healthy people (**false-positive rate** $`P(+\mid D^c) = 0.05`$). You test positive. How worried should you be?

Most people answer "99%". Bayes:

1. Prior: $`P(D) = 0.01`$, $`P(D^c) = 0.99`$.
2. Evidence (law of total probability): $`P(+) = 0.99\times0.01 + 0.05\times0.99 = 0.0099 + 0.0495 = 0.0594`$.
3. Posterior: $`P(D\mid +) = \dfrac{0.0099}{0.0594} = 0.1667`$.

Only **about 1 in 6**. Picture 10,000 people: 100 are sick and 99 of them test positive; 9,900 are healthy and 495 of them test positive. Of the 594 positives, only 99 are sick.

The mistake, ignoring the prior ("base rate") of 1%, is the **base-rate fallacy**. The figure shows how the meaning of the same positive result depends on how common the disease is:

![Base-rate effect](images/13_base_rate.png)

The cure in practice: a second, independent test (P11 takes the posterior to 0.798), or a test with fewer false positives (green curve).

---

## 16. 🏭 Real-World Case Studies

### 16.1 Spam filters (Naive Bayes)

A filter learns from labelled emails: 30% are spam; the word "free" appears in 40% of spam and 2% of genuine mail. For a new email containing "free":

```math
P(\text{spam}\mid\text{free}) = \frac{0.4\times0.3}{0.4\times0.3 + 0.02\times0.7} = \frac{0.12}{0.134} = 0.8955
```

Real filters combine hundreds of words by assuming the words are **independent given the class** (that's what "naive" means). The assumption is false, but the classifier works surprisingly well; scikit-learn's `MultinomialNB` is the standard version.

### 16.2 Medical screening

§15 is why doctors don't act on a single positive screening test for a rare condition, and why screening programmes target high-risk groups (where the prior, and so the posterior, is higher).

### 16.3 Quality control: which machine made the defect?

Three machines make 50%, 30% and 20% of a factory's output, with defect rates 2%, 3% and 5%. The law of total probability gives the overall defect rate, $`0.5(0.02)+0.3(0.03)+0.2(0.05) = 0.029`$. Bayes then says a defective item came from the third machine with probability $`0.01/0.029 = 0.3448`$, even though that machine makes only 20% of the output (Practice P12).

### 16.4 Language models and classifiers

A classifier's softmax output (its final list of class probabilities, which sum to 1) is a conditional probability, $`P(\text{class}\mid\text{input})`$; a language model generates text one word at a time from $`P(\text{next word}\mid\text{words so far})`$ and the probability of a sentence is the chained multiplication rule of §10.

### 16.5 Courts: the prosecutor's fallacy

"The chance an innocent person matches this DNA is 1 in a million, so the chance the defendant is innocent is 1 in a million" confuses $`P(\text{match}\mid\text{innocent})`$ with $`P(\text{innocent}\mid\text{match})`$. In a city of 10 million people that second probability can be large (Practice P18).

---

## 17. 💻 Code Walkthrough

```python
import numpy as np

# Late to office: partition R0..R7 (illustrative numbers)
prior = np.array([0.55, 0.10, 0.05, 0.06, 0.03, 0.04, 0.12, 0.05])   # P(R_i)
lik   = np.array([0.02, 0.70, 0.30, 0.50, 0.80, 0.60, 0.45, 0.25])   # P(L | R_i)
print(prior.sum())                       # must be 1 for a partition

joint = lik * prior                      # P(L ∩ R_i)
evidence = joint.sum()                   # law of total probability: P(L)
posterior = joint / evidence             # Bayes: P(R_i | L)
print(round(evidence, 4))
print(posterior.round(4), posterior.sum())

# Check independence by counting: two fair dice
import itertools
omega = list(itertools.product(range(1, 7), repeat=2))
A = {w for w in omega if sum(w) == 7}        # sum is 7
B = {w for w in omega if w[0] == 3}          # first die is 3
P = lambda E: len(E) / len(omega)
print(P(A & B), P(A) * P(B))                 # equal -> independent
print(P(A & B) / P(B))                       # P(A | B) = P(A)

# Simulation: the medical test (prevalence 1%, sensitivity 0.99, false-positive rate 0.05)
rng = np.random.default_rng(0)
n = 1_000_000
sick = rng.random(n) < 0.01
positive = np.where(sick, rng.random(n) < 0.99, rng.random(n) < 0.05)
print(round(sick[positive].mean(), 3))       # fraction of positives who are sick
```

Output:

```text
1.0
0.2405
[0.0457 0.2911 0.0624 0.1247 0.0998 0.0998 0.2245 0.052 ] 1.0
0.027777777777777776 0.027777777777777776
0.16666666666666666
0.167
```

The simulation agrees with the Bayes calculation of §15 (0.1667): about 1 in 6 positives is actually sick.

---

## 18. 🎓 Professor Emphasised

1. **All impossible events have zero probability, but not all zero-probability events are impossible** (shrinking intervals, p.8).
2. Disjoint means $`A\cap B = \emptyset`$; mutually exclusive means $`P(A\cap B) = 0`$; *for all practical purposes they are the same*.
3. The spectrum: **mutually exclusive** (complete update) → **partial update** (conditional probability) → **independent** (no update, no learning).
4. **Event B has occurred ⇒ new sample space = B**, and $`P(A\mid B) = P(A\cap B)/P(B)`$.
5. $`P(A)`$, $`P(B)`$ are **priors**; $`P(A\mid B)`$, $`P(B\mid A)`$ are **posteriors** (update probabilities).
6. Independent ⇔ posterior = prior ⇔ $`\boxed{P(A\cap B) = P(A)P(B)}`$.
7. $`A\subset B \Rightarrow P(B\mid A) = 1`$, and $`P(A) = P(A\mid\Omega)`$.
8. Bayes' rule from equating the two forms of $`P(A\cap B)`$.
9. **Partition** = collectively exhaustive + pairwise disjoint.
10. **Law of total probability** and **Bayes' theorem** (both boxed); **posterior = likelihood × prior / evidence**.
11. Books: Bertsekas & Tsitsiklis, *Introduction to Probability*; Yates & Goodman, *Probability and Stochastic Processes: A Friendly Introduction*.

---

## 19. ✏️ Clarifications to the Board

| Page | Written | Correct reading |
|:-:|:--|:--|
| 8 | "However all zero prob. events are not impossible" | Read literally this says *no* zero-probability event is impossible, which is false ($`\emptyset`$ has probability 0 and is impossible). Intended meaning: **not all** zero-probability events are impossible (§3) |
| 8 | Zero-probability events labelled "Rare events!" | They are "almost never" events (probability exactly 0, still possible). "Rare" usually means a small **positive** probability (§3) |
| 9 | Mutually exclusive defined as $`P(A\cap B) = 0`$, different from disjoint | Standard texts (including the two references) use the two words as synonyms for $`A\cap B=\emptyset`$. The board's version is "disjoint up to probability 0"; the board itself says they are the same in practice. Also, whether $`(2,3]`$ and $`[3,4)`$ have $`P(\{3\}) = 0`$ depends on the probability law: true for a continuous random number, false if 3 is a possible value of a discrete one (§4) |
| 11–13 | $`P(A\mid B) = P(A\cap B)/P(B)`$, $`P(B\mid A) = \dots/P(A)`$, and $`P(B\mid A) = P(A)/P(A) = 1`$ for $`A\subseteq B`$ | Only defined when the conditioning event has positive probability ($`P(B)>0`$, $`P(A)>0`$); the condition is not written on the board |
| 12 | $`P(A) = \frac{\text{no. of elements in } A}{\text{no. of elements in }\Omega}`$ | Only when all outcomes are **equally likely** |
| 12 | Priors "are fixed once we know $`\Omega`$ & define A & B" | Also need the probability law on $`\Omega`$ (fair vs loaded die) |
| 13 | Independence derived from $`P(A\mid B) = P(A)`$ | The product form $`P(A\cap B) = P(A)P(B)`$ is the definition; it also covers events of probability 0 |
| 17 | Figure and union start at $`R_0`$, but p.16 lists only $`R_1`$–$`R_7`$ | $`R_0`$ is never defined. For the strips to cover $`\Omega`$, read $`R_0`$ as "normal morning, nothing went wrong" (§11) |
| 18–20 | $`P(L) = \sum_{i=1}^{n} P(L\mid R_i)P(R_i)`$ (and the Bayes denominators) | The expansion just above runs over $`R_0,\dots,R_7`$, so for this example the sum is $`\sum_{i=0}^{7}`$. The $`\sum_{i=1}^{n}`$ form is the general statement for a partition $`R_1,\dots,R_n`$ |
| 16–17 | Reasons $`R_1,\dots,R_7`$ used as a partition | Real reasons can occur together (late wake-up *and* traffic). Treat each $`R_i`$ as the **main** reason so the blocks are disjoint (§11) |
| 20 | Tsitsiklis, "Introduction to Probability" | By **Bertsekas** & Tsitsiklis (2nd ed., Athena Scientific, 2008) |
| 20 | Yates & Goodman, "A friendly intro to probability & stochastic processes" | Full title: *Probability and Stochastic Processes: A Friendly Introduction for Electrical and Computer Engineers* (Wiley) |

---

## 20. ⚠️ Common Confusions

| Confusion | Clarification |
|---|---|
| $`P(A\mid B) = P(B\mid A)`$ | Almost never. $`P(\text{late}\mid\text{traffic})`$ and $`P(\text{traffic}\mid\text{late})`$ are different questions. Bayes converts one into the other |
| Probability 0 means impossible | Only for impossible events. For continuous quantities, every single value has probability 0 yet one of them happens (§3) |
| Mutually exclusive = independent | They are opposites. M.E. (with positive probabilities) means **strongly dependent** |
| Independent events don't overlap | Independent events with positive probabilities **must** overlap: $`P(A\cap B) = P(A)P(B) > 0`$ |
| $`P(A\cap B) = P(A)P(B)`$ always | Only for independent events. In general $`P(A\cap B) = P(A\mid B)P(B)`$ |
| $`P(A\mid B) = P(A\cap B)`$ | You must divide by $`P(B)`$: the new world $`B`$ is rescaled to total probability 1 |
| The likelihoods $`P(L\mid R_i)`$ should sum to 1 | No: each one is in a different conditional world. The **priors** and the **posteriors** each sum to 1 |
| Pairwise independent ⇒ independent | Not for three or more events (P17) |
| A positive result from a 99%-accurate test means 99% chance of disease | Depends on the prior; with 1% prevalence and 5% false positives it is 16.7% (§15) |
| Evidence $`P(L)`$ is a separate measurement | It is computed from the priors and likelihoods with the law of total probability |

---

## 21. 📝 Practice Problems

Difficulty: 🟢 basic · 🟡 exam-standard · 🔴 challenging / beyond the board. Every answer was checked in Python.

<details>
<summary><b>P1.</b> 🟢 A fair die is rolled. Find P(even | greater than 3).</summary>

$`A = \{2,4,6\}`$, $`B = \{4,5,6\}`$, $`A\cap B = \{4,6\}`$. Counting in the new sample space $`B`$: $`P(A\mid B) = \frac{2}{3}`$.

</details>

<details>
<summary><b>P2.</b> 🟢 Two fair dice. Find P(sum = 8) and P(sum = 8 | first die = 3).</summary>

$`P(\text{sum}=8) = 5/36`$ (pairs (2,6), (3,5), (4,4), (5,3), (6,2)). Given first die 3, the only way is (3,5): $`P = 1/6`$. Not equal, so the events are dependent.

</details>

<details>
<summary><b>P3.</b> 🟢 A card is drawn from a standard 52-card deck. Find P(King | face card). (Face cards: J, Q, K.)</summary>

12 face cards, 4 of them Kings: $`P = 4/12 = 1/3`$.

</details>

<details>
<summary><b>P4.</b> 🟢 Toss two fair coins. A = "first is heads", B = "both tosses show the same face". Are A and B independent?</summary>

$`\Omega = \{HH, HT, TH, TT\}`$. $`P(A) = 1/2`$, $`P(B) = P(\{HH,TT\}) = 1/2`$, $`P(A\cap B) = P(\{HH\}) = 1/4 = P(A)P(B)`$. **Yes**, independent, even though B "mentions" the first toss.

</details>

<details>
<summary><b>P5.</b> 🟢 P(A) = 0.4, P(B) = 0.5, P(A ∩ B) = 0.2. Find P(A|B) and P(B|A). Are A, B independent?</summary>

$`P(A\mid B) = 0.2/0.5 = 0.4 = P(A)`$; $`P(B\mid A) = 0.2/0.4 = 0.5 = P(B)`$. Independent ✓ (and $`0.4\times0.5 = 0.2`$).

</details>

<details>
<summary><b>P6.</b> 🟡 A and B are mutually exclusive with P(A) = 0.3, P(B) = 0.4. Find P(A|B), P(A ∪ B). Are they independent?</summary>

$`P(A\cap B) = 0`$, so $`P(A\mid B) = 0`$; $`P(A\cup B) = 0.3 + 0.4 = 0.7`$. Not independent: $`P(A)P(B) = 0.12 \ne 0`$. Learning B tells you A did **not** happen: a complete update.

</details>

<details>
<summary><b>P7.</b> 🟡 Prove: if A and B are independent, then A and Bᶜ are independent.</summary>

$`A`$ is the disjoint union of $`A\cap B`$ and $`A\cap B^c`$, so $`P(A\cap B^c) = P(A) - P(A\cap B) = P(A) - P(A)P(B) = P(A)(1-P(B)) = P(A)P(B^c)`$. ∎

</details>

<details>
<summary><b>P8.</b> 🟢 X is uniform on [0, 1]. Find P(X = 0.5) and P(|X − 0.5| < 0.001). Is "X = 0.5" impossible?</summary>

$`P(X = 0.5) = 0`$ (a point has width 0). $`P(0.499 < X < 0.501) = 0.002`$ (the width). "X = 0.5" is **not** impossible: it is a possible outcome with probability 0 (§3).

</details>

<details>
<summary><b>P9.</b> 🟡 I₁ = (2, 3] and I₂ = [3, 4). (a) X uniform on [0, 10]: find P(I₁), P(I₂), P(I₁ ∩ I₂), P(I₁ ∪ I₂). (b) X equally likely to be 2, 3 or 4: is the pair mutually exclusive?</summary>

(a) $`0.1, 0.1, 0, 0.2`$: mutually exclusive in the board's sense (overlap $`\{3\}`$ has probability 0), though not disjoint.
(b) $`P(I_1\cap I_2) = P(X = 3) = 1/3 \ne 0`$: **not** mutually exclusive. The same sets behave differently under a different probability law.

</details>

<details>
<summary><b>P10.</b> 🟡 Urn 1 has 3 red and 2 blue balls; Urn 2 has 1 red and 4 blue. Pick an urn by a fair coin toss, then draw one ball. Find P(red) and P(Urn 1 | red).</summary>

Total probability: $`P(\text{red}) = 0.5\times\frac35 + 0.5\times\frac15 = 0.3 + 0.1 = 0.4`$.
Bayes: $`P(U_1\mid\text{red}) = \frac{0.3}{0.4} = 0.75`$.

</details>

<details>
<summary><b>P11.</b> 🟡 Disease prevalence 1%, sensitivity 0.99, false-positive rate 0.05. Find P(disease | +). If a second, independent test is also positive, what is the new probability?</summary>

First test: $`P(+) = 0.0099 + 0.0495 = 0.0594`$, $`P(D\mid +) = 0.0099/0.0594 = 0.1667`$.
Second test, using 0.1667 as the new prior: $`\frac{0.99\times0.1667}{0.99\times0.1667 + 0.05\times0.8333} = 0.7984`$. (Assumes the two tests' errors are independent given the patient's true status.)

</details>

<details>
<summary><b>P12.</b> 🟡 Machines M1, M2, M3 make 50%, 30%, 20% of the output with defect rates 2%, 3%, 5%. Find P(defective) and P(M_k | defective) for each k.</summary>

$`P(\text{def}) = 0.010 + 0.009 + 0.010 = 0.029`$.
$`P(M_1\mid\text{def}) = 0.010/0.029 = 0.3448`$, $`P(M_2\mid\text{def}) = 0.009/0.029 = 0.3103`$, $`P(M_3\mid\text{def}) = 0.010/0.029 = 0.3448`$.

</details>

<details>
<summary><b>P13.</b> 🟡 It rains on 30% of days. You are late on 60% of rainy days and 10% of dry days. Find P(late) and P(rain | late).</summary>

$`P(L) = 0.6(0.3) + 0.1(0.7) = 0.25`$. $`P(R\mid L) = 0.18/0.25 = 0.72`$. Being late raises the probability of rain from 0.3 to 0.72.

</details>

<details>
<summary><b>P14.</b> 🟡 30% of email is spam. "free" appears in 40% of spam and 2% of non-spam. Find P(spam | "free").</summary>

$`\frac{0.4\times0.3}{0.4\times0.3+0.02\times0.7} = \frac{0.12}{0.134} = 0.8955`$.

</details>

<details>
<summary><b>P15.</b> 🟢 A ⊂ B with P(A) = 0.2 and P(B) = 0.5. Find P(B|A) and P(A|B).</summary>

$`P(B\mid A) = 1`$ (board p.13). $`P(A\mid B) = P(A)/P(B) = 0.4`$.

</details>

<details>
<summary><b>P16.</b> 🟡 Show that P(· | B) satisfies the three axioms (P(B) > 0).</summary>

(i) $`P(A\mid B) = P(A\cap B)/P(B) \ge 0`$. (ii) $`P(\Omega\mid B) = P(B)/P(B) = 1`$. (iii) If $`A_1\cap A_2 = \emptyset`$ then $`(A_1\cap B)`$ and $`(A_2\cap B)`$ are disjoint and their union is $`(A_1\cup A_2)\cap B`$, so $`P(A_1\cup A_2\mid B) = \frac{P(A_1\cap B)+P(A_2\cap B)}{P(B)} = P(A_1\mid B)+P(A_2\mid B)`$. ∎

</details>

<details>
<summary><b>P17.</b> 🔴 Two fair coins. A = first is heads, B = second is heads, C = both show the same face. Show A, B, C are pairwise independent but not (mutually) independent.</summary>

Each has probability 1/2. $`A\cap B = A\cap C = B\cap C = \{HH\}`$, each with probability $`1/4 = \frac12\cdot\frac12`$ ✓ pairwise. But $`P(A\cap B\cap C) = P(\{HH\}) = 1/4 \ne 1/8 = P(A)P(B)P(C)`$. Knowing A and B together tells you C for certain.

</details>

<details>
<summary><b>P18.</b> 🟡 A DNA match occurs for an innocent person with probability 1 in a million. In a city of 10 million, exactly one person is guilty (and certainly matches). A random resident matches. What is P(guilty | match)?</summary>

Expected innocent matches $`\approx 9{,}999{,}999\times10^{-6}\approx 10`$, plus the 1 guilty person. $`P(\text{guilty}\mid\text{match}) = \frac{1}{1 + 9.999999} = 0.0909`$: about 9%, not "999,999 in a million". Confusing $`P(\text{match}\mid\text{innocent})`$ with $`P(\text{innocent}\mid\text{match})`$ is the prosecutor's fallacy.

</details>

<details>
<summary><b>P19.</b> 🔴 Monty Hall: a car is behind one of three doors. You pick door 1. The host, who knows where the car is, opens door 3 to show a goat (choosing at random if he has a choice). Should you switch to door 2?</summary>

Partition by the car's location $`C_1, C_2, C_3`$ (prior 1/3 each). Likelihood of "host opens 3": $`P(O_3\mid C_1) = 1/2`$, $`P(O_3\mid C_2) = 1`$, $`P(O_3\mid C_3) = 0`$.
Evidence: $`P(O_3) = \frac13(\frac12 + 1 + 0) = \frac12`$. Posterior: $`P(C_1\mid O_3) = \frac{1/6}{1/2} = \frac13`$, $`P(C_2\mid O_3) = \frac{1/3}{1/2} = \frac23`$. **Switch**: it wins 2/3 of the time.

</details>

<details>
<summary><b>P20.</b> 🟡 Three cards are drawn without replacement from a 52-card deck. Find P(all three are aces).</summary>

Chained multiplication rule: $`\frac{4}{52}\cdot\frac{3}{51}\cdot\frac{2}{50} = \frac{1}{5525}`$.

</details>

<details>
<summary><b>P21.</b> 🟡 Using the late-to-office table of §12, find P(R₄ | L) and explain why it beats R₂ although both are rare.</summary>

$`P(R_4\mid L) = \frac{0.80\times0.03}{0.2405} = \frac{0.024}{0.2405} = 0.0998`$. $`R_2`$ has a larger prior (0.05) but a much weaker likelihood (0.30): $`0.015/0.2405 = 0.0624`$. Likelihood × prior decides: $`0.024 > 0.015`$.

</details>

---

## 22. 🧾 Cheat Sheet

- **Impossible** ($`A=\emptyset`$) ⇒ $`P(A)=0`$; but $`P(A) = 0`$ ⇏ impossible (single points of continuous quantities).
- **Disjoint:** $`A\cap B=\emptyset`$. **Mutually exclusive (board):** $`P(A\cap B) = 0`$. Same in practice.
- **Conditional:** $`P(A\mid B) = \dfrac{P(A\cap B)}{P(B)}`$, $`P(B)>0`$; "B is the new sample space". Equally likely outcomes: $`n(A\cap B)/n(B)`$.
- **Prior** $`P(A)`$ → **posterior** $`P(A\mid B)`$.
- **Independent:** $`P(A\cap B) = P(A)P(B)`$ ⇔ $`P(A\mid B) = P(A)`$. Then $`A, B^c`$ are independent too. Three events need all pairs **and** the triple.
- **M.E. vs independent:** opposite ends; with positive probabilities, M.E. ⇒ dependent.
- $`A\subseteq B \Rightarrow P(B\mid A) = 1`$; $`P(A) = P(A\mid\Omega)`$.
- **Multiplication rule:** $`P(A\cap B) = P(A\mid B)P(B) = P(B\mid A)P(A)`$; chains for many events.
- **Partition:** blocks cover $`\Omega`$ and don't overlap.
- **Total probability:** $`P(L) = \sum_i P(L\mid R_i)P(R_i)`$.
- **Bayes:** $`P(R_k\mid L) = \dfrac{P(L\mid R_k)P(R_k)}{\sum_i P(L\mid R_i)P(R_i)}`$: posterior = likelihood × prior / evidence; posterior ∝ likelihood × prior.
- **Base rate:** a rare condition + an imperfect test ⇒ most positives are false.

```python
import numpy as np
prior = np.array([0.3, 0.7]); lik = np.array([0.6, 0.1])   # P(R), P(L|R) for R = rain, dry
evidence = (lik * prior).sum()                               # 0.25
posterior = lik * prior / evidence                           # [0.72, 0.28]
```

---

## 23. 📚 Go Deeper: Curated Links

| Topic | Why | Link |
|---|---|---|
| Course textbook 1 | Ch. 1: conditional probability, total probability, Bayes, independence (the board's order) | Bertsekas & Tsitsiklis, *Introduction to Probability*, 2nd ed. (Athena Scientific, 2008) |
| Its MIT course | Lectures 2–3 of MIT 6.041 cover exactly these two lectures | [MIT OCW 6.041 — Probabilistic Systems Analysis and Applied Probability](https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/) |
| Course textbook 2 | Ch. 1–2, engineering-style examples | Yates & Goodman, *Probability and Stochastic Processes: A Friendly Introduction for Electrical and Computer Engineers* (Wiley) |
| Bayes visually | Bayes' theorem as areas of rectangles | [3Blue1Brown — Bayes theorem, the geometry of changing beliefs](https://www.youtube.com/watch?v=HZGCoVF3YvM) |
| Interactive | Play with conditional probability and Bayes | [Seeing Theory (Brown University)](https://seeing-theory.brown.edu/) |
| Free textbook | Ch. 1.4 (conditional probability, Bayes) with solved problems | [Pishro-Nik — Probability, Statistics & Random Processes](https://www.probabilitycourse.com/) |
| ML view | Ch. 6 (probability and distributions) | [Mathematics for Machine Learning (free)](https://mml-book.github.io/) |
| Base-rate fallacy | More examples, including the prosecutor's fallacy | [Wikipedia — Base rate fallacy](https://en.wikipedia.org/wiki/Base_rate_fallacy) |
| "Almost surely" | The precise language for zero-probability events (§3) | [Wikipedia — Almost surely](https://en.wikipedia.org/wiki/Almost_surely) |
| Naive Bayes in code | The spam-filter classifier of §16.1 | [scikit-learn — Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html) |

---
⬅️ [Note 12: Probability Foundations](12-Probability-Foundations-Sample-Spaces-Axioms.md) · [Index](README.md) · [Note 14: Random Variables & PMF](14-Random-Variables-PMF-Discrete-Distributions.md) ➡️
