# 15 · Continuous Random Variables: PDF, CDF, Uniform, Exponential & Normal

> **Course:** Applied Mathematics for Data Science & AI · Dr. Arulalan Rajan
>
> **Lectures:** 21 November 2026 (last part) and 30 November 2026
>
> **Sources:** handwritten notes `Probability Random variables.pdf`, pp. 33–41 ([typed transcription](00b-Probability-Handwritten-Notes-Transcribed.md#page-33)). Pages 33–34 close the 21 Nov lecture; pp. 35–41 are the 30 Nov lecture.
>
> **Figures:** [`code/figures_15.py`](code/figures_15.py). Every number in this note was checked with Python (SciPy 1.18, SymPy 1.14); every code block was run and its output pasted exactly.
>
> **Before this:** [Note 14](14-Random-Variables-PMF-Discrete-Distributions.md) (random variables, PMFs, Bernoulli/Binomial/Geometric/Poisson). **Exam:** the 2nd test is on **19 December 2026** (boxed on p.38).
>
> **Level:** 🟢 Basic → 🟡 Intermediate → 🔴 Advanced. Sections 15 and 16 go beyond the board; they are short bridges you will need for the next topics (expectation, sampling) and for ML.

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Quick Refresher: Random Variables and PMFs](#2-quick-refresher-random-variables-and-pmfs-)
3. [Why a Continuous RV Has No PMF](#3-why-a-continuous-rv-has-no-pmf-)
4. [Density: Probability per Unit Length](#4-density-probability-per-unit-length-)
5. [Probability Is Area](#5-probability-is-area-)
6. [The Four Properties of a PDF](#6-the-four-properties-of-a-pdf-)
7. [The Uniform Distribution U(a, b)](#7-the-uniform-distribution-ua-b-)
8. [The Exponential Distribution Exp(λ)](#8-the-exponential-distribution-expλ-)
9. [The Normal Distribution N(μ, σ²)](#9-the-normal-distribution-nμ-σ²-)
10. [The CDF: One Tool for Both Kinds of RV](#10-the-cdf-one-tool-for-both-kinds-of-rv-)
11. [From the CDF Back to the PMF: Jumps](#11-from-the-cdf-back-to-the-pmf-jumps-)
12. [From the CDF Back to the PDF: Slope](#12-from-the-cdf-back-to-the-pdf-slope-)
13. [The Two Limits and P(a < X ≤ b) = F(b) − F(a)](#13-the-two-limits-and-pa--x--b--fb--fa-)
14. [What Makes a Valid CDF, PMF or PDF](#14-what-makes-a-valid-cdf-pmf-or-pdf-)
15. [Bridge: Mean and Variance of a Continuous RV](#15-bridge-mean-and-variance-of-a-continuous-rv-)
16. [Bridge: Turning Uniform Numbers into Any Distribution](#16-bridge-turning-uniform-numbers-into-any-distribution-)
17. [Real-World Case Studies](#17--real-world-case-studies)
18. [Code Walkthrough](#18--code-walkthrough)
19. [Professor Emphasised](#19--professor-emphasised)
20. [Clarifications to the Board](#20-️-clarifications-to-the-board)
21. [Common Confusions](#21-️-common-confusions)
22. [Practice Problems](#22--practice-problems)
23. [Cheat Sheet](#23--cheat-sheet)
24. [Go Deeper](#24--go-deeper-curated-links)

---

## 1. Big Picture

[Note 14](14-Random-Variables-PMF-Discrete-Distributions.md) dealt with random variables whose values you can **list**: 0, 1, 2, 3 heads; the number of cars at a signal. For those, each value gets a probability, and the list of probabilities is the **PMF**.

This lecture is about random variables whose values fill a whole **interval**: a waiting time, a height, a temperature, the exact point where a spinner stops. These are **continuous random variables (CRVs)**, and they force one surprising change: **every single exact value has probability 0**. Probability can no longer sit on points. It is spread along the line like sand, and the **probability density function (PDF)** tells you how thick the sand is at each place. Probability of a range = **amount of sand over that range = area under the PDF**.

Then the board introduced a second description that works for *both* kinds of random variable: the **cumulative distribution function (CDF)**, $`F_X(x) = P(X \le x)`$, the running total of probability from the far left up to $`x`$.

```mermaid
flowchart LR
    A["Discrete RV<br/>values can be listed"] --> B["PMF p(x)<br/>probability AT each point"]
    C["Continuous RV<br/>values fill an interval"] --> D["P(one exact point) = 0"]
    D --> E["PDF f(x)<br/>probability PER UNIT LENGTH"]
    E --> F["P(a ≤ X ≤ b)<br/>= area under f"]
    B --> G["CDF F(x) = P(X ≤ x)<br/>works for BOTH"]
    F --> G
    G --> H["PMF = jump of F<br/>PDF = slope of F"]
    G --> I["P(a < X ≤ b) = F(b) − F(a)"]
```

Three named continuous distributions came with it:

| Distribution | Models | Shape |
|---|---|---|
| **Uniform** $`U(a,b)`$ | "any value between $`a`$ and $`b`$ equally likely": a random number generator, arrival inside a known window | flat rectangle |
| **Exponential** $`\text{Exp}(\lambda)`$ | waiting time until the next random event: next customer, next server request, next failure | starts high, decays |
| **Normal** $`\mathcal N(\mu,\sigma^2)`$ | quantities made of many small effects: heights, measurement errors, exam marks | symmetric bell |

Why a data scientist cares:

| Idea from today | Where it shows up |
|---|---|
| Density, not probability, at a point | Gaussian Naive Bayes and anomaly detection multiply **densities** (which can exceed 1) |
| Uniform | `np.random.rand`, random initialisation, random train/test splits, dropout masks |
| Exponential | time between requests to a web service, time to failure (survival analysis), queues |
| Normal | noise model behind least squares ([Note 08 §8](08-Dot-Product-Projections-Least-Squares.md#8-least-squares-y--xβ-)), feature standardisation, weight initialisation, the 68–95–99.7 rule for outliers |
| CDF | percentiles and quantiles, p-values, ROC-style threshold curves, generating random numbers (§16) |

---

## 2. Quick Refresher: Random Variables and PMFs 🟢

(Full treatment: [Note 14](14-Random-Variables-PMF-Discrete-Distributions.md).)

- A **random experiment** has outcomes you can't predict in advance; the **sample space** $`\Omega`$ is the set of all outcomes.
- A **random variable** $`X`$ is a rule that turns each outcome into a number: $`X:\Omega\to\mathbb R`$. Capital $`X`$ is the random variable; small $`x`$ is a particular value it can take.
- The **range** $`R_X`$ is the set of values $`X`$ can take.
- If $`R_X`$ can be listed (finite, or infinite like $`0,1,2,\dots`$), $`X`$ is **discrete (DRV)** and has a **probability mass function**
  ```math
  p_X(x) = P(X = x),\qquad p_X(x)\ge 0,\qquad \sum_{x\in R_X} p_X(x) = 1.
  ```

**Running example for this note.** Toss a fair coin 3 times; $`X`$ = number of heads. Out of the 8 equally likely outcomes, 1 has 0 heads, 3 have 1 head, 3 have 2 heads, 1 has 3 heads:

| $`x`$ | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| $`p_X(x)`$ | 1/8 | 3/8 | 3/8 | 1/8 |

The probability "sits on" the four points 0, 1, 2, 3 (left panel of the figure in §4).

---

## 3. Why a Continuous RV Has No PMF 🟢

**Board, p.33:** *"Continuous Random Variable (CRV). $`I = (1, 2)`$. $`P(1.2973125) = 0`$ ⇒ No probability Mass fn."*

**Intuition: the dart and the ruler.** Throw a dart at a ruler marked from 1 to 2, every point equally likely. What is the chance it lands at *exactly* 1.2973125, not 1.29731250001, not 1.2973124999? There are infinitely many points in $`(1,2)`$. If each had the same positive probability $`p`$, then the total would be $`p+p+p+\dots = \infty`$, not 1. So each exact point must get probability **0**.

**A calculation that shows it.** Let $`X`$ be uniform on $`(1,2)`$ (§7). The probability of landing within $`\varepsilon`$ of 1.2973125 is the length of that little interval divided by the total length 1:

| $`\varepsilon`$ | $`P(1.2973125-\varepsilon \le X \le 1.2973125+\varepsilon)`$ |
|---|---|
| 0.1 | 0.2 |
| 0.01 | 0.02 |
| 0.001 | 0.002 |
| 0.000001 | 0.000002 |

The single point sits inside every one of these intervals, so its probability is smaller than all of them: it is **0**.

> 💡 **Probability 0 does not mean impossible.** The dart *does* land somewhere, and wherever it lands had probability 0. This is the "zero-probability event vs impossible event" distinction from the 11 Nov lecture ([Note 13 §3](13-Conditional-Probability-Independence-Bayes.md#3-impossible-events-vs-zero-probability-events-)): the impossible event $`\varnothing`$ has probability 0, but so do many possible events.

**Consequence:** listing $`P(X=x)`$ for every $`x`$ would give a table of zeros, which says nothing. A continuous RV needs a different description: the density.

**What makes a variable "continuous"?** Its values fill an interval and every single value has probability 0. Waiting time, height, weight, temperature, the angle of a spinner: all continuous. Counts (customers, heads, defects) are discrete. Money in rupees and paise is technically discrete but is often *modelled* as continuous because the steps are tiny.

---

## 4. Density: Probability per Unit Length 🟢

**Board, p.33:** *"We associate a CRV with a probability density fn (PDF) which is nothing but the probability per unit length. The PDF of the CRV $`X`$ is denoted by $`f_X(x)`$."*

```math
P(x - \Delta x \le X \le x + \Delta x) = \int_{x-\Delta x}^{x+\Delta x} f_X(t)\, dt
```

(The board writes $`f_X(x)\,dx`$ inside the integral; using a separate letter $`t`$ for the integration variable avoids clashing with the $`x`$ in the limits. Same value. See §20.)

**Analogy: population density.** A map says "1,000 people per km²" for a district. That number is not a number of people. To get people, multiply by an area: a 3 km² ward has about 3,000 people. Likewise $`f_X(x)`$ is not a probability. To get a probability, multiply by a length: for a short interval of length $`L`$ around $`x`$,

```math
P(X \text{ lands in that short interval}) \approx f_X(x)\cdot L .
```

On the board the strip around $`a`$ runs from $`a-\Delta x`$ to $`a+\Delta x`$, so its length is $`L = 2\Delta x`$ (the board labels this width $`dx`$).

**Worked example.** Let $`f_X(x) = 3x^2`$ for $`0\le x\le 1`$ (and 0 elsewhere). How likely is $`X`$ to land within 0.01 of 0.5?

1. Exact: we will see in §5 that the area from 0 to $`x`$ is $`x^3`$, so the probability is $`0.51^3 - 0.49^3 = 0.015002`$.
2. Density approximation: $`f_X(0.5)\cdot(2\times0.01) = 3(0.25)(0.02) = 0.015`$.

They agree to 4 decimal places, and they agree better the thinner the strip. That is exactly what "probability per unit length" means:

```math
f_X(x) = \lim_{\Delta x\to 0}\frac{P(x-\Delta x \le X \le x+\Delta x)}{2\Delta x}.
```

![PMF versus PDF: heights versus areas](images/15_pmf_vs_pdf_area.png)

*Left: a discrete PMF, where the heights are probabilities. Middle: a density; a thin strip's area ≈ height × width. Right: the probability of a range is the whole area over it.*

> ⚠️ **A density can be bigger than 1.** In the example, $`f_X(1) = 3`$. That is fine: 3 per unit length, and the interval $`[0,1]`$ only has length 1. What can never exceed 1 is an **area** (a probability).

---

## 5. Probability Is Area 🟢

**Board, p.34:** *"Probability of a RV in an interval $`(x_1, x_2)`$ is the area under $`f_X(x)`$ in that interval."*

```math
P(x_1 \le X \le x_2) = \int_{x_1}^{x_2} f_X(x)\, dx
```

**If integrals are rusty (🔴 refresher).** $`\int_{x_1}^{x_2} f(x)\,dx`$ means *the area between the curve $`y=f(x)`$ and the $`x`$-axis, from $`x_1`$ to $`x_2`$*. Chop the range into many thin strips of width $`dx`$; each strip has area ≈ $`f(x)\,dx`$; add them all up. That sum is the integral. To compute it, find an **antiderivative** $`G`$ (a function whose derivative is $`f`$) and take $`G(x_2) - G(x_1)`$. A few you need here:

| $`f(x)`$ | antiderivative $`G(x)`$ |
|---|---|
| constant $`c`$ | $`cx`$ |
| $`x^n`$ | $`\dfrac{x^{n+1}}{n+1}`$ |
| $`\lambda e^{-\lambda x}`$ | $`-e^{-\lambda x}`$ |

**Worked example.** $`f_X(x) = 3x^2`$ on $`[0,1]`$. Antiderivative: $`x^3`$. So

```math
P(0.4 \le X \le 0.8) = 0.8^3 - 0.4^3 = 0.512 - 0.064 = 0.448 .
```

**Endpoints don't matter for a CRV.** Since a single point has probability 0,

```math
P(x_1 \le X \le x_2) = P(x_1 < X \le x_2) = P(x_1 \le X < x_2) = P(x_1 < X < x_2).
```

This is why the board can write $`(x_1,x_2)`$ in words and $`x_1\le X\le x_2`$ in the formula without contradiction. (For a **discrete** RV the endpoints matter a lot: §13.)

---

## 6. The Four Properties of a PDF 🟢

**Board, p.35–36 (30 Nov).** A function $`f_X(x)`$ is the PDF of a CRV $`X`$ when:

| | Property | In words |
|---|---|---|
| (i) | $`f_X(x) \ge 0`$ for all $`x`$ | sand can't be negatively thick |
| (ii) | $`\displaystyle\int_{-\infty}^{\infty} f_X(x)\,dx = 1`$ | total area under the curve is 1: *something* happens |
| (iii) | $`P(A) = \displaystyle\int_{x\in A} f_X(x)\,dx`$ for any event $`A`$ | the probability of any event is the area over the set of $`x`$-values making up $`A`$ |
| (iv) | it is an **exact probability model** for $`X`$ | once you know $`f_X`$, you can compute the probability of every event about $`X`$; nothing else is needed |

Property (ii) is axiom 2 ($`P(\Omega)=1`$, [Note 12 §11](12-Probability-Foundations-Sample-Spaces-Axioms.md#11-the-three-axioms-)) in density language. Property (iii) is how we use the density: if $`A`$ is "$`X`$ is below 0.2 or above 0.9", then $`P(A) = \int_0^{0.2} f + \int_{0.9}^1 f`$. For $`f(x) = 3x^2`$: $`0.2^3 + (1 - 0.9^3) = 0.008 + 0.271 = 0.279`$.

**Example: is $`f(x) = 2`$ on $`[0, 0.5]`$ (0 elsewhere) a valid PDF?** (i) $`2\ge0`$ ✓. (ii) area of the rectangle $`= 2\times 0.5 = 1`$ ✓. Yes, even though the height is 2.

---

## 7. The Uniform Distribution U(a, b) 🟢

**Board, p.36:** *"Some common CRVs. 1. Uniform RV: $`X\sim U(a,b)`$."* ($`\sim`$ reads "is distributed as".)

**Intuition.** "Any value between $`a`$ and $`b`$ is as likely as any other." The density is flat: a rectangle from $`a`$ to $`b`$. A bus that comes every 10 minutes, if you arrive at a random moment, makes you wait $`U(0,10)`$ minutes.

**Deriving the height (board).** The rectangle has width $`b-a`$ and some height $`c`$. Property (ii) says its area is 1:

```math
c\,(b-a) = 1 \quad\Rightarrow\quad c = \frac{1}{b-a},
\qquad
f_X(x) = \begin{cases}\dfrac{1}{b-a} & a < x \le b\\[1ex] 0 & \text{otherwise.}\end{cases}
```

**Probability = length fraction.** For $`a\le x_1\le x_2\le b`$:

```math
P(x_1 \le X \le x_2) = \frac{x_2 - x_1}{b - a}.
```

**Worked example: the bus.** $`X\sim U(0,10)`$ minutes.

1. Height $`= 1/10`$ per minute.
2. $`P(3 \le X \le 7) = (7-3)/10 = 0.4`$.
3. $`P(X > 7) = (10-7)/10 = 0.3`$.
4. On average you wait $`(0+10)/2 = 5`$ minutes (§15).

**Example U(2, 6)** (top-left panel of the figure in §9): height $`1/4 = 0.25`$, mean 4.

---

## 8. The Exponential Distribution Exp(λ) 🟢→🟡

**Board, p.37:**

```math
X\sim\text{Exp}(\lambda),\qquad
f_X(x) = \begin{cases}\lambda e^{-\lambda x} & x \ge 0\\ 0 & \text{otherwise.}\end{cases}
```

**Intuition.** $`X`$ is the **waiting time until the next random event** when events happen independently at a steady average **rate** $`\lambda`$ (events per unit time). Customers arriving at a counter at $`\lambda = 0.25`$ per minute (one every 4 minutes on average); requests hitting a server; radioactive decays. Short waits are the most likely, long waits become rarer and rarer: the curve starts at height $`\lambda`$ at $`x=0`$ and decays.

**Symbols.** $`\lambda > 0`$ is the **rate**; $`e\approx 2.718`$ is Euler's number. The **average waiting time** (the *expected value* or *mean*, written $`E[X]`$; defined in §15) is

```math
E[X] = \frac{1}{\lambda}.
```

(If 0.25 customers arrive per minute, you wait 4 minutes on average. The board's label for $`\lambda`$ reads "Average ral.", which could be "rate" or "val.": $`\lambda`$ is the average *rate*, while the average *value* of $`X`$ is $`1/\lambda`$. See §20.)

**Check it is a valid PDF.** $`\lambda e^{-\lambda x} > 0`$ ✓, and

```math
\int_0^\infty \lambda e^{-\lambda x}\,dx = \Big[-e^{-\lambda x}\Big]_0^\infty = 0 - (-1) = 1. \ ✓
```

**Its CDF and tail.** For $`x\ge0`$,

```math
P(X \le x) = \int_0^x \lambda e^{-\lambda t}\,dt = 1 - e^{-\lambda x},
\qquad
P(X > x) = e^{-\lambda x}.
```

**Worked example: a counter with one customer every 4 minutes on average.** $`\lambda = 1/4 = 0.25`$ per minute.

1. $`P(\text{next customer within 2 min}) = 1 - e^{-0.25\times2} = 1 - e^{-0.5} = 0.3935`$.
2. $`P(\text{wait more than 4 min}) = e^{-0.25\times4} = e^{-1} = 0.3679`$. Even though 4 min is the average, you wait longer than average about 37% of the time.
3. Median wait (the time with a 50% chance of being exceeded): solve $`e^{-0.25x} = 0.5`$, so $`x = \ln 2/0.25 = 2.7726`$ min, less than the mean of 4. The long tail pulls the mean up.

**🔴 Memoryless property.** If you have already waited 2 minutes, the chance of waiting at least 4 *more* is

```math
P(X > 6 \mid X > 2) = \frac{P(X>6)}{P(X>2)} = \frac{e^{-1.5}}{e^{-0.5}} = e^{-1} = 0.3679 = P(X > 4).
```

The time already spent is forgotten. This makes the exponential the right model for things that don't "wear out" (random arrivals, radioactive atoms) and the wrong model for things that do (car tyres, human lifetimes).

**🔴 Link to Poisson ([Note 14 §17](14-Random-Variables-PMF-Discrete-Distributions.md#17-poisson-)).** If arrivals happen at rate $`\lambda`$ per minute, the **number** of arrivals in $`t`$ minutes is Poisson with mean $`\lambda t`$, and the **time between** arrivals is $`\text{Exp}(\lambda)`$. Same process, two questions: "how many?" (discrete) and "how long until the next?" (continuous).

---

## 9. The Normal Distribution N(μ, σ²) 🟢→🟡

**Board, p.37–38:**

```math
X\sim\mathcal N(\mu,\sigma^2),\qquad
f_X(x) = \frac{1}{\sigma\sqrt{2\pi}}\; e^{-\frac{(x-\mu)^2}{2\sigma^2}},\qquad -\infty < x < \infty.
```

**Intuition.** The bell curve. It describes quantities built from many small, independent pushes up and down: a person's height (many genes, nutrition, ...), a measurement error (many tiny disturbances), a total exam mark (the sum of many question scores). Values near the centre are most common; far-off values are rare, and rarer the further out, very fast.

**Reading the formula piece by piece.**

| Piece | Meaning |
|---|---|
| $`\mu`$ (mu) | the **centre** (mean). Changing $`\mu`$ slides the bell left or right without changing its shape: a **location** parameter |
| $`\sigma`$ (sigma) | the **standard deviation**: the typical distance from the centre. Bigger $`\sigma`$ = wider, flatter bell: a **scale** parameter. $`\sigma^2`$ is the **variance** (the average squared distance from the mean, §15) |
| $`(x-\mu)^2`$ | squared distance from the centre: the same on both sides, so the curve is **symmetric** |
| $`e^{-(\dots)/2\sigma^2}`$ | shrinks very fast as you move away from $`\mu`$ |
| $`\frac{1}{\sigma\sqrt{2\pi}}`$ | the constant that makes the total area exactly 1 (property ii). It is also the **peak height**: 0.3989 when $`\sigma=1`$, 3.989 when $`\sigma=0.1`$ (a valid density above 1 again) |

![Uniform, exponential and normal: PDFs and CDFs](images/15_uniform_exponential_normal.png)

*Top: PDFs. Bottom: the matching CDFs (§10). Right column: $`\mu=2`$ shifts the bell; $`\sigma=2`$ widens and lowers it.*

**The 68–95–99.7 rule (board's bell-curve sketch, p.38, corrected).**

| Range | Probability inside | Probability in **each** tail outside |
|---|---|---|
| $`\mu\pm1\sigma`$ | 68.27% | 15.87% |
| $`\mu\pm2\sigma`$ | 95.45% | 2.28% |
| $`\mu\pm3\sigma`$ | 99.73% | **0.135%** |

The board labels each tail beyond $`\mu\pm3\sigma`$ as "10%". The correct value is about **0.135%**, about 1 in 741. A 10% tail starts much closer in, at $`\mu + 1.28\sigma`$. (See §20.)

![The 68–95–99.7 rule](images/15_normal_68_95_997.png)

*Shaded bands: the area within 1, 2 and 3 standard deviations of the mean. The red slivers beyond μ ± 3σ (0.135% each) are almost invisible, which is the point.*

**Standardising: the z-score (🟡, needed for any calculation).** The normal CDF has no formula in elementary functions, so every normal is converted to the **standard normal** $`Z\sim\mathcal N(0,1)`$, whose CDF $`\Phi(z) = P(Z\le z)`$ is tabulated (or computed by software):

```math
Z = \frac{X - \mu}{\sigma}
\qquad\Longrightarrow\qquad
P(X \le x) = \Phi\!\left(\frac{x-\mu}{\sigma}\right).
```

$`z = (x-\mu)/\sigma`$ answers "how many standard deviations above the mean is $`x`$?"

**Worked example: heights.** Adult heights $`X\sim\mathcal N(170, 10^2)`$ cm ($`\mu = 170`$, $`\sigma = 10`$).

1. $`P(160 < X \le 180)`$: $`z`$-values $`-1`$ and $`+1`$, so $`\Phi(1) - \Phi(-1) = 0.8413 - 0.1587 = 0.6827`$.
2. $`P(X > 190)`$: $`z = (190-170)/10 = 2`$, so $`1 - \Phi(2) = 0.0228`$ (2.28%).
3. $`P(X < 155)`$: $`z = -1.5`$, so $`\Phi(-1.5) = 0.0668`$.
4. The height that only 10% exceed: $`z = 1.2816`$, so $`170 + 1.2816\times10 = 182.8`$ cm.

---

## 10. The CDF: One Tool for Both Kinds of RV 🟢

**Board, p.39:**

```math
F_X(a) = P(X \le a) =
\begin{cases}
\displaystyle\sum_{x_i \le a} p_X(x_i) & \text{DRV}\\[2ex]
\displaystyle\int_{-\infty}^{a} f_X(x)\,dx & \text{CRV}
\end{cases}
```

*"Cumulative Distribution fn. CDF. Common to both CRV & DRV."*

**Intuition: the running total.** Walk along the number line from the far left. $`F_X(a)`$ is how much probability you have collected by the time you reach $`a`$. For a discrete RV you collect it in lumps at the listed points. For a continuous RV you collect it smoothly, as area.

**Discrete example: heads in 3 tosses.**

| $`x`$ | $`x<0`$ | $`0\le x<1`$ | $`1\le x<2`$ | $`2\le x<3`$ | $`x\ge3`$ |
|---|---|---|---|---|---|
| $`F_X(x)`$ | 0 | 1/8 | 4/8 | 7/8 | 1 |

It is a **staircase**: flat between the possible values, jumping up at each one. Note $`F_X(1.7) = 4/8`$: a CDF is defined at *every* real number, not only at the values $`X`$ can take.

**Continuous examples.**

| Distribution | CDF $`F_X(x)`$ |
|---|---|
| $`U(a,b)`$ | 0 for $`x<a`$; $`\dfrac{x-a}{b-a}`$ for $`a\le x\le b`$; 1 for $`x>b`$ (a straight ramp) |
| $`\text{Exp}(\lambda)`$ | 0 for $`x<0`$; $`1 - e^{-\lambda x}`$ for $`x\ge0`$ |
| $`\mathcal N(\mu,\sigma^2)`$ | $`\Phi\big((x-\mu)/\sigma\big)`$, an S-shaped curve with no elementary formula |
| $`f(x) = 3x^2`$ on $`[0,1]`$ | $`x^3`$ on $`[0,1]`$ |

![Discrete staircase CDF and continuous CDF](images/15_cdf_discrete_continuous.png)

*Left: the staircase CDF of heads in 3 tosses; filled dots are the values taken at the jumps, open dots the values just before. Right: the normal CDF for heights; the red arrow is $`F(180)-F(160)`$ (§13).*

---

## 11. From the CDF Back to the PMF: Jumps 🟢

**Board, p.39:** *"In DRV: $`F_X(x_{i+1}) - F_X(x_i) = P(X\le x_{i+1}) - P(X\le x_i)`$ = PMF."*

If $`x_i`$ and $`x_{i+1}`$ are **consecutive** values in the range, the only probability collected between them is the lump at $`x_{i+1}`$:

```math
F_X(x_{i+1}) - F_X(x_i) = p_X(x_{i+1}).
```

**Example.** $`F(2) - F(1) = 7/8 - 4/8 = 3/8 = p_X(2)`$ ✓. The PMF is the **height of each jump** in the staircase.

So the CDF and the PMF carry exactly the same information: you can go from either to the other.

---

## 12. From the CDF Back to the PDF: Slope 🟡

**Board, p.40:** *"In CRV: $`\dfrac{d}{dx}F_X(x) = f_X(x)`$."*

**Why.** $`F_X(x)`$ is the area up to $`x`$. Move $`x`$ a tiny step $`h`$ to the right: the area grows by a thin strip of width $`h`$ and height about $`f_X(x)`$. So

```math
\frac{F_X(x+h) - F_X(x)}{h} \approx \frac{f_X(x)\,h}{h} = f_X(x),
```

and in the limit $`h\to0`$ this *is* the derivative. (This is the **fundamental theorem of calculus**: differentiating an area-so-far function gives back the curve.)

**Reading the CDF graph.** Where $`F`$ climbs steeply, the density is high (probability piles up there). Where $`F`$ is flat, the density is 0.

**Example.** $`F_X(x) = 1 - e^{-\lambda x}`$ gives $`F'_X(x) = \lambda e^{-\lambda x}`$ (the prime means derivative: $`F'_X = dF_X/dx`$): the exponential PDF ✓. With $`\lambda=0.25`$ at $`x=1`$: $`f_X(1) = 0.25e^{-0.25} = 0.19470`$, and a numerical slope of the CDF gives the same 0.19470 (§18).

**Example.** $`F_X(x) = x^2`$ on $`[0,1]`$ gives $`f_X(x) = 2x`$.

---

## 13. The Two Limits and P(a < X ≤ b) = F(b) − F(a) 🟢

**Board, p.40:**

```math
F_X(-\infty) = P(X \le -\infty) = 0,\qquad F_X(\infty) = P(X\le\infty) = 1.
```

Far to the left you have collected nothing; far to the right you have collected everything. (The board's reasoning is right: $`X`$ is a real number, so "$`X\le-\infty`$" is the impossible event and "$`X\le\infty`$" is certain. Since $`F_X`$ is a function of real $`x`$, the usual way to write this is as limits: $`F_X(x)\to0`$ as $`x\to-\infty`$ and $`F_X(x)\to1`$ as $`x\to+\infty`$.)

**The key formula (board derivation, step by step).** Take $`a<b`$. The event "$`X\le b`$" splits into two pieces that can't both happen:

```math
\begin{aligned}
\{X \le b\} &= \{X \le a\} \cup \{a < X \le b\} &&\text{(either at most } a\text{, or between)}\\
P(X \le b) &= P(X \le a) + P(a < X \le b) &&\text{(axiom 3: disjoint events add)}\\
F_X(b) &= F_X(a) + P(a < X \le b)\\
\Rightarrow\quad P(a < X \le b) &= F_X(b) - F_X(a).
\end{aligned}
```

This works for **both** discrete and continuous RVs, which is why the CDF is so useful.

**Continuous example (heights).** $`P(160 < X \le 180) = F(180) - F(160) = 0.8413 - 0.1587 = 0.6827`$ (right panel of the figure in §10).

**Discrete example: endpoints matter.** Heads in 3 tosses:

- $`P(1 < X \le 2) = F(2) - F(1) = 7/8 - 4/8 = 3/8`$ (only $`X=2`$).
- $`P(1 \le X \le 2) = p(1) + p(2) = 6/8`$, which is **not** $`F(2)-F(1)`$. The formula has a strict $`<`$ on the left; with $`\le`$ you must add back $`P(X=a)`$.

For a continuous RV the two are equal (§5), which is why the distinction is easy to forget.

---

## 14. What Makes a Valid CDF, PMF or PDF 🟡

**Board, p.41:** *"$`F_X(x) = P(X\le x)`$: Non decreasing function. CDF is yet another probability model."*

**Non-decreasing.** If $`x_1 < x_2`$, then $`F_X(x_2) - F_X(x_1) = P(x_1 < X \le x_2) \ge 0`$. The running total can never go down, because probabilities are never negative.

**A function is a valid CDF exactly when** (🔴 the full list):

1. it is non-decreasing;
2. $`F(x)\to0`$ as $`x\to-\infty`$ and $`F(x)\to1`$ as $`x\to\infty`$;
3. it is right-continuous (at a jump, $`F`$ takes the *upper* value: $`F(1) = 4/8`$ in the coin example, the filled dots in the staircase figure).

"Yet another probability model" means: the CDF alone determines every probability about $`X`$, just like the PMF or the PDF (property iv).

**Board's two validity rules.**

1. *Any sequence of non-negative real numbers can be a valid PMF if the elements add to 1.* Example: $`p_k = (1/2)^k`$ for $`k = 1,2,3,\dots`$ gives $`1/2 + 1/4 + 1/8 + \dots = 1`$ ✓ (this is the Geometric(1/2) PMF from [Note 14 §15](14-Random-Variables-PMF-Discrete-Distributions.md#15-geometric-)).
2. *Any function $`f(x)\ge0`$ with $`\int_{-\infty}^{\infty}f(x)\,dx = 1`$ is a valid PDF.* Example: $`f(x) = 1/x^2`$ for $`x\ge1`$: $`\int_1^\infty x^{-2}dx = 1`$ ✓. The board says "continuous function", but continuity is not needed: the uniform PDF jumps at $`a`$ and $`b`$ and is perfectly valid.

**Finding the constant that makes a PDF valid.** $`f(x) = cx^2`$ on $`[0,3]`$: $`\int_0^3 cx^2\,dx = c\cdot\frac{27}{3} = 9c = 1`$, so $`c = 1/9`$.

| Check | PMF | PDF | CDF |
|---|---|---|---|
| sign | $`p(x)\ge0`$ | $`f(x)\ge0`$ | non-decreasing |
| total | $`\sum p = 1`$ | $`\int f = 1`$ | $`F(-\infty)=0`$, $`F(\infty)=1`$ |
| can exceed 1? | no | **yes** | no |
| value at a point means | a probability | a density (per unit length) | a probability (running total) |

---

## 15. Bridge: Mean and Variance of a Continuous RV 🔴

The board used "average" for $`\lambda`$ and "spread" for $`\sigma^2`$ without defining them. For a discrete RV the mean is the probability-weighted sum $`\sum x\,p(x)`$. For a continuous RV the sum becomes an integral and the PMF becomes the density:

```math
E[X] = \mu = \int_{-\infty}^{\infty} x\,f_X(x)\,dx,
\qquad
\text{Var}(X) = \sigma^2 = \int_{-\infty}^{\infty}(x-\mu)^2 f_X(x)\,dx .
```

**Analogy:** the mean is the **balance point** of the sand pile; the variance measures how far the sand is spread from that point.

| Distribution | Mean | Variance |
|---|---|---|
| $`U(a,b)`$ | $`\dfrac{a+b}{2}`$ | $`\dfrac{(b-a)^2}{12}`$ |
| $`\text{Exp}(\lambda)`$ | $`\dfrac1\lambda`$ | $`\dfrac1{\lambda^2}`$ |
| $`\mathcal N(\mu,\sigma^2)`$ | $`\mu`$ | $`\sigma^2`$ |

**Worked example.** $`U(a,b)`$: $`\int_a^b \frac{x}{b-a}\,dx = \frac{b^2-a^2}{2(b-a)} = \frac{a+b}{2}`$. For $`U(2,6)`$: mean 4, variance $`16/12 = 4/3`$.

---

## 16. Bridge: Turning Uniform Numbers into Any Distribution 🔴

Computers produce uniform random numbers $`U\sim U(0,1)`$. The CDF turns them into any other distribution (**inverse-transform sampling**): solve $`F_X(x) = u`$ for $`x`$. The answer is written $`x = F_X^{-1}(u)`$, where $`F_X^{-1}`$ is the inverse function of $`F_X`$ (it undoes $`F_X`$).

**Exponential.** $`1 - e^{-\lambda x} = u \;\Rightarrow\; x = -\dfrac{\ln(1-u)}{\lambda}`$.

With $`\lambda = 2`$ and $`u = 0.5`$: $`x = \ln 2/2 = 0.3466`$ (the median). Feeding 100,000 uniform numbers through this formula with $`\lambda = 0.25`$ gives a sample mean of 3.993 (theory: 4) and a fraction 0.368 above 4 (theory: $`e^{-1} = 0.368`$); see §18.

**Why it works:** $`P(X\le x) = P\big(F^{-1}(U)\le x\big) = P(U\le F(x)) = F(x)`$, because $`P(U\le t) = t`$ for a uniform on $`(0,1)`$.

---

## 17. 🏭 Real-World Case Studies

### 17.1 Quality control: "six sigma" and the 3σ rule

A factory makes bolts with diameter $`\mathcal N(10, 0.02^2)`$ mm. Control charts flag a bolt outside $`\mu\pm3\sigma = [9.94, 10.06]`$ mm. By the correct rule, a stable process produces such a bolt with probability $`2\times0.00135 = 0.27\%`$, about 2,700 per million. (With the board's "10% per tail", 20% of all bolts would be flagged and the chart would be useless.)

### 17.2 Web services and call centres: exponential waiting times

Requests to a server arriving at 300 per minute ($`\lambda = 5`$ per second) have gaps that are approximately $`\text{Exp}(5)`$ seconds, mean 0.2 s. The queueing models used for capacity planning ("how many servers so that 99% of requests wait less than 50 ms?") assume exactly these exponential gaps and use the exponential CDF. The same model, with "failure" in place of "arrival", is the basis of reliability engineering (mean time between failures, MTBF $`= 1/\lambda`$).

### 17.3 Machine learning: densities above 1 are normal

Gaussian Naive Bayes classifies, say, an iris flower from its petal and sepal measurements by multiplying normal densities $`f(x\mid\text{class})`$ for each feature. For a feature with small $`\sigma`$ these densities are often far above 1 (peak $`= 1/(\sigma\sqrt{2\pi})`$). That is not a bug: they are densities, not probabilities. Anomaly detectors flag points where the density is very low, and `StandardScaler` in scikit-learn computes exactly the z-score $`(x-\mu)/\sigma`$ of §9.

### 17.4 Simulation and random initialisation

Monte Carlo simulations and random neural-network initialisations are built on uniform random numbers (`rng.random()`), transformed into the distribution needed: inverse-transform sampling (§16) for exponential arrival times, and methods such as Box–Muller or the ziggurat algorithm (which NumPy uses) for normal weights.

---

## 18. 💻 Code Walkthrough

```python
import numpy as np
from scipy import stats, integrate

# 1. A PDF must be >= 0 and have total area 1
f = lambda x: 3 * x**2                          # density on [0, 1]
print(integrate.quad(f, 0, 1)[0])                # total area
print(integrate.quad(f, 0.4, 0.8)[0])            # P(0.4 <= X <= 0.8)

# 2. The three distributions from the board
U = stats.uniform(loc=2, scale=4)                # U(2, 6): loc = a, scale = b - a
E = stats.expon(scale=1/0.25)                    # Exp(lambda = 0.25): scale = 1/lambda
N = stats.norm(loc=170, scale=10)                # N(170, 10^2): scale = sigma, NOT sigma^2
print(U.pdf(3), U.cdf(3), U.mean())
print(E.cdf(2), E.sf(4), E.mean())               # sf(x) = 1 - cdf(x) = P(X > x)
print(N.cdf(180) - N.cdf(160), N.sf(190))

# 3. The 68-95-99.7 rule and the true 3-sigma tail
Z = stats.norm()                                 # standard normal N(0, 1)
print([round(float(Z.cdf(k) - Z.cdf(-k)), 4) for k in (1, 2, 3)])
print(Z.sf(3), Z.ppf(0.90))                      # tail beyond 3 sigma; where a 10% tail starts

# 4. The CDF of a discrete RV: heads in 3 tosses
B = stats.binom(n=3, p=0.5)
print(B.cdf([0, 1, 2, 3]))                       # staircase values F(0..3)
print(B.cdf(2) - B.cdf(1), B.pmf(2))             # jump = PMF

# 5. dF/dx = f, checked numerically at x = 1 for Exp(0.25)
h = 1e-6
print((E.cdf(1 + h) - E.cdf(1 - h)) / (2 * h), E.pdf(1))

# 6. Inverse-transform sampling: uniform numbers -> exponential numbers
rng = np.random.default_rng(0)
u = rng.random(100_000)
x = -np.log(1 - u) / 0.25                        # F^{-1}(u) for Exp(0.25)
print(x.mean().round(3), (x > 4).mean().round(3))
```

Output:

```text
1.0
0.44800000000000006
0.25 0.25 4.0
0.3934693402873666 0.36787944117144233 4.0
0.6826894921370859 0.022750131948179195
[0.6827, 0.9545, 0.9973]
0.0013498980316300933 1.2815515655446004
[0.125 0.5   0.875 1.   ]
0.375 0.3750000000000001
0.1947001957575134 0.19470019576785122
3.993 0.368
```

> ⚠️ **SciPy gotchas.** `stats.norm(loc, scale)` takes the **standard deviation** $`\sigma`$, not the variance $`\sigma^2`$. `stats.expon(scale=...)` takes the **mean** $`1/\lambda`$, not the rate $`\lambda`$. `stats.uniform(loc, scale)` takes $`a`$ and the **width** $`b-a`$, not $`b`$.

---

## 19. 🎓 Professor Emphasised

1. A continuous RV gives **probability 0 to every single value** ($`P(1.2973125) = 0`$), so it has **no PMF**.
2. The **PDF is probability per unit length**; probability of an interval is the **area under the PDF** over it.
3. PDF properties: $`f_X\ge0`$; total area $`=1`$; $`P(A)`$ = integral over the interval(s) of $`A`$; the PDF is an **exact probability model**.
4. Uniform: area of the rectangle $`= f_X(x)(b-a) = 1`$, so $`f_X = 1/(b-a)`$.
5. Exponential $`\lambda e^{-\lambda x}`$ for $`x\ge0`$; Normal $`\frac{1}{\sigma\sqrt{2\pi}}e^{-(x-\mu)^2/2\sigma^2}`$ with $`\mu`$ the centre and $`\sigma^2`$ the spread.
6. **CDF $`F_X(a) = P(X\le a)`$ is common to both DRV and CRV**: a sum of the PMF or an integral of the PDF.
7. DRV: differences of the CDF give the PMF. CRV: the derivative of the CDF gives the PDF.
8. $`F_X(-\infty) = 0`$, $`F_X(\infty) = 1`$, $`P(a<X\le b) = F_X(b) - F_X(a)`$ (derived from the union of two disjoint events).
9. The CDF is **non-decreasing**, and it is "yet another probability model".
10. Valid PMF: non-negative numbers adding to 1. Valid PDF: non-negative function with total area 1.
11. 📅 **2nd test: 19 December 2026** (boxed on p.38).

---

## 20. ✏️ Clarifications to the Board

| Page | Written | Correct reading |
|:-:|:--|:--|
| 33 | $`\int_{x-\Delta x}^{x+\Delta x} f_X(x)\,dx`$ | Same letter $`x`$ in the limits and as the integration variable. Write $`\int_{x-\Delta x}^{x+\Delta x} f_X(t)\,dt`$; the value is the same |
| 35 | Property (iii): $`P(A) = \int_{I\in A} f_X(x)\,dx`$, "where $`I`$ is the interval corresp. to event $`A`$" | $`I`$ is a set of $`x`$-values, not an element of $`A`$: integrate over $`x\in I`$, i.e. $`P(A) = \int_{I} f_X(x)\,dx`$ (§6) |
| 37 | Exponential: "$`\lambda`$: Average ral." (ambiguous handwriting: "rate" or "val."; the transcription reads "val.") | If it means "rate", it is right. If it means "value", it is not: $`\lambda`$ is the average **rate** (events per unit time), and the average **value** of $`X`$ is $`1/\lambda`$ ($`\lambda=2`$ gives mean 0.5) |
| 37 | Normal: "$`\mu`$: Scale parameter", "$`\sigma^2`$: Shape parameter → spread" | $`\mu`$ is the **location** parameter (it shifts the bell); $`\sigma`$ is the **scale** parameter (spread). The normal family has no separate shape parameter: every normal is the same bell, shifted and stretched |
| 38 | Each tail beyond $`\mu\pm3\sigma`$ labelled "10%" | Each tail is **0.135%** (0.00135). Within $`\mu\pm3\sigma`$ lies 99.73%. A 10% tail begins at $`\mu+1.28\sigma`$; even the tail beyond $`\mu+\sigma`$ is only 15.87% |
| 39 | $`F_X(x_{i+1}) - F_X(x_i)`$ = PMF | Specifically $`= p_X(x_{i+1})`$, the PMF at the **right** point, when $`x_i, x_{i+1}`$ are consecutive values of the range |
| 40 | Vertical axis of the $`P(a<X\le b)`$ sketch labelled $`F_X(x)`$ | The shaded **areas** are $`F_X(a)`$ and $`F_X(b)`$, so the curve being shaded is the density: the axis should read $`f_X(x)`$ (as on p.39) |
| 41 | "any **continuous** function $`f(x)`$ s.t. $`f(x)\ge0`$ and $`\int_{-\infty}^{\infty}f(x) = 1`$" | The integral needs $`dx`$: $`\int_{-\infty}^{\infty}f(x)\,dx = 1`$. And continuity is not required: the uniform PDF (p.36) jumps at $`a`$ and $`b`$ |

Correct as written (checked): $`P(1.2973125) = 0`$ and "no PMF" (p.33); probability as area (p.34); properties (i), (ii), (iv) (pp.35–36); the uniform height $`1/(b-a)`$ (p.36); the exponential and normal formulas (pp.37–38); the CDF definitions (p.39); $`dF/dx = f`$, $`F_X(-\infty)=0`$, $`F_X(\infty)=1`$ and the derivation of $`P(a<X\le b) = F(b)-F(a)`$ (p.40); non-decreasing CDF and the PMF validity rule (p.41).

---

## 21. ⚠️ Common Confusions

| Confusion | Clarification |
|---|---|
| $`f_X(x)`$ is the probability that $`X = x`$ | No. For a CRV, $`P(X=x) = 0`$. $`f_X(x)`$ is a density: multiply by a length to get a probability |
| A PDF can't be bigger than 1 | It can ($`U(0,0.5)`$ has height 2). Only **areas** (probabilities) are capped at 1 |
| Probability 0 means impossible | Not for CRVs: every exact value has probability 0, yet one of them happens |
| $`P(a\le X\le b)`$ and $`P(a<X\le b)`$ are always equal | Equal for continuous RVs; different for discrete RVs when $`P(X=a)>0`$ |
| $`F(b)-F(a) = P(a\le X\le b)`$ | It is $`P(a < X \le b)`$: strict on the left |
| The CDF is only for continuous RVs | It works for both: a staircase for discrete, a smooth curve for continuous |
| $`F_X(x)`$ is only defined at values $`X`$ can take | It is defined for **every** real $`x`$ ($`F(1.7) = 4/8`$ for heads in 3 tosses) |
| For $`\text{Exp}(\lambda)`$, the mean is $`\lambda`$ | The mean is $`1/\lambda`$; $`\lambda`$ is the rate |
| In $`\mathcal N(\mu,\sigma^2)`$, the second number is the standard deviation | It is the **variance**. $`\mathcal N(170, 100)`$ has $`\sigma = 10`$. SciPy's `scale` wants $`\sigma`$ |
| 3σ events happen 10% of the time | 0.27% in total (0.135% per side) |
| A distribution with mean 4 min means you usually wait about 4 min | For the exponential, the median is only 2.77 min and 63% of waits are shorter than the mean |

---

## 22. 📝 Practice Problems

Difficulty: 🟢 basic · 🟡 exam-standard · 🔴 challenging / beyond the board. Every answer was checked with Python (SciPy/SymPy).

<details>
<summary><b>P1.</b> 🟢 X ~ U(0, 1). What is P(X = 0.5)? What is P(0.4 &lt; X ≤ 0.6)?</summary>

$`P(X = 0.5) = 0`$: a single point of a continuous RV. $`P(0.4 < X \le 0.6) = (0.6-0.4)/1 = 0.2`$.

</details>

<details>
<summary><b>P2.</b> 🟢 Buses come every 10 minutes and you arrive at a random time, so your wait is X ~ U(0, 10). Find P(X &gt; 7).</summary>

$`f = 1/10`$; $`P(X>7) = (10-7)/10 = 0.3`$.

</details>

<details>
<summary><b>P3.</b> 🟢 X ~ U(−2, 3). Find the height of the PDF and P(−1 &lt; X ≤ 1).</summary>

Height $`= 1/(3-(-2)) = 1/5 = 0.2`$. $`P = (1-(-1))\times0.2 = 0.4`$.

</details>

<details>
<summary><b>P4.</b> 🟢 Is f(x) = 2 on [0, 0.5] (0 elsewhere) a valid PDF?</summary>

Yes: $`f\ge0`$ and area $`= 2\times0.5 = 1`$. A density may exceed 1.

</details>

<details>
<summary><b>P5.</b> 🟢 f(x) = cx² on [0, 3]. Find c and P(X ≤ 1).</summary>

$`\int_0^3 cx^2dx = 9c = 1\Rightarrow c = 1/9`$. $`P(X\le1) = \frac19\int_0^1x^2dx = \frac19\cdot\frac13 = \frac1{27} = 0.0370`$.

</details>

<details>
<summary><b>P6.</b> 🟡 f(x) = c(1 − x²) on [−1, 1]. Find c and P(X &gt; 0.5).</summary>

$`\int_{-1}^1(1-x^2)dx = 2 - \frac23 = \frac43`$, so $`c = \frac34`$.

$`P(X>0.5) = \frac34\int_{0.5}^1(1-x^2)dx = \frac34\Big[x - \frac{x^3}{3}\Big]_{0.5}^1 = \frac34\Big(\frac23 - \frac{11}{24}\Big) = \frac34\cdot\frac{5}{24} = \frac{5}{32} = 0.15625`$.

</details>

<details>
<summary><b>P7.</b> 🟢 Calls arrive at a help desk on average every 5 minutes; the wait X for the next call is exponential. Find λ, P(X &gt; 10) and P(X ≤ 1).</summary>

Mean $`= 1/\lambda = 5`$, so $`\lambda = 0.2`$ per minute. $`P(X>10) = e^{-2} = 0.1353`$. $`P(X\le1) = 1 - e^{-0.2} = 0.1813`$.

</details>

<details>
<summary><b>P8.</b> 🟡 A bulb's lifetime is exponential with mean 1000 hours. It has already worked for 500 hours. What is the probability it lasts at least another 1000 hours?</summary>

Memoryless: $`P(X>1500\mid X>500) = P(X>1000) = e^{-1000/1000} = e^{-1} = 0.3679`$. The first 500 hours don't matter.

</details>

<details>
<summary><b>P9.</b> 🟡 Find the median of Exp(λ). Evaluate it for λ = 0.25.</summary>

Solve $`1 - e^{-\lambda m} = 0.5`$: $`m = \ln2/\lambda`$. For $`\lambda = 0.25`$: $`m = 2.7726`$ (below the mean 4).

</details>

<details>
<summary><b>P10.</b> 🟢 Heights X ~ N(170, 10²) cm. Find P(X &gt; 190) and P(X &lt; 155).</summary>

$`z = 2`$: $`P = 1 - \Phi(2) = 0.0228`$. $`z = -1.5`$: $`P = \Phi(-1.5) = 0.0668`$.

</details>

<details>
<summary><b>P11.</b> 🟡 Exam marks X ~ N(60, 15²). Find P(45 &lt; X ≤ 90) and the mark needed to be in the top 10%.</summary>

$`z`$-values: $`(45-60)/15 = -1`$, $`(90-60)/15 = 2`$. $`P = \Phi(2) - \Phi(-1) = 0.97725 - 0.15866 = 0.8186`$.

Top 10%: $`z = 1.2816`$, mark $`= 60 + 1.2816\times15 = 79.22`$.

</details>

<details>
<summary><b>P12.</b> 🟢 X ~ N(50, 16). What is the z-score of 58?</summary>

$`\sigma^2 = 16 \Rightarrow \sigma = 4`$. $`z = (58-50)/4 = 2`$. (A common slip is to divide by 16.)

</details>

<details>
<summary><b>P13.</b> 🟡 A machine's output is normal. Out of one million parts, about how many fall outside μ ± 3σ? What would the board's "10% per tail" predict?</summary>

$`2\times0.00135 = 0.0027`$, so about **2,700** parts. "10% per tail" would predict 200,000: off by a factor of about 74.

</details>

<details>
<summary><b>P14.</b> 🟢 X is a fair die roll. Find F(3.5) and P(2 &lt; X ≤ 5).</summary>

$`F(3.5) = P(X\le3.5) = P(X\in\{1,2,3\}) = 3/6 = 0.5`$.
$`P(2<X\le5) = F(5) - F(2) = 5/6 - 2/6 = 1/2`$ (the faces 3, 4, 5).

</details>

<details>
<summary><b>P15.</b> 🟡 X = heads in 3 fair tosses. Compute P(1 ≤ X ≤ 2) and F(2) − F(1). Why are they different?</summary>

$`P(1\le X\le2) = 3/8 + 3/8 = 6/8`$. $`F(2) - F(1) = 7/8 - 4/8 = 3/8`$.
$`F(2)-F(1) = P(1 < X \le 2)`$ leaves out $`P(X=1) = 3/8`$. For a discrete RV the endpoint has positive probability.

</details>

<details>
<summary><b>P16.</b> 🟡 A CRV has F(x) = x² on [0, 1] (0 below, 1 above). Find the PDF, P(0.2 &lt; X ≤ 0.6), and the median.</summary>

$`f(x) = F'(x) = 2x`$ on $`[0,1]`$. $`P = 0.6^2 - 0.2^2 = 0.32`$. Median: $`m^2 = 0.5\Rightarrow m = 1/\sqrt2 = 0.7071`$.

</details>

<details>
<summary><b>P17.</b> 🟡 F(x) = 1 − e^{−3x} for x ≥ 0 (0 otherwise). Find the PDF. Which named distribution is it, and what is its mean?</summary>

$`f(x) = 3e^{-3x}`$ for $`x\ge0`$: $`\text{Exp}(3)`$, mean $`1/3`$.

</details>

<details>
<summary><b>P18.</b> 🟡 Which are valid CDFs? (a) F(x) = x/2 for 0 ≤ x ≤ 2, 0 below, 1 above. (b) F(x) = x for 0 ≤ x ≤ 2, 0 below, 1 above. (c) F(x) = 1 − 1/x for x ≥ 1, 0 below.</summary>

(a) Valid: non-decreasing, from 0 to 1 (it is $`U(0,2)`$).
(b) Invalid: $`F(1.5) = 1.5 > 1`$, and it drops from 2 to 1 at $`x=2`$ (decreasing).
(c) Valid: non-decreasing, $`F(1) = 0`$, $`F(x)\to1`$. Its PDF is $`1/x^2`$ on $`[1,\infty)`$ (§14).

</details>

<details>
<summary><b>P19.</b> 🟡 Which are valid PMFs? (a) p_k = (1/2)^k for k = 1, 2, 3, … (b) p_k = 1/k for k = 1, 2, 3. (c) (0.5, 0.6, −0.1).</summary>

(a) Valid: non-negative, sums to 1.
(b) Invalid: $`1 + \frac12 + \frac13 = \frac{11}{6}\ne1`$.
(c) Invalid: adds to 1 but has a negative entry.

</details>

<details>
<summary><b>P20.</b> 🔴 Using inverse-transform sampling, turn the uniform number u = 0.5 into a sample from Exp(2).</summary>

$`x = -\ln(1-u)/\lambda = -\ln(0.5)/2 = \ln2/2 = 0.3466`$. (A simulation of 100,000 such samples with `np.random.default_rng(0)` has mean 0.4991, close to $`1/\lambda = 0.5`$.)

</details>

<details>
<summary><b>P21.</b> 🔴 Show that U(a, b) has mean (a + b)/2 and variance (b − a)²/12. Evaluate for U(2, 6).</summary>

$`E[X] = \int_a^b\frac{x}{b-a}dx = \frac{b^2-a^2}{2(b-a)} = \frac{a+b}{2}`$.
$`E[X^2] = \frac{b^3-a^3}{3(b-a)} = \frac{a^2+ab+b^2}{3}`$, so $`\text{Var} = E[X^2] - (E[X])^2 = \frac{(b-a)^2}{12}`$.
$`U(2,6)`$: mean 4, variance $`16/12 = 4/3`$.

</details>

<details>
<summary><b>P22.</b> 🔴 What is the peak height of N(0, 0.1²)? Is a PDF above 1 a problem?</summary>

$`\frac{1}{0.1\sqrt{2\pi}} = 3.989`$. Not a problem: the bell is very narrow, so its total area is still 1.

</details>

---

## 23. 🧾 Cheat Sheet

- **CRV:** values fill an interval; $`P(X = x) = 0`$ for every $`x`$; no PMF.
- **PDF:** probability per unit length. $`P(x_1\le X\le x_2) = \int_{x_1}^{x_2}f_X(x)\,dx`$ (area). Endpoints don't matter.
- **Valid PDF:** $`f\ge0`$, $`\int_{-\infty}^\infty f\,dx = 1`$. May exceed 1; need not be continuous.
- **Uniform** $`U(a,b)`$: $`f = \frac1{b-a}`$ on $`(a,b]`$; $`P`$ = length fraction; mean $`\frac{a+b}2`$, var $`\frac{(b-a)^2}{12}`$.
- **Exponential** $`\text{Exp}(\lambda)`$: $`f = \lambda e^{-\lambda x}`$, $`x\ge0`$; $`F = 1 - e^{-\lambda x}`$; $`P(X>x) = e^{-\lambda x}`$; mean $`1/\lambda`$; memoryless.
- **Normal** $`\mathcal N(\mu,\sigma^2)`$: $`f = \frac1{\sigma\sqrt{2\pi}}e^{-(x-\mu)^2/2\sigma^2}`$; $`\mu`$ location, $`\sigma`$ scale; $`z = (x-\mu)/\sigma`$; 68.27 / 95.45 / 99.73% within 1 / 2 / 3σ; each 3σ tail 0.135%.
- **CDF:** $`F_X(x) = P(X\le x)`$; $`\sum_{x_i\le x}p(x_i)`$ (DRV) or $`\int_{-\infty}^x f`$ (CRV).
- **CDF facts:** non-decreasing; $`F(-\infty) = 0`$, $`F(\infty) = 1`$; $`P(a<X\le b) = F(b) - F(a)`$.
- **Back again:** DRV: jump of $`F`$ = PMF. CRV: $`F' = f`$.
- **Valid PMF:** non-negative numbers summing to 1.

```python
from scipy import stats
X = stats.norm(loc=0, scale=1)      # also: stats.uniform(loc=a, scale=b-a), stats.expon(scale=1/lam)
print(X.pdf(0), X.cdf(1.96), X.sf(3), X.ppf(0.975))
# 0.3989422804014327 0.9750021048517795 0.0013498980316300933 1.959963984540054
```

`pdf` = density, `cdf` = $`P(X\le x)`$, `sf` = $`P(X>x)`$, `ppf` = inverse CDF (the $`x`$ with a given CDF value).

---

## 24. 📚 Go Deeper: Curated Links

| Topic | Why | Link |
|---|---|---|
| Probability 0 ≠ impossible | 3Blue1Brown explains exactly the p.33 idea, and why densities are needed | [3Blue1Brown — Why "probability of 0" does not mean "impossible"](https://www.youtube.com/watch?v=ZA4JkHKZM50) |
| Interactive distributions | Drag the parameters of uniform, exponential and normal and watch PDF/CDF change | [Seeing Theory (Brown University)](https://seeing-theory.brown.edu/) |
| The board's reference text | Tsitsiklis's own course (the board's first reference, p.20, is Tsitsiklis, *Introduction to Probability*, co-written with Bertsekas); lectures on continuous RVs, PDFs and CDFs | [MIT OCW 6.041 — Probabilistic Systems Analysis and Applied Probability](https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/) |
| 68–95–99.7 rule | Table of tail areas for any number of σ | [Wikipedia — 68–95–99.7 rule](https://en.wikipedia.org/wiki/68%E2%80%9395%E2%80%9399.7_rule) |
| CDF | Formal properties (non-decreasing, right-continuous, limits) | [Wikipedia — Cumulative distribution function](https://en.wikipedia.org/wiki/Cumulative_distribution_function) |
| Exponential | Memorylessness and the link to Poisson processes | [Wikipedia — Exponential distribution](https://en.wikipedia.org/wiki/Exponential_distribution) |
| Inverse-transform sampling | §16 in more depth | [Wikipedia — Inverse transform sampling](https://en.wikipedia.org/wiki/Inverse_transform_sampling) |
| In code | `pdf`, `cdf`, `sf`, `ppf` and the `loc`/`scale` convention | [SciPy — `scipy.stats.norm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html) |
| ML-oriented text | Ch. 6: probability and distributions for machine learning (free PDF) | [Mathematics for Machine Learning](https://mml-book.github.io/) |
| Second board reference | Yates & Goodman, *Probability and Stochastic Processes: A Friendly Introduction for Electrical and Computer Engineers*, chapter on continuous random variables | (book) |

---
⬅️ [Note 14 · Random Variables & PMFs](14-Random-Variables-PMF-Discrete-Distributions.md) · [Index](README.md)
