# 08 · Hypothesis Testing: Normality Tests, Z-Test, t-Tests and ANOVA

> **Course:** Data Analytics Laboratory · Dept. of DS & AI · IIIT Dharwad
>
> **Topic:** Statistical analysis from samples: population and sampling, hypothesis testing (H₀/H₁, α, p-value, errors, tails, confidence intervals), checking normality (skewness, kurtosis, Q-Q plot, Shapiro–Wilk, Kolmogorov–Smirnov/Lilliefors, D'Agostino–Pearson, Anderson–Darling), the Z-test, the t-tests (one-sample, pooled, Welch, paired), one-way ANOVA with Tukey's post-hoc test, and how to choose a test.
>
> **Figures / Code:** figures from [`code/figures_08.py`](code/figures_08.py); every snippet is collected and run in [`code/08_hypothesis_testing_deep_dive.ipynb`](code/08_hypothesis_testing_deep_dive.ipynb). Every number was computed with SciPy 1.18, statsmodels 0.14.6 and pandas 3.0.3.
>
> **Difficulty tags:** 🟢 core · 🟡 needs practice / exam-standard · 🔴 advanced / beyond the syllabus

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Population, Sample and Sampling](#2-population-sample-and-sampling-)
3. [Descriptive vs Inferential Statistics](#3-descriptive-vs-inferential-statistics-)
4. [The Normal Distribution and z-Scores](#4-the-normal-distribution-and-z-scores-)
5. [Hypotheses: H₀ and H₁](#5-hypotheses-h₀-and-h₁-)
6. [Test Statistic, Significance Level and p-Value](#6-test-statistic-significance-level-and-p-value-)
7. [One-Tailed vs Two-Tailed Tests](#7-one-tailed-vs-two-tailed-tests-)
8. [Type I and Type II Errors, and Power](#8-type-i-and-type-ii-errors-and-power-)
9. [Confidence Intervals](#9-confidence-intervals-)
10. [Assumptions Behind the Tests](#10-assumptions-behind-the-tests-)
11. [Why Check Normality? Skewness and Kurtosis](#11-why-check-normality-skewness-and-kurtosis-)
12. [Graphical Checks: Histogram and Q-Q Plot](#12-graphical-checks-histogram-and-q-q-plot-)
13. [The Shapiro–Wilk Test](#13-the-shapirowilk-test-)
14. [The Kolmogorov–Smirnov Test and Lilliefors' Correction](#14-the-kolmogorovsmirnov-test-and-lilliefors-correction-)
15. [The D'Agostino–Pearson Test and Anderson–Darling](#15-the-dagostinopearson-test-and-andersondarling-)
16. [A Complete Normality Workflow](#16-a-complete-normality-workflow-)
17. [When Normality Fails](#17-when-normality-fails-)
18. [The Z-Test](#18-the-z-test-)
19. [The t Distribution and the One-Sample t-Test](#19-the-t-distribution-and-the-one-sample-t-test-)
20. [Independent Two-Sample t-Test: Pooled and Welch](#20-independent-two-sample-t-test-pooled-and-welch-)
21. [The Paired t-Test](#21-the-paired-t-test-)
22. [One-Way ANOVA](#22-one-way-anova-)
23. [Post-Hoc Comparisons: Tukey's HSD](#23-post-hoc-comparisons-tukeys-hsd-)
24. [Choosing the Right Test](#24-choosing-the-right-test-)
25. [Statistical vs Practical Significance](#25-statistical-vs-practical-significance-)
26. [Common Confusions](#26-️-common-confusions)
27. [Exam / Viva Questions](#27--exam--viva-questions)
28. [Practice Problems](#28--practice-problems)
29. [Cheat Sheet](#29--cheat-sheet)
30. [Go Deeper](#30--go-deeper)
31. [Appendix: Errors in the Class Material](#appendix-errors-in-the-class-material)

---

## 1. Big Picture

> **We almost never see the whole picture.** We see a handful of measurements and must decide something about everything we did not measure. Hypothesis testing is a disciplined way to say "this pattern is too big to be luck" or "this could easily be luck".

Think of tasting soup. You do not drink the whole pot to know whether it needs salt; one spoonful (a **sample**) tells you about the pot (the **population**). But one spoonful can mislead: maybe you scooped a spot where the salt had not dissolved. Statistics puts a number on how much one spoonful can mislead.

**Statistical analysis** is the process of collecting data, summarising it, analysing it, and interpreting and presenting the result, so that decisions rest on evidence rather than guesses. A simple case: a teacher looks at the exam scores of a class to judge how well the class performed, and whether a new teaching method made a difference.

The whole note follows one pipeline:

```mermaid
flowchart LR
    Q["Question<br/>does the new drug work?"] --> S["Collect a sample"]
    S --> D["Describe it<br/>mean, SD, plots"]
    D --> A["Check assumptions<br/>normality, equal variance"]
    A --> T["Pick and run a test<br/>Z, t, ANOVA, non-parametric"]
    T --> P["p-value vs alpha"]
    P --> C["Conclusion about the population"]
```

| Question you are asking | Test (section) |
|---|---|
| Is this data normally distributed? | Shapiro–Wilk, KS/Lilliefors, D'Agostino–Pearson, Q-Q plot (§11–§16) |
| Does one mean equal a target value, σ known or n large? | one-sample Z-test (§18) |
| Does one mean equal a target value, σ unknown? | one-sample t-test (§19) |
| Do two separate groups have the same mean? | two-sample t-test, pooled or Welch (§20) |
| Did the same subjects change between two measurements? | paired t-test (§21) |
| Do three or more groups have the same mean? | one-way ANOVA, then Tukey (§22–§23) |
| Is a proportion (a percentage) equal to a target, or equal in two groups? | Z-test for proportions (§18) |

The Python tools come from `scipy.stats` (most tests) and `statsmodels` (Z-tests, Lilliefors, Tukey). Descriptive summaries (mean, median, standard deviation) use pandas, as in [Note 02](02-Pandas-DataFrames-and-Data-Cleaning.md); [Note 05](05-Descriptive-Statistics.md) treats descriptive statistics in depth.

---

## 2. Population, Sample and Sampling 🟢

### 2.1 Population vs sample

**Intuition.** An election exit poll asks a few thousand voters how they voted, yet predicts the result for millions. The millions are the population; the few thousand are the sample.

**Definitions.**

- **Population:** the *entire* group you want to know about. Example: all students in a school, every bottle a machine will ever fill.
- **Sample:** the subset you actually measure. Example: 50 students picked from the school.
- **Parameter:** a number that describes the population. It is fixed but usually unknown. Written with Greek letters: the population mean $`\mu`$ ("mu"), the population standard deviation $`\sigma`$ ("sigma"), a population proportion $`p`$.
- **Statistic:** a number computed from the sample. It is known but changes from sample to sample. Written with Latin letters: the sample mean $`\bar{x}`$ ("x-bar"), the sample standard deviation $`s`$, a sample proportion $`\hat{p}`$ ("p-hat").

A statistic is our **estimate** of the matching parameter: $`\bar{x}`$ estimates $`\mu`$, $`s`$ estimates $`\sigma`$, $`\hat{p}`$ estimates $`p`$.

**Why sample at all?** Measuring the whole population is often too expensive (surveying a whole country), too slow, or impossible (testing a fuse destroys it; you cannot test every fuse and still sell any). A well-chosen sample saves time and money and still gives reliable answers.

### 2.2 How to take a sample

A sample is only useful if it **represents** the population. The way you pick it is called the **sampling method**.

| Method | How it works | Everyday example |
|---|---|---|
| **Simple random sampling** | every member has the same chance of being picked | draw 50 roll numbers out of a hat |
| **Stratified sampling** | split the population into groups (strata) first, then sample randomly inside each group in proportion to its size | 10% of first-years, 10% of second-years, … |
| **Systematic sampling** | pick every k-th member from a list, after a random start | every 20th bottle off the production line |
| **Cluster sampling** | split into natural clusters, randomly pick whole clusters, measure everyone in them | pick 5 classrooms at random and survey everyone in them |
| **Convenience sampling** | take whoever is easy to reach | asking only your friends: **biased**, avoid for inference |

**Bias** means the sample systematically differs from the population (for example, an online poll misses people without internet). No formula can fix a biased sample, so the tests in this note all assume the sample is **random**.

```python
import pandas as pd
import numpy as np

rng = np.random.default_rng(0)
students = pd.DataFrame({
    "year": rng.choice(["1st", "2nd", "3rd", "4th"], size=1000, p=[0.4, 0.3, 0.2, 0.1]),
    "score": rng.normal(65, 12, size=1000).round(),
})
simple = students.sample(n=50, random_state=1)                                   # simple random
strat = students.groupby("year").sample(frac=0.05, random_state=1)               # stratified, 5% of each year
system = students.iloc[rng.integers(0, 20)::20]                                  # systematic, every 20th row
print(students["year"].value_counts(normalize=True).round(2).to_dict())
print(strat["year"].value_counts(normalize=True).round(2).to_dict())
print(len(simple), len(strat), len(system))
# {'1st': 0.37, '2nd': 0.3, '3rd': 0.23, '4th': 0.1}
# {'1st': 0.38, '2nd': 0.3, '3rd': 0.22, '4th': 0.1}
# 50 50 50
```

The stratified sample reproduces the population's year mix almost exactly (only rounding of 5% of each group differs); a simple random sample of 50 matches it only on average.

### 2.3 Sampling error and the sampling distribution

**Intuition.** Two friends each take a spoonful of the same soup. Their spoonfuls taste slightly different, although the pot is the same. The difference between a sample statistic and the population parameter, caused only by *which* members happened to be picked, is the **sampling error**.

If we could take every possible sample of size $`n`$ and compute $`\bar{x}`$ for each, the collection of all those $`\bar{x}`$ values would form the **sampling distribution of the mean**. All of hypothesis testing rests on knowing the shape of this distribution.

**Worked example 2.1 (every sample, by hand).** A tiny population has six values: 4, 6, 8, 10, 12, 14.

1. Population mean: $`\mu = (4+6+8+10+12+14)/6 = 54/6 = 9`$.
2. Population standard deviation (divide by $`N = 6`$, because this is the whole population): deviations from 9 are −5, −3, −1, 1, 3, 5; squares 25, 9, 1, 1, 9, 25; sum 70; $`\sigma = \sqrt{70/6} = \sqrt{11.667} = 3.416`$.
3. All samples of size 2 without repetition: there are $`\binom{6}{2} = 15`$ of them, for example (4, 6) with mean 5, (4, 14) with mean 9, (12, 14) with mean 13.
4. The 15 sample means are 5, 6, 7, 7, 8, 8, 9, 9, 9, 10, 10, 11, 11, 12, 13.
5. Their average is $`135/15 = 9`$, exactly $`\mu`$. On average the sample mean hits the target; we say $`\bar{x}`$ is an **unbiased** estimator of $`\mu`$.
6. Their standard deviation is 2.160, smaller than $`\sigma = 3.416`$: averages vary less than single values.

**Sanity check:** the smallest possible mean (4 + 6)/2 = 5 and the largest (12 + 14)/2 = 13 appear once each, and the middle value 9 appears most often (three times), so the sampling distribution is already bunching around $`\mu`$.

### 2.4 Standard error and the Central Limit Theorem

The standard deviation of the sampling distribution has its own name, the **standard error (SE)** of the mean:

```math
\text{SE}(\bar{x}) = \frac{\sigma}{\sqrt{n}}
```

where $`\sigma`$ is the population standard deviation and $`n`$ the sample size. When $`\sigma`$ is unknown we plug in the sample standard deviation $`s`$: $`\text{SE} \approx s/\sqrt{n}`$. Quadrupling the sample size halves the standard error.

The **Central Limit Theorem (CLT)** says: whatever the shape of the population (as long as its variance is finite), the sampling distribution of $`\bar{x}`$ gets closer and closer to a **normal** (bell-shaped) curve as $`n`$ grows. This is why the bell curve appears in almost every test, even when the raw data is not bell-shaped.

![Skewed population of waiting times and the distribution of 5000 sample means for n = 2, 10 and 40; the means become bell-shaped and narrower, with SD close to sigma over root n](images/08_sampling_distribution_clt.png)

The population above is strongly skewed (most waits are short, a few are very long). With $`n = 2`$ the sample means are still skewed; by $`n = 40`$ they follow the red normal curve closely, and their spread 1.58 matches $`\sigma/\sqrt{n} = 1.59`$.

```python
import numpy as np

rng = np.random.default_rng(11)
population = rng.exponential(scale=10, size=100_000)        # skewed population
for n in (2, 10, 40):
    means = rng.choice(population, size=(5000, n)).mean(axis=1)
    print(n, round(means.mean(), 2), round(means.std(), 2), round(population.std() / np.sqrt(n), 2))
# 2 10.01 7.25 7.1
# 10 10.0 3.18 3.17
# 40 9.99 1.58 1.59
```

**Where it is used.** Opinion polls quote a "margin of error" that is about 2 standard errors; quality engineers decide how many items to inspect from how small they need the SE to be.

---

## 3. Descriptive vs Inferential Statistics 🟢

**Intuition.** A cricket scorecard *describes* the match that was played. A commentator saying "on this pitch, 280 will be a winning score" is *inferring* something about matches not yet played.

- **Descriptive statistics** summarise the data you have: mean, median, mode, standard deviation, range, percentiles, histograms. They make no claim beyond the data. Example: "the average score of this class is 75."
- **Inferential statistics** use a sample to draw conclusions about the population, with a statement of uncertainty. Example: "from a sample of 50 students, the average score of *all* students in the school is between 72 and 78, with 95% confidence", or "the new method raises scores; the chance of a difference this large by luck alone is 2%."

| | Descriptive | Inferential |
|---|---|---|
| Goal | summarise what was observed | generalise to what was not observed |
| Output | numbers and plots | estimates, confidence intervals, p-values, decisions |
| Uncertainty | none (it is just the data) | always stated (SE, CI, p-value) |
| Tools in this lab | `df.describe()`, `df.mean()`, histograms | `scipy.stats` tests, `statsmodels` |

Inference always starts with description: you look at the sample's mean, spread and shape before testing anything.

```python
import pandas as pd
from scipy import stats

scores = pd.Series([72, 75, 78, 70, 74, 77, 80, 69, 76, 79])
print(scores.describe().round(2).to_dict())              # descriptive: this class only
ci = stats.ttest_1samp(scores, popmean=0).confidence_interval()
print(round(ci.low, 2), round(ci.high, 2))                # inferential: all such students
# {'count': 10.0, 'mean': 75.0, 'std': 3.74, 'min': 69.0, '25%': 72.5, '50%': 75.5, '75%': 77.75, 'max': 80.0}
# 72.32 77.68
```

---

## 4. The Normal Distribution and z-Scores 🟢

**Intuition.** Measure the heights of a thousand adults. Most are near the average, fewer are very short or very tall, and the counts fall off smoothly and symmetrically on both sides. That symmetric bell shape is the **normal distribution** (also called the Gaussian distribution).

**Definition.** A normal distribution is described completely by two numbers, its mean $`\mu`$ (the centre) and its standard deviation $`\sigma`$ (the spread). We write $`X \sim N(\mu, \sigma)`$, read "X follows a normal distribution with mean μ and standard deviation σ". (Some books write the variance $`\sigma^2`$ in the second slot; SciPy uses $`\sigma`$, called `scale`.) Its properties:

- bell-shaped and symmetric about $`\mu`$, so mean = median = mode;
- the tails extend forever but become tiny quickly;
- the **68–95–99.7 rule**: about 68.3% of values lie within 1σ of the mean, 95.4% within 2σ and 99.7% within 3σ.

![Normal curve with the share of area between each standard deviation: 34.1 percent either side of the mean, 13.6 percent between one and two SD, 2.1 percent between two and three SD](images/08_normal_curve_rule.png)

The **z-score** of a value $`x`$ says how many standard deviations it lies from the mean:

```math
z = \frac{x - \mu}{\sigma}
```

A z-score of 0 is exactly average; $`z = 2`$ is two standard deviations above. If $`X`$ is normal, then $`Z`$ follows the **standard normal distribution** $`N(0, 1)`$, and one table (or `stats.norm`) answers every question about every normal distribution.

**Worked example 4.1.** Adult heights are normal with $`\mu = 165`$ cm and $`\sigma = 7`$ cm. What share of adults is shorter than 178 cm?

1. $`z = (178 - 165)/7 = 13/7 = 1.857`$.
2. The area under the standard normal curve to the left of 1.857 is $`\Phi(1.857) = 0.968`$ ($`\Phi`$, capital "phi", is the standard normal cumulative distribution function: the area to the left of a point).
3. So 96.8% of adults are shorter than 178 cm, and 3.2% are taller.

**Sanity check:** 178 cm is a bit less than 2σ (179 cm) above the mean; by the 68–95–99.7 rule about 2.3% are above 2σ, so "a little more than 2.3% are taller" fits 3.2%.

```python
from scipy import stats

z = (178 - 165) / 7
print(round(z, 3), round(stats.norm.cdf(z), 3), round(stats.norm.sf(z), 3))   # sf = 1 - cdf
print(round(stats.norm.cdf(178, loc=165, scale=7), 3))                         # same, no z needed
print(stats.norm.ppf([0.95, 0.975, 0.995]).round(3))                           # critical values
# 1.857 0.968 0.032
# 0.968
# [1.645 1.96  2.576]
```

`cdf` gives the area to the left, `sf` (survival function) the area to the right, and `ppf` (percent point function) goes backwards: from an area to the z value. The three numbers 1.645, 1.960 and 2.576 recur all through this note.

---

## 5. Hypotheses: H₀ and H₁ 🟢

**Intuition: a courtroom.** The accused is presumed innocent. The prosecution must bring evidence strong enough to reject that presumption "beyond reasonable doubt". If the evidence is weak, the verdict is "not guilty", which is *not* the same as "proven innocent".

A **hypothesis** is a testable statement about a population, usually about a relationship between variables or about the value of a parameter. **Hypothesis testing** is the method that uses sample data to decide whether the evidence is strong enough to reject a hypothesis.

- **Null hypothesis, H₀** ("H-nought"): the default, "nothing special is happening" statement: no effect, no difference, the parameter equals a stated value. It always contains an equals sign. Example: $`H_0: \mu = 50`$.
- **Alternative hypothesis, H₁** (also written $`H_a`$): what you suspect, the "there is an effect" statement. Example: $`H_1: \mu \neq 50`$.

The test assumes H₀ is true and asks how surprising the data would then be. H₀ plays the role of "innocent".

**Example (a cold remedy).** 100 people with a cold are split at random: 50 get Drug X, 50 get no medication. The question is whether Drug X helps people recover within 24 hours.

- H₀: Drug X has no effect; the recovery rate within 24 hours is the same with and without it.
- H₁: Drug X changes the recovery rate (two-sided), or, if the only interest is improvement, Drug X raises the recovery rate (one-sided).

**Example (blood sugar).** H₀: a new drug has no effect on blood sugar. H₁: the new drug lowers blood sugar.

**A good hypothesis is** clear and precise, testable and measurable with data, and based on prior knowledge or theory. "The drug is good" is not testable; "the mean fall in fasting blood sugar after 4 weeks is greater than zero" is.

**Possible decisions.** There are only two: **reject H₀** (the data is inconsistent with it) or **fail to reject H₀** (the data is consistent with it). We never "accept" or "prove" H₀; absence of evidence is not evidence of absence.

---

## 6. Test Statistic, Significance Level and p-Value 🟢

### 6.1 The five steps

1. **State H₀ and H₁.**
2. **Choose the test** that fits the data (one or two groups? paired? is σ known? is the data normal?).
3. **Fix the significance level α** *before* looking at the result. Usually α = 0.05.
4. **Compute the test statistic and its p-value** from the sample.
5. **Decide:** if p-value < α, reject H₀; if p-value ≥ α, fail to reject H₀. State the conclusion in words about the original question.

### 6.2 The test statistic

**Intuition.** A thermometer turns "how hot is it?" into one number. A **test statistic** turns "how far is my sample from what H₀ predicts?" into one number, measured in standard errors.

Most test statistics in this note have the same shape:

```math
\text{test statistic} = \frac{\text{estimate} - \text{value claimed by } H_0}{\text{standard error of the estimate}}
```

A value near 0 means the data agrees with H₀; a value far from 0 (in either direction, for a two-sided test) means the data disagrees.

### 6.3 Significance level α

The **significance level α** ("alpha") is the probability of rejecting H₀ when H₀ is actually true, which you agree to tolerate. With α = 0.05 you accept that, in the long run, 5 out of 100 true null hypotheses will be wrongly rejected. Common choices: 0.05 (default), 0.01 (stricter, for medicine or safety), 0.10 (looser, for exploratory work).

### 6.4 The p-value

**Intuition.** You suspect a coin is biased and toss it 10 times: 9 heads. If the coin were fair, how often would you see something as lopsided as this, or more so? About 2% of the time (worked out below). That "how often, if H₀ were true" number is the p-value.

**Definition.** The **p-value** is the probability, *computed assuming H₀ is true*, of getting a test statistic **at least as extreme as** the one observed.

- small p-value (below α): the data would be rare under H₀, so we reject H₀;
- large p-value: the data is quite ordinary under H₀, so we have no reason to reject it.

**Worked example 6.1 (the coin).** H₀: the coin is fair (P(heads) = 0.5). H₁: it is not fair (two-sided). Observed: 9 heads in 10 tosses.

1. "As extreme or more" means 9 or 10 heads, or by symmetry 0 or 1 heads.
2. Under H₀, $`P(k \text{ heads}) = \binom{10}{k} 0.5^{10}`$, and $`0.5^{10} = 1/1024`$.
3. $`P(10) = 1/1024`$, $`P(9) = 10/1024`$, so $`P(9 \text{ or } 10) = 11/1024 = 0.01074`$.
4. Two-sided: double it, $`p = 22/1024 = 0.0215`$.
5. 0.0215 < 0.05, so reject H₀: the evidence suggests the coin is biased.

**Sanity check:** with α = 0.01 the decision flips (0.0215 > 0.01), which is why α must be fixed before seeing the data.

```python
from scipy import stats

res = stats.binomtest(k=9, n=10, p=0.5, alternative="two-sided")
print(round(res.pvalue, 4), 22 / 1024)
# 0.0215 0.021484375
```

**What a p-value is NOT.** It is not the probability that H₀ is true, and 1 − p is not the probability that H₁ is true. It is a statement about the *data*, assuming H₀.

---

## 7. One-Tailed vs Two-Tailed Tests 🟢

**Intuition.** A two-tailed test is a security guard watching both doors; a one-tailed test watches only the door you expect the intruder to use. Watching one door catches intruders there more easily, but misses any who come through the other door.

- **Two-tailed test:** H₁ says "different" ($`\mu \neq \mu_0`$). Extreme values in either direction count as evidence. α is split between the two tails: 0.025 each for α = 0.05, so the critical values are ±1.96 for a z statistic.
- **Left-tailed test:** H₁ says "less" ($`\mu < \mu_0`$). Only very negative statistics count. The whole α sits in the left tail: critical value −1.645.
- **Right-tailed test:** H₁ says "greater" ($`\mu > \mu_0`$). Critical value +1.645.

Here $`\mu_0`$ ("mu-nought") is the value claimed by H₀. The **critical value** is the boundary of the **rejection region**: if the statistic falls beyond it, reject H₀. Comparing the statistic with the critical value always gives the same decision as comparing the p-value with α.

![Standard normal curves with the rejection region shaded red: both tails beyond plus or minus 1.96, the left tail beyond minus 1.645, and the right tail beyond plus 1.645](images/08_rejection_regions.png)

For a symmetric statistic, **one-sided p = two-sided p / 2** when the effect is in the predicted direction. Choose the direction **before** seeing the data, from the research question; switching to one-sided after seeing the data to get p below 0.05 is cheating (it doubles the real type I error rate on that side).

In SciPy every t-test takes `alternative="two-sided"` (default), `"less"` or `"greater"`. `"less"` means the first group's mean (or the sample mean) is smaller than the second's (or than `popmean`).

---

## 8. Type I and Type II Errors, and Power 🟡

**Intuition: a smoke alarm.** It can go off when there is no fire (false alarm) or stay silent during a fire (missed fire). Making it more sensitive reduces missed fires but causes more false alarms.

| Decision \ Truth | H₀ is true | H₀ is false |
|---|---|---|
| **Fail to reject H₀** | correct decision (probability 1 − α) | **Type II error**, a false negative (probability β) |
| **Reject H₀** | **Type I error**, a false positive (probability α) | correct decision: **power** (probability 1 − β) |

- **Type I error (false positive):** rejecting a true H₀. Its probability is α, which you choose.
- **Type II error (false negative):** failing to reject a false H₀. Its probability is β ("beta").
- **Power = 1 − β:** the probability of correctly detecting a real effect. A common target is 0.80.

For a fixed sample size, lowering α raises β. The only way to lower both is to collect more data (or reduce noise in the measurements).

**Worked example 8.1 (power of a Z-test).** A machine should fill bottles with $`\mu_0 = 500`$ ml; the fill volume has σ = 4 ml. We test $`n = 36`$ bottles, two-sided, α = 0.05. If the machine really fills 498 ml on average, how likely is the test to notice?

1. Standard error: $`4/\sqrt{36} = 4/6 = 0.6667`$.
2. Rejection region in ml: reject if $`\bar{x} < 500 - 1.96 \times 0.6667 = 498.693`$ or $`\bar{x} > 501.307`$.
3. If the true mean is 498, then $`\bar{x} \sim N(498, 0.6667)`$. $`P(\bar{x} < 498.693) = \Phi\left(\frac{498.693 - 498}{0.6667}\right) = \Phi(1.04) = 0.851`$.
4. $`P(\bar{x} > 501.307)`$ is essentially 0.
5. Power ≈ 0.851, so β ≈ 0.149: about 15% of such studies would miss the 2 ml under-fill.

**Sanity check:** the shift of 2 ml is 3 standard errors; a 3-SE shift with a 1.96 cut-off leaves about 1.04 SE of "safe" room, and $`\Phi(1.04) \approx 0.85`$.

![Two sampling distributions of the bottle mean, one centred at 500 under H0 and one at 498; the red tails are alpha, the orange area under the 498 curve inside the acceptance region is beta = 0.149](images/08_type1_type2_power.png)

**Sample size for a target power.** For a two-sided one-sample Z-test, the sample size that gives power $`1 - \beta`$ to detect a shift $`\delta`$ ("delta") is

```math
n = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2 \, \sigma^2}{\delta^2}
```

where $`z_{1-\alpha/2}`$ is the two-sided critical value (1.96) and $`z_{1-\beta}`$ the standard normal value with area $`1-\beta`$ to its left (0.842 for 80% power). For δ = 2, σ = 4: $`n = (1.96 + 0.842)^2 \times 16 / 4 = 7.851 \times 4 = 31.4`$, so 32 bottles.

```python
import numpy as np
from scipy import stats

se = 4 / np.sqrt(36)
lo, hi = 500 - 1.96 * se, 500 + 1.96 * se
power = stats.norm.cdf(lo, 498, se) + stats.norm.sf(hi, 498, se)
print(round(lo, 3), round(hi, 3), round(power, 3))
n80 = (stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) ** 2 * 4**2 / 2**2
print(round(n80, 1))

# simulation: how often does a t-test at alpha = 0.05 reject?
rng = np.random.default_rng(2)
true_h0 = np.mean([stats.ttest_1samp(rng.normal(500, 4, 36), 500).pvalue < 0.05 for _ in range(10000)])
false_h0 = np.mean([stats.ttest_1samp(rng.normal(498, 4, 36), 500).pvalue < 0.05 for _ in range(10000)])
print(true_h0, false_h0)
# 498.693 501.307 0.851
# 31.4
# 0.0513 0.824
```

When H₀ is true the test rejects about 5% of the time (that is α); when the mean is really 498 it rejects about 82% of the time (the power; a little below 0.851 because the t-test must estimate σ).

**Where it is used.** Clinical trials must report the power calculation that fixed their sample size; A/B tests at web companies are sized the same way.

---

## 9. Confidence Intervals 🟢

**Intuition.** Instead of saying "the fish is exactly here", a fisherman casts a net. A **confidence interval (CI)** is a net cast around the estimate: a range of plausible values for the unknown parameter.

```math
\text{confidence interval} = \text{estimate} \pm \text{margin of error}, \qquad \text{margin of error} = (\text{critical value}) \times \text{SE}
```

For a mean with σ unknown, the 95% CI is $`\bar{x} \pm t_{0.975,\,n-1} \cdot s/\sqrt{n}`$, where $`t_{0.975,\,n-1}`$ is the t critical value with $`n-1`$ degrees of freedom (§19).

**Correct meaning of "95%".** The method catches the true parameter in 95% of repeated samples. If 100 different teams each took a sample and built a 95% CI, about 95 of the intervals would contain the true μ and about 5 would miss it. For any one interval the true μ is either inside or not; "95% confident" refers to the long-run success rate of the method. Wider intervals mean more uncertainty.

![Fifty 95 percent confidence intervals from fifty random samples; 48 cross the true mean of 500 and 2, drawn in red, miss it](images/08_ci_coverage.png)

**Worked example 9.1 (juice bottles).** A machine is supposed to fill 500 ml. Ten bottles give 492, 488, 495, 485, 490, 493, 487, 491, 489, 490 ml.

1. Mean: $`\bar{x} = 4900/10 = 490`$ ml.
2. Deviations from 490: 2, −2, 5, −5, 0, 3, −3, 1, −1, 0; squares 4, 4, 25, 25, 0, 9, 9, 1, 1, 0; sum 78.
3. $`s = \sqrt{78/9} = \sqrt{8.667} = 2.944`$ ml. SE $`= 2.944/\sqrt{10} = 0.931`$ ml.
4. $`t_{0.975,\,9} = 2.262`$. Margin $`= 2.262 \times 0.931 = 2.106`$ ml.
5. 95% CI: 490 ± 2.106, that is **487.89 to 492.11 ml**.

The interval does not contain 500, so a two-sided test of H₀: μ = 500 at α = 0.05 rejects H₀. This link always holds: **a 95% CI contains exactly the values of μ₀ that a two-sided test at α = 0.05 would not reject.** (Here t = (490 − 500)/0.931 = −10.74, p = 0.000002.)

**Sanity check:** the mean is 10 ml below target, more than 10 standard errors away; a rejection is expected.

```python
import numpy as np
from scipy import stats

ml = np.array([492, 488, 495, 485, 490, 493, 487, 491, 489, 490])
res = stats.ttest_1samp(ml, popmean=500)
ci = res.confidence_interval(confidence_level=0.95)
print(ml.mean(), round(ml.std(ddof=1), 3), round(ci.low, 2), round(ci.high, 2))
print(round(res.statistic, 2), f"{res.pvalue:.1e}")
# 490.0 2.944 487.89 492.11
# -10.74 2.0e-06
```

`ddof=1` makes NumPy divide by $`n - 1`$ (the sample standard deviation); the default `ddof=0` divides by $`n`$. pandas `.std()` already uses $`n-1`$.

---

## 10. Assumptions Behind the Tests 🟢

**Intuition.** A recipe assumes a working oven. If the oven runs 50 °C too hot, following the recipe exactly still burns the cake. Every test has an "oven" of assumptions; when they fail, the p-value can be wrong even though the arithmetic is right.

| Assumption | Meaning | How to check | Tests that need it |
|---|---|---|---|
| **Random sampling and independence** | each observation is a random draw and does not influence another | study design (cannot be tested afterwards) | all |
| **Normality** | the data (or the differences, or the residuals) come from a normal population | Q-Q plot, Shapiro–Wilk, D'Agostino (§11–§16) | t-tests and ANOVA with small samples; Z-test with tiny n |
| **Equal variances (homogeneity)** | the groups have the same spread σ | compare SDs; Levene's test (§20) | pooled t-test, classic ANOVA |
| **Adequate sample size** | big enough for the CLT and for useful power | n ≥ 30 per group is a common rule of thumb for the CLT | Z-tests (and proportion tests: at least about 10 successes and 10 failures) |

Violations can lead to wrong conclusions: a too-small p-value (false discoveries) or a too-large one (missed effects). What to do when they fail:

- non-normal data, small n → transform the data or use a non-parametric test (§17);
- unequal variances → Welch's t-test (§20) or Welch's ANOVA;
- dependent observations (same person measured twice) → paired tests (§21).

---

## 11. Why Check Normality? Skewness and Kurtosis 🟢

### 11.1 Why normality matters

The t-test and ANOVA calculate their p-values from the t and F distributions, which are exact only when the data come from normal populations. With large samples the CLT rescues the *means*, but with small samples, or with strongly skewed or outlier-ridden data, the p-values can be badly off. So before such a test we ask: "could this data reasonably have come from a normal distribution?"

For every normality test in this note:

- **H₀:** the data come from a normal distribution.
- **H₁:** the data do not come from a normal distribution.

So, unlike most tests, here *failing* to reject is the outcome people hope for. A large p-value means "no evidence against normality", not "proved normal".

### 11.2 Quick numeric checks

Before formal tests, look at four numbers:

- **mean vs median:** close in a symmetric distribution; the mean is pulled toward a long tail;
- **skewness:** asymmetry;
- **kurtosis:** tail heaviness;
- **range in SD units:** in a normal sample of a few hundred, values beyond 3.5 SD are very rare.

**Skewness (intuition).** A see-saw: if a few very heavy children sit far out on the right, the balance point (the mean) shifts right of where most children sit (the median). A long right tail gives **positive** skew (incomes, waiting times); a long left tail gives **negative** skew (age at retirement, exam scores with a ceiling).

**Kurtosis (intuition).** It measures how much of the variation comes from rare, extreme values in the tails. Heavy tails (more outliers than a normal curve) give high kurtosis; light tails (values that stop abruptly, like a uniform distribution) give low kurtosis.

**Definitions.** For a sample $`x_1, \dots, x_n`$ with mean $`\bar{x}`$, define the $`k`$-th central moment $`m_k = \frac{1}{n}\sum_{i=1}^{n} (x_i - \bar{x})^k`$ (the average of the $`k`$-th powers of the deviations). Then

```math
g_1 = \frac{m_3}{m_2^{3/2}} \quad\text{(skewness)}, \qquad g_2 = \frac{m_4}{m_2^{2}} - 3 \quad\text{(excess kurtosis)}
```

A normal distribution has skewness 0 and kurtosis 3; subtracting 3 gives the **excess kurtosis**, which is 0 for a normal curve, positive for heavy tails, negative for light tails (a uniform distribution has −1.2). `scipy.stats.kurtosis` returns the excess kurtosis by default (`fisher=True`); `fisher=False` gives the raw value.

Rough guide for "close to normal": |skewness| below about 0.5 and |excess kurtosis| below about 1. These are hints only; the tests in §13–§15 make the decision.

**Worked example 11.1.** Data: 1, 2, 2, 3, 7 ($`n = 5`$).

1. Mean: $`15/5 = 3`$. Median: 2. The mean is above the median: a hint of right skew.
2. Deviations: −2, −1, −1, 0, 4.
3. Squares: 4, 1, 1, 0, 16; sum 22; $`m_2 = 22/5 = 4.4`$.
4. Cubes: −8, −1, −1, 0, 64; sum 54; $`m_3 = 54/5 = 10.8`$.
5. Fourth powers: 16, 1, 1, 0, 256; sum 274; $`m_4 = 274/5 = 54.8`$.
6. Skewness: $`g_1 = 10.8 / 4.4^{1.5} = 10.8 / 9.2297 = 1.170`$ (clearly right-skewed: the single 7 dominates the cubes).
7. Excess kurtosis: $`g_2 = 54.8 / 4.4^2 - 3 = 54.8/19.36 - 3 = 2.831 - 3 = -0.169`$.

**Sanity check:** the cube of the one big deviation (64) outweighs all negative cubes together (−10), so the skewness must be positive.

```python
import numpy as np
import pandas as pd
from scipy import stats

x = np.array([1, 2, 2, 3, 7])
print(round(stats.skew(x), 3), round(stats.kurtosis(x), 3), round(stats.kurtosis(x, fisher=False), 3))
s = pd.Series(x)
print(round(s.skew(), 3), round(s.kurt(), 3))    # pandas: bias-corrected versions
# 1.17 -0.169 2.831
# 1.744 3.322
```

pandas reports **bias-corrected** versions (often written $`G_1`$ and $`G_2`$), which differ noticeably for tiny samples and agree with SciPy's for large ones. Use the same function throughout a report and say which one; `stats.skew(x, bias=False)` and `stats.kurtosis(x, bias=False)` reproduce pandas.

---

## 12. Graphical Checks: Histogram and Q-Q Plot 🟢

### 12.1 Histogram with a fitted normal curve

Draw the histogram with `density=True` and overlay the normal curve with the sample's own mean and SD. For normal data the bars follow the curve. A histogram is quick but depends on the bin width, and with small samples it looks ragged even for perfectly normal data.

### 12.2 The Q-Q plot

**Intuition.** Line up 100 people by height, and next to them line up 100 "ideal" heights that a perfect normal distribution would produce, from the shortest to the tallest. Pair them off: shortest with shortest, …, tallest with tallest. If the real people are normally distributed, each real height is a fixed multiple of its ideal partner plus a constant, so the pairs fall on a straight line.

**Definition.** A **quantile–quantile (Q-Q) plot** draws the sorted data (the *sample quantiles*) on the vertical axis against the matching *theoretical quantiles* of the standard normal distribution on the horizontal axis. The theoretical quantile for the $`i`$-th smallest of $`n`$ values is the z value with area $`p_i`$ to its left, using a **plotting position** such as $`p_i = (i - 0.5)/n`$. If the data is normal with mean μ and SD σ, the points lie near the straight line $`\text{data} = \mu + \sigma z`$.

**Worked example 12.1.** Five exam scores: 52, 61, 64, 70, 88. Mean 67, SD $`s = 13.416`$.

| i | sorted score | $`p_i = (i-0.5)/5`$ | theoretical z | value predicted by the line $`67 + 13.416 z`$ |
|:-:|:-:|:-:|:-:|:-:|
| 1 | 52 | 0.1 | −1.282 | 49.8 |
| 2 | 61 | 0.3 | −0.524 | 60.0 |
| 3 | 64 | 0.5 | 0 | 67.0 |
| 4 | 70 | 0.7 | 0.524 | 74.0 |
| 5 | 88 | 0.9 | 1.282 | 84.2 |

The three middle scores sit near or slightly below the line and the top score 88 lies above it: a hint of a longer right tail. With 5 points nothing can be concluded firmly; Q-Q plots become informative from about 20 points.

(`scipy.stats.probplot` uses a slightly different plotting position, Filliben's, so its theoretical quantiles for this example are −1.129, −0.486, 0, 0.486, 1.129, and it draws a least-squares line instead of $`\bar{x} + s z`$. The reading is the same.)

### 12.3 Reading the shape of a Q-Q plot

![Histograms and normal Q-Q plots of five samples of 200 values: normal, right-skewed, light-tailed uniform, heavy-tailed t, and bimodal, with skewness, excess kurtosis and Shapiro p-values](images/08_qq_patterns.png)

| Q-Q pattern | Meaning | Example above (n = 200) |
|---|---|---|
| points on the line | normal | skew −0.04, excess kurtosis 0.28, Shapiro p = 0.89 |
| curve bending upward (convex, a "smile") | right skew: the top values are too far out | skew 1.63, excess kurtosis 4.13 |
| S-shape, flat at both ends | light tails: data stops sooner than a normal would (uniform) | excess kurtosis −1.08 |
| inverted S, ends pulled away in opposite directions | heavy tails: more extreme values than a normal | excess kurtosis 2.05 |
| a step or jump in the middle | two groups mixed together (bimodal) | excess kurtosis −1.60 |
| a single point far off at one end | an outlier | |

```python
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

scores = np.array([52, 61, 64, 70, 88])
p = (np.arange(1, 6) - 0.5) / 5
print(stats.norm.ppf(p).round(3))                       # theoretical quantiles by hand

(osm, osr), (slope, intercept, r) = stats.probplot(scores, dist="norm")
print(osm.round(3), round(r, 4))                        # Filliben positions, correlation of the points

fig, ax = plt.subplots()
stats.probplot(scores, dist="norm", plot=ax)            # or statsmodels: sm.qqplot(scores, line="s")
# [-1.282 -0.524  0.     0.524  1.282]
# [-1.129 -0.486  0.     0.486  1.129] 0.9652
```

The correlation `r` of the Q-Q points is a number version of "how straight is the line": the closer to 1, the more normal. The Shapiro–Wilk test builds on exactly this idea.

---

## 13. The Shapiro–Wilk Test 🟢

**Intuition.** Turn the Q-Q plot into one number that says how straight the points are. If the sorted data line up almost perfectly with the ideal normal positions, the number is close to 1.

**Definition.** With the sorted data $`x_{(1)} \le x_{(2)} \le \dots \le x_{(n)}`$ (the brackets mean "the $`i`$-th smallest"), the **Shapiro–Wilk statistic** is

```math
W = \frac{\left( \sum_{i=1}^{n} a_i \, x_{(i)} \right)^2}{\sum_{i=1}^{n} (x_i - \bar{x})^2}
```

- The denominator is the ordinary sum of squared deviations, a measure of spread.
- The numerator is a second, "normal-shaped" estimate of spread built from the sorted values. The weights $`a_i`$ come from the expected positions of sorted values in a normal sample; they are antisymmetric ($`a_{n+1-i} = -a_i`$), so the sum becomes $`\sum a_i (x_{(n+1-i)} - x_{(i)})`$ over the outer pairs.
- If the data is normal, both estimates agree and $`W`$ is close to 1. $`W`$ always lies between 0 and 1. Small $`W`$ → reject normality. (W is essentially the squared correlation of the Q-Q plot.)

**Hypotheses.** H₀: the data is normally distributed; H₁: it is not. Reject H₀ if p < α.

**Worked example 13.1.** Scores 52, 61, 64, 70, 88 ($`n = 5`$). For $`n = 5`$ the published Shapiro–Wilk table gives $`a = 0.6646`$ for the outermost pair and $`0.2413`$ for the next pair (the middle value gets weight 0).

1. Outer pair: $`88 - 52 = 36`$. Next pair: $`70 - 61 = 9`$.
2. $`b = 0.6646 \times 36 + 0.2413 \times 9 = 23.926 + 2.172 = 26.097`$.
3. Numerator: $`b^2 = 681.07`$.
4. Denominator: deviations from 67 are −15, −6, −3, 3, 21; squares 225, 36, 9, 9, 441; sum 720.
5. $`W = 681.07 / 720 = 0.946`$.
6. SciPy gives W = 0.946 and p = 0.709 > 0.05: fail to reject; five points give no evidence against normality.

**Sanity check:** SciPy reports 0.94607 against our 0.94593 because it computes the weights with Royston's approximation instead of the printed table; the difference is in the fourth decimal.

```python
import numpy as np
from scipy import stats

scores = np.array([52, 61, 64, 70, 88])
w, p = stats.shapiro(scores)
print(round(w, 4), round(p, 3))
# 0.9461 0.709
```

**Strengths and limits.**

- Among the most **powerful** normality tests (best at detecting non-normality) for small and medium samples, which is why it is the usual first choice.
- SciPy accepts any $`n \ge 3`$; for $`n > 5000`$ it warns that the p-value may be inaccurate.
- With small $`n`$ even good tests have low power: failing to reject with 10 points says little.
- With very large $`n`$ it detects trivial departures. In 5000 values from a t distribution with 30 degrees of freedom (excess kurtosis only 0.36, visually indistinguishable from normal), Shapiro–Wilk gives p = 0.0003; the first 30 of those same values give p = 0.97. Always look at the Q-Q plot and ask whether the departure *matters*.

**Where it is used.** Checking residuals of regression models, checking each group before a t-test or ANOVA, quality-control data in manufacturing.

---

## 14. The Kolmogorov–Smirnov Test and Lilliefors' Correction 🟡

### 14.1 The KS test

**Intuition.** Draw two staircases: one climbs by 1/n at each data point (what the data actually did), the other is the smooth S-curve that a normal distribution predicts. Walk along both and find the biggest vertical gap. A big gap means the data does not follow that normal curve.

**Definitions.**

- The **empirical CDF** of the sample, $`F_n(x)`$, is the fraction of data values that are $`\le x`$. It is a staircase rising by $`1/n`$ at each data point.
- $`F_0(x)`$ is the CDF (cumulative distribution function: the area to the left of $`x`$) of the **fully specified** reference distribution, for example $`N(65, 10)`$.
- The **KS statistic** is the largest vertical distance between them:

```math
D = \max_{x} \left\lvert F_n(x) - F_0(x) \right\rvert
```

To compute it, check just before and just after each step: with sorted data, $`D^{+} = \max_i \left( \tfrac{i}{n} - F_0(x_{(i)}) \right)`$ and $`D^{-} = \max_i \left( F_0(x_{(i)}) - \tfrac{i-1}{n} \right)`$, and $`D = \max(D^{+}, D^{-})`$.

**Worked example 14.1.** Is it plausible that the scores 52, 61, 64, 70, 88 come from $`N(65, 10)`$ (a mean and SD known in advance, for example from previous years)?

| i | $`x_{(i)}`$ | $`F_0(x_{(i)})`$ | $`i/n - F_0`$ | $`F_0 - (i-1)/n`$ |
|:-:|:-:|:-:|:-:|:-:|
| 1 | 52 | 0.0968 | 0.2 − 0.0968 = 0.1032 | 0.0968 − 0 = 0.0968 |
| 2 | 61 | 0.3446 | 0.4 − 0.3446 = 0.0554 | 0.3446 − 0.2 = 0.1446 |
| 3 | 64 | 0.4602 | 0.6 − 0.4602 = 0.1398 | 0.4602 − 0.4 = 0.0602 |
| 4 | 70 | 0.6915 | 0.8 − 0.6915 = 0.1085 | 0.6915 − 0.6 = 0.0915 |
| 5 | 88 | 0.9893 | 1.0 − 0.9893 = 0.0107 | 0.9893 − 0.8 = **0.1893** |

($`F_0(52) = \Phi((52-65)/10) = \Phi(-1.3) = 0.0968`$, and so on.) So $`D = 0.189`$, and the p-value is 0.978: no evidence against $`N(65, 10)`$.

![Empirical CDF staircase of the five scores against the smooth CDF of N(65, 10); the largest vertical gap, D = 0.189, is at the score 88](images/08_ks_ecdf.png)

```python
import numpy as np
from scipy import stats

scores = np.array([52, 61, 64, 70, 88])
res = stats.kstest(scores, stats.norm(loc=65, scale=10).cdf)     # reference fixed in advance
print(round(res.statistic, 4), round(res.pvalue, 3))
# 0.1893 0.978
```

**SciPy 1.18 syntax.** Pass the reference distribution as a frozen distribution's `.cdf`: `stats.kstest(x, stats.norm(loc=m, scale=s).cdf)`. The older form `stats.kstest(x, "norm", args=(m, s))` raises a `TypeError` in SciPy 1.18. `stats.kstest(x, "norm")` without parameters compares with the *standard* normal N(0, 1), which is almost never what you want for raw data.

KS is general: the same test compares data with any continuous distribution (exponential, uniform, …), and `stats.ks_2samp(x, y)` compares two samples with each other.

### 14.2 The limitation: parameters estimated from the same data

The KS p-value is correct **only if the reference distribution is fixed before seeing the data**. In practice we rarely know μ and σ, so people plug in $`\bar{x}`$ and $`s`$ from the very sample being tested. That breaks the test:

1. The fitted curve is chosen to be as close to the data as possible, so the gap $`D`$ comes out systematically **smaller** than it would against the true distribution.
2. The standard KS table then gives p-values that are **too large**. The test becomes far too lenient (conservative): it rejects true H₀ much less often than α, and, worse, it often fails to detect real non-normality (low **power**).
3. **Lilliefors' test** fixes this: it uses the same $`D`$ but compares it with a distribution of $`D`$ worked out (by simulation) for the case where μ and σ are estimated. In Python: `statsmodels.stats.diagnostic.lilliefors(x, dist="norm")`.
4. Even with known parameters, KS is most sensitive near the centre of the distribution and weak in the tails, where both CDFs are close to 0 or 1. Shapiro–Wilk and Anderson–Darling are more powerful normality tests.

**Demonstration (simulation).** Draw 2000 samples of size 50 from a truly normal N(100, 15) population and count how often each version rejects at α = 0.05. A correct test should reject about 5% of the time.

```python
import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors

rng = np.random.default_rng(1)
n, reps = 50, 2000
known = estimated = lillie = 0
for _ in range(reps):
    x = rng.normal(100, 15, n)
    known += stats.kstest(x, stats.norm(loc=100, scale=15).cdf).pvalue < 0.05
    estimated += stats.kstest(x, stats.norm(loc=x.mean(), scale=x.std(ddof=1)).cdf).pvalue < 0.05
    lillie += lilliefors(x, dist="norm", pvalmethod="table")[1] < 0.05
print(known / reps, estimated / reps, lillie / reps)
# 0.052 0.0005 0.045
```

| Version | Rejection rate when H₀ is true (target 5%) |
|---|---|
| KS with μ, σ known in advance | 5.2% ✔ |
| KS with μ, σ estimated from the sample (plain) | 0.05% ✘ far too lenient |
| Lilliefors (corrected KS) | 4.5% ✔ |

`pvalmethod="table"` reads the p-value from a large simulated table of critical values; it reports p-values between 0.001 and 0.990, and values outside that range are returned as the end points (so 0.001 means "0.001 or smaller").

---

## 15. The D'Agostino–Pearson Test and Anderson–Darling 🟡

### 15.1 D'Agostino–Pearson (K²)

**Intuition.** A doctor checks two vital signs, temperature and blood pressure, and combines them into one "is something wrong?" score. D'Agostino–Pearson checks two shape signs, **skewness** and **kurtosis**, and combines them into one score.

**Definition.**

1. Compute the sample skewness and convert it to an approximately standard normal score $`Z_s`$ (`stats.skewtest`). Under normality $`Z_s \approx N(0, 1)`$.
2. Compute the sample kurtosis and convert it to $`Z_k`$ (`stats.kurtosistest`).
3. Combine them:

```math
K^2 = Z_s^2 + Z_k^2
```

4. Under H₀ (normality), $`K^2`$ follows a **chi-square distribution with 2 degrees of freedom** (the sum of two squared standard normals). Reject when $`K^2`$ is large: at α = 0.05 the critical value is 5.991.

`scipy.stats.normaltest(x)` runs the whole procedure. The kurtosis part needs at least about 20 values; SciPy warns or refuses for smaller samples. Because it looks only at skewness and kurtosis, it can miss shapes that keep both near normal values (and it is blind to *where* in the distribution the problem lies).

**Worked example 15.1.** Forty monthly incomes (in thousands) were generated from a right-skewed (log-normal) distribution.

1. Skewness 0.639 → $`Z_s = 1.776`$ (alone, p = 0.076).
2. Excess kurtosis −0.774 → $`Z_k = -1.172`$ (alone, p = 0.241).
3. $`K^2 = 1.776^2 + (-1.172)^2 = 3.154 + 1.373 = 4.527`$.
4. $`4.527 < 5.991`$; p = 0.104: D'Agostino–Pearson does **not** reject.
5. Yet Shapiro–Wilk gives W = 0.903, p = 0.0024, and Lilliefors gives p = 0.007: both **reject**. With $`n = 40`$ the moment-based test lacks the power to see a skew of 0.64, while Shapiro–Wilk uses the whole Q-Q shape.

```python
import numpy as np
from scipy import stats

incomes = np.round(np.random.default_rng(8).lognormal(mean=3.4, sigma=0.5, size=40), 1)
zs, zk, k2 = stats.skewtest(incomes), stats.kurtosistest(incomes), stats.normaltest(incomes)
print(round(stats.skew(incomes), 3), round(stats.kurtosis(incomes), 3))
print(round(zs.statistic, 3), round(zk.statistic, 3), round(zs.statistic**2 + zk.statistic**2, 3))
print(round(k2.statistic, 3), round(k2.pvalue, 3), round(stats.chi2.ppf(0.95, df=2), 3))
print(round(stats.shapiro(incomes).pvalue, 4))
# 0.639 -0.774
# 1.776 -1.172 4.527
# 4.527 0.104 5.991
# 0.0024
```

### 15.2 Anderson–Darling

The **Anderson–Darling (AD)** test, like KS, compares the empirical CDF with the normal CDF, but it adds up the squared gaps over the whole range and gives **extra weight to the tails**, where KS is weak. It is generally more powerful than KS and is a good companion to Shapiro–Wilk. It handles estimated μ and σ correctly.

```python
import numpy as np
from scipy import stats

incomes = np.round(np.random.default_rng(8).lognormal(mean=3.4, sigma=0.5, size=40), 1)
res = stats.anderson(incomes, dist="norm", method="interpolate")
print(round(res.statistic, 3), res.pvalue)
# 1.238 0.01
```

With `method="interpolate"` (required from SciPy 1.17 on to get a p-value) the p-value is read from a table that covers 0.01 to 0.15, so 0.01 means "0.01 or smaller". Here AD rejects normality as well.

### 15.3 The four tests side by side

| Test | Statistic | What it looks at | Strength | Weakness |
|---|---|---|---|---|
| Shapiro–Wilk | W (close to 1 = normal) | straightness of the Q-Q plot | most powerful all-rounder, n ≤ 5000 | over-sensitive for huge n |
| Kolmogorov–Smirnov | D (largest CDF gap) | the single largest gap | works for any fully specified distribution | needs known μ, σ; weak in the tails |
| Lilliefors | D | same as KS | correct when μ, σ are estimated | less powerful than SW |
| D'Agostino–Pearson | K² (chi-square, 2 df) | skewness and kurtosis | tells you *which* aspect fails | needs n ≥ 20; misses some shapes |
| Anderson–Darling | A² | whole CDF, tails weighted | strong on tail problems | p-value only from tables |

---

## 16. A Complete Normality Workflow 🟡

No single plot or test is enough. A sound check of several variables runs:

1. **Numbers:** mean, median, SD, skewness, excess kurtosis per variable.
2. **Pictures:** histogram with a fitted normal curve, and a Q-Q plot per variable.
3. **Hypotheses:** H₀ normal, H₁ not normal, α = 0.05.
4. **Tests:** Shapiro–Wilk, KS (with the Lilliefors correction when μ and σ are estimated), D'Agostino–Pearson.
5. **Summary table:** one row per variable with the Q-Q reading, each p-value and a final verdict.
6. **Reconcile:** when the tests disagree, ask which test is suited to the shape seen in the plot, and give the plot weight.

**Worked example 16.1.** Five variables of 200 values each, with the shapes of the figure in §12.3.

```python
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors

rng = np.random.default_rng(2026)
df = pd.DataFrame({
    "Normal": rng.normal(60, 8, 200),
    "RightSkew": rng.gamma(2, 6, 200) + 30,
    "Uniform": rng.uniform(40, 80, 200),
    "HeavyTail": 60 + 5 * rng.standard_t(3, 200),
    "Bimodal": np.r_[rng.normal(48, 4, 100), rng.normal(72, 4, 100)],
})

# step 1: descriptive numbers
desc = pd.DataFrame({"mean": df.mean(), "median": df.median(), "sd": df.std(),
                     "skew": df.apply(stats.skew), "ex_kurt": df.apply(stats.kurtosis)})
print(desc.round(2))

# step 4: tests
rows = []
for col in df:
    x = df[col].to_numpy()
    m, s = x.mean(), x.std(ddof=1)
    rows.append({"var": col,
                 "SW_p": stats.shapiro(x).pvalue,
                 "KS_p": stats.kstest(x, stats.norm(loc=m, scale=s).cdf).pvalue,
                 "Lillie_p": lilliefors(x, dist="norm", pvalmethod="table")[1],
                 "DAgo_p": stats.normaltest(x).pvalue})
res = pd.DataFrame(rows).set_index("var")
res["verdict"] = np.where((res[["SW_p", "Lillie_p", "DAgo_p"]] < 0.05).any(axis=1), "not normal", "normal")
print(res.to_string(float_format=lambda v: f"{v:.3g}"))
#             mean  median     sd  skew  ex_kurt
# Normal     60.59   60.92   8.75 -0.04     0.28
# RightSkew  41.76   40.33   8.40  1.63     4.13
# Uniform    62.75   64.25  11.76 -0.33    -1.08
# HeavyTail  58.70   59.34   7.27 -0.14     2.05
# Bimodal    59.66   60.00  12.88  0.01    -1.60
#               SW_p     KS_p  Lillie_p   DAgo_p     verdict
# var
# Normal       0.889    0.986     0.915    0.596      normal
# RightSkew 1.33e-11   0.0163     0.001  1.9e-17  not normal
# Uniform   3.31e-07   0.0235     0.001 1.49e-12  not normal
# HeavyTail 5.36e-05   0.0942   0.00103    0.001  not normal
# Bimodal   3.49e-11 1.71e-06     0.001        0  not normal
```

| Variable | Q-Q reading | SW p | plain KS p | Lilliefors p | D'Agostino p | Final verdict |
|---|---|:-:|:-:|:-:|:-:|---|
| Normal | on the line | 0.889 | 0.986 | 0.915 | 0.596 | **normal** |
| RightSkew | convex upward curve | 1.3 × 10⁻¹¹ | 0.016 | ≤ 0.001 | 1.9 × 10⁻¹⁷ | **not normal** (right skew) |
| Uniform | S-shape, flat ends | 3.3 × 10⁻⁷ | 0.024 | ≤ 0.001 | 1.5 × 10⁻¹² | **not normal** (light tails) |
| HeavyTail | ends pulled away | 5.4 × 10⁻⁵ | **0.094** | 0.001 | 0.001 | **not normal** (heavy tails) |
| Bimodal | step in the middle | 3.5 × 10⁻¹¹ | 1.7 × 10⁻⁶ | ≤ 0.001 | ≈ 0 | **not normal** (two groups) |

**Reconciling the disagreement.** For HeavyTail the plain KS test does not reject (p = 0.094) while every other test does. Two reasons, both from §14: plain KS used μ and σ estimated from the same data, which inflates its p-value; and KS is weakest in the tails, which is exactly where a heavy-tailed sample differs from a normal one. The Lilliefors p-value of the same D (0.001) agrees with the other tests and with the Q-Q plot, so the verdict is "not normal".

**Interpreting the mean–median gap and kurtosis together.** "Symmetric" is not "normal": Uniform and Bimodal both have skewness near 0 and mean ≈ median, but their kurtosis (−1.08, −1.60) and their Q-Q plots expose them.

---

## 17. When Normality Fails 🟡

**Intuition.** If a key does not fit the lock, you either reshape the key (transform the data) or use a different lock that does not care about the shape (a non-parametric test).

### 17.1 Transform the data

A **transformation** applies the same function to every value. For right-skewed positive data (incomes, reaction times, concentrations) the **log transformation** $`y = \ln x`$ compresses large values much more than small ones and often makes the data close to normal. Alternatives: square root (counts), reciprocal, and the Box–Cox family, which searches for the best power (`stats.boxcox`, positive data only). After transforming, re-check normality, then run the test on the transformed data and interpret the result on the transformed scale (a difference in mean log-income is a *ratio* of typical incomes).

![Histogram and Q-Q plot of 40 right-skewed incomes (Shapiro p = 0.002) and of their logarithms (Shapiro p = 0.146)](images/08_log_transform.png)

```python
import numpy as np
from scipy import stats

incomes = np.round(np.random.default_rng(8).lognormal(mean=3.4, sigma=0.5, size=40), 1)
logged = np.log(incomes)
print(round(stats.shapiro(incomes).pvalue, 4), round(stats.shapiro(logged).pvalue, 3))
print(round(stats.skew(incomes), 2), round(stats.skew(logged), 2))
# 0.0024 0.146
# 0.64 -0.19
```

### 17.2 Use a non-parametric test

**Non-parametric** tests do not assume a normal distribution. Most work on **ranks**: replace each value by its position in the sorted list (1 for the smallest). Ranks ignore how far out an outlier is, so one huge value cannot dominate. The price is a little less power when the data really is normal.

| Normal-theory test | Non-parametric counterpart | SciPy |
|---|---|---|
| one-sample t / paired t | Wilcoxon signed-rank test | `stats.wilcoxon(x - m0)` / `stats.wilcoxon(before, after)` |
| independent two-sample t | Mann–Whitney U test | `stats.mannwhitneyu(a, b)` |
| one-way ANOVA | Kruskal–Wallis H test | `stats.kruskal(a, b, c)` |

**Worked example 17.1 (Mann–Whitney U).** Waiting times (minutes) at two clinics. Clinic P: 3, 4, 4, 5, 6, 7, 9, 25. Clinic Q: 8, 10, 11, 12, 14, 15, 18, 40. Both samples are strongly skewed (Shapiro p = 0.0009 and 0.003).

1. Pool and rank all 16 values; tied values share the average rank (the two 4s get ranks 2 and 3, so 2.5 each).
2. Ranks of clinic P: 1, 2.5, 2.5, 4, 5, 6, 8, 15; rank sum $`R_P = 44`$.
3. $`U_P = R_P - n_P(n_P+1)/2 = 44 - 8 \times 9/2 = 44 - 36 = 8`$. ($`U`$ counts how many (P, Q) pairs have the P value larger: here 8 of the 64 pairs, all involving P's 25.)
4. SciPy: U = 8, p = 0.0135 < 0.05: waiting times differ.
5. Welch's t-test on the same data gives p = 0.089: the two outliers (25 and 40) inflate the SDs and hide the clear shift that the ranks reveal.

```python
from scipy import stats

clinic_p = [3, 4, 4, 5, 6, 7, 9, 25]
clinic_q = [8, 10, 11, 12, 14, 15, 18, 40]
u = stats.mannwhitneyu(clinic_p, clinic_q, alternative="two-sided")
t = stats.ttest_ind(clinic_p, clinic_q, equal_var=False)
print(u.statistic, round(u.pvalue, 4), round(t.pvalue, 4))
# 8.0 0.0135 0.0888
```

---

## 18. The Z-Test 🟢

**Intuition.** You know from years of records exactly how much a process wobbles (σ). Now you want to know whether its average has moved. Because the wobble is known, the standardised distance of the new average from the old one follows the standard normal curve exactly, and the normal table gives the p-value.

**When to use it.** The test statistic is compared with the standard normal distribution. That is exact when the population SD σ is **known** and the data is normal (or n is large enough for the CLT). In practice it is also used when $`n`$ is **large** (a rule of thumb is n > 30), because then $`s`$ is a very accurate estimate of σ and the t distribution is almost identical to the normal. For proportions it is the standard large-sample test.

### 18.1 One-sample Z-test

```math
z = \frac{\bar{x} - \mu_0}{\sigma / \sqrt{n}}
```

with $`\bar{x}`$ the sample mean, $`\mu_0`$ the value under H₀, $`\sigma`$ the known population SD and $`n`$ the sample size. Two-sided p-value: $`2\,(1 - \Phi(\lvert z \rvert))`$.

**Worked example 18.1.** The bottle machine of §8: σ = 4 ml known; 36 bottles average 498.5 ml. H₀: μ = 500; H₁: μ ≠ 500; α = 0.05.

1. SE $`= 4/\sqrt{36} = 0.6667`$.
2. $`z = (498.5 - 500)/0.6667 = -1.5/0.6667 = -2.25`$.
3. Two-sided p $`= 2 \times \Phi(-2.25) = 2 \times 0.01222 = 0.0244`$.
4. 0.0244 < 0.05 (equivalently |−2.25| > 1.96): reject H₀. The machine is under-filling.
5. One-sided (H₁: μ < 500) the p-value would be 0.0122.

**Sanity check:** 498.5 is 1.5 ml low, which is 2.25 standard errors, beyond the 1.96 cut-off but not by a lot; a p-value between 0.01 and 0.05 fits.

```python
import numpy as np
from scipy import stats
from statsmodels.stats.weightstats import ztest

# with a known sigma: compute z directly
z = (498.5 - 500) / (4 / np.sqrt(36))
print(z, round(2 * stats.norm.sf(abs(z)), 4), round(stats.norm.cdf(z), 4))

# with raw data and sigma estimated from the sample (large n): statsmodels
fills = np.random.default_rng(30).normal(498.5, 4, 36)    # 36 measured bottles
zstat, p = ztest(fills, value=500)
print(round(fills.mean(), 2), round(fills.std(ddof=1), 2), round(zstat, 3), round(p, 4))
# -2.25 0.0244 0.0122
# 498.6 3.72 -2.254 0.0242
```

SciPy has **no** one-sample Z-test function. Either compute z by hand with `stats.norm` (when σ is known), or use `statsmodels.stats.weightstats.ztest`, which estimates σ by the sample SD (the large-sample version). The raw-data run gives a slightly different z because its sample mean (498.60) and SD (3.72) are not exactly 498.5 and 4.

### 18.2 Two-sample Z-test

For two independent groups with known (or large-sample) SDs:

```math
z = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\dfrac{\sigma_1^2}{n_1} + \dfrac{\sigma_2^2}{n_2}}}
```

where subscripts 1 and 2 label the groups. H₀: $`\mu_1 = \mu_2`$.

**Worked example 18.2.** Food-delivery times. City A: $`n_1 = 50`$, mean 32.4 min, SD 6. City B: $`n_2 = 60`$, mean 29.8 min, SD 7. Are the mean times different? (Samples are large, so the SDs are used as σ.)

1. $`\sigma_1^2/n_1 = 36/50 = 0.72`$; $`\sigma_2^2/n_2 = 49/60 = 0.8167`$.
2. SE $`= \sqrt{0.72 + 0.8167} = \sqrt{1.5367} = 1.2396`$.
3. $`z = (32.4 - 29.8)/1.2396 = 2.6/1.2396 = 2.097`$.
4. p $`= 2(1 - \Phi(2.097)) = 0.036`$ < 0.05: reject H₀; City A is slower on average.

```python
import numpy as np
from scipy import stats

se = np.sqrt(6**2 / 50 + 7**2 / 60)
z = (32.4 - 29.8) / se
print(round(se, 4), round(z, 3), round(2 * stats.norm.sf(abs(z)), 4))
# 1.2396 2.097 0.036
```

With raw data use `ztest(x1, x2, value=0)` from `statsmodels.stats.weightstats`.

### 18.3 Z-test for one proportion

A **proportion** is a share of "successes", such as the fraction of visitors who buy. With $`x`$ successes in $`n`$ trials, $`\hat{p} = x/n`$. Under H₀: $`p = p_0`$,

```math
z = \frac{\hat{p} - p_0}{\sqrt{\dfrac{p_0 (1 - p_0)}{n}}}
```

The denominator uses $`p_0`$ because the SE is computed assuming H₀ is true. Valid when $`n p_0 \ge 10`$ and $`n(1-p_0) \ge 10`$ (roughly).

**Worked example 18.3.** A website's historical conversion rate is 40%. After a redesign, 96 of 200 visitors buy. Has the rate changed?

1. $`\hat{p} = 96/200 = 0.48`$.
2. SE $`= \sqrt{0.4 \times 0.6 / 200} = \sqrt{0.0012} = 0.03464`$.
3. $`z = (0.48 - 0.40)/0.03464 = 2.309`$.
4. Two-sided p = 0.0209 < 0.05: reject H₀; the conversion rate has changed (upward).
5. Check: $`200 \times 0.4 = 80`$ and $`200 \times 0.6 = 120`$, both ≥ 10.

### 18.4 Z-test for two proportions

Under H₀: $`p_1 = p_2`$, both groups share one rate, estimated by the **pooled proportion** $`\hat{p} = (x_1 + x_2)/(n_1 + n_2)`$:

```math
z = \frac{\hat{p}_1 - \hat{p}_2}{\sqrt{\hat{p}(1-\hat{p})\left(\dfrac{1}{n_1} + \dfrac{1}{n_2}\right)}}
```

**Worked example 18.4 (an A/B test).** Button A: 120 clicks out of 1000 views. Button B: 150 out of 1000.

1. $`\hat{p}_A = 0.12`$, $`\hat{p}_B = 0.15`$.
2. Pooled $`\hat{p} = 270/2000 = 0.135`$.
3. SE $`= \sqrt{0.135 \times 0.865 \times (0.001 + 0.001)} = \sqrt{0.00023355} = 0.015282`$.
4. $`z = (0.12 - 0.15)/0.015282 = -1.963`$.
5. Two-sided p = 0.0496: just below 0.05, so reject H₀ at the 5% level (but not at 1%). If the test had been planned one-sided (H₁: B is better), p = 0.0248.

```python
from statsmodels.stats.proportion import proportions_ztest

z1, p1 = proportions_ztest(count=96, nobs=200, value=0.40, prop_var=0.40)  # SE from p0
z2, p2 = proportions_ztest(count=[120, 150], nobs=[1000, 1000])             # pooled SE
print(round(z1, 3), round(p1, 4))
print(round(z2, 3), round(p2, 4))
# 2.309 0.0209
# -1.963 0.0496
```

For one proportion, `prop_var=0.40` makes statsmodels use $`p_0`$ in the SE as in the formula above; without it, statsmodels uses $`\hat{p}`$ (a slightly different, also common, version).

**Where it is used.** A/B testing of web pages and ads, election polling, defect rates in manufacturing, vaccine efficacy comparisons.

---

## 19. The t Distribution and the One-Sample t-Test 🟢

### 19.1 Why a new distribution?

**Intuition.** When σ is unknown we estimate it with $`s`$ from the same small sample. That estimate is itself shaky, which adds extra uncertainty. The **t distribution** is the bell curve widened to pay for that extra uncertainty: same symmetric shape, heavier tails.

**Definition.** If the data is normal, the statistic $`t = (\bar{x} - \mu)/(s/\sqrt{n})`$ follows a **Student's t distribution with $`n - 1`$ degrees of freedom (df)**. The **degrees of freedom** are the number of values free to vary once the mean is fixed: if 8 deviations must sum to zero, only 7 can be chosen freely. Smaller df → heavier tails → larger critical values. As df grows, the t curve approaches the standard normal (at df = 30 the 2.5% cut-off is 2.045, against 1.960 for the normal).

![The standard normal curve and t curves with 2, 5 and 30 degrees of freedom; the t curves have heavier tails, with two-sided 5 percent cut-offs 4.30, 2.57 and 2.04](images/08_t_vs_normal.png)

### 19.2 One-sample t-test

```math
t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}, \qquad \text{df} = n - 1
```

where $`s = \sqrt{\frac{1}{n-1}\sum (x_i - \bar{x})^2}`$ is the sample standard deviation.

**Worked example 19.1.** A battery maker claims a mean life of 10 hours. Eight batteries last 9.2, 10.1, 9.6, 9.8, 9.4, 10.0, 9.1, 9.5 hours. Is the true mean different from 10? α = 0.05, two-sided.

1. Mean: $`\bar{x} = 76.7/8 = 9.5875`$.
2. Deviations: −0.3875, 0.5125, 0.0125, 0.2125, −0.1875, 0.4125, −0.4875, −0.0875.
3. Squares: 0.15016, 0.26266, 0.00016, 0.04516, 0.03516, 0.17016, 0.23766, 0.00766; sum 0.90875.
4. $`s^2 = 0.90875/7 = 0.12982`$, $`s = 0.36031`$.
5. SE $`= 0.36031/\sqrt{8} = 0.36031/2.8284 = 0.12739`$.
6. $`t = (9.5875 - 10)/0.12739 = -0.4125/0.12739 = -3.238`$, df = 7.
7. Critical value $`t_{0.975,\,7} = 2.365`$. Since |−3.238| > 2.365, reject H₀. SciPy: p = 0.0143.
8. 95% CI: $`9.5875 \pm 2.365 \times 0.12739 = 9.5875 \pm 0.3012`$, that is 9.286 to 9.889 hours. It excludes 10, matching the decision.

**Sanity check:** all but two batteries fall short of 10, and the shortfall (0.41 h) is more than 3 standard errors.

```python
import numpy as np
from scipy import stats

life = np.array([9.2, 10.1, 9.6, 9.8, 9.4, 10.0, 9.1, 9.5])
res = stats.ttest_1samp(life, popmean=10)
print(round(res.statistic, 3), round(res.pvalue, 4), res.df)
print(round(stats.ttest_1samp(life, 10, alternative="less").pvalue, 4))   # H1: mean < 10
ci = res.confidence_interval()
print(round(ci.low, 3), round(ci.high, 3), round(stats.t.ppf(0.975, df=7), 3))
# -3.238 0.0143 7
# 0.0071
# 9.286 9.889 2.365
```

**Assumptions:** random, independent observations from a roughly normal population. With small n (as here), check normality first; with n above about 30, moderate non-normality matters little thanks to the CLT.

**Where it is used.** Checking a product against a specification, checking whether a lab instrument's average reading matches a certified standard.

---

## 20. Independent Two-Sample t-Test: Pooled and Welch 🟡

**Intuition.** Two teaching methods, two separate classes. Did one class score higher on average, by more than the natural student-to-student variation would explain?

"Independent" means the two groups contain different, unrelated subjects. H₀: $`\mu_1 = \mu_2`$.

### 20.1 Pooled (Student's) t-test: equal variances assumed

If both populations have the same σ, combine both samples to estimate it, the **pooled variance**:

```math
s_p^2 = \frac{(n_1 - 1)s_1^2 + (n_2 - 1)s_2^2}{n_1 + n_2 - 2}, \qquad t = \frac{\bar{x}_1 - \bar{x}_2}{s_p \sqrt{\dfrac{1}{n_1} + \dfrac{1}{n_2}}}, \qquad \text{df} = n_1 + n_2 - 2
```

$`s_1^2, s_2^2`$ are the two sample variances. $`(n-1)s^2`$ is just each group's sum of squared deviations, so $`s_p^2`$ is "total squared deviation ÷ total df".

**Worked example 20.1.** Scores with Method A: 72, 75, 78, 70, 74, 77. Method B: 80, 78, 85, 82, 79, 84.

1. Means: A $`= 446/6 = 74.333`$; B $`= 488/6 = 81.333`$.
2. Sums of squared deviations: A: 45.333; B: 39.333. (A: deviations −2.333, 0.667, 3.667, −4.333, −0.333, 2.667; squares add to 45.333.)
3. $`s_p^2 = (45.333 + 39.333)/(6 + 6 - 2) = 84.667/10 = 8.4667`$; $`s_p = 2.9098`$.
4. SE $`= 2.9098 \times \sqrt{1/6 + 1/6} = 2.9098 \times 0.57735 = 1.6799`$.
5. $`t = (74.333 - 81.333)/1.6799 = -7/1.6799 = -4.167`$, df = 10.
6. $`t_{0.975,\,10} = 2.228`$; |−4.167| > 2.228: reject H₀. p = 0.0019. Method B scores higher.

### 20.2 Welch's t-test: variances not assumed equal

If the spreads differ, pooling is wrong. **Welch's test** keeps each group's own variance:

```math
t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}}}, \qquad \text{df} = \frac{\left(\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}\right)^2}{\dfrac{(s_1^2/n_1)^2}{n_1 - 1} + \dfrac{(s_2^2/n_2)^2}{n_2 - 1}}
```

The df formula (the Welch–Satterthwaite approximation) is usually not a whole number. For Example 20.1 the variances are similar (9.07 and 7.87) and Welch gives almost the same answer: t = −4.167, df = 9.95, p = 0.0019.

**Worked example 20.2 (where the choice matters).** Group 1 (n = 5): 34, 55, 63, 31, 52, very spread out. Group 2 (n = 12): 36, 38, 35, 37, 34, 39, 36, 35, 38, 37, 36, 35, tightly clustered.

1. Means: 47.0 and 36.333; difference 10.667.
2. Variances: $`s_1^2 = 770/4 = 192.5`$; $`s_2^2 = 24.667/11 = 2.2424`$. The ratio is about 86.
3. **Pooled:** $`s_p^2 = (770 + 24.667)/15 = 52.978`$; SE $`= \sqrt{52.978 \times (1/5 + 1/12)} = 3.874`$; $`t = 10.667/3.874 = 2.753`$, df = 15, **p = 0.0148**: "significant".
4. **Welch:** $`s_1^2/n_1 = 38.5`$, $`s_2^2/n_2 = 0.18687`$; SE $`= \sqrt{38.687} = 6.220`$; $`t = 10.667/6.220 = 1.715`$.
5. Welch df $`= 38.687^2 / (38.5^2/4 + 0.18687^2/11) = 1496.67/(370.56 + 0.0032) = 4.04`$; **p = 0.161**: not significant.

The pooled test lets the 12 tight values shrink the variance estimate for the wild small group and wrongly claims a difference. **Default to Welch** unless you have a good reason to believe the variances are equal: when they are equal it loses almost nothing; when they are not, it protects you.

### 20.3 Levene's test for equal variances

**Levene's test** checks H₀: all groups have equal variances. It runs an ANOVA on the absolute deviations of each value from its group's centre (SciPy uses the median by default, which makes it robust to non-normality). For Example 20.2: p = 0.0021, so the variances clearly differ. For Example 20.1: p = 1.0.

```python
from scipy import stats

a = [72, 75, 78, 70, 74, 77]
b = [80, 78, 85, 82, 79, 84]
pooled = stats.ttest_ind(a, b)                       # equal_var=True is the default
welch = stats.ttest_ind(a, b, equal_var=False)
print(round(pooled.statistic, 3), round(pooled.pvalue, 4), pooled.df)
print(round(welch.statistic, 3), round(welch.pvalue, 4), round(welch.df, 2))

g1 = [34, 55, 63, 31, 52]
g2 = [36, 38, 35, 37, 34, 39, 36, 35, 38, 37, 36, 35]
print(round(stats.ttest_ind(g1, g2).pvalue, 4), round(stats.ttest_ind(g1, g2, equal_var=False).pvalue, 4))
print(round(stats.levene(g1, g2).pvalue, 4), round(stats.levene(a, b).pvalue, 4))
# -4.167 0.0019 10.0
# -4.167 0.0019 9.95
# 0.0148 0.1608
# 0.0021 1.0
```

**Where it is used.** Comparing two drugs in a randomised trial, two versions of a machine-learning model on separate test sets, salaries in two departments.

---

## 21. The Paired t-Test 🟢

**Intuition.** To test whether a diet works, weigh the *same* people before and after. People differ hugely in weight (60 kg to 100 kg), but each person is compared with themselves, so that person-to-person noise cancels out. Only the **changes** matter.

**Definition.** For pairs $`(x_i, y_i)`$, compute the differences $`d_i = x_i - y_i`$. Then run a one-sample t-test on the differences with H₀: mean difference $`\mu_d = 0`$:

```math
t = \frac{\bar{d}}{s_d / \sqrt{n}}, \qquad \text{df} = n - 1
```

$`\bar{d}`$ is the mean difference, $`s_d`$ the SD of the differences, $`n`$ the number of **pairs**. The normality assumption applies to the differences, not to the raw values.

**Worked example 21.1.** Six people's weights (kg) before and after a 6-week programme. Before: 82, 90, 77, 95, 88, 84. After: 79, 87, 77, 91, 85, 80. Did weight fall? H₁: mean loss > 0 (one-sided, decided before the study), α = 0.05.

1. Differences (before − after): 3, 3, 0, 4, 3, 4.
2. $`\bar{d} = 17/6 = 2.8333`$.
3. Deviations from 2.8333: 0.1667, 0.1667, −2.8333, 1.1667, 0.1667, 1.1667; squares 0.0278, 0.0278, 8.0278, 1.3611, 0.0278, 1.3611; sum 10.8333.
4. $`s_d = \sqrt{10.8333/5} = \sqrt{2.1667} = 1.4720`$. SE $`= 1.4720/\sqrt{6} = 0.6009`$.
5. $`t = 2.8333/0.6009 = 4.715`$, df = 5.
6. One-sided critical value $`t_{0.95,\,5} = 2.015`$; 4.715 > 2.015: reject H₀. One-sided p = 0.0026 (two-sided 0.0053).

**The wrong analysis.** Treating the same data as two independent groups gives t = 0.833, p = 0.42: no effect! The big differences *between* people (77 kg vs 95 kg) swamp the consistent 3 kg loss *within* each person. Choosing paired vs independent is decided by the **design**, not by which p-value looks better.

```python
from scipy import stats

before = [82, 90, 77, 95, 88, 84]
after = [79, 87, 77, 91, 85, 80]
res = stats.ttest_rel(before, after, alternative="greater")      # H1: before > after
print(round(res.statistic, 3), round(res.pvalue, 4))
print(round(stats.ttest_rel(before, after).pvalue, 4))            # two-sided
print(round(stats.ttest_ind(before, after).pvalue, 3))            # WRONG for paired data
# 4.715 0.0026
# 0.0053
# 0.424
```

**Where it is used.** Before/after studies, two measurements on the same patient (left eye vs right eye), comparing two ML models on the *same* cross-validation folds.

---

## 22. One-Way ANOVA 🟡

### 22.1 Why not several t-tests?

**Intuition.** Buy one lottery ticket and your chance of a "win" by luck is small; buy many and the chance of at least one lucky win grows. Each t-test at α = 0.05 is a ticket for a false positive. With 3 groups there are 3 pairwise tests; if they were independent, the chance of at least one false positive would be $`1 - 0.95^3 = 0.143`$. With 5 groups (10 pairs) it reaches $`1 - 0.95^{10} = 0.401`$. This overall chance is the **family-wise error rate**. In a simulation with three identical groups of 10, running the three t-tests produced at least one "significant" result in 12.1% of 5000 trials, while one ANOVA rejected in 5.2%.

**ANOVA** (analysis of variance) answers the single question "are *all* the group means equal?" with **one** test at level α.

- **H₀:** $`\mu_1 = \mu_2 = \dots = \mu_k`$ (all $`k`$ group means are equal).
- **H₁:** at least one mean differs from the others. (Not "all differ".)

### 22.2 The idea: between vs within

Despite its name, ANOVA compares **means** by comparing two kinds of **variation**:

- **Between-group variation:** how far the group means are from the overall (grand) mean. Large if the treatments differ.
- **Within-group variation:** how far individual values are from their own group mean. This is pure noise.

If the group means were really equal, the between-group variation would be about as large as noise. If it is much larger than noise, the means probably differ.

### 22.3 The formulas

Notation: $`k`$ groups; group $`j`$ has $`n_j`$ values $`x_{ij}`$ and mean $`\bar{x}_j`$; $`N = \sum n_j`$ values in total; grand mean $`\bar{x}`$.

```math
\text{SSB} = \sum_{j=1}^{k} n_j (\bar{x}_j - \bar{x})^2, \qquad \text{SSW} = \sum_{j=1}^{k} \sum_{i=1}^{n_j} (x_{ij} - \bar{x}_j)^2, \qquad \text{SST} = \text{SSB} + \text{SSW}
```

```math
\text{MSB} = \frac{\text{SSB}}{k - 1}, \qquad \text{MSW} = \frac{\text{SSW}}{N - k}, \qquad F = \frac{\text{MSB}}{\text{MSW}}
```

- SSB, SSW, SST: sums of squares between groups, within groups and total.
- MSB, MSW: mean squares, the sums divided by their degrees of freedom $`k-1`$ and $`N-k`$. MSW is the pooled variance of §20 extended to $`k`$ groups.
- Under H₀, $`F`$ follows the **F distribution** with $`(k-1, N-k)`$ degrees of freedom. $`F \approx 1`$ means "between ≈ noise"; a large F means the means differ. The test is always right-tailed.

### 22.4 Worked example: three fertilisers by hand

Plant heights (cm) after four weeks:

| Fertiliser A | Fertiliser B | Fertiliser C |
|:-:|:-:|:-:|
| 20 | 25 | 21 |
| 22 | 27 | 23 |
| 19 | 24 | 22 |
| 21 | 26 | 20 |
| 23 | 28 | 24 |

1. Group means: A $`= 105/5 = 21`$; B $`= 130/5 = 26`$; C $`= 110/5 = 22`$. Grand mean $`= 345/15 = 23`$. $`k = 3`$, $`N = 15`$.
2. **SSB** $`= 5(21-23)^2 + 5(26-23)^2 + 5(22-23)^2 = 5(4) + 5(9) + 5(1) = 20 + 45 + 5 = 70`$.
3. **SSW**, group by group:
   - A: deviations from 21 are −1, 1, −2, 0, 2; squares 1, 1, 4, 0, 4; sum 10.
   - B: deviations from 26 are −1, 1, −2, 0, 2; sum of squares 10.
   - C: deviations from 22 are −1, 1, 0, −2, 2; sum of squares 10.
   - SSW $`= 10 + 10 + 10 = 30`$.
4. Check: SST (squared deviations of all 15 values from 23) = 100 = 70 + 30 ✔.
5. df: between $`k - 1 = 2`$; within $`N - k = 12`$.
6. MSB $`= 70/2 = 35`$; MSW $`= 30/12 = 2.5`$.
7. $`F = 35/2.5 = 14.0`$.
8. Critical value $`F_{0.95}(2, 12) = 3.885`$. 14.0 > 3.885: reject H₀. p = 0.00073. At least one fertiliser gives a different mean height.

| Source | SS | df | MS | F | p |
|---|:-:|:-:|:-:|:-:|:-:|
| Between groups | 70 | 2 | 35 | 14.0 | 0.00073 |
| Within groups (error) | 30 | 12 | 2.5 | | |
| Total | 100 | 14 | | | |

**Sanity check:** within each group the values spread only ±2 cm around the mean, but B's mean sits 3 cm above the grand mean; the between-group spread clearly dominates.

![Plant heights for three fertilisers with each group mean as a red bar and the grand mean of 23 as a dashed line](images/08_anova_groups.png)

**Effect size.** $`\eta^2 = \text{SSB}/\text{SST} = 70/100 = 0.70`$ ("eta squared"): 70% of the variation in height is explained by the fertiliser.

```python
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm

a = [20, 22, 19, 21, 23]
b = [25, 27, 24, 26, 28]
c = [21, 23, 22, 20, 24]
f, p = stats.f_oneway(a, b, c)
print(round(f, 2), round(p, 5), round(stats.f.ppf(0.95, 2, 12), 3))

# the full ANOVA table, from a long-format DataFrame
df = pd.DataFrame({"height": a + b + c, "fert": ["A"] * 5 + ["B"] * 5 + ["C"] * 5})
model = smf.ols("height ~ C(fert)", data=df).fit()
print(sm.stats.anova_lm(model))
# 14.0 0.00073 3.885
#             df  sum_sq  mean_sq     F    PR(>F)
# C(fert)    2.0    70.0     35.0  14.0  0.000729
# Residual  12.0    30.0      2.5   NaN       NaN
```

In the formula `"height ~ C(fert)"`, `C(...)` tells statsmodels to treat `fert` as a categorical variable. (Do not name a Python variable `C` in the same script; the formula would pick it up instead.)

### 22.5 Assumptions and alternatives

1. Independent observations, within and between groups.
2. Normality within each group (or of the model residuals). Check with Shapiro–Wilk per group or on `model.resid`.
3. Equal variances across groups: Levene's test (`stats.levene(a, b, c)`). For the fertilisers: three identical spreads, Levene p = 1.0.

When they fail: unequal variances → **Welch's ANOVA** (for example `pingouin.welch_anova`) or SciPy's `stats.alexandergovern(a, b, c)`, which also does not assume equal variances; non-normal data with small groups → **Kruskal–Wallis** (`stats.kruskal(a, b, c)`; for the fertilisers H = 9.54, p = 0.0085).

ANOVA with only two groups gives exactly the pooled t-test: $`F = t^2`$ and the same p-value.

🔴 *Beyond the syllabus:* **two-way ANOVA** studies two factors at once (for example fertiliser and watering schedule) and their **interaction**; in statsmodels it is `smf.ols("height ~ C(fert) * C(water)", data=df)`.

---

## 23. Post-Hoc Comparisons: Tukey's HSD 🟡

**Intuition.** ANOVA is the smoke alarm saying "there is a fire somewhere in the building". A **post-hoc** ("after this") test goes room by room to find *which* means differ, while still keeping the overall false-alarm rate at α.

**Tukey's Honestly Significant Difference (HSD).** Two group means (equal group sizes $`n`$) are declared different if their gap exceeds

```math
\text{HSD} = q_{\alpha,\,k,\,N-k} \sqrt{\frac{\text{MSW}}{n}}
```

where $`q_{\alpha,\,k,\,N-k}`$ is the critical value of the **studentized range distribution** (the distribution of the largest minus the smallest of $`k`$ standardised means) with $`k`$ groups and $`N-k`$ error degrees of freedom. It accounts for all $`k(k-1)/2`$ comparisons at once.

**Worked example 23.1 (continuing the fertilisers).** $`k = 3`$, $`N - k = 12`$, MSW = 2.5, $`n = 5`$.

1. $`q_{0.05,\,3,\,12} = 3.773`$ (from tables or `stats.studentized_range.ppf(0.95, 3, 12)`).
2. $`\sqrt{2.5/5} = \sqrt{0.5} = 0.7071`$.
3. HSD $`= 3.773 \times 0.7071 = 2.668`$ cm.
4. Compare each gap:
   - |A − B| = |21 − 26| = 5 > 2.668 → **different** (adjusted p = 0.0008);
   - |A − C| = |21 − 22| = 1 < 2.668 → not different (p = 0.591);
   - |B − C| = |26 − 22| = 4 > 2.668 → **different** (p = 0.0046).
5. Conclusion: B gives taller plants than both A and C; A and C cannot be told apart.

Each confidence interval is the gap ± HSD, for example A − B: −5 ± 2.668 = (−7.668, −2.332), which excludes 0.

```python
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

a = [20, 22, 19, 21, 23]
b = [25, 27, 24, 26, 28]
c = [21, 23, 22, 20, 24]
print(round(stats.studentized_range.ppf(0.95, 3, 12), 3))
res = stats.tukey_hsd(a, b, c)
print(res.pvalue.round(4).tolist())

df = pd.DataFrame({"height": a + b + c, "fert": ["A"] * 5 + ["B"] * 5 + ["C"] * 5})
print(pairwise_tukeyhsd(df["height"], df["fert"], alpha=0.05))
# 3.773
# [[1.0, 0.0008, 0.5908], [0.0008, 1.0, 0.0046], [0.5908, 0.0046, 1.0]]
# Multiple Comparison of Means - Tukey HSD, FWER=0.05
# ====================================================
# group1 group2 meandiff p-adj   lower   upper  reject
# ----------------------------------------------------
#      A      B      5.0 0.0008  2.3321  7.6679   True
#      A      C      1.0 0.5908 -1.6679  3.6679  False
#      B      C     -4.0 0.0046 -6.6679 -1.3321   True
# ----------------------------------------------------
```

Run Tukey only after a significant ANOVA. Other post-hoc methods: **Bonferroni** (multiply each pairwise p by the number of comparisons; simple, conservative) and **Games–Howell** (for unequal variances).

---

## 24. Choosing the Right Test 🟢

```mermaid
flowchart TD
    Q{"What is compared?"} --> P["a proportion"]
    Q --> M["means"]
    Q --> N["is the data normal?"]
    N --> SW["Shapiro-Wilk + Q-Q plot<br/>(Lilliefors, D'Agostino, Anderson-Darling)"]
    P --> P1["one proportion vs a value:<br/>one-proportion Z-test"]
    P --> P2["two proportions:<br/>two-proportion Z-test"]
    M --> G1["one group vs a value"]
    M --> G2["two groups"]
    M --> G3["three or more groups"]
    G1 --> S1{"sigma known or n large?"}
    S1 -->|yes| Z1["one-sample Z-test"]
    S1 -->|no| T1["one-sample t-test<br/>(non-normal, small n: Wilcoxon)"]
    G2 --> PR{"same subjects twice?"}
    PR -->|yes| PT["paired t-test<br/>(non-normal: Wilcoxon signed-rank)"]
    PR -->|no| WT["Welch t-test (default)<br/>pooled t if variances equal<br/>(non-normal, small n: Mann-Whitney U)"]
    G3 --> AN["one-way ANOVA, then Tukey<br/>(unequal variances: Welch ANOVA)<br/>(non-normal, small n: Kruskal-Wallis)"]
```

| Situation | Test | Python |
|---|---|---|
| Is a variable normal? | Shapiro–Wilk (+ Q-Q plot) | `stats.shapiro(x)`, `stats.probplot(x, plot=ax)` |
| normality, μ and σ given in advance | Kolmogorov–Smirnov | `stats.kstest(x, stats.norm(loc=m, scale=s).cdf)` |
| normality, μ and σ estimated | Lilliefors | `lilliefors(x, dist="norm")` |
| normality via skew + kurtosis | D'Agostino–Pearson | `stats.normaltest(x)` |
| 1 mean, σ known / n large | one-sample Z | by hand with `stats.norm`; `ztest(x, value=m0)` |
| 1 mean, σ unknown | one-sample t | `stats.ttest_1samp(x, m0)` |
| 2 independent means | Welch t (or pooled t) | `stats.ttest_ind(a, b, equal_var=False)` |
| 2 independent means, large n | two-sample Z | `ztest(a, b)` |
| 2 paired means | paired t | `stats.ttest_rel(before, after)` |
| ≥ 3 means | one-way ANOVA + Tukey | `stats.f_oneway(...)`, `stats.tukey_hsd(...)` |
| equal variances? | Levene | `stats.levene(a, b, ...)` |
| 1 or 2 proportions | Z for proportions | `proportions_ztest(...)` |
| non-normal, small n | Wilcoxon / Mann–Whitney / Kruskal–Wallis | `stats.wilcoxon`, `stats.mannwhitneyu`, `stats.kruskal` |

**Worked example 24.1 (choosing).** "Do patients' cholesterol levels drop after a 3-month diet? 15 patients measured before and after; the 15 differences look normal on a Q-Q plot." Same subjects twice → paired; differences normal → **paired t-test**, one-sided if the research question is only about a drop.

---

## 25. Statistical vs Practical Significance 🔴

A tiny p-value says the effect is probably **not zero**; it does not say the effect is **large** or **important**. With a million users, an A/B test can declare a 0.01% change in click rate "highly significant" although nobody cares. Always report an **effect size** and a confidence interval next to the p-value.

- **Cohen's d** for two means: $`d = (\bar{x}_1 - \bar{x}_2)/s_p`$, the gap in units of the pooled SD. Rough guide: 0.2 small, 0.5 medium, 0.8 large. For Example 20.1, $`d = 7/2.910 = 2.41`$: a very large effect.
- **η²** for ANOVA: the share of variance explained (0.70 in §22.4).

---

## 26. ⚠️ Common Confusions

- **"p > 0.05, so H₀ is true / the data is normal."** No. Failing to reject means the data is *consistent* with H₀, often because the sample is too small to detect anything. Say "no evidence against normality".
- **"The p-value is the probability that H₀ is true."** No. It is the probability of data at least this extreme *if* H₀ were true.
- **"α and the p-value are the same thing."** α is a threshold chosen before the study; the p-value is computed from the data.
- **"A significant result is an important result."** Not necessarily; check the effect size (§25).
- **"Use the Z-test whenever n > 30, otherwise the t-test."** The cleaner rule: σ known → Z; σ estimated → t. For large n the two agree, so using t always is safe.
- **"`ttest_ind` defaults to Welch."** It does not: SciPy's default is `equal_var=True` (pooled). Pass `equal_var=False` for Welch.
- **Paired vs independent.** Decided by the study design (same subjects or not), never by which gives a smaller p-value.
- **Several t-tests instead of ANOVA.** Inflates the false-positive rate (§22.1). Use ANOVA, then a post-hoc test.
- **"ANOVA's H₁ says all means differ."** It says *at least one* differs; Tukey tells you which.
- **"ANOVA compares variances."** It compares *means*, by comparing between-group with within-group variance.
- **`stats.kstest(x, "norm")` on raw data.** That tests against N(0, 1), not against a normal with the data's own mean and SD. And plugging in the sample's mean and SD needs the Lilliefors correction.
- **Normality of what?** For the paired t-test, the *differences*; for ANOVA, the values within each group (or the residuals); not the pooled raw data.
- **Large samples make every normality test reject.** With thousands of values, trivial departures become "significant"; the Q-Q plot and the CLT matter more than the p-value.
- **Skewness/kurtosis conventions.** SciPy `kurtosis` returns *excess* kurtosis (normal = 0) and biased estimates; pandas `.kurt()` returns bias-corrected excess kurtosis. Raw kurtosis of a normal is 3.
- **One-tailed after peeking.** Choosing the tail after seeing the data doubles the real error rate.
- **The 95% CI does not have a 95% chance of containing μ "this time".** The 95% describes the method over repeated samples.

---

## 27. ❓ Exam / Viva Questions

1. **Distinguish a parameter from a statistic, with one example each.** A parameter describes a population (μ = mean height of all students); a statistic describes a sample ($`\bar{x}`$ = mean height of the 50 sampled students). The statistic estimates the parameter.
2. **Why is stratified sampling sometimes better than simple random sampling?** It guarantees each subgroup is represented in proportion, reducing sampling error when the subgroups differ.
3. **State the five steps of a hypothesis test.** State H₀/H₁; choose the test; fix α; compute the statistic and p-value; compare and conclude in words.
4. **Define the p-value.** The probability, assuming H₀ is true, of a test statistic at least as extreme as the one observed.
5. **What is a type I error? A type II error? Which one does α control?** False positive (reject a true H₀); false negative (miss a false H₀). α controls the type I error rate.
6. **How can you reduce both error rates at once?** Increase the sample size (or reduce measurement noise).
7. **What does a 95% confidence interval mean?** If the sampling were repeated many times, 95% of the intervals built this way would contain the true parameter.
8. **Name four normality tests and what each measures.** Shapiro–Wilk (Q-Q straightness, W), KS (largest CDF gap, D), D'Agostino–Pearson (skewness + kurtosis, K²), Anderson–Darling (weighted CDF distance, tails).
9. **Why is the plain KS test invalid when μ and σ come from the sample? What is the remedy?** The fitted curve hugs the data, so D is too small and p too large; the test loses power. Use Lilliefors (or Shapiro–Wilk / Anderson–Darling).
10. **What does a Q-Q plot that curves upward at the right end indicate?** Right skew (a long right tail).
11. **When would you use a Z-test rather than a t-test?** When σ is known (or n is large); and for proportions.
12. **What are degrees of freedom in a one-sample t-test and why n − 1?** One degree is used up estimating the mean; only n − 1 deviations are free.
13. **Pooled vs Welch t-test?** Pooled assumes equal variances and pools them; Welch keeps separate variances and adjusts df. Welch is the safer default.
14. **When is a paired t-test appropriate?** When each observation in one group is linked to one in the other (same subject before/after, matched pairs).
15. **Why use ANOVA instead of multiple t-tests?** To keep the overall type I error at α.
16. **Write the F statistic and explain it.** F = MSB/MSW = (SSB/(k−1))/(SSW/(N−k)); between-group variance relative to noise.
17. **ANOVA rejected H₀. What next?** A post-hoc test such as Tukey's HSD to find which pairs differ.
18. **List the assumptions of one-way ANOVA.** Independence, normality within groups, equal variances.
19. **What are the non-parametric alternatives to the t-tests and ANOVA?** Wilcoxon signed-rank (one-sample/paired), Mann–Whitney U (two independent), Kruskal–Wallis (several groups).
20. **Why can a very large sample make a normality test useless?** It detects trivially small departures that do not affect the validity of the t-test.

---

## 28. 📝 Practice Problems

**P1** 🟢 (MCQ) A p-value of 0.03 means:
(a) there is a 3% chance H₀ is true; (b) if H₀ were true, data at least this extreme would occur 3% of the time; (c) there is a 97% chance H₁ is true; (d) the effect is large.

<details><summary>Solution</summary>

**(b).** The p-value is computed assuming H₀ is true; it is not the probability of H₀ itself (a, c), and it says nothing about the size of the effect (d).

</details>

**P2** 🟢 (MCQ) Which statement describes a type II error?
(a) Rejecting a true H₀; (b) failing to reject a false H₀; (c) rejecting a false H₀; (d) choosing α too large.

<details><summary>Solution</summary>

**(b)**, a false negative. (a) is a type I error; (c) is a correct decision (its probability is the power).

</details>

**P3** 🟢 (short) For each, name the population, the sample, the parameter and the statistic: "A survey of 400 voters in a city finds 230 support a new metro line."

<details><summary>Solution</summary>

Population: all voters in the city. Sample: the 400 surveyed. Parameter: the proportion $`p`$ of *all* voters who support the line (unknown). Statistic: $`\hat{p} = 230/400 = 0.575`$.

</details>

**P4** 🟢 (numerical) Heights are N(165, 7) cm. What percentage of people are taller than 172 cm, and what height marks the top 5%?

<details><summary>Solution</summary>

1. $`z = (172 - 165)/7 = 1`$. $`P(Z > 1) = 1 - 0.8413 = 0.1587`$: **15.9%**. (Consistent with the 68% rule: 32% outside ±1σ, half of that above.)
2. Top 5%: $`z_{0.95} = 1.645`$, height $`= 165 + 1.645 \times 7 = 176.5`$ cm.

```python
from scipy import stats
print(round(stats.norm.sf(172, 165, 7), 4), round(stats.norm.ppf(0.95, 165, 7), 1))
# 0.1587 176.5
```

</details>

**P5** 🟢 (numerical) A one-sample Z-test gives z = 1.80. Find the p-value for (a) a two-sided test and (b) a right-tailed test. Decide at α = 0.05.

<details><summary>Solution</summary>

$`P(Z > 1.80) = 0.0359`$.

(a) Two-sided: $`p = 2 \times 0.0359 = 0.0719`$ > 0.05 → fail to reject.
(b) Right-tailed: $`p = 0.0359`$ < 0.05 → reject.

The same data can lead to different decisions, which is why the direction must be chosen before looking at the data.

```python
from scipy import stats
print(round(2 * stats.norm.sf(1.8), 4), round(stats.norm.sf(1.8), 4))
# 0.0719 0.0359
```

</details>

**P6** 🟡 (numerical) A cereal box should weigh 750 g; σ = 12 g is known from long experience. A sample of 64 boxes averages 746 g. Test H₀: μ = 750 against H₁: μ < 750 at α = 0.01.

<details><summary>Solution</summary>

1. SE $`= 12/\sqrt{64} = 1.5`$.
2. $`z = (746 - 750)/1.5 = -2.667`$.
3. Left-tailed p $`= \Phi(-2.667) = 0.0038`$.
4. 0.0038 < 0.01 (or −2.667 < −2.326): reject H₀. The boxes are under-weight on average.

```python
from scipy import stats
z = (746 - 750) / (12 / 64**0.5)
print(round(z, 3), round(stats.norm.cdf(z), 4), round(stats.norm.ppf(0.01), 3))
# -2.667 0.0038 -2.326
```

</details>

**P7** 🟡 (numerical) A one-sample t-test with n = 12 gives t = 2.10. Is it significant at α = 0.05 (two-sided)? What if the same t came from a Z-test?

<details><summary>Solution</summary>

df = 11, $`t_{0.975,\,11} = 2.201`$. Since 2.10 < 2.201, **not significant** (p = 0.0596). As a z statistic, 2.10 > 1.96 would be significant (p = 0.0357). The heavier tails of t with few df demand stronger evidence.

```python
from scipy import stats
print(round(stats.t.ppf(0.975, 11), 3), round(2 * stats.t.sf(2.10, 11), 4), round(2 * stats.norm.sf(2.10), 4))
# 2.201 0.0596 0.0357
```

</details>

**P8** 🟡 (numerical) Reaction times (ms) of 6 drivers: 250, 262, 245, 270, 258, 255. Test H₀: μ = 240 (two-sided, α = 0.05) and give the 95% CI.

<details><summary>Solution</summary>

1. Mean $`= 1540/6 = 256.667`$.
2. Deviations: −6.667, 5.333, −11.667, 13.333, 1.333, −1.667; squares 44.44, 28.44, 136.11, 177.78, 1.78, 2.78; sum 391.33.
3. $`s = \sqrt{391.33/5} = \sqrt{78.267} = 8.847`$. SE $`= 8.847/\sqrt{6} = 3.612`$.
4. $`t = (256.667 - 240)/3.612 = 4.615`$, df = 5. p = 0.0058 < 0.05: reject H₀.
5. $`t_{0.975,\,5} = 2.571`$. CI $`= 256.667 \pm 2.571 \times 3.612 = 256.667 \pm 9.284`$, that is (247.38, 265.95). It excludes 240 ✔.

```python
import numpy as np
from scipy import stats
rt = np.array([250, 262, 245, 270, 258, 255])
r = stats.ttest_1samp(rt, 240)
ci = r.confidence_interval()
print(round(rt.std(ddof=1), 3), round(r.statistic, 3), round(r.pvalue, 4), round(ci.low, 2), round(ci.high, 2))
# 8.847 4.615 0.0058 247.38 265.95
```

</details>

**P9** 🟡 (numerical) Two independent groups: X = 12, 15, 11, 14, 13 and Y = 16, 18, 15, 17, 19. Run the pooled t-test by hand.

<details><summary>Solution</summary>

1. Means: X = 65/5 = 13; Y = 85/5 = 17.
2. SS: X deviations −1, 2, −2, 1, 0 → 1 + 4 + 4 + 1 + 0 = 10. Y deviations −1, 1, −2, 0, 2 → 10.
3. $`s_p^2 = (10 + 10)/8 = 2.5`$, $`s_p = 1.5811`$.
4. SE $`= 1.5811 \sqrt{2/5} = 1.5811 \times 0.63246 = 1.0`$.
5. $`t = (13 - 17)/1.0 = -4.0`$, df = 8, $`t_{0.975,\,8} = 2.306`$. Reject H₀ (p = 0.0039).

```python
from scipy import stats
r = stats.ttest_ind([12, 15, 11, 14, 13], [16, 18, 15, 17, 19])
print(round(r.statistic, 3), round(r.pvalue, 4), round(stats.t.ppf(0.975, 8), 3))
# -4.0 0.0039 2.306
```

</details>

**P10** 🟡 (short) Group sizes 8 and 40; SDs 25 and 4. Which t-test, and why?

<details><summary>Solution</summary>

**Welch's** t-test. The variances differ by a factor of about 39 and the sizes are unequal; the pooled test would be dominated by the large, tight group and its p-value would be badly wrong (compare Worked example 20.2, where pooled gave 0.015 and Welch 0.161). Levene's test would confirm the unequal variances.

</details>

**P11** 🟡 (numerical) Blood pressure of 5 patients before and after a drug: before 140, 150, 135, 160, 145; after 132, 141, 133, 150, 139. Test whether the drug lowers blood pressure (α = 0.05).

<details><summary>Solution</summary>

1. Paired design. Differences (before − after): 8, 9, 2, 10, 6. $`\bar{d} = 35/5 = 7`$.
2. Deviations: 1, 2, −5, 3, −1; squares 1, 4, 25, 9, 1; sum 40. $`s_d = \sqrt{40/4} = \sqrt{10} = 3.162`$.
3. SE $`= 3.162/\sqrt{5} = 1.414`$. $`t = 7/1.414 = 4.950`$, df = 4.
4. One-sided p = 0.0039 < 0.05 (critical value 2.132): reject H₀. The drug lowers blood pressure.

```python
from scipy import stats
r = stats.ttest_rel([140, 150, 135, 160, 145], [132, 141, 133, 150, 139], alternative="greater")
print(round(r.statistic, 3), round(r.pvalue, 4), round(stats.t.ppf(0.95, 4), 3))
# 4.95 0.0039 2.132
```

</details>

**P12** 🟡 (numerical) Complete the ANOVA by hand. Group 1: 4, 5, 6. Group 2: 7, 8, 9. Group 3: 10, 11, 12.

<details><summary>Solution</summary>

1. Means 5, 8, 11; grand mean 8; k = 3, N = 9.
2. SSB $`= 3(5-8)^2 + 3(0)^2 + 3(11-8)^2 = 27 + 0 + 27 = 54`$.
3. SSW: each group has deviations −1, 0, 1 → 2 per group; SSW = 6.
4. MSB = 54/2 = 27; MSW = 6/6 = 1; F = 27.
5. $`F_{0.95}(2, 6) = 5.143`$; 27 > 5.143: reject H₀ (p = 0.001).

```python
from scipy import stats
r = stats.f_oneway([4, 5, 6], [7, 8, 9], [10, 11, 12])
print(round(r.statistic, 2), round(r.pvalue, 4), round(stats.f.ppf(0.95, 2, 6), 3))
# 27.0 0.001 5.143
```

</details>

**P13** 🟡 (numerical) An ANOVA table has SSB = 48, SSW = 96, k = 4 groups, N = 28. Find F and the decision at α = 0.05.

<details><summary>Solution</summary>

df between = 3, df within = 24. MSB = 48/3 = 16; MSW = 96/24 = 4; F = 4.0. $`F_{0.95}(3, 24) = 3.009`$, so reject H₀ (p = 0.019). η² = 48/144 = 0.333.

```python
from scipy import stats
print(round(stats.f.ppf(0.95, 3, 24), 3), round(stats.f.sf(4.0, 3, 24), 4))
# 3.009 0.0192
```

</details>

**P14** 🟡 (numerical) After a significant ANOVA with k = 4 groups of n = 6 each and MSW = 3.0, compute Tukey's HSD at α = 0.05. Group means: 10, 12.5, 14, 15. Which pairs differ?

<details><summary>Solution</summary>

1. df within = 24 − 4 = 20. $`q_{0.05,\,4,\,20} = 3.958`$.
2. HSD $`= 3.958 \times \sqrt{3/6} = 3.958 \times 0.7071 = 2.799`$.
3. Gaps: 12.5−10 = 2.5 (no), 14−10 = 4 (yes), 15−10 = 5 (yes), 14−12.5 = 1.5 (no), 15−12.5 = 2.5 (no), 15−14 = 1 (no).
4. Only group 1 differs from groups 3 and 4.

```python
from scipy import stats
q = stats.studentized_range.ppf(0.95, 4, 20)
print(round(q, 3), round(q * (3 / 6) ** 0.5, 3))
# 3.958 2.799
```

</details>

**P15** 🟢 (MCQ) A Q-Q plot shows points along the line in the middle, but the lowest points lie *above* the line and the highest points lie *below* it. The data most likely has:
(a) right skew; (b) heavy tails; (c) light tails; (d) two outliers.

<details><summary>Solution</summary>

**(c) light tails.** The smallest values are not as small, and the largest not as large, as a normal distribution would produce: the data stops early at both ends (an S-shape, as for a uniform distribution). Heavy tails give the opposite pattern.

</details>

**P16** 🟡 (numerical) Compute the skewness $`g_1`$ and excess kurtosis $`g_2`$ (SciPy's definitions) of 2, 4, 4, 4, 6.

<details><summary>Solution</summary>

1. Mean 4. Deviations −2, 0, 0, 0, 2.
2. $`m_2 = (4 + 0 + 0 + 0 + 4)/5 = 1.6`$; $`m_3 = (-8 + 8)/5 = 0`$; $`m_4 = (16 + 16)/5 = 6.4`$.
3. $`g_1 = 0`$ (symmetric). $`g_2 = 6.4/1.6^2 - 3 = 6.4/2.56 - 3 = 2.5 - 3 = -0.5`$.

```python
from scipy import stats
x = [2, 4, 4, 4, 6]
print(stats.skew(x), round(stats.kurtosis(x), 3))
# 0.0 -0.5
```

</details>

**P17** 🟡 (numerical) Run the KS test by hand: do 0.2, 0.9, 1.5 come from the standard normal N(0, 1)?

<details><summary>Solution</summary>

1. $`F_0`$: $`\Phi(0.2) = 0.5793`$, $`\Phi(0.9) = 0.8159`$, $`\Phi(1.5) = 0.9332`$.
2. $`i/n - F_0`$: 0.3333 − 0.5793 = −0.2460; 0.6667 − 0.8159 = −0.1493; 1 − 0.9332 = 0.0668. Max $`D^{+} = 0.0668`$.
3. $`F_0 - (i-1)/n`$: 0.5793 − 0 = 0.5793; 0.8159 − 0.3333 = 0.4826; 0.9332 − 0.6667 = 0.2665. Max $`D^{-} = 0.5793`$.
4. D = 0.579, p = 0.176: fail to reject; three points cannot show much.

```python
from scipy import stats
r = stats.kstest([0.2, 0.9, 1.5], stats.norm(loc=0, scale=1).cdf)
print(round(r.statistic, 4), round(r.pvalue, 3))
# 0.5793 0.176
```

</details>

**P18** 🟡 (short) Shapiro–Wilk gives p = 0.003 for a variable, but the plain KS test (with the sample mean and SD plugged in) gives p = 0.31. Which do you trust, and why?

<details><summary>Solution</summary>

Trust Shapiro–Wilk (and check the Q-Q plot). The plain KS p-value is inflated because μ and σ were estimated from the same data, and KS is weak in the tails. Re-running KS with the Lilliefors correction typically agrees with Shapiro–Wilk (as in Worked example 15.1: plain KS 0.195, Lilliefors 0.007, Shapiro 0.0024).

</details>

**P19** 🟡 (numerical) Two clinics: 45 of 150 patients at clinic 1 and 30 of 150 at clinic 2 were readmitted. Is there a difference (α = 0.05)?

<details><summary>Solution</summary>

1. $`\hat{p}_1 = 0.30`$, $`\hat{p}_2 = 0.20`$; pooled $`\hat{p} = 75/300 = 0.25`$.
2. SE $`= \sqrt{0.25 \times 0.75 \times (1/150 + 1/150)} = \sqrt{0.0025} = 0.05`$.
3. $`z = 0.10/0.05 = 2.0`$; two-sided p = 0.0455 < 0.05: reject H₀.

```python
from statsmodels.stats.proportion import proportions_ztest
z, p = proportions_ztest([45, 30], [150, 150])
print(round(z, 3), round(p, 4))
# 2.0 0.0455
```

</details>

**P20** 🟢 (short) For each study, name the test: (a) mean blood sugar of 15 patients against 100 mg/dL, σ unknown; (b) same 20 students' scores before and after coaching; (c) mean yield of 4 crop varieties; (d) is a sample of 80 response times normal?; (e) share of defective items in two factories, 500 items each.

<details><summary>Solution</summary>

(a) one-sample t-test (check normality, n small); (b) paired t-test; (c) one-way ANOVA, then Tukey; (d) Shapiro–Wilk plus a Q-Q plot; (e) two-proportion Z-test.

</details>

**P21** 🔴 (numerical) Using the §8 bottle setting (σ = 4, α = 0.05, two-sided), how many bottles are needed for 90% power to detect a 1 ml shift?

<details><summary>Solution</summary>

$`z_{0.975} = 1.960`$, $`z_{0.90} = 1.2816`$. $`n = (1.960 + 1.2816)^2 \times 16 / 1 = 10.508 \times 16 = 168.1`$, so **169 bottles**. Halving the shift to be detected (2 → 1 ml) roughly quadruples the sample size.

```python
from scipy import stats
n = (stats.norm.ppf(0.975) + stats.norm.ppf(0.90)) ** 2 * 16 / 1
print(round(n, 1))
# 168.1
```

</details>

**P22** 🟡 (coding) Write a function `normality_report(df)` that returns, for each numeric column, Shapiro–Wilk p, Lilliefors p and D'Agostino p, plus "normal"/"not normal" at α = 0.05 (not normal if any test rejects). Test it on a DataFrame with a normal and an exponential column.

<details><summary>Solution</summary>

```python
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors

def normality_report(df, alpha=0.05):
    rows = {}
    for col in df.select_dtypes("number"):
        x = df[col].dropna().to_numpy()
        ps = {"shapiro": stats.shapiro(x).pvalue,
              "lilliefors": lilliefors(x, dist="norm", pvalmethod="table")[1],
              "dagostino": stats.normaltest(x).pvalue}
        ps["verdict"] = "not normal" if min(ps.values()) < alpha else "normal"
        rows[col] = ps
    return pd.DataFrame(rows).T

rng = np.random.default_rng(7)
demo = pd.DataFrame({"norm": rng.normal(0, 1, 150), "expo": rng.exponential(1, 150)})
print(normality_report(demo))
#        shapiro lilliefors dagostino     verdict
# norm  0.860124   0.605675  0.925211      normal
# expo       0.0      0.001       0.0  not normal
```

The exponential column's Shapiro and D'Agostino p-values are below `1e-10`, so they print as 0.0 here; the Lilliefors table bottoms out at 0.001.

</details>

**P23** 🟡 (coding) Simulate the family-wise error rate: draw 4 groups of 12 from the same N(50, 5), run all 6 pairwise t-tests, and record whether any p < 0.05. Repeat 3000 times. Compare with one-way ANOVA.

<details><summary>Solution</summary>

```python
import numpy as np
from itertools import combinations
from scipy import stats

rng = np.random.default_rng(42)
any_sig = anova_sig = 0
for _ in range(3000):
    g = [rng.normal(50, 5, 12) for _ in range(4)]
    any_sig += min(stats.ttest_ind(g[i], g[j]).pvalue for i, j in combinations(range(4), 2)) < 0.05
    anova_sig += stats.f_oneway(*g).pvalue < 0.05
print(round(any_sig / 3000, 3), round(anova_sig / 3000, 3), round(1 - 0.95**6, 3))
# 0.204 0.05 0.265
```

Six t-tests give a false positive in about 20% of experiments (below the 26.5% of the independence formula because the tests share groups), while ANOVA stays near 5%.

</details>

**P24** 🔴 (short) A study of 2 million app users finds that a new font raises the mean session length from 10.00 to 10.02 minutes, p < 0.0001. Write a two-sentence interpretation for a product manager.

<details><summary>Solution</summary>

"The difference is real (very unlikely to be chance), but it is only 0.02 minutes, about one second, per session, which is practically negligible. The tiny p-value comes from the enormous sample, not from a large effect; decide on cost and design grounds, not on this result."

</details>

---

## 29. 🧾 Cheat Sheet

| Task | Command |
|---|---|
| sample rows | `df.sample(n=50, random_state=1)`; stratified: `df.groupby("g").sample(frac=0.1)` |
| summary | `df.describe()`, `df.mean()`, `df.median()`, `df.std()` (n−1) |
| skewness / excess kurtosis | `stats.skew(x)`, `stats.kurtosis(x)`; pandas `s.skew()`, `s.kurt()` (bias-corrected) |
| normal probabilities | `stats.norm.cdf(x, m, s)`, `.sf`, `.ppf(0.975)` |
| t / F / chi-square critical values | `stats.t.ppf(0.975, df)`, `stats.f.ppf(0.95, d1, d2)`, `stats.chi2.ppf(0.95, 2)` |
| histogram + normal curve | `plt.hist(x, density=True)`; `plt.plot(g, stats.norm.pdf(g, m, s))` |
| Q-Q plot | `stats.probplot(x, dist="norm", plot=ax)`; `sm.qqplot(x, line="s")` |
| Shapiro–Wilk | `stats.shapiro(x)` |
| KS (fully specified) | `stats.kstest(x, stats.norm(loc=m, scale=s).cdf)` |
| Lilliefors | `from statsmodels.stats.diagnostic import lilliefors`; `lilliefors(x, dist="norm")` |
| D'Agostino–Pearson | `stats.normaltest(x)` (parts: `stats.skewtest`, `stats.kurtosistest`) |
| Anderson–Darling | `stats.anderson(x, dist="norm", method="interpolate")` |
| one-sample Z | by hand; `from statsmodels.stats.weightstats import ztest`; `ztest(x, value=m0)` |
| two-sample Z | `ztest(x1, x2, value=0)` |
| proportions Z | `from statsmodels.stats.proportion import proportions_ztest`; `proportions_ztest(count, nobs, value)` |
| one-sample t | `stats.ttest_1samp(x, m0, alternative=...)`, `.confidence_interval()` |
| pooled / Welch t | `stats.ttest_ind(a, b)` / `stats.ttest_ind(a, b, equal_var=False)` |
| paired t | `stats.ttest_rel(before, after)` |
| equal variances | `stats.levene(a, b, ...)` |
| one-way ANOVA | `stats.f_oneway(a, b, c)`; table: `sm.stats.anova_lm(smf.ols("y ~ C(g)", df).fit())` |
| Tukey HSD | `stats.tukey_hsd(a, b, c)`; `pairwise_tukeyhsd(df.y, df.g)` |
| non-parametric | `stats.wilcoxon`, `stats.mannwhitneyu`, `stats.kruskal` |
| transform | `np.log(x)`, `np.sqrt(x)`, `stats.boxcox(x)` |

**Formulas**

| Quantity | Formula |
|---|---|
| z-score | $`z = (x - \mu)/\sigma`$ |
| standard error of the mean | $`\sigma/\sqrt{n}`$ (or $`s/\sqrt{n}`$) |
| skewness, excess kurtosis | $`g_1 = m_3/m_2^{3/2}`$, $`g_2 = m_4/m_2^2 - 3`$ |
| Shapiro–Wilk | $`W = (\sum a_i x_{(i)})^2 / \sum (x_i - \bar{x})^2`$ |
| KS | $`D = \max \lvert F_n(x) - F_0(x) \rvert`$ |
| D'Agostino–Pearson | $`K^2 = Z_s^2 + Z_k^2 \sim \chi^2_2`$ |
| one-sample Z | $`z = (\bar{x} - \mu_0)/(\sigma/\sqrt{n})`$ |
| two-sample Z | $`z = (\bar{x}_1 - \bar{x}_2)/\sqrt{\sigma_1^2/n_1 + \sigma_2^2/n_2}`$ |
| one proportion | $`z = (\hat{p} - p_0)/\sqrt{p_0(1-p_0)/n}`$ |
| two proportions | $`z = (\hat{p}_1 - \hat{p}_2)/\sqrt{\hat{p}(1-\hat{p})(1/n_1 + 1/n_2)}`$ |
| one-sample t | $`t = (\bar{x} - \mu_0)/(s/\sqrt{n})`$, df $`= n-1`$ |
| pooled t | $`t = (\bar{x}_1 - \bar{x}_2)/(s_p\sqrt{1/n_1 + 1/n_2})`$, df $`= n_1 + n_2 - 2`$ |
| Welch t | $`t = (\bar{x}_1 - \bar{x}_2)/\sqrt{s_1^2/n_1 + s_2^2/n_2}`$, Welch–Satterthwaite df |
| paired t | $`t = \bar{d}/(s_d/\sqrt{n})`$, df $`= n-1`$ |
| ANOVA | $`F = \frac{\text{SSB}/(k-1)}{\text{SSW}/(N-k)}`$ |
| Tukey HSD | $`q_{\alpha,k,N-k}\sqrt{\text{MSW}/n}`$ |
| CI for a mean | $`\bar{x} \pm t_{0.975,\,n-1}\, s/\sqrt{n}`$ |

**Critical values to remember:** z: 1.645 (one-sided 5%), 1.960 (two-sided 5%), 2.326 (one-sided 1%), 2.576 (two-sided 1%).

---

## 30. 📚 Go Deeper

- [SciPy: statistical functions (`scipy.stats`)](https://docs.scipy.org/doc/scipy/reference/stats.html): every test used here, with parameters.
- [SciPy `kstest` reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kstest.html): the current calling syntax.
- [statsmodels: `lilliefors`](https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.lilliefors.html) and [`pairwise_tukeyhsd`](https://www.statsmodels.org/stable/generated/statsmodels.stats.multicomp.pairwise_tukeyhsd.html).
- NIST/SEMATECH e-Handbook of Statistical Methods: [What are statistical tests?](https://www.itl.nist.gov/div898/handbook/prc/section1/prc13.htm), [the Anderson–Darling test](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35e.htm) and [the Kolmogorov–Smirnov test](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35g.htm).
- [OpenStax *Introductory Statistics 2e*](https://openstax.org/details/books/introductory-statistics-2e) (free textbook): chapters on hypothesis testing, two-sample tests and ANOVA.
- [Khan Academy: significance tests (hypothesis testing)](https://www.khanacademy.org/math/statistics-probability/significance-tests-one-sample)
- StatQuest videos: [p-values, clearly explained](https://www.youtube.com/watch?v=vemZtEM63GY), [Quantile-Quantile plots, clearly explained](https://www.youtube.com/watch?v=okjYjClSjOg).
- Wikipedia: [Shapiro–Wilk test](https://en.wikipedia.org/wiki/Shapiro%E2%80%93Wilk_test) (with the power comparison by Razali & Wah, 2011, showing Shapiro–Wilk the most powerful and KS the weakest) and [Lilliefors test](https://en.wikipedia.org/wiki/Lilliefors_test).

---

## Appendix: Errors in the Class Material

- **"Fail to reject (accepting) H₀" in the error table.** Failing to reject is not accepting: a non-significant result does not show H₀ is true, only that the data is consistent with it (§5).
- **Confidence interval: "we expect the true parameter to lie within the range in 95 out of 100 samples".** The parameter is fixed; it is the *interval* that changes from sample to sample. Correct: if 100 samples were taken and a 95% CI built from each, about 95 of the intervals would contain the true parameter (§9).
- **"p-value: probability of observing a result as extreme as the sample, under H₀"** (in the list of steps). It must be "as extreme **or more extreme**", as the definition given alongside it says; the probability of exactly the observed value is often zero.
- **Shapiro–Wilk example: "p-value > 0.05, fail to reject H₀ (data is approximately normal)", and the normality code that prints "Normal" when p > α.** A large p-value means only "no evidence against normality"; the label should read "no evidence against normality" or "fail to reject H₀" (§11.1).
- **Printed Shapiro–Wilk output for the normal, exponential and bimodal samples (seed 42, 20 values each).** The listed p-values (0.674, 0.0035, 0.013) are not what that code produces: running it (NumPy legacy seed 42, SciPy 1.18) gives 0.848, 0.0023 and **0.148**. With p = 0.148 the bimodal sample is **not** rejected at any of the listed levels (0.10, 0.05, 0.01, 0.001, 0.0001), so its "Not normal" verdicts at α = 0.05 and 0.10 should read "fail to reject". This is a useful lesson in itself: with n = 20 even a clearly two-humped sample can pass a normality test (low power), which is why the Q-Q plot must be read alongside the p-value.
- **Title "Shapiro Wilky Test".** The test is the **Shapiro–Wilk** test (Samuel Shapiro and Martin Wilk, 1965).
- **`stats.ztest(sample_age, value=30)`.** SciPy has no `ztest`; the call raises `AttributeError: module 'scipy.stats' has no attribute 'ztest'`. Use `from statsmodels.stats.weightstats import ztest` and `ztest(sample_age, value=30)` (on the Titanic ages: z = −0.553, p = 0.580).
- **Z-test described as needing "the population variance known", but the code supplies no variance.** `statsmodels`' `ztest` estimates σ from the sample (the large-sample Z-test). With a truly known σ, compute $`z = (\bar{x} - \mu_0)/(\sigma/\sqrt{n})`$ directly (§18.1).
- **Two-sample t-test of fare by sex with `stats.ttest_ind(male_fare, female_fare)`.** This is the pooled test (`equal_var=True` by default), but the SDs differ (43.1 for 577 men vs 58.0 for 314 women; Levene p = 0.00001). Welch's test, `equal_var=False`, is the correct call (t = −5.08, df = 505, p = 5.4 × 10⁻⁷, against the pooled t = −5.53). Fares are also extremely skewed (Shapiro W = 0.52), so a Mann–Whitney U test is a sensible cross-check.
- **One-way ANOVA of fare by passenger class with no assumption checks.** Class SDs are 78.4, 13.4 and 11.8 (Levene p ≈ 2 × 10⁻⁴⁶) and fares are highly skewed, so classic ANOVA's equal-variance and normality assumptions fail. The conclusion (fares differ) stands, but the valid analysis is Welch's ANOVA or Kruskal–Wallis (H = 438, p ≈ 10⁻⁹⁶), followed by a post-hoc test.
- **Fever-tablet example: "cures fever in 60 minutes → Population; new drug cures in 45 minutes (claim) → Sample".** The labels are mixed up. The 60 minutes is the known benchmark value (μ₀ in H₀), and the 45 minutes is a claim about a *different* population (all patients who would take the new drug). A sample of patients given the new drug provides $`\bar{x}`$, which is tested against 60 minutes with H₁: μ < 60.

---

**Navigation:** ← [07 · Overfitting, Polynomial Regression and Regularization](07-Overfitting-Polynomial-Regression-and-Regularization.md) · [README](README.md) · [09 · Time-Series Trend Analysis](09-Time-Series-Trend-Analysis.md) →
