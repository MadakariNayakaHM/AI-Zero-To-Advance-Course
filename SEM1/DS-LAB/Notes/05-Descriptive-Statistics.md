# 05 · Descriptive Statistics: Frequency, Averages, Spread, the Normal Curve and Correlation

> **Course:** Data Analytics Laboratory · Dept. of DS & AI · IIIT Dharwad
>
> **Topic:** Summarising data with numbers and pictures: frequency distributions (ungrouped, grouped, relative, cumulative), frequency graphs and curve shapes, averages (mean, median, mode, including grouped-data formulas), variability (range, variance, standard deviation, coefficient of variation, IQR), the normal curve (z-scores, the 68-95-99.7 rule), skewness and kurtosis, and correlation (Pearson, Spearman, the correlation matrix, correlation vs causation).
>
> **Figures / Code:** figures from [`code/figures_05.py`](code/figures_05.py); every number in this note comes from [`code/05_descriptive_statistics_deep_dive.ipynb`](code/05_descriptive_statistics_deep_dive.ipynb), Parts A–H (numpy 2.4.6, pandas 3.0.3, scipy 1.18.0, matplotlib 3.11.0). Pandas basics (`Series`, `DataFrame`, `groupby`) are in [Note 02](02-Pandas-DataFrames-and-Data-Cleaning.md); NumPy aggregation is in [Note 01](01-NumPy-Foundations.md).
>
> **Difficulty tags:** 🟢 core · 🟡 needs practice / exam-standard · 🔴 advanced / beyond the syllabus

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Frequency Distributions](#2-frequency-distributions-)
3. [Frequency Graphs](#3-frequency-graphs-)
4. [Shapes of Frequency Curves](#4-shapes-of-frequency-curves-)
5. [Averages: Mean, Median, Mode](#5-averages-mean-median-mode-)
6. [Variability: How Spread Out Is the Data?](#6-variability-how-spread-out-is-the-data-)
7. [The Normal Curve](#7-the-normal-curve-)
8. [Skewness and Kurtosis](#8-skewness-and-kurtosis-)
9. [Correlation](#9-correlation-)
10. [Four Lab Exercises, Fully Solved](#10-four-lab-exercises-fully-solved-)
11. [Common Confusions](#11-️-common-confusions)
12. [Exam / Viva Questions](#12--exam--viva-questions)
13. [Practice Problems](#13--practice-problems)
14. [Cheat Sheet](#14--cheat-sheet)
15. [Go Deeper](#15--go-deeper)
16. [Appendix: Errors in the Class Material](#appendix-errors-in-the-class-material)

---

## 1. Big Picture

A list of 1,000 exam marks tells you nothing at a glance. **Descriptive statistics** turns such a pile of numbers into a few facts a human can hold in their head:

| Question about the data | Tool | Section |
|---|---|---|
| Which values occur, and how often? | frequency distribution (table or graph) | §2, §3 |
| What does the overall shape look like? | frequency curve: bell, skewed, two peaks … | §4 |
| What is a typical value? | averages: mean, median, mode | §5 |
| How spread out are the values? | range, variance, standard deviation, CV, IQR | §6 |
| How unusual is one value? | z-score and the normal curve | §7 |
| Is the shape lopsided or heavy-tailed? | skewness, kurtosis | §8 |
| Do two columns move together? | correlation (Pearson, Spearman) | §9 |

> **Descriptive vs inferential.** Descriptive statistics only *describes the data you have*. Inferential statistics (Note 08: hypothesis tests) uses the data to make claims about a larger population. Descriptive work always comes first: you cannot test what you have not looked at.

```mermaid
flowchart LR
    A["Raw column<br/>of numbers"] --> B["Count values<br/>(frequency table)"]
    B --> C["Draw it<br/>(histogram, polygon, ogive)"]
    C --> D["Shape<br/>(symmetric? skewed? peaks?)"]
    A --> E["Centre<br/>(mean, median, mode)"]
    A --> F["Spread<br/>(range, SD, IQR, CV)"]
    E --> G["z-scores and<br/>the normal curve"]
    F --> G
    A --> H["Two columns:<br/>correlation"]
```

Two words used everywhere below:

* A **variable** is one column of data, for example "test score" or "city".
* An **observation** is one value in that column, for example "the test score of student 7".

---

## 2. Frequency Distributions 🟢

### 2.1 The idea

> **Analogy.** After an election, nobody reads the 10 lakh individual ballots. The result is announced as a table: candidate A got 4.1 lakh votes, B got 3.6 lakh, and so on. That table is a **frequency distribution** of the variable "vote".

**Definition.** The **frequency** $`f`$ of a value is the number of times that value occurs in the data. A **frequency distribution** lists every possible value (or range of values) next to its frequency. It can be shown as a **table** (this section) or as a **graph** (§3).

Notation used throughout this note:

* $`n`$ = total number of observations.
* $`x_i`$ = the $`i`$-th distinct value (or the midpoint of the $`i`$-th class).
* $`f_i`$ = frequency of that value or class.
* $`k`$ = number of distinct values or classes.

The frequencies always add up to the total:

```math
\sum_{i=1}^{k} f_i = f_1 + f_2 + \dots + f_k = n
```

This one line is the first check to run on any frequency table. If the column does not add up to $`n`$, a value was missed or counted twice.

There are four kinds of frequency distribution, each answering a slightly different question:

| Type | Question it answers | Section |
|---|---|---|
| Ungrouped | How often does each exact value occur? | §2.2 |
| Grouped | How many values fall in each range? | §2.3 |
| Relative | What fraction (or percent) falls in each value or range? | §2.4 |
| Cumulative | How many values are below (or above) each point? | §2.5 |

### 2.2 Ungrouped frequency distribution

**When to use it:** the data has only a few distinct values (shoe sizes, number of children, a 1–5 rating). Each distinct value gets its own row.

**Worked example 2.1.** The number of minutes 14 buses were late at a stop:

10, 20, 15, 25, 30, 10, 15, 10, 25, 20, 15, 10, 30, 25

*Step 1, list the distinct values in order:* 10, 15, 20, 25, 30.

*Step 2, tally (one stroke per occurrence):*

| Value (minutes) | Tally | Frequency $`f`$ |
|:-:|:-:|:-:|
| 10 | IIII | 4 |
| 15 | III | 3 |
| 20 | II | 2 |
| 25 | III | 3 |
| 30 | II | 2 |
| **Total** | | **14** |

*Step 3, check:* $`4 + 3 + 2 + 3 + 2 = 14 = n`$. ✓

```python
import pandas as pd

data = [10, 20, 15, 25, 30, 10, 15, 10, 25, 20, 15, 10, 30, 25]
s = pd.Series(data)
freq = s.value_counts().sort_index()      # count each value, then order by the value
print(freq)
print("total:", freq.sum())
# 10    4
# 15    3
# 20    2
# 25    3
# 30    2
# Name: count, dtype: int64
# total: 14
```

`value_counts()` counts each distinct value and sorts the result **by count, largest first**. `.sort_index()` re-sorts it by the value itself, which is the order a frequency table needs.

**Where it is used:** product ratings on a shopping site (how many 1★, 2★, … 5★), number of defects per item on a factory line, class sizes.

### 2.3 Grouped frequency distribution

**When to use it:** the data has many distinct values (heights, salaries, marks out of 100). One row per value would give a table as long as the data. Instead, the number line is cut into ranges called **classes** and the values in each range are counted.

> **Analogy.** A clothes shop does not stock a shirt for every chest measurement (91.3 cm, 91.4 cm …). It groups people into S, M, L and XL. Each size is a class.

**Vocabulary of a class** (example class "20–30"):

| Term | Meaning | For the class 20–30 |
|---|---|---|
| class interval | the range itself | 20–30 |
| lower limit / upper limit | the two ends | 20 and 30 |
| class width $`h`$ | upper limit − lower limit | $`30 - 20 = 10`$ |
| class mark (midpoint) $`x_i`$ | $`(\text{lower} + \text{upper})/2`$, the one number that stands for the whole class | $`(20+30)/2 = 25`$ |

**The boundary rule.** A value that lands exactly on a shared limit (a value of 30 when the classes are 20–30 and 30–40) must go into exactly one class. Two conventions exist:

* **Exclusive classes** 10–20, 20–30, …: the lower limit is included and the upper limit is not. In interval notation $`[20, 30)`$ means $`20 \le x < 30`$, so 30 goes into 30–40. This is the usual choice for continuous data such as heights.
* **Inclusive classes** 10–19, 20–29, …: both limits belong to the class, and consecutive classes do not share a number. This suits whole numbers such as marks.

To draw a histogram from inclusive classes, convert them to **class boundaries** by moving each limit half a unit outwards: 20–29 becomes 19.5–29.5. Then the bars touch with no gaps.

**How many classes?** Between 5 and 15 is the usual range. Too few classes hide the shape; too many leave most classes nearly empty. A common rule of thumb is **Sturges' rule** 🔴:

```math
k \approx 1 + \log_2 n
```

where $`k`$ is the number of classes and $`n`$ the number of observations. For $`n = 33`$: $`1 + \log_2 33 = 1 + 5.04 = 6.04`$, so about 6 classes. The class width is then roughly $`(\max - \min)/k`$, rounded up to a convenient number. (NumPy's `bins="sturges"` uses $`\lceil \log_2 n \rceil + 1`$, which gives 7 for $`n = 33`$.)

**Worked example 2.2.** Ages of 33 people at a community event:

23, 27, 21, 14, 43, 37, 38, 41, 55, 11, 35, 15, 21, 24, 57, 35, 29, 10, 39, 42, 27, 17, 45, 52, 31, 36, 39, 38, 43, 46, 32, 37, 25

*Step 1, find the extremes:* smallest 10, largest 57.

*Step 2, choose classes:* width 10, starting at 10, gives 10–20, 20–30, 30–40, 40–50, 50–60 (5 classes, exclusive: 20 goes into 20–30). Every value from 10 to 57 is covered.

*Step 3, sort the data* so counting is easy:

10, 11, 14, 15, 17 | 21, 21, 23, 24, 25, 27, 27, 29 | 31, 32, 35, 35, 36, 37, 37, 38, 38, 39, 39 | 41, 42, 43, 43, 45, 46 | 52, 55, 57

*Step 4, count each block:*

| Class (age) | Values | Frequency |
|:-:|---|:-:|
| 10–20 | 10, 11, 14, 15, 17 | 5 |
| 20–30 | 21, 21, 23, 24, 25, 27, 27, 29 | 8 |
| 30–40 | 31, 32, 35, 35, 36, 37, 37, 38, 38, 39, 39 | 11 |
| 40–50 | 41, 42, 43, 43, 45, 46 | 6 |
| 50–60 | 52, 55, 57 | 3 |
| **Total** | | **33** |

*Step 5, check:* $`5 + 8 + 11 + 6 + 3 = 33 = n`$. ✓

```python
import pandas as pd

ages = [23, 27, 21, 14, 43, 37, 38, 41, 55, 11, 35, 15, 21, 24, 57, 35, 29,
        10, 39, 42, 27, 17, 45, 52, 31, 36, 39, 38, 43, 46, 32, 37, 25]
s = pd.Series(ages)
classes = pd.cut(s, bins=[10, 20, 30, 40, 50, 60], right=False)   # [10, 20) means 10 <= x < 20
g = classes.value_counts().sort_index()
print(g)
print("n =", len(s), "| sum of frequencies =", g.sum())
# [10, 20)     5
# [20, 30)     8
# [30, 40)    11
# [40, 50)     6
# [50, 60)     3
# Name: count, dtype: int64
# n = 33 | sum of frequencies = 33
```

`pd.cut(values, bins=edges)` assigns each value to a class. The parameter `right` decides the boundary rule:

* `right=True` (the default) gives classes like `(10, 20]`, which include the upper limit.
* `right=False` gives `[10, 20)`, which includes the lower limit. That is the exclusive convention above.
* With `right=True`, add `include_lowest=True` so the very first edge value (here 10) is not dropped.

`labels=[...]` replaces the interval names with your own text such as `"10-19"`.

**What grouping costs.** After grouping, the exact values are gone. The table says "8 people are in their twenties", not which ages. Anything computed from a grouped table (mean, median, §5.5) is therefore an **estimate**.

**Where it is used:** income brackets in tax tables, age bands in census reports, marks converted to grades (A: 90–100, B: 80–89 …), and every histogram (§3).

### 2.4 Relative frequency distribution

> **Analogy.** "12 students failed" is alarming in a class of 20 and unremarkable in a batch of 1,200. Dividing by the total turns a count into a **share** that can be compared across groups of different sizes.

**Definition.** The **relative frequency** of a value or class is its frequency divided by the total:

```math
\text{relative frequency}_i = \frac{f_i}{n}, \qquad \text{percentage}_i = \frac{f_i}{n} \times 100\%
```

Here $`f_i`$ is the frequency of value or class $`i`$ and $`n`$ the total number of observations. Relative frequencies lie between 0 and 1 and add up to exactly 1 (percentages add up to 100 %).

**Worked example 2.3.** Scores of 46 students, grouped:

| Score range | Frequency $`f`$ | Relative frequency $`f/46`$ | Percent |
|:-:|:-:|:-:|:-:|
| 0–25 | 5 | $`5/46 = 0.1087`$ | 10.87 % |
| 26–45 | 8 | $`8/46 = 0.1739`$ | 17.39 % |
| 46–65 | 15 | $`15/46 = 0.3261`$ | 32.61 % |
| 66–85 | 10 | $`10/46 = 0.2174`$ | 21.74 % |
| 86–100 | 8 | $`8/46 = 0.1739`$ | 17.39 % |
| **Total** | **46** | **1.0000** | **100 %** |

*Check:* $`0.1087 + 0.1739 + 0.3261 + 0.2174 + 0.1739 = 1.0000`$. ✓ To two decimal places these are 0.11, 0.17, 0.33, 0.22, 0.17. Rounded values may add up to 0.99 or 1.01; that is rounding, not an error, but the rounding itself must be done correctly (0.1087 rounds to 0.11, not 0.10).

```python
import pandas as pd

f = pd.Series([5, 8, 15, 10, 8], index=["0-25", "26-45", "46-65", "66-85", "86-100"])
table = pd.DataFrame({"frequency": f,
                      "relative": (f / f.sum()).round(4),
                      "percent": (100 * f / f.sum()).round(2)})
print(table)
#         frequency  relative  percent
# 0-25            5    0.1087    10.87
# 26-45           8    0.1739    17.39
# 46-65          15    0.3261    32.61
# 66-85          10    0.2174    21.74
# 86-100          8    0.1739    17.39

# from raw data, one call does it:
v = pd.Series([2, 3, 1, 4, 2, 2, 3, 1, 4, 4, 4, 2, 2, 2])
print(v.value_counts(normalize=True).sort_index().round(4).tolist())
# [0.1429, 0.4286, 0.1429, 0.2857]
```

**Where it is used:** comparing two sections of different sizes, market share, the probability estimates behind every "x % of users …" statement, and the `density=True` histogram (§3.6).

### 2.5 Cumulative frequency distribution: less-than and more-than

> **Analogy.** A marathon leaderboard says "by the 3-hour mark, 120 runners had finished; by 4 hours, 410 had finished". Each number is a running total: everyone who finished up to that time. That is a **cumulative frequency**.

**Definitions.** Take the classes in increasing order.

* The **less-than cumulative frequency** of a class is the number of observations **below its upper boundary**: the frequency of this class *plus* all the classes before it. It is a running total from the top of the table down.
* The **more-than cumulative frequency** of a class is the number of observations **at or above its lower boundary**: the frequency of this class *plus* all the classes after it. It is a running total from the bottom of the table up.

In symbols, for class $`j`$ out of $`k`$ classes:

```math
\text{CF}_{\text{less}}(j) = \sum_{i=1}^{j} f_i, \qquad \text{CF}_{\text{more}}(j) = \sum_{i=j}^{k} f_i
```

Two checks that are always true:

* The last less-than value and the first more-than value both equal $`n`$.
* For every class, $`\text{CF}_{\text{less}}(j-1) + \text{CF}_{\text{more}}(j) = n`$: everything is either below the class or in it or above it.

The **cumulative relative frequency** is the cumulative frequency divided by $`n`$: the fraction of the data below (or above) a point.

**Worked example 2.4.** Runs scored by a batter in 25 T-20 innings:

88, 93, 89, 33, 88, 13, 23, 76, 3, 78, 33, 87, 31, 61, 35, 58, 62, 53, 95, 20, 94, 46, 1, 99, 97

*Step 1, group* into inclusive classes 0–20, 21–40, 41–60, 61–80, 81–100 (so the 20 goes into 0–20):

* 0–20: 13, 3, 20, 1 → 4
* 21–40: 33, 23, 33, 31, 35 → 5
* 41–60: 58, 53, 46 → 3
* 61–80: 76, 78, 61, 62 → 4
* 81–100: 88, 93, 89, 88, 87, 95, 94, 99, 97 → 9

*Step 2, accumulate:*

| Runs | $`f`$ | Rel. freq. | Less-than CF (runs ≤ upper limit) | More-than CF (runs ≥ lower limit) |
|:-:|:-:|:-:|:-:|:-:|
| 0–20 | 4 | 0.16 | 4 | 4+5+3+4+9 = **25** |
| 21–40 | 5 | 0.20 | 4+5 = **9** | 5+3+4+9 = **21** |
| 41–60 | 3 | 0.12 | 9+3 = **12** | 3+4+9 = **16** |
| 61–80 | 4 | 0.16 | 12+4 = **16** | 4+9 = **13** |
| 81–100 | 9 | 0.36 | 16+9 = **25** | **9** |

*Step 3, check:* the less-than column ends at 25 and the more-than column starts at 25. ✓ For the 41–60 row: less-than CF of the row above (9) + more-than CF of this row (16) = 25. ✓

*Reading it:* "12 of 25 innings scored 60 or fewer runs" (less-than), "13 innings scored 61 or more" (more-than of the 61–80 row). As cumulative relative frequencies the less-than column is 0.16, 0.36, 0.48, 0.64, 1.00, so 48 % of innings ended at 60 runs or fewer.

```python
import pandas as pd

runs = [88, 93, 89, 33, 88, 13, 23, 76, 3, 78, 33, 87, 31, 61, 35,
        58, 62, 53, 95, 20, 94, 46, 1, 99, 97]
r = pd.Series(runs)
cls = pd.cut(r, bins=[0, 20, 40, 60, 80, 100], right=True, include_lowest=True,
             labels=["0-20", "21-40", "41-60", "61-80", "81-100"])
f = cls.value_counts().sort_index()
out = pd.DataFrame({"f": f,
                    "rel": f / f.sum(),
                    "less_than_cf": f.cumsum(),                   # this class and all below
                    "more_than_cf": f[::-1].cumsum()[::-1]})       # this class and all above
print(out)
#         f   rel  less_than_cf  more_than_cf
# 0-20    4  0.16             4            25
# 21-40   5  0.20             9            21
# 41-60   3  0.12            12            16
# 61-80   4  0.16            16            13
# 81-100  9  0.36            25             9
```

`cumsum()` is the running total. For the more-than column the series is reversed with `[::-1]`, accumulated, and reversed back.

**Where it is used:** percentile ranks ("you scored better than 92 % of candidates" is a cumulative relative frequency), cut-off marks for admission lists, service-level reports ("95 % of orders delivered within 2 days"), and the ogive graph (§3.5), which reads off the median directly.

---

## 3. Frequency Graphs 🟢

A frequency table is exact but hard to take in. A graph shows the shape in one glance. Five graphs are standard.

![Histogram, bar graph, frequency polygon and pie chart](images/05_frequency_graphs.png)

*The histogram, frequency polygon and pie chart show test scores of 60 students (frequencies 6, 12, 22, 15, 5 for 0–20 … 80–100). The bar graph shows a different, categorical variable: how students travel to college.*

### 3.1 Histogram

**What it is.** One bar per class. The bar stands on the class interval on the x-axis, and its height is the frequency. **The bars touch**, because the x-axis is a continuous number line: one class ends exactly where the next begins.

**When to use it:** a single numeric variable (marks, heights, waiting times), to see its shape, centre and spread.

### 3.2 Bar graph

**What it is.** One bar per **category**, with gaps between bars. The categories (Bus, Bike, Walk …) are separate things, not pieces of a number line, so their order could be changed without losing meaning.

**When to use it:** categorical data, or discrete data with few values (number of children: 0, 1, 2, 3).

| | Histogram | Bar graph |
|---|---|---|
| x-axis | a continuous number scale | separate categories |
| gaps between bars | no | yes |
| can the bars be reordered? | no, the order is the number line | yes |
| width of a bar | means something (the class width) | means nothing |

### 3.3 Frequency polygon

**What it is.** Put one point above each **class mark** (midpoint) at height equal to the class frequency, then join the points with straight lines. To close the shape, add a point with frequency 0 at the midpoint of an imaginary empty class at each end (here −10 and 110).

For the test-score data the points are (10, 6), (30, 12), (50, 22), (70, 15), (90, 5).

**When to use it:** comparing two or more distributions on one chart. Two overlapping histograms hide each other's bars; two polygons are just two lines.

### 3.4 Pie chart

**What it is.** A circle cut into slices, one per class or category. Each slice's angle is proportional to its relative frequency:

```math
\text{angle}_i = \frac{f_i}{n} \times 360^\circ
```

For the 40–60 class: $`22/60 \times 360^\circ = 132^\circ`$, which is 36.7 % of the circle.

**When to use it:** showing parts of a whole when there are only a few (about 2–6) slices. With many slices, or slices of similar size, a bar graph is easier to read, because people judge lengths far better than angles.

### 3.5 Ogive (cumulative frequency curve)

**What it is.** The graph of a cumulative frequency distribution (§2.5).

* **Less-than ogive:** plot each less-than CF against the class's **upper boundary**, start at 0 on the lowest lower boundary, and join the points. It rises from 0 to $`n`$.
* **More-than ogive:** plot each more-than CF against the class's **lower boundary**, end at 0 on the highest upper boundary. It falls from $`n`$ to 0.

The two ogives cross at height $`n/2`$, and the x-value of the crossing point is the **median** (§5.2).

![Less-than and more-than ogives](images/05_ogives.png)

*Temperatures of 25 summer days in Bengaluru (solved in §10, Exercise 4). The curves cross at 12.5 days, over 26.39 °C, the grouped median.*

### 3.6 Counts or density on the y-axis?

A histogram's y-axis can show two different things, and the label must say which:

* **Frequency (count):** bar heights add up to $`n`$.
* **Density:** bar height = relative frequency ÷ class width, so that the **areas** of the bars add up to 1. Only on this scale can a smooth probability curve (such as the normal curve, §7) be drawn over the bars, because the curve's area is also 1.

Example: 1,000 values, a class of width 0.4 containing 100 values. Count height = 100. Density height = $`(100/1000)/0.4 = 0.25`$.

![Counts vs density histogram](images/05_hist_counts_vs_density.png)

*The same 1,000 values twice. Left: counts. Right: `density=True`, which matches the scale of the red normal curve.*

### 3.7 All five graphs in Python

```python
import numpy as np
import matplotlib.pyplot as plt

edges = [0, 20, 40, 60, 80, 100]
freq = [6, 12, 22, 15, 5]
mids = [10, 30, 50, 70, 90]

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
# histogram from a frequency table: bars start at each left edge and are 20 wide
ax[0, 0].bar(edges[:-1], freq, width=20, align="edge", edgecolor="white")
ax[0, 0].set(title="histogram", xlabel="score", ylabel="frequency")
# bar graph of a categorical variable
ax[0, 1].bar(["Bus", "Bike", "Walk", "Car", "Metro"], [18, 14, 9, 6, 13], width=0.6)
ax[0, 1].set(title="bar graph", ylabel="frequency")
# frequency polygon: midpoints, closed with zero-frequency points at both ends
ax[1, 0].plot([-10] + mids + [110], [0] + freq + [0], "-o")
ax[1, 0].set(title="frequency polygon", xlabel="score")
# pie chart with percentages
ax[1, 1].pie(freq, labels=["0-20", "20-40", "40-60", "60-80", "80-100"], autopct="%.1f%%")
ax[1, 1].set_title("pie chart")
plt.tight_layout()
plt.show()

# from RAW data, plt.hist does the counting itself:
rng = np.random.default_rng(0)
marks = rng.normal(55, 15, 200)
plt.hist(marks, bins=[0, 20, 40, 60, 80, 100], edgecolor="white")   # or bins=10, or density=True
plt.show()

# less-than ogive from raw data
temps = [22, 23, 21, 27, 20, 25, 20, 24, 23, 27, 37, 25, 34, 32, 26,
         29, 29, 38, 34, 29, 23, 31, 20, 29, 22]
counts, e = np.histogram(temps, bins=[20, 25, 30, 35, 40])
plt.plot(e, np.r_[0, counts.cumsum()], "-o")
plt.show()
```

`plt.hist` takes raw values; `plt.bar` takes values you have already counted. For more on Matplotlib, Seaborn and Plotly, see Note 04.

**Where it is used:** the histogram is the first plot drawn for every numeric column in exploratory data analysis; ogives appear in exam-result reports; pie charts in business dashboards (budget shares).

---

## 4. Shapes of Frequency Curves 🟢

### 4.1 From histogram to curve

Collect more and more data and make the classes narrower and narrower. The jagged tops of the histogram bars smooth out into a curve: the **frequency curve**. Its shape is one of the most informative facts about a variable, because it decides which average (§5) and which spread measure (§6) are sensible.

![Nine common frequency-curve shapes](images/05_curve_shapes.png)

### 4.2 The shapes to recognise

| Shape | What it looks like | Typical example | Why it happens |
|---|---|---|---|
| **Normal** (bell) | symmetric, single peak in the middle, thin tails on both sides | heights of adults of one sex, measurement errors | many small independent effects add up (§7) |
| **Right-skewed** (positive skew) | peak on the left, long tail stretching right | incomes, house prices, time to finish a task | a hard floor (0) on the left, no ceiling on the right |
| **Left-skewed** (negative skew) | peak on the right, long tail stretching left | marks in an easy exam, age at retirement | a ceiling on the right (100 marks), a few low values |
| **Bimodal** | two separate peaks | heights of a mixed group of men and women; restaurant visits at lunch and dinner time | two different groups mixed in one column |
| **Multimodal** | three or more peaks | delivery times from three different warehouses | several groups mixed together |
| **Uniform** (rectangular) | flat: every range equally common | last digit of phone numbers, a fair die | every outcome equally likely |
| **Exponential** (J-shaped) | highest at the far left, then a steady fall | time between customer arrivals, time until a bulb fails | "waiting for a random event" |
| **Log-normal** | right-skewed; the **logarithm** of the values is normal | incomes, city sizes, stock prices | many small effects that **multiply** rather than add |
| **Power law** (Pareto) | a huge spike at small values and an extremely long right tail | followers per social-media account, word frequencies, wealth | "the rich get richer" growth |

**Skew direction is named after the tail, not the peak.** "Right-skewed" means the long tail points right. The peak of a right-skewed curve is on the *left*.

**A bimodal curve is a warning sign.** It usually means two populations were mixed. Averaging them gives a value that describes neither: the mean height of a mixed group of men and women is a height that is rare in both groups. Split the data by the group variable before summarising.

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(0)
right = rng.gamma(2.0, 10.0, 20000)                       # right-skewed
bimodal = np.r_[rng.normal(40, 7, 10000), rng.normal(80, 7, 10000)]
print("skewness of the right-skewed sample:", round(stats.skew(right), 2))   # 1.41: positive, see §8
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].hist(right, bins=50); ax[0].set_title("right-skewed")
ax[1].hist(bimodal, bins=50); ax[1].set_title("bimodal")
plt.show()
```

**Where it is used:** the shape decides the next step. A right-skewed column is often log-transformed before modelling (Note 03); a bimodal column is split by its hidden group; a roughly normal column can be summarised by mean and standard deviation and tested with the methods of Note 08.

---

## 5. Averages: Mean, Median, Mode 🟢

An **average** (a **measure of central tendency**) is one number that stands for the whole dataset: the "typical" value. There are three main ones, and they answer three different questions.

> **Analogy.** Seven friends compare monthly pocket money. *Mean*: pool all the money and share it equally; what does each get? *Median*: line them up from poorest to richest; what does the person in the middle get? *Mode*: which amount do the most friends get?

### 5.1 The mean (arithmetic average)

**Definition.** Add all the values and divide by how many there are:

```math
\bar{x} = \frac{x_1 + x_2 + \dots + x_n}{n} = \frac{1}{n}\sum_{i=1}^{n} x_i
```

* $`\bar{x}`$ ("x-bar") is the mean of a **sample** (the data you have).
* $`\mu`$ ("mu") is used for the mean of a whole **population**. The arithmetic is the same.
* $`x_i`$ is the $`i`$-th value and $`n`$ the number of values.

**Worked example 5.1.** Daily study hours of 8 students: 4, 8, 6, 5, 3, 7, 9, 6.

```math
\bar{x} = \frac{4+8+6+5+3+7+9+6}{8} = \frac{48}{8} = 6 \text{ hours}
```

**The balance-point property.** The deviations from the mean, $`x_i - \bar{x}`$, always add up to zero. Here they are $`-2, 2, 0, -1, -3, 1, 3, 0`$, and $`-2+2+0-1-3+1+3+0 = 0`$. ✓ If the values were weights on a see-saw, the mean is where the see-saw balances.

**Weakness: outliers drag the mean.** An **outlier** is a value far away from the rest. Monthly salaries (₹ thousand) of 7 employees of a start-up, one of whom is the founder: 25, 28, 30, 30, 32, 35, 250.

```math
\bar{x} = \frac{25+28+30+30+32+35+250}{7} = \frac{430}{7} = 61.43
```

Six of the seven people earn 35 or less, yet the "average salary" is 61.43. One value moved the mean far away from everybody.

### 5.2 The median (middle value)

**Definition.** Sort the values. The median is the value in the middle position:

* If $`n`$ is **odd**, the median is the value at position $`(n+1)/2`$.
* If $`n`$ is **even**, there are two middle values (positions $`n/2`$ and $`n/2 + 1`$); the median is their mean.

Half the data lies at or below the median and half at or above it.

**Worked example 5.2.**

* Salaries sorted: 25, 28, 30, **30**, 32, 35, 250. $`n = 7`$ (odd), position $`(7+1)/2 = 4`$, so median = **30**. The founder's 250 does not matter: replace it with 36 or with 2,500 and the median is still 30. The median is **robust** to outliers.
* Study hours sorted: 3, 4, 5, **6, 6**, 7, 8, 9. $`n = 8`$ (even), positions 4 and 5, so median = $`(6+6)/2 = 6`$.

### 5.3 The mode (most frequent value)

**Definition.** The value with the highest frequency.

* A dataset can have **one mode** (unimodal), **two** (bimodal), several (multimodal), or **no useful mode** (every value appears once).
* The mode is the **only** average that works for categorical data: the modal travel mode in §3 is "Bus". There is no mean of "Bus, Bike, Walk".

**Worked example 5.3.**

* Salaries: 30 appears twice, every other value once, so mode = **30**.
* Study hours: 6 appears twice, so mode = **6**.
* The 10 values 10, 15, 12, 10, 20, 15, 18, 10, 12, 15: the counts are 10 → 3, 12 → 2, 15 → 3, 18 → 1, 20 → 1. Both 10 and 15 appear 3 times, so the data is **bimodal** with modes 10 and 15.

```python
import pandas as pd

hours = pd.Series([4, 8, 6, 5, 3, 7, 9, 6])
print("mean", hours.mean(), "| median", hours.median(), "| mode", hours.mode().tolist())
# mean 6.0 | median 6.0 | mode [6]

sal = pd.Series([25, 28, 30, 30, 32, 35, 250])
print("mean", round(sal.mean(), 2), "| median", sal.median(), "| mode", sal.mode().tolist())
# mean 61.43 | median 30.0 | mode [30]

s = pd.Series([10, 15, 12, 10, 20, 15, 18, 10, 12, 15])
print("mean", s.mean(), "| median", s.median())
print("all modes:", s.mode().tolist(), "| .mode().iloc[0] keeps only:", s.mode().iloc[0])
# mean 13.7 | median 13.5
# all modes: [10, 15] | .mode().iloc[0] keeps only: 10
```

`Series.mode()` returns a **Series**, because there may be several modes. `.mode().iloc[0]` picks only the first (smallest) one and silently drops the rest. Print the whole `.mode()` first and decide afterwards. (NumPy has no `mode`; `scipy.stats.mode` returns the smallest mode only.)

### 5.4 Averages from an ungrouped frequency table

When data arrives as a table (value $`x_i`$ with frequency $`f_i`$), each value counts $`f_i`$ times:

```math
\bar{x} = \frac{\sum_i f_i x_i}{\sum_i f_i} = \frac{\sum_i f_i x_i}{n}
```

This is a **weighted mean** with the frequencies as weights.

**Worked example 5.4.** Number of siblings of 14 children:

| $`x_i`$ (siblings) | $`f_i`$ | $`f_i x_i`$ | Cumulative $`f`$ |
|:-:|:-:|:-:|:-:|
| 1 | 2 | 2 | 2 |
| 2 | 6 | 12 | 8 |
| 3 | 2 | 6 | 10 |
| 4 | 4 | 16 | 14 |
| **Total** | **14** | **36** | |

* Mean: $`36 / 14 = 2.571`$.
* Median: $`n = 14`$ is even, so take positions 7 and 8. The cumulative column shows positions 3 to 8 all hold the value 2, so median = $`(2 + 2)/2 = 2`$.
* Mode: highest frequency is 6, for the value **2**.

```python
import numpy as np
x = [1, 2, 3, 4]
f = [2, 6, 2, 4]
print(np.average(x, weights=f))    # 2.5714285714285716
```

### 5.5 Averages from a grouped frequency table 🟡

With grouped data the individual values are unknown, so each average is **estimated** with one assumption.

**Worked example data:** test scores of 60 students.

| Class | $`f_i`$ | Class mark $`x_i`$ | $`f_i x_i`$ | Cumulative $`f`$ |
|:-:|:-:|:-:|:-:|:-:|
| 0–20 | 6 | 10 | 60 | 6 |
| 20–40 | 12 | 30 | 360 | 18 |
| 40–60 | 22 | 50 | 1100 | 40 |
| 60–80 | 15 | 70 | 1050 | 55 |
| 80–100 | 5 | 90 | 450 | 60 |
| **Total** | **60** | | **3020** | |

**Grouped mean.** Assume every value in a class sits at the class mark:

```math
\bar{x} \approx \frac{\sum f_i x_i}{n} = \frac{3020}{60} = 50.33
```

**Grouped median.** Assume the values inside a class are spread evenly across it.

1. Find the position of the middle: $`n/2 = 60/2 = 30`$.
2. Find the **median class**: the first class whose cumulative frequency reaches 30. The CF column reads 6, 18, 40, so it is **40–60**.
3. Before this class, 18 students are counted. The median is the 30th, so it is $`30 - 18 = 12`$ students into the class.
4. The class holds 22 students spread evenly over a width of 20 marks, so 12 students take up $`12/22`$ of the width.

```math
\text{Median} = L + \frac{\frac{n}{2} - \text{CF}}{f} \times h = 40 + \frac{30 - 18}{22} \times 20 = 40 + 10.91 = 50.91
```

| Symbol | Meaning | Value here |
|:-:|---|:-:|
| $`L`$ | lower boundary of the median class | 40 |
| $`n`$ | total frequency | 60 |
| $`\text{CF}`$ | cumulative frequency of the class **before** the median class | 18 |
| $`f`$ | frequency of the median class | 22 |
| $`h`$ | width of the median class | 20 |

**Grouped mode.** The **modal class** is the class with the highest frequency: 40–60 ($`f_1 = 22`$). The mode lies inside it, pulled towards the taller of its two neighbours:

```math
\text{Mode} = L + \frac{f_1 - f_0}{2f_1 - f_0 - f_2} \times h = 40 + \frac{22 - 12}{44 - 12 - 15} \times 20 = 40 + \frac{10}{17} \times 20 = 40 + 11.76 = 51.76
```

| Symbol | Meaning | Value here |
|:-:|---|:-:|
| $`L`$ | lower boundary of the modal class | 40 |
| $`f_1`$ | frequency of the modal class | 22 |
| $`f_0`$ | frequency of the class **before** it | 12 |
| $`f_2`$ | frequency of the class **after** it | 15 |
| $`h`$ | class width | 20 |

*Sanity check:* the class after (15) is taller than the class before (12), so the mode should sit right of the centre of 40–60 (50). It does: 51.76. ✓ All three averages are close (50.33, 50.91, 51.76), as expected for a nearly symmetric table.

```python
import numpy as np

def grouped_stats(edges, f):
    """Mean, median, mode, variance and SD estimated from a grouped frequency table."""
    edges, f = np.asarray(edges, float), np.asarray(f, float)
    n, h = f.sum(), np.diff(edges)                 # total, class widths
    mids = (edges[:-1] + edges[1:]) / 2            # class marks
    mean = (f * mids).sum() / n
    cf = f.cumsum()
    k = np.searchsorted(cf, n / 2)                 # median class: first cf >= n/2
    cf_before = cf[k - 1] if k > 0 else 0
    median = edges[k] + (n / 2 - cf_before) / f[k] * h[k]
    m = int(np.argmax(f))                          # modal class
    f0 = f[m - 1] if m > 0 else 0
    f2 = f[m + 1] if m < len(f) - 1 else 0
    mode = edges[m] + (f[m] - f0) / (2 * f[m] - f0 - f2) * h[m]
    var = (f * mids**2).sum() / n - mean**2        # population variance, see §6.4
    return dict(n=n, mean=mean, median=median, mode=mode, var=var, sd=np.sqrt(var))

res = grouped_stats([0, 20, 40, 60, 80, 100], [6, 12, 22, 15, 5])
print({k: round(float(v), 4) for k, v in res.items()})
# {'n': 60.0, 'mean': 50.3333, 'median': 50.9091, 'mode': 51.7647, 'var': 473.2222, 'sd': 21.7537}
```

### 5.6 Which average to use?

![Mean, median and mode for symmetric and skewed curves](images/05_mean_median_mode_skew.png)

* **Symmetric** data: mean = median = mode. Use the mean (it uses every value).
* **Right-skewed** data: the long right tail pulls the mean up, so **mode < median < mean**. Use the median.
* **Left-skewed** data: the mean is pulled down, so **mean < median < mode**.

| Situation | Best average | Why |
|---|---|---|
| roughly symmetric numbers, no outliers | mean | uses all the information |
| skewed numbers or outliers (income, house prices) | median | not dragged by the tail |
| categorical data (colour, city, brand) | mode | the only one defined |
| "most popular size to stock" | mode | the question is about frequency |
| total matters ("average spend × customers = revenue") | mean | only the mean multiplies back to the total |

**Empirical relation** 🔴: for moderately skewed, single-peaked data, $`\text{Mode} \approx 3\,\text{Median} - 2\,\text{Mean}`$. It is a rough rule (Karl Pearson's), not an identity.

**Where it is used:** news reports of income use the **median** household income because a few billionaires would distort the mean; cricket batting averages are **means**; shoe manufacturers stock most of the **modal** size; missing values are filled with the mean, median or mode of the column (Note 02).

---

## 6. Variability: How Spread Out Is the Data? 🟡

### 6.1 Why the average is not enough

> **Analogy.** A river has an average depth of 1 metre. Would you walk across it? Not if parts are 3 metres deep. The average says nothing about how far values stray from it.

![Two classes with mean 50 but very different spread](images/05_same_mean_different_spread.png)

Class A scored 48, 49, 50, 50, 51, 52. Class B scored 20, 35, 50, 50, 65, 80. Both means are 50, but Class A is uniform and Class B ranges from failing to excellent. A **measure of variability** (also called **dispersion** or **spread**) puts a number on this difference.

### 6.2 Range

**Definition.** $`\text{Range} = \text{maximum} - \text{minimum}`$.

* Study hours 4, 8, 6, 5, 3, 7, 9, 6: range $`= 9 - 3 = 6`$ hours.
* Class A: $`52 - 48 = 4`$. Class B: $`80 - 20 = 60`$.

The range is easy but uses only two values, so a single outlier changes it completely (salaries: $`250 - 25 = 225`$).

### 6.3 Variance and standard deviation

**The idea.** Measure how far each value is from the mean (its **deviation** $`x_i - \bar{x}`$) and average those distances. Plain deviations always add up to 0 (§5.1), so they are **squared** first: squares are never negative, and big deviations count more.

**Definitions.**

```math
\sigma^2 = \frac{1}{N}\sum_{i=1}^{N} (x_i - \mu)^2 \quad \text{(population variance)}
```

```math
s^2 = \frac{1}{n-1}\sum_{i=1}^{n} (x_i - \bar{x})^2 \quad \text{(sample variance)}
```

* $`\sigma^2`$ ("sigma squared") is the variance of a whole population of $`N`$ values with mean $`\mu`$.
* $`s^2`$ is the variance computed from a sample of $`n`$ values with mean $`\bar{x}`$.
* The **standard deviation** (SD) is the square root of the variance: $`\sigma = \sqrt{\sigma^2}`$, $`s = \sqrt{s^2}`$.

**Why the square root?** Variance is in **squared units** (hours², ₹²), which have no everyday meaning. The SD is back in the original units: "a typical student studies 6 hours, give or take 2".

**Worked example 6.1.** Study hours 4, 8, 6, 5, 3, 7, 9, 6 (mean 6).

| $`x_i`$ | $`x_i - \bar{x}`$ | $`(x_i - \bar{x})^2`$ |
|:-:|:-:|:-:|
| 4 | −2 | 4 |
| 8 | 2 | 4 |
| 6 | 0 | 0 |
| 5 | −1 | 1 |
| 3 | −3 | 9 |
| 7 | 1 | 1 |
| 9 | 3 | 9 |
| 6 | 0 | 0 |
| **Sum** | **0** ✓ | **28** |

* Population variance: $`\sigma^2 = 28/8 = 3.5`$, so $`\sigma = \sqrt{3.5} = 1.871`$ hours.
* Sample variance: $`s^2 = 28/(8-1) = 28/7 = 4`$, so $`s = \sqrt{4} = 2`$ hours.

**A shortcut formula** that avoids subtracting the mean from every value:

```math
\sigma^2 = \frac{1}{N}\sum x_i^2 - \mu^2 \quad \text{("mean of the squares minus the square of the mean")}
```

Check: $`\sum x_i^2 = 16+64+36+25+9+49+81+36 = 316`$, so $`\sigma^2 = 316/8 - 6^2 = 39.5 - 36 = 3.5`$. ✓

### 6.4 Population or sample: divide by n or by n − 1?

* Divide by $`N`$ when the data **is** the whole group you care about (all 8 students in a tutorial group, and you only care about them).
* Divide by $`n - 1`$ when the data is a **sample** used to estimate the spread of a bigger population. This is the usual case in data science.

**Why n − 1 (Bessel's correction)** 🔴: the sample mean $`\bar{x}`$ is computed from the same data, so it sits closer to the sample values than the true mean $`\mu`$ does. Squared distances to $`\bar{x}`$ are therefore slightly too small on average. Dividing by the smaller number $`n-1`$ corrects this. The difference matters for small $`n`$ (3.5 vs 4 above) and fades for large $`n`$.

**The library defaults differ, and this causes real bugs:**

| Call | Divides by | Name of the setting |
|---|---|---|
| `np.var(x)`, `np.std(x)`, `x.var()` on a NumPy array | $`n`$ | `ddof=0` default |
| `pd.Series.var()`, `pd.Series.std()`, `df.describe()` | $`n-1`$ | `ddof=1` default |
| `statistics.pstdev` / `statistics.stdev` | $`n`$ / $`n-1`$ | separate functions |

`ddof` means "delta degrees of freedom": the divisor is $`n - \text{ddof}`$.

```python
import numpy as np
import pandas as pd

x = np.array([4, 8, 6, 5, 3, 7, 9, 6])
print("range =", x.max() - x.min(), "| np.ptp =", np.ptp(x))
print("population variance (ddof=0):", x.var(), "| SD:", round(x.std(), 4))
print("sample variance (ddof=1):", x.var(ddof=1), "| SD:", x.std(ddof=1))
print("pandas .var() / .std() default to ddof=1:", pd.Series(x).var(), pd.Series(x).std())
# range = 6 | np.ptp = 6
# population variance (ddof=0): 3.5 | SD: 1.8708
# sample variance (ddof=1): 4.0 | SD: 2.0
# pandas .var() / .std() default to ddof=1: 4.0 2.0
```

### 6.5 Variance from a grouped table 🟡

Each class mark $`x_i`$ counts $`f_i`$ times:

```math
\sigma^2 \approx \frac{\sum f_i x_i^2}{n} - \bar{x}^2
```

**Worked example 6.2.** Test scores of 60 students (§5.5, mean 50.33).

| $`x_i`$ | $`f_i`$ | $`x_i^2`$ | $`f_i x_i^2`$ |
|:-:|:-:|:-:|:-:|
| 10 | 6 | 100 | 600 |
| 30 | 12 | 900 | 10800 |
| 50 | 22 | 2500 | 55000 |
| 70 | 15 | 4900 | 73500 |
| 90 | 5 | 8100 | 40500 |
| **Total** | **60** | | **180400** |

```math
\sigma^2 \approx \frac{180400}{60} - 50.333^2 = 3006.67 - 2533.44 = 473.22, \qquad \sigma \approx \sqrt{473.22} = 21.75
```

The `grouped_stats` function in §5.5 returns the same values (var 473.2222, sd 21.7537). For the sample version multiply the variance by $`n/(n-1) = 60/59`$: 481.24, SD 21.94.

### 6.6 Coefficient of variation (CV)

> **Analogy.** A variation of ₹500 in the price of a ₹1,000 pair of shoes is huge; a variation of ₹500 in the price of a ₹10 lakh car is nothing. Spread only means something **relative to the size of the values**.

**Definition.** The SD expressed as a percentage of the mean:

```math
\text{CV} = \frac{\sigma}{\bar{x}} \times 100\%
```

$`\sigma`$ is the standard deviation and $`\bar{x}`$ the mean, both in the same units, so the units cancel. The CV has **no unit**. That is its whole point: it compares the spread of variables measured in different units (kg vs cm) or on very different scales (mouse weights vs elephant weights).

* **Lower CV = more consistent** (less variation relative to the average).
* The CV only makes sense for variables with a true zero and a positive mean (weights, prices, runs, times). It is meaningless for temperatures in °C: 0 °C is not "no temperature", and the CV of the same days would change if they were written in °F.

**Worked example 6.3: which batter is more consistent?** Batter A averages 45 runs with SD 15; batter B averages 30 with SD 6.

```math
\text{CV}_A = \frac{15}{45} \times 100 = 33.3\%, \qquad \text{CV}_B = \frac{6}{30} \times 100 = 20.0\%
```

A scores more, but B is more consistent (lower CV). Comparing the raw SDs (15 vs 6) would also say B, but only CV makes the comparison fair when the means differ.

**Rearranged:** if the CV and the mean are known, $`\sigma = \text{CV} \times \bar{x} / 100`$. The two exercises in §10 use both directions.

```python
import numpy as np

def cv(sd, mean):
    return sd / mean * 100

print(round(cv(15, 45), 1), round(cv(6, 30), 1))     # 33.3 20.0
x = np.array([4, 8, 6, 5, 3, 7, 9, 6])
print(round(cv(x.std(ddof=1), x.mean()), 2))         # 33.33  (SD 2 on a mean of 6)
```

### 6.7 Quartiles, the IQR and box plots

**The idea.** The median cuts the sorted data in half. The **quartiles** cut it into quarters:

* $`Q_1`$ (first quartile, 25th percentile): a quarter of the data is below it.
* $`Q_2`$ = the median (50th percentile).
* $`Q_3`$ (third quartile, 75th percentile): three quarters of the data are below it.

The **interquartile range** is the width of the middle half of the data:

```math
\text{IQR} = Q_3 - Q_1
```

Like the median, the IQR ignores the extremes, so it is **robust** to outliers. Use it with the median for skewed data, just as the SD goes with the mean for symmetric data.

**How to compute a quartile (the NumPy/pandas default, "linear" method).** For the $`p`$-th quantile ($`p = 0.25`$ for $`Q_1`$) of $`n`$ sorted values, compute the position $`(n-1)p`$, counting from 0. If the position falls between two values, go that fraction of the way from the lower to the upper one. Textbooks use several slightly different conventions, so hand answers can differ a little from software; state which method you used.

**Worked example 6.4.** Salaries sorted: 25, 28, 30, 30, 32, 35, 250 ($`n = 7`$, positions 0 to 6).

* $`Q_1`$: position $`(7-1) \times 0.25 = 1.5`$, halfway between position 1 (28) and position 2 (30): $`28 + 0.5 \times (30 - 28) = 29`$.
* $`Q_3`$: position $`6 \times 0.75 = 4.5`$, halfway between 32 and 35: $`32 + 0.5 \times 3 = 33.5`$.
* $`\text{IQR} = 33.5 - 29 = 4.5`$.

**The 1.5 × IQR outlier rule (Tukey's fences).** A value is flagged as an outlier if it lies outside

```math
\big[\,Q_1 - 1.5\,\text{IQR},\; Q_3 + 1.5\,\text{IQR}\,\big] = [\,29 - 6.75,\; 33.5 + 6.75\,] = [\,22.25,\; 40.25\,]
```

250 > 40.25, so the founder's salary is an outlier. Nothing else is.

**The box plot** draws exactly these numbers: a box from $`Q_1`$ to $`Q_3`$, a line at the median, **whiskers** out to the most extreme values still inside the fences, and separate dots for outliers.

![Box plot of the salary data](images/05_boxplot_iqr.png)

```python
import numpy as np
import pandas as pd

sal = np.array([25, 28, 30, 30, 32, 35, 250])
q1, q2, q3 = np.percentile(sal, [25, 50, 75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print("Q1", q1, "| median", q2, "| Q3", q3, "| IQR", iqr)
print("fences:", lo, hi, "| outliers:", sal[(sal < lo) | (sal > hi)])
# Q1 29.0 | median 30.0 | Q3 33.5 | IQR 4.5
# fences: 22.25 40.25 | outliers: [250]

print(pd.Series(sal).describe())    # count, mean, std (ddof=1), min, quartiles, max in one call
# count      7.000000
# mean      61.428571
# std       83.210290
# min       25.000000
# 25%       29.000000
# 50%       30.000000
# 75%       33.500000
# max      250.000000
# dtype: float64
```

Notice how the single outlier inflates the SD (83.21) far beyond the IQR (4.5). For data like this, report median and IQR.

### 6.8 Summary of spread measures

| Measure | Formula | Units | Robust to outliers? | Use with |
|---|---|---|:-:|---|
| Range | max − min | data units | no | quick look only |
| Variance | mean squared deviation | squared units | no | theory, formulas |
| Standard deviation | √variance | data units | no | mean, symmetric data |
| Coefficient of variation | SD / mean × 100 | none (%) | no | comparing different scales |
| IQR | Q3 − Q1 | data units | yes | median, skewed data |

**Where it is used:** SD as "volatility" (risk) of a stock's returns; manufacturing tolerances (bolts 10 mm ± 0.05 mm); CV to compare the precision of lab instruments; IQR fences to flag fraudulent transactions and sensor glitches; box plots to compare groups (Note 04).

---

## 7. The Normal Curve 🟢

### 7.1 The idea

> **Analogy.** Pour a bag of sand through a funnel onto a board with pins (a Galton board). Each grain bounces left or right many times at random. Most grains get a mix of lefts and rights and land near the middle; very few get all lefts or all rights. The pile forms a bell. Any quantity built from **many small, independent, random pushes** (heights, measurement errors, the weight of a rice packet from a filling machine) piles up the same way.

This bell shape is the **normal distribution** (also called the **Gaussian** distribution). It matters for three reasons: many real variables are close to it; averages of almost any data become normal as the sample grows (the **central limit theorem** 🔴); and many statistical tests assume it (Note 08).

### 7.2 Definition and properties

A normal curve is fixed completely by two numbers: its mean $`\mu`$ (where the centre is) and its standard deviation $`\sigma`$ (how wide it is). Written $`N(\mu, \sigma^2)`$ or, in SciPy, `norm(loc=mu, scale=sigma)`. Its height at $`x`$ (the **probability density function**, pdf) is

```math
f(x) = \frac{1}{\sigma\sqrt{2\pi}} \, e^{-\frac{(x-\mu)^2}{2\sigma^2}}
```

* $`e \approx 2.718`$ and $`\pi \approx 3.1416`$ are constants.
* The exponent is largest (0) when $`x = \mu`$, so the peak is at the mean; it becomes very negative far from the mean, so the tails die off fast.
* The factor $`\frac{1}{\sigma\sqrt{2\pi}}`$ makes the total area under the curve exactly 1.

**Properties:**

1. Bell-shaped and **symmetric** about $`\mu`$: mean = median = mode = $`\mu`$.
2. The tails approach the x-axis but never touch it.
3. Total area = 1. The **area** between two x-values is the probability (or fraction of data) between them. The height itself is not a probability.
4. A bigger $`\sigma`$ makes the bell lower and wider; a smaller $`\sigma`$ makes it taller and narrower.
5. Skewness 0 and excess kurtosis 0 (§8).

### 7.3 The 68-95-99.7 rule (empirical rule)

For any normal curve, whatever its $`\mu`$ and $`\sigma`$:

| Interval | Share of values inside | Share outside |
|:-:|:-:|:-:|
| $`\mu \pm 1\sigma`$ | 68.27 % (≈ 68 %) | 31.73 % |
| $`\mu \pm 2\sigma`$ | 95.45 % (≈ 95 %) | 4.55 % |
| $`\mu \pm 3\sigma`$ | 99.73 % (≈ 99.7 %) | 0.27 % |

![The 68-95-99.7 rule](images/05_normal_68_95_997.png)

**Worked example 7.1.** A machine fills rice packets labelled 1 kg. The filled weight is normal with $`\mu = 1000`$ g and $`\sigma = 10`$ g.

* About 68 % of packets weigh between $`1000 - 10 = 990`$ g and $`1000 + 10 = 1010`$ g.
* About 95 % weigh between $`1000 - 2 \times 10 = 980`$ g and $`1020`$ g (exactly 95.45 %).
* About 99.7 % weigh between 970 g and 1030 g. A 960 g packet (4 SDs below) would be extremely rare: it signals a fault in the machine.
* Packets **above** 1020 g: the 4.55 % outside ±2σ is split equally between the two tails (symmetry), so about 2.3 % (exactly 2.275 %).

### 7.4 z-scores: how unusual is one value?

> **Analogy.** Riya scored 82 in Maths and 90 in Physics. Which is the better performance? It depends on how everybody else did. A z-score converts every score to the same yardstick: "how many standard deviations above or below average".

**Definition.**

```math
z = \frac{x - \mu}{\sigma}
```

* $`x`$ is the value, $`\mu`$ the mean and $`\sigma`$ the SD of its group.
* $`z = 0`$: exactly average. $`z = 2`$: two SDs above average. $`z = -1.5`$: one and a half SDs below.
* z-scores have **no units**, so values from different scales can be compared.

**Worked example 7.2.** Maths: class mean 70, SD 6. Physics: class mean 80, SD 10.

```math
z_{\text{Maths}} = \frac{82 - 70}{6} = \frac{12}{6} = 2.0, \qquad z_{\text{Physics}} = \frac{90 - 80}{10} = \frac{10}{10} = 1.0
```

The Maths score is the better performance: 2 SDs above the class versus 1 SD. If the marks are roughly normal, $`z = 2`$ beats about 97.7 % of the class.

**The standard normal curve.** Converting every value to its z-score turns any normal curve $`N(\mu, \sigma^2)`$ into the **standard normal** $`N(0, 1)`$: mean 0, SD 1. That is why one table of areas (the "z-table") serves every normal curve. In Python the table is `scipy.stats.norm`:

* `norm.cdf(z)`: area to the **left** of $`z`$ (the fraction of values below). "cdf" = cumulative distribution function, the smooth version of a less-than cumulative relative frequency (§2.5).
* `norm.ppf(p)`: the reverse: the $`z`$ with area $`p`$ to its left. "ppf" = percent point function.
* `norm.pdf(x)`: the height of the curve (for drawing it).

**Worked example 7.3.** Rice packets again ($`\mu = 1000`$, $`\sigma = 10`$). What fraction weigh less than 985 g?

```math
z = \frac{985 - 1000}{10} = -1.5, \qquad P(X < 985) = \texttt{norm.cdf}(-1.5) = 0.0668
```

About 6.7 % of packets are below 985 g.

```python
import numpy as np
from scipy import stats

print("z for 86 when mean 70, SD 8:", (86 - 70) / 8)                     # 2.0
print("P(Z < 2) =", round(stats.norm.cdf(2), 4))                          # 0.9772
print("P(980 < X < 1020) =",
      round(stats.norm.cdf(1020, 1000, 10) - stats.norm.cdf(980, 1000, 10), 4))   # 0.9545
print("P(X < 985) =", round(stats.norm.cdf(985, 1000, 10), 4))           # 0.0668
print("z with 5 % above it:", round(stats.norm.ppf(0.95), 4))            # 1.6449
print("z with 2.5 % above it:", round(stats.norm.ppf(0.975), 4))         # 1.96
for k in (1, 2, 3):
    print(k, round(stats.norm.cdf(k) - stats.norm.cdf(-k), 4))           # 0.6827, 0.9545, 0.9973

# z-scores of a whole column (stats.zscore divides by the ddof=0 SD by default)
print(stats.zscore(np.array([4, 8, 6, 5, 3, 7, 9, 6])).round(3))
# [-1.069  1.069  0.    -0.535 -1.604  0.535  1.604  0.   ]
```

### 7.5 Drawing a histogram with its normal curve

The standard check "does my data look normal?" is to draw the histogram on the **density** scale (§3.6) and lay the normal curve with the same mean and SD over it.

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

rng = np.random.default_rng(42)                  # a seed makes the "random" data repeatable
mu, sigma = 10, 2
data_normal = rng.normal(mu, sigma, 1000)        # 1000 values from N(10, 2^2)

plt.hist(data_normal, bins=30, density=True, alpha=0.6, color="b")   # density=True: area 1
x = np.linspace(mu - 3 * sigma, mu + 3 * sigma, 100)                 # 100 points from 4 to 16
plt.plot(x, norm.pdf(x, mu, sigma), "r", lw=2)                       # theoretical curve
plt.xlabel("Value"); plt.ylabel("Density"); plt.title("Normal Distribution")
plt.show()

print("sample mean", round(data_normal.mean(), 3), "| sample SD", round(data_normal.std(ddof=1), 3))
# sample mean 9.942 | sample SD 1.978
for k in (1, 2, 3):
    print(k, round(np.mean(np.abs(data_normal - mu) <= k * sigma), 3))   # 0.688, 0.957, 0.998
```

The sample of 1,000 is not perfectly normal: its mean is 9.942, not 10, and 68.8 % (not 68.27 %) lies within 1 SD. Random samples wobble around the theory; the wobble shrinks as the sample grows. Formal tests of normality (Shapiro–Wilk, Q-Q plots) are in Note 08.

**Where it is used:** quality control charts (a point outside $`\mu \pm 3\sigma`$ stops the production line); "six sigma" manufacturing; standardising features before machine learning (the z-score is exactly `StandardScaler`, Note 03); grading on a curve; flagging anomalies with $`\lvert z \rvert > 3`$.

---

## 8. Skewness and Kurtosis 🟡

Mean and SD describe the centre and width. Two more numbers describe the **shape**.

### 8.1 Skewness: is the curve lopsided?

> **Analogy.** A see-saw with one very heavy child far out on the right: the balance point (the mean) moves right, away from where most children sit. Skewness measures how far and in which direction a long tail pulls.

**Definition (moment coefficient of skewness).** Let $`m_k`$ be the average of the $`k`$-th powers of the deviations:

```math
m_k = \frac{1}{n}\sum_{i=1}^{n} (x_i - \bar{x})^k, \qquad g_1 = \frac{m_3}{m_2^{3/2}}
```

* $`m_2`$ is the population variance.
* $`m_3`$ uses **cubes**. A cube keeps the sign: big positive deviations (a long right tail) make $`m_3`$ positive; big negative ones make it negative.
* Dividing by $`m_2^{3/2}`$ (that is, $`\sigma^3`$) removes the units.

| $`g_1`$ | Meaning |
|:-:|---|
| ≈ 0 | symmetric |
| > 0 | **right (positive) skew**: long right tail, mean > median |
| < 0 | **left (negative) skew**: long left tail, mean < median |

A common rough guide: $`\lvert g_1 \rvert < 0.5`$ fairly symmetric, 0.5 to 1 moderately skewed, above 1 highly skewed.

**Pearson's second coefficient of skewness** is a quick alternative that needs only the mean, median and SD:

```math
\text{Sk}_2 = \frac{3(\bar{x} - \text{median})}{s}
```

### 8.2 Kurtosis: how heavy are the tails?

**Definition.**

```math
b_2 = \frac{m_4}{m_2^{2}}, \qquad \text{excess kurtosis } g_2 = b_2 - 3
```

Fourth powers make extreme deviations count enormously, so kurtosis is mainly about the **tails**: how often values far from the mean occur. For a normal curve $`b_2 = 3`$, so the **excess kurtosis** (the version SciPy and pandas report) is 0 for a normal curve.

| Excess kurtosis | Name | Meaning | Example |
|:-:|---|---|---|
| ≈ 0 | mesokurtic | tails like a normal curve | heights |
| > 0 | leptokurtic | **heavy tails**: extreme values more common than a normal curve predicts | daily stock returns |
| < 0 | platykurtic | light tails: extremes rarer, often a flat top | a uniform distribution (−1.2) |

![Three curves with the same mean and SD but different kurtosis](images/05_kurtosis.png)

**Worked example 8.1.** Data 2, 3, 3, 4, 4, 4, 5, 7 ($`n = 8`$).

*Mean:* $`(2+3+3+4+4+4+5+7)/8 = 32/8 = 4`$.

| $`x_i`$ | $`d = x_i - 4`$ | $`d^2`$ | $`d^3`$ | $`d^4`$ |
|:-:|:-:|:-:|:-:|:-:|
| 2 | −2 | 4 | −8 | 16 |
| 3 | −1 | 1 | −1 | 1 |
| 3 | −1 | 1 | −1 | 1 |
| 4 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 |
| 5 | 1 | 1 | 1 | 1 |
| 7 | 3 | 9 | 27 | 81 |
| **Sum** | 0 | **16** | **18** | **100** |

* $`m_2 = 16/8 = 2`$, $`m_3 = 18/8 = 2.25`$, $`m_4 = 100/8 = 12.5`$.
* Skewness: $`g_1 = 2.25 / 2^{1.5} = 2.25 / 2.828 = 0.796`$. Positive: the 7 is a lone value stretching the right tail.
* Kurtosis: $`b_2 = 12.5 / 2^2 = 3.125`$; excess $`g_2 = 3.125 - 3 = 0.125`$, close to a normal curve's 0.

Pearson's coefficient gives a different answer here: mean = median = 4, so $`\text{Sk}_2 = 0`$. The two measures disagree because the single value 7 sits in the tail without moving the median. The moment coefficient uses every value and is the standard one.

### 8.3 SciPy and pandas give different numbers

| Call | What it computes | Here |
|---|---|:-:|
| `scipy.stats.skew(x)` | $`g_1`$ (the formula above) | 0.7955 |
| `pd.Series(x).skew()` | bias-corrected $`G_1 = g_1\sqrt{n(n-1)}/(n-2)`$ | 0.9922 |
| `scipy.stats.kurtosis(x)` | excess $`g_2`$ (Fisher's definition, normal = 0) | 0.125 |
| `scipy.stats.kurtosis(x, fisher=False)` | $`b_2`$ (Pearson's definition, normal = 3) | 3.125 |
| `pd.Series(x).kurt()` | bias-corrected excess kurtosis | 1.6625 |

The corrected versions adjust for small samples (like $`n-1`$ for the variance). The gap is large for $`n = 8`$ and negligible for thousands of rows. `scipy.stats.skew(x, bias=False)` gives the pandas value. Always state which one you report.

```python
import numpy as np
import pandas as pd
from scipy import stats

x = np.array([2, 3, 3, 4, 4, 4, 5, 7])
d = x - x.mean()
m2, m3, m4 = (d**2).mean(), (d**3).mean(), (d**4).mean()
print("m2", m2, "| m3", m3, "| m4", m4)                                  # m2 2.0 | m3 2.25 | m4 12.5
print("g1 by hand", round(m3 / m2**1.5, 4), "| scipy", round(stats.skew(x), 4),
      "| pandas", round(pd.Series(x).skew(), 4))                         # 0.7955 | 0.7955 | 0.9922
print("excess kurtosis by hand", m4 / m2**2 - 3, "| scipy", round(stats.kurtosis(x), 4),
      "| pandas", round(pd.Series(x).kurt(), 4))                          # 0.125 | 0.125 | 1.6625

rng = np.random.default_rng(0)
for name, v in {"normal": rng.normal(0, 1, 100_000),
                "exponential": rng.exponential(1, 100_000),
                "uniform": rng.uniform(0, 1, 100_000),
                "Laplace": rng.laplace(0, 1, 100_000)}.items():
    print(f"{name:12s} skew {stats.skew(v):6.3f} | excess kurtosis {stats.kurtosis(v):6.3f}")
# normal       skew -0.005 | excess kurtosis  0.024
# exponential  skew  2.006 | excess kurtosis  5.989
# uniform      skew  0.004 | excess kurtosis -1.199
# Laplace      skew  0.044 | excess kurtosis  2.963
```

The large simulated samples land near the theoretical values: normal (0, 0), exponential (2, 6), uniform (0, −1.2), Laplace (0, 3).

**Where it is used:** finance (heavy-tailed returns mean "once in a century" crashes happen far more often than a normal model predicts); checking normality before a t-test (Note 08); deciding to log-transform a skewed feature; insurance claims (right-skewed, heavy-tailed).

---

## 9. Correlation 🟢

### 9.1 The idea

> **Analogy.** On a hot day more people buy cold drinks. Temperature and drink sales **move together**. Correlation is one number between −1 and +1 that says how closely two variables move together along a straight line, and in which direction.

**Always plot first.** A **scatter plot** puts one variable on each axis and one dot per observation. The shape of the cloud is what correlation summarises.

![Scatter plots for several values of r](images/05_correlation_scatter.png)

* **Positive** correlation: as one goes up, the other tends to go up (cloud slopes upwards).
* **Negative** correlation: as one goes up, the other tends to go down.
* **No (linear) correlation:** no upward or downward trend.
* The last panel is the classic trap: a perfect U-shaped relationship with $`r \approx 0`$. Correlation only detects **straight-line** patterns.

### 9.2 Covariance

**Definition.** For paired data $`(x_i, y_i)`$, $`i = 1 \dots n`$:

```math
s_{xy} = \frac{1}{n-1}\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})
```

**Why it works.** Divide the scatter plot into four quadrants at $`(\bar{x}, \bar{y})`$. A point above-right of the centre has both deviations positive, so its product is positive; below-left: both negative, product positive again. Points in the other two quadrants give negative products. If most points lie in the "both above" or "both below" quadrants, the sum is positive: the variables rise together.

**The problem with covariance:** its size depends on the units. Measure income in rupees instead of thousands of rupees and the covariance becomes 1,000 times larger, although the relationship is identical. So covariance tells the **direction** but not the **strength**.

### 9.3 Pearson's correlation coefficient r

**Definition.** Divide the covariance by both standard deviations, which removes the units:

```math
r = \frac{s_{xy}}{s_x \, s_y} = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \; \sum (y_i - \bar{y})^2}}
```

* $`s_x`$ and $`s_y`$ are the standard deviations of $`x`$ and $`y`$.
* $`r`$ always lies between −1 and +1.
* $`r = +1`$: all points on a rising straight line. $`r = -1`$: all on a falling line. $`r = 0`$: no straight-line trend.
* $`r`$ has no units and does not change if either variable is rescaled (rupees → thousands of rupees, °C → °F) or shifted. Multiplying one variable by a negative number flips its sign.
* $`r`$ is symmetric: the correlation of $`x`$ with $`y`$ equals that of $`y`$ with $`x`$.

**Rough guide to strength** (it depends on the field):

| $`\lvert r \rvert`$ | Strength |
|:-:|---|
| 0.0 – 0.1 | none / negligible |
| 0.1 – 0.4 | weak |
| 0.4 – 0.7 | moderate |
| 0.7 – 0.9 | strong |
| 0.9 – 1.0 | very strong |

**Worked example 9.1.** Age (years) and monthly income (₹ thousand) of 5 people.

*Means:* $`\bar{x} = (25+30+22+28+35)/5 = 140/5 = 28`$; $`\bar{y} = (50+60+45+55+70)/5 = 280/5 = 56`$.

| Age $`x`$ | Income $`y`$ | $`d_x = x - 28`$ | $`d_y = y - 56`$ | $`d_x d_y`$ | $`d_x^2`$ | $`d_y^2`$ |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 25 | 50 | −3 | −6 | 18 | 9 | 36 |
| 30 | 60 | 2 | 4 | 8 | 4 | 16 |
| 22 | 45 | −6 | −11 | 66 | 36 | 121 |
| 28 | 55 | 0 | −1 | 0 | 0 | 1 |
| 35 | 70 | 7 | 14 | 98 | 49 | 196 |
| **Sum** | | 0 ✓ | 0 ✓ | **190** | **98** | **370** |

```math
r = \frac{190}{\sqrt{98 \times 370}} = \frac{190}{\sqrt{36260}} = \frac{190}{190.42} = 0.9978
```

A very strong positive linear relationship: in this small group, older people earn more, almost exactly along a straight line. (Covariance: $`190/4 = 47.5`$ year·₹ thousand; it changes with units, $`r`$ does not.)

```python
import numpy as np
from scipy import stats

age = np.array([25, 30, 22, 28, 35])
inc = np.array([50, 60, 45, 55, 70])
dx, dy = age - age.mean(), inc - inc.mean()
r = (dx * dy).sum() / np.sqrt((dx**2).sum() * (dy**2).sum())
print("r by hand", round(r, 4))                                 # 0.9978
print("np.corrcoef", round(np.corrcoef(age, inc)[0, 1], 4))    # 0.9978  ([0, 1] = off-diagonal entry)
print("scipy", round(stats.pearsonr(age, inc).statistic, 4))    # 0.9978
print("covariance", np.cov(age, inc)[0, 1])                     # 47.5   (np.cov uses n-1)
print("r with income in rupees:", round(np.corrcoef(age, inc * 1000)[0, 1], 4))   # 0.9978, unchanged
```

`np.corrcoef(x, y)` returns a 2 × 2 **matrix**, not a single number:

```math
\begin{bmatrix} 1 & r \\ r & 1 \end{bmatrix}
```

The diagonal entries are 1 (each variable correlates perfectly with itself), so `[0, 1]` (row 0, column 1) picks out $`r`$. `stats.pearsonr` also returns a p-value for testing whether the correlation could be zero in the population (Note 08).

**r²** 🔴: squaring $`r`$ gives the share of the variation in $`y`$ that a straight-line fit on $`x`$ explains. Here $`r^2 = 0.9956`$, so the line explains 99.6 % of the variation in income in this tiny sample. This is the $`R^2`$ of simple linear regression (Note 06).

### 9.4 Spearman's rank correlation

> **Analogy.** Two judges at a dance competition rank six couples. We do not care about the raw scores, only whether the judges **agree on the order**.

**Definition.** Replace each value by its **rank** (1 = smallest) within its own variable, then compute Pearson's $`r`$ on the ranks. Without tied values this simplifies to

```math
\rho = 1 - \frac{6\sum d_i^2}{n(n^2 - 1)}
```

* $`\rho`$ ("rho") is Spearman's coefficient, between −1 and +1.
* $`d_i`$ = rank of $`x_i`$ − rank of $`y_i`$.
* $`n`$ = number of pairs.
* **Ties** get the average of the ranks they occupy: values 10, 20, 20, 30 get ranks 1, 2.5, 2.5, 4. With ties, use the "Pearson on ranks" definition (which is what SciPy and pandas do), not the shortcut formula.

**Worked example 9.2.**

| Couple | Judge A rank | Judge B rank | $`d`$ | $`d^2`$ |
|:-:|:-:|:-:|:-:|:-:|
| P | 1 | 2 | −1 | 1 |
| Q | 2 | 1 | 1 | 1 |
| R | 3 | 4 | −1 | 1 |
| S | 4 | 3 | 1 | 1 |
| T | 5 | 6 | −1 | 1 |
| U | 6 | 5 | 1 | 1 |
| | | | **Sum** | **6** |

```math
\rho = 1 - \frac{6 \times 6}{6 \times (36 - 1)} = 1 - \frac{36}{210} = 1 - 0.1714 = 0.8286
```

Strong agreement: the judges only swap neighbours.

**Why Spearman exists:**

1. It measures **monotonic** relationships (always rising or always falling), not only straight lines. For $`y = x^3`$ with $`x = 1 \dots 6`$, Pearson gives 0.9379 but Spearman gives exactly 1: the order is perfectly preserved.
2. It works for **ordinal** data (ranks, ratings such as "poor / fair / good").
3. It is **robust to outliers**, because an extreme value is just "rank n", however extreme.

```python
import numpy as np
import pandas as pd
from scipy import stats

judge_a = np.array([1, 2, 3, 4, 5, 6])
judge_b = np.array([2, 1, 4, 3, 6, 5])
d = judge_a - judge_b
print(round(1 - 6 * (d**2).sum() / (6 * (6**2 - 1)), 4))            # 0.8286
print(round(stats.spearmanr(judge_a, judge_b).statistic, 4))        # 0.8286

x = np.arange(1, 7); y = x**3
print(round(stats.pearsonr(x, y).statistic, 4), stats.spearmanr(x, y).statistic)   # 0.9379 1.0
print(pd.Series([10, 20, 20, 30]).rank().tolist())                   # [1.0, 2.5, 2.5, 4.0]
```

**Kendall's tau** 🔴 is a third rank-based coefficient (it counts pairs that are in the same order in both variables); `df.corr(method="kendall")` computes it.

### 9.5 The correlation matrix

With many numeric columns, compute $`r`$ for **every pair** at once. The result is a square table, the **correlation matrix**:

* the diagonal is all 1 (each column with itself);
* it is symmetric (the entry for row A, column B equals row B, column A);
* it is usually drawn as a colour-coded **heatmap**.

**Worked example 9.3.** Simulated data for 60 students: daily study hours, sleep hours, phone hours and exam marks (generated so that study helps, phone time hurts and phone time falls as study rises).

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(5)
n = 60
study = rng.uniform(0, 8, n).round(1)
sleep = rng.normal(7, 1, n).round(1)
phone = (6 - 0.5 * study + rng.normal(0, 1, n)).clip(0).round(1)
marks = (35 + 6 * study + 2 * sleep - 1.5 * phone + rng.normal(0, 6, n)).clip(0, 100).round(0)
df = pd.DataFrame({"study_hrs": study, "sleep_hrs": sleep, "phone_hrs": phone, "marks": marks})

print(df.corr().round(2))                      # Pearson by default
#            study_hrs  sleep_hrs  phone_hrs  marks
# study_hrs       1.00      -0.01      -0.75   0.91
# sleep_hrs      -0.01       1.00      -0.18   0.10
# phone_hrs      -0.75      -0.18       1.00  -0.78
# marks           0.91       0.10      -0.78   1.00
print(df.corr(method="spearman").round(2).loc["marks"].tolist())
# [0.91, 0.1, -0.79, 1.0]

# heatmap with Matplotlib only (seaborn: sns.heatmap(df.corr(), annot=True, vmin=-1, vmax=1, cmap="RdBu_r"))
import matplotlib.pyplot as plt
C = df.corr()
plt.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1); plt.colorbar()
plt.xticks(range(4), C.columns, rotation=30); plt.yticks(range(4), C.columns)
for i in range(4):
    for j in range(4):
        plt.text(j, i, f"{C.iloc[i, j]:.2f}", ha="center", va="center")
plt.show()
```

![Correlation heatmap](images/05_correlation_heatmap.png)

*Reading the matrix:* marks correlate strongly and positively with study hours (0.91) and strongly negatively with phone hours (−0.78); sleep shows almost no linear link (0.10) in this sample. Study and phone hours are also strongly related to each other (−0.75). That last fact matters: part of the phone–marks correlation may simply be "students who are on the phone study less". The matrix alone cannot separate the two.

Fix the colour scale at `vmin=-1, vmax=1` so that the same colour always means the same $`r`$, and use a diverging colour map (blue for negative, red for positive, white at 0).

**Where it is used:** the first look at a new dataset (Note 04's heatmaps); **feature selection**: drop one of two features with $`\lvert r \rvert > 0.9`$, because they carry nearly the same information (**multicollinearity** destabilises regression coefficients, Note 06); portfolio building in finance (combine assets with low or negative correlation to reduce risk); recommender systems (users whose ratings correlate get similar recommendations).

### 9.6 Two traps: non-linear patterns and outliers

* **r = 0 does not mean "unrelated".** For $`x = -3, -2, \dots, 3`$ and $`y = x^2`$, $`y`$ is completely determined by $`x`$, yet $`r = 0`$ exactly: the left half falls and the right half rises, and the two cancel.
* **One outlier can flip r.** For $`x = 1 \dots 10`$ and $`y = 2, 1, 4, 3, 6, 5, 8, 7, 10, 9`$, $`r = 0.9394`$. Change only the last $`y`$ from 9 to −40 (a typo) and $`r`$ becomes **−0.3611**: the sign flips. Spearman's $`\rho`$ falls only to 0.4061 and stays positive.
* **Anscombe's quartet** 🔴 is a famous set of four datasets with the same mean, variance and $`r \approx 0.82`$ but completely different scatter plots: a straight line, a curve, a line with one outlier, and a vertical cluster with one far point.

```python
import numpy as np
from scipy import stats

xs = np.array([-3, -2, -1, 0, 1, 2, 3])
print(np.corrcoef(xs, xs**2)[0, 1])                                       # 0.0
a = np.arange(1, 11)
b = np.array([2, 1, 4, 3, 6, 5, 8, 7, 10, 9])
print(round(np.corrcoef(a, b)[0, 1], 4))                                  # 0.9394
b2 = b.copy(); b2[-1] = -40
print(round(np.corrcoef(a, b2)[0, 1], 4), round(stats.spearmanr(a, b2).statistic, 4))   # -0.3611 0.4061
```

### 9.7 Correlation is not causation

> **Analogy.** Towns with more fire engines at a fire have more fire damage. Nobody concludes that fire engines cause damage: bigger fires bring both more engines and more damage.

A strong correlation between X and Y can arise in four ways, and only one of them is "X causes Y":

| Explanation | Meaning | Example |
|---|---|---|
| **X causes Y** | the relationship is real and directed | more study hours → higher marks (backed by experiments) |
| **Reverse causation** | Y causes X | "people who use walking sticks are less healthy": illness causes stick use, not the reverse |
| **Confounder** (common cause) | a third variable Z drives both | ice-cream sales and drownings both rise in hot weather |
| **Coincidence** | with enough variables, some correlate by chance | yearly cheese consumption vs deaths by bedsheet tangling (see the spurious-correlations link in §15) |

**Worked example 9.4.** Simulated data for 90 days: temperature drives both ice-cream sales and drowning incidents; neither affects the other.

![Confounder example](images/05_confounder.png)

```python
import numpy as np

rng = np.random.default_rng(7)
temp = rng.uniform(20, 40, 90)                                    # the confounder
ice = (20 + 5 * temp + rng.normal(0, 12, 90)).round()
drown = (0.3 * temp + rng.normal(0, 1.5, 90)).clip(0).round()
print("r(ice, drown) =", round(np.corrcoef(ice, drown)[0, 1], 3))                 # 0.69

# remove the straight-line effect of temperature from both, then correlate the leftovers
res_ice = ice - np.polyval(np.polyfit(temp, ice, 1), temp)
res_dr = drown - np.polyval(np.polyfit(temp, drown, 1), temp)
print("after removing temperature:", round(np.corrcoef(res_ice, res_dr)[0, 1], 3))  # 0.068
```

The raw correlation is 0.69, yet once temperature is accounted for (this is called a **partial correlation** 🔴) almost nothing is left (0.068). Banning ice-cream would not prevent a single drowning.

**How causation is actually established:** a **randomised controlled experiment** (randomly assign who gets the treatment, so no confounder can line up with it; A/B tests on websites work this way), or careful observational methods that measure and adjust for confounders.

---

## 10. Four Lab Exercises, Fully Solved 🟢

### Exercise 1: coefficient of variation from the variance

*A series has mean 35 and variance 80. Find the coefficient of variation.*

The CV needs the **standard deviation**, not the variance. This is the trap in the question.

1. $`\sigma = \sqrt{\text{variance}} = \sqrt{80} = 8.944`$.
2. $`\text{CV} = \dfrac{\sigma}{\bar{x}} \times 100 = \dfrac{8.944}{35} \times 100 = 25.56\%`$.

*Check:* the SD is about a quarter of the mean, so a CV near 25 % makes sense. (Using the variance by mistake would give $`80/35 \times 100 = 228.6\%`$, which is absurd.)

### Exercise 2: standard deviations from CVs

*Two series have coefficients of variation 80 and 90, and means 25 and 35. Find both standard deviations.*

Rearrange $`\text{CV} = \frac{\sigma}{\bar{x}} \times 100`$ to $`\sigma = \frac{\text{CV} \times \bar{x}}{100}`$.

1. Series 1: $`\sigma_1 = \dfrac{80 \times 25}{100} = \dfrac{2000}{100} = 20`$.
2. Series 2: $`\sigma_2 = \dfrac{90 \times 35}{100} = \dfrac{3150}{100} = 31.5`$.

*Check:* $`20/25 = 0.80`$ ✓ and $`31.5/35 = 0.90`$ ✓. Series 1 is relatively more consistent (lower CV), even though Series 2 has the larger mean.

### Exercise 3: frequency table

*Draw the frequency distribution table for 2, 3, 1, 4, 2, 2, 3, 1, 4, 4, 4, 2, 2, 2.*

Only four distinct values occur, so an **ungrouped** table is right. Count each value ($`n = 14`$):

| Value | Tally | Frequency | Relative frequency | Less-than CF |
|:-:|:-:|:-:|:-:|:-:|
| 1 | II | 2 | 2/14 = 0.1429 | 2 |
| 2 | IIII I | 6 | 6/14 = 0.4286 | 8 |
| 3 | II | 2 | 2/14 = 0.1429 | 10 |
| 4 | IIII | 4 | 4/14 = 0.2857 | 14 |
| **Total** | | **14** | **1.0000** | |

*Check:* $`2 + 6 + 2 + 4 = 14`$ ✓. From the table: mode = 2, median = 2 (positions 7 and 8 both hold 2), mean = $`(1 \times 2 + 2 \times 6 + 3 \times 2 + 4 \times 4)/14 = 36/14 = 2.571`$ (§5.4).

### Exercise 4: less-than cumulative frequency of temperatures

*Temperatures (°C) on 25 summer days in Bengaluru: 22, 23, 21, 27, 20, 25, 20, 24, 23, 27, 37, 25, 34, 32, 26, 29, 29, 38, 34, 29, 23, 31, 20, 29, 22. Represent them as a less-than-type cumulative frequency distribution.*

*Step 1, sort and find the extremes:* 20, 20, 20, 21, 22, 22, 23, 23, 23, 24 | 25, 25, 26, 27, 27, 29, 29, 29, 29 | 31, 32, 34, 34 | 37, 38. Minimum 20, maximum 38.

*Step 2, choose classes:* 14 distinct values is too many for a readable ungrouped table, so group with width 5: 20–24, 25–29, 30–34, 35–39 (whole degrees, inclusive classes, equivalent to $`[20, 25)`$, $`[25, 30)`$ …).

*Step 3, count:*

* 20–24: 20, 20, 20, 21, 22, 22, 23, 23, 23, 24 → 10
* 25–29: 25, 25, 26, 27, 27, 29, 29, 29, 29 → 9
* 30–34: 31, 32, 34, 34 → 4
* 35–39: 37, 38 → 2

*Step 4, accumulate from the top:*

| Temperature (°C) | Frequency | Less than | Less-than CF | More-than CF (bonus) |
|:-:|:-:|:-:|:-:|:-:|
| 20–24 | 10 | 25 | 10 | 25 |
| 25–29 | 9 | 30 | 10 + 9 = 19 | 15 |
| 30–34 | 4 | 35 | 19 + 4 = 23 | 6 |
| 35–39 | 2 | 40 | 23 + 2 = 25 | 2 |

*Check:* the last less-than CF equals $`n = 25`$ ✓.

*Reading it:* 19 of the 25 days (76 %) were below 30 °C. The less-than ogive is drawn in §3.5; its crossing with the more-than ogive gives the grouped median $`25 + \frac{12.5 - 10}{9} \times 5 = 26.39`$ °C, close to the true median of the raw data (26 °C).

```python
import numpy as np
import pandas as pd

# Exercises 1 and 2
print("Ex 1: SD =", round(np.sqrt(80), 4), "| CV =", round(np.sqrt(80) / 35 * 100, 2), "%")
print("Ex 2: SD1 =", 80 * 25 / 100, "| SD2 =", 90 * 35 / 100)
# Ex 1: SD = 8.9443 | CV = 25.56 %
# Ex 2: SD1 = 20.0 | SD2 = 31.5

# Exercise 3
v = pd.Series([2, 3, 1, 4, 2, 2, 3, 1, 4, 4, 4, 2, 2, 2])
t = v.value_counts().sort_index().rename("frequency").to_frame()
t["relative"] = (t["frequency"] / len(v)).round(4)
t["less_than_cf"] = t["frequency"].cumsum()
print(t)
#    frequency  relative  less_than_cf
# 1          2    0.1429             2
# 2          6    0.4286             8
# 3          2    0.1429            10
# 4          4    0.2857            14

# Exercise 4
temps = pd.Series([22, 23, 21, 27, 20, 25, 20, 24, 23, 27, 37, 25, 34, 32, 26,
                   29, 29, 38, 34, 29, 23, 31, 20, 29, 22])
cls = pd.cut(temps, bins=[20, 25, 30, 35, 40], right=False,
             labels=["20-24", "25-29", "30-34", "35-39"])
f = cls.value_counts().sort_index()
print(pd.DataFrame({"frequency": f, "less_than_cf": f.cumsum()}))
#        frequency  less_than_cf
# 20-24         10            10
# 25-29          9            19
# 30-34          4            23
# 35-39          2            25
print("mean", temps.mean(), "| median", temps.median(), "| mode", temps.mode().tolist())
# mean 26.8 | median 26.0 | mode [29]
```

---

## 11. ⚠️ Common Confusions

1. **Frequency vs relative frequency.** Frequency is a **count** (6 students). Relative frequency is a **fraction** of the total (6/60 = 0.10). A formula "frequency = occurrences / total" describes relative frequency.
2. **Less-than CF includes the current class.** The less-than cumulative frequency of a class is the count up to and *including* that class, so the last row equals $`n`$. The more-than CF also includes the current class, so the first row equals $`n`$.
3. **Histogram vs bar graph.** Histogram: numeric classes, touching bars, order fixed. Bar graph: categories, gaps, order free.
4. **Count vs density histograms.** With `density=True`, bar heights such as 0.025 are densities, not counts and not probabilities; it is the bar **areas** that add up to 1. Label the axis "density".
5. **"Right-skewed" names the tail.** The long tail is on the right; the peak is on the left; mean > median.
6. **Mean vs median with outliers.** One huge value moves the mean a lot and the median not at all. For income-like data, report the median.
7. **`.mode().iloc[0]` hides extra modes.** For bimodal data it returns only the smallest mode.
8. **Population vs sample SD.** NumPy defaults to dividing by $`n`$ (`ddof=0`); pandas defaults to $`n-1`$ (`ddof=1`). The same data gives 1.871 in NumPy and 2.0 in pandas. Set `ddof` explicitly.
9. **Variance vs SD.** Variance is in squared units; SD is in the original units. The CV and z-scores need the **SD**. Given a variance, take its square root first.
10. **CV is a ratio of SD to mean, not of variance to mean**, and it is meaningless for data without a true zero (°C, z-scores) or with a mean near 0. Some texts write CoV; do not confuse it with covariance.
11. **Grouped results are estimates.** The grouped mean, median and mode assume values sit at the class mark or are spread evenly. They can differ from the raw-data values (26.39 vs 26 in Exercise 4).
12. **Quartile conventions differ.** Hand methods and `np.percentile` can give slightly different $`Q_1`$ and $`Q_3`$ for small samples. Both are acceptable if the method is stated.
13. **The 68-95-99.7 rule is for normal data only.** For a skewed or heavy-tailed variable the shares can be very different.
14. **The height of a normal curve is not a probability.** Probabilities are **areas** (use `norm.cdf`), and the probability of one exact value is 0.
15. **Kurtosis 3 vs 0.** Pearson's kurtosis of a normal curve is 3; excess (Fisher's) kurtosis is 0. SciPy and pandas report **excess** kurtosis.
16. **pandas and SciPy disagree on skew and kurtosis.** pandas applies a small-sample correction; SciPy does not by default (`bias=True`).
17. **r = 0 does not mean independent.** It means no *linear* relationship. A perfect U-shape has $`r = 0`$.
18. **r measures strength of a line, not its slope.** Points on a nearly flat line can have $`r = 0.99`$; a steep but noisy cloud can have $`r = 0.3`$.
19. **Correlation is not causation.** Look for confounders, reverse causation and coincidence.
20. **`np.corrcoef` returns a matrix.** Use `[0, 1]` to get the single number.

---

## 12. 📝 Exam / Viva Questions

<details><summary>Q1. What is a frequency distribution? Name its four types.</summary>

A frequency distribution lists each value (or range of values) of a variable together with how many times it occurs. Types: **ungrouped** (one row per distinct value), **grouped** (one row per class interval), **relative** (frequencies divided by the total), **cumulative** (running totals: less-than or more-than).

</details>

<details><summary>Q2. When do you prefer a grouped frequency distribution? What is lost?</summary>

When the variable has many distinct values (continuous data such as heights or salaries), so one row per value would be unreadable. The exact values are lost: only the count per class remains, so the mean, median and mode computed from the table are estimates.

</details>

<details><summary>Q3. Define class width, class mark and class boundaries.</summary>

Class width = upper limit − lower limit. Class mark = (lower + upper)/2, the value that represents the class in calculations. Class boundaries are the limits moved half a unit outwards (19.5–29.5 for the inclusive class 20–29) so that consecutive classes touch.

</details>

<details><summary>Q4. Differentiate a histogram from a bar graph.</summary>

A histogram shows a numeric variable: bars stand on class intervals of a continuous scale, touch each other, and cannot be reordered; the width means something. A bar graph shows categories: bars are separated by gaps, their order is arbitrary, and the width means nothing.

</details>

<details><summary>Q5. What is an ogive and how do you find the median from it?</summary>

An ogive is the graph of a cumulative frequency distribution. Plot the less-than CF against upper boundaries (rising curve) and the more-than CF against lower boundaries (falling curve). The curves cross at height $`n/2`$; the x-coordinate of the crossing is the median. With only the less-than ogive, read the x-value at height $`n/2`$.

</details>

<details><summary>Q6. Why is the median preferred over the mean for income data?</summary>

Income is right-skewed with a few extremely large values. The mean is dragged towards them and describes almost nobody; the median depends only on the middle position and is unaffected by how extreme the largest values are.

</details>

<details><summary>Q7. Write and explain the grouped median and grouped mode formulas.</summary>

Median $`= L + \frac{n/2 - \text{CF}}{f} \times h`$: start at the lower boundary $`L`$ of the median class and move the fraction $`(n/2 - \text{CF})/f`$ of its width $`h`$, assuming values are spread evenly in the class ($`\text{CF}`$ = cumulative frequency before it, $`f`$ = its frequency). Mode $`= L + \frac{f_1 - f_0}{2f_1 - f_0 - f_2} \times h`$: inside the modal class, move towards the taller neighbour ($`f_0`$ before, $`f_2`$ after).

</details>

<details><summary>Q8. Why do we square deviations in the variance instead of just averaging them?</summary>

Deviations from the mean always add up to zero, so their plain average is always 0. Squaring makes every deviation non-negative and gives extra weight to large deviations. (Averaging absolute deviations is another option, the mean absolute deviation, but squares have better mathematical properties.)

</details>

<details><summary>Q9. Why does the sample variance divide by n − 1?</summary>

The deviations are measured from the sample mean, which is computed from the same data and therefore lies closer to the data than the true population mean. The squared deviations are too small on average; dividing by $`n - 1`$ instead of $`n`$ corrects this bias (Bessel's correction).

</details>

<details><summary>Q10. What is the coefficient of variation and when is it useful?</summary>

CV = SD / mean × 100 %. It expresses spread relative to the mean and has no units, so it compares variability across variables with different units or very different means (for example, the consistency of two batters with different averages). Lower CV = more consistent. It requires a positive mean and a true zero.

</details>

<details><summary>Q11. State the properties of the normal curve and the empirical rule.</summary>

Bell-shaped, symmetric about $`\mu`$, mean = median = mode, tails approach but never touch the axis, total area 1, fully described by $`\mu`$ and $`\sigma`$. About 68 %, 95 % and 99.7 % of values lie within 1, 2 and 3 SDs of the mean (exactly 68.27 %, 95.45 %, 99.73 %).

</details>

<details><summary>Q12. What is a z-score and why is it useful?</summary>

$`z = (x - \mu)/\sigma`$: how many standard deviations a value lies above (positive) or below (negative) the mean. It has no units, so values from different scales can be compared, and for normal data it gives the percentile through `norm.cdf(z)`.

</details>

<details><summary>Q13. Define skewness and kurtosis. What are their values for a normal curve?</summary>

Skewness $`g_1 = m_3 / m_2^{3/2}`$ measures asymmetry (positive = long right tail). Kurtosis $`b_2 = m_4 / m_2^2`$ measures tail heaviness; excess kurtosis = $`b_2 - 3`$. A normal curve has skewness 0, kurtosis 3, excess kurtosis 0.

</details>

<details><summary>Q14. Explain the relationship between mean, median and mode in skewed distributions.</summary>

Right-skewed: mode < median < mean (the tail pulls the mean right). Left-skewed: mean < median < mode. Symmetric: all three equal.

</details>

<details><summary>Q15. What does Pearson's r measure? What are its limits?</summary>

The strength and direction of the **linear** relationship between two numeric variables, from −1 to +1. Limits: it misses non-linear relationships (a U-shape can give 0), it is sensitive to outliers, and it says nothing about causation.

</details>

<details><summary>Q16. When would you use Spearman instead of Pearson?</summary>

When the data are ranks or ordinal ratings, when the relationship is monotonic but not straight, or when outliers are present. Spearman computes Pearson's r on the ranks.

</details>

<details><summary>Q17. What is a correlation matrix and how is it used in practice?</summary>

A square table of the pairwise correlations of all numeric columns: diagonal 1, symmetric. It is shown as a heatmap to spot strong relationships quickly, to find features related to the target, and to detect pairs of highly correlated features (multicollinearity) so one can be dropped.

</details>

<details><summary>Q18. "Cities with more hospitals have more deaths. So hospitals cause deaths." Criticise.</summary>

A confounder explains it: city population. Bigger cities have both more hospitals and more deaths. Dividing by population (deaths per 1,000 people) or comparing cities of similar size removes the effect. Correlation alone never establishes causation.

</details>

<details><summary>Q19. What do `value_counts()`, `pd.cut()` and `cumsum()` do in building a frequency table?</summary>

`value_counts()` counts each distinct value (add `.sort_index()` to order by value, `normalize=True` for relative frequencies). `pd.cut(x, bins)` assigns each value to a class interval, so `value_counts()` then gives the grouped table. `cumsum()` turns frequencies into less-than cumulative frequencies.

</details>

<details><summary>Q20. Why might `np.std(x)` and `pd.Series(x).std()` give different answers?</summary>

NumPy divides by $`n`$ (population SD, `ddof=0`) and pandas by $`n-1`$ (sample SD, `ddof=1`). Pass `ddof` explicitly to get the one you want.

</details>

---

## 13. 📝 Practice Problems

<details><summary>P1 🟢 (MCQ) Which average is most affected by a single extreme value? (a) mean (b) median (c) mode (d) all equally</summary>

**(a) mean.** It adds every value, so one huge value changes the total. The median depends only on the middle position and the mode only on the most frequent value.

</details>

<details><summary>P2 🟢 Build the ungrouped frequency table, with relative frequencies, for 5, 7, 5, 6, 7, 7, 8, 5, 7, 6.</summary>

$`n = 10`$.

| Value | Frequency | Relative |
|:-:|:-:|:-:|
| 5 | 3 | 0.3 |
| 6 | 2 | 0.2 |
| 7 | 4 | 0.4 |
| 8 | 1 | 0.1 |
| **Total** | **10** | **1.0** |

Check: $`3+2+4+1 = 10`$ ✓. Mode = 7.

```python
import pandas as pd
s = pd.Series([5, 7, 5, 6, 7, 7, 8, 5, 7, 6])
print(s.value_counts().sort_index().tolist(), s.value_counts(normalize=True).sort_index().tolist())
# [3, 2, 4, 1] [0.3, 0.2, 0.4, 0.1]
```

</details>

<details><summary>P3 🟢 In a survey of 60 students, 18 travel by bus, 14 by bike, 9 walk, 6 by car and 13 by metro. Give the percentage and pie-chart angle for each.</summary>

Percent = $`f/60 \times 100`$, angle = $`f/60 \times 360^\circ`$.

| Mode | $`f`$ | Percent | Angle |
|---|:-:|:-:|:-:|
| Bus | 18 | 30.0 % | 108° |
| Bike | 14 | 23.3 % | 84° |
| Walk | 9 | 15.0 % | 54° |
| Car | 6 | 10.0 % | 36° |
| Metro | 13 | 21.7 % | 78° |

Check: angles $`108+84+54+36+78 = 360^\circ`$ ✓. A bar graph (not a histogram) is the right chart because the variable is categorical.

</details>

<details><summary>P4 🟡 Marks of 20 students: 42, 55, 61, 48, 73, 66, 59, 81, 52, 47, 69, 75, 58, 63, 44, 90, 57, 62, 71, 54. Build a grouped table with classes 40–50, 50–60, …, 90–100 (lower limit included), with relative, less-than and more-than cumulative frequencies.</summary>

Sorted: 42, 44, 47, 48 | 52, 54, 55, 57, 58, 59 | 61, 62, 63, 66, 69 | 71, 73, 75 | 81 | 90.

| Class | $`f`$ | Relative | Less-than CF | More-than CF |
|:-:|:-:|:-:|:-:|:-:|
| 40–50 | 4 | 0.20 | 4 | 20 |
| 50–60 | 6 | 0.30 | 10 | 16 |
| 60–70 | 5 | 0.25 | 15 | 10 |
| 70–80 | 3 | 0.15 | 18 | 5 |
| 80–90 | 1 | 0.05 | 19 | 2 |
| 90–100 | 1 | 0.05 | 20 | 1 |

Checks: frequencies sum to 20 ✓; for each row, previous less-than CF + this more-than CF = 20 (e.g. 10 + 10 for 60–70) ✓.

```python
import pandas as pd
m = pd.Series([42, 55, 61, 48, 73, 66, 59, 81, 52, 47, 69, 75, 58, 63, 44, 90, 57, 62, 71, 54])
f = pd.cut(m, [40, 50, 60, 70, 80, 90, 100], right=False).value_counts().sort_index()
print(f.tolist(), f.cumsum().tolist(), f[::-1].cumsum()[::-1].tolist())
# [4, 6, 5, 3, 1, 1] [4, 10, 15, 18, 19, 20] [20, 16, 10, 5, 2, 1]
```

</details>

<details><summary>P5 🟢 Class frequencies are 3, 7, 12, 8 (four classes in increasing order). Write the less-than and more-than cumulative frequencies.</summary>

$`n = 30`$. Less-than: 3, 3+7 = 10, 10+12 = 22, 22+8 = 30. More-than (from the bottom): 30, 27, 20, 8. Check: the less-than column ends at 30 and the more-than column starts at 30 ✓.

</details>

<details><summary>P6 🟢 Find the mean, median, mode and range of 12, 15, 11, 15, 18, 20, 15, 14.</summary>

* Sum $`= 12+15+11+15+18+20+15+14 = 120`$, so mean $`= 120/8 = 15`$.
* Sorted: 11, 12, 14, **15, 15**, 15, 18, 20. $`n = 8`$, middle positions 4 and 5: median $`= (15+15)/2 = 15`$.
* 15 occurs three times: mode $`= 15`$.
* Range $`= 20 - 11 = 9`$.

All three averages coincide, so the data is close to symmetric around 15.

</details>

<details><summary>P7 🟡 Grouped data: classes 10–20, 20–30, 30–40, 40–50, 50–60 with frequencies 4, 10, 16, 6, 4. Estimate the mean, median, mode and SD.</summary>

$`n = 40`$; class marks 15, 25, 35, 45, 55.

* $`\sum f x = 60 + 250 + 560 + 270 + 220 = 1360`$, mean $`= 1360/40 = 34`$.
* CF: 4, 14, 30, 36, 40. $`n/2 = 20`$, first CF ≥ 20 is 30, so the median class is 30–40 ($`L = 30`$, CF before = 14, $`f = 16`$, $`h = 10`$): median $`= 30 + \frac{20 - 14}{16} \times 10 = 30 + 3.75 = 33.75`$.
* Modal class 30–40 ($`f_1 = 16`$, $`f_0 = 10`$, $`f_2 = 6`$): mode $`= 30 + \frac{16-10}{32-10-6} \times 10 = 30 + \frac{6}{16} \times 10 = 33.75`$.
* $`\sum f x^2 = 4(225) + 10(625) + 16(1225) + 6(2025) + 4(3025) = 900 + 6250 + 19600 + 12150 + 12100 = 51000`$. Variance $`= 51000/40 - 34^2 = 1275 - 1156 = 119`$, SD $`= \sqrt{119} = 10.91`$.

```python
import numpy as np
edges = np.array([10, 20, 30, 40, 50, 60]); f = np.array([4, 10, 16, 6, 4])
mids = (edges[:-1] + edges[1:]) / 2; n = f.sum(); mean = (f * mids).sum() / n
print(mean, (f * mids**2).sum() / n - mean**2, round(np.sqrt((f * mids**2).sum() / n - mean**2), 4))
# 34.0 119.0 10.9087
```

</details>

<details><summary>P8 🟢 Compute the population and sample variance and SD of 2, 4, 4, 4, 5, 5, 7, 9.</summary>

Mean $`= 40/8 = 5`$. Deviations: −3, −1, −1, −1, 0, 0, 2, 4. Squares: 9, 1, 1, 1, 0, 0, 4, 16, sum 32.

* Population: $`\sigma^2 = 32/8 = 4`$, $`\sigma = 2`$.
* Sample: $`s^2 = 32/7 = 4.571`$, $`s = 2.138`$.

`np.std(x)` gives 2.0 and `pd.Series(x).std()` gives 2.138.

</details>

<details><summary>P9 🟡 Machine X fills 500 ml bottles with mean 500 ml and SD 4 ml. Machine Y fills 250 ml bottles with mean 250 ml and SD 3 ml. Which machine is more consistent?</summary>

$`\text{CV}_X = 4/500 \times 100 = 0.8\%`$; $`\text{CV}_Y = 3/250 \times 100 = 1.2\%`$. Machine X is more consistent relative to what it fills, even though its SD (4 ml) is larger than Y's (3 ml). Comparing raw SDs would give the wrong answer because the two machines work on different scales.

</details>

<details><summary>P10 🟢 A dataset has CV 20 % and SD 8. What is its mean?</summary>

$`\bar{x} = \sigma / \text{CV} \times 100 = 8 / 20 \times 100 = 40`$. Check: $`8/40 = 0.20`$ ✓.

</details>

<details><summary>P11 🟡 For 3, 5, 7, 8, 9, 11, 13, 15, 40 find Q1, Q3, the IQR and any outliers (1.5 × IQR rule, NumPy's linear method).</summary>

$`n = 9`$, positions 0–8. $`Q_1`$: position $`8 \times 0.25 = 2`$ → 7. Median: position 4 → 9. $`Q_3`$: position 6 → 13. IQR $`= 13 - 7 = 6`$. Fences: $`7 - 9 = -2`$ and $`13 + 9 = 22`$. Only **40** is outside, so it is the outlier.

```python
import numpy as np
x = np.array([3, 5, 7, 8, 9, 11, 13, 15, 40])
print(np.percentile(x, [25, 50, 75]))   # [ 7.  9. 13.]
```

</details>

<details><summary>P12 🟢 Arjun scored 78 in Chemistry (class mean 65, SD 5) and 85 in Biology (class mean 70, SD 10). In which subject did he do better relative to his class?</summary>

$`z_{\text{Chem}} = (78-65)/5 = 13/5 = 2.6`$, $`z_{\text{Bio}} = (85-70)/10 = 15/10 = 1.5`$. Chemistry: 2.6 SDs above the class average versus 1.5 SDs, even though the raw Biology mark is higher.

</details>

<details><summary>P13 🟡 Bulb lifetimes are normal with mean 800 hours and SD 40 hours. What percentage last between 720 and 880 hours? Less than 740 hours?</summary>

720 and 880 are $`800 \pm 2 \times 40`$, i.e. $`\mu \pm 2\sigma`$, so about 95 % (exactly 95.45 %). Less than 740: $`z = (740 - 800)/40 = -1.5`$, `norm.cdf(-1.5)` = 0.0668, about 6.7 %.

```python
from scipy.stats import norm
print(round(norm.cdf(880, 800, 40) - norm.cdf(720, 800, 40), 4), round(norm.cdf(740, 800, 40), 4))
# 0.9545 0.0668
```

</details>

<details><summary>P14 🟡 Adult heights in a town are roughly normal with mean 165 cm and SD 7 cm. Using the empirical rule, what fraction is taller than 179 cm? Compare with the exact value.</summary>

$`179 = 165 + 2 \times 7`$, so $`z = 2`$. 95 % lie within ±2 SD, so 5 % lie outside, split equally: about **2.5 %** above 179 cm. Exactly: $`1 - \texttt{norm.cdf}(2) = 0.0228`$, i.e. 2.28 % (the rule's 95 % is really 95.45 %).

</details>

<details><summary>P15 🟡 A dataset has mean 52, median 48 and SD 12. Compute Pearson's second skewness coefficient and describe the shape.</summary>

$`\text{Sk}_2 = 3(52 - 48)/12 = 12/12 = 1.0`$. Positive and fairly large: right-skewed (mean pulled above the median by a long right tail).

</details>

<details><summary>P16 🟢 (MCQ) The excess kurtosis reported by `scipy.stats.kurtosis` for perfectly normal data is: (a) 3 (b) 1 (c) 0 (d) −1.2</summary>

**(c) 0.** SciPy uses Fisher's definition (kurtosis − 3). Pearson's kurtosis would be 3; −1.2 is the excess kurtosis of a uniform distribution.

</details>

<details><summary>P17 🟡 Compute Pearson's r by hand for x = 1, 2, 3, 4, 5 and y = 2, 4, 5, 4, 5.</summary>

$`\bar{x} = 3`$, $`\bar{y} = 20/5 = 4`$.

| $`d_x`$ | $`d_y`$ | $`d_x d_y`$ | $`d_x^2`$ | $`d_y^2`$ |
|:-:|:-:|:-:|:-:|:-:|
| −2 | −2 | 4 | 4 | 4 |
| −1 | 0 | 0 | 1 | 0 |
| 0 | 1 | 0 | 0 | 1 |
| 1 | 0 | 0 | 1 | 0 |
| 2 | 1 | 2 | 4 | 1 |
| | **Sum** | **6** | **10** | **6** |

$`r = 6/\sqrt{10 \times 6} = 6/\sqrt{60} = 6/7.746 = 0.7746`$: a strong positive relationship.

```python
import numpy as np
print(round(np.corrcoef([1, 2, 3, 4, 5], [2, 4, 5, 4, 5])[0, 1], 4))   # 0.7746
```

</details>

<details><summary>P18 🟡 Two judges rank five singers: Judge A 1, 2, 3, 4, 5; Judge B 2, 1, 3, 5, 4. Compute Spearman's ρ.</summary>

$`d = -1, 1, 0, -1, 1`$; $`\sum d^2 = 1+1+0+1+1 = 4`$. $`\rho = 1 - \frac{6 \times 4}{5(25-1)} = 1 - \frac{24}{120} = 0.8`$.

</details>

<details><summary>P19 🟢 (MCQ) A study finds r = 0.85 between the number of books in a home and children's test scores. Which conclusion is justified? (a) buying books raises scores (b) higher scores cause families to buy books (c) the two tend to rise together, cause unknown (d) the relationship is non-linear</summary>

**(c).** A strong positive correlation only says they rise together. A confounder such as parents' education or income may drive both; an experiment would be needed for (a).

</details>

<details><summary>P20 🔴 Every value of a dataset is doubled and then 5 is added. What happens to the mean, median, SD, variance, CV and the correlation with another variable?</summary>

For $`y = 2x + 5`$: mean and median become $`2\bar{x} + 5`$ (and $`2 \times \text{median} + 5`$); SD doubles (adding 5 shifts every value equally, so it does not change the spread); variance multiplies by 4; the CV changes because the mean changed by more than a scale factor; $`r`$ with any other variable is unchanged (positive rescaling and shifting do not affect $`r`$). Example: 4, 8, 6, 5, 3, 7, 9, 6 has mean 6, SD 2, CV 33.3 %; after the transformation mean 17, SD 4, CV 23.5 %.

</details>

<details><summary>P21 🟡 Section A (30 students) has mean 60; section B (20 students) has mean 70. What is the combined mean? Why is it not 65?</summary>

Combined mean $`= \frac{30 \times 60 + 20 \times 70}{50} = \frac{1800 + 1400}{50} = 64`$. It is a weighted mean: section A has more students, so it pulls the combined mean towards 60. The simple average of the two means (65) would only be right for equal-sized sections.

</details>

<details><summary>P22 🔴 A moderately skewed distribution has mean 40 and median 38. Estimate the mode, and say which way it is skewed.</summary>

Mode $`\approx 3 \times 38 - 2 \times 40 = 114 - 80 = 34`$. Order mode (34) < median (38) < mean (40): right-skewed.

</details>

<details><summary>P23 🟡 (Coding) Write a function `freq_table(series, bins=None)` that returns a DataFrame with frequency, relative frequency, less-than CF and more-than CF, for both ungrouped (bins=None) and grouped data.</summary>

```python
import pandas as pd

def freq_table(series, bins=None):
    s = pd.Series(series)
    if bins is not None:
        s = pd.cut(s, bins=bins, right=False)          # grouped: [lower, upper)
    f = s.value_counts().sort_index()
    return pd.DataFrame({"frequency": f,
                         "relative": (f / f.sum()).round(4),
                         "less_than_cf": f.cumsum(),
                         "more_than_cf": f[::-1].cumsum()[::-1]})

print(freq_table([2, 3, 1, 4, 2, 2, 3, 1, 4, 4, 4, 2, 2, 2]))
temps = [22, 23, 21, 27, 20, 25, 20, 24, 23, 27, 37, 25, 34, 32, 26,
         29, 29, 38, 34, 29, 23, 31, 20, 29, 22]
print(freq_table(temps, bins=[20, 25, 30, 35, 40]))
#           frequency  relative  less_than_cf  more_than_cf
# [20, 25)         10      0.40            10            25
# [25, 30)          9      0.36            19            15
# [30, 35)          4      0.16            23             6
# [35, 40)          2      0.08            25             2
```

Checks built into the output: `less_than_cf` ends at $`n`$, `more_than_cf` starts at $`n`$.

</details>

<details><summary>P24 🟡 (Coding) For a DataFrame with numeric columns, print for each column the mean, median, sample SD, CV, skewness, excess kurtosis and the number of 1.5 × IQR outliers.</summary>

```python
import numpy as np
import pandas as pd

def describe_plus(df):
    rows = {}
    for c in df.select_dtypes("number"):
        x = df[c].dropna()
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        rows[c] = {"mean": x.mean(), "median": x.median(), "sd": x.std(),          # ddof=1
                   "cv_%": x.std() / x.mean() * 100, "skew": x.skew(), "ex_kurt": x.kurt(),
                   "n_outliers": int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())}
    return pd.DataFrame(rows).T.round(3)

demo = pd.DataFrame({"salary": [25, 28, 30, 30, 32, 35, 250],
                     "hours": [4, 8, 6, 5, 3, 7, 9]})
print(describe_plus(demo))
#           mean  median     sd     cv_%   skew  ex_kurt  n_outliers
# salary  61.429    30.0  83.21  135.459  2.638    6.969         1.0
# hours    6.000     6.0   2.16   36.004  0.000   -1.200         0.0
```

The salary column is flagged by everything at once: mean far above the median, CV 135 %, skew 2.6, one outlier.

</details>

<details><summary>P25 🔴 (Coding) Show numerically that a single outlier can turn a strong positive Pearson correlation negative while Spearman stays positive.</summary>

```python
import numpy as np
from scipy import stats
a = np.arange(1, 11)
b = np.array([2, 1, 4, 3, 6, 5, 8, 7, 10, 9])
print(round(stats.pearsonr(a, b).statistic, 4), round(stats.spearmanr(a, b).statistic, 4))
b[-1] = -40
print(round(stats.pearsonr(a, b).statistic, 4), round(stats.spearmanr(a, b).statistic, 4))
# 0.9394 0.9394
# -0.3611 0.4061
```

Pearson uses the actual distances, so −40 (49 units below where it "should" be) dominates the sum of products. Spearman only sees that the last point moved from rank 9 to rank 1.

</details>

---

## 14. 🧾 Cheat Sheet

### Commands

| Task | Code |
|---|---|
| ungrouped frequency table | `s.value_counts().sort_index()` |
| relative frequencies | `s.value_counts(normalize=True).sort_index()` |
| grouped table | `pd.cut(s, bins=edges, right=False).value_counts().sort_index()` |
| less-than / more-than CF | `f.cumsum()` / `f[::-1].cumsum()[::-1]` |
| bin edges by rule | `np.histogram_bin_edges(x, bins="sturges")` |
| histogram (raw data) | `plt.hist(x, bins=10)`; add `density=True` for a density scale |
| histogram (from table) | `plt.bar(left_edges, f, width=h, align="edge")` |
| frequency polygon | `plt.plot(class_marks, f, "-o")` |
| pie chart | `plt.pie(f, labels=..., autopct="%.1f%%")` |
| mean / median | `s.mean()`, `s.median()`; `np.mean(x)`, `np.median(x)` |
| all modes | `s.mode()` (a Series; may hold several values) |
| weighted mean | `np.average(x, weights=f)` |
| variance / SD (sample) | `s.var()`, `s.std()`, or `np.var(x, ddof=1)`, `np.std(x, ddof=1)` |
| variance / SD (population) | `np.var(x)`, `np.std(x)`, or `s.std(ddof=0)` |
| range | `x.max() - x.min()` or `np.ptp(x)` |
| quartiles / IQR | `np.percentile(x, [25, 50, 75])`, `s.quantile([.25, .75])`, `scipy.stats.iqr(x)` |
| summary of every column | `df.describe()` |
| box plot | `plt.boxplot(x)` or `df.boxplot()` |
| z-scores | `scipy.stats.zscore(x)` (ddof=0) or `(s - s.mean()) / s.std()` |
| normal areas | `norm.cdf(x, mu, sigma)`, `norm.ppf(p)`, `norm.pdf(x, mu, sigma)` |
| random normal data | `np.random.default_rng(seed).normal(mu, sigma, n)` |
| skewness | `scipy.stats.skew(x)` (biased), `s.skew()` (corrected) |
| excess kurtosis | `scipy.stats.kurtosis(x)` (biased), `s.kurt()` (corrected) |
| Pearson r | `np.corrcoef(x, y)[0, 1]`, `scipy.stats.pearsonr(x, y)`, `s1.corr(s2)` |
| Spearman ρ | `scipy.stats.spearmanr(x, y)`, `s1.corr(s2, method="spearman")` |
| correlation matrix | `df.corr()`, `df.corr(method="spearman")`, `df.corr(method="kendall")` |
| heatmap | `sns.heatmap(df.corr(), annot=True, vmin=-1, vmax=1, cmap="RdBu_r")` |
| covariance | `np.cov(x, y)[0, 1]`, `df.cov()` (both ddof=1) |

### Formulas

| Quantity | Formula |
|---|---|
| relative frequency | $`f_i / n`$ |
| class mark | $`(\text{lower} + \text{upper})/2`$ |
| mean | $`\bar{x} = \frac{1}{n}\sum x_i`$; from a table $`\frac{\sum f_i x_i}{\sum f_i}`$ |
| grouped median | $`L + \frac{n/2 - \text{CF}}{f} \times h`$ |
| grouped mode | $`L + \frac{f_1 - f_0}{2f_1 - f_0 - f_2} \times h`$ |
| empirical relation | $`\text{Mode} \approx 3\,\text{Median} - 2\,\text{Mean}`$ |
| population variance | $`\sigma^2 = \frac{1}{N}\sum (x_i - \mu)^2 = \frac{1}{N}\sum x_i^2 - \mu^2`$ |
| sample variance | $`s^2 = \frac{1}{n-1}\sum (x_i - \bar{x})^2`$ |
| grouped variance | $`\frac{\sum f_i x_i^2}{n} - \bar{x}^2`$ |
| coefficient of variation | $`\text{CV} = \frac{\sigma}{\bar{x}} \times 100\%`$ |
| IQR and fences | $`Q_3 - Q_1`$; $`Q_1 - 1.5\,\text{IQR}`$, $`Q_3 + 1.5\,\text{IQR}`$ |
| normal pdf | $`\frac{1}{\sigma\sqrt{2\pi}} e^{-(x-\mu)^2/(2\sigma^2)}`$ |
| z-score | $`z = (x - \mu)/\sigma`$ |
| empirical rule | 68.27 %, 95.45 %, 99.73 % within 1, 2, 3 σ |
| skewness | $`g_1 = m_3 / m_2^{3/2}`$; Pearson $`3(\bar{x} - \text{median})/s`$ |
| excess kurtosis | $`m_4 / m_2^2 - 3`$ |
| covariance | $`s_{xy} = \frac{1}{n-1}\sum (x_i - \bar{x})(y_i - \bar{y})`$ |
| Pearson r | $`\frac{\sum d_x d_y}{\sqrt{\sum d_x^2 \sum d_y^2}} = \frac{s_{xy}}{s_x s_y}`$ |
| Spearman ρ (no ties) | $`1 - \frac{6\sum d_i^2}{n(n^2-1)}`$ |

---

## 15. 📚 Go Deeper

* StatQuest, ["Histograms, Clearly Explained"](https://www.youtube.com/watch?v=qBigTkBLU6g): how bin choice changes what a histogram shows.
* StatQuest, ["Calculating the Mean, Variance and Standard Deviation, Clearly Explained!!!"](https://www.youtube.com/watch?v=SzZ6GpcfoQY): population vs sample, and why n − 1.
* StatQuest, ["The Normal Distribution, Clearly Explained!!!"](https://www.youtube.com/watch?v=rzFX5NWojp0).
* StatQuest, ["Pearson's Correlation, Clearly Explained!!!"](https://www.youtube.com/watch?v=xZ_z8KWkhXE).
* Khan Academy, [Summarizing quantitative data](https://www.khanacademy.org/math/statistics-probability/summarizing-quantitative-data): mean, median, IQR, box plots, SD with exercises.
* Diez, Çetinkaya-Rundel, Barr, [*OpenIntro Statistics*](https://www.openintro.org/book/os/) (free textbook): chapter 2 covers exactly the topics of this note.
* [Seeing Theory](https://seeing-theory.brown.edu/) (Brown University): interactive visual introduction to probability and distributions.
* NIST/SEMATECH e-Handbook, [Measures of skewness and kurtosis](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35b.htm).
* Tyler Vigen, [Spurious Correlations](https://www.tylervigen.com/spurious-correlations): real datasets with very high correlations and no causal link.
* [Anscombe's quartet](https://en.wikipedia.org/wiki/Anscombe%27s_quartet): same summary statistics, different pictures.
* API references: [`Series.value_counts`](https://pandas.pydata.org/docs/reference/api/pandas.Series.value_counts.html), [`pandas.cut`](https://pandas.pydata.org/docs/reference/api/pandas.cut.html), [`DataFrame.corr`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html), [`numpy.percentile`](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html), [`scipy.stats.norm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html), [`scipy.stats.skew`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.skew.html), [`scipy.stats.kurtosis`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kurtosis.html), [`scipy.stats.spearmanr`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html).

---

## Appendix: Errors in the Class Material

- **Title "Frequency distributors".** The topic is frequency **distributions**.
- **Grouped example (33 values, classes 10–20 … 50–60): the 30–40 class is given frequency 12.** Only 11 values fall in 30–40 (31, 32, 35, 35, 36, 37, 37, 38, 38, 39, 39); with 12 the frequencies add up to 34, not 33. The correct table is 5, 8, 11, 6, 3.
- **Relative-frequency example (46 scores): 5/46 = 0.10, 15/46 = 0.32, 10/46 = 0.21.** Rounded correctly to two decimals these are 0.11, 0.33 and 0.22 (5/46 = 0.1087, 15/46 = 0.3261, 10/46 = 0.2174). As given, the column adds up to 0.97.
- **"Less than type: we sum all the frequencies before the current interval. More than type: we sum all the frequencies after the current interval."** Both include the current interval: the less-than CF is the current class plus all classes before it, and the more-than CF is the current class plus all classes after it (§2.5).
- **Cumulative table for the 25 T-20 innings, columns headed "Cumm Freq".** The entries (4/25 = 0.16, 9/25 = 0.36, …) are cumulative **relative** frequencies; the cumulative frequencies are 4, 9, 12, 16, 25. The more-than column (21/25, 16/25, 13/25, 9/25, 0) counts only the classes after each row, so it is shifted by one class; the standard more-than CF (runs ≥ lower limit) is 25, 21, 16, 13, 9.
- **The same innings table relabelled as 0–20, 20–40, 40–60 … with the counts unchanged (4, 5, 3, 4, 9).** Those counts need the inclusive classes 0–20, 21–40, …; under the usual "lower limit included" rule for 0–20, 20–40, the innings of exactly 20 moves to the second class, giving 3, 6, 3, 4, 9. The class limits must state which side a boundary value goes to.
- **"Frequency (f) = Number of times a value occurs / Total number of observations".** That is the **relative** frequency. The frequency is the count itself (§2.1, §2.4).
- **Example histogram and frequency polygon of 'Random Data' with y-axis labelled "Frequency".** The plotted heights (about 0.000–0.027) are densities from `density=True`, not counts; the axis should read "Density" (§3.6).
- **List of curve types names "Log-Normal Distribution", while the matching example picture is a "Power-Law Distribution (Pareto)".** These are different distributions. Both are right-skewed, but a log-normal curve rises from zero to a peak before its tail, while a Pareto curve is highest at its minimum value and has a much heavier tail (§4.2).
- **Mode computed as `series.mode().iloc[0]` on 10, 15, 12, 10, 20, 15, 18, 10, 12, 15, printing "Mode: 10".** The data is bimodal: 10 and 15 both occur three times. `.iloc[0]` silently drops 15; print `series.mode().tolist()` (§5.3).

---

⬅️ Previous: [04 · Data Visualization](04-Data-Visualization.md) · [🏠 README](README.md) · Next: [06 · Linear Regression and Gradient Descent](06-Linear-Regression-and-Gradient-Descent.md) ➡️
