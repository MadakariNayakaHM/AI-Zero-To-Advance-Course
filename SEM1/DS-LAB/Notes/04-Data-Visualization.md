# 04 · Data Visualization: Matplotlib, Seaborn and Plotly

> **Course:** Data Analytics Laboratory · Dept. of DS & AI · IIIT Dharwad
>
> **Topic:** Turning tables into pictures with Python: the Matplotlib figure/axes model, line, scatter, bar, pie, histogram, KDE, box, violin, heat-map and pair plots, subplots, labels, legends, colours, saving, interactive Plotly charts, and how to choose the right chart.
>
> **Figures/Code:** figures are made by [`code/figures_04.py`](code/figures_04.py); every snippet and number is run in [`code/04_data_visualization_deep_dive.ipynb`](code/04_data_visualization_deep_dive.ipynb) (Matplotlib 3.11, Seaborn 0.13.2, Plotly 6.7, pandas 3.0).
>
> **Difficulty tags:** 🟢 core · 🟡 needs practice / exam-standard · 🔴 advanced / beyond the syllabus

---

## 📌 Table of Contents

1. [Big Picture: Why Draw the Data?](#1-big-picture-why-draw-the-data)
2. [Setting Up: Three Libraries, One Job](#2-setting-up-three-libraries-one-job-)
3. [Anatomy of a Matplotlib Figure](#3-anatomy-of-a-matplotlib-figure-)
4. [Line Plots](#4-line-plots-)
5. [Labels, Titles, Legends, Ticks and Annotations](#5-labels-titles-legends-ticks-and-annotations-)
6. [Scatter Plots and Regression Lines](#6-scatter-plots-and-regression-lines-)
7. [Bar Charts](#7-bar-charts-)
8. [Pie Charts](#8-pie-charts-)
9. [Histograms](#9-histograms-)
10. [Kernel Density Estimates (KDE)](#10-kernel-density-estimates-kde-)
11. [Box Plots](#11-box-plots-)
12. [Violin, Strip and Swarm Plots](#12-violin-strip-and-swarm-plots-)
13. [Heat Maps and Correlation Matrices](#13-heat-maps-and-correlation-matrices-)
14. [Pair Plots](#14-pair-plots-)
15. [Subplots: Many Charts in One Figure](#15-subplots-many-charts-in-one-figure-)
16. [Colours, Colormaps and Styles](#16-colours-colormaps-and-styles-)
17. [Saving Figures](#17-saving-figures-)
18. [Interactive Charts with Plotly](#18-interactive-charts-with-plotly-)
19. [Quick Plots Straight from Pandas](#19-quick-plots-straight-from-pandas-)
20. [Choosing the Right Chart](#20-choosing-the-right-chart-)
21. [Common Confusions](#21-️-common-confusions)
22. [Exam / Viva Questions](#22--exam--viva-questions)
23. [Practice Problems](#23--practice-problems)
24. [Cheat Sheet](#24--cheat-sheet)
25. [Go Deeper](#25--go-deeper)
26. [Appendix: Errors in the Class Material](#appendix-errors-in-the-class-material)

---

## 1. Big Picture: Why Draw the Data?

> **A table tells you the numbers. A picture tells you the shape.** Your eyes find trends, clusters, gaps and odd points in a chart in under a second; in a table of 500 rows they may never find them.

**Everyday analogy.** A railway timetable lists every train as text. A route map shows the same information as lines and dots. To *look up* one train you use the timetable; to *understand* the network you use the map. Data visualisation is drawing the map of your data.

**The classic proof: Anscombe's quartet.** In 1973 the statistician Francis Anscombe built four small data sets of 11 (x, y) pairs each. Their summary numbers are (almost exactly) the same:

| Summary | Set 1 | Set 2 | Set 3 | Set 4 |
|---|---|---|---|---|
| mean of x | 9.0 | 9.0 | 9.0 | 9.0 |
| mean of y | 7.50 | 7.50 | 7.50 | 7.50 |
| variance of x | 11.0 | 11.0 | 11.0 | 11.0 |
| variance of y | 4.13 | 4.13 | 4.12 | 4.12 |
| correlation r | 0.816 | 0.816 | 0.816 | 0.817 |
| best straight line | y = 3.00 + 0.50x | y = 3.00 + 0.50x | y = 3.00 + 0.50x | y = 3.00 + 0.50x |

Judged by numbers alone they are identical. Drawn, they are four completely different stories:

![Anscombe's quartet: four scatter plots with the same summary statistics but different shapes](images/04_anscombe.png)

* **Set 1:** a genuine straight-line trend with noise. The line is a fair summary.
* **Set 2:** a smooth curve. A straight line is the wrong model.
* **Set 3:** a perfect line spoiled by **one outlier** that tilts the fitted line.
* **Set 4:** no relationship at all; **one extreme point** creates the whole "correlation".

> 💡 **Rule:** always plot the data before trusting a summary number or fitting a model. Visualisation is the first step of every analysis, not decoration at the end.

**Where visualisation is used.** Exploratory data analysis (finding problems and patterns before modelling, as in [Note 03](03-Feature-Engineering.md)), checking model results (residual plots, learning curves), dashboards for managers, and figures in reports and papers.

---

## 2. Setting Up: Three Libraries, One Job 🟢

**Analogy.** Think of three ways to get a cake. **Matplotlib** is baking from raw flour, eggs and sugar: slow, but you control every detail. **Seaborn** is a cake mix: built *from the same ingredients*, it gets a good-looking result in one step. **Plotly** is a cake with a moving, touchable decoration: the reader can poke it (hover, zoom, hide parts).

| Library | What it is | Strength | Weakness |
|---|---|---|---|
| **Matplotlib** | the base plotting library of Python (since 2003) | full control over every element; any chart type; output to PNG, PDF, SVG | many lines of code for a polished chart |
| **Seaborn** | a layer *on top of* Matplotlib, designed for pandas DataFrames and statistics | one call does grouping, colouring, legends and statistics (means, error bars, KDE, regression lines) | fewer chart types; very unusual layouts still need Matplotlib calls |
| **Plotly** (Plotly Express) | a separate library that draws charts in a web browser with JavaScript | interactive: hover tooltips, zoom, pan, click legend items to hide groups; good for dashboards | static images for reports need an extra package (`kaleido`); interactive output does not show on GitHub |

Because Seaborn draws onto Matplotlib, **every Matplotlib command (titles, limits, saving) also works on a Seaborn chart.** Plotly is a different system with its own commands.

**Installing and importing.** The standard short names (aliases) are used everywhere, in documentation and in answers on the web:

```python
# pip install matplotlib seaborn plotly      (run once in a terminal)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt     # pyplot = the plotting part of Matplotlib
import seaborn as sns
import plotly.express as px         # Plotly's high-level interface
```

**Where charts appear.** In a Jupyter notebook a Matplotlib chart appears below the cell automatically. In a plain `.py` script it appears only when `plt.show()` is called, which opens a window and **pauses the script until the window is closed**. A Plotly chart appears in the notebook with `fig.show()`; in a script, `fig.show()` opens it in the web browser.

**Data used in this note.** Besides tiny hand-made examples, two data sets are used. Run this block once; later snippets that use `iris` or `sales` assume it has been run.

```python
import pandas as pd
from sklearn.datasets import load_iris

# Iris: 150 flowers, 4 measurements in cm, 3 species (50 each); ships with scikit-learn, no download
iris = load_iris(as_frame=True).frame
iris.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
iris["species"] = iris["species"].map({0: "setosa", 1: "versicolor", 2: "virginica"})

# Monthly units sold (thousands) by three shops: a small made-up table
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
sales = pd.DataFrame({"Store A": [20, 22, 25, 27, 30, 34, 38, 37, 33, 29, 26, 24],
                      "Store B": [15, 16, 18, 21, 22, 23, 25, 26, 25, 24, 23, 22],
                      "Store C": [30, 28, 26, 24, 22, 20, 19, 18, 20, 23, 27, 31]}, index=months)
print(iris.shape, sales.shape)     # (150, 5) (12, 3)
```

> **Seaborn's example data.** `sns.load_dataset("tips")` and `sns.load_dataset("flights")` download small practice tables from the internet the first time (then keep a copy in `~/.cache/seaborn`). They fail on a machine with no internet. `px.data.tips()` and `px.data.iris()` ship *inside* Plotly and always work offline.

---

## 3. Anatomy of a Matplotlib Figure 🟢

**Analogy.** A **Figure** is a sheet of paper (or a picture frame). An **Axes** is one chart glued onto that sheet: a box with an x-axis, a y-axis and the data drawn inside. One sheet can hold one chart or a grid of several. Everything you can see (a line, a bar, a piece of text) is an **Artist**, a drawable object.

![Annotated line chart showing the figure, axes, title, legend, markers, grid and labels](images/04_anatomy.png)

| Term | Meaning | Created or changed by |
|---|---|---|
| **Figure** | the whole canvas; has a size in inches (`figsize`) and a resolution (`dpi`) | `plt.figure()`, `plt.subplots()` |
| **Axes** | one plotting area with its own x-axis, y-axis, title and legend. Note the spelling: one *Axes* is one chart, not two axis lines | `plt.subplots()`, `fig.add_subplot()` |
| **Axis** | one number line (the x-axis or the y-axis) with its ticks and tick labels | `ax.set_xlim()`, `ax.set_xticks()` |
| **Artist** | anything drawn: lines, markers, bars, text, legend | every plotting call returns Artists |

### Two ways to write Matplotlib code

Matplotlib offers two coding styles that produce the same picture.

1. **The pyplot (state-based) style.** You call functions on `plt` and Matplotlib draws on "the current Axes", the one most recently used. Short and quick for one chart.
2. **The object-oriented (OO) style.** You ask for the Figure and Axes objects by name, then call methods on them. Clear and safe when there are several charts.

```python
import matplotlib.pyplot as plt
x = [1, 2, 3, 4, 5]
y = [10, 15, 7, 12, 9]

# Style 1: pyplot (acts on the "current" Axes)
plt.figure(figsize=(6, 4))
plt.plot(x, y, marker="o")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.title("Simple Line Plot")
plt.show()

# Style 2: object-oriented (names the Figure and the Axes)
fig, ax = plt.subplots(figsize=(6, 4))   # one Figure holding one Axes
ax.plot(x, y, marker="o")
ax.set_xlabel("X-axis")                  # note: set_xlabel, not xlabel
ax.set_ylabel("Y-axis")
ax.set_title("Simple Line Plot")
plt.show()
```

The names change slightly between styles: `plt.xlabel` ↔ `ax.set_xlabel`, `plt.title` ↔ `ax.set_title`, `plt.xlim` ↔ `ax.set_xlim`. Plotting calls keep their names (`plt.plot` ↔ `ax.plot`, `plt.bar` ↔ `ax.bar`).

> 💡 **Which style to use?** pyplot for a quick single chart; OO as soon as there is more than one chart (§15) or when writing a function that draws. This note uses the OO style from here on.

**`figsize` and `dpi`.** `figsize=(width, height)` is in **inches**. `dpi` is **dots per inch**, the number of pixels per inch. So the image size in pixels is

```math
\text{pixels wide} = \text{width in inches} \times \text{dpi}, \qquad \text{pixels high} = \text{height in inches} \times \text{dpi}
```

*Worked example.* `figsize=(8, 5)` saved at `dpi=150`: width = 8 × 150 = **1200 px**, height = 5 × 150 = **750 px**. The default figure is 6.4 × 4.8 inches at 100 dpi, i.e. 640 × 480 px on screen.

---

## 4. Line Plots 🟢

**Analogy.** A heart monitor in a hospital: one reading per moment, joined by a line, so a rise or fall jumps out at once.

**Definition.** A line plot draws points $`(x_1, y_1), (x_2, y_2), \dots, (x_n, y_n)`$ **in order of x** and joins neighbours with straight segments. Here $`x_i`$ is the i-th position on the horizontal axis (often a time) and $`y_i`$ the value measured there. Use it when x has a natural **order** (time, distance, dose), because the joining segments say "this value led to the next one".

**Worked example.** Store A sold 20, 22, 25, 27, 30, 34 thousand units in January to June.

* Month-to-month changes: 22 − 20 = **+2**, 25 − 22 = **+3**, 27 − 25 = **+2**, 30 − 27 = **+3**, 34 − 30 = **+4**. All positive, so the line rises at every step.
* Total rise over the half year: 34 − 20 = **14** thousand, an average of 14 ÷ 5 = **2.8** thousand per month (5 steps between 6 months).
* Over the full year Store A peaks in **July (38)**, while Store C dips to its lowest in **August (18)**: one store sells summer goods, the other winter goods. On the chart this is obvious; in a 12 × 3 table it takes a careful look.

![Left: Store A January to June as one line with values labelled. Right: three stores as three styled lines with a legend](images/04_line.png)

**Matplotlib.** `ax.plot(x, y)` draws one line. Calling it again on the same Axes adds another line. Useful arguments:

| Argument | Meaning | Examples |
|---|---|---|
| `marker` | symbol at each data point | `"o"` circle, `"s"` square, `"^"` triangle, `"x"` cross |
| `linestyle` / `ls` | pattern of the line | `"-"` solid, `"--"` dashed, `":"` dotted, `"-."` dash-dot |
| `color` / `c` | colour | `"red"`, `"tab:blue"`, `"#2a78d6"` (hex code) |
| `linewidth` / `lw` | thickness in points | `2` |
| `label` | text shown in the legend | `"Store A"` |
| `alpha` | transparency from 0 (invisible) to 1 (solid) | `0.5` |

```python
import matplotlib.pyplot as plt
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
store_a = [20, 22, 25, 27, 30, 34]
store_c = [30, 28, 26, 24, 22, 20]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(months, store_a, marker="o", color="tab:blue", label="Store A")
ax.plot(months, store_c, marker="s", ls="--", color="tab:orange", label="Store C")
ax.set_xlabel("Month")
ax.set_ylabel("Units sold (thousands)")
ax.set_title("Monthly sales, Jan–Jun")
ax.legend()
plt.show()
```

### Wide data and long data

Plotting several lines needs the data in one of two shapes. **Wide** data has one column per line (the `sales` table: columns Store A, B, C). **Long** (tidy) data has one row per observation and a column saying which line it belongs to:

| month | store | units |
|---|---|---|
| Jan | Store A | 20 |
| Jan | Store B | 15 |
| Jan | Store C | 30 |
| Feb | Store A | 22 |
| … | … | … |

* Matplotlib likes **wide** data: loop over the columns and call `ax.plot` once per column.
* Seaborn and Plotly like **long** data: give the column names and say which column separates the lines (`hue=` in Seaborn, `color=` in Plotly).
* `df.melt()` turns wide into long; `df.pivot()` turns long into wide.

```python
# assumes the setup block of §2 has been run (sales, months)
import matplotlib.pyplot as plt
import seaborn as sns

# wide -> long
long = sales.rename_axis("month").reset_index().melt(id_vars="month", var_name="store", value_name="units")
print(long.shape)          # (36, 3): 12 months x 3 stores
print(long.head(3))

# long -> wide again
wide = long.pivot(index="month", columns="store", values="units").loc[months]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for store in wide.columns:                                   # Matplotlib: one call per column
    axes[0].plot(wide.index, wide[store], marker="o", label=store)
axes[0].legend(title="Store")
axes[0].set_title("Matplotlib, wide data")
sns.lineplot(data=long, x="month", y="units", hue="store", marker="o", ax=axes[1])   # Seaborn: one call
axes[1].set_title("Seaborn, long data, hue='store'")
plt.show()
```

`pivot` sorts its index alphabetically (Apr, Aug, Dec, …), so `.loc[months]` puts the months back in calendar order.

### Seaborn's lineplot averages repeated x values

If several rows share the same x value, `sns.lineplot` does **not** draw them all. It draws their **mean** and a shaded band showing the 95 % **confidence interval** (a range that is likely to contain the true average; wide band = few or very spread-out values).

*Worked example.* Temperatures recorded twice a day: day 1 → 20 and 24, day 2 → 22 and 26, day 3 → 25 and 29. Seaborn plots the means (20 + 24) ÷ 2 = **22**, (22 + 26) ÷ 2 = **24**, (25 + 29) ÷ 2 = **27**, plus a band around each.

```python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

temps = pd.DataFrame({"day": [1, 1, 2, 2, 3, 3], "temp": [20, 24, 22, 26, 25, 29]})
print(temps.groupby("day")["temp"].mean().tolist())   # [22.0, 24.0, 27.0]
ax = sns.lineplot(data=temps, x="day", y="temp", marker="o")            # mean + 95 % CI band
sns.lineplot(data=temps, x="day", y="temp", errorbar=None, ax=ax)       # errorbar=None: means only, no band
plt.show()
```

**Plotly.** `px.line(long, x="month", y="units", color="store", markers=True)` draws the same chart; hovering shows the exact value. See §18.

**Used for:** stock prices, monthly sales, temperature over a day, training loss per epoch in machine learning.

---

## 5. Labels, Titles, Legends, Ticks and Annotations 🟢

**Analogy.** A map without a legend or a scale is useless even if the drawing is perfect. A chart must say **what** is plotted, in **what units**, and **which line is which**.

The minimum for every chart: a **title**, **axis labels with units**, and a **legend** if there is more than one series (a *series* is one set of related values, e.g. one line).

| Element | OO method | pyplot function | Notes |
|---|---|---|---|
| title | `ax.set_title("…")` | `plt.title` | `loc="left"` aligns left; `fig.suptitle` titles the whole Figure |
| axis labels | `ax.set_xlabel`, `ax.set_ylabel` | `plt.xlabel`, `plt.ylabel` | include units: "Price (INR)" |
| legend | `ax.legend()` | `plt.legend()` | shows the `label=` of each Artist; `loc="upper left"`, `title="Store"`, `bbox_to_anchor=(1.02, 1)` puts it outside the Axes |
| axis range | `ax.set_xlim(a, b)`, `ax.set_ylim(a, b)` | `plt.xlim`, `plt.ylim` | |
| tick positions and labels | `ax.set_xticks(positions, labels)` | `plt.xticks` | `rotation=45` turns long labels |
| grid | `ax.grid(alpha=0.3)` | `plt.grid` | light grid lines help read values |
| log scale | `ax.set_yscale("log")` | `plt.yscale` | equal steps mean equal *ratios* (10, 100, 1000) |
| text at a point | `ax.text(x, y, "…")` | `plt.text` | |
| arrow + text | `ax.annotate("…", xy=(x, y), xytext=(x2, y2), arrowprops={"arrowstyle": "->"})` | `plt.annotate` | `xy` is the point, `xytext` where the text sits |
| reference line | `ax.axhline(y)`, `ax.axvline(x)` | `plt.axhline` | e.g. a target or the mean |
| value labels on bars | `ax.bar_label(bars)` | | `bars` is what `ax.bar` returned |
| fit everything in | `fig.tight_layout()` | `plt.tight_layout()` | stops labels overlapping |

```python
import matplotlib.pyplot as plt
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
store_a = [20, 22, 25, 27, 30, 34, 38, 37, 33, 29, 26, 24]

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(months, store_a, marker="o", label="Store A")
ax.axhline(sum(store_a) / 12, color="grey", ls="--", label="yearly mean")   # mean = 345 / 12 = 28.75
ax.annotate("peak: 38", xy=(6, 38), xytext=(8, 37), arrowprops={"arrowstyle": "->"})
ax.set_title("Store A, monthly sales", loc="left")
ax.set_xlabel("Month")
ax.set_ylabel("Units sold (thousands)")
ax.set_ylim(0, 45)
ax.tick_params(axis="x", rotation=45)
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
fig.tight_layout()
plt.show()
```

In `xy=(6, 38)` the 6 is the **position** of July: text categories on an axis are placed at 0, 1, 2, …, so Jan is 0 and Jul is 6. The yearly mean is (20 + 22 + 25 + 27 + 30 + 34 + 38 + 37 + 33 + 29 + 26 + 24) ÷ 12 = 345 ÷ 12 = **28.75**.

**Seaborn sets labels from column names** (`x="petal_length"` labels the axis "petal_length"). Replace them with `ax.set_xlabel(...)` or `ax.set(xlabel=..., ylabel=..., title=...)`. **Plotly** uses `title=` and `labels={"petal_length": "Petal length (cm)"}` inside the `px` call (§18).

---

## 6. Scatter Plots and Regression Lines 🟢

**Analogy.** Mark every student in a class as a dot: how far right = hours studied, how high = exam score. If the cloud of dots slopes upward, more study goes with higher scores.

**Definition.** A scatter plot draws one point per row at $`(x_i, y_i)`$, with no joining lines, where $`x_i`$ and $`y_i`$ are the values of two numeric columns for row $`i`$. It shows the **relationship** between two numeric variables: its direction (up or down), its form (straight or curved), its strength (tight or loose) and any outliers. A third variable can be shown with **colour** (a category), **size** or **marker shape**.

### Measuring the relationship: Pearson correlation r

The **Pearson correlation coefficient** $`r`$ measures how close the points are to a straight line:

```math
r = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2}\;\sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}}
```

where $`n`$ is the number of points, $`\bar{x}`$ is the mean of the x values and $`\bar{y}`$ the mean of the y values. The value is always between −1 and +1: **+1** means all points lie exactly on a rising line, **0** means no straight-line relationship, **−1** means all points lie exactly on a falling line.

### The least-squares regression line

The **regression line** $`\hat{y} = b_0 + b_1 x`$ is the straight line that best fits the points. Here $`\hat{y}`$ ("y-hat") is the predicted y for a given x, $`b_1`$ is the **slope** (change in y per one unit of x) and $`b_0`$ is the **intercept** (the predicted y at x = 0). "Best" means it makes the **sum of squared vertical distances** from the points to the line as small as possible, which gives

```math
b_1 = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n} (x_i - \bar{x})^2}, \qquad b_0 = \bar{y} - b_1 \bar{x}
```

[Note 06](06-Linear-Regression-and-Gradient-Descent.md) derives these formulas; here they are only what Seaborn's `regplot` draws.

### Worked example: hours studied vs score

Five students: hours x = 1, 2, 3, 4, 5 and scores y = 52, 55, 61, 64, 68.

1. Means: $`\bar{x} = (1+2+3+4+5)/5 = 15/5 = 3`$, $`\bar{y} = (52+55+61+64+68)/5 = 300/5 = 60`$.
2. Deviations from the mean: x − 3 = −2, −1, 0, 1, 2 and y − 60 = −8, −5, 1, 4, 8.
3. Products (x − 3)(y − 60): (−2)(−8) = 16, (−1)(−5) = 5, (0)(1) = 0, (1)(4) = 4, (2)(8) = 16. Sum = 16 + 5 + 0 + 4 + 16 = **41**.
4. Squares of the x deviations: 4, 1, 0, 1, 4. Sum = **10**.
5. Squares of the y deviations: 64, 25, 1, 16, 64. Sum = **170**.
6. Slope $`b_1 = 41/10 = 4.1`$: each extra hour of study goes with **4.1** more marks.
7. Intercept $`b_0 = 60 - 4.1 \times 3 = 60 - 12.3 = 47.7`$. The line is $`\hat{y} = 47.7 + 4.1x`$.
8. Correlation $`r = 41 / (\sqrt{10}\,\sqrt{170}) = 41/\sqrt{1700} = 41/41.231 = 0.994`$: a very strong positive straight-line relationship.

*Sanity check:* the line passes through the point of means: 47.7 + 4.1 × 3 = 60 = $`\bar{y}`$. ✓

![Left: five study-hours points with the fitted line and dotted vertical errors. Right: iris petal length vs width coloured by species with a black regression line and its shaded band](images/04_scatter_regression.png)

The dotted red lines on the left are the vertical errors whose squares the least-squares line minimises.

```python
import numpy as np
import matplotlib.pyplot as plt

hours = np.array([1, 2, 3, 4, 5])
score = np.array([52, 55, 61, 64, 68])
b1, b0 = np.polyfit(hours, score, deg=1)     # fits a degree-1 polynomial = straight line; returns slope first
r = np.corrcoef(hours, score)[0, 1]          # corrcoef returns a 2x2 matrix; [0, 1] is r between the two
print(f"slope {b1:.1f}, intercept {b0:.1f}, r = {r:.3f}")   # slope 4.1, intercept 47.7, r = 0.994

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(hours, score, s=60, label="students")             # s = marker area in points^2
ax.plot(hours, b0 + b1 * hours, color="tab:orange", label=f"y = {b0:.1f} + {b1:.1f}x")
ax.set_xlabel("Hours studied")
ax.set_ylabel("Score")
ax.legend()
plt.show()
```

### Colouring points by a category

Matplotlib's `ax.scatter` has no "colour by this column" option for text categories. Two ways to do it:

```python
# assumes the setup block of §2 has been run (iris)
import matplotlib.pyplot as plt

colors = {"setosa": "tab:blue", "versicolor": "tab:orange", "virginica": "tab:green"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# Way 1: one scatter call per group; each call gets its own label, so the legend is automatic
for species, group in iris.groupby("species"):
    axes[0].scatter(group["petal_length"], group["petal_width"], color=colors[species],
                    label=species, alpha=0.7, edgecolor="white")
axes[0].legend(title="Species")

# Way 2: one call, with a list of colours made by mapping the column (no automatic legend)
axes[1].scatter(iris["petal_length"], iris["petal_width"], c=iris["species"].map(colors), alpha=0.7)

for ax in axes:
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
plt.show()
```

For a **numeric** third variable, `c=` takes the numbers directly and a colormap turns them into colours: `ax.scatter(x, y, c=iris["sepal_length"], cmap="viridis")`, then `fig.colorbar(...)` adds the colour key.

### Seaborn: scatterplot and regplot

`sns.scatterplot` does the grouping itself (`hue=` for colour, `style=` for marker shape, `size=` for point size). `sns.regplot` fits and draws the least-squares line with a shaded **95 % confidence band** (where the true line probably lies). `scatter=False` draws only the line, so it can sit on top of a coloured scatterplot:

```python
# assumes the setup block of §2 has been run (iris)
import seaborn as sns
import matplotlib.pyplot as plt

ax = sns.scatterplot(data=iris, x="petal_length", y="petal_width", hue="species", style="species")
sns.regplot(data=iris, x="petal_length", y="petal_width", scatter=False, color="black", ax=ax)
ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)", title="Petal size, with regression line")
plt.show()
print(round(iris["petal_length"].corr(iris["petal_width"]), 3))     # 0.963
```

`regplot` fits **one** line through all 150 flowers, ignoring the colours. For one line per species use `sns.lmplot(data=iris, x=..., y=..., hue="species")`, a figure-level function (§15).

**Plotly.** `px.scatter(iris, x="petal_length", y="petal_width", color="species", hover_data=["sepal_length"])`: hovering a point shows all four values. Adding `trendline="ols"` draws a regression line but needs the `statsmodels` package installed.

**Used for:** advertising spend vs sales, height vs weight, checking a model's predictions against true values, spotting outliers before modelling.

---

## 7. Bar Charts 🟢

**Analogy.** A row of stacked coins, one pile per category: the tallest pile is the biggest category. Comparing heights from a common baseline is one of the most accurate judgements the eye can make.

**Definition.** A bar chart draws one rectangle per **category**, whose **length** equals a number for that category: a count, a total or an average. The categories are on one axis (in any order you choose), the values on the other, and the value axis **must start at 0**, because the eye compares bar lengths (§20 shows what goes wrong otherwise).

**Bar chart vs histogram.** A bar chart's x-axis holds **separate categories** (Bus, Bike, Walk), so bars have gaps and can be reordered. A histogram's x-axis is a **number line cut into intervals** (§9), so bars touch and their order is fixed.

**Worked example.** 40 students were asked how they come to college: Bus 14, Bike 10, Walk 10, Car 6. Check: 14 + 10 + 10 + 6 = 40. ✓ The bar heights are just these counts. Bus is the most common, with 14 − 10 = 4 more students than the next modes.

![Four bar charts: vertical, horizontal sorted, grouped and stacked](images/04_bar_variants.png)

| Kind | When | Matplotlib |
|---|---|---|
| vertical | few categories, short names | `ax.bar(categories, values)` |
| horizontal | long names or many categories; sort for a ranking | `ax.barh(categories, values)` |
| grouped (side by side) | compare a second variable inside each category | shift each series' x positions |
| stacked | show a total *and* how it splits | `bottom=` the earlier series |

### Grouped and stacked bars by hand

For **grouped** bars with 2 series and bar width w = 0.4, category k sits at x = k (0, 1, 2), series 1 at k − w/2 = k − 0.2 and series 2 at k + w/2 = k + 0.2, so the pair is centred on k. With 3 series and w = 0.25, the offsets are −0.25, 0 and +0.25.

For **stacked** bars, each new series starts where the previous one ended: Store A sold 20 (Q1) and 24 (Q2), so the Q2 piece runs from 20 to 20 + 24 = 44.

```python
import numpy as np
import matplotlib.pyplot as plt

stores = ["Store A", "Store B", "Store C"]
q1 = np.array([20, 30, 25])
q2 = np.array([24, 27, 31])
x = np.arange(len(stores))       # [0, 1, 2]: one position per category
w = 0.4

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(x - w / 2, q1, width=w, label="Q1")
axes[0].bar(x + w / 2, q2, width=w, label="Q2")
axes[0].set_xticks(x, stores)    # put the names back under the groups
axes[0].set_title("Grouped")

axes[1].bar(stores, q1, label="Q1")
bars = axes[1].bar(stores, q2, bottom=q1, label="Q2")   # starts on top of Q1
axes[1].bar_label(bars, labels=q1 + q2)                 # write the totals 44, 57, 56 on top
axes[1].set_title("Stacked")
for ax in axes:
    ax.set_ylabel("Units sold (thousands)")
    ax.legend()
plt.show()
```

### Seaborn: countplot and barplot

* `sns.countplot(data=df, x="col")` **counts the rows** in each category and draws those counts.
* `sns.barplot(data=df, x="cat", y="num")` draws the **mean** of `num` in each category, with a black **error bar** showing the 95 % confidence interval of that mean. Use `estimator="sum"` for totals and `errorbar=None` to remove the error bars.

```python
# assumes the setup block of §2 has been run (iris)
import seaborn as sns
import matplotlib.pyplot as plt

print(iris.groupby("species")["petal_length"].mean().round(3).tolist())   # [1.462, 4.26, 5.552]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.countplot(data=iris, x="species", ax=axes[0])                         # 50, 50, 50
sns.barplot(data=iris, x="species", y="petal_length", hue="species", ax=axes[1])  # means + 95 % CI
axes[1].set_ylabel("Mean petal length (cm)")
plt.show()
```

`hue="species"` on an x that is already species just colours each bar differently; without it Seaborn 0.13 draws all bars in one colour.

**Plotly.** `px.bar(df, x="cat", y="value", color="group", barmode="group")`. Plotly draws **one rectangle per row**, so on raw data with many rows per category it piles them up into a total (§21). Aggregate first with `groupby` when you want means. `px.histogram(df, x="cat")` counts rows like `countplot`.

**Used for:** sales per region, survey answers, model accuracy per class, feature importances (horizontal, sorted).

---

## 8. Pie Charts 🟢

**Analogy.** Cutting a birthday cake: each guest's slice is their share of the whole cake.

**Definition.** A pie chart is a circle divided into slices, one per category, whose **angles** are proportional to the category's share of the total. For a category with count $`n_i`$ out of a total $`N`$,

```math
\text{share}_i = \frac{n_i}{N} \times 100\,\%, \qquad \text{angle}_i = \frac{n_i}{N} \times 360^\circ
```

The shares always add up to 100 % and the angles to 360°. Use a pie only for **parts of one whole**, with **few** categories (about 2 to 5).

**Worked example.** The 40 students of §7: Bus 14, Bike 10, Walk 10, Car 6.

| Mode | Count | Share | Angle |
|---|---|---|---|
| Bus | 14 | 14/40 = 0.35 → 35 % | 0.35 × 360° = 126° |
| Bike | 10 | 10/40 = 0.25 → 25 % | 0.25 × 360° = 90° |
| Walk | 10 | 25 % | 90° |
| Car | 6 | 6/40 = 0.15 → 15 % | 0.15 × 360° = 54° |
| **Total** | **40** | **100 %** | **360°** ✓ |

![Pie chart of the 40 students next to a bar chart of the same counts](images/04_pie_vs_bar.png)

```python
import matplotlib.pyplot as plt
modes = ["Bus", "Bike", "Walk", "Car"]
counts = [14, 10, 10, 6]

fig, ax = plt.subplots(figsize=(5, 5))
ax.pie(counts, labels=modes, autopct="%1.1f%%", startangle=90, counterclock=False,
       wedgeprops={"edgecolor": "white"})
ax.set_title("How 40 students travel")
ax.axis("equal")          # equal x and y scale, so the pie is a circle, not an oval
plt.show()
```

* `labels=` writes the category name beside each slice.
* `autopct="%1.1f%%"` writes the percentage inside each slice. It is a format code: `%1.1f` means "a decimal number with 1 digit after the point", and `%%` prints a literal `%` sign. So 35 is written "35.0%". `"%d%%"` would give "35%".
* `startangle=90` starts the first slice at the top (12 o'clock); `counterclock=False` goes clockwise, the way people read a clock.
* `explode=[0.1, 0, 0, 0]` pulls the first slice out a little to highlight it.

**From a raw column.** When the data is one row per person, count first: `counts = df["mode"].value_counts()` gives the numbers (largest first) and its index gives the labels, so `ax.pie(counts, labels=counts.index, autopct="%1.1f%%")`. For a categorical column, `value_counts(sort=False)` keeps the categories' own order (e.g. weekdays Mon → Sun) instead of sorting by count.

**Pie or bar?** Humans compare **lengths** much more accurately than **angles or areas**. In the figure, Bike and Walk (both 25 %) are easy to compare as bars and harder as slices. A pie works when one slice is clearly dominant or when "share of the whole" is the message. With more than about 5 slices, or to compare several groups, use a bar chart. **Never** use 3-D pies: the tilt makes front slices look bigger.

Seaborn has no pie function (its authors recommend bars). **Plotly:** `px.pie(df, names="mode", values="count")`; hovering shows the count and percentage, and `hole=0.4` makes a **donut chart**.

**Used for:** market share of a few companies, budget split, the share of each class in a classification data set.

---

## 9. Histograms 🟢

**Analogy.** Sorting exam papers into trays labelled 0–10, 10–20, …, 90–100, then looking at how high each pile is. The shape of the piles shows how the class did, without reading every mark.

**Definition.** A histogram shows the **distribution** of one numeric variable (how its values are spread out). The range from the smallest value to the largest is cut into $`k`$ equal-width intervals called **bins**, and one bar per bin is drawn with height = the number of values in that bin (its **frequency**). With $`k`$ bins of equal width, the bin width $`w`$ is

```math
w = \frac{\max - \min}{k}
```

where $`\max`$ and $`\min`$ are the largest and smallest data values. Each bin includes its left edge and excludes its right edge, except the **last** bin, which includes both, so the maximum is counted.

### Worked example: 12 delivery times

Minutes taken for 12 food deliveries: 12, 15, 17, 18, 21, 22, 22, 24, 27, 29, 33, 41. Use `bins=4`.

1. Width: $`w = (41 - 12)/4 = 29/4 = 7.25`$ minutes.
2. Edges: 12, 12 + 7.25 = 19.25, 26.5, 33.75, 41.
3. Count the values in each bin:
   * [12, 19.25): 12, 15, 17, 18 → **4**
   * [19.25, 26.5): 21, 22, 22, 24 → **4**
   * [26.5, 33.75): 27, 29, 33 → **3**
   * [33.75, 41]: 41 → **1**
4. Check: 4 + 4 + 3 + 1 = 12 values. ✓

Odd edges like 19.25 are hard to read, so you can give the edges yourself: `bins=[10, 20, 30, 40, 50]` gives counts **4, 6, 1, 1** (10–20: 12, 15, 17, 18; 20–30: 21, 22, 22, 24, 27, 29; 30–40: 33; 40–50: 41).

```python
import numpy as np
import matplotlib.pyplot as plt

times = [12, 15, 17, 18, 21, 22, 22, 24, 27, 29, 33, 41]
counts, edges = np.histogram(times, bins=4)       # the numbers behind the bars, no drawing
print(counts, edges)                              # [4 4 3 1] [12.   19.25 26.5  33.75 41.  ]

fig, ax = plt.subplots(figsize=(6, 4))
counts, edges, bars = ax.hist(times, bins=[10, 20, 30, 40, 50], edgecolor="black")
print(counts)                                     # [4. 6. 1. 1.]
ax.set_xlabel("Delivery time (minutes)")
ax.set_ylabel("Number of deliveries")
ax.set_title("Histogram with chosen bin edges")
plt.show()
```

`ax.hist` returns three things: the counts, the edges and the drawn bars. `edgecolor="black"` outlines each bar so neighbouring bars can be told apart.

### Choosing the number of bins

![The same 500 delivery times with 5, 20 and 80 bins](images/04_histogram_bins.png)

* **Too few** bins (5): everything is lumped together and the shape is lost.
* **Too many** bins (80): each bin holds only a few values, so the bars jump up and down at random.
* **About right** (20 here): the shape is clear. It shows one peak at about 18–21 minutes and a long tail to the right: a **right-skewed** distribution, typical for waiting times (most are quick, a few are very slow). [Note 05](05-Descriptive-Statistics.md) covers skewness and the mean–median gap it causes.

Matplotlib's default is 10 bins. `bins="auto"` lets NumPy choose from the data size and spread.

### Counts or density?

`density=True` rescales the bars so their **total area is 1**: height = count ÷ ($`N \times w`$), where $`N`$ is the number of values. This makes histograms of different-sized samples comparable and lets you lay a probability curve over them.

*Worked example.* The 12 times with edges 10, 20, 30, 40, 50 (w = 10): heights 4/(12 × 10) = **0.0333**, 6/120 = **0.05**, 1/120 = **0.00833**, 1/120 = **0.00833**. Area = 10 × (0.0333 + 0.05 + 0.00833 + 0.00833) = 10 × 0.1 = **1**. ✓

**Seaborn.** `sns.histplot(data=df, x="col", bins=20)`; useful extras: `kde=True` adds a smooth density curve (§10), `hue="group"` overlays groups, `stat="density"` or `stat="percent"` changes the y-axis. **Plotly.** `px.histogram(df, x="col", nbins=20, color="group")`.

```python
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)                                       # seeded: same numbers every run
times = np.round(10 + rng.gamma(shape=3, scale=5, size=500), 1)      # 500 right-skewed delivery times
print(times.min(), times.max(), round((times.max() - times.min()) / 20, 2))   # 10.9 61.7 2.54

ax = sns.histplot(x=times, bins=20, kde=True)
ax.set(xlabel="Delivery time (minutes)", ylabel="Number of orders", title="500 delivery times with KDE")
plt.show()
```

With 20 bins each bin is (61.7 − 10.9)/20 = 50.8/20 = **2.54** minutes wide; the tallest bin, 18.52 to 21.06 minutes, holds 82 orders.

**Used for:** checking whether a feature is skewed before scaling it ([Note 03](03-Feature-Engineering.md)), looking at the distribution of residuals, income or price distributions, pixel-intensity histograms in images.

---

## 10. Kernel Density Estimates (KDE) 🟡

**Analogy.** Pour a small spoonful of sand onto a table at the position of every data value. Where values are crowded the spoonfuls overlap into a tall hill; where they are rare the sand is thin. The outline of the sand is a KDE: a smooth version of the histogram that does not depend on where bin edges fall.

**Definition.** A **kernel density estimate** at position $`x`$ is

```math
\hat{f}(x) = \frac{1}{n h} \sum_{i=1}^{n} K\!\left(\frac{x - x_i}{h}\right), \qquad K(u) = \frac{1}{\sqrt{2\pi}}\, e^{-u^2/2}
```

where $`x_1, \dots, x_n`$ are the $`n`$ data values, $`K`$ is the **kernel** (here the standard normal bell curve, so $`K(0) = 0.3989`$, $`K(\pm 1) = 0.2420`$, $`K(\pm 2) = 0.0540`$), and $`h > 0`$ is the **bandwidth**: the width of each bump. Small $`h`$ gives a wiggly curve that follows every point; large $`h`$ gives a smooth curve that can hide real peaks. The factor $`1/(nh)`$ makes the total area under the curve equal to 1, like a density histogram.

### Worked example

Data 2, 3, 7 (n = 3), bandwidth h = 1. Estimate the density at x = 3.

1. Scaled distances $`(3 - x_i)/h`$: (3 − 2)/1 = 1, (3 − 3)/1 = 0, (3 − 7)/1 = −4.
2. Kernel values: K(1) = 0.24197, K(0) = 0.39894, K(−4) = 0.00013 (a point 4 bandwidths away contributes almost nothing).
3. Sum: 0.24197 + 0.39894 + 0.00013 = 0.64104.
4. Divide by n h = 3 × 1 = 3: $`\hat{f}(3) = 0.64104/3 = 0.2137`$.

![Three dashed bell curves centred at 2, 3 and 7 and their orange sum, the KDE](images/04_kde_construction.png)

The two close points 2 and 3 build one big hill; the lone point 7 makes a small separate hill.

```python
import numpy as np
from scipy import stats

data = np.array([2, 3, 7])
h = 1
x = 3
by_hand = stats.norm.pdf((x - data) / h).sum() / (len(data) * h)   # norm.pdf is the bell curve K
print(round(by_hand, 4))                                            # 0.2137
```

In Seaborn, `sns.kdeplot(data=df, x="col")` draws a KDE alone, `sns.histplot(..., kde=True)` draws it over a histogram, and `bw_adjust=0.5` (narrower) or `bw_adjust=2` (wider) multiplies the automatically chosen bandwidth.

> ⚠️ A KDE can spill past the real limits of the data: delivery times cannot be negative, but a KDE of times near zero puts a little density below 0. `cut=0` stops the curve at the smallest and largest data value.

**Used for:** comparing distributions of several groups on one Axes (overlapping histograms get messy), the diagonal of pair plots (§14), the outline of violin plots (§12).

---

## 11. Box Plots 🟢

**Analogy.** A five-word summary of a long book. A box plot squeezes a whole column of numbers into five numbers plus a list of the unusual values.

**Definition.** A box plot (box-and-whisker plot) draws:

| Part | Meaning |
|---|---|
| line inside the box | the **median** Q2: half the values are below it |
| bottom and top of the box | the **first quartile** Q1 (25 % of values below it) and **third quartile** Q3 (75 % below) |
| box height | the **interquartile range** IQR = Q3 − Q1: the spread of the middle half of the data |
| whiskers | lines out to the **most extreme data values that are still inside the fences** |
| separate dots | **outliers**: values beyond the fences |

The **fences** are

```math
\text{lower fence} = Q_1 - 1.5 \times \text{IQR}, \qquad \text{upper fence} = Q_3 + 1.5 \times \text{IQR}
```

The fences themselves are not drawn; the whiskers stop at the last real data point inside them.

**How quartiles are computed.** Sort the $`n`$ values. The p-th quantile (p = 0.25, 0.5, 0.75) sits at position $`(n-1)p`$, counting from 0. If that position falls between two values, take the value that far between them (linear interpolation). This is the rule used by NumPy, pandas and Matplotlib. Hand methods taught in schools (the median of each half) can give slightly different quartiles; both are accepted conventions, but the plot uses this one.

### Worked example

Eleven values: 3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 30 (already sorted; n = 11; positions 0 to 10).

1. **Median:** position (11 − 1) × 0.5 = 5 → the value at position 5 is **9**.
2. **Q1:** position 10 × 0.25 = 2.5 → halfway between position 2 (value 6) and position 3 (value 7) → 6 + 0.5 × (7 − 6) = **6.5**.
3. **Q3:** position 10 × 0.75 = 7.5 → halfway between position 7 (11) and 8 (12) → **11.5**.
4. **IQR** = 11.5 − 6.5 = **5**.
5. **Fences:** lower = 6.5 − 1.5 × 5 = 6.5 − 7.5 = **−1**; upper = 11.5 + 7.5 = **19**.
6. **Outliers:** values below −1: none. Values above 19: **30**.
7. **Whiskers:** lower whisker goes to the smallest value ≥ −1, which is **3**; upper whisker to the largest value ≤ 19, which is **14**.

![Annotated box plot of the eleven values, showing median, quartiles, whiskers, the fence at 19 and the outlier 30](images/04_boxplot_anatomy.png)

```python
import numpy as np
import matplotlib.pyplot as plt

values = np.array([3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 30])
q1, med, q3 = np.percentile(values, [25, 50, 75])
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(q1, med, q3, iqr, low, high)              # 6.5 9.0 11.5 5.0 -1.0 19.0
print(values[(values < low) | (values > high)]) # [30]

fig, ax = plt.subplots(figsize=(4, 4))
ax.boxplot(values)
ax.set_ylabel("Value")
plt.show()
```

### Comparing groups

The real power of box plots is **side by side**: one box per group on one Axes. Matplotlib wants a **list of arrays**, one per box; Seaborn takes the long table and column names.

```python
# assumes the setup block of §2 has been run (iris)
import seaborn as sns
import matplotlib.pyplot as plt

names = ["setosa", "versicolor", "virginica"]
groups = [iris.loc[iris["species"] == s, "sepal_width"] for s in names]   # list of 3 Series

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].boxplot(groups, tick_labels=names, patch_artist=True)     # patch_artist=True allows filled boxes
axes[0].set_title("Matplotlib: a list of arrays")
sns.boxplot(data=iris, x="species", y="sepal_width", hue="species", ax=axes[1])
axes[1].set_title("Seaborn: x = group column, y = value column")
for ax in axes:
    ax.set_ylabel("Sepal width (cm)")
plt.show()
print(iris.groupby("species")["sepal_width"].median().tolist())   # [3.4, 2.8, 3.0]
```

* `tick_labels=` names the boxes. It was called `labels=` before Matplotlib 3.9; Matplotlib 3.11 no longer accepts `labels=`.
* In Seaborn, `hue=` set to a **different** column from `x` puts two or more boxes side by side inside each x group (e.g. x = day, hue = gender).
* `showfliers=False` hides the outlier dots; `whis=3` moves the fences to 3 × IQR.

**Plotly.** `px.box(iris, x="species", y="sepal_width", color="species", points="all")` draws the boxes and, with `points="all"`, every single data point beside its box (spread sideways, "jittered", so they do not overlap). Hovering a box shows its five numbers.

![Plotly box plot of iris sepal width by species with all points shown](images/04_plotly_box.png)

**Used for:** comparing salaries across departments, delivery times across cities, model errors across folds; finding outliers before cleaning data ([Note 02](02-Pandas-DataFrames-and-Data-Cleaning.md)).

---

## 12. Violin, Strip and Swarm Plots 🟡

**Analogy.** A box plot tells you where the middle half of a class sits but not *how* they are spread. Two classes can have the same median and quartiles while one is a single crowd and the other is two separate crowds (strong and weak students). You need to see the crowd's shape.

**Violin plot.** A **violin plot** draws a KDE (§10) of each group, mirrored left and right, so its width at each height shows how many values lie there. A thin box plot is drawn inside. It shows everything a box plot shows **plus** the shape: one peak, two peaks, a long tail.

![Box plots of a one-peak and a two-peak group look similar; violins reveal the two peaks](images/04_box_vs_violin.png)

The right-hand group has 200 values near 35 and 200 near 65, almost none near its median of about 48. The box plot hides this; the violin's narrow waist reveals it.

**Strip plot and swarm plot.** For small groups, simply show every point. A **strip plot** (`sns.stripplot`) draws all points with a little random sideways jitter; a **swarm plot** (`sns.swarmplot`) arranges them so none overlap. Both are often drawn on top of a box or violin plot.

```python
# assumes the setup block of §2 has been run (iris)
import seaborn as sns
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
sns.violinplot(data=iris, x="species", y="petal_length", hue="species", inner="box", ax=axes[0])
axes[0].set_title("violinplot")
sns.stripplot(data=iris, x="species", y="petal_length", hue="species", jitter=0.2, ax=axes[1])
axes[1].set_title("stripplot")
sns.boxplot(data=iris, x="species", y="petal_length", color="white", ax=axes[2])
sns.swarmplot(data=iris, x="species", y="petal_length", hue="species", size=3, ax=axes[2])
axes[2].set_title("boxplot + swarmplot")
plt.show()
```

Matplotlib's own version is `ax.violinplot(list_of_arrays, showmedians=True)`; Plotly's is `px.violin(df, x=..., y=..., box=True, points="all")`.

**Used for:** comparing distributions of model scores, gene-expression levels across cell types, response times across user groups.

---

## 13. Heat Maps and Correlation Matrices 🟢

**Analogy.** A weather map colours each region by temperature: red hot, blue cold. A heat map does the same for a table of numbers: each cell is coloured by its value, so the large and small values stand out without reading the digits.

**Definition.** A heat map draws a 2-D table (a **matrix**) as a grid of coloured cells. A **colormap** turns each value into a colour (§16) and a **colour bar** is the key showing which colour means which value.

**The most common use: a correlation matrix.** For a table with several numeric columns, `df.corr()` computes Pearson's r (§6) for **every pair** of columns. The result is a square table with:

* **1** on the diagonal (every column correlates perfectly with itself),
* **symmetry** about the diagonal (r of A with B = r of B with A).

*Worked example.* For iris, the correlation of petal length with petal width is **0.96** (they grow together), sepal width with petal length is **−0.43** (wider sepals go with shorter petals in this data), and sepal length with sepal width is **−0.12** (almost no straight-line link). On a diverging colormap fixed to −1…+1, 0.96 is deep red, −0.43 light blue and −0.12 nearly white.

![Iris correlation heat map drawn with Seaborn heatmap and with Matplotlib imshow](images/04_heatmap.png)

```python
# assumes the setup block of §2 has been run (iris)
import seaborn as sns
import matplotlib.pyplot as plt

corr = iris.select_dtypes(include="number").corr()   # numeric columns only; text columns would fail
print(corr.round(2))

# Seaborn: one call
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
ax.set_title("Iris correlation matrix")
plt.show()

# Matplotlib: imshow draws the matrix as an image; labels, numbers and colour bar are added by hand
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
fig.colorbar(im, ax=ax, label="r")
ax.set_xticks(range(len(corr)), corr.columns, rotation=30, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")   # column j = x, row i = y
plt.show()
```

| Argument | Meaning |
|---|---|
| `annot=True` | write the number in each cell |
| `fmt=".2f"` | number format: 2 decimal places (`".0%"` would show percentages) |
| `cmap="coolwarm"` | blue → white → red colormap |
| `vmin=-1, vmax=1` | fix the colour scale to the full range of r, so white always means 0 |
| `square=True` | square cells |
| `linewidths=0.5` | thin gaps between cells |
| `mask=` | hide cells, e.g. the upper triangle, which repeats the lower one |

> ⚠️ **Always set `vmin` and `vmax` for correlations.** Without them the colours stretch from the smallest to the largest value *in this table*. If all correlations are positive, the smallest positive one is painted dark blue, which a reader takes for a negative correlation:

![The same all-positive correlation matrix with the default colour range and with vmin=-1, vmax=1](images/04_heatmap_scale_trap.png)

**Other heat maps.** Any table works: sales by month × store (`sns.heatmap(sales, annot=True, fmt="d", cmap="viridis")`), a confusion matrix of a classifier, website clicks by hour × weekday. Use a **sequential** colormap (light → dark) when the values are all of one sign, and a **diverging** one (two colours meeting at a neutral middle) when the values have a meaningful centre such as 0.

**Plotly.** `px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)`; hovering a cell shows its row, column and value.

**Used for:** spotting strongly related features before modelling (two features with r close to ±1 carry almost the same information), confusion matrices, gene-expression tables.

---

## 14. Pair Plots 🟡

**Analogy.** Introducing every guest at a party to every other guest. With 4 numeric columns there are 4 × 3 / 2 = 6 pairs; a pair plot draws a scatter plot for every one of them, in one grid.

**Definition.** A **pair plot** (scatter-plot matrix) of $`p`$ numeric columns is a $`p \times p`$ grid. The cell in row i and column j is the scatter plot of column j (x) against column i (y). The **diagonal** cells (i = j) would be a column against itself, so they show that column's distribution (a KDE or histogram) instead. The grid is mirrored: the cell (i, j) is the cell (j, i) with x and y swapped.

*Worked example.* Iris has p = 4 numeric columns → a 4 × 4 = 16-cell grid: 4 diagonal cells (distributions) and 12 scatter cells, which are the 6 distinct pairs each drawn twice.

![Seaborn pair plot of the four iris measurements coloured by species](images/04_pairplot.png)

Reading it: the petal columns separate setosa (blue) from the other two species completely; the sepal columns overlap a lot. This is how one decides, before any modelling, which features are useful for telling classes apart.

```python
# assumes the setup block of §2 has been run (iris)
import seaborn as sns
import matplotlib.pyplot as plt

g = sns.pairplot(iris, hue="species", diag_kind="kde", height=2)   # height = size of each cell, inches
g.figure.suptitle("Iris pair plot", y=1.02)
plt.show()
```

* `vars=["petal_length", "petal_width"]` restricts it to some columns; `corner=True` draws only the lower triangle (no repeats).
* `sns.pairplot` returns a `PairGrid` object (here `g`), not an Axes. Its Figure is `g.figure`.
* Pair plots grow fast: 10 columns give 100 cells. Use them for up to about 6 columns, and a correlation heat map (§13) for more.

**Others.** Plotly: `px.scatter_matrix(iris, dimensions=["sepal_length", "sepal_width", "petal_length", "petal_width"], color="species")`. Pandas: `pd.plotting.scatter_matrix(iris, figsize=(8, 8))`.

---

## 15. Subplots: Many Charts in One Figure 🟢

**Analogy.** A car dashboard: speed, fuel and temperature dials side by side, so the driver sees everything at a glance.

**Definition.** `plt.subplots(nrows, ncols)` creates one Figure containing a grid of `nrows × ncols` Axes and returns both:

* `fig`: the Figure.
* `axes`: a NumPy array of Axes with shape (nrows, ncols). Pick one with `axes[row, col]`, counting from 0. When there is only one row or one column, the array is 1-D and you use `axes[i]`. When nrows = ncols = 1, it is a single Axes (that is why `fig, ax = plt.subplots()` works).

*Worked example.* `fig, axes = plt.subplots(2, 3)` gives 2 × 3 = 6 Axes; `axes.shape` is (2, 3). The bottom-right chart is `axes[1, 2]`. `axes.flat` (or `axes.ravel()`) lists them row by row: positions 0, 1, 2 are the top row and 3, 4, 5 the bottom row, so `axes.flat[4]` is `axes[1, 1]`.

![A 2 by 2 grid holding a line chart, a histogram, a scatter plot and a bar chart](images/04_subplots_grid.png)

```python
# assumes the setup block of §2 has been run (iris, sales)
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
axes[0, 0].plot(sales.index, sales["Store A"], marker="o")
axes[0, 0].set_title("Line")
axes[0, 1].hist(iris["sepal_length"], bins=15, edgecolor="white")
axes[0, 1].set_title("Histogram")
axes[1, 0].scatter(iris["petal_length"], iris["petal_width"], s=10)
axes[1, 0].set_title("Scatter")
axes[1, 1].bar(["Bus", "Bike", "Walk", "Car"], [14, 10, 10, 6])
axes[1, 1].set_title("Bar")
fig.suptitle("One Figure, four Axes")
fig.tight_layout()            # re-spaces the charts so titles and labels do not overlap
plt.show()
```

Useful options:

| Option | Effect |
|---|---|
| `sharex=True`, `sharey=True` | all Axes use the same x (or y) range, so they can be compared fairly |
| `figsize=(w, h)` | size of the **whole** Figure, not each chart |
| `fig.tight_layout()` or `plt.subplots(..., layout="constrained")` | automatic spacing |
| `fig.suptitle("…")` | one title over all charts |
| `plt.subplot(2, 2, 3)` | pyplot style: make the 3rd chart of a 2 × 2 grid current (numbered from 1, row by row) |
| `fig.add_subplot(2, 2, 3)` | the same, OO style |
| `ax.remove()` | delete an unused Axes, e.g. the 6th cell when you have 5 charts |

### Seaborn inside subplots: axes-level vs figure-level

Seaborn functions come in two kinds.

* **Axes-level** functions draw on **one** Axes and accept `ax=`: `scatterplot`, `lineplot`, `histplot`, `kdeplot`, `boxplot`, `violinplot`, `barplot`, `countplot`, `heatmap`, `regplot`. Use `ax=axes[0, 1]` to place them in a grid.
* **Figure-level** functions make their **own whole Figure** and can split the data into a grid of small charts with `col=` and `row=` (called *facets* or *small multiples*): `relplot` (scatter/line), `displot` (histogram/KDE), `catplot` (box/violin/bar/strip), `lmplot` (regression), plus `pairplot` and `jointplot`. They **cannot** be placed inside your own subplot grid.

```python
# assumes the setup block of §2 has been run (iris)
import seaborn as sns
import matplotlib.pyplot as plt

g = sns.displot(data=iris, x="petal_length", col="species", bins=10, height=3)   # 3 charts, one per species
g.set_axis_labels("Petal length (cm)", "Count")
plt.show()
```

**Plotly** facets work the same way: `px.histogram(iris, x="petal_length", facet_col="species")`. For a free-form grid, `plotly.subplots.make_subplots(rows=2, cols=2)` plus `fig.add_trace(..., row=1, col=2)`.

**Used for:** dashboards, before/after comparisons, one chart per category (per region, per class).

---

## 16. Colours, Colormaps and Styles 🟢

**Analogy.** Colour on a chart is like tone of voice: used well it guides attention, used carelessly it shouts nonsense.

**Specifying one colour.** Matplotlib, Seaborn and Plotly all accept: a name (`"red"`, `"steelblue"`), a hex code (`"#2a78d6"`: two hex digits each for red, green, blue), and Matplotlib's default-cycle names `"tab:blue"`, `"tab:orange"`, ….

**Colormaps.** A **colormap** maps numbers to colours. There are three families, and choosing the wrong family misleads:

![Sequential viridis, diverging coolwarm and qualitative tab10 colour strips](images/04_colormaps.png)

| Family | Use when | Examples |
|---|---|---|
| **sequential** (light → dark) | values go from low to high with no special middle | `viridis`, `Blues`, `magma` |
| **diverging** (colour A → neutral → colour B) | values have a meaningful centre, usually 0 | `coolwarm`, `RdBu`, `vlag` |
| **qualitative** (distinct colours) | unordered categories | `tab10`, `Set2`, `Pastel1` |

Adding `_r` to a name reverses it (`viridis_r`). `viridis` is designed so that its brightness rises steadily, which keeps it readable for colour-blind readers and in black-and-white print. Rainbow maps like `jet` are best avoided: their bright yellow band in the middle creates false "edges".

**Seaborn palettes and themes.** `palette=` sets the colours of hue groups: `palette="Set2"`, a list `["red", "blue"]`, or a dictionary `{"setosa": "red", ...}` that pins each group to a colour (so it stays the same across charts). `sns.set_theme(style="whitegrid")` sets the look for every following chart (styles: `darkgrid`, `whitegrid`, `dark`, `white`, `ticks`).

**Matplotlib styles.** `plt.style.use("ggplot")` (or `"seaborn-v0_8-whitegrid"`, `"fivethirtyeight"`) changes the look of all later charts; `plt.style.available` lists them. `plt.rcParams["font.size"] = 12` changes one default.

```python
import matplotlib.pyplot as plt
import seaborn as sns

print(sns.color_palette("Set2", 3).as_hex())      # three hex codes from the Set2 palette
sns.set_theme(style="whitegrid")                  # affects every chart after this line
fig, ax = plt.subplots(figsize=(5, 3))
ax.bar(["A", "B", "C"], [3, 5, 2], color=sns.color_palette("Set2", 3))
plt.show()
sns.reset_defaults()                              # back to Matplotlib's own look
```

> 💡 Use colour for **meaning**, not decoration. One colour for all bars of the same kind; a second colour only to highlight what the reader should notice.

---

## 17. Saving Figures 🟢

**Analogy.** Taking a photo of the chart so it can go into a report or slide.

**Matplotlib (and therefore Seaborn).** `fig.savefig("name.png")` (or `plt.savefig`). The file type comes from the extension:

| Format | Kind | Use |
|---|---|---|
| `.png` | raster (grid of pixels) | web pages, slides, notebooks; set `dpi` |
| `.jpg` | raster, lossy | photos; blurs sharp lines, avoid for charts |
| `.svg` | vector (shapes, sharp at any zoom) | web, editing in Inkscape/Illustrator |
| `.pdf` | vector | LaTeX reports and papers |

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["Bus", "Bike", "Walk", "Car"], [14, 10, 10, 6])
ax.set_title("How 40 students travel")
fig.savefig("travel.png", dpi=200, bbox_inches="tight")   # 6 x 200 = 1200 by 4 x 200 = 800 pixels before trimming
fig.savefig("travel.pdf", bbox_inches="tight")            # vector version for a report
plt.show()                                                # show AFTER saving
```

* `dpi=200` sets the resolution (§3). 150–300 is good for print.
* `bbox_inches="tight"` trims empty margins and makes sure labels outside the Axes (like a legend moved outside) are not cut off. It changes the final pixel size a little.
* `transparent=True` gives a transparent background.
* **Save before `plt.show()`.** In a script, `plt.show()` displays the Figure and, once the window is closed, the Figure is gone; a `plt.savefig` after it saves a new, empty Figure (a blank image). `fig.savefig` on a named Figure is safer.
* For a Seaborn figure-level object, use its `.savefig`: `g = sns.pairplot(...)` then `g.savefig("pairs.png")`.

**Plotly.** Two options:

* `fig.write_html("chart.html")` saves a **fully interactive** page that opens in any browser, offline. By default the Plotly JavaScript library (about 4.8 MB) is embedded in the file; `include_plotlyjs="cdn"` makes a much smaller file that loads the library from the internet when opened.
* `fig.write_image("chart.png")` (also `.svg`, `.pdf`) saves a **static** picture. It needs the extra package **kaleido** (`pip install kaleido`); recent kaleido versions also need a Chrome or Chromium browser on the machine (the command `plotly_get_chrome` downloads one). Without kaleido it raises `ValueError: Image export using the "kaleido" engine requires the Kaleido package`.

---

## 18. Interactive Charts with Plotly 🟢

**Analogy.** A printed map versus Google Maps. The printed map (Matplotlib) is fixed. On Google Maps (Plotly) you zoom into a street, hover over a shop to see its name, and switch layers on and off.

**What "interactive" means in Plotly.** Every chart, with no extra code, lets the reader:

* **hover** over a point, bar or cell to see its exact values in a tooltip,
* **zoom** by dragging a rectangle, and **pan**; double-click to reset,
* **click a legend entry** to hide or show that group (double-click to show only that group),
* use the toolbar (top right) to download a PNG snapshot of the current view.

Plotly charts are drawn by a JavaScript library (plotly.js) that ships inside the Python package, so they work **without an internet connection**.

### Plotly Express

`plotly.express` (imported as `px`) makes a whole chart in one call from a long-format DataFrame, very like Seaborn:

| Chart | Plotly Express | Key arguments |
|---|---|---|
| scatter | `px.scatter(df, x, y)` | `color`, `size`, `symbol`, `hover_data`, `trendline="ols"` (needs statsmodels) |
| line | `px.line(df, x, y)` | `color`, `markers=True` |
| bar | `px.bar(df, x, y)` | `color`, `barmode="group"` / `"stack"`, `text_auto=True` |
| histogram | `px.histogram(df, x)` | `nbins`, `color`, `histnorm="probability density"` |
| box | `px.box(df, x, y)` | `color`, `points="all"` / `"outliers"` / `False` |
| violin | `px.violin(df, x, y)` | `box=True`, `points="all"` |
| pie | `px.pie(df, names, values)` | `hole=0.4` for a donut |
| heat map | `px.imshow(matrix)` | `text_auto=".2f"`, `color_continuous_scale`, `zmin`, `zmax` |
| pair plot | `px.scatter_matrix(df, dimensions=[...])` | `color` |

Arguments shared by all: `title="…"`, `labels={"col": "Nice name (unit)"}`, `color_discrete_map={"setosa": "red", ...}`, `category_orders={"col": [...]}` (fix the order of categories), `facet_col=` / `facet_row=` (small multiples), `width=`, `height=`, `template="plotly_white"` (theme).

```python
# assumes the setup block of §2 has been run (iris)
import plotly.express as px

fig = px.scatter(iris, x="petal_length", y="petal_width", color="species",
                 hover_data=["sepal_length", "sepal_width"],          # extra columns shown on hover
                 labels={"petal_length": "Petal length (cm)", "petal_width": "Petal width (cm)"},
                 title="Iris petals (hover over a point)")
fig.show()
```

![Static snapshot of the Plotly iris scatter plot](images/04_plotly_scatter.png)

*(This and the other Plotly pictures in this note are static snapshots; run the notebook to interact with them.)*

```python
# assumes the setup block of §2 has been run (sales, months)
import plotly.express as px

long = sales.rename_axis("month").reset_index().melt(id_vars="month", var_name="store", value_name="units")
fig = px.line(long, x="month", y="units", color="store", markers=True,
              title="Monthly sales by store", labels={"units": "Units sold (thousands)"})
fig.show()
```

![Static snapshot of the Plotly multi-line chart of the three stores](images/04_plotly_line.png)

To show only some of the lines, filter the long table first: `px.line(long[long["store"].isin(["Store A", "Store C"])], ...)`. `isin` keeps the rows whose value is in the list. (Clicking legend entries hides lines too, but only on screen.)

### How a Plotly figure is built: data + layout

A Plotly figure is a tree of settings with two main branches:

```mermaid
flowchart TD
    F["Figure (fig)"] --> D["data: a list of traces"]
    F --> L["layout: everything not tied to the data"]
    D --> T1["trace 1, e.g. Scatter for setosa<br/>x, y, marker colour, name"]
    D --> T2["trace 2, e.g. Scatter for versicolor"]
    L --> L1["title, axis titles and ranges"]
    L --> L2["legend, size, template, fonts"]
```

* A **trace** is one drawn series: one set of points, one line, one set of bars. `px.scatter(..., color="species")` creates one trace per species, which is why each species can be hidden from the legend separately.
* `fig.update_layout(...)` changes layout settings: `fig.update_layout(title="New title", xaxis_title="Length (cm)", legend_title="Species", width=700, height=450)`.
* `fig.update_traces(...)` changes all traces at once: `fig.update_traces(marker_size=10)`, or for a pie `fig.update_traces(textinfo="label+percent")`.
* `fig.update_xaxes(range=[0, 8])`, `fig.update_yaxes(type="log")` change the axes.
* `print(fig)` or `fig.to_dict()` shows the whole tree.

### Plotly graph objects

`plotly.graph_objects` (imported as `go`) is the low-level interface: you build each trace yourself, the way Matplotlib makes you draw each line. Plotly Express is a shortcut that builds these objects for you.

```python
import plotly.graph_objects as go

fig = go.Figure()
fig.add_trace(go.Bar(x=["Bus", "Bike", "Walk", "Car"], y=[14, 10, 10, 6], name="students"))
fig.add_trace(go.Scatter(x=["Bus", "Bike", "Walk", "Car"], y=[10, 10, 10, 10],
                         mode="lines", name="average = 40 / 4 = 10"))
fig.update_layout(title="Bars and a line in one figure", yaxis_title="Students")
fig.show()
print(len(fig.data))      # 2 traces
```

### Where Plotly charts show up

* **Jupyter / JupyterLab / VS Code / Colab:** `fig.show()` draws the interactive chart below the cell.
* **A plain Python script:** `fig.show()` opens the chart in the web browser.
* **Saved notebook on GitHub:** GitHub shows notebooks as static pages and does **not** run JavaScript, so Plotly output appears blank or missing there. Save a PNG with `write_image` (kaleido) for documents, or share the `.html` file.
* The output mode is called the **renderer**: `import plotly.io as pio; pio.renderers.default = "notebook"` (embed in notebook), `"browser"`, `"png"` (static, needs kaleido).

**Used for:** dashboards (Plotly's Dash framework builds web apps from these figures), exploring large data where hover details matter, sharing results with non-programmers as a single HTML file.

---

## 19. Quick Plots Straight from Pandas 🟢

**Analogy.** A shortcut key: not as flexible as the full menu, but one keystroke.

Every pandas DataFrame and Series has a `.plot` method that calls Matplotlib for you and returns the Axes. The index becomes the x-axis and each column a line or bar series, so **wide** data (§4) plots directly.

| Call | Chart |
|---|---|
| `df.plot()` or `df.plot(kind="line")` | one line per column |
| `df.plot(kind="bar")`, `kind="barh"`, `stacked=True` | bars (grouped by default) |
| `s.plot(kind="hist", bins=20)` or `s.hist()` | histogram |
| `df.plot(kind="box")` | one box per column |
| `df.plot(kind="scatter", x="a", y="b")` | scatter |
| `s.plot(kind="pie", autopct="%1.0f%%")` | pie |
| `s.plot(kind="kde")` | KDE (needs SciPy) |

```python
# assumes the setup block of §2 has been run (sales)
import matplotlib.pyplot as plt

ax = sales.plot(marker="o", figsize=(8, 4), title="Monthly sales by store")   # 3 lines from 3 columns
ax.set_ylabel("Units sold (thousands)")
plt.show()

totals = sales.sum()                       # Store A 345, Store B 260, Store C 288
print(totals.tolist())
totals.plot(kind="bar", rot=0, ylabel="Units sold in the year (thousands)")
plt.show()
```

Store A's total is 20 + 22 + 25 + 27 + 30 + 34 + 38 + 37 + 33 + 29 + 26 + 24 = **345**. Pandas plotting is ideal for a fast look during cleaning; switch to Seaborn or plain Matplotlib for finished charts.

---

## 20. Choosing the Right Chart 🟢

**Analogy.** Choosing a vehicle: a bicycle, a bus and a truck all move things, but each suits a different load. The right chart depends on **what kind of variables** you have and **what question** you are asking.

**Step 1: what kind of variable?** **Numeric** (a measured amount: height, price, time) or **categorical** (a label: city, species, yes/no). [Note 02](02-Pandas-DataFrames-and-Data-Cleaning.md) covers data types.

**Step 2: what question?**

```mermaid
flowchart TD
    Q{"What do you want to show?"} --> D["Distribution of ONE variable"]
    Q --> R["Relationship between TWO numeric variables"]
    Q --> C["Comparison across categories"]
    Q --> T["Change over time / ordered x"]
    Q --> P["Parts of a whole"]
    Q --> M["Many variables at once"]
    D --> D1["numeric: histogram, KDE, box plot<br/>categorical: bar chart of counts"]
    R --> R1["scatter plot (+ regression line)"]
    C --> C1["one number per category: bar chart<br/>whole distribution per category: box / violin / strip"]
    T --> T1["line plot"]
    P --> P1["pie (2-5 parts) or stacked bar"]
    M --> M1["pair plot (up to ~6 columns)<br/>correlation heat map (any number)"]
```

| Question | Variables | Best chart | Library calls |
|---|---|---|---|
| How is one numeric column spread out? | 1 numeric | histogram, KDE | `ax.hist`, `sns.histplot`, `px.histogram` |
| How many of each category? | 1 categorical | bar (count) | `sns.countplot`, `px.histogram` |
| Do two numbers move together? | 2 numeric | scatter (+ line) | `ax.scatter`, `sns.scatterplot` + `sns.regplot`, `px.scatter` |
| How does it change over time? | time + numeric | line | `ax.plot`, `sns.lineplot`, `px.line` |
| Which category has the biggest total or mean? | categorical + numeric | bar | `ax.bar`, `sns.barplot`, `px.bar` |
| How do distributions differ between groups? | categorical + numeric | box, violin, strip | `sns.boxplot`, `sns.violinplot`, `px.box` |
| What share does each part take? | categorical (few) | pie or stacked bar | `ax.pie`, `px.pie` |
| Which columns are related? | many numeric | correlation heat map, pair plot | `sns.heatmap(df.corr())`, `sns.pairplot` |
| A value for every pair of two categories? | 2 categorical + numeric | heat map | `sns.heatmap(pivot_table)` |

### Charts that mislead

* **Truncated value axis on bars.** Bars must start at 0. Below, satisfaction is 92 % vs 95 %. Starting the axis at 90 makes the visible bar parts 92 − 90 = 2 and 95 − 90 = 5, so Y looks 5 ÷ 2 = **2.5 times** better, while the true ratio is 95 ÷ 92 ≈ **1.03**. (Line charts may zoom in, because they show change, not size.)

![Bar chart with y axis starting at 90 versus starting at 0](images/04_misleading_axis.png)

* **3-D effects** (3-D bars, tilted pies) distort sizes and add nothing.
* **Too many categories** in a pie or too many lines in one line plot (more than about 6–7): use small multiples (§15) or highlight only a few.
* **Unequal bins** in a histogram without `density=True`: wide bins look important simply because they are wide.
* **Colour scales not fixed** across charts that are meant to be compared (§13).
* **Missing labels or units**: a reader cannot tell thousands from millions.

---

## 21. ⚠️ Common Confusions

| Confusion | Reality |
|---|---|
| "Axes and axis are the same thing." | An **Axes** is a whole chart (plotting area); an **axis** is one number line. A Figure with 4 charts has 4 Axes and 8 axis lines. |
| "`plt.xlabel` and `ax.xlabel` both work." | Axes methods start with `set_`: `ax.set_xlabel`, `ax.set_title`, `ax.set_xlim`. `ax.xlabel` raises `AttributeError`. |
| "A bar chart and a histogram are the same." | Bar chart: separate categories, gaps, any order. Histogram: one numeric variable cut into adjacent intervals, bars touch, fixed order. |
| "`sns.barplot` shows counts." | It shows the **mean** of y per category plus a 95 % CI error bar. Counts come from `sns.countplot`. |
| "`sns.lineplot` joins all my points." | When x values repeat, it plots their **mean** and a confidence band. Use `errorbar=None` to drop the band, or `estimator=None` to plot the raw values. |
| "`px.bar` on raw rows draws one bar per category." | It draws **one rectangle per row** and piles rectangles with the same x and colour, so the bar shows their **sum** (see the figure below). Aggregate first (`df.groupby(...).mean().reset_index()`). |
| "`sns.regplot` with a `hue` scatter fits one line per group." | `regplot` has no `hue`; it fits one line through all points. Use `sns.lmplot(..., hue=...)` for one line per group. |
| "Blue cells in a coolwarm heat map are negative correlations." | Only if `vmin=-1, vmax=1` are set. Otherwise blue just means "smallest value in this table" (§13). |
| "The whiskers end at the fences." | The whiskers end at the **last data point inside** the fences; the fences are not drawn. |
| "A box plot shows the shape of the data." | It shows five numbers and outliers. Two very different shapes (one peak vs two peaks) can give the same box; use a violin or histogram. |
| "Calling `plt.savefig` after `plt.show()` is fine." | In a script the Figure is closed by then; you save a blank image. Save first. |
| "`figsize` is in pixels." | It is in **inches**; pixels = inches × dpi. |
| "Plotly needs the internet." | plotly.js is bundled in the Python package; charts and `write_html` files work offline. Only `include_plotlyjs="cdn"` needs internet. |
| "`fig.write_image` works out of the box." | It needs the `kaleido` package (and a Chrome/Chromium browser for recent kaleido). `write_html` needs nothing extra. |
| "Seaborn and Matplotlib are rivals; pick one." | Seaborn draws on Matplotlib Axes: make the chart with Seaborn, then fine-tune with Matplotlib methods on the returned `ax`. |
| "Figure-level Seaborn functions accept `ax=`." | `relplot`, `displot`, `catplot`, `lmplot`, `pairplot`, `jointplot` make their own Figure; only axes-level functions take `ax=`. |
| "Pie charts are fine for comparing many groups." | Angles are hard to compare; with more than about 5 slices or close values, use a bar chart. |

![Plotly bar chart drawn from five raw rows, with Mon/A made of two stacked rectangles 3 and 4](images/04_plotly_bar_rows.png)

---

## 22. ❓ Exam / Viva Questions

<details>
<summary><b>Q1.</b> Name the three Python plotting libraries in this lab and one strength and one weakness of each.</summary>

**Matplotlib:** strength: complete control of every element and every output format; weakness: verbose code. **Seaborn:** strength: one call does grouping, colours, legends and statistics on DataFrames; weakness: fewer chart types, unusual layouts need Matplotlib. **Plotly:** strength: interactive charts (hover, zoom, legend toggling), good for dashboards; weakness: static export needs `kaleido`, and interactive output does not render on GitHub or in printed PDFs.

</details>

<details>
<summary><b>Q2.</b> What is the difference between a Figure and an Axes in Matplotlib?</summary>

The Figure is the whole canvas (size in inches, dpi). An Axes is one plotting area inside it, with its own x-axis, y-axis, title and legend. One Figure can contain many Axes (`plt.subplots(2, 2)` gives 4).

</details>

<details>
<summary><b>Q3.</b> Explain the pyplot style and the object-oriented style.</summary>

pyplot (`plt.plot`, `plt.title`) acts on the "current" Axes that Matplotlib keeps track of; quick for single charts. The OO style gets named objects (`fig, ax = plt.subplots()`) and calls their methods (`ax.plot`, `ax.set_title`); clearer and safer with several Axes or inside functions.

</details>

<details>
<summary><b>Q4.</b> When would you use a histogram, a box plot and a violin plot?</summary>

Histogram: the full shape of one numeric variable. Box plot: compact five-number summary and outliers, especially to compare many groups side by side. Violin: compare groups while still seeing the shape (e.g. two peaks), which a box plot hides.

</details>

<details>
<summary><b>Q5.</b> Define IQR and the 1.5 × IQR outlier rule.</summary>

IQR = Q3 − Q1, the spread of the middle 50 % of the data. A value is an outlier if it is below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR. Box-plot whiskers reach the most extreme values inside these fences; values outside are drawn as separate dots.

</details>

<details>
<summary><b>Q6.</b> What does a KDE show and what does the bandwidth control?</summary>

A KDE is a smooth estimate of the distribution made by placing a small bell curve (kernel) on every data value and adding them, scaled so the area is 1. The bandwidth h is the width of each bell: small h gives a wiggly curve, large h a very smooth one that can merge separate peaks.

</details>

<details>
<summary><b>Q7.</b> Why are correlation heat maps usually drawn with a diverging colormap and vmin = −1, vmax = 1?</summary>

Correlation has a meaningful centre (0) and two directions (positive, negative), which a diverging map shows as two colours meeting at a neutral middle. Fixing the range to −1…1 makes white always mean 0 and blue always mean negative; otherwise the colours stretch to the table's own min and max and mislead.

</details>

<details>
<summary><b>Q8.</b> What does sns.regplot draw?</summary>

A scatter of the points (unless `scatter=False`), the least-squares straight line ŷ = b₀ + b₁x, and a shaded 95 % confidence band for that line.

</details>

<details>
<summary><b>Q9.</b> What is the difference between Seaborn's axes-level and figure-level functions?</summary>

Axes-level functions (`scatterplot`, `histplot`, `boxplot`, `heatmap` …) draw on one Matplotlib Axes and accept `ax=`. Figure-level functions (`relplot`, `displot`, `catplot`, `lmplot`, `pairplot`) create their own Figure, can facet the data into a grid with `col=`/`row=`, and return a grid object rather than an Axes.

</details>

<details>
<summary><b>Q10.</b> How do you save a Matplotlib figure for a report, and a Plotly figure?</summary>

Matplotlib: `fig.savefig("name.png", dpi=300, bbox_inches="tight")` before `plt.show()`, or `.pdf`/`.svg` for vector output. Plotly: `fig.write_html("name.html")` for an interactive file (no extra package), `fig.write_image("name.png")` for a static image (needs kaleido).

</details>

<details>
<summary><b>Q11.</b> Which chart would you use for (a) the share of 4 departments in a budget, (b) monthly revenue over 3 years, (c) the relation between engine size and mileage?</summary>

(a) Pie (few parts of one whole) or a stacked/simple bar chart. (b) Line plot. (c) Scatter plot, optionally with a regression line.

</details>

<details>
<summary><b>Q12.</b> What is a Plotly trace, and how do update_layout and update_traces differ?</summary>

A trace is one drawn data series (one set of points, line or bars); `fig.data` is the list of traces. `update_layout` changes figure-wide settings (title, axis titles, legend, size, theme); `update_traces` changes properties of the traces (marker size, text shown, colours).

</details>

<details>
<summary><b>Q13.</b> What does autopct='%1.1f%%' do in plt.pie?</summary>

It writes each slice's percentage inside the slice, formatted with one decimal place (`%1.1f`), followed by a literal percent sign (`%%`). A slice of 35 % appears as "35.0%".

</details>

<details>
<summary><b>Q14.</b> What is a pair plot and what is on its diagonal?</summary>

A grid of scatter plots of every pair of numeric columns (p columns give p × p cells). The diagonal would plot a column against itself, so it shows each column's distribution (KDE or histogram) instead.

</details>

---

## 23. 📝 Practice Problems

24 problems: 🟢 basic · 🟡 exam-standard · 🔴 advanced. Every number was checked in the notebook.

<details>
<summary><b>P1 🟢 (MCQ).</b> You want to see whether the ages of 1,000 customers are skewed. Which chart? (a) pie (b) line (c) histogram (d) scatter</summary>

**(c) histogram.** It shows the distribution of one numeric variable; skew appears as a long tail on one side. A pie needs parts of a whole, a line needs an ordered x, a scatter needs two numeric variables.

</details>

<details>
<summary><b>P2 🟢 (MCQ).</b> After <code>fig, ax = plt.subplots()</code>, which line sets the title? (a) <code>ax.title("T")</code> (b) <code>ax.set_title("T")</code> (c) <code>fig.title("T")</code> (d) <code>ax.settitle("T")</code></summary>

**(b).** Axes methods that set things start with `set_`. `plt.title("T")` would also work (it acts on the current Axes); `fig.suptitle("T")` titles the whole Figure.

</details>

<details>
<summary><b>P3 🟢 (numerical).</b> Data 1, 3, 4, 4, 6, 8, 9, 10 is drawn with <code>bins=3</code>. Give the bin width, the edges and the counts.</summary>

Width = (10 − 1)/3 = **3**. Edges **1, 4, 7, 10**. Bins: [1, 4): 1, 3 → **2**; [4, 7): 4, 4, 6 → **3** (the value 4 sits on an edge and goes to the bin on its right); [7, 10]: 8, 9, 10 → **3** (the last bin includes 10). Check: 2 + 3 + 3 = 8. ✓ `np.histogram([1,3,4,4,6,8,9,10], bins=3)` → `(array([2, 3, 3]), array([ 1.,  4.,  7., 10.]))`.

</details>

<details>
<summary><b>P4 🟢 (numerical).</b> A survey of 20 people: tea 9, coffee 6, juice 3, water 2. Give each pie slice's percentage and angle.</summary>

Tea 9/20 = 45 %, 0.45 × 360° = **162°**. Coffee 6/20 = 30 % → **108°**. Juice 3/20 = 15 % → **54°**. Water 2/20 = 10 % → **36°**. Check: 162 + 108 + 54 + 36 = 360°. ✓

</details>

<details>
<summary><b>P5 🟡 (numerical).</b> For 2, 4, 4, 5, 6, 7, 8, 9, 25 find Q1, median, Q3, IQR, the fences, the outliers and the whisker ends (NumPy's rule).</summary>

n = 9, positions 0–8. Median: position 8 × 0.5 = 4 → **6**. Q1: position 8 × 0.25 = 2 → **4**. Q3: position 6 → **8**. IQR = 8 − 4 = **4**. Fences: 4 − 6 = **−2** and 8 + 6 = **14**. Outlier: **25**. Whiskers: lowest value ≥ −2 is **2**; highest value ≤ 14 is **9**.

</details>

<details>
<summary><b>P6 🟡 (numerical).</b> x = 1, 2, 3, 4 and y = 2, 4, 5, 9. Find r and the least-squares line.</summary>

x̄ = 2.5, ȳ = 20/4 = 5. Deviations x: −1.5, −0.5, 0.5, 1.5; y: −3, −1, 0, 4. Products: 4.5, 0.5, 0, 6 → sum **11**. Σ(x − x̄)² = 2.25 + 0.25 + 0.25 + 2.25 = **5**. Σ(y − ȳ)² = 9 + 1 + 0 + 16 = **26**.

b₁ = 11/5 = **2.2**, b₀ = 5 − 2.2 × 2.5 = 5 − 5.5 = **−0.5**, so ŷ = −0.5 + 2.2x. r = 11/√(5 × 26) = 11/√130 = 11/11.402 = **0.965**.

</details>

<details>
<summary><b>P7 🟢 (numerical).</b> A figure with <code>figsize=(6, 4)</code> is saved with <code>dpi=200</code> (no tight bbox). What is its size in pixels?</summary>

6 × 200 = **1200** px wide, 4 × 200 = **800** px high.

</details>

<details>
<summary><b>P8 🟡 (numerical).</b> The 12 delivery times of §9 (12, 15, 17, 18, 21, 22, 22, 24, 27, 29, 33, 41) are drawn with bins 10–20–30–40–50 and <code>density=True</code>. Give the four bar heights and check the area.</summary>

Counts 4, 6, 1, 1; N = 12, w = 10, so N·w = 120. Heights 4/120 = **0.0333**, 6/120 = **0.05**, 1/120 = **0.00833**, 1/120 = **0.00833**. Area = 10 × (4 + 6 + 1 + 1)/120 = 120/120 = **1**. ✓

</details>

<details>
<summary><b>P9 🟡 (numerical).</b> Data 2, 3, 7 with a Gaussian kernel and bandwidth h = 2. Compute the KDE at x = 5. (K(0.5) = 0.35207, K(1) = 0.24197, K(1.5) = 0.12952.)</summary>

Scaled distances (5 − xᵢ)/2: 1.5, 1, −1. Kernel values: 0.12952, 0.24197, 0.24197 (the bell is symmetric, K(−1) = K(1)). Sum = 0.61346. Divide by n·h = 3 × 2 = 6: **f̂(5) = 0.1022**.

</details>

<details>
<summary><b>P10 🟢 (short).</b> <code>fig, axes = plt.subplots(3, 2)</code>. What is <code>axes.shape</code>? How do you reach the bottom-right chart? Which chart is <code>axes.flat[3]</code>?</summary>

Shape **(3, 2)**. Bottom-right: **`axes[2, 1]`** (row 2, column 1, counting from 0). `axes.flat` goes row by row: 0 → [0,0], 1 → [0,1], 2 → [1,0], 3 → **[1,1]** (second row, right column).

</details>

<details>
<summary><b>P11 🟢 (coding).</b> Draw grouped bars for three series (2023, 2024, 2025) over four regions using bar width 0.25.</summary>

Offsets −0.25, 0, +0.25 centre each triple on the region position.

```python
import numpy as np
import matplotlib.pyplot as plt
regions = ["North", "South", "East", "West"]
data = {"2023": [5, 7, 6, 4], "2024": [6, 8, 6, 5], "2025": [7, 8, 7, 6]}
x = np.arange(len(regions))
w = 0.25
fig, ax = plt.subplots()
for k, (year, vals) in enumerate(data.items()):
    ax.bar(x + (k - 1) * w, vals, width=w, label=year)    # k = 0, 1, 2 -> offsets -0.25, 0, +0.25
ax.set_xticks(x, regions)
ax.legend()
plt.show()
```

</details>

<details>
<summary><b>P12 🟡 (debugging).</b> A script saves a blank PNG. Why, and what is the fix?</summary>

```python
plt.plot([1, 2, 3], [4, 1, 5])
plt.show()
plt.savefig("plot.png")
```

`plt.show()` displays the Figure and, once the window is closed, the Figure is closed too. `plt.savefig` then creates and saves a new, empty Figure. **Fix:** call `plt.savefig("plot.png")` (or better `fig.savefig`) **before** `plt.show()`.

</details>

<details>
<summary><b>P13 🟢 (MCQ).</b> By default, the bar heights in <code>sns.barplot(data=df, x="city", y="price")</code> are: (a) counts of rows (b) sums of price (c) means of price (d) medians of price</summary>

**(c) means**, with 95 % confidence-interval error bars. Use `estimator="sum"` or `estimator="median"` to change it, and `sns.countplot` for counts.

</details>

<details>
<summary><b>P14 🟡 (short).</b> <code>sns.lineplot</code> is given day = 1, 1, 2, 2, 3, 3 and temp = 20, 24, 22, 26, 25, 29. Which y values does the line pass through, and what is the shaded band?</summary>

It averages repeated x values: day 1 → (20 + 24)/2 = **22**, day 2 → (22 + 26)/2 = **24**, day 3 → (25 + 29)/2 = **27**. The band is the 95 % confidence interval of each mean (bootstrapped). `errorbar=None` removes it.

</details>

<details>
<summary><b>P15 🟡 (short).</b> Rows (Mon, A, 3), (Mon, A, 4), (Mon, B, 5), (Tue, A, 2), (Tue, B, 6) with columns day, shop, sales are drawn with <code>px.bar(df, x="day", y="sales", color="shop", barmode="group")</code>. How tall is the Mon/A bar? How do you show the mean instead?</summary>

Plotly draws one rectangle per row and piles those with the same x and colour: Mon/A = 3 + 4 = **7** (two rectangles). For the mean: `m = df.groupby(["day", "shop"], as_index=False)["sales"].mean()` then `px.bar(m, x="day", y="sales", color="shop", barmode="group")`, giving Mon/A = **3.5**.

</details>

<details>
<summary><b>P16 🟢 (MCQ).</b> Best colormap for a correlation matrix? (a) <code>viridis</code> (b) <code>tab10</code> (c) <code>coolwarm</code> with vmin=−1, vmax=1 (d) <code>jet</code></summary>

**(c).** Correlation is centred on 0 with two signs, so a diverging map with a fixed symmetric range is right. `viridis` is sequential (no centre), `tab10` is for categories, `jet` has misleading bright bands.

</details>

<details>
<summary><b>P17 🟡 (short).</b> Exam marks of two sections have the same median (55) and nearly the same quartiles, but in section B most students scored either about 35 or about 75. Which plot reveals this, and why does the box plot fail?</summary>

A **violin plot** (or histogram/KDE per section): its width shows two bulges for section B. The box plot uses only five numbers (min/max within fences, Q1, median, Q3), which can be equal for one-peak and two-peak data.

</details>

<details>
<summary><b>P18 🟢 (coding).</b> Make an interactive pair plot of the four iris measurements coloured by species.</summary>

```python
import plotly.express as px
iris = px.data.iris()                      # bundled with Plotly, works offline
fig = px.scatter_matrix(iris, dimensions=["sepal_length", "sepal_width", "petal_length", "petal_width"],
                        color="species")
fig.show()
```

</details>

<details>
<summary><b>P19 🔴 (short).</b> What does Anscombe's quartet teach, and which summary numbers do its four sets share?</summary>

Identical summary statistics can hide completely different data: a straight trend, a curve, a line with one outlier, and a vertical stack plus one extreme point. All four share mean of x 9, mean of y 7.50, variance of x 11, variance of y ≈ 4.12–4.13, r ≈ 0.816 and the line y = 3 + 0.5x. Lesson: always plot before summarising or modelling.

</details>

<details>
<summary><b>P20 🟢 (short).</b> Pick a chart for each: (a) heights of 500 students; (b) correlations among 8 features; (c) number of orders per weekday; (d) daily website visits over 2 years; (e) salary spread in 5 departments; (f) advertising spend vs sales for 60 shops.</summary>

(a) histogram (or KDE); (b) correlation heat map; (c) bar chart (counts); (d) line plot; (e) box or violin plot, one per department; (f) scatter plot with a regression line.

</details>

<details>
<summary><b>P21 🟡 (coding).</b> A wide table has columns <code>year</code>, <code>Delhi</code>, <code>Mumbai</code>, <code>Pune</code> (rainfall). Convert it so that <code>sns.lineplot(..., hue="city")</code> draws one line per city.</summary>

```python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
wide = pd.DataFrame({"year": [2021, 2022, 2023], "Delhi": [800, 750, 900],
                     "Mumbai": [2200, 2400, 2300], "Pune": [700, 650, 720]})
long = wide.melt(id_vars="year", var_name="city", value_name="rain_mm")
print(long.shape)        # (9, 3): 3 years x 3 cities
sns.lineplot(data=long, x="year", y="rain_mm", hue="city", marker="o")
plt.show()
```

</details>

<details>
<summary><b>P22 🔴 (numerical).</b> Two bars show 92 and 95 with the y-axis starting at 90. How many times taller does the second bar look, and what is the true ratio?</summary>

Visible heights 92 − 90 = 2 and 95 − 90 = 5, so it **looks 5/2 = 2.5 times** taller. The true ratio is 95/92 = **1.033** (3.3 % more). Bar charts must start at 0.

</details>

<details>
<summary><b>P23 🟢 (short).</b> A machine has no internet and no kaleido. How can you share an interactive Plotly chart, and how could you get a static image?</summary>

`fig.write_html("chart.html")` (default `include_plotlyjs=True` embeds the library, so it opens offline in any browser). For a static image: install kaleido (`pip install kaleido`, plus a Chrome/Chromium browser) and call `fig.write_image("chart.png")`, or use the camera button in the chart's toolbar to download a PNG, or redraw the same chart with Matplotlib/Seaborn and `savefig`.

</details>

<details>
<summary><b>P24 🟡 (coding).</b> With plain Matplotlib, draw iris sepal length vs sepal width coloured by species, with a legend, in one loop.</summary>

```python
import matplotlib.pyplot as plt
import plotly.express as px
iris = px.data.iris()
fig, ax = plt.subplots()
for species, group in iris.groupby("species"):
    ax.scatter(group["sepal_length"], group["sepal_width"], label=species, alpha=0.7)
ax.set_xlabel("Sepal length (cm)")
ax.set_ylabel("Sepal width (cm)")
ax.legend(title="Species")
plt.show()
```

Each `scatter` call is one group with its own `label`, so the legend lists the three species.

</details>

---

## 24. 🧾 Cheat Sheet

| Task | Matplotlib (OO) | Seaborn | Plotly Express |
|---|---|---|---|
| set up | `fig, ax = plt.subplots(figsize=(w, h))` | `sns.set_theme(style="whitegrid")` | `import plotly.express as px` |
| line | `ax.plot(x, y, marker="o", ls="--", label=…)` | `sns.lineplot(data=df, x=, y=, hue=)` | `px.line(df, x=, y=, color=, markers=True)` |
| scatter | `ax.scatter(x, y, c=, s=, alpha=)` | `sns.scatterplot(data=df, x=, y=, hue=, style=, size=)` | `px.scatter(df, x=, y=, color=, size=, hover_data=)` |
| regression line | `b1, b0 = np.polyfit(x, y, 1)` then `ax.plot` | `sns.regplot(...)`, `sns.lmplot(..., hue=)` | `px.scatter(..., trendline="ols")` |
| bar | `ax.bar(cats, vals)`, `ax.barh`, `bottom=` | `sns.barplot` (mean), `sns.countplot` (count) | `px.bar(df, x=, y=, color=, barmode="group")` |
| pie | `ax.pie(vals, labels=, autopct="%1.1f%%", startangle=90)` | none | `px.pie(df, names=, values=, hole=)` |
| histogram | `ax.hist(x, bins=20, density=, edgecolor=)` | `sns.histplot(data=df, x=, bins=, kde=True, hue=)` | `px.histogram(df, x=, nbins=, color=)` |
| KDE | `s.plot(kind="kde")` | `sns.kdeplot(data=df, x=, bw_adjust=)` | no `px` function; `plotly.figure_factory.create_distplot([x], ["name"])` |
| box | `ax.boxplot(list_of_arrays, tick_labels=)` | `sns.boxplot(data=df, x=, y=, hue=)` | `px.box(df, x=, y=, color=, points="all")` |
| violin | `ax.violinplot(list_of_arrays)` | `sns.violinplot(..., inner="box")` | `px.violin(df, x=, y=, box=True)` |
| strip / swarm | | `sns.stripplot`, `sns.swarmplot` | `px.strip(df, x=, y=)` |
| heat map | `im = ax.imshow(M, cmap=, vmin=, vmax=)`; `fig.colorbar(im)` | `sns.heatmap(M, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)` | `px.imshow(M, text_auto=".2f", zmin=, zmax=)` |
| pair plot | `pd.plotting.scatter_matrix(df)` | `sns.pairplot(df, hue=, corner=True)` | `px.scatter_matrix(df, dimensions=[…], color=)` |
| grid of charts | `fig, axes = plt.subplots(r, c, sharex=True)`; `axes[i, j]` | `ax=axes[i, j]`; figure-level `col=`, `row=` | `facet_col=`, `facet_row=`; `make_subplots` |
| labels | `ax.set_title`, `ax.set_xlabel`, `ax.set_ylabel`, `ax.legend()` | `ax.set(xlabel=, ylabel=, title=)` | `title=`, `labels={…}`, `fig.update_layout(...)` |
| limits, ticks | `ax.set_xlim`, `ax.set_xticks(pos, labels)`, `ax.tick_params(rotation=45)` | same, on the returned `ax` | `fig.update_xaxes(range=[a, b])` |
| annotate | `ax.text`, `ax.annotate`, `ax.axhline`, `ax.bar_label` | same | `fig.add_annotation`, `fig.add_hline` |
| save | `fig.savefig("f.png", dpi=200, bbox_inches="tight")` | `g.savefig(...)` for figure-level | `fig.write_html("f.html")`; `fig.write_image("f.png")` (kaleido) |
| show | `plt.show()` | `plt.show()` | `fig.show()` |
| reshape | | `df.melt(id_vars=…)` wide → long | `df.pivot(index=, columns=, values=)` long → wide |
| pandas shortcut | `df.plot(kind="line" / "bar" / "hist" / "box" / "scatter" / "pie" / "kde")` | | |

**Formulas**

| Quantity | Formula |
|---|---|
| bin width | $`w = (\max - \min)/k`$ |
| density-histogram height | count ÷ ($`N \times w`$); total area = 1 |
| pie share and angle | $`n_i/N \times 100\,\%`$, $`n_i/N \times 360^\circ`$ |
| quartile position (NumPy rule) | $`(n-1)p`$ in the sorted data, interpolate between neighbours |
| IQR and fences | IQR = Q3 − Q1; fences Q1 − 1.5·IQR and Q3 + 1.5·IQR |
| Pearson r | $`r = \sum (x_i-\bar{x})(y_i-\bar{y}) \,/\, \sqrt{\sum (x_i-\bar{x})^2 \sum (y_i-\bar{y})^2}`$ |
| least-squares line | $`b_1 = \sum (x_i-\bar{x})(y_i-\bar{y}) / \sum (x_i-\bar{x})^2`$, $`b_0 = \bar{y} - b_1\bar{x}`$ |
| KDE | $`\hat{f}(x) = \frac{1}{nh}\sum_i K\big((x-x_i)/h\big)`$ |
| image size | pixels = inches × dpi |

**Chart choice in one line each:** one numeric → histogram/KDE/box · one categorical → count bar · two numeric → scatter · time → line · category vs numeric → bar (one number) or box/violin (distribution) · parts of a whole → pie (≤ 5) or stacked bar · many numeric → heat map / pair plot.

---

## 25. 📚 Go Deeper

* [Matplotlib: Quick start guide](https://matplotlib.org/stable/users/explain/quick_start.html): Figure, Axes, the two coding styles, with pictures.
* [Matplotlib gallery](https://matplotlib.org/stable/gallery/index.html): hundreds of charts, each with its code.
* [Matplotlib: Choosing colormaps](https://matplotlib.org/stable/users/explain/colors/colormaps.html): sequential, diverging and qualitative maps explained.
* [Seaborn tutorial](https://seaborn.pydata.org/tutorial.html) and its [overview of plotting functions](https://seaborn.pydata.org/tutorial/function_overview.html) (axes-level vs figure-level).
* [Seaborn: Statistical estimation and error bars](https://seaborn.pydata.org/tutorial/error_bars.html): what the bands and error bars in `lineplot` and `barplot` mean.
* [Plotly Express in Python](https://plotly.com/python/plotly-express/) and [Bar charts in Python](https://plotly.com/python/bar-charts/) (one rectangle per row, barmodes).
* [Plotly: Static image export](https://plotly.com/python/static-image-export/): kaleido and `write_image`.
* VanderPlas, [*Python Data Science Handbook*, ch. 4: Visualization with Matplotlib](https://jakevdp.github.io/PythonDataScienceHandbook/04.00-introduction-to-matplotlib.html) (free online).
* Claus O. Wilke, [*Fundamentals of Data Visualization*](https://clauswilke.com/dataviz/) (free online book): which chart for which data, and how charts mislead.
* [From Data to Viz](https://www.data-to-viz.com/): a decision tree that picks a chart from your data types.
* [Anscombe's quartet (Wikipedia)](https://en.wikipedia.org/wiki/Anscombe%27s_quartet): the data and its history.
* Corey Schafer, [Matplotlib Tutorial (Part 1): Creating and Customizing Our First Plots](https://www.youtube.com/watch?v=UO98lJQ3QGI) and [Part 7: Scatter Plots](https://www.youtube.com/watch?v=zZZ_RCwp49g) (YouTube).

---

## Appendix: Errors in the Class Material

* **"Plotly requires an internet connection for full interactivity."** It does not. The plotly.js library is bundled inside the Python package, so `fig.show()` in a notebook and files saved with `fig.write_html()` are fully interactive offline. Only `write_html(..., include_plotlyjs="cdn")` produces a file that needs the internet to load the library.
* **"Seaborn: limited customization compared to Matplotlib."** Overstated. Seaborn's axes-level functions draw on a Matplotlib Axes and return it, so every Matplotlib customisation (titles, limits, ticks, annotations, saving) still applies. The real limit is that figure-level functions (`relplot`, `displot`, `catplot`, `pairplot`) manage their own Figure and cannot be placed in a custom subplot grid.
* **The Seaborn example calls `plt.xlabel`, `plt.ylabel`, `plt.title` and `plt.show` but imports only `seaborn`.** Run on its own it fails with `NameError: name 'plt' is not defined`. Add `import matplotlib.pyplot as plt`.
* **Pie chart task: "Sunday having the largest share and Friday the smallest."** In the `tips` data Saturday is largest: Thur 62 (25.4 %), Fri 19 (7.8 %), Sat **87 (35.7 %)**, Sun 76 (31.1 %). Friday is indeed the smallest.

---

⬅️ **Previous:** [03 · Feature Engineering](03-Feature-Engineering.md) · ➡️ **Next:** [05 · Descriptive Statistics](05-Descriptive-Statistics.md)
