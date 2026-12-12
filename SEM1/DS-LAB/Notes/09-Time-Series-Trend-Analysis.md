# 09 · Time-Series Trend Analysis

> **Course:** Data Analytics Laboratory · Dept. of DS & AI · IIIT Dharwad
>
> **Topic:** What a time series is, its four components (trend, seasonality, cycles, noise), plotting and reading trends, why trend analysis matters, fitting and interpreting a straight-line trend with scikit-learn, and the traps (seasonality posing as a trend, extrapolation); plus moving averages, decomposition and residual-based anomaly detection.
>
> **Figures / code:** figures from [`code/figures_09.py`](code/figures_09.py); every number in this note was computed with Python (pandas 3.0, scikit-learn 1.9, statsmodels 0.14). All data are synthetic, generated with NumPy. Longer, runnable versions of every example are in [`code/09_time_series_trend_deep_dive.ipynb`](code/09_time_series_trend_deep_dive.ipynb).
>
> **Difficulty tags:** 🟢 core · 🟡 needs practice / exam-standard · 🔴 advanced / beyond the syllabus

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [What Is a Time Series?](#2-what-is-a-time-series-)
3. [The Components of a Time Series](#3-the-components-of-a-time-series-)
4. [Plotting and Understanding Trends](#4-plotting-and-understanding-trends-)
5. [Why Trend Analysis Matters](#5-why-trend-analysis-matters-)
6. [Fitting a Linear Trend](#6-fitting-a-linear-trend-)
7. [Interpreting and Using the Trend Model](#7-interpreting-and-using-the-trend-model-)
8. [When a Straight-Line Trend Misleads](#8-when-a-straight-line-trend-misleads-)
9. [Moving Averages](#9-moving-averages-)
10. [Decomposition: Trend, Season and Residual](#10-decomposition-trend-season-and-residual-)
11. [Residuals and Anomaly Detection](#11-residuals-and-anomaly-detection-)
12. [Testing a Trend Forecast Honestly](#12-testing-a-trend-forecast-honestly-)
13. [Common Confusions](#13-️-common-confusions)
14. [Exam / Viva Questions](#14--exam--viva-questions)
15. [Practice Problems](#15--practice-problems)
16. [Cheat Sheet](#16--cheat-sheet)
17. [Go Deeper](#17--go-deeper)
18. [Appendix: Errors in the Class Material](#appendix-errors-in-the-class-material)

---

## 1. Big Picture

> **A time series is data with a clock attached.** The question "where is this heading?" is answered by separating the slow, long-term direction (the **trend**) from the regular ups and downs (**seasonality**, **cycles**) and the random jitter (**noise**).

A shop owner looking at four years of monthly sales sees a zig-zag: high in spring, low in autumn, a little higher every year. Two questions matter for planning: *is the business growing, and by how much per month?* and *was last month's dip normal for the season, or a sign of trouble?* Trend analysis answers both.

```mermaid
flowchart LR
    D["Dated observations<br/>(t, value)"] --> P["Plot it<br/>(line plot)"]
    P --> C["Spot the components:<br/>trend, season, cycle, noise"]
    C --> L["Fit a trend<br/>(straight line or moving average)"]
    L --> I["Interpret slope<br/>and intercept"]
    L --> F["Forecast the<br/>next periods"]
    L --> R["Residuals:<br/>spot anomalies"]
```

The main tool is the **linear regression** of [Note 06](06-Linear-Regression-and-Gradient-Descent.md), with time as the input. This note assumes only the one-line summary: *least squares finds the straight line* $`\hat{y} = c + m x`$ *that makes the sum of squared vertical gaps to the data as small as possible.*

---

## 2. What Is a Time Series? 🟢

### Intuition

A diary of numbers. Each entry has a date and a value, and the entries are kept in date order. Tear out the pages and shuffle them, and you lose the story: you can no longer say whether things are improving.

### Definition

A **time series** is a sequence of data points recorded in **chronological order** at successive time points, usually equally spaced. It has two parts:

- the **time** t: a second, minute, hour, day, month, quarter or year;
- the **value** $`x_t`$ (read "x at time t"): the measurement observed at time t.

Examples:

| Series | Time step | Field |
|---|---|---|
| Stock price, exchange rate | hourly or daily | finance |
| Temperature, rainfall | daily | meteorology |
| Sales revenue, shop footfall | monthly | retail |
| ECG voltage, heart rate, blood pressure | milliseconds to hours | healthcare |
| Electricity demand | every 15 minutes | utilities |

### What makes time series special

1. **Order matters.** In a table of students, the row order is arbitrary. In a time series, swapping two rows changes the meaning.
2. **Spacing matters.** "Monthly" data with a missing month, or daily data with weekends skipped, must be handled consciously.
3. **Values are not independent.** Today's temperature is close to yesterday's; this month's sales depend partly on last month's. Most statistics in [Note 05](05-Descriptive-Statistics.md) assume independent observations; time series break that assumption. (The dependence of a series on its own past values is called **autocorrelation**.)

### In pandas: a DatetimeIndex

pandas stores time series with dates as the index (a **DatetimeIndex**), which unlocks date-aware tools.

```python
import numpy as np
import pandas as pd

months = pd.date_range(start="2024-01-01", periods=6, freq="MS")   # "MS" = month start
sales = pd.Series([120, 132, 129, 141, 150, 147], index=months, name="sales")
print(sales)
# 2024-01-01    120
# 2024-02-01    132
# 2024-03-01    129
# 2024-04-01    141
# 2024-05-01    150
# 2024-06-01    147
# Freq: MS, Name: sales, dtype: int64

print(sales.index.month.tolist())          # [1, 2, 3, 4, 5, 6]
print(sales["2024-03":"2024-05"].tolist())  # [129, 141, 150]  -> slice by date
```

Real files usually store dates as text. Convert them with `pd.to_datetime` and make them the index:

```python
import pandas as pd

df = pd.DataFrame({"Month": ["2024-01-01", "2024-02-01", "2024-03-01"], "Sales": [120, 132, 129]})
df["Month"] = pd.to_datetime(df["Month"])
df = df.set_index("Month").sort_index()     # sort: time series must be in date order
print(df.index.dtype)                       # datetime64[us]
```

| `freq` code | Meaning |
|---|---|
| `"D"` | calendar day |
| `"W"` | week (ending Sunday) |
| `"MS"` / `"ME"` | month start / month end |
| `"QS"` | quarter start |
| `"YS"` | year start |
| `"h"` | hour |

> 💡 **Where this is used:** every dashboard with a "last 12 months" chart, every stock-market app, every smart-meter and fitness-tracker app is built on time-indexed data like this.

---

## 3. The Components of a Time Series 🟢

### Intuition

Think of the sea at a beach over a month. The **tide** rises and falls twice a day like clockwork (seasonality). The **sea level** creeps up slowly over decades (trend). **Storms** come and go irregularly, lasting days (cycles). Each individual **wave** is random (noise). The height of the water at any moment is all four added together.

![The four components and their sum](images/09_components.png)

### The four components

| Component | What it is | Interval | Examples |
|---|---|---|---|
| **Trend** ($`T_t`$) | the long-term direction: increasing, decreasing or flat; can be linear (straight) or nonlinear (curved) | whole series | rising global temperature; growing smartphone sales; a shrinking landline market |
| **Seasonality** ($`S_t`$) | a pattern that repeats at a **fixed, known** interval tied to the calendar or clock | fixed: day, week, year | heater sales every winter; ice-cream every summer; shop traffic every weekend; electricity at 7 pm |
| **Cycle** ($`C_t`$) | rises and falls that are **not** of fixed length, usually lasting more than a year, often driven by the economy or environment | variable, typically 2–10 years | business cycles (boom and recession), GDP growth, inflation, El Niño |
| **Noise / irregular** ($`\varepsilon_t`$) | random fluctuations and one-off shocks not explained by the others | none | a stock jumping on surprise news; a one-day strike; measurement error |

**Seasonality vs cycle** is the classic exam question. The test is the **interval**: if you can say in advance "it peaks every December" (a fixed calendar period), it is seasonal. If the peaks come at irregular gaps you cannot predict from the calendar ("recessions happen every few years"), it is cyclical.

### The additive model

The simplest way to combine the components is to add them:

```math
x_t = T_t + S_t + C_t + \varepsilon_t
```

Each term is in the units of the data (e.g. units sold). In practice trend and cycle are often merged into one "trend-cycle" term, because with a few years of data they cannot be told apart.

**A multiplicative model** 🔴, $`x_t = T_t \times S_t \times \varepsilon_t`$, is used when the seasonal swings **grow with the level** (a shop selling 100 units swings by ±10, the same shop at 1,000 units swings by ±100). There the seasonal factor is a percentage, e.g. $`S_t = 1.2`$ means "20 % above trend". Taking logarithms turns a multiplicative model into an additive one.

### Building a series from components

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
idx = pd.date_range("2021-01-01", periods=48, freq="MS")   # 4 years of months
t = np.arange(48)                                           # 0, 1, ..., 47

trend = 200 + 3 * t                                         # +3 units every month
season = 25 * np.sin(2 * np.pi * t / 12)                    # repeats every 12 months
noise = rng.normal(0, 8, 48)                                # random, std 8
sales = pd.Series((trend + season + noise).round(1), index=idx, name="sales")
print(sales.head(6).tolist())    # [202.4, 207.2, 233.7, 241.5, 218.0, 217.1]
```

This 48-month series (call it the **running example**) is used for the rest of the note. Because it was built by hand, we know the truth: a trend of exactly +3 units per month. That lets us check how well each method recovers it.

> 💡 **Where this is used:** retailers plan stock around seasonality (school uniforms in May–June, sweets before Diwali); central banks watch cycles; climate scientists separate the warming trend from El Niño cycles and yearly seasons.

---

## 4. Plotting and Understanding Trends 🟢

### Always plot first

Before any modelling, **look at the series**. A **line plot** (time on the x-axis, value on the y-axis, points joined in time order) is the standard picture, because the joining lines show the order.

![Line plot of the running example](images/09_line_plot.png)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
idx = pd.date_range("2021-01-01", periods=48, freq="MS")
t = np.arange(48)
sales = pd.Series((200 + 3 * t + 25 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 8, 48)).round(1), index=idx)

plt.figure(figsize=(9, 4))
plt.plot(sales.index, sales.values, marker="o", markersize=3)
plt.title("Monthly sales"); plt.xlabel("month"); plt.ylabel("sales (units)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

### What to look for

Read the plot with a checklist:

1. **Overall trend:** does the series drift up, down, or stay level? Here: clearly up, from about 200 to about 330.
2. **Seasonality:** is there a shape that repeats at a fixed interval? Here: a peak every spring (March–May) and a trough every autumn (September–October).
3. **Cycles:** longer, irregular waves? None visible in 4 years here.
4. **Sudden jumps or drops** (level shifts, outliers): one-off events worth investigating.
5. **Changing spread:** do the swings get bigger as the level rises? If so, think multiplicative.

### Quick numerical summaries

**Yearly averages** remove the season (each year contains every month once), so they show the trend in a few numbers. **Month-of-year averages** show the seasonal shape.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
idx = pd.date_range("2021-01-01", periods=48, freq="MS")
t = np.arange(48)
sales = pd.Series((200 + 3 * t + 25 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 8, 48)).round(1), index=idx)

print(sales.resample("YS").mean().round(1).tolist())        # [215.4, 253.3, 290.6, 325.3]
print(sales.groupby(sales.index.month).mean().round(1).tolist())
# [253.6, 267.3, 283.5, 290.2, 286.8, 278.9, 277.0, 261.4, 255.2, 251.8, 269.5, 278.4]
```

The yearly means rise by about 38, 37 and 35: roughly 36 per year, or 3 per month, matching the true trend. The month-of-year means peak in April (290.2) and bottom out in October (251.8). (These month averages mix in some trend, since later months of each year sit higher on the trend line; §10 removes the trend properly.)

`resample("YS")` groups by calendar year (`"QS"` by quarter, `"MS"` by month); `.mean()` or `.sum()` then aggregates each group.

---

## 5. Why Trend Analysis Matters 🟢

Knowing the direction and speed of change turns a chart into a decision.

| Use | Question it answers | Example |
|---|---|---|
| **Business forecasting** | where will we be next quarter? | projecting next year's sales from the past 4 years |
| **Capacity planning** | when must we scale up or down? | a cloud service adding servers before traffic outgrows them; a hospital planning beds |
| **Anomaly detection** | is this value unusual for this time? | a sales drop far below trend flags a supply or pricing problem (§11) |
| **Strategic decisions** | is the market growing or shrinking? | shifting marketing spend from a declining product to a growing one |

Two typical use cases:

- A **retailer** sees a rising trend plus a strong December peak, so it increases inventory **before** the expected seasonal spike, scaled up by the year's growth.
- A **financial analyst** models the **long-term growth** of an asset (a company's revenue, a pension fund), ignoring month-to-month noise, to judge whether it is on track.

---

## 6. Fitting a Linear Trend 🟢

### Intuition

Lay a ruler across the line plot so that it follows the general direction of the zig-zag, with as much of the zig-zag above it as below. That ruler is the linear trend. Least squares does this objectively.

### The model

```math
y = m x + c
```

- x is the **time index**: 0 for the first period, 1 for the second, …, n − 1 for the last (e.g. month number).
- y is the variable being tracked (e.g. sales).
- m is the **slope**: the average change in y per time step (rate of change over time).
- c is the **intercept**: the trend's value at time 0, i.e. the estimated starting level.

This is exactly simple linear regression ([Note 06](06-Linear-Regression-and-Gradient-Descent.md)) with time as the only feature. In regression notation, c is $`b_0`$ and m is $`b_1`$:

```math
m = \frac{\sum_{t}(x_t - \bar{x})(y_t - \bar{y})}{\sum_{t}(x_t - \bar{x})^2}, \qquad c = \bar{y} - m\,\bar{x}
```

where $`\bar{x}`$ is the average time index and $`\bar{y}`$ the average value.

**Why a time index and not the dates?** Regression needs numbers. Dates like 2024-03-01 are not numbers, so they are replaced by 0, 1, 2, …. Any equally spaced numbering works; this choice makes the slope "per period" and the intercept "the level at the first period".

### Assumptions

A straight-line trend makes sense when:

- the relationship between time and the value is **linear** (it grows by roughly the same amount each period, not by the same percentage);
- the data are **homoscedastic**: the scatter around the trend is about the same size throughout (not growing over time);
- the leftover ups and downs (residuals) have no strong pattern; in particular, strong seasonality can bias the slope (§8).

### Worked example 6.1: six months by hand 🟢

A new café's monthly customers (in hundreds) for January to June:

| Month | x | y | $`x - \bar{x}`$ | $`y - \bar{y}`$ | product | $`(x - \bar{x})^2`$ |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Jan | 0 | 50 | −2.5 | −10 | 25.0 | 6.25 |
| Feb | 1 | 55 | −1.5 | −5 | 7.5 | 2.25 |
| Mar | 2 | 56 | −0.5 | −4 | 2.0 | 0.25 |
| Apr | 3 | 64 | 0.5 | 4 | 2.0 | 0.25 |
| May | 4 | 64 | 1.5 | 4 | 6.0 | 2.25 |
| Jun | 5 | 71 | 2.5 | 11 | 27.5 | 6.25 |
| **sum** | 15 | 360 | 0 | 0 | **70.0** | **17.5** |

1. Means: $`\bar{x} = 15/6 = 2.5`$; $`\bar{y} = 360/6 = 60`$.
2. Slope: $`m = 70/17.5 = 4`$. Customers grow by 4 hundred (400) per month on average.
3. Intercept: $`c = 60 - 4 \times 2.5 = 60 - 10 = 50`$. The trend starts at 50 hundred in January.
4. Trend line: $`\hat{y} = 50 + 4x`$, giving fitted values 50, 54, 58, 62, 66, 70.
5. Residuals $`y - \hat{y}`$: 0, 1, −2, 2, −2, 1 (sum 0 ✓).
6. Fit quality: SSE = 0 + 1 + 4 + 4 + 4 + 1 = 14; total sum of squares = 100 + 25 + 16 + 16 + 16 + 121 = 294; R² = 1 − 14/294 = 0.952. The trend explains 95 % of the month-to-month variation.
7. Forecast July, August, September (x = 6, 7, 8): 50 + 24 = 74, 50 + 28 = 78, 50 + 32 = 82.

### With scikit-learn

The three steps: (1) convert the time index to numbers 0 … n − 1, (2) fit `LinearRegression` with time as the feature and the value as the target, (3) predict and plot the trend line.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Running example: 48 months
rng = np.random.default_rng(42)
idx = pd.date_range("2021-01-01", periods=48, freq="MS")
t = np.arange(48)
data = pd.DataFrame({"Sales": (200 + 3 * t + 25 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 8, 48)).round(1)},
                    index=idx)

# 1. numeric time index 0 .. n-1
data["Time"] = np.arange(len(data))

# 2. fit: Time is the feature (2-D, double brackets), Sales the target
X = data[["Time"]]
y = data["Sales"]
model = LinearRegression().fit(X, y)
data["Trend"] = model.predict(X)

print("Slope:", round(model.coef_[0], 3))          # Slope: 2.829
print("Intercept:", round(model.intercept_, 2))    # Intercept: 204.66
print("R2:", round(model.score(X, y), 3))          # R2: 0.82

# 3. plot actual and trend
plt.figure(figsize=(10, 4))
plt.plot(data.index, data["Sales"], label="Actual", color="blue")
plt.plot(data.index, data["Trend"], label="Linear trend", linestyle="--", color="red")
plt.legend(); plt.xlabel("Date"); plt.ylabel("Sales"); plt.grid(True)
plt.show()
```

![Linear trend with a 6-month forecast](images/09_linear_trend_forecast.png)

The fitted slope is 2.83 units per month, close to the true +3 that built the data. It is not exact because the noise and the incomplete last seasonal swing pull it slightly.

> 💡 **Where this is used:** "year-over-year growth" figures in company reports, the warming rate of °C per decade in climate reports, and the "trend line" button in Excel and Google Sheets are all least-squares lines against time.

---

## 7. Interpreting and Using the Trend Model 🟢

### Reading the coefficients

```python
import numpy as np
from sklearn.linear_model import LinearRegression

t = np.arange(6).reshape(-1, 1)                     # worked example 6.1
customers = np.array([50, 55, 56, 64, 64, 71])
model = LinearRegression().fit(t, customers)
print("Slope:", round(model.coef_[0], 4))           # Slope: 4.0       -> the m in y = m x + c
print("Intercept:", round(model.intercept_, 4))     # Intercept: 50.0  -> the c
```

- **Slope (m):**
  - **positive** slope = upward trend; **negative** slope = downward trend; near zero = flat.
  - The number is the **average change per time step**, in the units of y. For the running example, m = 2.83 means sales grow by about 2.83 units per month on average; over a year that is 2.83 × 12 ≈ 33.9 units.
  - Business reading: a positive slope of 500 on monthly sales means that, on average, sales increase by 500 units each month.
- **Intercept (c):**
  - the trend's value at time 0, i.e. the **estimated starting level** (here about 204.7 units in January 2021).
  - It is the *trend's* value, not the actual first observation (202.4).

### The intercept depends on where time starts

The slope does not depend on how time is numbered (as long as the spacing is 1 period), but the intercept does:

| Time index | Slope | Intercept | Meaning of the intercept |
|---|:-:|:-:|---|
| 0, 1, 2, … (Jan = 0) | 4 | 50 | trend level in January |
| 1, 2, 3, … (Jan = 1) | 4 | 46 | trend level one month **before** January |
| days since start (0, 31, 60, …) | 0.0929 per **day** (running example) | 204.78 | level on the first day |
| `date.toordinal()` (≈ 738,000) | 0.0929 per day | −68,337 | level in the year 1 AD: meaningless |

(The first two rows use worked example 6.1, the last two the running example.) Lesson: number time from 0 at the first observation, in the period you want the slope expressed in.

### Forecasting

To forecast k periods ahead, plug the future time index into the line.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(42)
t = np.arange(48)
sales = (200 + 3 * t + 25 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 8, 48)).round(1)
model = LinearRegression().fit(pd.DataFrame({"Time": t}), sales)

future = pd.DataFrame({"Time": np.arange(48, 54)})                 # Jan-Jun 2025
future.index = pd.date_range("2025-01-01", periods=6, freq="MS")
future["Forecast"] = model.predict(future[["Time"]]).round(1)
print(future["Forecast"].tolist())   # [340.4, 343.3, 346.1, 348.9, 351.7, 354.6]
```

A straight-line forecast gives the **trend** only. Actual spring sales will be higher (spring is the seasonal peak) and autumn sales lower. A forecast that should include the season adds the seasonal component back (§10).

### How good is the trend fit?

R² (from [Note 06](06-Linear-Regression-and-Gradient-Descent.md)) says what share of the variation the straight line explains: 0.82 here. The other 18 % is mostly seasonality, plus noise. A low R² does not mean the trend is wrong; it can simply mean the series has strong seasonality.

---

## 8. When a Straight-Line Trend Misleads 🟡

### Trap 1: seasonality posing as a trend

The series below was built with **no trend at all**: a flat level of 200, a yearly seasonal wave of ±20, and noise, for 24 months. A straight line fitted to it has slope −0.79 per month, "a downward trend of about 9.5 units per year", which is pure fiction.

![A fitted line finds a false slope in a purely seasonal series](images/09_spurious_trend.png)

Why? Least squares compares the first half of the data with the second half. If the series happens to start on a seasonal high and end on a low, the line tilts down. The effect is strongest with few cycles: for a noise-free seasonal wave, the false slope is −3.13 per month with one year of data, −0.78 with two, −0.12 with five and −0.03 with ten (right panel).

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
t = np.arange(24)
flat_seasonal = 200 + 20 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 8, 24)   # no trend!
print(round(np.polyfit(t, flat_seasonal, 1)[0], 3))      # -0.794  <- false "downward trend"

# Fix: give the model one dummy column per calendar month, so the season is not blamed on time
X = pd.get_dummies(pd.Series(t % 12), prefix="m", drop_first=True).astype(float)
X["t"] = t
print(round(LinearRegression().fit(X, flat_seasonal).coef_[-1], 3))   # -0.182  <- much closer to 0
```

**Remedies:**

- use **whole years** of data (whole seasonal cycles), and as many as possible;
- fit the trend to **yearly averages** or to a **12-month moving average** (§9), which have no season left in them;
- add **month dummies** to the regression (above; the leftover −0.18 is noise);
- decompose the series first and fit the trend to the trend component (§10).

### Trap 2: extrapolating too far

A straight line goes on forever; real trends bend, saturate or reverse. The café of worked example 6.1 growing by 400 customers a month cannot continue for ten years. Forecast only a short way ahead (a few periods, a small fraction of the data's length), and refit as new data arrive.

### Trap 3: a curved trend

If growth is by a fixed **percentage** (compound growth, e.g. 5 % per month), the trend is exponential and a straight line under-predicts at both ends and over-predicts in the middle. Fit a line to log(y) instead, or use a moving average (§9), or a polynomial in t ([Note 07](07-Overfitting-Polynomial-Regression-and-Regularization.md)).

### Trap 4: shuffled train/test splits

For ordinary data we shuffle before splitting. For a time series that would let the model "see the future": it trains on December and is tested on November. Always split **by time**: train on the earlier part, test on the later part (§12).

### Trap 5: correlated residuals

The residuals around a trend line are usually autocorrelated (a high month tends to follow a high month, because of the season). The fitted line is still a sensible summary, but the usual regression standard errors and p-values for the slope assume independent errors and will be over-confident. 🔴

---

## 9. Moving Averages 🔴

### Intuition

To see the general direction of a jumpy line, blur it: replace each point by the average of itself and its neighbours. Short-lived wiggles cancel out; the slow movement survives. A moving average is a flexible trend that can bend, unlike a straight line.

### Definitions

A **simple moving average** of window k averages k consecutive values.

- **Trailing** (one-sided) moving average at time t: the average of the last k values, $`\frac{1}{k}(x_t + x_{t-1} + \dots + x_{t-k+1})`$. Uses only the past, so it can be computed in real time, but it **lags** behind the data.
- **Centred** moving average: the window is placed symmetrically around t, e.g. for k = 3, $`\frac{1}{3}(x_{t-1} + x_t + x_{t+1})`$. No lag, but it needs future values, so it is not available at the very end of the series.
- **2×12 moving average** (for monthly data): a centred 12-month average is centred between two months, so a second 2-term average re-centres it. The result weights the 13 months from t − 6 to t + 6 as

```math
\hat{T}_t = \frac{1}{24}x_{t-6} + \frac{1}{12}\big(x_{t-5} + \dots + x_{t+5}\big) + \frac{1}{24}x_{t+6}
```

  The weights add up to 2/24 + 11/12 = 1. Because the window spans exactly one full year, **every month of the season is included equally, so the seasonal pattern cancels out** and only trend plus a little noise remain.

The window length controls the smoothing: a longer window gives a smoother curve but loses more points at the ends and reacts more slowly to genuine changes. For seasonal data, use a window equal to the seasonal period (12 for monthly, 4 for quarterly, 7 for daily data with a weekly pattern).

### Worked example 9.1: a 3-month moving average 🔴

Café customers (hundreds): 50, 55, 56, 64, 64, 71.

| Month | y | 3-month trailing MA | 3-month centred MA |
|---|:-:|:-:|:-:|
| Jan | 50 | – | – |
| Feb | 55 | – | (50 + 55 + 56)/3 = 53.67 |
| Mar | 56 | (50 + 55 + 56)/3 = 53.67 | (55 + 56 + 64)/3 = 58.33 |
| Apr | 64 | (55 + 56 + 64)/3 = 58.33 | (56 + 64 + 64)/3 = 61.33 |
| May | 64 | (56 + 64 + 64)/3 = 61.33 | (64 + 64 + 71)/3 = 66.33 |
| Jun | 71 | (64 + 64 + 71)/3 = 66.33 | – |

Same numbers, shifted by one month: the trailing average lags the centred one by (k − 1)/2 = 1 month. Both lose k − 1 = 2 values in total.

```python
import pandas as pd

y = pd.Series([50, 55, 56, 64, 64, 71], index=pd.date_range("2024-01-01", periods=6, freq="MS"))
print(y.rolling(window=3).mean().round(2).tolist())               # [nan, nan, 53.67, 58.33, 61.33, 66.33]
print(y.rolling(window=3, center=True).mean().round(2).tolist())  # [nan, 53.67, 58.33, 61.33, 66.33, nan]
```

### On the running example

![Moving averages compared with the straight-line trend](images/09_moving_averages.png)

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
idx = pd.date_range("2021-01-01", periods=48, freq="MS")
t = np.arange(48)
sales = pd.Series((200 + 3 * t + 25 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 8, 48)).round(1), index=idx)

ma3 = sales.rolling(3).mean()                                        # still wiggles with the season
ma2x12 = sales.rolling(12, center=True).mean().rolling(2).mean().shift(-1)   # 2x12: season removed
print(ma2x12.dropna().round(2).head(3).tolist())    # [216.79, 220.43, 224.05]  (Jul, Aug, Sep 2021)
print(ma2x12.notna().sum())                         # 36  -> 6 months lost at each end
```

The 3-month average still swings with the season; the 2×12 average is a smooth, gently rising curve, almost on top of the straight-line trend, because the true trend here really is straight.

> 💡 **Where this is used:** the 50-day and 200-day moving averages on stock charts; the 7-day average of daily COVID-19 cases (removing the weekday reporting pattern); "12-month rolling" totals in company accounts.

---

## 10. Decomposition: Trend, Season and Residual 🔴

### Intuition

Decomposition un-mixes the series into its ingredients, like separating a smoothie back into fruit, milk and ice. **Classical additive decomposition** does it in four steps.

### The steps

For data with seasonal period p (p = 12 for monthly data):

1. **Trend:** compute a centred moving average of window p (a 2×p average when p is even). Call it $`\hat{T}_t`$.
2. **Detrend:** subtract it: $`x_t - \hat{T}_t`$ leaves season + noise.
3. **Seasonal component:** for each season (each calendar month), average the detrended values across years; then shift these p numbers so they add to 0. The result $`\hat{S}_t`$ repeats the same p numbers every year.
4. **Residual:** $`\hat{\varepsilon}_t = x_t - \hat{T}_t - \hat{S}_t`$, whatever is left.

### Worked example 10.1: two years of quarterly data 🔴

Quarterly sales: Year 1 = 20, 30, 40, 26; Year 2 = 24, 34, 44, 30. Period p = 4.

1. **4-quarter averages:** (20 + 30 + 40 + 26)/4 = 29; (30 + 40 + 26 + 24)/4 = 30; then 31, 32, 33.
2. **Re-centre (2×4):** average neighbouring pairs: (29 + 30)/2 = 29.5 at Y1 Q3; 30.5 at Y1 Q4; 31.5 at Y2 Q1; 32.5 at Y2 Q2. (No trend value for the first two and last two quarters.)
3. **Detrend:** Y1 Q3: 40 − 29.5 = 10.5; Y1 Q4: 26 − 30.5 = −4.5; Y2 Q1: 24 − 31.5 = −7.5; Y2 Q2: 34 − 32.5 = 1.5.
4. **Seasonal indices:** with one value per quarter, Q1 = −7.5, Q2 = 1.5, Q3 = 10.5, Q4 = −4.5. They already add to −7.5 + 1.5 + 10.5 − 4.5 = 0, so no shift is needed.

Interpretation: the trend rises by 1 per quarter (29.5 → 32.5), and Q3 is typically 10.5 above trend while Q1 is 7.5 below. A **seasonally adjusted** value removes the season: Y2 Q3 adjusted = 44 − 10.5 = 33.5, which sits right on the trend.

```python
import pandas as pd

q = pd.Series([20, 30, 40, 26, 24, 34, 44, 30], dtype=float)
trend = q.rolling(4, center=True).mean().rolling(2).mean().shift(-1)   # 2x4 centred MA
print(trend.tolist())             # [nan, nan, 29.5, 30.5, 31.5, 32.5, nan, nan]
print((q - trend).tolist())       # [nan, nan, 10.5, -4.5, -7.5, 1.5, nan, nan]
```

### With statsmodels

`seasonal_decompose` runs all four steps.

```python
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

rng = np.random.default_rng(42)
idx = pd.date_range("2021-01-01", periods=48, freq="MS")
t = np.arange(48)
sales = pd.Series((200 + 3 * t + 25 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 8, 48)).round(1), index=idx)

result = seasonal_decompose(sales, model="additive", period=12)
print(result.trend.dropna().round(2).head(3).tolist())    # [216.79, 220.43, 224.05]
print(result.seasonal.iloc[:12].round(1).tolist())
# [-2.6, 11.0, 20.7, 23.9, 24.1, 10.9, 7.5, -15.4, -24.2, -31.7, -15.1, -9.1]
print(round(result.resid.std(), 2))                        # 3.99
result.plot()                                              # 4 panels: observed, trend, seasonal, residual
```

![Classical decomposition of the running example](images/09_decomposition.png)

- The **trend** panel is the 2×12 moving average from §9 (same numbers).
- The **seasonal** panel repeats 12 numbers: about +24 in April–May and −32 in October. The true seasonal wave had amplitude 25; the estimate is close, with some noise mixed in.
- The **residual** has a standard deviation of about 4: small and patternless, so trend + season explain almost everything.
- Use `model="multiplicative"` when the seasonal swings grow with the level.

**Choosing the period matters.** `period` must be the length of the seasonal pattern you want to remove. With daily temperatures and `period=7`, the "seasonal" component is the weekly pattern, and the big **yearly** rise and fall of temperature lands in the "trend" component, because a 7-day moving average does not remove it. With only one year of daily data, the yearly cycle cannot be separated from a trend at all.

> 💡 **Where this is used:** official statistics agencies publish "seasonally adjusted" unemployment and GDP figures (using more advanced relatives such as X-13ARIMA-SEATS and STL); retailers compare "this month vs the same month last year" to sidestep seasonality.

---

## 11. Residuals and Anomaly Detection 🟡

### Intuition

Once you know what is *normal* for each month (trend + season), anything far from normal stands out. A sales figure of 250 is fine in a weak month two years ago, but alarming in a strong month today.

### Method

1. Model the expected value: the trend (linear or moving average) plus the seasonal component.
2. Compute the **residuals**: actual − expected.
3. Flag a month as an **anomaly** if its residual is unusually large, for example more than 3 standard deviations of the residuals away from 0.

The running example was copied and one month (July 2023) reduced by 60 units, as if a supply problem had hit.

![One bad month stands out in the residuals](images/09_anomaly_residuals.png)

```python
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

rng = np.random.default_rng(42)
idx = pd.date_range("2021-01-01", periods=48, freq="MS")
t = np.arange(48)
sales = pd.Series((200 + 3 * t + 25 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 8, 48)).round(1), index=idx)

bad = sales.copy()
bad.iloc[30] -= 60                                     # July 2023: a supply problem
resid = seasonal_decompose(bad, model="additive", period=12).resid
threshold = 3 * resid.std()
print(round(threshold, 2))                             # 22.23
print(resid[resid.abs() > threshold].round(1))
# 2023-07-01   -29.3
# Freq: MS, Name: resid, dtype: float64
```

Only July 2023 crosses the ±22.23 line. Its residual is −29.3, not −60, because the moving-average trend and the seasonal averages absorb part of the shock (the bad month is one of the values being averaged). This makes the check slightly less sensitive, which is why robust methods (medians instead of means) are popular for anomaly detection.

Plain residuals from a **straight-line** trend are a poor anomaly detector for seasonal data: their spread (standard deviation 18.6 in the running example) is dominated by the season, so a genuine problem in a strong month can hide. Remove the season first.

> 💡 **Where this is used:** banks flag unusual spending against a customer's normal monthly pattern; cloud providers alert when traffic falls far below the expected daily-and-weekly pattern; factories monitor sensor readings against their usual cycle.

---

## 12. Testing a Trend Forecast Honestly 🟡

To know how well a trend forecasts, pretend you are in the past: fit on the early data and test on the later data, **without shuffling**.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

rng = np.random.default_rng(42)
t = np.arange(48)
df = pd.DataFrame({"Time": t,
                   "Sales": (200 + 3 * t + 25 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 8, 48)).round(1)})

train, test = df.iloc[:36], df.iloc[36:]          # first 3 years train, last year test
model = LinearRegression().fit(train[["Time"]], train["Sales"])
pred = model.predict(test[["Time"]])
print(round(model.coef_[0], 3), round(model.intercept_, 2))       # 2.706 205.74
print(round(mean_absolute_error(test["Sales"], pred), 2))         # 14.33
print(round(root_mean_squared_error(test["Sales"], pred), 2))     # 18.29
```

Trained on the first three years only, the slope is 2.71 per month. On the unseen fourth year the trend forecast is off by about 14 units on average (MAE), mostly because it ignores the season. scikit-learn's `TimeSeriesSplit` repeats this "train on the past, test on the next block" idea several times. 🔴

---

## 13. ⚠️ Common Confusions

- **Seasonality vs cycle.** Seasonality has a **fixed, calendar** period (every December, every Monday). Cycles have **irregular** lengths, usually longer than a year (business cycles).
- **Trend vs a seasonal upswing.** A few rising months may just be the rising half of a seasonal wave. Judge the trend over whole years.
- **The slope is per time step.** If x counts months, the slope is per month; multiply by 12 for per year. If x counts days, it is per day.
- **The intercept is the trend's value at x = 0**, not the first observed value, and it changes if you renumber time.
- **`model.coef_` is an array.** For one feature use `model.coef_[0]`.
- **`X` must be 2-D.** `data[["Time"]]` (double brackets), not `data["Time"]`.
- **A low R² for a trend line is not a failure** when the series is strongly seasonal; the season simply is not part of a straight line.
- **Moving averages lose points.** A window of k loses k − 1 values (at the start for trailing, split between both ends for centred). The 2×12 average loses 6 at each end.
- **Trailing vs centred.** Trailing averages lag behind turning points; centred averages do not lag but cannot be computed at the latest dates.
- **Decomposition period.** Daily data with `period=7` removes the weekly pattern only; the yearly pattern ends up in the "trend".
- **Additive vs multiplicative.** Constant-size seasonal swings: additive. Swings that grow with the level: multiplicative (or take logs).
- **Never shuffle a time series before splitting** into train and test.
- **A trend is a description, not an explanation.** A rising line says sales grew, not why.

---

## 14. ❓ Exam / Viva Questions

<details><summary>1. What is a time series, and how does it differ from an ordinary data set?</summary>

A sequence of observations recorded in chronological order at successive (usually equal) time intervals: pairs (t, x_t). Unlike ordinary data, the order and spacing matter, and successive values are usually dependent (autocorrelated), so they cannot be shuffled or treated as independent.

</details>

<details><summary>2. Name and define the components of a time series, with an example of each.</summary>

Trend (long-term direction, e.g. rising temperature from global warming); seasonality (fixed-interval repeating pattern, e.g. heater sales every winter); cycle (non-fixed, longer fluctuations, e.g. recessions, GDP growth); irregular/noise (random, e.g. a stock moving on news).

</details>

<details><summary>3. How do you distinguish seasonality from a cyclic pattern?</summary>

By the interval. Seasonality repeats at a fixed, known period tied to the calendar (12 months, 7 days). Cycles have variable, unpredictable lengths, usually more than a year.

</details>

<details><summary>4. Why should a time series always be plotted before modelling? What do you look for?</summary>

To see its structure: the overall trend, seasonality, cycles, sudden jumps or drops, outliers, and whether the spread changes over time. These decide which model (linear trend, moving average, additive or multiplicative decomposition) fits.

</details>

<details><summary>5. Give four reasons trend analysis is useful.</summary>

Business forecasting, capacity planning, anomaly detection, and strategic decisions (e.g. a retailer stocking up before a seasonal peak; an analyst modelling long-term asset growth).

</details>

<details><summary>6. How is a linear trend fitted with scikit-learn?</summary>

Create a numeric time index 0 … n − 1, use it as the single feature (`X = df[["Time"]]`) with the series as the target, fit `LinearRegression()`, then `predict` on the same (or future) time index and plot the trend line.

</details>

<details><summary>7. Interpret the slope and intercept of a trend line.</summary>

Slope: average change per time step (positive = upward trend, negative = downward). Intercept: the trend's value at time 0, the estimated starting level. Example: slope 500 on monthly sales means sales grow by 500 units per month on average.

</details>

<details><summary>8. What assumptions does a linear trend make?</summary>

That the value changes by a roughly constant amount per period (a linear relationship with time) and that the variance around the trend is constant over time (homoscedastic). Strong seasonality or curved growth violate them.

</details>

<details><summary>9. How can seasonality produce a false trend?</summary>

If the data cover few or partial seasonal cycles and start near a seasonal high and end near a low (or vice versa), least squares tilts the line even when there is no trend. Use whole years, many cycles, yearly averages, a 12-month moving average, or month dummies.

</details>

<details><summary>10. What is a moving average, and what is the difference between trailing and centred?</summary>

The average of k consecutive values, slid along the series to smooth it. Trailing uses the current and previous k − 1 values (real-time, but lags); centred puts the window symmetrically around each point (no lag, but needs future values).

</details>

<details><summary>11. Why does a 12-month (2×12) moving average remove monthly seasonality?</summary>

Its window covers exactly one year, so every calendar month contributes equally; the seasonal deviations add to about zero and cancel, leaving trend plus a little noise.

</details>

<details><summary>12. Outline classical additive decomposition.</summary>

Trend = centred moving average over one seasonal period; detrend by subtracting it; seasonal component = average detrended value for each season, adjusted to sum to zero; residual = data − trend − seasonal.

</details>

<details><summary>13. How can trend analysis detect anomalies?</summary>

Model the expected value (trend + season), compute residuals, and flag observations whose residuals are unusually large (e.g. beyond ±3 standard deviations).

</details>

<details><summary>14. Why must time-series train/test splits not be shuffled?</summary>

Shuffling lets the model train on later periods and be tested on earlier ones, using information from the future. Split by time: train on the past, test on the following period.

</details>

---

## 15. 📝 Practice Problems

<details><summary>P1 🟢 (MCQ). Which of these is NOT a time series? (a) daily closing price of a share (b) heights of 50 students measured today (c) hourly temperature at an airport (d) monthly rainfall in Dharwad</summary>

**(b)**. All heights are measured at one time; there is no time ordering. The others are values recorded at successive times.

</details>

<details><summary>P2 🟢 (MCQ). Sales of raincoats peak every June–July. This is: (a) trend (b) seasonality (c) cycle (d) noise</summary>

**(b)**. It repeats at a fixed calendar interval (every monsoon).

</details>

<details><summary>P3 🟢 (MCQ). An economy grows strongly for 4 years, slows for 2, then grows again for 6 years. This pattern is best described as: (a) trend (b) seasonality (c) cycle (d) noise</summary>

**(c)**. Rises and falls of irregular length, longer than a year: a business cycle.

</details>

<details><summary>P4 🟢 (short). Give one example each of a linear and a nonlinear trend.</summary>

Linear: a savings account with a fixed monthly deposit and no interest grows by the same amount each month. Nonlinear: a population or an investment growing by a fixed **percentage** each year (exponential), or a new product's sales that grow fast and then level off (S-shaped).

</details>

<details><summary>P5 🟢 (numerical). Fit a linear trend to y = [10, 12, 15, 15, 18] with x = 0, 1, 2, 3, 4. Forecast x = 5.</summary>

1. $`\bar{x} = 2`$, $`\bar{y} = 70/5 = 14`$.
2. $`x - \bar{x}`$ = [−2, −1, 0, 1, 2]; $`y - \bar{y}`$ = [−4, −2, 1, 1, 4].
3. Products: 8, 2, 0, 1, 8; sum = 19. Squares: 4, 1, 0, 1, 4; sum = 10.
4. m = 19/10 = 1.9; c = 14 − 1.9 × 2 = 10.2.
5. Trend: ŷ = 10.2 + 1.9x. Forecast x = 5: 10.2 + 9.5 = 19.7.

(R² = 1 − 1.9/38 = 0.95.)

</details>

<details><summary>P6 🟢 (numerical). A trend model for monthly sales, with Jan 2024 as x = 0, has slope 500 and intercept 12,000. Forecast December 2024 and state the yearly growth.</summary>

December 2024 is x = 11: ŷ = 12,000 + 500 × 11 = 12,000 + 5,500 = **17,500**. Yearly growth = 500 × 12 = **6,000** units.

</details>

<details><summary>P7 🟢 (numerical). The running example has slope 2.8286 per month. What is the growth per year, and per quarter?</summary>

Per year: 2.8286 × 12 = 33.94 units. Per quarter: 2.8286 × 3 = 8.49 units.

</details>

<details><summary>P8 🟢 (numerical). Compute the 3-period trailing and centred moving averages of [12, 15, 18, 14, 20].</summary>

Trailing: –, –, (12 + 15 + 18)/3 = 15, (15 + 18 + 14)/3 = 15.67, (18 + 14 + 20)/3 = 17.33.
Centred: –, 15, 15.67, 17.33, –.
Check: `pd.Series([12, 15, 18, 14, 20]).rolling(3).mean()` gives [NaN, NaN, 15.0, 15.667, 17.333].

</details>

<details><summary>P9 🟡 (short). Why does a trailing moving average lag behind the data, and by how much?</summary>

Each value averages the current and previous k − 1 points, so it describes the window's centre, which is (k − 1)/2 periods in the past. A 12-month trailing average lags by 5.5 months; at a turning point it keeps rising for a while after the data have turned down.

</details>

<details><summary>P10 🟡 (numerical). Worked example 6.1 gave ŷ = 50 + 4x with January as x = 0. What are the slope and intercept if January is numbered x = 1 instead?</summary>

The slope stays 4 (same spacing). The line must give the same predictions: 50 + 4x_old = c + 4(x_old + 1), so c = 50 − 4 = **46**. The intercept now describes "month 0" = December of the previous year.

</details>

<details><summary>P11 🟡 (short). Why can't you pass a date column directly to LinearRegression, and what are the options?</summary>

scikit-learn needs numbers, and datetime values are not accepted as numeric features. Options: a time index 0 … n − 1 (slope per period), days since the first date `(df.index - df.index[0]).days` (slope per day), or `toordinal()` (slope per day, but a meaningless intercept around year 1 AD).

</details>

<details><summary>P12 🟡 (numerical). Using "days since the start" as the feature, the running example's slope is 0.0929 per day. Convert it to per month.</summary>

An average month has 365.25/12 = 30.44 days: 0.0929 × 30.44 ≈ **2.83** per month, the same as the month-index fit (2.8286). The small difference comes from months having 28 to 31 days.

</details>

<details><summary>P13 🟡 (short). A straight line fitted to 18 months of a strongly seasonal series shows a slope of −2 per month. Should the manager conclude sales are falling?</summary>

Not yet. With 1.5 seasonal cycles the slope can be a seasonal artefact (§8): starting near a peak and ending near a trough tilts the line down. Check with whole years only, compare the same months year-on-year, fit the trend to a 12-month moving average, or add month dummies.

</details>

<details><summary>P14 🟢 (coding). Build monthly dates for 2023, fit a trend to the sales [30, 32, 35, 33, 38, 40, 41, 43, 42, 46, 48, 50] and print the slope, the intercept and the forecast for January 2024.</summary>

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.DataFrame({"Sales": [30, 32, 35, 33, 38, 40, 41, 43, 42, 46, 48, 50]},
                  index=pd.date_range("2023-01-01", periods=12, freq="MS"))
df["Time"] = np.arange(len(df))
m = LinearRegression().fit(df[["Time"]], df["Sales"])
print(round(m.coef_[0], 4), round(m.intercept_, 4))                 # 1.7552 30.1795
print(round(m.predict(pd.DataFrame({"Time": [12]}))[0], 2))        # 51.24
```

Sales grow by about 1.76 per month; the January 2024 trend forecast is about 51.2.

</details>

<details><summary>P15 🟡 (coding). For the series in P14, compute a 3-month centred moving average and say how many values are missing.</summary>

```python
import pandas as pd

s = pd.Series([30, 32, 35, 33, 38, 40, 41, 43, 42, 46, 48, 50])
ma = s.rolling(3, center=True).mean()
print(ma.round(2).tolist())
# [nan, 32.33, 33.33, 35.33, 37.0, 39.67, 41.33, 42.0, 43.67, 45.33, 48.0, nan]
print(ma.isna().sum())   # 2
```

Two values are missing, one at each end (k − 1 = 2).

</details>

<details><summary>P16 🟡 (numerical). The residuals after removing trend and season have standard deviation 5. This month's residual is −18. Using a 3-standard-deviation rule, is it an anomaly? What about −12?</summary>

Threshold = 3 × 5 = 15. |−18| = 18 > 15: **anomaly**. |−12| = 12 < 15: within normal variation.

</details>

<details><summary>P17 🟢 (MCQ). "Homoscedastic" in a trend model means: (a) the trend is straight (b) the scatter around the trend is the same size at all times (c) the residuals are normally distributed (d) there is no seasonality</summary>

**(b)**. Equal variance of the errors over time.

</details>

<details><summary>P18 🔴 (numerical). The trend in December is 500 units. In an additive model the December seasonal effect is +100; in a multiplicative model the December factor is 1.2. What does each model expect for December? What if the trend were 1,000?</summary>

Trend 500: additive 500 + 100 = 600; multiplicative 500 × 1.2 = 600 (the same).
Trend 1,000: additive 1,000 + 100 = **1,100**; multiplicative 1,000 × 1.2 = **1,200**. The multiplicative seasonal effect grows with the level; the additive one stays at +100.

</details>

<details><summary>P19 🔴 (numerical). Quarterly data: 10, 20, 30, 16, 14, 24, 34, 20. Compute the 2×4 centred moving average at the third quarter of year 1 and its detrended value.</summary>

1. 4-quarter averages: (10 + 20 + 30 + 16)/4 = 19; (20 + 30 + 16 + 14)/4 = 20.
2. Centred: (19 + 20)/2 = 19.5.
3. Detrended: 30 − 19.5 = **10.5**: Q3 is about 10.5 above trend.

(The same seasonal pattern as worked example 10.1, shifted down by 10.)

</details>

<details><summary>P20 🟡 (short). A data scientist shuffles 5 years of daily sales, splits 80:20, and reports an excellent test score for a trend model. What is wrong?</summary>

Shuffling mixes future days into the training set, so the test days are surrounded by training days from both sides: the model is interpolating, not forecasting. The score is over-optimistic. Train on the first 4 years and test on the last year.

</details>

<details><summary>P21 🟢 (numerical). A trend line has SSE = 14 and the series has total sum of squares 294. Find R² and interpret it.</summary>

R² = 1 − 14/294 = 1 − 0.0476 = **0.952**. The straight-line trend explains about 95 % of the variation in the series.

</details>

<details><summary>P22 🟡 (short). One year of daily temperatures is decomposed with period = 7. The "trend" component rises from 30 °C to 40 °C and falls to 23 °C. Is that a trend?</summary>

No. It is mostly the **yearly** seasonal cycle (summer and winter), which a 7-day moving average cannot remove. With only one year of data the yearly cycle cannot be separated from a trend; several years and `period=365` would be needed.

</details>

<details><summary>P23 🟡 (numerical). Check that the weights of a 2×12 moving average add to 1.</summary>

Two end weights of 1/24 and eleven middle weights of 1/12: 2/24 + 11/12 = 1/12 + 11/12 = 12/12 = **1**. ✓

</details>

<details><summary>P24 🔴 (coding). Show that adding month dummies removes most of the false slope of the flat seasonal series in §8.</summary>

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
t = np.arange(24)
y = 200 + 20 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 8, 24)

only_time = LinearRegression().fit(t.reshape(-1, 1), y).coef_[0]
X = pd.get_dummies(pd.Series(t % 12), prefix="m", drop_first=True).astype(float)
X["t"] = t
with_months = LinearRegression().fit(X, y).coef_[-1]
print(round(only_time, 3), round(with_months, 3))   # -0.794 -0.182
```

With time alone, the season leaks into the slope (−0.79). With month dummies, each month gets its own level, and the slope (−0.18) only reflects noise; the true slope is 0.

</details>

---

## 16. 🧾 Cheat Sheet

### Commands

| Task | Code |
|---|---|
| Monthly dates | `pd.date_range("2024-01-01", periods=12, freq="MS")` |
| Text to dates | `df["Month"] = pd.to_datetime(df["Month"])` |
| Dates as index | `df = df.set_index("Month").sort_index()` |
| Slice by date | `s["2023-01":"2023-06"]` |
| Month / year of each row | `s.index.month`, `s.index.year` |
| Yearly / quarterly totals | `s.resample("YS").mean()`, `s.resample("QS").sum()` |
| Month-of-year means | `s.groupby(s.index.month).mean()` |
| Line plot | `plt.plot(s.index, s.values, marker="o")` |
| Time index | `df["Time"] = np.arange(len(df))` |
| Fit trend | `m = LinearRegression().fit(df[["Time"]], df["Sales"])` |
| Slope, intercept | `m.coef_[0]`, `m.intercept_` |
| Trend values | `df["Trend"] = m.predict(df[["Time"]])` |
| Forecast | `m.predict(pd.DataFrame({"Time": np.arange(n, n + 6)}))` |
| NumPy trend | `slope, intercept = np.polyfit(t, y, 1)` |
| Trailing MA | `s.rolling(3).mean()` |
| Centred MA | `s.rolling(3, center=True).mean()` |
| 2×12 MA | `s.rolling(12, center=True).mean().rolling(2).mean().shift(-1)` |
| Decompose | `seasonal_decompose(s, model="additive", period=12)` |
| Components | `res.trend`, `res.seasonal`, `res.resid`, `res.plot()` |
| Flag anomalies | `r[r.abs() > 3 * r.std()]` |
| Time-ordered split | `train, test = df.iloc[:-12], df.iloc[-12:]` |

### Formulas

| Quantity | Formula |
|---|---|
| Additive model | $`x_t = T_t + S_t + C_t + \varepsilon_t`$ |
| Multiplicative model | $`x_t = T_t \times S_t \times \varepsilon_t`$ |
| Linear trend | $`\hat{y} = m x + c`$, x = 0, 1, …, n − 1 |
| Slope | $`m = \frac{\sum(x - \bar{x})(y - \bar{y})}{\sum(x - \bar{x})^2}`$ |
| Intercept | $`c = \bar{y} - m\bar{x}`$ |
| Per year (monthly data) | slope × 12 |
| Trailing MA (window k) | $`\frac{1}{k}\sum_{j=0}^{k-1} x_{t-j}`$ |
| 2×12 MA | weights 1/24 on $`x_{t\pm 6}`$, 1/12 on $`x_{t-5}, \dots, x_{t+5}`$ |
| Residual | $`x_t - \hat{T}_t - \hat{S}_t`$ |
| Anomaly rule | $`\lvert \text{residual} \rvert > 3 \times \text{std(residuals)}`$ |

---

## 17. 📚 Go Deeper

- Hyndman & Athanasopoulos, [*Forecasting: Principles and Practice*, 3rd ed.](https://otexts.com/fpp3/) (free online), the standard beginner-friendly forecasting book. Most relevant chapters: [time series patterns](https://otexts.com/fpp3/tspatterns.html), [time series components](https://otexts.com/fpp3/components.html), [moving averages](https://otexts.com/fpp3/moving-averages.html), [classical decomposition](https://otexts.com/fpp3/classical-decomposition.html) and [regression models](https://otexts.com/fpp3/regression.html).
- [pandas user guide: Time series / date functionality](https://pandas.pydata.org/docs/user_guide/timeseries.html): `date_range`, frequencies, `resample`.
- [pandas: `Series.rolling`](https://pandas.pydata.org/docs/reference/api/pandas.Series.rolling.html): moving windows.
- [statsmodels: `seasonal_decompose`](https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.seasonal_decompose.html)
- [NIST Engineering Statistics Handbook: Introduction to time series analysis](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm)
- [scikit-learn: `LinearRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)

---

## Appendix: Errors in the Class Material

- **"Sales with Fitted Trend Line: … a red linear trend line highlighting a downward trend over time. This helps visualize how sales performance is improving despite seasonal or irregular variations."** Self-contradictory: a downward trend means sales are **declining**, not improving.
- **The scikit-learn trend example generates its sales as `200 + 20 * np.sin(np.linspace(0, 4 * np.pi, 24)) + noise`** and presents the fitted line as the trend. That series contains **no trend at all**: a flat level of 200 plus two seasonal waves. The downward slope of the fitted line (about −1.39 per month with that seed) is an artefact of the seasonality and the noise, not a real decline (§8). A trend example should either build a trend into the data or warn that the slope is spurious.

---

⬅️ **Previous:** [08 · Hypothesis Testing: Normality, Z, t and ANOVA](08-Hypothesis-Testing-Normality-Z-t-ANOVA.md) · ➡️ **Next:** [README](README.md)
