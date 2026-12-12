# 06 · Linear Regression and Gradient Descent

> **Course:** Data Analytics Laboratory · Dept. of DS & AI · IIIT Dharwad
>
> **Topic:** Predicting a number from one or many inputs with a straight line (or plane): least squares, the normal equation, MSE / RMSE / MAE / R², gradient descent and the learning rate, feature scaling, polynomial curve fitting, and why least squares is maximum likelihood under Gaussian noise.
>
> **Figures / code:** figures from [`code/figures_06.py`](code/figures_06.py); every number in this note was computed with Python (NumPy 2.4, pandas 3.0, scikit-learn 1.9, SciPy 1.18). Longer, runnable versions of every example are in [`code/06_linear_regression_deep_dive.ipynb`](code/06_linear_regression_deep_dive.ipynb).
>
> **Difficulty tags:** 🟢 core · 🟡 needs practice / exam-standard · 🔴 advanced / beyond the syllabus

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Relationships Between Two Variables](#2-relationships-between-two-variables-)
3. [The Simple Linear Regression Model](#3-the-simple-linear-regression-model-)
4. [Least Squares: Choosing the Best Line](#4-least-squares-choosing-the-best-line-)
5. [Measuring the Fit: SSE, MSE, RMSE, MAE and R-squared](#5-measuring-the-fit-sse-mse-rmse-mae-and-r-squared-)
6. [Multivariate Linear Regression](#6-multivariate-linear-regression-)
7. [The Normal Equation](#7-the-normal-equation-)
8. [Linear Regression with scikit-learn](#8-linear-regression-with-scikit-learn-)
9. [Gradient Descent](#9-gradient-descent-)
10. [The Learning Rate and Convergence](#10-the-learning-rate-and-convergence-)
11. [Feature Scaling and Gradient Descent from Scratch](#11-feature-scaling-and-gradient-descent-from-scratch-)
12. [Batch, Stochastic and Mini-batch Gradient Descent](#12-batch-stochastic-and-mini-batch-gradient-descent-)
13. [Normal Equation or Gradient Descent?](#13-normal-equation-or-gradient-descent-)
14. [Beyond Straight Lines: Polynomial Curve Fitting](#14-beyond-straight-lines-polynomial-curve-fitting-)
15. [Why Least Squares? The Probabilistic View](#15-why-least-squares-the-probabilistic-view-)
16. [Assumptions and Residual Checks](#16-assumptions-and-residual-checks-)
17. [Common Confusions](#17-️-common-confusions)
18. [Exam / Viva Questions](#18--exam--viva-questions)
19. [Practice Problems](#19--practice-problems)
20. [Cheat Sheet](#20--cheat-sheet)
21. [Go Deeper](#21--go-deeper)
22. [Appendix: Errors in the Class Material](#appendix-errors-in-the-class-material)

---

## 1. Big Picture

> **Regression = predicting a number.** Given past examples where both the inputs and the answer are known, learn a rule that turns new inputs into a good guess of the answer.

Think of an estate agent. After seeing hundreds of houses and their selling prices, the agent can look at a new 1,500 sq ft, 3-bedroom house and say "about 27 lakh". The agent has learned a rule from **labelled examples** (houses whose price is known). In machine learning this is called **supervised learning**: "supervised" because every training example comes with the correct answer, like a teacher's answer key.

Supervised learning has two flavours:

| Flavour | The answer is… | Examples |
|---|---|---|
| **Regression** | a number on a continuous scale | house price, temperature tomorrow, chance of admission, stock price |
| **Classification** | one of a few categories | spam / not spam, survived / died, digit 0–9 |

**Linear regression** is the simplest regression method. It assumes the answer is (roughly) a weighted sum of the inputs plus a constant:

```math
\text{price} \approx \theta_0 + \theta_1 \times \text{area} + \theta_2 \times \text{bedrooms}
```

The whole topic is about one question: **how do we choose the numbers θ₀, θ₁, θ₂?** There are two answers, and this note covers both:

```mermaid
flowchart LR
    D["Labelled data<br/>(inputs x, answers y)"] --> C["Choose a cost:<br/>sum of squared errors"]
    C --> N["Exact formula<br/>(normal equation)"]
    C --> G["Step-by-step search<br/>(gradient descent)"]
    N --> M["Fitted line / plane"]
    G --> M
    M --> E["Evaluate on test data:<br/>MSE, RMSE, MAE, R²"]
    M --> P["Predict new cases"]
```

A third part explains **why** the sum of squared errors is the natural cost: if the noise in the data follows a bell curve, minimising squared error is the same as choosing the most probable line (§15).

---

## 2. Relationships Between Two Variables 🟢

### Deterministic vs statistical relationships

Some relationships are **exact (deterministic)**. If a cab charges ₹50 plus ₹12 per km, the fare for 10 km is always 50 + 12 × 10 = ₹170. Knowing x tells you y perfectly.

Most real relationships are **statistical (nondeterministic)**: taller people tend to weigh more, but two people of the same height can have different weights. Knowing x narrows down y, but does not fix it. **Regression analysis** is the part of statistics that studies such relationships: it describes the *average* way y changes with x, and how much scatter there is around that average.

### Which variable is which

- The **explanatory variable** x (also called the *independent*, *predictor* or *input* variable, or a *feature*) is the one we know or control.
- The **response variable** y (also called the *dependent* or *target* variable, or the *label*) is the one we want to predict.

In multiple regression there are **several explanatory variables but still only one response**: for example, area, number of bedrooms and age of a house together explain its price.

### Look before you fit: the scatterplot

Before fitting any line, plot y against x. A **scatterplot** shows at a glance whether there is a relationship, whether it is straight or curved, and whether there are outliers.

```python
import numpy as np
import matplotlib.pyplot as plt

hours = np.array([1, 2, 3, 4, 5])
marks = np.array([2, 4, 5, 4, 5])
plt.scatter(hours, marks)
plt.xlabel("hours studied"); plt.ylabel("marks (out of 10)")
plt.show()
print(np.corrcoef(hours, marks)[0, 1])   # 0.7745966692414834
```

The **correlation coefficient** r (covered in [Note 05](05-Descriptive-Statistics.md)) measures the strength of a *straight-line* relationship on a scale from −1 to +1. Here r ≈ 0.77: a fairly strong positive relationship.

### Association is not causation

A strong relationship does **not** prove that x causes y. Students with high entrance-exam scores tend to get high college grades, but the exam score does not *cause* the grades; both reflect preparation and ability. Ice-cream sales and drowning deaths rise together because both go up in summer. Regression measures association; proving causation needs controlled experiments.

> 💡 **Where this is used:** every regression project starts with scatterplots and correlations of each feature against the target, to decide which features are worth including.

---

## 3. The Simple Linear Regression Model 🟢

### Intuition

Draw a straight line through the cloud of points so that it passes "through the middle". The line is our prediction rule; the vertical distance from each point to the line is how wrong the rule is for that point.

### The straight line

The simplest exact relationship between two variables is a straight line:

```math
y = b_0 + b_1 x
```

- $`x`$ is the input value.
- $`b_1`$ is the **slope**: how much y changes when x increases by 1 unit.
- $`b_0`$ is the **intercept**: the value of y when $`x = 0`$ (where the line crosses the y-axis).

Example: in $`y = 50 + 12x`$ (the cab fare), the slope 12 means "₹12 more per extra km" and the intercept 50 means "₹50 even for 0 km".

### Adding noise

Real data do not sit exactly on a line. The **simple linear regression model** says each observed y is a line value plus a random error:

```math
y_i = b_0 + b_1 x_i + \varepsilon_i, \qquad i = 1, 2, \dots, n
```

- $`n`$ is the number of data points (samples), and $`(x_i, y_i)`$ is the i-th point.
- $`\varepsilon_i`$ (epsilon) is the **error term**: everything the line does not capture (other factors, measurement noise, luck). It is random, with average 0.

"Simple" means **one** explanatory variable. For a fixed x, y is still random (because of ε); the line gives its *average* value.

### Prediction, fitted value and residual

Once $`b_0`$ and $`b_1`$ have been estimated from data, the **prediction** (or **fitted value**) for input $`x_i`$ is written with a hat:

```math
\hat{y}_i = b_0 + b_1 x_i
```

The **residual** is the gap between what happened and what the line predicted:

```math
e_i = y_i - \hat{y}_i
```

A positive residual means the point lies above the line (the model under-predicted); a negative one means it lies below.

| Symbol | Read as | Meaning |
|---|---|---|
| $`y_i`$ | "y i" | the actual (observed) answer for point i |
| $`\hat{y}_i`$ | "y-hat i" | the model's prediction for point i |
| $`e_i = y_i - \hat{y}_i`$ | "residual i" | how far the point is from the line |
| $`\bar{x}, \bar{y}`$ | "x-bar, y-bar" | the means (averages) of the x's and of the y's |

In this note the same model is also written with θ (theta): $`\hat{y} = \theta_0 + \theta_1 x`$. The letters $`b_0, b_1`$ and $`\theta_0, \theta_1`$ mean exactly the same thing; θ is the usual name in machine learning, where there are many of them.

---

## 4. Least Squares: Choosing the Best Line 🟢

### Intuition

Many lines pass "through the middle". We need a single score that says how bad a line is, and then pick the line with the lowest score. Adding up the residuals does not work: positive and negative gaps cancel, so a terrible line can score 0. Squaring each residual first makes every gap count as positive and punishes big misses more than small ones. The line with the **smallest sum of squared residuals** is the **least-squares line**.

![Least-squares line with residuals drawn as vertical orange segments](images/06_least_squares_residuals.png)

### The cost: sum of squared errors

```math
\text{SSE}(b_0, b_1) = \sum_{i=1}^{n} e_i^2 = \sum_{i=1}^{n} \big(y_i - b_0 - b_1 x_i\big)^2
```

SSE (sum of squared errors, also called the **residual sum of squares**, RSS) depends only on the two unknowns $`b_0`$ and $`b_1`$; the data $`x_i, y_i`$ are fixed numbers.

### The formulas

Minimising SSE gives:

```math
b_1 = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n} (x_i - \bar{x})^2}, \qquad b_0 = \bar{y} - b_1 \bar{x}
```

How to read the slope formula:

- The **numerator** adds up $`(x_i - \bar{x})(y_i - \bar{y})`$. When a point is above average in both x and y (or below in both), the product is positive. So the numerator measures how much x and y **move together**. Divided by $`n - 1`$ it is the sample **covariance** of x and y.
- The **denominator** adds up $`(x_i - \bar{x})^2`$: how much x **varies on its own**. Divided by $`n - 1`$ it is the sample **variance** of x.
- The $`n - 1`$'s cancel, so $`b_1 = \text{cov}(x, y) / \text{var}(x)`$. An equivalent form is $`b_1 = r \, s_y / s_x`$, where r is the correlation and $`s_x, s_y`$ are the standard deviations.

The intercept formula says the line always passes through the point of means $`(\bar{x}, \bar{y})`$: put $`x = \bar{x}`$ into $`\hat{y} = b_0 + b_1 x`$ and you get $`\bar{y}`$.

**The sign of the slope:**

- $`b_1 > 0`$: positive relationship; as x increases, y tends to increase.
- $`b_1 < 0`$: negative relationship; as x increases, y tends to decrease.
- $`b_1 = 0`$: no straight-line relationship; the best line is flat at $`\bar{y}`$.

### Where the formulas come from 🟡

SSE is a bowl-shaped function of $`b_0`$ and $`b_1`$. At the bottom of a bowl the slope in every direction is zero, so set both partial derivatives to zero. (A **partial derivative** $`\partial / \partial b_0`$ is an ordinary derivative with respect to $`b_0`$, treating every other letter as a constant.)

**Step 1, derivative with respect to b₀.** By the chain rule, the derivative of $`(y_i - b_0 - b_1 x_i)^2`$ with respect to $`b_0`$ is $`2(y_i - b_0 - b_1 x_i) \times (-1)`$:

```math
\frac{\partial \,\text{SSE}}{\partial b_0} = -2 \sum_{i=1}^{n} (y_i - b_0 - b_1 x_i) = 0
\;\;\Longrightarrow\;\; \sum y_i - n b_0 - b_1 \sum x_i = 0
\;\;\Longrightarrow\;\; b_0 = \bar{y} - b_1 \bar{x}
```

(divide the middle equation by n and use $`\bar{y} = \frac{1}{n}\sum y_i`$, $`\bar{x} = \frac{1}{n}\sum x_i`$).

**Step 2, derivative with respect to b₁.** Now the inner derivative is $`-x_i`$:

```math
\frac{\partial \,\text{SSE}}{\partial b_1} = -2 \sum_{i=1}^{n} x_i (y_i - b_0 - b_1 x_i) = 0
```

**Step 3, substitute b₀.** Replace $`b_0`$ by $`\bar{y} - b_1 \bar{x}`$:

```math
\sum_{i=1}^{n} x_i \big[(y_i - \bar{y}) - b_1 (x_i - \bar{x})\big] = 0
\;\;\Longrightarrow\;\;
b_1 = \frac{\sum x_i (y_i - \bar{y})}{\sum x_i (x_i - \bar{x})}
```

**Step 4, tidy up.** Because $`\sum (y_i - \bar{y}) = 0`$, we may subtract $`\bar{x}\sum (y_i - \bar{y}) = 0`$ from the top (and likewise $`\bar{x}\sum(x_i - \bar{x}) = 0`$ from the bottom) without changing anything. That turns $`x_i`$ into $`(x_i - \bar{x})`$ and gives the formula above. ∎

A useful by-product of Step 1: **the residuals of a least-squares line (with an intercept) always add up to exactly 0.**

### Worked example 4.1: hours studied vs marks 🟢

Five students report hours studied (x) and marks out of 10 (y).

| i | x | y | $`x - \bar{x}`$ | $`y - \bar{y}`$ | product | $`(x - \bar{x})^2`$ |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 1 | 1 | 2 | −2 | −2 | 4 | 4 |
| 2 | 2 | 4 | −1 | 0 | 0 | 1 |
| 3 | 3 | 5 | 0 | 1 | 0 | 0 |
| 4 | 4 | 4 | 1 | 0 | 0 | 1 |
| 5 | 5 | 5 | 2 | 1 | 2 | 4 |
| **sum** | 15 | 20 | 0 | 0 | **6** | **10** |

1. Means: $`\bar{x} = 15/5 = 3`$, $`\bar{y} = 20/5 = 4`$.
2. Slope: $`b_1 = 6 / 10 = 0.6`$. Each extra hour adds 0.6 marks on average.
3. Intercept: $`b_0 = \bar{y} - b_1 \bar{x} = 4 - 0.6 \times 3 = 4 - 1.8 = 2.2`$.
4. The line: $`\hat{y} = 2.2 + 0.6x`$.
5. Prediction for 6 hours: $`\hat{y} = 2.2 + 0.6 \times 6 = 2.2 + 3.6 = 5.8`$ marks.

**Sanity check:** the residuals are 2 − 2.8 = −0.8, 4 − 3.4 = 0.6, 5 − 4.0 = 1.0, 4 − 4.6 = −0.6, 5 − 5.2 = −0.2. They add up to −0.8 + 0.6 + 1.0 − 0.6 − 0.2 = 0, as promised.

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 5, 4, 5], dtype=float)

b1 = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
b0 = y.mean() - b1 * x.mean()
print(b1, b0)                       # 0.6 2.2 (up to floating-point rounding)
print(np.polyfit(x, y, deg=1))      # [0.6 2.2]  -> NumPy's built-in: [slope, intercept]
print(np.cov(x, y)[0, 1] / np.var(x, ddof=1))   # 0.6  -> cov / var gives the same slope
print(b0 + b1 * 6)                  # 5.8
```

### Predicting outside the data: extrapolation

The line is only trustworthy **inside the range of x seen in training** (here 1 to 5 hours). Predicting at x = 6 is a small step out; predicting at x = 20 hours gives 2.2 + 12 = 14.2 marks out of 10, which is impossible. Using a model far outside its data is called **extrapolation**, and it is one of the commonest regression mistakes. The same applies to a house-price model trained on 600–3,000 sq ft homes and then asked about a 500 sq ft flat.

> 💡 **Where this is used:** a single-feature least-squares line is the workhorse of quick business analysis: "each extra ₹1 lakh of advertising adds about X units of sales", "each extra degree of temperature adds Y kWh of electricity demand". The same formula fits a **trend line over time** ([Note 09](09-Time-Series-Trend-Analysis.md)).

---

## 5. Measuring the Fit: SSE, MSE, RMSE, MAE and R-squared 🟢

### Intuition

After fitting, we need a report card. Some scores measure the **typical size of the mistakes** (in the units of y). One score, R², measures **how much of the variation in y the model explains**, on a 0–1 scale that does not depend on units.

### Definitions

For N points with actual values $`y_i`$, predictions $`\hat{y}_i`$ and mean $`\bar{y}`$:

```math
\text{SSE} = \sum_{i=1}^{N} (y_i - \hat{y}_i)^2
\qquad
\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2
\qquad
\text{RMSE} = \sqrt{\text{MSE}}
```

```math
\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} \lvert y_i - \hat{y}_i \rvert
\qquad
R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}} = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}
```

| Metric | Full name | Units | What it tells you |
|---|---|---|---|
| SSE | sum of squared errors | y² | total squared miss; grows with N, so only compare on the same data |
| MSE | mean squared error | y² | average squared miss; the usual training cost |
| RMSE | root mean squared error | same as y | "typical" miss, with big misses weighted more |
| MAE | mean absolute error | same as y | average miss size; less sensitive to a few huge misses |
| R² | coefficient of determination | none | share of y's variation explained (1 = perfect, 0 = no better than always predicting $`\bar{y}`$) |

**Understanding R².** $`\text{SS}_{\text{tot}} = \sum (y_i - \bar{y})^2`$ (total sum of squares) is the error of the laziest possible model, "always predict the mean". $`\text{SS}_{\text{res}} = \text{SSE}`$ (residual sum of squares) is our model's error. R² is the fraction of the lazy model's error that our model removes.

- R² = 1: perfect predictions.
- R² = 0: no better than predicting the mean.
- R² < 0: **worse** than predicting the mean. This cannot happen for a least-squares fit on its own training data, but it can happen on test data.

**R² and correlation.** For a **simple** linear regression with an intercept, evaluated on the data it was fitted to, R² equals $`r^2`$, the square of the correlation between x and y. That is why R² is sometimes called "the square of the correlation coefficient". With several features, or on test data, this shortcut no longer holds; use the $`1 - \text{SS}_{\text{res}}/\text{SS}_{\text{tot}}`$ definition.

### Worked example 5.1: the report card for ŷ = 2.2 + 0.6x 🟢

| x | y | ŷ | e = y − ŷ | e² | \|e\| | $`(y - \bar{y})^2`$ |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 1 | 2 | 2.8 | −0.8 | 0.64 | 0.8 | 4 |
| 2 | 4 | 3.4 | 0.6 | 0.36 | 0.6 | 0 |
| 3 | 5 | 4.0 | 1.0 | 1.00 | 1.0 | 1 |
| 4 | 4 | 4.6 | −0.6 | 0.36 | 0.6 | 0 |
| 5 | 5 | 5.2 | −0.2 | 0.04 | 0.2 | 1 |
| **sum** | | | 0 | **2.40** | **3.2** | **6** |

1. SSE = 0.64 + 0.36 + 1.00 + 0.36 + 0.04 = 2.40.
2. MSE = 2.40 / 5 = 0.48 (marks²).
3. RMSE = √0.48 ≈ 0.693 marks. A typical prediction is off by about 0.7 marks.
4. MAE = 3.2 / 5 = 0.64 marks.
5. $`\text{SS}_{\text{tot}}`$ = 4 + 0 + 1 + 0 + 1 = 6, so R² = 1 − 2.40/6 = 1 − 0.4 = 0.60. The line explains 60 % of the variation in marks.

**Sanity check:** r = 0.7746 from §2, and $`r^2 = 0.6`$. ✓ Also RMSE (0.693) ≥ MAE (0.64), which is always true.

```python
import numpy as np
from sklearn.metrics import (mean_squared_error, root_mean_squared_error,
                             mean_absolute_error, r2_score)

y     = np.array([2, 4, 5, 4, 5], dtype=float)
y_hat = np.array([2.8, 3.4, 4.0, 4.6, 5.2])

# from scratch
sse  = np.sum((y - y_hat) ** 2)
mse  = sse / len(y)
rmse = np.sqrt(mse)
mae  = np.mean(np.abs(y - y_hat))
r2   = 1 - sse / np.sum((y - y.mean()) ** 2)
print(round(sse, 4), round(mse, 4), round(rmse, 4), round(mae, 4), round(r2, 4))
# 2.4 0.48 0.6928 0.64 0.6

# the same with scikit-learn (argument order: true values first, predictions second)
print(round(mean_squared_error(y, y_hat), 4), round(root_mean_squared_error(y, y_hat), 4),
      round(mean_absolute_error(y, y_hat), 4), round(r2_score(y, y_hat), 4))
# 0.48 0.6928 0.64 0.6
```

### Which metric when?

- **Training a model:** MSE (or SSE). It is smooth, so derivatives are easy (§9).
- **Reporting to people:** RMSE or MAE, because they are in the units of y ("off by ₹3 lakh on average").
- **Outliers matter a lot** (a huge miss is a disaster, e.g. under-forecasting hospital beds): RMSE, since squaring magnifies big misses.
- **Outliers should not dominate** (a few freak sales days): MAE.
- **Comparing across datasets with different units:** R².

### Always evaluate on data the model has not seen

A model can look good on the points it was fitted to and poor on new points. So the data are split into a **training set** (used to fit θ) and a **test set** (used only for the report card). An 80:20 split is common. The split must be **random** (shuffle first), because files are often sorted. Comparing MSE on train and test reveals **overfitting** (§14): train much better than test means the model memorised noise. The details of splitting and leakage are in [Note 03](03-Feature-Engineering.md).

> 💡 **Where this is used:** Kaggle regression competitions are scored by RMSE or MAE; weather services report forecast MAE in °C; finance teams report R² of factor models.

---

## 6. Multivariate Linear Regression 🟢

### Intuition

House price depends on more than area: bedrooms, floors, condition, location, nearby crime rate. **Multivariate (multiple) linear regression** gives each input its own weight and adds them up. With two inputs the "line" becomes a flat **plane** in 3-D; with more inputs it is a **hyperplane**, which we cannot draw but can compute with in exactly the same way.

### The model

Each data point now has d features. Write point i as a **feature vector** $`X_i = (x_{i1}, x_{i2}, \dots, x_{id})`$, a list of d numbers. ($`X_i \in \mathbb{R}^d`$ means "X_i is a list of d real numbers".) The model is

```math
\hat{y}_i = \theta_0 + \theta_1 x_{i1} + \theta_2 x_{i2} + \dots + \theta_d x_{id}
```

- $`\theta_0`$ is the intercept (the prediction when every feature is 0).
- $`\theta_j`$ (for j = 1, …, d) is the weight of feature j: the change in ŷ when $`x_j`$ goes up by 1 **while all other features stay fixed**.

### All n equations at once: the design matrix

Writing the model for every data point gives n equations:

```math
\begin{aligned}
\theta_0 + \theta_1 x_{11} + \dots + \theta_d x_{1d} &= y_1 \\
\theta_0 + \theta_1 x_{21} + \dots + \theta_d x_{2d} &= y_2 \\
&\;\;\vdots \\
\theta_0 + \theta_1 x_{n1} + \dots + \theta_d x_{nd} &= y_n
\end{aligned}
```

To write them as one matrix equation, put a **column of 1's** in front of the features. The 1 multiplies $`\theta_0`$, so the intercept becomes an ordinary weight:

```math
\underbrace{\begin{bmatrix}
1 & x_{11} & \cdots & x_{1d} \\
1 & x_{21} & \cdots & x_{2d} \\
\vdots & \vdots & & \vdots \\
1 & x_{n1} & \cdots & x_{nd}
\end{bmatrix}}_{X \;(n \times (d+1))}
\underbrace{\begin{bmatrix} \theta_0 \\ \theta_1 \\ \vdots \\ \theta_d \end{bmatrix}}_{\Theta \;((d+1) \times 1)}
=
\underbrace{\begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{bmatrix}}_{Y \;(n \times 1)}
```

X is called the **design matrix**: one row per data point, one column per feature, plus the column of ones. All predictions come from one matrix product, $`\hat{Y} = X\Theta`$ (row i of X times Θ gives $`\hat{y}_i`$).

### Why we cannot just "solve XΘ = Y"

With a square, invertible matrix we could write $`\Theta = X^{-1} Y`$. But X has n rows (data points) and d + 1 columns (weights), and usually n is much bigger than d + 1 (say 500 houses, 4 weights). A non-square matrix **has no inverse at all**. Worse, 500 equations in 4 unknowns almost never have an exact solution: no plane passes through 500 noisy points. So instead of demanding $`X\Theta = Y`$ exactly, we ask for the Θ that makes $`X\Theta`$ **as close as possible** to Y, in the least-squares sense. That leads to the normal equation.

> 💡 **Where this is used:** real-estate price estimates from house features, marketing-mix models (sales vs spend on TV, radio, online), and admission-chance models (GRE, TOEFL and CGPA → chance of admit).

---

## 7. The Normal Equation 🟡

### Intuition

The least-squares cost is a smooth bowl over all possible Θ. At the very bottom, the slope in every direction is zero. Setting "all slopes = 0" gives a set of linear equations, the **normal equations**, which can be solved exactly in one shot.

### The cost in matrix form

The vector of residuals is $`X\Theta - Y`$. Its squared length (**ℓ₂ norm** squared, $`\lVert z \rVert^2 = z_1^2 + \dots + z_n^2 = z^{\top} z`$) is the SSE:

```math
J(\Theta) = \lVert X\Theta - Y \rVert^2 = (X\Theta - Y)^{\top} (X\Theta - Y)
```

Here $`^{\top}`$ means **transpose** (turn rows into columns). Multiplying out, and using the fact that $`(X\Theta)^{\top} Y`$ and $`Y^{\top} X \Theta`$ are the same single number:

```math
J(\Theta) = \Theta^{\top} X^{\top} X \Theta \;-\; 2\,(X\Theta)^{\top} Y \;+\; Y^{\top} Y
```

Note the **plus** sign on the last term: $`(-Y)^{\top}(-Y) = +Y^{\top}Y`$, the sum of the squared targets.

### Setting the gradient to zero

The **gradient** $`\nabla_{\Theta} J`$ is the list of all partial derivatives $`\partial J / \partial \theta_j`$; it points uphill. Two rules from matrix calculus (both are the vector versions of $`\frac{d}{dt}(a t^2) = 2at`$ and $`\frac{d}{dt}(bt) = b`$):

- the gradient of $`\Theta^{\top} A \Theta`$ is $`2A\Theta`$ when A is symmetric (and $`X^{\top}X`$ is symmetric);
- the gradient of $`\Theta^{\top} b`$ is b.

So

```math
\nabla_{\Theta} J = 2 X^{\top} X \Theta - 2 X^{\top} Y = 0
\quad\Longrightarrow\quad
X^{\top} X \, \Theta = X^{\top} Y
\quad\Longrightarrow\quad
\boxed{\Theta = (X^{\top} X)^{-1} X^{\top} Y}
```

The middle equation is the **normal equation**. $`X^{\top}X`$ is a small square matrix of size (d + 1) × (d + 1), so it *can* have an inverse even though X cannot.

**Check against §4.** For one feature, the two rows of the normal equation are $`n\theta_0 + \theta_1\sum x_i = \sum y_i`$ and $`\theta_0 \sum x_i + \theta_1 \sum x_i^2 = \sum x_i y_i`$: exactly the two equations obtained in §4 by setting the partial derivatives to zero.

### Worked example 7.1: the hours/marks data in matrix form 🟡

```math
X = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \\ 1 & 4 \\ 1 & 5 \end{bmatrix},
\qquad
Y = \begin{bmatrix} 2 \\ 4 \\ 5 \\ 4 \\ 5 \end{bmatrix}
```

1. $`X^{\top}X`$: the entries are $`n = 5`$, $`\sum x = 15`$ and $`\sum x^2 = 1 + 4 + 9 + 16 + 25 = 55`$.
2. $`X^{\top}Y`$: the entries are $`\sum y = 20`$ and $`\sum xy = 2 + 8 + 15 + 16 + 25 = 66`$.

```math
X^{\top}X = \begin{bmatrix} 5 & 15 \\ 15 & 55 \end{bmatrix},
\qquad
X^{\top}Y = \begin{bmatrix} 20 \\ 66 \end{bmatrix}
```

3. Inverse of a 2×2 matrix: swap the diagonal, negate the off-diagonal, divide by the determinant. Determinant = 5 × 55 − 15 × 15 = 275 − 225 = 50.

```math
(X^{\top}X)^{-1} = \frac{1}{50} \begin{bmatrix} 55 & -15 \\ -15 & 5 \end{bmatrix}
```

4. Multiply:

```math
\Theta = \frac{1}{50} \begin{bmatrix} 55 \times 20 - 15 \times 66 \\ -15 \times 20 + 5 \times 66 \end{bmatrix}
= \frac{1}{50} \begin{bmatrix} 1100 - 990 \\ -300 + 330 \end{bmatrix}
= \frac{1}{50} \begin{bmatrix} 110 \\ 30 \end{bmatrix}
= \begin{bmatrix} 2.2 \\ 0.6 \end{bmatrix}
```

**Sanity check:** θ₀ = 2.2 and θ₁ = 0.6, the same line as worked example 4.1. ✓

### Worked example 7.2: two features (computed with NumPy) 🟡

Six flats: size (in 100 sq ft), age (years) and price (lakh).

| size | age | price |
|:-:|:-:|:-:|
| 10 | 5 | 40 |
| 15 | 2 | 62 |
| 12 | 10 | 41 |
| 20 | 1 | 85 |
| 8 | 15 | 24 |
| 18 | 6 | 68 |

```python
import numpy as np

features = np.array([[10, 5], [15, 2], [12, 10], [20, 1], [8, 15], [18, 6]], dtype=float)
price = np.array([40, 62, 41, 85, 24, 68], dtype=float)

X = np.c_[np.ones(len(features)), features]      # add the column of ones
print(X.T @ X)
# [[   6.   83.   39.]
#  [  83. 1257.  448.]
#  [  39.  448.  391.]]
print(X.T @ price)                                 # [ 320. 4938. 1587.]

theta = np.linalg.solve(X.T @ X, X.T @ price)      # solves (X^T X) theta = X^T y
print(theta.round(4))                              # [ 7.2278  3.8224 -1.0418]
print(np.linalg.lstsq(X, price, rcond=None)[0].round(4))   # same answer, more stable
print(round(theta @ [1, 14, 4], 2))                # 56.57 -> predicted price of a 1400 sq ft, 4-year-old flat
```

Reading the answer: price ≈ 7.23 + 3.82 × size − 1.04 × age. Each extra 100 sq ft adds about ₹3.82 lakh **for flats of the same age**, and each extra year of age takes off about ₹1.04 lakh **for flats of the same size**. The fit is very tight here (R² = 0.994).

### When XᵀX has no inverse

$`X^{\top}X`$ is **singular** (not invertible) when some feature is an exact combination of others, for example:

- the same feature stored twice (area in sq ft and area in sq m);
- dummy columns for every category *plus* the intercept column (the dummies add up to the ones column);
- more weights than data points (d + 1 > n).

Then there are infinitely many equally good Θ. `np.linalg.lstsq`, `np.linalg.pinv` (the **pseudo-inverse**) and scikit-learn still return an answer (the one with the smallest weights), but individual coefficients can no longer be interpreted. Remove the duplicate column, or use regularisation ([Note 07](07-Overfitting-Polynomial-Regression-and-Regularization.md)).

**Practical rule:** never compute `np.linalg.inv(X.T @ X) @ X.T @ y` in real code. `np.linalg.solve` or `np.linalg.lstsq` give the same answer more accurately and do not crash on near-singular matrices.

> 💡 **Where this is used:** every statistics package (R's `lm`, statsmodels' `OLS`, scikit-learn's `LinearRegression`) solves this least-squares problem directly with a stable matrix factorisation rather than by gradient descent.

---

## 8. Linear Regression with scikit-learn 🟢

In practice the whole of §§6–7 is four lines of scikit-learn. The workflow is always the same: **split → fit → predict → evaluate**.

The example uses synthetic house data (generated with NumPy so it runs anywhere): 200 houses with area (sq ft), bedrooms, and price (lakh).

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. Data: price = 5 + 0.012*sqft + 1.5*bedrooms + noise
rng = np.random.default_rng(0)
n = 200
sqft = rng.uniform(600, 3000, n).round(0)
bedrooms = rng.integers(1, 6, n)
price = 5 + 0.012 * sqft + 1.5 * bedrooms + rng.normal(0, 3, n)
housing = pd.DataFrame({"sqft": sqft, "bedrooms": bedrooms, "price": price.round(2)})

# 2. Features X (a DataFrame, 2-D) and target y (a Series, 1-D)
X = housing[["sqft", "bedrooms"]]
y = housing["price"]

# 3. Shuffle and split 80:20 (random_state makes the split repeatable)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)            # (160, 2) (40, 2)

# 4. Fit on the training set only
model = LinearRegression()
model.fit(X_train, y_train)
print(round(model.intercept_, 3), model.coef_.round(5))   # 5.873 [0.01176 1.32703]

# 5. Predict the test set and evaluate
y_pred = model.predict(X_test)
print(f"Test MSE: {mean_squared_error(y_test, y_pred):.2f}")   # Test MSE: 9.17
print(f"Test R2 : {r2_score(y_test, y_pred):.3f}")            # Test R2 : 0.901
print(f"Train R2: {model.score(X_train, y_train):.3f}")       # Train R2: 0.900

# 6. Predict a new house (same column names as in training)
new = pd.DataFrame({"sqft": [1500], "bedrooms": [3]})
print(model.predict(new).round(2))            # [27.49]
```

**Reading the output.**

- `intercept_` is θ₀ and `coef_` holds θ₁, θ₂ in the column order of X.
- The true rule used to make the data was 5 + 0.012·sqft + 1.5·bedrooms. The model recovered 5.87 + 0.01176·sqft + 1.33·bedrooms: close, but not exact, because of the noise.
- Interpretation: each extra square foot adds about 0.0118 lakh (≈ ₹1,180) **for the same number of bedrooms**; each extra bedroom adds about ₹1.33 lakh **for the same area**.
- Train R² (0.900) and test R² (0.901) are almost equal, so the model is not overfitting.
- Test MSE 9.17 lakh² means RMSE ≈ 3.03 lakh: a typical prediction is off by about ₹3 lakh, which matches the noise level (standard deviation 3) put into the data.

| Object | Meaning |
|---|---|
| `LinearRegression()` | an empty model; `fit_intercept=True` by default, so no column of ones is needed |
| `.fit(X, y)` | solves the least-squares problem; X must be 2-D (use `df[["col"]]`, double brackets, even for one feature) |
| `.predict(X)` | returns $`\hat{y} = X\theta + \theta_0`$ |
| `.score(X, y)` | returns R² on (X, y) |
| `.coef_`, `.intercept_` | the learned weights (the trailing `_` marks "learned from data") |

> 💡 **Where this is used:** this four-step pattern (split, fit, predict, score) is identical for almost every scikit-learn model, from linear regression to random forests, so learning it once pays off everywhere.

---

## 9. Gradient Descent 🟢

### Intuition

Imagine standing on a foggy hillside, wanting to reach the bottom of the valley. You cannot see the valley, but you can feel the slope under your feet. So you take a step in the steepest downhill direction, feel the slope again, take another step, and repeat. Each step brings you lower; when the ground feels flat, you are at the bottom.

**Gradient descent** does the same on the cost function $`J(\theta)`$:

1. Start with a guess for θ (often all zeros).
2. Compute the **gradient** $`\nabla J(\theta)`$: the direction in which J increases fastest.
3. Take a small step in the **opposite** direction.
4. Repeat until J stops decreasing ("convergence").

![Contours of the MSE cost for the hours/marks data with the gradient-descent path](images/06_cost_contours_gd_path.png)

Each oval in the picture joins all (θ₀, θ₁) with the same MSE, like contour lines on a map. The path starts at (0, 0), jumps quickly into the long narrow valley, then walks along the valley floor to the minimum at (2.2, 0.6).

Why not always use the normal equation? For millions of features, inverting a huge $`X^{\top}X`$ is too slow, and for most models other than linear regression (logistic regression, neural networks) there is **no** closed-form formula at all. Gradient descent works for all of them.

### The update rule

```math
\theta_j := \theta_j - \alpha \, \frac{\partial J}{\partial \theta_j} \qquad \text{for every } j \text{ at the same time}
```

- $`:=`$ means "replace the old value by the new one" (assignment, as in code).
- $`\alpha`$ (alpha) is the **learning rate**: the step size, a small positive number chosen by you (§10).
- $`\partial J / \partial \theta_j`$ is the slope of the cost in the $`\theta_j`$ direction. If it is positive, J goes up as $`\theta_j`$ grows, so we decrease $`\theta_j`$; if negative, we increase it.
- "At the same time" (**simultaneous update**): compute all the partial derivatives using the *old* θ, then update them all. Updating θ₀ first and then using the new θ₀ to compute θ₁'s slope is a bug.

In vector form: $`\theta := \theta - \alpha \nabla_{\theta} J(\theta)`$.

### Three versions of the same cost

All three have their minimum at the **same** θ; they differ only by a constant factor, which changes the size of the gradient (and therefore the right α):

| Cost | Formula | Gradient (vector form) |
|---|---|---|
| SSE | $`\sum_i (\hat{y}_i - y_i)^2`$ | $`2 X^{\top}(X\theta - y)`$ |
| MSE | $`\frac{1}{N}\sum_i (\hat{y}_i - y_i)^2`$ | $`\frac{2}{N} X^{\top}(X\theta - y)`$ |
| half-MSE | $`\frac{1}{2N}\sum_i (\hat{y}_i - y_i)^2`$ | $`\frac{1}{N} X^{\top}(X\theta - y)`$ |

The $`\frac{1}{2}`$ in the last version is there only so that the 2 from differentiating the square cancels, giving a "cleaner" gradient.

### Deriving the gradient for one feature, step by step 🟡

Take the MSE cost with $`\hat{y}_i = \theta_0 + \theta_1 x_i`$:

```math
J(\theta_0, \theta_1) = \frac{1}{N} \sum_{i=1}^{N} \big(y_i - (\theta_0 + \theta_1 x_i)\big)^2
```

**Chain rule** reminder: $`\frac{d}{dt} [g(t)]^2 = 2\, g(t) \cdot g'(t)`$.

- With respect to θ₀, the inner function $`g = y_i - \theta_0 - \theta_1 x_i`$ has derivative −1:

```math
\frac{\partial J}{\partial \theta_0} = \frac{1}{N} \sum_{i=1}^{N} 2\,(y_i - \hat{y}_i)(-1) = \frac{2}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)
```

- With respect to θ₁, the inner derivative is $`-x_i`$:

```math
\frac{\partial J}{\partial \theta_1} = \frac{1}{N} \sum_{i=1}^{N} 2\,(y_i - \hat{y}_i)(-x_i) = \frac{2}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)\, x_i
```

In words: **gradient = average of (error × input)**, times 2. For θ₀ the "input" is the constant 1. Stacking both rows, with the design matrix X (first column all ones), gives the vector form

```math
\nabla_{\theta} J = \frac{2}{N} X^{\top} (X\theta - y) = -\frac{2}{N} X^{\top} (y - X\theta)
```

The transpose $`X^{\top}`$ does the "multiply each error by its input and add up" for every θ at once. The order matters: $`X\theta`$ (an N × 1 vector of predictions), not $`\theta X`$.

The general rule, for any number of features, is the same: $`\partial J / \partial \theta_j = \frac{2}{N}\sum_i (\hat{y}_i - y_i)\, x_{ij}`$, with $`x_{i0} = 1`$.

### Worked example 9.1: three steps by hand 🟡

Data: x = [1, 2, 3, 4, 5], y = [2, 4, 5, 4, 5]. Cost: MSE. Start: θ = (0, 0). Learning rate α = 0.05.

**Iteration 1.**

1. Predictions with θ = (0, 0): ŷ = [0, 0, 0, 0, 0].
2. Errors ŷ − y = [−2, −4, −5, −4, −5]. Current MSE = (4 + 16 + 25 + 16 + 25)/5 = 86/5 = 17.2.
3. Gradient for θ₀: (2/5) × (−2 − 4 − 5 − 4 − 5) = (2/5) × (−20) = −8.
4. Gradient for θ₁: (2/5) × (−2·1 − 4·2 − 5·3 − 4·4 − 5·5) = (2/5) × (−66) = −26.4.
5. Update: θ₀ = 0 − 0.05 × (−8) = 0.4; θ₁ = 0 − 0.05 × (−26.4) = 1.32.

New MSE: predictions 1.72, 3.04, 4.36, 5.68, 7.00; errors −0.28, −0.96, −0.64, 1.68, 2.00; MSE = (0.0784 + 0.9216 + 0.4096 + 2.8224 + 4)/5 = 8.232/5 = 1.6464. The cost fell from 17.2 to 1.65 in one step.

**Iteration 2.**

1. Errors ŷ − y = [−0.28, −0.96, −0.64, 1.68, 2.00]; their sum = 1.8.
2. Gradient for θ₀: (2/5) × 1.8 = 0.72.
3. Gradient for θ₁: (2/5) × (−0.28 − 1.92 − 1.92 + 6.72 + 10.00) = (2/5) × 12.6 = 5.04.
4. Update: θ₀ = 0.4 − 0.05 × 0.72 = 0.364; θ₁ = 1.32 − 0.05 × 5.04 = 1.068. New MSE = 1.1047.

**Iteration 3.** Gradient = (−0.864, −0.72), so θ = (0.364 + 0.0432, 1.068 + 0.036) = (0.4072, 1.104). New MSE = 1.0669.

**Sanity check:** the cost goes 17.2 → 1.646 → 1.105 → 1.067, always down. Notice θ₁ overshot to 1.32 and is now coming back: that is the zig-zag into the valley visible in the contour picture. Continuing, θ approaches (2.2, 0.6) and MSE approaches 0.48, the least-squares answer.

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 5, 4, 5], dtype=float)
X = np.c_[np.ones(len(x)), x]          # design matrix: column of ones, then x
N = len(y)

theta = np.zeros(2)                    # start at (0, 0)
alpha = 0.05
for it in range(1, 2001):
    error = X @ theta - y              # y_hat - y
    grad = (2 / N) * X.T @ error       # gradient of MSE
    theta = theta - alpha * grad       # simultaneous update of both thetas
    if it in (1, 2, 3, 2000):
        print(it, theta.round(4), round(np.mean((X @ theta - y) ** 2), 4))
# 1 [0.4  1.32] 1.6464
# 2 [0.364 1.068] 1.1047
# 3 [0.4072 1.104 ] 1.0669
# 2000 [2.2 0.6] 0.48
```

> 💡 **Where this is used:** every neural network (image recognition, speech, large language models) is trained by gradient descent or one of its variants (§12). Linear regression is the cleanest place to learn it, because the answer can be checked against the normal equation.

---

## 10. The Learning Rate and Convergence 🟡

### Intuition

The learning rate is the length of your stride on the foggy hillside. Tiny strides are safe but take forever. Giant strides overshoot the valley floor and land higher up on the opposite slope; if they are too big, every step lands higher than the last and you fly off the mountain.

![MSE against iteration for three good learning rates (left) and a too-large one (right)](images/06_learning_rates.png)

On the hours/marks data (cost = MSE, start at 0):

| α | What happens | Iterations until MSE changes by less than 10⁻⁹ |
|:-:|---|:-:|
| 0.01 | converges, slowly | 2,259 |
| 0.05 | converges | 497 |
| 0.08 | converges, faster | 318 |
| 0.09 | **diverges**: MSE grows without limit (about 3 × 10⁵ after 40 steps) | never |

### How to choose α in practice

1. Try values on a log scale: 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, …
2. Plot the cost against the iteration number (a **learning curve**). It should fall steadily and flatten out.
3. If the cost goes **up** or jumps around, α is too big: reduce it.
4. If the cost is still falling steeply at the end, α is too small (or more iterations are needed).
5. Choose the largest α that still gives a smooth, steadily falling curve.

### When to stop: convergence tests

"Repeat until convergence" needs a concrete rule. Common choices (often combined):

- a **maximum number of iterations** (e.g. 100 or 1,000), so the loop always ends;
- the **change in cost** between two iterations is below a tolerance, e.g. $`\lvert J_{\text{old}} - J_{\text{new}} \rvert < 10^{-8}`$;
- the **size of the gradient** is below a tolerance (at the minimum the gradient is 0).

### SSE vs MSE: the same α does not work for both

The SSE gradient is N times the MSE gradient. So a learning rate that works for MSE must be divided by N to give the identical path with SSE. With 400 training rows, α = 0.1 for MSE corresponds to α = 0.1/400 = 0.00025 for SSE. That is why gradient descent on an SSE cost needs very small learning rates.

### Why there is a limit on α 🔴

For least squares, the cost is an exact quadratic bowl, and one can show that gradient descent converges if and only if

```math
0 < \alpha < \frac{2}{\lambda_{\max}}
```

where $`\lambda_{\max}`$ is the largest **eigenvalue** of the **Hessian** H (the matrix of second derivatives; it measures the curvature of the bowl). For MSE, $`H = \frac{2}{N}X^{\top}X`$; for SSE, $`H = 2X^{\top}X`$.

For the hours/marks data,

```math
H = \frac{2}{5}\begin{bmatrix} 5 & 15 \\ 15 & 55 \end{bmatrix} = \begin{bmatrix} 2 & 6 \\ 6 & 22 \end{bmatrix}
```

Its eigenvalues solve $`\lambda^2 - 24\lambda + 8 = 0`$ (trace 24, determinant 2·22 − 6·6 = 8), so $`\lambda = 12 \pm \sqrt{136}`$, i.e. 23.66 and 0.338. The limit is α < 2/23.66 = 0.0845, which is exactly why 0.08 converged and 0.09 diverged.

The **ratio** of the largest to the smallest eigenvalue (here 23.66/0.338 ≈ 70) is the **condition number**. A large ratio means a long, narrow valley: α must be small enough for the steep direction, which makes progress along the flat direction painfully slow. Feature scaling (§11) shrinks this ratio.

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5], dtype=float)
X = np.c_[np.ones(5), x]
H = (2 / len(x)) * X.T @ X                 # Hessian of the MSE cost
eig = np.linalg.eigvalsh(H)
print(eig.round(3), round(2 / eig.max(), 4))   # [ 0.338 23.662] 0.0845
```

---

## 11. Feature Scaling and Gradient Descent from Scratch 🟡

### Why scaling matters for gradient descent

Suppose one feature is area (600 to 3,000) and another is bedrooms (1 to 5). A change of 0.001 in the area weight shifts predictions by up to 3, while the same change in the bedrooms weight shifts them by at most 0.005. The cost bowl is then extremely stretched: steep along one weight, almost flat along the other. One learning rate cannot suit both directions.

**Standardisation** (z-score scaling) puts every feature on the same footing:

```math
z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}
```

- $`\mu_j`$ is the mean of feature j and $`\sigma_j`$ its standard deviation, **computed on the training set only**.
- After scaling, every feature has mean 0 and standard deviation 1.
- The test set (and any new data point) is scaled with the **same** training $`\mu_j`$ and $`\sigma_j`$. Using test-set statistics would leak information from the test set into training (see [Note 03](03-Feature-Engineering.md)).

On the house data of §8 (160 training rows), the condition number of $`X^{\top}X`$ is about 46 million without scaling and about 1.1 after scaling. Unscaled gradient descent, even with α at 90 % of its stability limit, still has SSE ≈ 3,615 after 100 iterations; scaled gradient descent reaches the exact minimum (SSE ≈ 1,307) in under 10.

Scaling **does not change the predictions** of the final least-squares model; it only changes the numbers in θ and makes gradient descent fast. (The normal equation and scikit-learn's `LinearRegression` do not need scaling.)

### Converting the weights back to original units

A model trained on scaled features reads $`\hat{y} = w_0 + \sum_j w_j z_j`$. Substituting $`z_j = (x_j - \mu_j)/\sigma_j`$:

```math
\hat{y} = \underbrace{\Big(w_0 - \sum_j \frac{w_j \mu_j}{\sigma_j}\Big)}_{\beta_0} + \sum_j \underbrace{\frac{w_j}{\sigma_j}}_{\beta_j} x_j
```

So the original-unit slope is $`\beta_j = w_j / \sigma_j`$ and the original intercept is $`\beta_0 = w_0 - \sum_j w_j \mu_j / \sigma_j`$.

**Example:** a scaled model $`\hat{y} = 50 + 8z`$ with $`\mu = 100`$, $`\sigma = 20`$. Then $`\beta_1 = 8/20 = 0.4`$ and $`\beta_0 = 50 - 8 \times 100/20 = 50 - 40 = 10`$, so $`\hat{y} = 10 + 0.4x`$. Check at $`x = 100`$: z = 0 gives 50, and 10 + 0.4 × 100 = 50. ✓

The scaled weights are useful too: $`w_j`$ is the change in ŷ when feature j rises by **one standard deviation**, so the features can be compared directly. The one with the largest $`\lvert w_j \rvert`$ is the most influential.

### Complete example: gradient descent on SSE without scikit-learn

The full pipeline, using NumPy only: shuffle and split 80:20, standardise with training statistics, add the ones column, run 100 iterations of gradient descent on SSE, compare with the normal equation, report SSE, MSE and R² on both sets, and convert the weights back.

```python
import numpy as np

# Same synthetic houses as in section 8
rng = np.random.default_rng(0)
n = 200
sqft = rng.uniform(600, 3000, n).round(0)
bedrooms = rng.integers(1, 6, n)
price = (5 + 0.012 * sqft + 1.5 * bedrooms + rng.normal(0, 3, n)).round(2)
X = np.c_[sqft, bedrooms].astype(float)
y = price

# 1. Shuffle and split 80:20
idx = np.random.default_rng(7).permutation(n)
n_train = int(0.8 * n)                                  # 160
tr, te = idx[:n_train], idx[n_train:]
X_train, X_test, y_train, y_test = X[tr], X[te], y[tr], y[te]

# 2. Standardise with TRAINING mean and std only
mu, sigma = X_train.mean(axis=0), X_train.std(axis=0)
A_train = np.c_[np.ones(n_train), (X_train - mu) / sigma]
A_test = np.c_[np.ones(n - n_train), (X_test - mu) / sigma]

# 3. Gradient descent on SSE
def sse(y, y_hat):
    return np.sum((y - y_hat) ** 2)

def gradient_descent_sse(A, y, alpha, n_iter=100):
    w = np.zeros(A.shape[1])
    history = []
    for _ in range(n_iter):
        grad = 2 * A.T @ (A @ w - y)       # gradient of SSE
        w = w - alpha * grad
        history.append(sse(y, A @ w))
    return w, history

w, history = gradient_descent_sse(A_train, y_train, alpha=0.003)
print("SSE after 1, 10, 100 steps:", [round(float(history[k]), 2) for k in (0, 9, 99)])
# SSE after 1, 10, 100 steps: [1608.28, 1307.44, 1307.44]
print("GD weights     :", w.round(4))      # [31.7809  8.7311  1.6422]
print("Normal equation:", np.linalg.solve(A_train.T @ A_train, A_train.T @ y_train).round(4))
# Normal equation: [31.7809  8.7311  1.6422]

# 4. Metrics on train and test
def report(y, y_hat):
    s = sse(y, y_hat)
    return round(float(s), 2), round(float(s) / len(y), 3), round(float(1 - s / np.sum((y - y.mean()) ** 2)), 4)

print("train SSE, MSE, R2:", report(y_train, A_train @ w))   # (1307.44, 8.171, 0.9081)
print("test  SSE, MSE, R2:", report(y_test, A_test @ w))     # (473.64, 11.841, 0.8596)

# 5. Back to original units
beta = w[1:] / sigma
beta0 = w[0] - np.sum(w[1:] * mu / sigma)
print(round(beta0, 4), beta.round(5))      # 6.081 [0.01192 1.15829]
```

**Reading the output.**

- The SSE drops from about 1,608 after the first step to its minimum 1,307.44 within 10 steps, and the weights match the normal equation to 4 decimals: gradient descent has converged.
- Train SSE (1,307) is much bigger than test SSE (474) only because train has 4 times as many rows. **MSE** is the fair comparison: 8.17 vs 11.84.
- R² is 0.908 on train and 0.860 on test. Test is a little worse, as expected for unseen data, but not dramatically: no serious overfitting.
- Learning rate: for this data $`2/\lambda_{\max}(2A^{\top}A) \approx 0.00588`$. α = 0.003 converges; α = 0.006 (just above the limit) diverges.

> 💡 **Where this is used:** scaling inside a pipeline (`StandardScaler` → model) is standard for every gradient-based model in scikit-learn (`SGDRegressor`, `LogisticRegression`, neural networks) and for distance-based models (k-NN, k-means, SVM).

---

## 12. Batch, Stochastic and Mini-batch Gradient Descent 🟡

### Intuition

To decide which way is downhill, **batch** gradient descent asks *every* training example and averages their opinions before taking one step. **Stochastic** gradient descent (SGD) asks *one* randomly chosen example and steps at once. **Mini-batch** asks a small group (say 32). Asking everyone gives the most accurate direction; asking one person gives a noisy direction but lets you take many more steps for the same effort.

### Definitions

- **Batch gradient descent:** every update uses the gradient computed over the **entire** training set. This is what §§9–11 did. Each step is accurate but costs a full pass over the data.
- **Stochastic gradient descent:** shuffle the training set, then go through it one example at a time; after **each** example i, update with the gradient of that example's error alone (formula below). One full pass through the data is called an **epoch**.
- **Mini-batch gradient descent:** the same, but each update uses a small random batch of B examples (typically 16 to 512). This is the default for training neural networks.

The SGD update for example i (the MSE gradient with N = 1):

```math
\theta_j := \theta_j - \alpha \cdot 2\,(\hat{y}_i - y_i)\, x_{ij} \qquad \text{for every } j
```

| | Batch | Stochastic (SGD) | Mini-batch |
|---|---|---|---|
| Examples per update | all N | 1 | B (e.g. 32) |
| Updates per epoch | 1 | N | N / B |
| Path to the minimum | smooth | noisy, zig-zag | mildly noisy |
| Ends at | the exact minimum | jitters around the minimum (unless α is reduced over time) | close to the minimum |
| Good for | small data | huge or streaming data | most deep learning |

```python
import numpy as np

# Scaled house data as in section 11 (A_train has the ones column)
rng = np.random.default_rng(0)
n = 200
sqft = rng.uniform(600, 3000, n).round(0)
bedrooms = rng.integers(1, 6, n)
price = (5 + 0.012 * sqft + 1.5 * bedrooms + rng.normal(0, 3, n)).round(2)
X = np.c_[sqft, bedrooms].astype(float)
idx = np.random.default_rng(7).permutation(n)
tr = idx[:160]
mu, sigma = X[tr].mean(axis=0), X[tr].std(axis=0)
A_train, y_train = np.c_[np.ones(160), (X[tr] - mu) / sigma], price[tr]

w = np.zeros(3)
order_rng = np.random.default_rng(1)
for epoch in range(20):
    for i in order_rng.permutation(len(y_train)):        # one example at a time
        error = A_train[i] @ w - y_train[i]
        w = w - 0.01 * 2 * error * A_train[i]
print(w.round(3))                                          # [31.532  8.655  1.417]
print(round(np.sum((A_train @ w - y_train) ** 2), 2))     # 1326.74  (batch minimum: 1307.44)
```

SGD lands close to the batch answer (31.781, 8.731, 1.642) but not exactly on it: with a fixed α it keeps jittering around the minimum. Shrinking α over the epochs removes the jitter.

> 💡 **Where this is used:** scikit-learn's `SGDRegressor` implements SGD for linear models on data too large for memory; deep-learning libraries train with mini-batches (often with refinements such as momentum and Adam).

---

## 13. Normal Equation or Gradient Descent? 🟢

| | Normal equation | Gradient descent |
|---|---|---|
| Answer | exact, in one step | approximate, after many steps |
| Learning rate | not needed | must be chosen |
| Iterations | none | many |
| Feature scaling | not needed | strongly recommended |
| Cost | solving a (d + 1) × (d + 1) system: roughly proportional to d³ | each step roughly proportional to N × d |
| Fine when | up to a few thousand features | millions of features or rows |
| Works for other models? | only linear least squares (and a few relatives) | almost every model, including logistic regression and neural networks |

Rule of thumb: for ordinary linear regression with a modest number of features, use the exact solution (`LinearRegression`, `np.linalg.lstsq`). Learn gradient descent because it is how almost every other model is trained.

---

## 14. Beyond Straight Lines: Polynomial Curve Fitting 🟡

### Intuition

Some relationships curve: temperature over a year, the trajectory of a ball, the price of a car against its age. A straight line cannot follow a curve, but a **polynomial** can. The trick is that a polynomial is still a weighted sum, just of *new features* $`x, x^2, x^3, \dots`$. So all of linear regression (least squares, the normal equation, gradient descent) carries over unchanged.

### The model

```math
y(x, \mathbf{w}) = w_0 + w_1 x + w_2 x^2 + \dots + w_M x^M = \sum_{j=0}^{M} w_j x^j
```

- M is the **degree** (order) of the polynomial.
- $`\mathbf{w} = (w_0, \dots, w_M)`$ are the weights to learn.
- The model is a curve in x, but it is **linear in the weights** w: each $`w_j`$ just multiplies a known number $`x^j`$. "Linear regression" means linear in the parameters, not necessarily a straight line in x.

More generally, any fixed transformations of the input, written $`\phi(x) = (\phi_0(x), \phi_1(x), \dots, \phi_k(x))`$ (**basis functions** or a **feature map**), give a model $`\hat{y} = \theta^{\top}\phi(x)`$ that is still linear in θ. Stack the rows $`\phi(x_i)^{\top}`$ into a matrix Φ (the design matrix of the new features) and the least-squares cost is

```math
J(\theta) = \sum_{i=1}^{m} \big(\theta^{\top}\phi(x_i) - y_i\big)^2 = \lVert \Phi\theta - y \rVert^2
```

with gradient $`\partial J/\partial\theta_j = \sum_i 2\,(\theta^{\top}\phi(x_i) - y_i)\,\phi_j(x_i)`$: the same "error × input" rule, with $`\phi_j(x_i)`$ as the input.

### The error function and the RMS error

A common convention for curve fitting halves the SSE:

```math
E(\mathbf{w}) = \frac{1}{2} \sum_{n=1}^{N} \big\{ y(x_n, \mathbf{w}) - t_n \big\}^2
```

Here $`t_n`$ is the target (the observed value) for input $`x_n`$; it plays the role of y. To compare data sets of different sizes on the scale of the targets, use the **root-mean-square error**

```math
E_{\text{RMS}} = \sqrt{2E(\mathbf{w}^{\star}) / N}
```

where $`\mathbf{w}^{\star}`$ is the fitted weight vector. Since $`2E/N`$ is just the MSE, $`E_{\text{RMS}}`$ is the RMSE of §5.

### Choosing the degree: underfitting and overfitting

Ten training points were generated from the curve $`t = \sin(2\pi x)`$ plus Gaussian noise (standard deviation 0.3), and polynomials of degree 0 to 9 were fitted by least squares. A separate test set of 100 new points measures how well each curve generalises.

![Polynomials of degree 0, 1, 3 and 9 fitted to 10 noisy points of sin(2πx)](images/06_polynomial_degrees.png)

- **M = 0** (a constant) and **M = 1** (a straight line) are too simple: they miss the wave. This is **underfitting**.
- **M = 3** follows the true curve closely.
- **M = 9** has 10 weights for 10 points, so it passes through **every** training point (training error 0) but swings wildly in between. This is **overfitting**: the model has memorised the noise.

![Training and test RMS error against polynomial degree](images/06_train_test_rms.png)

| Degree M | Train $`E_{\text{RMS}}`$ | Test $`E_{\text{RMS}}`$ | Largest \|weight\| |
|:-:|:-:|:-:|:-:|
| 0 | 0.860 | 0.753 | 0.0 |
| 1 | 0.787 | 0.567 | 1.1 |
| 3 | 0.407 | 0.408 | 34.4 |
| 6 | 0.182 | 0.453 | 2,050 |
| 9 | 0.000 | 0.686 | 249,521 |

Training error always falls as M grows; test error falls, bottoms out (here at M = 3 or 4), and then rises. The best model is the one with the lowest **test** error. Two more warning signs of overfitting:

- **Exploding weights.** The degree-9 weights reach about 250,000 in size, with alternating signs, so that huge positive and negative terms almost cancel at the training points.
- **Too little data.** With the same degree 9 but **100** training points, the curve becomes smooth again (test $`E_{\text{RMS}}`$ about 0.32): more data allows a more flexible model.

The cures (more data, choosing M by validation, and **regularisation**, which adds a penalty on large weights: **Ridge** uses $`\lambda\sum w_j^2`$, **Lasso** uses $`\lambda\sum\lvert w_j\rvert`$, **Elastic Net** mixes both) are the subject of [Note 07](07-Overfitting-Polynomial-Regression-and-Regularization.md).

### Polynomial regression in scikit-learn

`PolynomialFeatures` builds the new columns; `LinearRegression` then fits them.

```python
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

# What PolynomialFeatures produces for 2 features a, b with degree 2
poly = PolynomialFeatures(degree=2)
print(poly.fit_transform([[2, 3]]))                  # [[1. 2. 3. 4. 6. 9.]]
print(poly.get_feature_names_out(["a", "b"]))        # ['1' 'a' 'b' 'a^2' 'a b' 'b^2']

# Degree-3 fit to 10 noisy points of sin(2*pi*x)
rng = np.random.default_rng(3)
x = np.linspace(0, 1, 10)
t = np.sin(2 * np.pi * x) + rng.normal(0, 0.3, 10)
model = make_pipeline(PolynomialFeatures(degree=3), LinearRegression())
model.fit(x.reshape(-1, 1), t)                       # x must be 2-D: one column
print(model[-1].intercept_.round(2), model[-1].coef_.round(2))   # 0.13 [  0.    9.93 -34.4   25.12]
```

`PolynomialFeatures` includes a constant column of ones (`include_bias=True`), whose weight `LinearRegression` leaves at 0 because it fits its own intercept. With d input features and degree 2 it creates 1 + d + d(d + 1)/2 columns (6 for d = 2, 10 for d = 3): the number of columns grows fast, which is one more reason flexible models overfit.

> 💡 **Where this is used:** calibration curves of sensors, dose-response curves in pharmacology, and engineering fits (drag against speed) are low-degree polynomial regressions; the "feature map then linear model" idea reappears in kernel methods and neural networks.

---

## 15. Why Least Squares? The Probabilistic View 🟡

### Intuition

Why square the errors, rather than take absolute values or fourth powers? One clean answer: **if the noise in the data follows a bell curve (a Gaussian), then the least-squares line is the line that makes the observed data most probable.** Least squares is not an arbitrary choice; it is what "pick the most believable line" means under Gaussian noise.

Analogy: a detective with several suspects picks the one under whom the evidence is least surprising. Maximum likelihood does the same with candidate parameter values θ: it picks the θ under which the observed data are most likely.

![Each observed y modelled as the line's value plus Gaussian noise](images/06_gaussian_noise_model.png)

### Step 1: a model for the noise

Assume each target is the linear prediction plus an error:

```math
y^{(i)} = \theta^{\top} x^{(i)} + \epsilon^{(i)}
```

- $`x^{(i)}`$ is the feature vector of example i (with a leading 1 for the intercept), $`y^{(i)}`$ its target, and $`\theta^{\top}x^{(i)} = \theta_0 + \theta_1 x^{(i)}_1 + \dots`$ the prediction.
- $`\epsilon^{(i)}`$ is the error: unmodelled effects or random noise.

Assume the errors are **IID** (independent and identically distributed: each one is drawn separately, from the same distribution) **Gaussian with mean 0 and variance σ²**, written $`\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)`$. The Gaussian (normal) density is

```math
p(\epsilon^{(i)}) = \frac{1}{\sqrt{2\pi}\,\sigma} \exp\!\left( -\frac{(\epsilon^{(i)})^2}{2\sigma^2} \right)
```

Small errors are likely; large errors are exponentially unlikely.

### Step 2: the distribution of each y

Since $`\epsilon^{(i)} = y^{(i)} - \theta^{\top}x^{(i)}`$:

```math
p(y^{(i)} \mid x^{(i)}; \theta) = \frac{1}{\sqrt{2\pi}\,\sigma} \exp\!\left( -\frac{(y^{(i)} - \theta^{\top}x^{(i)})^2}{2\sigma^2} \right)
```

The notation $`p(y^{(i)} \mid x^{(i)}; \theta)`$ reads "the density of $`y^{(i)}`$ given $`x^{(i)}`$, for parameter value θ". Equivalently, $`y^{(i)} \mid x^{(i)}; \theta \sim \mathcal{N}(\theta^{\top}x^{(i)}, \sigma^2)`$: y is normally distributed around the line, as in the picture.

### Step 3: the likelihood of all the data

Collect all inputs into the design matrix X and all targets into the vector $`\vec{y}`$. The probability (density) of the whole data set, $`p(\vec{y} \mid X; \theta)`$, viewed as a function of θ with the data held fixed, is called the **likelihood** $`L(\theta)`$. Because the errors are independent, the joint density is the **product** of the individual densities (as for independent coin tosses):

```math
L(\theta) = \prod_{i=1}^{m} p(y^{(i)} \mid x^{(i)}; \theta) = \prod_{i=1}^{m} \frac{1}{\sqrt{2\pi}\,\sigma} \exp\!\left( -\frac{(y^{(i)} - \theta^{\top}x^{(i)})^2}{2\sigma^2} \right)
```

(m is the number of training examples; $`\prod`$ means "multiply all the terms", as $`\sum`$ means "add".)

The **principle of maximum likelihood**: choose θ to make the observed data as probable as possible, i.e. maximise $`L(\theta)`$. The result is the **maximum-likelihood estimate (MLE)**.

### Step 4: take the log

Products are awkward; the logarithm turns them into sums. Since log is an increasing function, the θ that maximises L also maximises $`\ell(\theta) = \log L(\theta)`$ (the **log-likelihood**). Using $`\log(ab) = \log a + \log b`$ and $`\log e^{u} = u`$:

```math
\begin{aligned}
\ell(\theta) &= \log \prod_{i=1}^{m} \frac{1}{\sqrt{2\pi}\,\sigma} \exp\!\left( -\frac{(y^{(i)} - \theta^{\top}x^{(i)})^2}{2\sigma^2} \right) \\
&= \sum_{i=1}^{m} \left[ \log \frac{1}{\sqrt{2\pi}\,\sigma} - \frac{(y^{(i)} - \theta^{\top}x^{(i)})^2}{2\sigma^2} \right] \\
&= m \log \frac{1}{\sqrt{2\pi}\,\sigma} \;-\; \frac{1}{\sigma^2} \cdot \frac{1}{2} \sum_{i=1}^{m} \big(y^{(i)} - \theta^{\top}x^{(i)}\big)^2
\end{aligned}
```

### Step 5: read off the answer

The first term does not involve θ. The second is a positive constant $`1/\sigma^2`$ times

```math
\frac{1}{2} \sum_{i=1}^{m} \big(y^{(i)} - \theta^{\top}x^{(i)}\big)^2 = J(\theta)
```

with a **minus** sign in front. So making $`\ell(\theta)`$ as large as possible is the same as making $`J(\theta)`$ as small as possible:

> **Under IID Gaussian noise, the maximum-likelihood estimate of θ is exactly the least-squares estimate.**

Note that σ does not affect which θ wins: the answer is the same whatever the noise level.

### Worked example 15.1: which line is more likely? 🟡

Data: x = [1, 2, 3, 4, 5], y = [2, 4, 5, 4, 5]. Take σ = 1 and compare two candidate lines.

| | Line A: ŷ = 2.2 + 0.6x | Line B: ŷ = 1 + x |
|---|---|---|
| Predictions | 2.8, 3.4, 4.0, 4.6, 5.2 | 2, 3, 4, 5, 6 |
| Residuals | −0.8, 0.6, 1.0, −0.6, −0.2 | 0, 1, 1, −1, −1 |
| SSE | 2.40 | 4.00 |

With m = 5, $`\log\frac{1}{\sqrt{2\pi}} = -0.9189`$, so $`\ell = 5 \times (-0.9189) - \text{SSE}/2 = -4.5947 - \text{SSE}/2`$:

- Line A: ℓ = −4.5947 − 1.20 = **−5.7947**
- Line B: ℓ = −4.5947 − 2.00 = **−6.5947**

Line A has the higher log-likelihood **because** it has the smaller SSE. (In ordinary probability terms, $`L_A = e^{-5.7947} \approx 0.00304`$ is about 2.2 times $`L_B \approx 0.00137`$.)

```python
import numpy as np
from scipy import stats, optimize

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 5, 4, 5], dtype=float)

for b0, b1 in [(2.2, 0.6), (1.0, 1.0)]:
    resid = y - (b0 + b1 * x)
    loglik = stats.norm.logpdf(resid, loc=0, scale=1).sum()
    print((b0, b1), "SSE =", round(np.sum(resid ** 2), 2), " log-likelihood =", round(loglik, 4))
# (2.2, 0.6) SSE = 2.4  log-likelihood = -5.7947
# (1.0, 1.0) SSE = 4.0  log-likelihood = -6.5947

# Maximise the likelihood numerically (minimise its negative) over b0, b1 and log(sigma)
def neg_loglik(p):
    b0, b1, log_s = p
    return -stats.norm.logpdf(y, loc=b0 + b1 * x, scale=np.exp(log_s)).sum()

res = optimize.minimize(neg_loglik, x0=[0, 0, 0])
print(res.x[:2].round(4), round(np.exp(res.x[2]), 4))   # [2.2 0.6] 0.6928
```

The numerical maximum-likelihood fit lands on (2.2, 0.6), the least-squares line. ✓

### The noise level σ 🔴

Maximising $`\ell`$ over σ as well (set $`\partial\ell/\partial\sigma = 0`$) gives

```math
\hat{\sigma}^2_{\text{MLE}} = \frac{1}{m}\sum_{i=1}^{m} \big(y^{(i)} - \hat{y}^{(i)}\big)^2 = \text{MSE}
```

For the example, $`\hat{\sigma} = \sqrt{0.48} = 0.6928`$, matching the optimiser's output above. (Statistics packages usually divide by $`m - p`$ instead, where p is the number of fitted weights, to remove a small bias.)

### What if the noise is not Gaussian? 🔴

The same reasoning with other noise models gives other costs. If the errors follow a **Laplace** distribution (density proportional to $`e^{-\lvert\epsilon\rvert/b}`$, heavier tails, more outliers), maximum likelihood gives **least absolute deviations**, i.e. minimising the MAE. This is why MAE-based regression is more robust to outliers.

> 💡 **Where this is used:** the probabilistic view justifies the standard errors, confidence intervals and p-values that statsmodels prints for each coefficient, and it is the starting point for logistic regression and other generalised linear models, which use a different noise distribution and so a different cost.

---

## 16. Assumptions and Residual Checks 🟡

The least-squares line can always be computed. Whether it is **trustworthy** (good predictions, honest error estimates) depends on four assumptions, remembered as **LINE**:

| Letter | Assumption | What goes wrong if it fails | How to check |
|:-:|---|---|---|
| **L** | **Linearity:** the average of y really is a straight-line (or planar) function of x | systematic errors; curved residual pattern | scatterplots; residual vs fitted plot |
| **I** | **Independence:** the errors do not influence each other | over-confident error estimates | residuals over time ([Note 09](09-Time-Series-Trend-Analysis.md)): no runs or waves |
| **N** | **Normality:** the errors are roughly Gaussian | the MLE justification and p-values weaken | histogram / Q-Q plot of residuals ([Note 08](08-Hypothesis-Testing-Normality-Z-t-ANOVA.md)) |
| **E** | **Equal variance** (**homoscedasticity**): the spread of the errors is the same for all x | some predictions much less reliable than others | residual vs fitted plot: no funnel shape |

The single most useful diagnostic is the **residual plot**: residuals $`e_i`$ on the vertical axis against fitted values $`\hat{y}_i`$ on the horizontal axis.

![Residual plots: a random band for straight-line data, a U-shape when a line is fitted to curved data](images/06_residual_plots.png)

- **Good:** a structureless horizontal band around 0 (left).
- **Curve (U or arch):** the relationship is not linear; add polynomial terms or transform a variable (right).
- **Funnel (spread grows with ŷ):** unequal variance; try modelling log(y).

```python
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(11)
x = np.linspace(0, 10, 80)
y = 3 + 0.5 * x ** 2 + rng.normal(0, 2, 80)       # curved truth
slope, intercept = np.polyfit(x, y, 1)            # but a straight line is fitted
fitted = intercept + slope * x
plt.scatter(fitted, y - fitted, s=12)
plt.axhline(0, color="gray")
plt.xlabel("fitted value"); plt.ylabel("residual")
plt.show()                                        # a clear U-shape: the line is the wrong model
```

---

## 17. ⚠️ Common Confusions

- **"Linear" regression means linear in the parameters**, not necessarily a straight line in x. $`\hat{y} = w_0 + w_1 x + w_2 x^2`$ is a linear regression (§14).
- **Residual vs error.** The error ε is the unknown gap to the *true* line; the residual e is the observed gap to the *fitted* line. We never see ε, only e.
- **Correlation vs slope.** r has no units and lies in [−1, 1]; the slope $`b_1 = r\,s_y/s_x`$ has units of y per unit of x and can be any size. A steep slope does not mean a strong relationship.
- **R² is not accuracy.** R² = 0.9 does not mean "90 % of predictions are correct". It means the model removes 90 % of the squared error of always predicting the mean.
- **R² can be negative** on a test set: the model is worse than predicting the training mean.
- **A high R² does not prove the model is right.** A straight line fitted to curved data can have a high R² and still be systematically wrong; check the residual plot.
- **SSE vs MSE.** SSE grows with the number of points; compare train and test with MSE (or RMSE), not SSE.
- **The learning rate is not "the faster the better".** Above $`2/\lambda_{\max}`$ gradient descent diverges. Rising cost means α is too big, not that more iterations are needed.
- **Scaling with test statistics** (or with the whole data before splitting) leaks test information. Fit μ and σ on the training set only.
- **Scaled coefficients are in "per standard deviation" units.** Convert with $`\beta_j = w_j/\sigma_j`$ before saying "per GRE point".
- **`X` must be 2-D in scikit-learn.** `df["area"]` is a 1-D Series and raises an error in `.fit`; use `df[["area"]]`.
- **`np.polyfit` returns the highest power first:** `[slope, intercept]`, the opposite order to (θ₀, θ₁).
- **Gradient descent and the normal equation solve the same problem.** Gradient descent is not a different model; when it converges it reaches the same θ.
- **A coefficient is "holding the other features fixed".** In multiple regression, the weight of bedrooms is the effect of an extra bedroom for houses of the same area, which can differ (even in sign) from the simple-regression slope of price on bedrooms alone.
- **Extrapolation.** The fitted line describes the range of x it saw. Predictions far outside it can be absurd.
- **Zero training error is a warning, not a triumph.** It usually means overfitting (§14).

---

## 18. ❓ Exam / Viva Questions

<details><summary>1. What is regression, and how does it differ from classification?</summary>

Regression is supervised learning where the target is a continuous number (price, temperature). Classification predicts a category (spam / not spam). Both learn from labelled examples.

</details>

<details><summary>2. Write the least-squares formulas for the slope and intercept and explain them.</summary>

$`b_1 = \sum (x_i - \bar{x})(y_i - \bar{y}) / \sum (x_i - \bar{x})^2`$ (how much x and y vary together, divided by how much x varies on its own; equals cov(x, y)/var(x)); $`b_0 = \bar{y} - b_1\bar{x}`$ (the line passes through the means).

</details>

<details><summary>3. Why do we minimise squared errors rather than the sum of errors?</summary>

Positive and negative residuals cancel in a plain sum, so a bad line can have total error 0. Squaring makes every error positive, punishes large errors more, gives a smooth cost with a single minimum and a closed-form solution, and corresponds to maximum likelihood under Gaussian noise.

</details>

<details><summary>4. Define MSE, RMSE, MAE and R². Which have the units of y?</summary>

MSE = mean of squared residuals (units y²). RMSE = √MSE (units of y). MAE = mean of absolute residuals (units of y). R² = 1 − SS_res/SS_tot (no units; share of variation explained).

</details>

<details><summary>5. What does R² = 0 mean? Can R² be negative?</summary>

R² = 0: the model is no better than always predicting the mean. On training data a least-squares fit with intercept has R² ≥ 0; on test data R² can be negative, meaning the model is worse than predicting the mean.

</details>

<details><summary>6. Derive the normal equation.</summary>

$`J(\Theta) = (X\Theta - Y)^{\top}(X\Theta - Y) = \Theta^{\top}X^{\top}X\Theta - 2\Theta^{\top}X^{\top}Y + Y^{\top}Y`$. Gradient: $`2X^{\top}X\Theta - 2X^{\top}Y`$. Setting it to zero: $`X^{\top}X\Theta = X^{\top}Y`$, so $`\Theta = (X^{\top}X)^{-1}X^{\top}Y`$ when $`X^{\top}X`$ is invertible.

</details>

<details><summary>7. Why do we add a column of ones to the design matrix?</summary>

So that the intercept θ₀ is multiplied by 1 in every row and can be treated as an ordinary weight; then all predictions are the single product XΘ.

</details>

<details><summary>8. When is XᵀX not invertible, and what do you do?</summary>

When features are perfectly collinear (duplicate or linearly dependent columns, all dummy columns plus intercept) or when there are more weights than data points. Remove redundant columns, use the pseudo-inverse / `lstsq`, or regularise (Ridge).

</details>

<details><summary>9. State the gradient-descent update rule and the role of the learning rate.</summary>

θ := θ − α ∇J(θ), with all components updated simultaneously. α is the step size: too small means slow convergence, too large means overshooting and divergence.

</details>

<details><summary>10. Give the gradient of the MSE cost for linear regression.</summary>

$`\nabla J = \frac{2}{N}X^{\top}(X\theta - y)`$; component j is $`\frac{2}{N}\sum_i (\hat{y}_i - y_i)x_{ij}`$ with $`x_{i0} = 1`$.

</details>

<details><summary>11. How do you know gradient descent has converged?</summary>

The cost stops decreasing: the change in cost between iterations, or the size of the gradient, falls below a small tolerance. A maximum number of iterations is also set. A plot of cost against iteration should flatten.

</details>

<details><summary>12. Why scale features before gradient descent? Which statistics do you use?</summary>

Features on very different scales make the cost bowl long and narrow, forcing a tiny α and slow progress. Standardise each feature with the training set's mean and standard deviation, and apply the same numbers to the test set.

</details>

<details><summary>13. Batch vs stochastic gradient descent?</summary>

Batch uses all training examples for each update (accurate, smooth, slow per step). Stochastic uses one example per update (noisy, many cheap steps, good for huge data; ends up jittering near the minimum).

</details>

<details><summary>14. Why is polynomial regression still "linear" regression?</summary>

The model $`\sum w_j x^j`$ is linear in the weights; the powers of x are just new feature columns. The same least-squares machinery applies.

</details>

<details><summary>15. What is overfitting? How does it show up in train and test errors?</summary>

The model fits the noise in the training data rather than the underlying pattern. Training error keeps falling (to 0 for a degree-9 polynomial on 10 points) while test error rises; weights often become huge.

</details>

<details><summary>16. Explain the probabilistic interpretation of linear regression.</summary>

Assume $`y^{(i)} = \theta^{\top}x^{(i)} + \epsilon^{(i)}`$ with IID $`\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)`$. The log-likelihood is a constant minus $`\frac{1}{\sigma^2}\cdot\frac{1}{2}\sum (y^{(i)} - \theta^{\top}x^{(i)})^2`$, so maximising likelihood is the same as minimising the least-squares cost. Least squares = MLE under Gaussian noise.

</details>

<details><summary>17. What are the LINE assumptions and how do you check them?</summary>

Linearity, Independence, Normality of errors, Equal variance. Check with residual-vs-fitted plots (no pattern, no funnel), residuals over time (no runs), and a histogram or Q-Q plot of residuals.

</details>

<details><summary>18. Does a strong regression relationship prove causation?</summary>

No. Regression measures association. A third factor (e.g. season, ability) can drive both variables. Causation needs controlled experiments or careful causal methods.

</details>

---

## 19. 📝 Practice Problems

<details><summary>P1 🟢 (MCQ). In the fitted model ŷ = 3 − 2x, what happens to the prediction when x increases by 1? (a) increases by 2 (b) decreases by 2 (c) decreases by 3 (d) stays the same</summary>

**(b)**. The slope is −2, so each extra unit of x lowers ŷ by 2. The intercept 3 only fixes the starting height.

</details>

<details><summary>P2 🟢 (MCQ). Which metrics are in the same units as the target y? (a) MSE and SSE (b) RMSE and MAE (c) R² only (d) all of them</summary>

**(b)**. MSE and SSE are in squared units (e.g. lakh²); R² has no units; RMSE takes the square root of MSE and MAE averages absolute errors, so both are in the units of y.

</details>

<details><summary>P3 🟢 (numerical). Fit the least-squares line to x = [2, 4, 6, 8], y = [3, 7, 5, 9].</summary>

1. Means: $`\bar{x} = 20/4 = 5`$, $`\bar{y} = 24/4 = 6`$.
2. Deviations: $`x - \bar{x}`$ = [−3, −1, 1, 3]; $`y - \bar{y}`$ = [−3, 1, −1, 3].
3. Products: 9, −1, −1, 9; sum = 16. Squares of x-deviations: 9, 1, 1, 9; sum = 20.
4. $`b_1 = 16/20 = 0.8`$; $`b_0 = 6 - 0.8 \times 5 = 2`$.

**Answer:** ŷ = 2 + 0.8x. Check: `np.polyfit([2,4,6,8],[3,7,5,9],1)` gives [0.8, 2.0].

</details>

<details><summary>P4 🟢 (numerical). Actual y = [3, 5, 7, 9], predicted ŷ = [4, 5, 6, 10]. Compute SSE, MSE, RMSE, MAE and R².</summary>

1. Residuals y − ŷ = [−1, 0, 1, −1].
2. SSE = 1 + 0 + 1 + 1 = 3; MSE = 3/4 = 0.75; RMSE = √0.75 ≈ 0.866.
3. MAE = (1 + 0 + 1 + 1)/4 = 0.75.
4. $`\bar{y} = 6`$; SS_tot = 9 + 1 + 1 + 9 = 20; R² = 1 − 3/20 = 0.85.

</details>

<details><summary>P5 🟢 (short). Why is the plain sum of residuals useless as a measure of fit?</summary>

Positive and negative residuals cancel. For any least-squares line with an intercept the residuals sum to exactly 0, and many bad lines (any line through the point of means) also have residuals summing to 0. Squaring (or taking absolute values) stops the cancelling.

</details>

<details><summary>P6 🟡 (numerical). The correlation between x and y is r = 0.8, with s_x = 2, s_y = 5, x̄ = 10 and ȳ = 50. Find the regression line and R².</summary>

1. $`b_1 = r\,s_y/s_x = 0.8 \times 5/2 = 2`$.
2. $`b_0 = \bar{y} - b_1\bar{x} = 50 - 2 \times 10 = 30`$.
3. Line: ŷ = 30 + 2x. For simple regression R² = r² = 0.64.

</details>

<details><summary>P7 🟡 (numerical). Solve the normal equation by hand for x = [0, 1, 2], y = [1, 3, 7]. Then give the SSE.</summary>

1. X has rows (1, 0), (1, 1), (1, 2). $`X^{\top}X`$ has entries n = 3, Σx = 3, Σx² = 5; $`X^{\top}y`$ = (Σy, Σxy) = (11, 0 + 3 + 14) = (11, 17).
2. Determinant = 3 × 5 − 3 × 3 = 6. Inverse = (1/6) × [[5, −3], [−3, 3]].
3. θ₀ = (5 × 11 − 3 × 17)/6 = (55 − 51)/6 = 4/6 ≈ 0.667; θ₁ = (−3 × 11 + 3 × 17)/6 = (−33 + 51)/6 = 3.
4. Line ŷ = 0.667 + 3x: predictions 0.667, 3.667, 6.667; residuals 0.333, −0.667, 0.333 (sum 0 ✓). SSE = 0.111 + 0.444 + 0.111 = 0.667.

</details>

<details><summary>P8 🟢 (MCQ). A model has test R² = −0.3. This means: (a) a coding error, R² cannot be negative (b) the model is worse than predicting the mean of y (c) y and x are negatively correlated (d) 30 % of predictions are wrong</summary>

**(b)**. On test data, SS_res can exceed SS_tot, giving R² < 0. It is not about the sign of the correlation.

</details>

<details><summary>P9 🟡 (numerical). One gradient-descent step: data x = [1, 2], y = [2, 4], cost MSE, start θ = (0, 0), α = 0.1. Find the new θ and the new MSE.</summary>

1. Predictions 0, 0; errors ŷ − y = [−2, −4]; MSE = (4 + 16)/2 = 10.
2. ∂J/∂θ₀ = (2/2)(−2 − 4) = −6; ∂J/∂θ₁ = (2/2)(−2·1 − 4·2) = −10.
3. θ₀ = 0 − 0.1(−6) = 0.6; θ₁ = 0 − 0.1(−10) = 1.0.
4. New predictions 0.6 + 1 = 1.6 and 0.6 + 2 = 2.6; errors −0.4, −1.4; MSE = (0.16 + 1.96)/2 = 1.06. The cost fell from 10 to 1.06.

</details>

<details><summary>P10 🟡 (short). During training the cost goes 50, 80, 210, 900, … What is wrong and how do you fix it?</summary>

The cost is increasing: gradient descent is diverging because the learning rate is too large (above 2/λ_max). Reduce α (e.g. by a factor of 3 to 10) until the cost falls steadily. Also check that the features are scaled.

</details>

<details><summary>P11 🟡 (numerical). α = 0.1 works well for gradient descent on the MSE of 50 training points. What α gives exactly the same updates if the cost is SSE instead?</summary>

The SSE gradient is N = 50 times the MSE gradient, so α must be divided by 50: α = 0.1/50 = **0.002**.

</details>

<details><summary>P12 🔴 (numerical). For x = [−1, 0, 1] and the MSE cost, find the largest learning rate for which gradient descent converges.</summary>

1. X has rows (1, −1), (1, 0), (1, 1), so $`X^{\top}X`$ has entries n = 3, Σx = 0, Σx² = 2, i.e. diag(3, 2).
2. Hessian H = (2/3) × diag(3, 2) = diag(2, 4/3). Eigenvalues: 2 and 1.333.
3. Limit: α < 2/λ_max = 2/2 = **1**.

(Centred x makes $`X^{\top}X`$ diagonal: the two weights no longer interact, the bowl is nearly round, and gradient descent is fast. That is a second reason to centre or standardise features.)

</details>

<details><summary>P13 🟡 (numerical). A model trained on a standardised feature is ŷ = 50 + 8z, where z = (x − 100)/20. Write it in terms of x.</summary>

β₁ = 8/20 = 0.4; β₀ = 50 − 8 × 100/20 = 50 − 40 = 10. So ŷ = 10 + 0.4x. Check at x = 120: z = 1 gives 58; 10 + 0.4 × 120 = 58. ✓

</details>

<details><summary>P14 🟢 (MCQ). Which method updates the parameters after looking at a single training example? (a) batch gradient descent (b) stochastic gradient descent (c) the normal equation (d) mini-batch with B = N</summary>

**(b)**. Batch (and mini-batch with B = N) uses all examples per update; the normal equation does not iterate at all.

</details>

<details><summary>P15 🟡 (short). A data set has the column "area_sqft" and the column "area_sqm" (= area_sqft × 0.0929). What happens to the normal equation, and to LinearRegression?</summary>

The two columns are exactly proportional, so $`X^{\top}X`$ is singular and $`(X^{\top}X)^{-1}`$ does not exist; `np.linalg.inv` fails or returns garbage. `LinearRegression` (and `lstsq`) still return the minimum-norm solution, which splits the effect between the two columns, so neither coefficient can be interpreted on its own. Drop one of the columns.

</details>

<details><summary>P16 🟡 (numerical). How many columns does PolynomialFeatures(degree=2) produce for 3 input features (with the default bias column)?</summary>

1 (bias) + 3 (the features) + 6 (squares and pairwise products: 3 squares + 3 pairs) = **10**. In general 1 + d + d(d + 1)/2 = 1 + 3 + 6. Check: `PolynomialFeatures(2).fit_transform(np.ones((1, 3))).shape` gives (1, 10).

</details>

<details><summary>P17 🟡 (short). A degree-9 polynomial fitted to 10 points has training RMSE 0. Is this a good model?</summary>

No. Ten weights can pass exactly through ten points, so a training error of 0 is guaranteed and says nothing about new data. The curve swings wildly between the points and its test error is high (0.686 in §14, worse than the straight line's 0.567). It has memorised the noise: overfitting.

</details>

<details><summary>P18 🔴 (derivation). Under the Gaussian noise model, show that the MLE of σ² is the MSE of the least-squares fit.</summary>

1. $`\ell(\theta, \sigma) = -m\log\sqrt{2\pi} - m\log\sigma - \frac{1}{2\sigma^2}S`$, where S = SSE at θ.
2. For fixed σ, ℓ is maximised by the least-squares θ (§15); call its SSE S*.
3. $`\partial\ell/\partial\sigma = -m/\sigma + S^*/\sigma^3 = 0`$ gives $`\sigma^2 = S^*/m`$ = MSE.

For the hours/marks data, $`\hat{\sigma}^2 = 2.4/5 = 0.48`$ and $`\hat{\sigma} = 0.6928`$.

</details>

<details><summary>P19 🟡 (numerical). With σ = 1, the residuals of a line on three points are [1, −1, 0]. Compute the log-likelihood.</summary>

ℓ = 3 × log(1/√(2π)) − (1² + (−1)² + 0²)/2 = 3 × (−0.9189) − 1 = −2.7568 − 1 = **−3.7568**. Check: `stats.norm.logpdf([1, -1, 0]).sum()` gives −3.7568.

</details>

<details><summary>P20 🟢 (coding). Write a function r2(y, y_hat) from scratch and test it on y = [3, 5, 7, 9], ŷ = [4, 5, 6, 10].</summary>

```python
import numpy as np

def r2(y, y_hat):
    y, y_hat = np.asarray(y, float), np.asarray(y_hat, float)
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1 - ss_res / ss_tot

print(r2([3, 5, 7, 9], [4, 5, 6, 10]))   # 0.85
```

The result matches P4 and `sklearn.metrics.r2_score`.

</details>

<details><summary>P21 🟡 (coding). Implement gradient descent for simple linear regression that stops when the MSE changes by less than 10⁻⁸. Run it on x = [1, 2, 3, 4, 5], y = [2, 4, 5, 4, 5] with α = 0.05. How many iterations does it take?</summary>

```python
import numpy as np

def gd_until_converged(x, y, alpha, tol=1e-8, max_iter=100_000):
    X = np.c_[np.ones(len(x)), x]
    theta = np.zeros(2)
    old_cost = np.mean((X @ theta - y) ** 2)
    for it in range(1, max_iter + 1):
        theta = theta - alpha * (2 / len(y)) * X.T @ (X @ theta - y)
        cost = np.mean((X @ theta - y) ** 2)
        if abs(old_cost - cost) < tol:
            return theta, cost, it
        old_cost = cost
    return theta, cost, max_iter

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 5, 4, 5], dtype=float)
theta, cost, iters = gd_until_converged(x, y, alpha=0.05)
print(theta.round(4), round(cost, 6), iters)   # [2.1987 0.6003] 0.48 429
```

It stops after **429** iterations at θ ≈ (2.1987, 0.6003), close to the exact (2.2, 0.6). A tighter tolerance gets closer but takes more iterations.

</details>

<details><summary>P22 🟡 (short). In the house model of §8, the coefficient of sqft is 0.01176 (price in lakh). Interpret it in rupees, and say what "holding bedrooms fixed" means.</summary>

0.01176 lakh = 0.01176 × 1,00,000 ≈ ₹1,176 per extra square foot. "Holding bedrooms fixed" means comparing two houses with the same number of bedrooms that differ only in area: the bigger one is predicted to cost about ₹1,176 more per extra square foot.

</details>

<details><summary>P23 🔴 (coding). Fit LinearRegression on two identical copies of a feature. What coefficients come out, and why?</summary>

```python
import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
a = rng.normal(size=20)
y = 3 * a + 1 + rng.normal(0, 0.1, 20)
print(LinearRegression().fit(np.c_[a, a], y).coef_.round(4))         # [1.5001 1.5001]
print(LinearRegression().fit(a.reshape(-1, 1), y).coef_.round(4))    # [3.0001]
```

With duplicated columns, any split $`w_1 + w_2 = 3.0001`$ fits equally well, because $`X^{\top}X`$ is singular. The solver returns the **minimum-norm** split, half each. Predictions are unaffected, but the coefficients cannot be read as separate effects.

</details>

<details><summary>P24 🟡 (short). A trend model was trained on houses of 600 to 3,000 sq ft. Should it be used to price a 12,000 sq ft mansion?</summary>

No. That is extrapolation far outside the training range. Nothing in the data says the straight-line relationship continues; luxury homes are priced differently. Report the prediction as unreliable, or collect data on large homes.

</details>

---

## 20. 🧾 Cheat Sheet

### Commands

| Task | Code |
|---|---|
| Fit a line (NumPy) | `slope, intercept = np.polyfit(x, y, 1)` |
| Correlation | `np.corrcoef(x, y)[0, 1]` |
| Design matrix | `X = np.c_[np.ones(n), features]` |
| Normal equation | `np.linalg.solve(X.T @ X, X.T @ y)` |
| Least squares (stable) | `np.linalg.lstsq(X, y, rcond=None)[0]` |
| Shuffle + split | `idx = rng.permutation(n); tr, te = idx[:int(0.8*n)], idx[int(0.8*n):]` |
| Split (sklearn) | `train_test_split(X, y, test_size=0.2, random_state=42)` |
| Fit / predict | `m = LinearRegression().fit(X_tr, y_tr); m.predict(X_te)` |
| Weights | `m.intercept_`, `m.coef_` |
| R² | `m.score(X, y)` or `r2_score(y, y_pred)` |
| MSE / RMSE / MAE | `mean_squared_error`, `root_mean_squared_error`, `mean_absolute_error` (all `(y_true, y_pred)`) |
| Standardise | `mu, sd = X_tr.mean(0), X_tr.std(0); Z = (X - mu) / sd` |
| Batch GD step (MSE) | `theta -= alpha * (2/N) * X.T @ (X @ theta - y)` |
| Batch GD step (SSE) | `theta -= alpha * 2 * X.T @ (X @ theta - y)` |
| Polynomial features | `make_pipeline(PolynomialFeatures(3), LinearRegression())` |
| Gaussian log-likelihood | `stats.norm.logpdf(resid, 0, sigma).sum()` |
| Learning curve | `plt.plot(history); plt.yscale("log")` |
| Residual plot | `plt.scatter(y_hat, y - y_hat); plt.axhline(0)` |

### Formulas

| Quantity | Formula |
|---|---|
| Simple regression | $`b_1 = \frac{\sum(x_i-\bar{x})(y_i-\bar{y})}{\sum(x_i-\bar{x})^2} = r\frac{s_y}{s_x}`$, $`b_0 = \bar{y} - b_1\bar{x}`$ |
| Residual | $`e_i = y_i - \hat{y}_i`$, and $`\sum e_i = 0`$ (with intercept) |
| SSE, MSE, RMSE | $`\sum e_i^2`$, $`\frac{1}{N}\sum e_i^2`$, $`\sqrt{\text{MSE}}`$ |
| MAE | $`\frac{1}{N}\sum\lvert e_i\rvert`$ |
| R² | $`1 - \frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}`$ ($`= r^2`$ for simple regression on training data) |
| Matrix cost | $`J(\Theta) = \lVert X\Theta - Y\rVert^2`$ |
| Normal equation | $`X^{\top}X\Theta = X^{\top}Y`$, $`\Theta = (X^{\top}X)^{-1}X^{\top}Y`$ |
| MSE gradient | $`\nabla J = \frac{2}{N}X^{\top}(X\theta - y)`$ |
| GD update | $`\theta := \theta - \alpha\nabla J(\theta)`$ |
| Stability | $`\alpha < 2/\lambda_{\max}(H)`$, $`H = \frac{2}{N}X^{\top}X`$ (MSE) |
| Unscale weights | $`\beta_j = w_j/\sigma_j`$, $`\beta_0 = w_0 - \sum_j w_j\mu_j/\sigma_j`$ |
| SGD update | $`\theta_j := \theta_j - \alpha\cdot 2(\hat{y}_i - y_i)x_{ij}`$ |
| Polynomial | $`y = \sum_{j=0}^{M} w_j x^j`$, $`E_{\text{RMS}} = \sqrt{2E(\mathbf{w}^{\star})/N}`$ |
| Gaussian log-likelihood | $`\ell(\theta) = m\log\frac{1}{\sqrt{2\pi}\sigma} - \frac{1}{2\sigma^2}\sum(y^{(i)} - \theta^{\top}x^{(i)})^2`$ |
| MLE of σ² | $`\hat{\sigma}^2 = \text{SSE}/m`$ |

---

## 21. 📚 Go Deeper

- [scikit-learn: Linear Models (user guide)](https://scikit-learn.org/stable/modules/linear_model.html): ordinary least squares, Ridge, Lasso, Elastic Net, with formulas.
- [scikit-learn: `LinearRegression` reference](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [scikit-learn: Metrics and scoring (regression metrics section)](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [scikit-learn: `PolynomialFeatures`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html) and [Stochastic Gradient Descent](https://scikit-learn.org/stable/modules/sgd.html)
- [Stanford CS229 lecture notes (Andrew Ng)](https://cs229.stanford.edu/main_notes.pdf), chapter 1: LMS, the normal equations, and the probabilistic interpretation, in the same notation as §15.
- James, Witten, Hastie & Tibshirani, [*An Introduction to Statistical Learning*](https://www.statlearning.com/) (free PDF), chapter 3: linear regression for beginners.
- Bishop, [*Pattern Recognition and Machine Learning*](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/) (free PDF), section 1.1: the polynomial curve-fitting example of §14.
- [Yale Stat 101: Linear Regression](http://www.stat.yale.edu/Courses/1997-98/101/linreg.htm): a short classic page on the simple regression model.
- [NIST Engineering Statistics Handbook: Linear least squares regression](https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd44.htm)
- [Interactive gradient-descent demo (Łukasz Kujawa)](https://lukaszkujawa.github.io/gradient-descent.html): watch the line move as θ is updated.
- StatQuest videos: [The Main Ideas of Fitting a Line to Data](https://www.youtube.com/watch?v=PaFPbb66DxQ), [Linear Regression, Clearly Explained!!!](https://www.youtube.com/watch?v=nk2CQITm_eo), [Gradient Descent, Step-by-Step](https://www.youtube.com/watch?v=sDv4f4s2SB8).
- 3Blue1Brown: [Gradient descent, how neural networks learn](https://www.youtube.com/watch?v=IHZwWFHWa-w): the same idea at the scale of neural networks.

---

## Appendix: Errors in the Class Material

- **"One variable is considered to be an explanatory variable, and the others are considered to be dependent variables."** Reversed for multiple regression: a regression has **one** dependent (response) variable and one or more explanatory variables (§2).
- **"X may not be invertible."** X is an n × (d + 1) matrix, usually with many more rows than columns, so it is not square and **never** has an inverse. The relevant question is whether $`X^{\top}X`$ is invertible; the overdetermined system XΘ = Y is solved in the least-squares sense (§§6–7).
- **Expanded cost "J(Θ) = ΘᵗXᵗXΘ − 2(XΘ)ᵗY − YᵗY".** The last sign is wrong: $`J(\Theta) = \Theta^{\top}X^{\top}X\Theta - 2(X\Theta)^{\top}Y + Y^{\top}Y`$. (The gradient, and so the normal equation, is unaffected because $`Y^{\top}Y`$ does not depend on Θ.)
- **Update rule written "Θ: Θ − α∇ΘJ(Θ)".** The assignment symbol is missing: $`\Theta := \Theta - \alpha\nabla_{\Theta}J(\Theta)`$.
- **Handwritten gradient-descent derivation: "Error = (Y − Ŷ)²/N", "Ŷ = θ·X" and "∂J/∂θ = −(2/N)[Y − θ·X]·X".** The sum over the data points is missing, and the matrix order is reversed. In matrix form: $`J = \frac{1}{N}\lVert Y - X\theta\rVert^2`$, $`\hat{Y} = X\theta`$, and $`\nabla J = -\frac{2}{N}X^{\top}(Y - X\theta)`$ (with the half-MSE cost: $`-\frac{1}{N}X^{\top}(Y - X\theta)`$). The transpose is what multiplies each error by its own input and sums.
- **R² written as "1 − SS_Regression / SS_Total".** The numerator is the **residual** sum of squares $`\text{SS}_{\text{res}} = \sum(y_i - \hat{y}_i)^2`$, as the right-hand side of the same formula shows. "Regression sum of squares" normally means the *explained* part $`\sum(\hat{y}_i - \bar{y})^2`$, which would give $`R^2 = \text{SS}_{\text{reg}}/\text{SS}_{\text{tot}}`$ instead.
- **"R Square / Square of the Correlation Coefficient."** R² equals the squared correlation between x and y only for simple linear regression with an intercept, on the data used for fitting. In general R² is defined as $`1 - \text{SS}_{\text{res}}/\text{SS}_{\text{tot}}`$ (§5).
- **Slope formula annotated "numerator: covariance of x and y; denominator: variance of x".** The numerator and denominator are sums, equal to $`(n-1)`$ times the sample covariance and variance. The ratio is still cov/var because the $`(n-1)`$'s cancel (§4).
- **House-price question "a residence has x = 500 square feet, predict its price".** The example data cover roughly 650 to 2,900 sq ft, so 500 sq ft is an extrapolation (§4), and the arrow on that plot points at about 900 sq ft rather than 500.
- **Experiment code for polynomial regression** fits `model_poly.fit(X_poly, y)` on the **whole** data set, with no train/test split, so its quality cannot be measured and overfitting (§14) goes unnoticed. Split first, then fit `PolynomialFeatures` + `LinearRegression` on the training part only.
- **Typos:** "weights www, bias bbb" (should read "weights w, bias b"); "the principal of maximum likelihood" → principle; "maximum likely hood estimate" → maximum-likelihood estimate; "Skit-Learn" → scikit-learn; "TOFEL" → TOEFL.

---

⬅️ **Previous:** [05 · Descriptive Statistics](05-Descriptive-Statistics.md) · ➡️ **Next:** [07 · Overfitting, Polynomial Regression and Regularization](07-Overfitting-Polynomial-Regression-and-Regularization.md)
