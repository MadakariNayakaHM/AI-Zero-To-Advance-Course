# 07 · Overfitting, Polynomial Regression and Regularization

> **Course:** Data Analytics Laboratory · Dept. of DS & AI · IIIT Dharwad
>
> **Topic:** fitting curves with polynomial regression, recognising underfitting and overfitting, and controlling model complexity with validation, cross-validation and regularization (Ridge, Lasso, Elastic Net).
>
> **Figures/Code:** figures from [`code/figures_07.py`](code/figures_07.py); every number in this note comes from [`code/07_overfitting_regularization_deep_dive.ipynb`](code/07_overfitting_regularization_deep_dive.ipynb), Parts A–N (NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0).
>
> **Difficulty tags:** 🟢 core · 🟡 needs practice / exam-standard · 🔴 advanced / beyond the syllabus

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Refresher: Regression, Residuals and SSE](#2-refresher-regression-residuals-and-sse-)
3. [Polynomial Regression](#3-polynomial-regression-)
4. [The Running Example](#4-the-running-example-)
5. [Underfitting and Overfitting](#5-underfitting-and-overfitting-)
6. [Training Error vs Test Error](#6-training-error-vs-test-error-)
7. [The Generalization Curve](#7-the-generalization-curve-)
8. [The Bias–Variance Trade-off](#8-the-biasvariance-trade-off-)
9. [Why Coefficients Blow Up at High Degree](#9-why-coefficients-blow-up-at-high-degree-)
10. [Regularization: Penalising Complexity](#10-regularization-penalising-complexity-)
11. [Measuring the Size of the Weights: L2 and L1 Norms](#11-measuring-the-size-of-the-weights-l2-and-l1-norms-)
12. [L2 Regularization: Ridge Regression](#12-l2-regularization-ridge-regression-)
13. [L1 Regularization: Lasso](#13-l1-regularization-lasso-)
14. [Why Lasso Gives Exact Zeros and Ridge Does Not](#14-why-lasso-gives-exact-zeros-and-ridge-does-not-)
15. [Elastic Net: L1 and L2 Together](#15-elastic-net-l1-and-l2-together-)
16. [The Effect of Lambda (alpha)](#16-the-effect-of-lambda-alpha-)
17. [Scale Before You Regularize](#17-scale-before-you-regularize-)
18. [Choosing the Degree and Alpha: Validation and Cross-Validation](#18-choosing-the-degree-and-alpha-validation-and-cross-validation-)
19. [A Complete Workflow in scikit-learn](#19-a-complete-workflow-in-scikit-learn-)
20. [Where These Ideas Are Used](#20-where-these-ideas-are-used-)
21. [Common Confusions](#21-️-common-confusions)
22. [Exam / Viva Questions](#22--exam--viva-questions)
23. [Practice Problems](#23--practice-problems)
24. [Cheat Sheet](#24--cheat-sheet)
25. [Go Deeper](#25--go-deeper)
26. [Appendix: Errors in the Class Material](#appendix-errors-in-the-class-material)

---

## 1. Big Picture

A model is useful only if it works on data it has **never seen**. Fitting the data you already have is easy; predicting new data is the real job.

Think of a student preparing for an exam with a set of 20 practice questions:

- **Student A** learns one rule of thumb and applies it everywhere. Practice score: poor. Exam score: poor. This is **underfitting**: the model is too simple to capture the pattern.
- **Student B** memorises the 20 answers word for word, including the typos in the answer key. Practice score: 100 %. Exam score: poor, because the exam questions are different. This is **overfitting**: the model has learned the noise along with the pattern.
- **Student C** understands the method. Practice score: good, not perfect. Exam score: good. This is a model that **generalizes**.

This note is about building Student C. The tools:

```mermaid
flowchart LR
    A["Data looks curved"] --> B["Polynomial regression<br/>add x², x³, …"]
    B --> C{"How many powers?<br/>(degree)"}
    C -- "too few" --> D["Underfit<br/>high bias"]
    C -- "too many" --> E["Overfit<br/>high variance"]
    E --> F["Regularization<br/>Ridge (L2), Lasso (L1),<br/>Elastic Net"]
    C --> G["Pick degree and alpha<br/>with validation /<br/>cross-validation"]
    F --> G
    G --> H["Final model,<br/>checked once on the test set"]
```

> 💡 **The single most important idea:** training error always falls as a model becomes more flexible, so it can never tell you when to stop. Only error on data the model did not train on can.

Prerequisites: [Note 03](03-Feature-Engineering.md) (train/test split, scaling, pipelines) and [Note 06](06-Linear-Regression-and-Gradient-Descent.md) (linear regression, least squares, gradient descent). The short refresher in §2 covers what this note needs.

---

## 2. Refresher: Regression, Residuals and SSE 🟢

**Regression** means predicting a number (a price, a temperature, a voltage) from one or more inputs.

- The input is called the **feature** and written $`x`$.
- The quantity to predict is the **target** and written $`y`$.
- The model's guess is the **prediction** and written $`\hat{y}`$ ("y-hat").
- The gap between truth and guess for one point is the **residual** (or error): $`e_i = y_i - \hat{y}_i`$, where $`i`$ numbers the data points $`1, 2, \dots, n`$ and $`n`$ is how many points there are.

A **linear regression** model with one feature draws a straight line:

```math
\hat{y} = w_0 + w_1 x
```

Here $`w_0`$ is the **intercept** (the value of $`\hat{y}`$ when $`x = 0`$) and $`w_1`$ is the **slope**. Both are **weights** (also called **coefficients** or **parameters**): numbers the model learns from the data.

### 2.1 SSE, MSE and RMSE

**Analogy.** Each residual is how far one dart landed from the bull's-eye. To score a whole round you add up the misses. Squaring them first does two things: a miss to the left (negative) cannot cancel a miss to the right (positive), and big misses count much more than small ones.

**Sum of Squared Errors (SSE)**, also called the residual sum of squares (RSS):

```math
\text{SSE} = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
```

- $`\sum_{i=1}^{n}`$ means "add up the following for $`i = 1, 2, \dots, n`$".
- $`y_i`$ is the true value of point $`i`$ and $`\hat{y}_i`$ is the model's prediction for it.

**Mean Squared Error (MSE)** is SSE divided by the number of points, so data sets of different sizes can be compared. **Root Mean Squared Error (RMSE)** is its square root, which brings the error back to the units of $`y`$:

```math
\text{MSE} = \frac{\text{SSE}}{n}, \qquad \text{RMSE} = \sqrt{\text{MSE}}
```

RMSE is the same quantity that some textbooks call $`E_{\text{RMS}}`$ (root-mean-square error) and plot against model complexity.

**Worked example 2.1.** True values $`y = (3, 5, 4, 7)`$, predictions $`\hat{y} = (2.5, 5.5, 5, 6)`$.

| $`i`$ | $`y_i`$ | $`\hat{y}_i`$ | residual $`y_i - \hat{y}_i`$ | squared |
|:-:|:-:|:-:|:-:|:-:|
| 1 | 3 | 2.5 | 0.5 | 0.25 |
| 2 | 5 | 5.5 | −0.5 | 0.25 |
| 3 | 4 | 5 | −1 | 1 |
| 4 | 7 | 6 | 1 | 1 |

- SSE = 0.25 + 0.25 + 1 + 1 = **2.5**
- MSE = 2.5 / 4 = **0.625**
- RMSE = √0.625 = **0.7906**

Sanity check: the raw residuals add to 0.5 − 0.5 − 1 + 1 = 0, which would wrongly suggest a perfect model. Squaring prevents that.

```python
import numpy as np
from sklearn.metrics import mean_squared_error

def sse(y_true, y_pred):
    return np.sum((np.asarray(y_true) - np.asarray(y_pred)) ** 2)

y_true = np.array([3, 5, 4, 7.0])
y_pred = np.array([2.5, 5.5, 5, 6])
print(sse(y_true, y_pred))                                   # 2.5
print(mean_squared_error(y_true, y_pred))                    # 0.625
print(round(np.sqrt(mean_squared_error(y_true, y_pred)), 4)) # 0.7906
```

scikit-learn has no `sse` function; `mean_squared_error(...) * n` or the one-line function above gives it.

**Ordinary least squares (OLS).** `LinearRegression` in scikit-learn picks the weights that make SSE as small as possible. That is why "fit a linear regression with SSE as the error" needs no extra setting: minimising SSE is what it already does.

**Where it is used.** SSE is the loss inside almost every regression method; MSE and RMSE are the numbers reported in papers and dashboards because they do not grow with the size of the data set.

---

## 3. Polynomial Regression 🟢

### 3.1 The idea

**Analogy.** A straight ruler cannot trace a hill. A flexible drafting curve can. Polynomial regression swaps the ruler for a curve, and the **degree** says how flexible that curve is allowed to be.

When the points follow a curve, a straight line **underfits**: it misses systematically. Polynomial regression (also called non-linear regression in many courses, because the fitted curve is not a straight line) adds powers of $`x`$ as extra inputs:

```math
\hat{y} = w_0 + w_1 x + w_2 x^2 + w_3 x^3 + \dots + w_d x^d
```

- $`d`$ is the **degree**: the highest power used.
- $`w_0, w_1, \dots, w_d`$ are the $`d + 1`$ weights to learn.
- Degree 1 is the ordinary straight line. Degree 2 is a parabola (one bend). Degree 3 can bend twice. A degree-$`d`$ curve can bend up to $`d - 1`$ times.

### 3.2 It is still linear regression

This is the key trick. Make new columns $`x_1 = x`$, $`x_2 = x^2`$, $`x_3 = x^3`$. Then

```math
\hat{y} = w_0 + w_1 x_1 + w_2 x_2 + w_3 x_3
```

which is an ordinary **multiple linear regression** on three features. The model is non-linear in $`x`$ but **linear in the weights** (each weight just multiplies a column and the results are added). So the same least-squares machinery from Note 06 fits it, and `LinearRegression` does all the work.

**Worked example 3.1: fitting a quadratic through three points by hand.** Find $`\hat{y} = w_0 + w_1 x + w_2 x^2`$ through $`(0, 1)`$, $`(1, 0)`$, $`(2, 3)`$.

1. Put $`x = 0`$: $`w_0 = 1`$.
2. Put $`x = 1`$: $`1 + w_1 + w_2 = 0`$, so $`w_1 + w_2 = -1`$.
3. Put $`x = 2`$: $`1 + 2w_1 + 4w_2 = 3`$, so $`2w_1 + 4w_2 = 2`$, i.e. $`w_1 + 2w_2 = 1`$.
4. Subtract step 2 from step 3: $`w_2 = 1 - (-1) = 2`$. Then $`w_1 = -1 - 2 = -3`$.

Result: $`\hat{y} = 1 - 3x + 2x^2`$. Check at $`x = 2`$: $`1 - 6 + 8 = 3`$ ✓. Three unknown weights and three equations: a quadratic always passes exactly through three points (with different $`x`$ values). Keep this in mind for §6.

### 3.3 Building the power columns: PolynomialFeatures

scikit-learn's `PolynomialFeatures(degree=d)` turns each input row into its powers.

```python
from sklearn.preprocessing import PolynomialFeatures

print(PolynomialFeatures(degree=3).fit_transform([[2]]))
# [[1. 2. 4. 8.]]            -> 2^0, 2^1, 2^2, 2^3
print(PolynomialFeatures(degree=2).fit_transform([[1], [2], [3]]))
# [[1. 1. 1.]
#  [1. 2. 4.]
#  [1. 3. 9.]]
print(PolynomialFeatures(degree=3, include_bias=False).fit_transform([[2]]))
# [[2. 4. 8.]]               -> no column of 1s
```

- The first column of 1s is the **bias** column. It lets the weight $`w_0`$ act as the intercept. `LinearRegression` already fits its own intercept, so pipelines usually pass `include_bias=False` to avoid a duplicate.
- With **two or more** features it also builds the **interaction** terms. For features $`a, b`$ and degree 2 the columns are $`1, a, b, a^2, ab, b^2`$ (six columns). In general, $`p`$ features at degree $`d`$ give $`\binom{p + d}{d}`$ columns including the bias; for 2 features at degree 3 that is $`\binom{5}{3} = 10`$.

```python
pf = PolynomialFeatures(degree=2).fit([[0, 0]])
print(pf.get_feature_names_out(["a", "b"]))   # ['1' 'a' 'b' 'a^2' 'a b' 'b^2']
print(PolynomialFeatures(3).fit([[0, 0]]).n_output_features_)   # 10
```

### 3.4 Worked example 3.2: a line underfits a parabola

Data: $`x = (0, 1, 2, 3)`$ and $`y = (x - 1)^2 = (1, 0, 1, 4)`$.

**Straight line by least squares** (formulas from Note 06: slope $`= S_{xy} / S_{xx}`$, intercept $`= \bar{y} - \text{slope}\cdot\bar{x}`$, where $`\bar{x}`$ and $`\bar{y}`$ are the means, $`S_{xy} = \sum (x_i - \bar{x})(y_i - \bar{y})`$ and $`S_{xx} = \sum (x_i - \bar{x})^2`$):

1. $`\bar{x} = (0+1+2+3)/4 = 1.5`$, $`\bar{y} = (1+0+1+4)/4 = 1.5`$.
2. Deviations $`x_i - \bar{x}`$: −1.5, −0.5, 0.5, 1.5. Deviations $`y_i - \bar{y}`$: −0.5, −1.5, −0.5, 2.5.
3. $`S_{xy} = (-1.5)(-0.5) + (-0.5)(-1.5) + (0.5)(-0.5) + (1.5)(2.5) = 0.75 + 0.75 - 0.25 + 3.75 = 5`$.
4. $`S_{xx} = 2.25 + 0.25 + 0.25 + 2.25 = 5`$.
5. Slope $`= 5/5 = 1`$; intercept $`= 1.5 - 1 \times 1.5 = 0`$. The line is $`\hat{y} = x`$.
6. Predictions 0, 1, 2, 3; residuals 1, −1, −1, 1; **SSE = 1 + 1 + 1 + 1 = 4**.

**Quadratic:** $`\hat{y} = 1 - 2x + x^2`$ reproduces every point, so **SSE = 0**.

The line's residuals follow a pattern (+, −, −, +): positive at the ends, negative in the middle. A **pattern in the residuals** is the classic sign of underfitting: the model is missing a shape that is really there.

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

x4 = np.array([0, 1, 2, 3.0]); y4 = (x4 - 1) ** 2
for d in [1, 2]:
    m = make_pipeline(PolynomialFeatures(d), LinearRegression(fit_intercept=False)).fit(x4.reshape(-1, 1), y4)
    p = m.predict(x4.reshape(-1, 1))
    print(d, m[-1].coef_.round(4), p.round(4), round(np.sum((y4 - p) ** 2), 4))
# 1 [-0.  1.] [-0.  1.  2.  3.] 4.0
# 2 [ 1. -2.  1.] [1. 0. 1. 4.] 0.0
```

`reshape(-1, 1)` turns a flat array of $`n`$ numbers into a table with $`n`$ rows and 1 column; scikit-learn always expects a 2-D table of features. `m[-1]` is the last step of the pipeline (the regression), and `coef_` holds its weights.

### 3.5 Fitting in scikit-learn with a pipeline

A **pipeline** chains steps so that `fit` and `predict` run them in order (Note 03, §9). For polynomial regression:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression

def poly_model(degree, regressor):
    # standardise x -> powers of x -> standardise each power -> regression
    return make_pipeline(StandardScaler(),
                         PolynomialFeatures(degree=degree, include_bias=False),
                         StandardScaler(),
                         regressor)

model = poly_model(3, LinearRegression())
```

Why the two `StandardScaler` steps (scaling means subtract the mean and divide by the standard deviation, Note 03 §6):

1. The first one turns $`x`$ into a value near the range −2 … +2 before powers are taken. Raw $`x = 6.28`$ raised to the 15th power is about $`9.4 \times 10^{11}`$, which wrecks the arithmetic (§9).
2. The second puts every power column on the same scale. Plain least squares does not need it, but Ridge and Lasso do (§17). Using the same pipeline everywhere means all models see exactly the same features.

The weights reported by such a pipeline belong to the **standardised** powers, not to the raw $`x, x^2, \dots`$. Predictions are unaffected.

**Where it is used.** Dose–response curves in medicine, the curved relation between engine speed and fuel use, growth curves, calibration curves of sensors: whenever a quantity rises and then falls (or bends) with another, a low-degree polynomial is the first model to try.

---

## 4. The Running Example 🟢

All the experiments in this note use one small, fully known data set, so that the "truth" is available for comparison.

- **Inputs:** 19 angles 0°, 20°, 40°, …, 360°, converted to radians. Angles are converted with $`\text{radians} = \text{degrees} \times \pi / 180`$; so 60° = π/3 ≈ 1.0472 and 360° = 2π ≈ 6.2832. NumPy does it with `np.radians`.
- **True curve:** $`f(x) = \sin(x) + 0.3x`$: a wave on a gentle upward slope.
- **Noise:** each target gets an independent random error drawn from a **normal distribution** with mean 0 and standard deviation $`\sigma = 0.3`$. So $`y = f(x) + \varepsilon`$, where $`\varepsilon`$ (epsilon) is the noise. The noise variance $`\sigma^2 = 0.09`$ is the **noise floor**: no model can beat an average squared error of 0.09 on new data, because the noise is unpredictable by definition.
- **Test set:** 500 fresh points at random angles between 0° and 360°, generated the same way. They play the role of "the future".

```python
import numpy as np

def f(x):
    return np.sin(x) + 0.3 * x                 # the true curve (unknown in real life)

rng = np.random.default_rng(21)                # fixed seed -> same numbers every run
angles = np.arange(0, 361, 20)                 # 0, 20, ..., 360 degrees (19 values)
x = np.radians(angles)                         # degrees -> radians
y = f(x) + rng.normal(0, 0.3, size=x.size)     # mean 0, standard deviation 0.3

x_test = np.radians(rng.uniform(0, 360, 500))  # 500 new angles
y_test = f(x_test) + rng.normal(0, 0.3, 500)

X, X_test = x.reshape(-1, 1), x_test.reshape(-1, 1)
print(len(x), len(x_test))                     # 19 500
print(x[:5].round(4))                          # [0.     0.3491 0.6981 1.0472 1.3963]
print(y[:5].round(4))                          # [0.1076 0.8999 0.3163 1.6862 1.3895]
```

- `np.arange(0, 361, 20)` stops **before** 361, so it includes 360.
- `rng.normal(mean, std, size)` draws normal random numbers: the first argument is the mean, the second the **standard deviation** (not the variance).
- `rng.uniform(low, high, size)` draws numbers spread evenly between `low` and `high`.

Fitting degrees 1, 3, 9 and 15 (code in §6):

![Polynomial fits of degree 1, 3, 9 and 15 to 19 noisy points](images/07_fits_by_degree.png)

- **Degree 1:** a nearly flat line that ignores the wave. Training SSE 5.78.
- **Degree 3:** follows the wave closely. Training SSE 2.64; test MSE 0.111, almost at the noise floor of 0.09.
- **Degree 9:** starts bending to reach individual points. Training SSE 1.12, but test MSE rises to 0.154.
- **Degree 15:** passes almost exactly through every point (training SSE 0.04) and swings wildly between them and at the ends. Test MSE 5.49, fifty times worse than degree 3.

---

## 5. Underfitting and Overfitting 🟢

### 5.1 Definitions

**Underfitting** happens when a model is unable to capture the underlying pattern of the data. It does badly on the training data **and** on new data.

**Overfitting** happens when a model captures the **noise** along with the underlying pattern. It does very well on the training data and badly on new data: "errors on training data are small, but errors on new points are likely to be large."

**Analogy.** A tailor who sells only one size (underfit) fits nobody well. A tailor who copies every wrinkle and the phone in your pocket into the pattern (overfit) makes a suit that fits only the day you were measured.

| | Underfitting | Good fit | Overfitting |
|---|---|---|---|
| Training error | high | low | very low (often near 0) |
| Test error | high | low | high |
| Gap test − train | small | small | **large** |
| Curve looks | too stiff, misses the shape | smooth, follows the shape | wiggly, chases single points |
| Bias / variance (§8) | high bias, low variance | balanced | low bias, high variance |
| Running example | degree 1 | degree 3 | degree 15 |

### 5.2 Causes

**Underfitting:**

- The model is too simple for the pattern, for example a straight line on curved data (a linear model on non-linear data).
- Too few or uninformative features.
- Too much regularization (§16: a huge $`\lambda`$ flattens any model).
- Training stopped far too early (§7).

Linear and logistic regression are the standard examples of simple models: on curved data they underfit. Add polynomial features and the same models can overfit; "simple" depends on the features, not on the algorithm's name.

**Overfitting:**

- The model is too flexible for the amount of data: many weights, few points. With $`n`$ points a polynomial of degree $`n - 1`$ can pass through all of them exactly (§6).
- Noisy data plus long training: an iterative learner trained for a very long time on a noisy data set slowly memorises the noise (§7).
- Very flexible model families: **decision trees** grown without a depth limit keep splitting until every leaf holds one point, so they are especially prone to overfitting.

### 5.3 Fixes

| Problem | Fixes |
|---|---|
| Underfitting | more flexible model (higher degree, more features), less regularization, train longer |
| Overfitting | more data; simpler model (lower degree, shallower tree); **regularization** (§10–16); **early stopping** (§7); choose complexity with **cross-validation** (§18) |

### 5.4 The same story with a decision tree

A **decision tree regressor** predicts by asking a series of yes/no questions about $`x`$ ("is $`x < 2.1`$?") and returning the average $`y`$ of the training points that end in the same **leaf**. Its complexity knob is `max_depth`, the number of questions in a row.

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

def f(x): return np.sin(x) + 0.3 * x
rng = np.random.default_rng(21)
x = np.radians(np.arange(0, 361, 20)); y = f(x) + rng.normal(0, 0.3, x.size)
x_test = np.radians(rng.uniform(0, 360, 500)); y_test = f(x_test) + rng.normal(0, 0.3, 500)
X, X_test = x.reshape(-1, 1), x_test.reshape(-1, 1)

for depth in [1, 2, 3, None]:                  # None = no limit
    t = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X, y)
    print(depth, t.get_n_leaves(), round(mean_squared_error(y, t.predict(X)), 4),
          round(mean_squared_error(y_test, t.predict(X_test)), 4))
# 1 2 0.2264 0.2902
# 2 4 0.1749 0.2335
# 3 7 0.062 0.1928
# None 19 0.0 0.2207
```

With no depth limit the tree builds 19 leaves, one per training point: training MSE exactly 0, test MSE worse than depth 3. Same pattern, different model.

**Where it is used.** Every model-building report includes a training score and a validation score side by side precisely to detect these two failure modes.

---

## 6. Training Error vs Test Error 🟢

### 6.1 Why training error is optimistic

The training error measures how well the model reproduces data it has **already seen**, the way a student is graded on the exact questions they practised. A more flexible model can always reproduce the training data at least as well as a simpler one, because the simpler model is a special case of it (a degree-15 polynomial with $`w_4 = \dots = w_{15} = 0`$ is a cubic). So:

> As the degree grows, **training error never goes up.** It says nothing about new data.

The **test error** is measured on points held back from training. It estimates the error on future data, the quantity that matters.

### 6.2 Worked example 6.1: zero training error, terrible predictions

Four points: $`(0, 0)`$, $`(1, 2)`$, $`(2, 1)`$, $`(3, 3)`$. They rise roughly along a line, with noise.

**Line by least squares.**

1. $`\bar{x} = 1.5`$, $`\bar{y} = (0 + 2 + 1 + 3)/4 = 1.5`$.
2. $`S_{xy} = (-1.5)(-1.5) + (-0.5)(0.5) + (0.5)(-0.5) + (1.5)(1.5) = 2.25 - 0.25 - 0.25 + 2.25 = 4`$; $`S_{xx} = 5`$.
3. Slope $`= 4/5 = 0.8`$; intercept $`= 1.5 - 0.8 \times 1.5 = 0.3`$. Line: $`\hat{y} = 0.3 + 0.8x`$.
4. Predictions 0.3, 1.1, 1.9, 2.7; residuals −0.3, 0.9, −0.9, 0.3; **SSE = 0.09 + 0.81 + 0.81 + 0.09 = 1.8**.

**Cubic through all four points** (four weights, four equations, exactly as in worked example 3.1): $`\hat{y} = x^3 - 4.5x^2 + 5.5x`$. Check: at $`x = 1`$: $`1 - 4.5 + 5.5 = 2`$ ✓; at $`x = 2`$: $`8 - 18 + 11 = 1`$ ✓; at $`x = 3`$: $`27 - 40.5 + 16.5 = 3`$ ✓. **SSE = 0.**

Now predict new inputs:

| new $`x`$ | line | cubic |
|:-:|:-:|:-:|
| 2.5 | 0.3 + 0.8(2.5) = **2.30** | 15.625 − 28.125 + 13.75 = **1.25** |
| 4 | 0.3 + 0.8(4) = **3.50** | 64 − 72 + 22 = **14.00** |

The data rise by about 0.8 per step, so a sensible value at $`x = 4`$ is about 3.5. The "perfect" cubic predicts 14, and it even predicts a dip at 2.5 that is just the noise in the point $`(2, 1)`$. Zero training error, useless predictions.

```python
import numpy as np
xd = np.array([0, 1, 2, 3.0]); yd = np.array([0, 2, 1, 3.0])
line, cubic = np.polyfit(xd, yd, 1), np.polyfit(xd, yd, 3)
print(line.round(4), cubic.round(4))   # [0.8 0.3] [ 1.  -4.5  5.5  0. ]
for x0 in [2.5, 4]:
    print(x0, round(np.polyval(line, x0), 2), round(np.polyval(cubic, x0), 2))
# 2.5 2.3 1.25
# 4 3.5 14.0
```

`np.polyfit(x, y, d)` fits a degree-$`d`$ polynomial by least squares and returns the weights from the **highest** power down; `np.polyval(weights, x0)` evaluates it.

**General rule.** With $`n`$ points (distinct $`x`$ values), a polynomial of degree $`n - 1`$ has $`n`$ weights and can pass exactly through all of them: training SSE = 0, whatever the noise. The running example has 19 points, so degree 18 would interpolate them; degree 15 (16 weights) already gets training SSE down to 0.04.

### 6.3 The train/test split

Real data do not come with a separate stream of fresh points, so one is made by holding some back (Note 03, §8):

```python
from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
```

- `test_size=0.25` keeps 25 % of the rows aside; `random_state` fixes the shuffle so the split is reproducible.
- **Fit on the training part only.** Report the error on the test part.
- The test part must stay untouched until the very end: no choosing the degree or $`\lambda`$ with it (§18).

### 6.4 The running example, degree 1 to 15

```python
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

def f(x): return np.sin(x) + 0.3 * x
rng = np.random.default_rng(21)
x = np.radians(np.arange(0, 361, 20)); y = f(x) + rng.normal(0, 0.3, x.size)
x_test = np.radians(rng.uniform(0, 360, 500)); y_test = f(x_test) + rng.normal(0, 0.3, 500)
X, X_test = x.reshape(-1, 1), x_test.reshape(-1, 1)

def sse(a, b): return np.sum((a - b) ** 2)
def poly_model(degree, regressor):
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree=degree, include_bias=False),
                         StandardScaler(), regressor)

rows = []
for d in range(1, 16):
    m = poly_model(d, LinearRegression()).fit(X, y)
    rows.append({"degree": d, "train SSE": sse(y, m.predict(X)),
                 "test MSE": mean_squared_error(y_test, m.predict(X_test)),
                 "max |coef|": np.abs(m[-1].coef_).max()})
table = pd.DataFrame(rows).set_index("degree")
print(table.round(4))
print("best test MSE at degree", table["test MSE"].idxmin())   # 3
```

| degree | weights | train SSE | train MSE | test MSE | largest \|weight\| |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 1 | 2 | 5.7769 | 0.3040 | 0.3055 | 0.13 |
| 2 | 3 | 5.6538 | 0.2976 | 0.3179 | 0.13 |
| **3** | 4 | 2.6371 | 0.1388 | **0.1109** | 1.01 |
| 4 | 5 | 2.5049 | 0.1318 | 0.1189 | 1.01 |
| 5 | 6 | 1.9366 | 0.1019 | 0.1178 | 3.00 |
| 6 | 7 | 1.5627 | 0.0822 | 0.1322 | 3.00 |
| 7 | 8 | 1.5336 | 0.0807 | 0.1331 | 2.58 |
| 8 | 9 | 1.3706 | 0.0721 | 0.1399 | 12.36 |
| 9 | 10 | 1.1201 | 0.0590 | 0.1543 | 36.66 |
| 10 | 11 | 0.7155 | 0.0377 | 0.1928 | 100.12 |
| 11 | 12 | 0.6882 | 0.0362 | 0.2060 | 100.12 |
| 12 | 13 | 0.5598 | 0.0295 | 0.2927 | 309.21 |
| 13 | 14 | 0.1892 | 0.0100 | 0.8435 | 2011.36 |
| 14 | 15 | 0.1738 | 0.0091 | 0.6514 | 2011.36 |
| 15 | 16 | 0.0386 | 0.0020 | 5.4897 | 11260.00 |

Read the columns separately:

- **Train SSE falls at every step**, from 5.78 to 0.04, exactly as §6.1 promised.
- **Test MSE falls, bottoms out at degree 3 (0.1109), then climbs** to 5.49. Degree 3 is the sweet spot; above it, every extra power buys a lower training error and a worse model.
- At degrees 1–2 train and test MSE are both about 0.30, far above the noise floor 0.09: **underfitting**.
- At degree 15 train MSE (0.002) is far *below* the noise floor: the model has fitted noise that cannot repeat. **Overfitting.**
- The **largest weight** explodes from about 1 to over 11 000. §9 explains why.

The same story in **R²** (the coefficient of determination, $`R^2 = 1 - \text{SSE}/\text{SST}`$, where SST $`= \sum (y_i - \bar{y})^2`$ is the SSE of always predicting the mean): degree 3 has test $`R^2 = 0.617`$, degree 15 has test $`R^2 = -17.98`$. A negative $`R^2`$ means the model is worse than simply predicting the average of $`y`$ every time.

---

## 7. The Generalization Curve 🟡

**Generalization** is a model's ability to perform well on new data drawn from the same source as the training data. A **generalization curve** plots the loss on the training set and on a validation (or test) set together, against something that controls complexity. Two versions are common.

### 7.1 Against model complexity

![Training, test and cross-validation error against polynomial degree](images/07_error_vs_degree.png)

The figure plots the table of §6.4 on a log scale (each grid line is ten times the one below; this is needed because the errors range from 0.002 to over a million).

- **Left (degrees 1–2):** both errors high and close together. Underfitting.
- **Middle (degree 3):** test error lowest, close to the noise floor. The sweet spot.
- **Right:** training error keeps diving while test error rises. The widening **gap** between the two curves is the signature of overfitting.
- The orange "cross-validation" curve is an estimate of the test error made **without** the test set (§18). It also bottoms out at degree 3. It shoots up faster than the test curve because some of its validation points lie at the edges of the $`x`$ range, where a high-degree polynomial must **extrapolate** (predict outside the range it was trained on), and polynomials extrapolate very badly.

### 7.2 Against training iterations

Models trained by **gradient descent** (Note 06) improve step by step. Each step is one **iteration**; one full pass over the training data is an **epoch** (with full-batch gradient descent, as here, an iteration and an epoch are the same thing). Plotting training and validation loss after each step gives the other kind of generalization curve.

**Worked example 7.1.** A degree-15 model on the running example, trained by plain gradient descent (learning rate 0.05, starting from all weights 0). The 500 test points serve as the validation set.

![Training and validation loss against gradient-descent iterations](images/07_epochs_curve.png)

| iteration | training MSE | validation MSE |
|:-:|:-:|:-:|
| 100 | 0.1667 | 0.1857 |
| 1 000 | 0.1009 | 0.1311 |
| 3 000 | 0.0925 | 0.1282 |
| **6 800** | 0.0850 | **0.1266** (lowest) |
| 10 000 | 0.0820 | 0.1271 |
| 30 000 | 0.0758 | 0.1312 |
| 100 000 | 0.0681 | 0.1379 |
| 200 000 | 0.0618 | 0.1456 |

- Early on both losses fall together: the model is learning the real shape.
- After about 6 800 iterations the **training loss keeps falling but the validation loss turns upward**: from here on, each step fits noise.
- **Early stopping** means stopping training at the point of lowest validation loss (or keeping the weights from that point). Gradient descent starts at small weights and grows them gradually, so stopping early keeps the weights small. It acts like a built-in regularizer (§10).
- A typical deep-learning training curve looks the same: training loss settles low, validation loss settles higher, and the vertical gap between them measures overfitting.

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

def f(x): return np.sin(x) + 0.3 * x
rng = np.random.default_rng(21)
x = np.radians(np.arange(0, 361, 20)); y = f(x) + rng.normal(0, 0.3, x.size)
x_val = np.radians(rng.uniform(0, 360, 500)); y_val = f(x_val) + rng.normal(0, 0.3, 500)
X, X_val = x.reshape(-1, 1), x_val.reshape(-1, 1)

P = make_pipeline(StandardScaler(), PolynomialFeatures(15, include_bias=False), StandardScaler()).fit(X)
A, A_val = P.transform(X), P.transform(X_val)      # 15 feature columns each
w, b, lr = np.zeros(15), y.mean(), 0.05            # weights, intercept, learning rate
best = (np.inf, 0)
for it in range(1, 20_001):
    r = A @ w + b - y                              # residuals (prediction - truth)
    w -= lr * A.T @ r / len(y)                     # gradient step for the weights
    b -= lr * r.mean()                             # gradient step for the intercept
    if it % 50 == 0:
        val = np.mean((A_val @ w + b - y_val) ** 2)
        best = min(best, (val, it))
print("lowest validation MSE %.4f at iteration %d" % best)
# lowest validation MSE 0.1266 at iteration 6800
```

`A @ w` is matrix-times-vector: it computes every prediction at once. The two update lines are the gradient-descent rules of Note 06 for the MSE loss.

**Where it is used.** Early stopping is the default regularizer for neural networks (Keras' `EarlyStopping` callback, PyTorch Lightning's `EarlyStopping`), and scikit-learn's `SGDRegressor`, `MLPRegressor` and gradient boosting models all accept `early_stopping=True` or an equivalent.

---

## 8. The Bias–Variance Trade-off 🟡

### 8.1 Intuition: the dartboard

Imagine training the same kind of model many times, each time on a **different random sample** of data from the same source, and asking each trained copy to predict the same point. Each prediction is a dart; the bull's-eye is the true value.

![Dartboards showing low and high bias and variance](images/07_dartboard.png)

- **Bias** is how far the **average** dart lands from the bull's-eye. High bias means the model is systematically wrong: it is too simple to hit the target even on average. "Model too simple: does not fit the data well: a *biased* solution."
- **Variance** is how **spread out** the darts are. High variance means small changes in the training data change the fitted model a lot. "Model too complex: small changes to the data, solution changes a lot: a *high-variance* solution."

### 8.2 Seeing it on the running example

Generate 30 new training sets (same 19 angles, fresh noise each time), fit each, and overlay the curves:

![Thirty fits of degree 1, 3 and 15, and bias squared and variance against degree](images/07_bias_variance.png)

- **Degree 1:** all 30 lines lie close together (low variance) but all miss the wave in the same way (high bias).
- **Degree 3:** the curves stay close together and close to the truth. Both are small.
- **Degree 15:** on average the curves follow the truth (low bias), but individually they swing wildly, especially at the ends (huge variance).

### 8.3 The precise definitions

Fix one input $`x_0`$. Let $`f(x_0)`$ be the true value and $`\hat{f}(x_0)`$ the prediction of a model trained on one random training set. Because the training set is random, $`\hat{f}(x_0)`$ is a random number. Write $`E[\cdot]`$ for "the average over all possible training sets" (the **expected value**).

```math
\text{Bias} = E[\hat{f}(x_0)] - f(x_0), \qquad \text{Variance} = E\Big[\big(\hat{f}(x_0) - E[\hat{f}(x_0)]\big)^2\Big]
```

A new observation at $`x_0`$ is $`y_0 = f(x_0) + \varepsilon`$, where the noise $`\varepsilon`$ has mean 0 and variance $`\sigma^2`$. The expected squared prediction error splits into three parts (the **bias–variance decomposition**):

```math
E\big[(y_0 - \hat{f}(x_0))^2\big] = \underbrace{\text{Bias}^2}_{\text{too simple}} + \underbrace{\text{Variance}}_{\text{too sensitive}} + \underbrace{\sigma^2}_{\text{noise, unavoidable}}
```

<details>
<summary>🔴 Where the decomposition comes from (optional derivation)</summary>

Write $`\hat{f} = \hat{f}(x_0)`$, $`\bar{f} = E[\hat{f}]`$ and $`f = f(x_0)`$. Then $`y_0 - \hat{f} = (f - \bar{f}) + (\bar{f} - \hat{f}) + \varepsilon`$. Square and average:

- $`(f - \bar{f})^2`$ is a fixed number: Bias².
- $`E[(\bar{f} - \hat{f})^2]`$ is the Variance.
- $`E[\varepsilon^2] = \sigma^2`$ because the noise has mean 0.
- Every cross term averages to 0: $`E[\bar{f} - \hat{f}] = 0`$ by definition of $`\bar{f}`$, and the new noise $`\varepsilon`$ is independent of the training set and has mean 0.

</details>

**Worked example 8.1.** The true value at $`x_0`$ is $`f(x_0) = 2.5`$ and the noise variance is $`\sigma^2 = 0.09`$. Five training sets give these predictions:

| model | predictions | mean | bias | bias² | variance | expected error |
|---|---|:-:|:-:|:-:|:-:|:-:|
| simple | 2.0, 2.1, 1.9, 2.0, 2.0 | 2.00 | −0.50 | 0.250 | 0.004 | 0.344 |
| complex | 3.1, 1.8, 2.9, 2.2, 2.5 | 2.50 | 0.00 | 0.000 | 0.220 | 0.310 |

Step by step for the **simple** model:

1. Mean = (2.0 + 2.1 + 1.9 + 2.0 + 2.0) / 5 = 10.0 / 5 = 2.00.
2. Bias = 2.00 − 2.5 = −0.50; bias² = 0.25.
3. Deviations from the mean: 0, 0.1, −0.1, 0, 0. Squares: 0, 0.01, 0.01, 0, 0. Variance = 0.02 / 5 = 0.004.
4. Expected error = 0.25 + 0.004 + 0.09 = 0.344.

For the **complex** model: mean = 12.5 / 5 = 2.50, bias 0; deviations 0.6, −0.7, 0.4, −0.3, 0; squares 0.36, 0.49, 0.16, 0.09, 0; variance = 1.10 / 5 = 0.22; expected error = 0 + 0.22 + 0.09 = 0.31.

Here the complex model wins slightly, but if its variance were above 0.254 it would lose. Neither "no bias" nor "no variance" is the goal: the goal is the **smallest sum**.

```python
import numpy as np
f0, sigma2 = 2.5, 0.09
for name, p in [("simple", [2.0, 2.1, 1.9, 2.0, 2.0]), ("complex", [3.1, 1.8, 2.9, 2.2, 2.5])]:
    p = np.array(p)
    bias, var = p.mean() - f0, np.mean((p - p.mean()) ** 2)
    print(name, round(bias, 2), round(bias**2, 3), round(var, 3), round(bias**2 + var + sigma2, 3))
# simple -0.5 0.25 0.004 0.344
# complex 0.0 0.0 0.22 0.31
```

### 8.4 The trade-off, measured

The same computation on the running example, with 300 training sets and the average over 200 points across 0–2π (notebook Part H):

| degree | bias² | variance | bias² + variance + 0.09 |
|:-:|:-:|:-:|:-:|
| 1 | 0.2051 | 0.0095 | 0.3046 |
| **3** | 0.0050 | 0.0161 | **0.1111** |
| 5 | 0.0002 | 0.0251 | 0.1153 |
| 9 | 0.0002 | 0.0434 | 0.1336 |
| 12 | 0.0008 | 0.0880 | 0.1788 |
| 15 | 0.0003 | 2.0427 | 2.1330 |

- Going up in degree, **bias² collapses** (degree 1 → 3 cuts it from 0.205 to 0.005) while **variance keeps growing** (0.0095 → 2.04).
- The total is smallest at degree 3, the same degree the test set picked in §6.4. The last column predicts the test MSE well (0.1111 vs 0.1109 at degree 3).

> **The trade-off in one sentence:** making a model more flexible lowers its bias and raises its variance; the best model balances the two. Regularization (next sections) gives a dial for this balance that is finer than the degree.

**Where it is used.** Ensemble methods are designed around this split: **bagging** and random forests average many high-variance trees to cut variance; **boosting** combines many high-bias shallow trees to cut bias.

---

## 9. Why Coefficients Blow Up at High Degree 🟡

The last column of the table in §6.4 jumps from about 1 to 11 260. The degree-15 weights are:

```text
-0.5  -0.7  5.4  -31.4  -226.7  294.6  1858.5  -965.5  -6501.2  1486.6  11260.0  -1093.9  -9464.1  310.3  3068.8
```

Huge numbers, with **alternating signs**. Three reasons work together.

**1. Neighbouring powers look almost the same.** On the standardised $`x`$ (call it $`z`$), the columns $`z^{13}`$ and $`z^{15}`$ have a correlation of 0.9989 (1 would mean identical up to scaling). When two columns are almost copies, a fit can add $`+10\,000`$ of one and $`-10\,000`$ of the other: they nearly cancel on the training points, and the small leftover difference is used to bend the curve through individual noisy points. This near-duplication of columns is called **multicollinearity**.

**2. Huge raw values.** Without standardising, $`x`$ runs up to $`2\pi \approx 6.28`$ and $`(2\pi)^{15} \approx 9.39 \times 10^{11}`$, while $`x`$ itself is below 7. Columns that differ by a factor of $`10^{11}`$ make the least-squares arithmetic unstable.

**3. Ill-conditioning.** The **condition number** of the feature table measures how much small changes in the data (or rounding errors) can be amplified in the fitted weights. Near 1 is ideal; above about $`10^{12}`$ double-precision arithmetic (about 16 significant digits) starts to lose most of its accuracy.

| degree | condition number, raw powers | condition number, standardised pipeline |
|:-:|:-:|:-:|
| 3 | 3.08 × 10² | 4.84 |
| 9 | 2.00 × 10⁹ | 9.10 × 10² |
| 15 | **6.49 × 10¹⁶** | 6.12 × 10⁵ |

At degree 15 the raw condition number exceeds $`10^{16}`$: rounding errors alone can swing the weights arbitrarily. Standardising helps enormously (this is why the pipeline in §3.5 starts with `StandardScaler`) but cannot remove the multicollinearity.

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

X = np.radians(np.arange(0, 361, 20)).reshape(-1, 1)
print(f"{(2*np.pi)**15:.4e}")                       # 9.3907e+11
for d in [3, 9, 15]:
    A_raw = PolynomialFeatures(d, include_bias=False).fit_transform(X)
    A_std = make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False),
                          StandardScaler()).fit_transform(X)
    print(d, f"{np.linalg.cond(A_raw):.2e}", f"{np.linalg.cond(A_std):.2e}")
# 3 3.08e+02 4.84e+00
# 9 2.00e+09 9.10e+02
# 15 6.49e+16 6.12e+05
```

**Why huge weights mean overfitting.** A curve built from huge positive and negative terms that almost cancel is extremely sensitive: change one data point slightly and the balance shifts, so the curve swings (high variance). Between and beyond the training points nothing holds the cancellation in place, so the curve shoots off (the spikes at the ends in §4). **Large weights are a symptom of overfitting.** That observation leads directly to the cure: penalise large weights.

---

## 10. Regularization: Penalising Complexity 🟢

### 10.1 The idea

**Regularization** is any technique that discourages a model from becoming too complex, so that it fits the training set *appropriately* and avoids overfitting. Most regularization methods work by **reducing variance at the cost of a little extra bias**: the training error goes up slightly, and the error on new data goes down.

**Analogy.** A teacher who gives marks for the right answer **and** deducts marks for an unnecessarily long, convoluted solution. Students learn to give answers that are correct and simple. Simple answers are more likely to work on next year's questions.

### 10.2 From empirical risk to structural risk

Plain least squares does **empirical risk minimization**: it minimises the loss on the data, nothing else.

```math
\text{minimize}\ \ \text{Loss}(\text{Data} \mid \text{Model})
```

Regularization minimises loss **plus** complexity, which is called **structural risk minimization**:

```math
\text{minimize}\ \ \text{Loss}(\text{Data} \mid \text{Model}) + \text{complexity}(\text{Model})
```

The training algorithm now balances two terms: the **loss term**, which measures how well the model fits the data, and the **regularization term**, which measures how complex the model is.

### 10.3 The general form

For a model with weight vector $`\mathbf{w} = (w_1, w_2, \dots, w_k)`$ (bold $`\mathbf{w}`$ means the whole list of $`k`$ weights):

```math
\text{minimize}\ \ L(\mathbf{w}) + \lambda\, R(\mathbf{w})
```

- $`L(\mathbf{w})`$ is whatever loss function is in use: SSE or MSE for regression, log-loss for logistic regression.
- $`R(\mathbf{w})`$ is the **regularization term**, also called the **regularizer** or **penalty**. It is large when the weights are large.
- $`\lambda`$ (lambda, $`\lambda \ge 0`$) is the **regularization strength**. In scikit-learn it is called `alpha`.

$`\lambda`$ is a **hyperparameter**: a setting chosen *before* training, by the person building the model, rather than learned from the data like the weights. It sets the trade-off between low training loss and small weights:

- $`\lambda = 0`$: no penalty, plain least squares.
- small $`\lambda`$: a gentle nudge towards smaller weights.
- huge $`\lambda`$: the penalty dominates; all weights are driven to 0 and the model predicts a near-constant (underfitting).

Because useful values of $`\lambda`$ span many powers of ten, it is usually varied on a **log scale**. Some textbooks write $`\ln \lambda`$ (natural logarithm): $`\ln \lambda = -18`$ means $`\lambda = e^{-18} \approx 1.52 \times 10^{-8}`$, $`\ln \lambda = 0`$ means $`\lambda = 1`$, and $`\ln \lambda = -\infty`$ means $`\lambda = 0`$ (no regularization).

The intercept $`w_0`$ is normally **not** penalised: shifting all predictions up or down is not "complexity". scikit-learn never penalises `intercept_`. (Some textbooks include $`w_0`$ in the penalty; then the intercept also shrinks as $`\lambda`$ grows.)

**Which penalty?** The two most common choices give the two classic methods:

| Penalty $`R(\mathbf{w})`$ | Name | With linear regression |
|---|---|---|
| $`\lVert \mathbf{w} \rVert_2^2 = \sum w_j^2`$ | L2 regularization | **Ridge regression** |
| $`\lVert \mathbf{w} \rVert_1 = \sum \lvert w_j \rvert`$ | L1 regularization | **Lasso** |
| both | L1 + L2 | **Elastic Net** |

§11 defines the norms; §12–15 take each method in turn.

---

## 11. Measuring the Size of the Weights: L2 and L1 Norms 🟢

How do we decide whether weights are "large"? Treat the weight vector as a point in space and measure its distance from the origin $`\mathbf{0}`$ (all weights zero). A **norm** is a measure of a vector's length.

**L2 norm** (Euclidean norm, ordinary straight-line length):

```math
d(\mathbf{w}, \mathbf{0}) = \lVert \mathbf{w} \rVert_2 = \sqrt{\sum_{j=1}^{k} w_j^2}
```

This is Pythagoras' theorem in $`k`$ dimensions. Often written just $`\lVert \mathbf{w} \rVert`$.

**L1 norm** (Manhattan or "taxicab" length: how far a taxi drives on a grid of streets):

```math
\lVert \mathbf{w} \rVert_1 = \sum_{j=1}^{k} \lvert w_j \rvert
```

**Worked example 11.1.** $`\mathbf{w} = (3, -4, 0, 1)`$.

- Squared L2: $`3^2 + (-4)^2 + 0^2 + 1^2 = 9 + 16 + 0 + 1 = 26`$.
- L2: $`\sqrt{26} = 5.099`$.
- L1: $`\lvert 3 \rvert + \lvert -4 \rvert + \lvert 0 \rvert + \lvert 1 \rvert = 3 + 4 + 0 + 1 = 8`$.
- With $`\lambda = 0.5`$: the Ridge penalty is $`0.5 \times 26 = 13`$; the Lasso penalty is $`0.5 \times 8 = 4`$.

Sanity check: L2 ≤ L1 always (5.099 ≤ 8), because a straight line is never longer than a taxi route.

```python
import numpy as np
w = np.array([3, -4, 0, 1.0])
print(np.sum(w**2), round(np.linalg.norm(w), 4), np.linalg.norm(w, 1))   # 26.0 5.099 8.0
```

`np.linalg.norm(w)` is the L2 norm by default; `np.linalg.norm(w, 1)` is the L1 norm.

---

## 12. L2 Regularization: Ridge Regression 🟢

### 12.1 The objective

When the regularizer is the **squared L2 norm**, the method is called **L2 regularization**; with linear regression it is **Ridge regression**:

```math
\text{minimize}\ \ \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^{k} w_j^2
```

The first sum is the SSE (how badly the model fits). The second is the penalty: by minimising it the model prefers solutions where $`\mathbf{w}`$ is closer to $`\mathbf{0}`$.

**Why squared?** The plain L2 norm has a square root; squaring removes it, which makes the mathematics easier. The derivative of $`w^2`$ is simply $`2w`$, so the minimum can be found in closed form (below).

**Convexity.** A function is **convex** if it is shaped like a bowl: the straight line between any two points on its graph never dips below the graph. A convex function has no false valleys, so any minimum found is *the* minimum. $`R(\mathbf{w}) = \lVert \mathbf{w} \rVert_2^2`$ is convex, SSE is convex, and the sum of convex functions is convex. So the Ridge objective is still one smooth bowl, and gradient descent or the closed-form formula always finds its unique best point.

### 12.2 Worked example 12.1: Ridge by hand

Take the simplest possible model, one feature and no intercept: $`\hat{y} = wx`$. Data $`x = (1, 2, 3)`$, $`y = (1, 2, 2)`$. The objective is

```math
J(w) = \sum_i (y_i - w x_i)^2 + \lambda w^2
```

Set the derivative to zero: $`-2\sum_i x_i (y_i - w x_i) + 2\lambda w = 0`$, which rearranges to

```math
w = \frac{\sum_i x_i y_i}{\sum_i x_i^2 + \lambda}
```

Compare plain least squares, $`w = \sum x_i y_i / \sum x_i^2`$: Ridge just **adds $`\lambda`$ to the denominator**, which always pulls $`w`$ towards 0.

1. $`\sum x_i y_i = 1\cdot1 + 2\cdot2 + 3\cdot2 = 1 + 4 + 6 = 11`$.
2. $`\sum x_i^2 = 1 + 4 + 9 = 14`$.

| $`\lambda`$ | $`w = 11/(14 + \lambda)`$ | SSE | SSE + penalty |
|:-:|:-:|:-:|:-:|
| 0 | 11/14 = 0.7857 | 0.3571 | 0.3571 |
| 1 | 11/15 = 0.7333 | 0.3956 | 0.9333 |
| 10 | 11/24 = 0.4583 | 1.8576 | 3.9583 |
| 100 | 11/114 = 0.0965 | 7.0075 | 7.9386 |

SSE at $`\lambda = 0`$, step by step: residuals $`1 - 0.7857 = 0.2143`$, $`2 - 1.5714 = 0.4286`$, $`2 - 2.3571 = -0.3571`$; squares 0.0459, 0.1837, 0.1276; sum 0.3571.

Two things to notice: $`w`$ shrinks smoothly towards 0 but **never reaches exactly 0** for any finite $`\lambda`$; and the training SSE always rises as $`\lambda`$ grows. Regularization never improves the training fit; it buys stability.

```python
import numpy as np
from sklearn.linear_model import Ridge
x3 = np.array([1, 2, 3.0]); y3 = np.array([1, 2, 2.0])
for lam in [1, 10, 100]:
    w_hand = (x3 @ y3) / (x3 @ x3 + lam)
    w_sk = Ridge(alpha=lam, fit_intercept=False).fit(x3.reshape(-1, 1), y3).coef_[0]
    print(lam, round(w_hand, 4), round(w_sk, 4))
# 1 0.7333 0.7333
# 10 0.4583 0.4583
# 100 0.0965 0.0965
```

`x3 @ y3` is the dot product $`\sum x_i y_i`$.

### 12.3 With many features 🔴

With a feature table $`X`$ ($`n`$ rows, $`k`$ columns, centred so no intercept is needed) the same derivation gives the closed form

```math
\mathbf{w}_{\text{ridge}} = (X^\top X + \lambda I)^{-1} X^\top \mathbf{y}
```

where $`X^\top`$ is the transpose and $`I`$ the identity matrix. Adding $`\lambda`$ to the diagonal makes the matrix far better conditioned (§9), which is why Ridge tames the exploding polynomial weights even at tiny $`\lambda`$.

### 12.4 In scikit-learn

```python
from sklearn.linear_model import Ridge
ridge = Ridge(alpha=1.0)        # default alpha is 1.0
```

scikit-learn's `Ridge` minimises exactly $`\lVert \mathbf{y} - X\mathbf{w} \rVert_2^2 + \alpha \lVert \mathbf{w} \rVert_2^2`$: the **SSE** (not the mean) plus `alpha` times the sum of squared weights, intercept excluded.

**Beyond linear regression.** L2 is the most common type of regularization. It can be added to any model trained by minimising a loss, including logistic regression, the perceptron and neural networks (where it is called **weight decay**). scikit-learn's `LogisticRegression` uses L2 by default: its `C` parameter (default 1.0) is the **inverse** of the strength, $`C = 1/\lambda`$, so a *smaller* `C` means *stronger* regularization.

---

## 13. L1 Regularization: Lasso 🟢

### 13.1 The objective

Use the L1 norm as the regularizer and you get **L1 regularization**; with linear regression it is the **Lasso** (Least Absolute Shrinkage and Selection Operator):

```math
\text{minimize}\ \ \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^{k} \lvert w_j \rvert
```

The crucial difference from Ridge: the Lasso often makes many weights **exactly 0**, while L2 just makes them small but non-zero. A weight of exactly 0 removes that feature from the model, so the Lasso performs **feature selection** automatically and produces a **sparse** model (one with few non-zero weights).

**Analogy.** Ridge is a tax that takes the same percentage from everyone: everybody keeps something. Lasso is a fixed fee per person: anyone who earns less than the fee drops out completely.

### 13.2 scikit-learn's version

scikit-learn's `Lasso` divides the SSE by $`2n`$:

```math
\text{minimize}\ \ \frac{1}{2n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{k} \lvert w_j \rvert
```

So **`alpha` values are not comparable between `Ridge` and `Lasso`**: the same number means a much stronger penalty in `Lasso`. Always tune each separately.

### 13.3 Worked example 13.1: Lasso by hand

Same data as worked example 12.1: $`x = (1, 2, 3)`$, $`y = (1, 2, 2)`$, $`n = 3`$, model $`\hat{y} = wx`$, scikit-learn's objective. The absolute value has a corner at 0, so take $`w > 0`$ and differentiate:

```math
-\frac{1}{n}\sum_i x_i (y_i - w x_i) + \alpha = 0 \quad\Longrightarrow\quad w = \frac{\sum_i x_i y_i - n\alpha}{\sum_i x_i^2}
```

If this formula gives a negative number, the best $`w`$ is exactly 0 (the corner wins). This rule, "subtract a fixed amount, and stop at zero", is called **soft-thresholding**.

With $`\sum x_i y_i = 11`$, $`\sum x_i^2 = 14`$, $`n = 3`$:

| $`\alpha`$ | $`11 - 3\alpha`$ | $`w`$ |
|:-:|:-:|:-:|
| 0.5 | 11 − 1.5 = 9.5 | 9.5 / 14 = **0.6786** |
| 2 | 11 − 6 = 5 | 5 / 14 = **0.3571** |
| 3.5 | 11 − 10.5 = 0.5 | 0.5 / 14 = **0.0357** |
| 4 | 11 − 12 = −1 < 0 | **0 exactly** |

The weight is switched off once $`\alpha \ge \sum x_i y_i / n = 11/3 = 3.667`$. Ridge, in contrast, only reached 0.0965 even at $`\lambda = 100`$.

```python
import numpy as np
from sklearn.linear_model import Lasso
x3 = np.array([1, 2, 3.0]); y3 = np.array([1, 2, 2.0])
for a in [0.5, 2, 3.5, 4]:
    w_hand = max(0.0, x3 @ y3 - len(x3) * a) / (x3 @ x3)
    w_sk = Lasso(alpha=a, fit_intercept=False).fit(x3.reshape(-1, 1), y3).coef_[0]
    print(a, round(w_hand, 4), round(w_sk, 4))
# 0.5 0.6786 0.6786
# 2 0.3571 0.3571
# 3.5 0.0357 0.0357
# 4 0.0 0.0
```

### 13.4 Practical notes

- The Lasso objective is convex but has corners, so it has no closed-form solution. scikit-learn solves it by **coordinate descent** (improve one weight at a time, cycling). With very small `alpha` on highly correlated features it converges slowly and may print a `ConvergenceWarning`; raise `max_iter` (default 1000) or increase `alpha`.
- When several features are strongly correlated, Lasso tends to keep one and drop the others, somewhat arbitrarily. Ridge spreads the weight among them. Polynomial powers are strongly correlated (§9), so the two behave quite differently on them (§16).

---

## 14. Why Lasso Gives Exact Zeros and Ridge Does Not 🔴

**The one-dimensional argument.** Near $`w = 0`$, think of the penalty's **slope** as a force pushing $`w`$ towards 0, and of the data as a force pulling it away.

- Ridge penalty $`\lambda w^2`$ has slope $`2\lambda w`$. Near 0 the push **fades to nothing**, so any pull from the data, however small, wins and leaves $`w`$ slightly non-zero.
- Lasso penalty $`\lambda \lvert w \rvert`$ has slope $`\pm\lambda`$ everywhere except at 0. The push **stays full strength** right up to 0. If the data's pull is weaker than $`\lambda`$, the best place is exactly $`w = 0`$. In worked example 13.1 the pull was $`\sum x_i y_i / n = 3.667`$, so any $`\alpha \ge 3.667`$ set $`w = 0`$.

**The geometric picture.** Regularized regression can be rewritten as "minimise SSE subject to the weights staying inside a region": $`\lvert w_1 \rvert + \lvert w_2 \rvert \le t`$ for Lasso (a diamond) or $`w_1^2 + w_2^2 \le t^2`$ for Ridge (a circle), where a smaller $`t`$ corresponds to a larger $`\lambda`$. The SSE has elliptical contour lines (lines of equal SSE) centred on the unpenalised least-squares solution. The answer is where the smallest contour first touches the region.

![L1 diamond and L2 circle constraint regions with SSE contours](images/07_l1_l2_geometry.png)

- The diamond has **corners on the axes**. Expanding ellipses usually hit a corner first, and at a corner one weight is exactly 0. Here the Lasso answer is $`(1.00, 0.00)`$.
- The circle has no corners, so the touching point is almost never on an axis. Here the Ridge answer is $`(0.85, 0.52)`$: both weights shrunk, neither zero.

In many dimensions the diamond becomes a shape with very many corners and edges, so many weights end up at 0 at once.

---

## 15. Elastic Net: L1 and L2 Together 🟡

L1 and L2 regularization can be combined:

```math
R(\mathbf{w}) = \lambda_2 \lVert \mathbf{w} \rVert_2^2 + \lambda_1 \lVert \mathbf{w} \rVert_1
```

This is called **Elastic Net**. It can work better than either alone: it sets some weights to exactly 0 like the Lasso, and, like Ridge, it shares weight among groups of correlated features instead of picking one arbitrarily. The two strengths $`\lambda_1`$ and $`\lambda_2`$ are hyperparameters that control which penalty matters more.

scikit-learn's `ElasticNet(alpha, l1_ratio)` uses one overall strength `alpha` ($`\alpha`$) and a mixing fraction `l1_ratio` ($`\rho`$, between 0 and 1):

```math
\frac{1}{2n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha\rho\,\lVert \mathbf{w} \rVert_1 + \frac{\alpha(1-\rho)}{2}\,\lVert \mathbf{w} \rVert_2^2
```

- $`\rho = 1`$: pure Lasso. $`\rho = 0`$: pure L2 (a Ridge with the loss scaled by $`1/(2n)`$). Default $`\rho = 0.5`$.
- Matching the two forms: $`\lambda_1 = \alpha\rho`$ and $`\lambda_2 = \alpha(1 - \rho)/2`$ (relative to the loss $`\frac{1}{2n}\text{SSE}`$).

**Worked example 15.1.** Same data again ($`\sum x_i y_i = 11`$, $`\sum x_i^2 = 14`$, $`n = 3`$), with $`\alpha = 1`$ and $`\rho = 0.5`$. Setting the derivative to zero (for $`w > 0`$):

```math
w = \frac{\sum x_i y_i / n - \alpha\rho}{\sum x_i^2 / n + \alpha(1-\rho)} = \frac{11/3 - 0.5}{14/3 + 0.5} = \frac{3.6667 - 0.5}{4.6667 + 0.5} = \frac{3.1667}{5.1667} = 0.6129
```

The numerator is soft-thresholded like the Lasso (subtract $`\alpha\rho`$); the denominator is enlarged like Ridge (add $`\alpha(1-\rho)`$).

```python
import numpy as np
from sklearn.linear_model import ElasticNet
x3 = np.array([1, 2, 3.0]); y3 = np.array([1, 2, 2.0])
print(ElasticNet(alpha=1, l1_ratio=0.5, fit_intercept=False).fit(x3.reshape(-1, 1), y3).coef_.round(4))
# [0.6129]
```

**Where it is used.** Genomics (thousands of correlated gene measurements, a few hundred patients) is the classic home of Elastic Net: the Lasso part selects a short list of genes, the Ridge part keeps correlated genes together.

---

## 16. The Effect of Lambda (alpha) 🟢

Back to the running example. Keep the **same degree-15 polynomial features** and replace `LinearRegression` by `Ridge` or `Lasso` with different `alpha`.

### 16.1 The fits

![Degree-15 Ridge fits for alpha 1e-6, 0.1 and 100](images/07_ridge_fits.png)

- **alpha = 10⁻⁶ (too small):** almost no penalty; the curve still wiggles. Test MSE 0.403. (Even this tiny penalty already tames the 5.49 of plain degree 15.)
- **alpha = 0.1 (about right):** a smooth curve close to the truth. Test MSE 0.127.
- **alpha = 100 (too large):** weights crushed towards 0, the curve flattens towards the average of $`y`$. Test MSE 0.248: underfitting.

### 16.2 The numbers

```python
import warnings
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

def f(x): return np.sin(x) + 0.3 * x
rng = np.random.default_rng(21)
x = np.radians(np.arange(0, 361, 20)); y = f(x) + rng.normal(0, 0.3, x.size)
x_test = np.radians(rng.uniform(0, 360, 500)); y_test = f(x_test) + rng.normal(0, 0.3, 500)
X, X_test = x.reshape(-1, 1), x_test.reshape(-1, 1)
def poly_model(degree, regressor):
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree=degree, include_bias=False),
                         StandardScaler(), regressor)

for a in [1e-6, 1e-3, 0.1, 10, 1000]:
    m = poly_model(15, Ridge(alpha=a)).fit(X, y)
    print("Ridge", a, round(np.sum((y - m.predict(X)) ** 2), 4),
          round(mean_squared_error(y_test, m.predict(X_test)), 4), round(np.abs(m[-1].coef_).max(), 4))
for a in [1e-4, 0.01, 0.3]:
    m = poly_model(15, Lasso(alpha=a, max_iter=1_000_000)).fit(X, y)
    print("Lasso", a, round(mean_squared_error(y_test, m.predict(X_test)), 4), int(np.sum(m[-1].coef_ != 0)))
# Ridge 1e-06 0.4388 0.4027 126.0487
# Ridge 0.001 1.0874 0.1487 6.077
# Ridge 0.1 1.7663 0.1272 1.0383
# Ridge 10 3.8301 0.2118 0.0914
# Ridge 1000 5.728 0.2793 0.0051
# Lasso 0.0001 0.1948 10
# Lasso 0.01 0.1226 6
# Lasso 0.3 0.2896 0
```

Full sweep (notebook Part J). Plain degree-15 least squares, for comparison: train SSE 0.0386, test MSE 5.4897, largest weight 11 260.

| model | alpha | train SSE | test MSE | largest \|weight\| | non-zero weights (of 15) |
|---|:-:|:-:|:-:|:-:|:-:|
| Ridge | 10⁻⁶ | 0.4388 | 0.4027 | 126.05 | 15 |
| Ridge | 10⁻⁴ | 0.6509 | 0.2103 | 23.47 | 15 |
| Ridge | 10⁻³ | 1.0874 | 0.1487 | 6.08 | 15 |
| Ridge | 0.01 | 1.4443 | 0.1289 | 1.78 | 15 |
| Ridge | **0.1** | 1.7663 | **0.1272** | 1.04 | 15 |
| Ridge | 1 | 2.4558 | 0.1511 | 0.46 | 15 |
| Ridge | 10 | 3.8301 | 0.2118 | 0.09 | 15 |
| Ridge | 100 | 4.7287 | 0.2482 | 0.03 | 15 |
| Ridge | 1000 | 5.7280 | 0.2793 | 0.005 | 15 |
| Lasso | 10⁻⁵ | 0.5724 | 0.2647 | 37.82 | 15 |
| Lasso | 10⁻⁴ | 0.6739 | 0.1948 | 27.21 | 10 |
| Lasso | 10⁻³ | 1.5850 | 0.1261 | 2.04 | 7 |
| Lasso | **0.01** | 2.0030 | **0.1226** | 1.18 | 6 |
| Lasso | 0.03 | 3.1379 | 0.1665 | 0.30 | 5 |
| Lasso | 0.1 | 4.5288 | 0.2399 | 0.20 | 1 |
| Lasso | 0.3 | 6.0819 | 0.2896 | 0 | 0 |

What the table shows:

1. **Training SSE rises steadily with alpha** (Ridge: 0.44 → 5.73). Regularization always costs training fit.
2. **Test MSE falls, bottoms out, then rises** (Ridge: lowest 0.127 at alpha 0.1; Lasso: lowest 0.123 at alpha 0.01). The same U-shape as against degree, mirrored: small alpha = overfit side, large alpha = underfit side.
3. **The largest weight shrinks** from 11 260 (no penalty) to about 1 at the best alpha.
4. **Ridge keeps all 15 weights non-zero at every alpha. Lasso switches them off one group at a time**: 10 left at 10⁻⁴, 6 at 0.01, none at 0.3. With no weights left, the Lasso model predicts the training average (0.98) everywhere; its test MSE, 0.2896, equals the test error of that constant guess.
5. The best regularized degree-15 models (test MSE 0.123–0.127) come close to the best plain model, degree 3 (0.111), and are 40 times better than plain degree 15. Regularization lets a too-flexible model behave like a sensible one.

![Training and test error against alpha for Ridge and Lasso](images/07_alpha_curve.png)

### 16.3 What happens to the weights

The weights of a degree-9 model (standardised features; $`w_0`$ is the intercept), notebook Part K:

| weight | OLS (alpha = 0) | Ridge 0.001 | Ridge 1 | Ridge 100 |
|:-:|:-:|:-:|:-:|:-:|
| w0 | 0.98 | 0.98 | 0.98 | 0.98 |
| w1 | −0.44 | −1.22 | −0.44 | 0.00 |
| w2 | −1.95 | −1.08 | 0.15 | 0.01 |
| w3 | −6.53 | 1.37 | 0.40 | 0.03 |
| w4 | 9.10 | 4.81 | 0.13 | 0.01 |
| w5 | 28.32 | 2.65 | 0.31 | 0.03 |
| w6 | −12.36 | −5.67 | −0.05 | 0.00 |
| w7 | −36.66 | −4.09 | 0.08 | 0.03 |
| w8 | 5.21 | 1.95 | −0.19 | −0.00 |
| w9 | 15.47 | 1.42 | −0.13 | 0.03 |
| **test MSE** | 0.1543 | **0.1308** | 0.1518 | 0.2565 |

- Without a penalty the weights are large with alternating signs (the cancellation of §9).
- A tiny alpha already cuts the largest weight from 36.7 to 5.7 and improves the test error.
- At alpha = 100 every weight is near 0 and the model underfits.
- The intercept stays at 0.98 (the mean of the training $`y`$) in every column, because it is not penalised and the features are centred.

**Coefficient paths** show each weight as alpha moves from small to large:

![Ridge and Lasso coefficient paths for a degree-9 model](images/07_coef_paths.png)

Ridge paths glide smoothly towards 0 together and reach it only at the far right. Lasso paths hit 0 one after another and stay there: the Lasso is choosing which powers to keep.

---

## 17. Scale Before You Regularize 🟡

The penalty $`\lambda \sum w_j^2`$ treats every weight the same. But the size of a weight depends on the **units** of its feature.

**Analogy.** A fine charged per digit of a price would punish the same car more if the price were written in paise than in lakhs. The penalty should not depend on the units chosen.

Example: a house price model with area in square metres has a weight of, say, 2 000 (rupees per m²). Measure area in square centimetres instead and the same relationship needs a weight of 0.2. Ridge would now barely penalise the area feature, purely because of a unit change.

So for Ridge, Lasso and Elastic Net:

- **Standardise every feature** (mean 0, standard deviation 1) before fitting, so the penalty compares like with like. For polynomial features, standardise the powers *after* creating them (the second `StandardScaler` in the pipeline of §3.5).
- **Fit the scaler on the training data only** (inside a pipeline), or information from the validation/test data leaks into training (Note 03, §8).
- Plain `LinearRegression` gives the same predictions with or without scaling (only the weights change units), though scaling still helps the arithmetic at high degree (§9).

---

## 18. Choosing the Degree and Alpha: Validation and Cross-Validation 🟢

### 18.1 Why not use the test set?

The degree and alpha are hyperparameters. They must be chosen by measuring error on data the model did not train on. It is tempting to use the test set, but then the test set has been used to make a choice and its error is no longer an honest estimate of future performance: we would be "tuning to the exam paper". The test set must be used **once**, at the very end.

### 18.2 Three-way split

The simplest honest method splits the data three ways:

| part | used for | typical share |
|---|---|:-:|
| **training set** | fitting the weights | 60–70 % |
| **validation set** | comparing candidate degrees / alphas | 15–20 % |
| **test set** | one final, honest error estimate | 15–20 % |

The drawback: with little data, the validation set is small, so the choice depends heavily on which points happen to land in it.

### 18.3 k-fold cross-validation

**Analogy.** Instead of one mock exam, the class sits five mock exams, each built from a different fifth of the question bank, and the average mark is used. One unlucky paper no longer decides everything.

**k-fold cross-validation (CV):**

1. Split the training data into $`k`$ equal parts called **folds** (commonly $`k = 5`$ or 10).
2. For each fold in turn: train on the other $`k - 1`$ folds, compute the error on the held-out fold.
3. The **CV score** is the average of the $`k`$ errors.

Every point is used for validation exactly once and for training $`k - 1`$ times.

![Diagram of 5-fold cross-validation](images/07_kfold.png)

**Worked example 18.1.** The running example has 19 points. With $`k = 5`$, 19 = 4 + 4 + 4 + 4 + 3, so four folds hold 4 points and one holds 3. Each round trains on 15 or 16 points. For degree 3 the five validation MSEs are 0.5164, 0.2169, 0.3031, 0.1230, 0.2307.

1. Sum: 0.5164 + 0.2169 = 0.7333; + 0.3031 = 1.0364; + 0.1230 = 1.1594; + 0.2307 = 1.3901.
2. CV MSE = 1.3901 / 5 = **0.2780**.

The five fold scores range from 0.12 to 0.52: one 4-point fold is a very noisy measurement, which is exactly why averaging helps.

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

def f(x): return np.sin(x) + 0.3 * x
rng = np.random.default_rng(21)
x = np.radians(np.arange(0, 361, 20)); y = f(x) + rng.normal(0, 0.3, x.size)
X = x.reshape(-1, 1)
def poly_model(degree, regressor):
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree=degree, include_bias=False),
                         StandardScaler(), regressor)

cv5 = KFold(n_splits=5, shuffle=True, random_state=0)
scores = -cross_val_score(poly_model(3, LinearRegression()), X, y, cv=cv5,
                          scoring="neg_mean_squared_error")
print(scores.round(4), scores.mean().round(4))
# [0.5164 0.2169 0.3031 0.123  0.2307] 0.278
```

- `KFold(n_splits=5, shuffle=True, random_state=0)` defines the folds. `shuffle=True` matters here because the points are sorted by angle; without shuffling, each fold would be one contiguous stretch of the curve.
- `cross_val_score` does the whole loop. scikit-learn's convention is that **higher scores are better**, so error measures are returned **negated** (`"neg_mean_squared_error"`); the minus sign in front turns them back into MSEs.
- Because the model is a pipeline, the scalers are refitted inside every fold on that fold's training part only: no leakage.

**Choosing the degree.** CV MSE for every degree (notebook Part L):

| degree | 5-fold CV MSE | 5-fold × 20 repeats CV MSE | test MSE (for reference only) |
|:-:|:-:|:-:|:-:|
| 1 | 0.393 | 0.397 | 0.306 |
| 2 | 0.416 | 0.442 | 0.318 |
| 3 | 0.278 | **0.285** | **0.111** |
| 4 | 0.337 | 0.436 | 0.119 |
| 5 | 0.275 | 0.398 | 0.118 |
| 6 | **0.192** | 0.552 | 0.132 |
| 7 | 1.120 | 3.502 | 0.133 |
| 8 | 5.757 | 9.732 | 0.140 |
| 9 | 11.069 | 42.991 | 0.154 |

- A single 5-fold split picks **degree 6** (test MSE 0.132: not the best, but reasonable).
- `RepeatedKFold(n_splits=5, n_repeats=20)` repeats 5-fold CV with 20 different shuffles (100 fits per degree) and averages. It picks **degree 3**, the true best. With only 19 points, one split is noisy; repeating removes much of that noise.
- CV MSEs are larger than test MSEs here because each CV model is trained on only 15–16 points and some folds force extrapolation at the ends of the range (§7.1). That does not matter for choosing: what matters is **which** candidate scores lowest.

```python
from sklearn.model_selection import RepeatedKFold
rkf = RepeatedKFold(n_splits=5, n_repeats=20, random_state=0)
cv_mse = {d: -cross_val_score(poly_model(d, LinearRegression()), X, y, cv=rkf,
                              scoring="neg_mean_squared_error").mean() for d in range(1, 10)}
print(min(cv_mse, key=cv_mse.get))   # 3
```

**Leave-one-out CV (LOOCV)** is the extreme case $`k = n`$: each point is held out alone. It uses the most training data per round but costs $`n`$ fits.

### 18.4 Choosing alpha with GridSearchCV

`GridSearchCV` tries every value in a grid with CV, keeps the best, and **refits it on all the training data**.

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

x_test = np.radians(rng.uniform(0, 360, 500)); y_test = f(x_test) + rng.normal(0, 0.3, 500)
X_test = x_test.reshape(-1, 1)

gs = GridSearchCV(poly_model(15, Ridge()),
                  {"ridge__alpha": np.logspace(-6, 3, 37)},   # 1e-6 ... 1e3, 37 values
                  cv=cv5, scoring="neg_mean_squared_error").fit(X, y)
best = gs.best_estimator_
print(gs.best_params_["ridge__alpha"], round(-gs.best_score_, 4),
      round(np.mean((y_test - best.predict(X_test)) ** 2), 4))
# 1.0 0.2768 0.1511
```

(This snippet continues the previous one: `rng` has already produced the 19 training noises, so the next draws give exactly the same 500 test points as in §4.)

- The parameter name is `stepname__parameter`, with **two** underscores. `make_pipeline` names each step after its class in lower case: `ridge`, `lasso`, `polynomialfeatures`, `standardscaler`.
- `np.logspace(-6, 3, 37)` gives 37 values evenly spaced on a log scale from $`10^{-6}`$ to $`10^{3}`$ (four per power of ten).
- The grid search costs 37 × 5 = 185 fits, plus one final refit.

Results on the running example (notebook Part L):

| search | chosen | CV MSE | test MSE |
|---|---|:-:|:-:|
| Ridge alpha, degree 15, 5-fold | alpha = 1.0 | 0.2768 | 0.1511 |
| Lasso alpha, degree 15, 5-fold | alpha = 0.01 (6 of 15 weights non-zero) | 0.3143 | 0.1226 |
| degree and Ridge alpha together, 5-fold | degree 6, alpha ≈ 0.0032 | 0.1846 | 0.1288 |
| `RidgeCV` (built-in leave-one-out), degree 15 | alpha ≈ 0.56 | | 0.1399 |

All four land within a few hundredths of the best achievable (about 0.11–0.13), and all are 35–45 times better than unregularized degree 15 (5.49), without ever looking at the test set. CV does not always find the single best setting, but it reliably avoids the disasters.

`RidgeCV` and `LassoCV` are shortcuts that search alpha internally:

```python
from sklearn.linear_model import RidgeCV
rcv = poly_model(15, RidgeCV(alphas=np.logspace(-6, 3, 37))).fit(X, y)
print(round(rcv[-1].alpha_, 4))   # 0.5623
```

### 18.5 The rules

1. Split off the test set first. Never touch it until the end.
2. Choose the degree, alpha (and anything else) by CV on the training set.
3. Put scaling and `PolynomialFeatures` **inside** the pipeline so CV refits them in every fold.
4. Refit the chosen model on the whole training set (`GridSearchCV` does this) and report the test error once.

---

## 19. A Complete Workflow in scikit-learn 🟢

A larger sample: 181 angles from 0° to 360° in steps of 2°, the same true curve and noise level, a 75 : 25 train/test split. This is the full sequence a lab exercise of this kind needs: build $`x`$ in radians, build noisy $`y`$, fit degree 1 (plain linear regression) and several polynomial degrees, report SSE and coefficients, predict the test set, and regularize the highest degree with Lasso and Ridge on the same features.

```python
import warnings
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

def f(x): return np.sin(x) + 0.3 * x
def sse(a, b): return np.sum((a - b) ** 2)
def poly_model(degree, regressor):
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree=degree, include_bias=False),
                         StandardScaler(), regressor)

# 1. data: angles -> radians, noisy target
rng = np.random.default_rng(7)
xw = np.radians(np.arange(0, 361, 2))                    # 181 angles
yw = f(xw) + rng.normal(0, 0.3, xw.size)
Xw = xw.reshape(-1, 1)

# 2. split once; the test part is not touched until the end
X_tr, X_te, y_tr, y_te = train_test_split(Xw, yw, test_size=0.25, random_state=0)
print(len(X_tr), len(X_te))                               # 135 46

# 3. degree 1 (linear) and polynomials; SSE on both parts + CV on the training part
cv5 = KFold(n_splits=5, shuffle=True, random_state=0)
fitted, rows = {}, []
for d in [1, 3, 9, 13, 15]:
    m = poly_model(d, LinearRegression()).fit(X_tr, y_tr)
    fitted[d] = m
    cv = -cross_val_score(poly_model(d, LinearRegression()), X_tr, y_tr, cv=cv5,
                          scoring="neg_mean_squared_error").mean()
    rows.append({"degree": d, "train SSE": sse(y_tr, m.predict(X_tr)), "test SSE": sse(y_te, m.predict(X_te)),
                 "5-fold CV MSE": cv, "max |coef|": np.abs(m[-1].coef_).max()})
print(pd.DataFrame(rows).set_index("degree").round(4))

# 4. coefficients and test-set predictions
print(fitted[3][-1].intercept_.round(4), fitted[3][-1].coef_.round(4))
print(fitted[15].predict(X_te[:5]).round(4))

# 5. regularize the degree-15 model, alpha chosen by CV on the training part
for name, reg, grid in [("ridge", Ridge(), np.logspace(-6, 2, 17)),
                        ("lasso", Lasso(max_iter=200_000), np.logspace(-5, -1, 9))]:
    gs = GridSearchCV(poly_model(15, reg), {f"{name}__alpha": grid}, cv=cv5,
                      scoring="neg_mean_squared_error").fit(X_tr, y_tr)
    bm = gs.best_estimator_
    print(name, f"{gs.best_params_[name + '__alpha']:.2g}", round(sse(y_te, bm.predict(X_te)), 4),
          round(np.abs(bm[-1].coef_).max(), 3), int(np.sum(bm[-1].coef_ != 0)))
```

Output:

| degree | train SSE | test SSE | 5-fold CV MSE | largest \|weight\| |
|:-:|:-:|:-:|:-:|:-:|
| 1 | 36.1977 | 14.9440 | 0.2759 | 0.02 |
| 3 | 9.6464 | 4.2756 | 0.0749 | 1.10 |
| 9 | 7.9996 | 4.0532 | **0.0669** | 6.31 |
| 13 | 7.9466 | 3.9377 | 0.0696 | 37.05 |
| 15 | 7.9077 | 3.9651 | 0.0707 | 179.63 |

```text
0.8842 [-1.0158 -0.0773  1.0969]
[1.078  0.2868 1.5058 1.4812 0.3833]
ridge 0.1 4.0551 1.513 15
lasso 0.00032 4.0647 1.912 8
```

How to read it:

- **Degree 1** is far worse than the rest on every column: the straight line underfits.
- **Degrees 3 to 15** are close. With 135 training points (instead of 19) overfitting is much milder: more data is the most reliable cure for variance. CV picks degree 9; degree 13 has the lowest test SSE; the differences are small.
- The **largest weight** still grows fast with degree (1.10 → 179.6): the warning sign is visible before the test error suffers.
- The **test-set predictions** of the degree-15 model for the first five test points are 1.0780, 0.2868, 1.5058, 1.4812, 0.3833, against actual values 1.0749, 0.7173, 1.3478, 2.1046, 0.3549. The two worst misses (x = 0.24 and x = 6.14 radians) are near the two ends of the range, where high-degree polynomials are least reliable.
- **Ridge** (alpha 0.1) and **Lasso** (alpha 0.00032) on the same degree-15 features give test SSE 4.06, about the same as the best plain degrees, with the largest weight cut from 179.6 to 1.5–1.9. Lasso keeps only 8 of the 15 powers.

---

## 20. Where These Ideas Are Used 🟢

- **Calibration curves.** Sensors (thermocouples, strain gauges, pH meters) are calibrated by fitting a low-degree polynomial from raw reading to true value. Engineers keep the degree low (2–4) precisely because high degrees oscillate between calibration points, the overfitting of §6.
- **Spectroscopy and chemometrics.** Predicting a chemical concentration from hundreds of strongly correlated wavelengths is a standard home of Ridge and partial least squares; with more features than samples, plain least squares has no unique answer at all.
- **Genomics.** Lasso and Elastic Net select a few dozen genes from tens of thousands to build diagnostic signatures.
- **Credit scoring and medicine.** L2-regularized logistic regression is the default classifier in scikit-learn and the workhorse of risk scoring, because its weights stay stable and interpretable.
- **Deep learning.** Weight decay (L2), dropout and early stopping are all regularizers. Every training run is monitored with a training/validation loss curve like §7.2.
- **Kaggle-style competitions.** Leaderboards are scored on hidden data. Models tuned too closely to the public part of the leaderboard often drop sharply in the final private ranking: overfitting to a validation set, the reason §18.1 insists on an untouched test set.

---

## 21. ⚠️ Common Confusions

| Confusion | Clarification |
|---|---|
| "Lowest training error = best model." | Training error always falls with flexibility. Compare on validation/CV error. |
| "Polynomial regression is a non-linear model, so `LinearRegression` cannot fit it." | It is linear in the weights; `PolynomialFeatures` + `LinearRegression` is exactly polynomial regression. |
| "Regularization reduces training error." | It **raises** training error a little and (with a good λ) lowers error on new data. |
| "Bigger λ is always safer." | Too large a λ underfits: weights go to 0 and the model predicts the mean. |
| "Ridge also sets weights to zero." | Ridge only shrinks; exact zeros come from the L1 penalty (Lasso, Elastic Net). |
| "`alpha=0.1` means the same thing in `Ridge` and `Lasso`." | `Ridge` penalises SSE + α‖w‖²; `Lasso` uses SSE/(2n) + α‖w‖₁. Tune each separately. |
| "In `LogisticRegression`, bigger `C` means more regularization." | `C = 1/λ`: bigger `C` means **less** regularization. |
| "High bias = overfitting." | High bias = underfitting (too simple). High variance = overfitting. |
| "Choosing λ on the test set is fine if it is done once." | Any choice made with the test set makes its error optimistic. Use validation or CV. |
| "Scaling doesn't matter for regression." | It does not change plain least-squares predictions, but it changes what Ridge/Lasso penalise and is essential at high polynomial degree. |
| "Cross-validation trains the final model." | CV only *scores* settings. The final model is refitted on all training data with the chosen settings. |
| "`neg_mean_squared_error` is negative, so something is broken." | scikit-learn negates error scores so that higher is better. Put a minus sign in front. |
| "The penalty should include the intercept." | Usually not; scikit-learn never penalises `intercept_`. |

---

## 22. ❓ Exam / Viva Questions

1. **Define underfitting and overfitting. Give one symptom and one fix for each.** Underfitting: the model cannot capture the pattern; training and test error both high; fix with a more flexible model or less regularization. Overfitting: the model captures noise along with the pattern; training error low, test error high; fix with more data, a simpler model, regularization, early stopping, or CV-based selection.
2. **Why is polynomial regression still "linear regression"?** It is linear in the weights: the powers $`x, x^2, \dots`$ are just extra feature columns.
3. **Why does training error never increase with the degree?** A higher-degree model contains every lower-degree model (set the extra weights to 0), so least squares can always do at least as well on the training data.
4. **What is the generalization curve? How does it show overfitting?** Training and validation loss plotted against complexity or training iterations; overfitting appears as a growing gap, with validation loss turning upward while training loss keeps falling.
5. **What is early stopping and why does it regularize?** Stop training when validation loss is lowest; gradient descent grows weights gradually from small values, so stopping early keeps them small.
6. **State the bias–variance decomposition.** Expected squared error = Bias² + Variance + σ² (irreducible noise).
7. **Which has high bias, a degree-1 or a degree-15 polynomial on curved data? Which has high variance?** Degree 1: high bias, low variance. Degree 15: low bias, high variance.
8. **Why do polynomial coefficients blow up at high degree?** Neighbouring powers are nearly collinear and raw powers span huge ranges, so the least-squares system is ill-conditioned; the fit uses huge cancelling weights to chase noise.
9. **Write the Ridge and Lasso objectives.** Ridge: $`\sum (y_i - \hat{y}_i)^2 + \lambda\sum w_j^2`$. Lasso: $`\sum (y_i - \hat{y}_i)^2 + \lambda\sum \lvert w_j\rvert`$.
10. **What is empirical vs structural risk minimization?** Minimising loss only vs minimising loss + complexity.
11. **What is λ called and what does it control? What happens at λ = 0 and λ → ∞?** Regularization strength, a hyperparameter; trade-off between fit and small weights. λ = 0: ordinary least squares. λ → ∞: all weights → 0, constant prediction.
12. **Why is the L2 penalty squared?** Removes the square root; easier derivative ($`2w`$); keeps the objective a smooth convex bowl with a closed-form solution.
13. **Why is convexity of the L2 penalty useful?** Convex + convex = convex, so Ridge has a single global minimum.
14. **Why does Lasso produce exact zeros?** The L1 penalty's slope stays at λ right up to zero (soft-thresholding); geometrically, the diamond-shaped constraint has corners on the axes.
15. **What is Elastic Net and when is it preferred?** L1 + L2 penalty; preferred with many correlated features, where Lasso alone picks one arbitrarily.
16. **Why must features be standardised before Ridge/Lasso?** The penalty treats all weights equally, but weight sizes depend on feature units.
17. **Why should the degree and λ not be chosen with the test set?** The test error would then be optimistically biased.
18. **Explain k-fold cross-validation.** Split training data into k folds; train on k−1, validate on the one left; repeat k times; average.
19. **In `GridSearchCV`, how is the alpha of a Ridge step inside `make_pipeline` named?** `"ridge__alpha"`.
20. **What regularization does scikit-learn's `LogisticRegression` use by default?** L2, with `C = 1.0` where `C = 1/λ`.
21. **Why are decision trees prone to overfitting?** Without a depth limit they keep splitting until each leaf holds one training point, memorising the training data.
22. **What does a negative test R² mean?** The model's predictions are worse than always predicting the mean of y.

---

## 23. 📝 Practice Problems

25 problems: 🟢 basic · 🟡 exam-standard · 🔴 advanced. Every number was checked in Python.

<details>
<summary><b>P1 🟢 (MCQ).</b> A model has training MSE 0.01 and test MSE 2.3. It is most likely (a) underfitting (b) overfitting (c) well fitted (d) suffering from too much regularization.</summary>

**(b) overfitting.** A tiny training error with a much larger test error is the classic gap. Underfitting and too much regularization would make the training error high too.

</details>

<details>
<summary><b>P2 🟢 (MCQ).</b> Which method can set some coefficients exactly to zero? (a) Ridge (b) Lasso (c) ordinary least squares (d) none of these.</summary>

**(b) Lasso.** Its L1 penalty soft-thresholds weights to exactly 0. Ridge only shrinks them; OLS does not shrink at all.

</details>

<details>
<summary><b>P3 🟢 (numerical).</b> y = (2, 4, 6, 8), ŷ = (3, 4, 5, 9). Find SSE, MSE and RMSE.</summary>

Residuals: 2 − 3 = −1, 4 − 4 = 0, 6 − 5 = 1, 8 − 9 = −1. Squares: 1, 0, 1, 1.

- SSE = 1 + 0 + 1 + 1 = **3**
- MSE = 3 / 4 = **0.75**
- RMSE = √0.75 = **0.866**

</details>

<details>
<summary><b>P4 🟢 (numerical).</b> What does <code>PolynomialFeatures(degree=4).fit_transform([[3]])</code> return? How many columns with <code>include_bias=False</code>?</summary>

Powers of 3 from 0 to 4: **[[1, 3, 9, 27, 81]]**. With `include_bias=False` the leading 1 is dropped: **4 columns** (3, 9, 27, 81).

</details>

<details>
<summary><b>P5 🟡 (numerical).</b> How many columns does <code>PolynomialFeatures(degree=2)</code> create from 3 features a, b, c? List them.</summary>

$`\binom{3 + 2}{2} = \binom{5}{2} = 10`$: **1, a, b, c, a², ab, ac, b², bc, c²**. (Bias 1 + 3 linear + 3 squares + 3 products = 10.)

</details>

<details>
<summary><b>P6 🟢 (short).</b> Why can the training error not be used to choose the polynomial degree?</summary>

A higher-degree model contains every lower-degree one, so its training error is always lower or equal. Training error would always pick the highest degree, which overfits. The degree must be chosen with data not used for training (validation set or cross-validation).

</details>

<details>
<summary><b>P7 🟡 (numerical).</b> Fit a least-squares line to (0, 1), (1, 3), (2, 4), (3, 8) and find its SSE. What is the SSE of a cubic through the same points?</summary>

1. $`\bar{x} = 1.5`$, $`\bar{y} = (1 + 3 + 4 + 8)/4 = 4`$.
2. $`S_{xy} = (-1.5)(-3) + (-0.5)(-1) + (0.5)(0) + (1.5)(4) = 4.5 + 0.5 + 0 + 6 = 11`$; $`S_{xx} = 5`$.
3. Slope = 11/5 = 2.2; intercept = 4 − 2.2 × 1.5 = 0.7. Line: ŷ = 0.7 + 2.2x.
4. Predictions 0.7, 2.9, 5.1, 7.3; residuals 0.3, 0.1, −1.1, 0.7; SSE = 0.09 + 0.01 + 1.21 + 0.49 = **1.8**.

A cubic has 4 weights and passes exactly through 4 points: **SSE = 0**. That says nothing about how well it predicts.

</details>

<details>
<summary><b>P8 🟡 (numerical).</b> One feature, no intercept: x = (1, 2), y = (2, 3). Find the least-squares weight and the Ridge weight for λ = 1 and λ = 5 (Ridge objective: SSE + λw²).</summary>

$`\sum x_i y_i = 2 + 6 = 8`$; $`\sum x_i^2 = 1 + 4 = 5`$.

- OLS: w = 8/5 = **1.6**
- λ = 1: w = 8/(5 + 1) = **1.3333**
- λ = 5: w = 8/(5 + 5) = **0.8**

Check: `Ridge(alpha=1, fit_intercept=False)` gives 1.3333; `alpha=5` gives 0.8.

</details>

<details>
<summary><b>P9 🟡 (numerical).</b> Same data as P8 with scikit-learn's Lasso objective SSE/(2n) + α|w|. Find w for α = 1 and α = 3. From which α is w exactly 0?</summary>

n = 2, so $`w = \max(0,\ \sum x_i y_i - n\alpha) / \sum x_i^2 = \max(0,\ 8 - 2\alpha)/5`$.

- α = 1: (8 − 2)/5 = **1.2**
- α = 3: (8 − 6)/5 = **0.4**
- w = 0 once 8 − 2α ≤ 0, i.e. **α ≥ 4** (= Σxy / n = 8/2).

</details>

<details>
<summary><b>P10 🟢 (numerical).</b> w = (1, −2, 2). Compute ‖w‖₁, ‖w‖₂ and the Ridge and Lasso penalties with λ = 0.1.</summary>

- ‖w‖₁ = 1 + 2 + 2 = **5**
- ‖w‖₂² = 1 + 4 + 4 = 9, ‖w‖₂ = **3**
- Ridge penalty λ‖w‖₂² = 0.1 × 9 = **0.9**
- Lasso penalty λ‖w‖₁ = 0.1 × 5 = **0.5**

</details>

<details>
<summary><b>P11 🟡 (numerical).</b> Five training sets give predictions 4.0, 4.4, 3.6, 4.2, 3.8 at a point whose true value is 4.5. The noise variance is 0.25. Find bias², variance and the expected squared error.</summary>

1. Mean = (4.0 + 4.4 + 3.6 + 4.2 + 3.8)/5 = 20/5 = 4.0.
2. Bias = 4.0 − 4.5 = −0.5; **bias² = 0.25**.
3. Deviations 0, 0.4, −0.4, 0.2, −0.2; squares 0, 0.16, 0.16, 0.04, 0.04; sum 0.40; **variance = 0.40/5 = 0.08**.
4. Expected error = 0.25 + 0.08 + 0.25 = **0.58**.

</details>

<details>
<summary><b>P12 🟡 (numerical).</b> 5-fold CV gives fold MSEs 0.20, 0.25, 0.15, 0.30, 0.10. What is the CV MSE? With 100 training rows, how many rows train and validate in each round? How many model fits does <code>GridSearchCV</code> with 10 alpha values and 5 folds perform in total?</summary>

- CV MSE = (0.20 + 0.25 + 0.15 + 0.30 + 0.10)/5 = 1.00/5 = **0.20**.
- Each round: **80 train, 20 validate**.
- Fits: 10 × 5 = 50 for scoring, **+ 1** final refit of the best alpha on all 100 rows = **51**.

</details>

<details>
<summary><b>P13 🟢 (MCQ).</b> As alpha in Ridge grows very large, the predictions (a) become wilder (b) approach the mean of the training y (c) pass through every training point (d) are unchanged.</summary>

**(b).** All weights are pushed to 0; the unpenalised intercept equals the training mean of y (with centred features), so the model predicts that mean everywhere: underfitting.

</details>

<details>
<summary><b>P14 🟡 (numerical).</b> A textbook plot labels three fits ln λ = −∞, ln λ = −18 and ln λ = 0. What are the λ values, and which fit is most and least regularized?</summary>

- ln λ = −∞ → λ = e^(−∞) = **0**: no regularization (pure least squares, may overfit).
- ln λ = −18 → λ = e^(−18) ≈ **1.52 × 10⁻⁸**: very light regularization.
- ln λ = 0 → λ = e⁰ = **1**: the strongest of the three, may underfit.

</details>

<details>
<summary><b>P15 🟡 (short).</b> Why must features be standardised before Ridge or Lasso, and why must the scaler sit inside the pipeline?</summary>

The penalty adds up weights directly, but a weight's size depends on its feature's units (metres vs centimetres changes the weight by 100×), so without standardising, features are penalised unequally for no real reason. The scaler sits inside the pipeline so that during CV it is fitted on each training fold only; fitting it on all data first leaks information from the validation/test rows.

</details>

<details>
<summary><b>P16 🔴 (derivation).</b> Derive the one-feature Ridge solution w = Σxᵢyᵢ / (Σxᵢ² + λ) for the model ŷ = wx.</summary>

$`J(w) = \sum_i (y_i - w x_i)^2 + \lambda w^2`$.

$`J'(w) = \sum_i 2(y_i - w x_i)(-x_i) + 2\lambda w = -2\sum x_i y_i + 2w\sum x_i^2 + 2\lambda w`$.

Set to 0: $`w\left(\sum x_i^2 + \lambda\right) = \sum x_i y_i`$, so $`w = \sum x_i y_i / (\sum x_i^2 + \lambda)`$. $`J''(w) = 2(\sum x_i^2 + \lambda) > 0`$, so this is a minimum.

</details>

<details>
<summary><b>P17 🔴 (derivation).</b> For scikit-learn's Lasso objective (1/2n)Σ(yᵢ − wxᵢ)² + α|w| with Σxᵢyᵢ > 0, show the solution is w = max(0, Σxᵢyᵢ − nα)/Σxᵢ².</summary>

For w > 0, |w| = w and the derivative is $`-\frac{1}{n}\sum x_i(y_i - w x_i) + \alpha = 0`$, giving $`w = (\sum x_i y_i - n\alpha)/\sum x_i^2`$. This is valid only if it is positive, i.e. $`\alpha < \sum x_i y_i / n`$.

If $`\alpha \ge \sum x_i y_i / n`$: for every w > 0 the derivative is $`\frac{1}{n}(w\sum x_i^2 - \sum x_i y_i) + \alpha > 0`$ (the objective rises as w moves right from 0), and for w < 0 the objective is even larger because both the loss and the penalty increase. So the minimum is at the corner, w = 0. Together: $`w = \max(0, \sum x_i y_i - n\alpha)/\sum x_i^2`$.

</details>

<details>
<summary><b>P18 🟡 (coding).</b> Write a function that, for a list of degrees, fits polynomial models on a training set and returns a DataFrame of training SSE and test SSE.</summary>

```python
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression

def sse_by_degree(X_tr, y_tr, X_te, y_te, degrees):
    rows = []
    for d in degrees:
        m = make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False),
                          StandardScaler(), LinearRegression()).fit(X_tr, y_tr)
        rows.append({"degree": d,
                     "train SSE": np.sum((y_tr - m.predict(X_tr)) ** 2),
                     "test SSE": np.sum((y_te - m.predict(X_te)) ** 2)})
    return pd.DataFrame(rows).set_index("degree")
```

On the running example (19 training points, 500 test points) `sse_by_degree(X, y, X_test, y_test, [1, 3, 15])` gives train SSE 5.7769, 2.6371, 0.0386 and test SSE 152.75, 55.43, 2744.84.

</details>

<details>
<summary><b>P19 🟡 (coding).</b> Write a <code>GridSearchCV</code> that tunes Lasso's alpha over 10⁻⁵ … 10⁻¹ (9 values) for a degree-15 polynomial pipeline with 5-fold CV, and prints the number of non-zero weights of the best model.</summary>

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, KFold

pipe = make_pipeline(StandardScaler(), PolynomialFeatures(15, include_bias=False),
                     StandardScaler(), Lasso(max_iter=200_000))
gs = GridSearchCV(pipe, {"lasso__alpha": np.logspace(-5, -1, 9)},
                  cv=KFold(5, shuffle=True, random_state=0),
                  scoring="neg_mean_squared_error")
# gs.fit(X_train, y_train)
# print(gs.best_params_, int(np.sum(gs.best_estimator_[-1].coef_ != 0)))
```

The key points: the step is named `lasso` by `make_pipeline`, so the grid key is `"lasso__alpha"`; `max_iter` is raised because small alphas converge slowly; error scores are negated. On the 135-point training set of §19 this picks alpha ≈ 0.00032 with 8 of 15 weights non-zero.

</details>

<details>
<summary><b>P20 🟢 (short).</b> List three signs of underfitting and two remedies.</summary>

Signs: training error high; test error about as high as training error; residuals show a pattern (e.g. positive at the ends, negative in the middle); the curve is visibly too stiff. Remedies: a more flexible model (higher degree, more features), less regularization (smaller λ), training longer.

</details>

<details>
<summary><b>P21 🟡 (numerical).</b> <code>ElasticNet(alpha=0.2, l1_ratio=0.25)</code>. What are the effective L1 strength and L2 coefficient in its objective?</summary>

L1 strength $`\alpha\rho = 0.2 \times 0.25 =`$ **0.05**. L2 coefficient $`\alpha(1 - \rho)/2 = 0.2 \times 0.75 / 2 =`$ **0.075** (multiplying $`\lVert \mathbf{w} \rVert_2^2`$, with the loss written as SSE/(2n)).

</details>

<details>
<summary><b>P22 🔴 (short).</b> You have 12 data points with distinct x. What is the lowest polynomial degree that is guaranteed to give training SSE = 0? Why is that model useless?</summary>

**Degree 11** (12 weights for 12 equations). It interpolates every point, noise included, so it has maximal variance: between and beyond the points it oscillates and its predictions on new data are typically terrible (§6.2).

</details>

<details>
<summary><b>P23 🟡 (table reading).</b> Validation MSE by degree: 1 → 0.41, 2 → 0.39, 3 → 0.12, 4 → 0.13, 6 → 0.18, 10 → 1.9. Training MSE falls from 0.40 to 0.01. Which degree would you choose and how would you describe degrees 1 and 10?</summary>

Choose **degree 3** (lowest validation MSE, 0.12). Degree 4 is almost as good; if in doubt prefer the simpler model. Degree 1: underfitting (training and validation errors both high and close). Degree 10: overfitting (training error tiny, validation error 1.9).

</details>

<details>
<summary><b>P24 🟡 (generalization curve).</b> During training, validation loss is 0.50, 0.31, 0.24, 0.22, 0.23, 0.27 after epochs 10, 20, 30, 40, 50, 60, while training loss keeps falling. When should training stop and what is this technique called?</summary>

At **epoch 40** (lowest validation loss, 0.22). After that validation loss rises while training loss falls: the model has started fitting noise. Stopping there (and keeping the epoch-40 weights) is **early stopping**.

</details>

<details>
<summary><b>P25 🔴 (numerical).</b> Test values y = (1, 2, 3) and predictions ŷ = (3, 0, 5). Compute R². What does the sign mean?</summary>

SSE = (1 − 3)² + (2 − 0)² + (3 − 5)² = 4 + 4 + 4 = 12. Mean of y = 2; SST = 1 + 0 + 1 = 2. R² = 1 − 12/2 = **−5**. Negative R² means the model is worse than predicting the mean (2) for every point, as degree 15 was on the running example (test R² = −17.98).

</details>

---

## 24. 🧾 Cheat Sheet

| Task | Code |
|---|---|
| degrees → radians | `x = np.radians(np.arange(60, 361))` |
| normal noise (mean m, std s) | `rng = np.random.default_rng(seed); rng.normal(m, s, size=n)` |
| 1-D array → feature table | `X = x.reshape(-1, 1)` |
| power columns | `PolynomialFeatures(degree=d, include_bias=False).fit_transform(X)` |
| feature names | `pf.get_feature_names_out(["a", "b"])` |
| polynomial model | `make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression())` |
| quick polynomial fit (NumPy) | `w = np.polyfit(x, y, d); np.polyval(w, x_new)` |
| train/test split | `train_test_split(X, y, test_size=0.25, random_state=0)` |
| weights of last step | `model[-1].coef_`, `model[-1].intercept_`, or `model.named_steps["linearregression"].coef_` |
| SSE | `np.sum((y - model.predict(X)) ** 2)` |
| MSE, R² | `mean_squared_error(y, p)`, `r2_score(y, p)` |
| Ridge / Lasso / Elastic Net | `Ridge(alpha=a)`, `Lasso(alpha=a, max_iter=100_000)`, `ElasticNet(alpha=a, l1_ratio=r)` |
| count selected features | `np.sum(model[-1].coef_ != 0)` |
| k-fold CV | `cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=0), scoring="neg_mean_squared_error")` |
| repeated k-fold | `RepeatedKFold(n_splits=5, n_repeats=20, random_state=0)` |
| tune alpha | `GridSearchCV(pipe, {"ridge__alpha": np.logspace(-6, 3, 37)}, cv=cv, scoring="neg_mean_squared_error")` |
| tune degree and alpha | `{"polynomialfeatures__degree": range(1, 16), "ridge__alpha": [...]}` |
| built-in CV | `RidgeCV(alphas=...)`, `LassoCV(cv=5)`; result in `.alpha_` |
| best model | `gs.best_params_`, `-gs.best_score_`, `gs.best_estimator_` |
| condition number | `np.linalg.cond(A)` |
| norms | `np.linalg.norm(w)` (L2), `np.linalg.norm(w, 1)` (L1) |
| plot train vs test error | `plt.semilogy(degrees, train_mse); plt.semilogy(degrees, test_mse)` |
| log-scale alpha axis | `plt.semilogx(alphas, errors)` or `plt.loglog(...)` |

**Formulas**

| Quantity | Formula |
|---|---|
| Polynomial model | $`\hat{y} = w_0 + w_1 x + w_2 x^2 + \dots + w_d x^d`$ |
| SSE, MSE, RMSE | $`\sum (y_i - \hat{y}_i)^2`$, SSE/n, √MSE |
| R² | $`1 - \text{SSE}/\text{SST}`$, $`\text{SST} = \sum (y_i - \bar{y})^2`$ |
| Regularized objective | $`L(\mathbf{w}) + \lambda R(\mathbf{w})`$ |
| L2 norm, L1 norm | $`\lVert \mathbf{w} \rVert_2 = \sqrt{\sum w_j^2}`$, $`\lVert \mathbf{w} \rVert_1 = \sum \lvert w_j \rvert`$ |
| Ridge | $`\text{SSE} + \lambda \sum w_j^2`$ (scikit-learn: same, λ = `alpha`) |
| Lasso (scikit-learn) | $`\frac{1}{2n}\text{SSE} + \alpha \sum \lvert w_j \rvert`$ |
| Elastic Net (scikit-learn) | $`\frac{1}{2n}\text{SSE} + \alpha\rho \lVert \mathbf{w} \rVert_1 + \frac{\alpha(1-\rho)}{2}\lVert \mathbf{w} \rVert_2^2`$ |
| 1-feature Ridge | $`w = \sum x_i y_i / (\sum x_i^2 + \lambda)`$ |
| 1-feature Lasso (scikit-learn) | $`w = \max(0, \sum x_i y_i - n\alpha) / \sum x_i^2`$ (when Σxy > 0) |
| Ridge, many features | $`(X^\top X + \lambda I)^{-1} X^\top \mathbf{y}`$ |
| Bias–variance | $`E[(y_0 - \hat{f}(x_0))^2] = \text{Bias}^2 + \text{Variance} + \sigma^2`$ |
| Logistic regression | `C` = 1/λ |
| Interpolation | n distinct points → degree n − 1 fits exactly |

---

## 25. 📚 Go Deeper

- [Google Machine Learning Crash Course: Overfitting](https://developers.google.com/machine-learning/crash-course/overfitting/overfitting) and [L2 regularization](https://developers.google.com/machine-learning/crash-course/overfitting/regularization): short, illustrated lessons on generalization curves and the loss + complexity idea.
- [scikit-learn: Underfitting vs. Overfitting](https://scikit-learn.org/stable/auto_examples/model_selection/plot_underfitting_overfitting.html): polynomial degrees 1, 4 and 15 on a cosine curve, with CV scores.
- [scikit-learn user guide: Linear models](https://scikit-learn.org/stable/modules/linear_model.html): exact objectives of `Ridge`, `Lasso`, `ElasticNet`, `RidgeCV`, `LassoCV`.
- [scikit-learn: Plot Ridge coefficients as a function of the regularization](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ridge_path.html): coefficient paths on an ill-conditioned problem.
- [scikit-learn user guide: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) and [Validation curves](https://scikit-learn.org/stable/modules/learning_curve.html).
- [scikit-learn API: PolynomialFeatures](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html) and [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html).
- [MLU-Explain: The Bias Variance Tradeoff](https://mlu-explain.github.io/bias-variance/): interactive visual essay.
- StatQuest videos: [Bias and Variance](https://www.youtube.com/watch?v=EuBBz3bI-aA), [Cross Validation](https://www.youtube.com/watch?v=fSytzGwwBVw), [Ridge (L2) Regression](https://www.youtube.com/watch?v=Q81RR3yKn30), [Lasso (L1) Regression](https://www.youtube.com/watch?v=NGf0voTMlcs), [Elastic Net Regression](https://www.youtube.com/watch?v=1dKRdX9bfIo).
- James, Witten, Hastie, Tibshirani & Taylor, [*An Introduction to Statistical Learning*](https://www.statlearning.com/) (free PDF): chapter 2 (bias–variance), chapter 5 (cross-validation), chapter 6 (Ridge and Lasso).
- Bishop, [*Pattern Recognition and Machine Learning*](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/) (free PDF), §1.1: the classic polynomial curve-fitting example, with the $`E_{\text{RMS}}`$ plots and the coefficient table under regularization.

---

## Appendix: Errors in the Class Material

- **"Underfitting happens when we have very less amount of data to build an accurate model."** Too little data is a cause of **overfitting**, not underfitting: with few points, a flexible model can memorise them (§6.2). Underfitting comes from a model that is too simple for the pattern (or too strongly regularized, or trained too briefly), whatever the amount of data.
- **"Regularization is a technique used to reduce the errors by fitting the function appropriately on the given training set."** Regularization does not reduce the error on the training set; it **increases** it slightly (§12.2, §16.2). What it reduces is the error on new, unseen data, by lowering the model's variance.
- **"minimize(Loss(Data|Model)+complexity(model)"** is missing its closing parenthesis: minimize(Loss(Data|Model) + complexity(Model)).

---

⬅️ **Previous:** [06 · Linear Regression and Gradient Descent](06-Linear-Regression-and-Gradient-Descent.md) · 🏠 [DS Lab notes index](README.md) · **Next:** [08 · Hypothesis Testing: Normality, Z, t and ANOVA](08-Hypothesis-Testing-Normality-Z-t-ANOVA.md) ➡️
