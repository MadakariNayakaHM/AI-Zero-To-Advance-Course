# Data Analytics Laboratory

> Department of Data Science & AI · IIIT Dharwad · Semester 1 · Lab course
>
> **Tools:** Python, NumPy, SciPy, Matplotlib, Pandas, Statsmodels, Seaborn, Plotly, Bokeh

## Notes

| # | Topic | Manual | Notebook |
|:-:|:--|:--|:--|
| 01 | [NumPy Foundations](01-NumPy-Foundations.md) | Experiment 3 (NumPy part) | [deep dive](code/01_numpy_deep_dive.ipynb) |
| 02 | [Pandas DataFrames & Data Cleaning](02-Pandas-DataFrames-and-Data-Cleaning.md) | Experiment 3 (Pandas part) | [deep dive](code/02_pandas_deep_dive.ipynb) |
| 03 | [Feature Engineering (Titanic)](03-Feature-Engineering.md) | Experiment 4 | [deep dive](code/03_feature_engineering_deep_dive.ipynb) |
| 04 | [Data Visualization: Matplotlib, Seaborn & Plotly](04-Data-Visualization.md) | Experiment 5 · Assignment 5 | [deep dive](code/04_data_visualization_deep_dive.ipynb) |
| 05 | [Descriptive Statistics: Frequency Distributions, Averages, Variability, Normal Curve, Correlation](05-Descriptive-Statistics.md) | Experiment 6 | [deep dive](code/05_descriptive_statistics_deep_dive.ipynb) |
| 06 | [Linear Regression & Gradient Descent](06-Linear-Regression-and-Gradient-Descent.md) | Experiments 8, 10 · Assignment 6 | [deep dive](code/06_linear_regression_deep_dive.ipynb) |
| 07 | [Overfitting, Polynomial Regression & Regularization](07-Overfitting-Polynomial-Regression-and-Regularization.md) | Experiment 10 · Assignments 7–8 | [deep dive](code/07_overfitting_regularization_deep_dive.ipynb) |
| 08 | [Hypothesis Testing: Normality, Z-test, t-tests, ANOVA](08-Hypothesis-Testing-Normality-Z-t-ANOVA.md) | Experiment 7 · Assignment 9 | [deep dive](code/08_hypothesis_testing_deep_dive.ipynb) |
| 09 | [Time-Series Trend Analysis](09-Time-Series-Trend-Analysis.md) | Experiment 11 | [deep dive](code/09_time_series_trend_deep_dive.ipynb) |

Each note can be studied on its own, without the manual or the session slides: intuition first, every symbol defined, worked examples with every step, runnable Python, then practice problems with full solutions and a cheat sheet. Errors found in the class material are listed once, in an appendix at the end of each note.

**Class examples notebook:** [Lab 1, NumPy](code/lab1_numpy_class.ipynb) runs every NumPy snippet from the manual with an explanation of each.

## Experiment plan (from the lab manual)

| # | Experiment | Status |
|:-:|:--|:--|
| 01 | Installation and core use of a multi-node Hadoop cluster | not yet covered |
| 02 | Installation and introductory use of a multi-node Spark cluster | not yet covered |
| 03 | Working with Pandas DataFrames (and NumPy arrays) | ✅ Notes 01–02 |
| 04 | Feature engineering (Titanic: new features, encoding, scaling, train/test split) | ✅ Note 03 |
| 05 | Plots with Matplotlib, Seaborn and Plotly | ✅ Note 04 |
| 06 | Frequency distributions, averages, variability, normal curves, correlation | ✅ Note 05 |
| 07 | Normality test, Z-test, T-test and ANOVA | ✅ Note 08 |
| 08 | Supervised learning: regression | ✅ Note 06 |
| 09 | Supervised learning: classification | coming up |
| 10 | Building and validating linear and regression models | ✅ Notes 06–07 |
| 11 | Time-series trend analysis | ✅ Note 09 |

The manual has write-ups for experiments 1–8; 9–11 are listed only by title.

## How the topics connect

```mermaid
flowchart LR
    N[NumPy arrays<br/>Note 01] --> P[Pandas DataFrames<br/>& cleaning, Note 02]
    P --> F[Feature engineering<br/>Note 03, Exp 4]
    P --> V[Visualisation<br/>Note 04]
    P --> S[Descriptive stats<br/>Note 05]
    S --> H[Hypothesis tests<br/>Note 08]
    F --> R[Linear regression & GD<br/>Note 06]
    R --> O[Overfitting &<br/>regularization, Note 07]
    R --> T[Time-series trends<br/>Note 09]
```

## References

McKinney, [*Python for Data Analysis*, 3rd ed.](https://wesmckinney.com/book/) (free online, by the creator of Pandas) · VanderPlas, [*Python Data Science Handbook*](https://jakevdp.github.io/PythonDataScienceHandbook/) (free online) · [NumPy user guide](https://numpy.org/doc/stable/user/) · [Pandas user guide](https://pandas.pydata.org/docs/user_guide/)
