"""Figures for Note 09 (Time-series trend analysis). Writes ../images/09_*.png.

Run:  python3 figures_09.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.seasonal import seasonal_decompose

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "images")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, RED, PURPLE, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b", "#7b4fc9", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=130)
    plt.close(fig)


# Running example: 48 months of sales = trend + yearly season + noise
rng = np.random.default_rng(42)
idx = pd.date_range("2021-01-01", periods=48, freq="MS")
t = np.arange(48)
sales = pd.Series((200 + 3 * t + 25 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 8, 48)).round(1), index=idx)
model = LinearRegression().fit(t.reshape(-1, 1), sales.values)
trend_fit = model.predict(t.reshape(-1, 1))

# 1. The four components and their sum
r = np.random.default_rng(5)
n = 120
tt = np.arange(n)
comp = {
    "Trend: slow long-term rise": 100 + 0.5 * tt,
    "Seasonality: repeats every 12 months": 10 * np.sin(2 * np.pi * tt / 12),
    "Cycle: irregular multi-year swings": 12 * np.sin(2 * np.pi * tt / 45) * (1 + 0.3 * np.sin(tt / 17)),
    "Noise: random, no pattern": r.normal(0, 3, n),
}
fig, axes = plt.subplots(5, 1, figsize=(9, 9.5), sharex=True)
colors = [BLUE, ORANGE, PURPLE, MUTED]
for ax, (name, v), c in zip(axes, comp.items(), colors):
    ax.plot(tt, v, color=c, lw=1.6)
    ax.set_title(name, fontsize=10, loc="left")
total = sum(comp.values())
axes[4].plot(tt, total, color=INK, lw=1.4)
axes[4].set_title("Observed series = trend + seasonality + cycle + noise", fontsize=10, loc="left")
axes[4].set_xlabel("month")
save(fig, "09_components.png")

# 2. Line plot of the running example
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(sales.index, sales.values, marker="o", ms=3.5, color=BLUE)
ax.set_title("Monthly sales, Jan 2021 to Dec 2024")
ax.set_xlabel("month")
ax.set_ylabel("sales (units)")
ax.grid(alpha=0.3)
save(fig, "09_line_plot.png")

# 3. Linear trend and a 6-month forecast
fut_idx = pd.date_range("2025-01-01", periods=6, freq="MS")
fut = model.predict(np.arange(48, 54).reshape(-1, 1))
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(sales.index, sales.values, color=BLUE, label="actual sales")
ax.plot(sales.index, trend_fit, color=RED, lw=2, label=f"linear trend: {model.intercept_:.1f} + {model.coef_[0]:.2f} t")
ax.plot(fut_idx, fut, color=RED, lw=2, ls="--", marker="o", ms=4, label="trend forecast (next 6 months)")
ax.set_xlabel("month")
ax.set_ylabel("sales (units)")
ax.set_title("Fitting a straight-line trend with t = 0, 1, 2, …")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
save(fig, "09_linear_trend_forecast.png")

# 4. A spurious trend from pure seasonality
r0 = np.random.default_rng(0)
t24 = np.arange(24)
s24 = 200 + 20 * np.sin(2 * np.pi * t24 / 12) + r0.normal(0, 8, 24)
p = np.polyfit(t24, s24, 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
axes[0].plot(t24, s24, color=BLUE, marker="o", ms=3.5, label="sales (no real trend)")
axes[0].plot(t24, np.polyval(p, t24), color=RED, lw=2, label=f"fitted line, slope {p[0]:.2f} per month")
axes[0].axhline(200, color=MUTED, ls=":", lw=1, label="true level (flat)")
axes[0].set_xlabel("month index t")
axes[0].set_ylabel("sales")
axes[0].set_title("Pure seasonality + noise, 24 months")
axes[0].legend(fontsize=8.5, loc="lower left")
ks = [1, 2, 5, 10]
slopes = [np.polyfit(np.arange(12 * k), 200 + 20 * np.sin(2 * np.pi * np.arange(12 * k) / 12), 1)[0] for k in ks]
axes[1].bar([str(k) for k in ks], slopes, color=ORANGE)
for i, s in enumerate(slopes):
    axes[1].text(i, s - 0.12, f"{s:.2f}", ha="center", va="top", fontsize=9)
axes[1].axhline(0, color=MUTED, lw=1)
axes[1].set_ylim(-3.8, 0.4)
axes[1].set_xlabel("number of full yearly cycles in the data")
axes[1].set_ylabel("fitted slope (true slope = 0)")
axes[1].set_title("The false slope shrinks with more cycles")
save(fig, "09_spurious_trend.png")

# 5. Moving averages vs the linear trend
ma3 = sales.rolling(3).mean()
ma2x12 = sales.rolling(12, center=True).mean().rolling(2).mean().shift(-1)
fig, ax = plt.subplots(figsize=(9, 3.9))
ax.plot(sales.index, sales.values, color=MUTED, lw=1, alpha=0.8, label="actual sales")
ax.plot(sales.index, ma3, color=AQUA, lw=1.8, label="3-month trailing moving average")
ax.plot(sales.index, ma2x12, color=PURPLE, lw=2.4, label="2×12 centred moving average")
ax.plot(sales.index, trend_fit, color=RED, lw=1.5, ls="--", label="linear trend")
ax.set_xlabel("month")
ax.set_ylabel("sales (units)")
ax.set_title("Smoothing: short windows follow the wiggles, a 12-month window removes the season")
ax.legend(fontsize=8.5)
ax.grid(alpha=0.3)
save(fig, "09_moving_averages.png")

# 6. Classical decomposition
dec = seasonal_decompose(sales, model="additive", period=12)
fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
for ax, (name, v, c) in zip(axes, [("Observed", dec.observed, BLUE), ("Trend (2×12 moving average)", dec.trend, RED),
                                  ("Seasonal (same 12 numbers every year)", dec.seasonal, ORANGE),
                                  ("Residual (what is left)", dec.resid, MUTED)]):
    if name.startswith("Residual"):
        ax.scatter(v.index, v.values, s=10, color=c)
        ax.axhline(0, color=MUTED, lw=1)
    else:
        ax.plot(v.index, v.values, color=c)
    ax.set_title(name, fontsize=10, loc="left")
axes[-1].set_xlabel("month")
save(fig, "09_decomposition.png")

# 7. Anomaly detection with residuals
anom = sales.copy()
anom.iloc[30] -= 60          # a supply problem in July 2023
d2 = seasonal_decompose(anom, model="additive", period=12)
resid = d2.resid
thr = 3 * resid.std()
flag = resid.abs() > thr
fig, axes = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True)
axes[0].plot(anom.index, anom.values, color=BLUE, marker="o", ms=3)
axes[0].scatter(anom.index[flag.values], anom[flag.values], s=120, facecolors="none", edgecolors=RED, lw=2, label="flagged")
axes[0].set_title("Sales with one bad month", fontsize=10, loc="left")
axes[0].legend(fontsize=9)
axes[1].scatter(resid.index, resid.values, s=12, color=MUTED)
axes[1].axhline(thr, color=RED, ls="--", lw=1)
axes[1].axhline(-thr, color=RED, ls="--", lw=1, label="±3 standard deviations")
axes[1].scatter(resid.index[flag.values], resid[flag.values], s=60, color=RED)
axes[1].set_title("Residual after removing trend and season", fontsize=10, loc="left")
axes[1].legend(fontsize=9)
axes[1].set_xlabel("month")
save(fig, "09_anomaly_residuals.png")
print("done", flag.sum(), resid[flag].round(1).to_dict(), round(thr, 2))
