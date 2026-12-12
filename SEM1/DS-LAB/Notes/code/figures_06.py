"""Figures for Note 06 (Linear regression and gradient descent). Writes ../images/06_*.png.

Run:  python3 figures_06.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "images")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, RED, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=130)
    plt.close(fig)


# Running example: hours studied (x) and marks out of 10 (y)
x = np.array([1, 2, 3, 4, 5.0])
y = np.array([2, 4, 5, 4, 5.0])
b1 = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()   # 0.6
b0 = y.mean() - b1 * x.mean()                                                 # 2.2
X = np.c_[np.ones(5), x]

# 1. Scatter, least-squares line and residuals
fig, ax = plt.subplots(figsize=(6.4, 4.4))
xx = np.linspace(0.5, 5.5, 50)
ax.plot(xx, b0 + b1 * xx, color=BLUE, lw=2, label=r"best line  $\hat{y} = 2.2 + 0.6x$")
for xi, yi in zip(x, y):
    yh = b0 + b1 * xi
    ax.plot([xi, xi], [yi, yh], color=ORANGE, lw=2)
    ax.annotate(f"e = {yi - yh:+.1f}", (xi + 0.07, (yi + yh) / 2), color=ORANGE, fontsize=9)
ax.scatter(x, y, s=60, color=INK, zorder=3, label="data points")
ax.plot([], [], color=ORANGE, lw=2, label="residual e = y − ŷ")
ax.set_xlabel("hours studied, x")
ax.set_ylabel("marks (out of 10), y")
ax.set_title("Least squares: keep the squared gaps small")
ax.legend(loc="lower right", fontsize=9)
save(fig, "06_least_squares_residuals.png")

# 2. Cost surface (MSE) with the gradient-descent path
def J(t0, t1):
    return ((t0 + t1 * x[:, None, None] - y[:, None, None]) ** 2).mean(axis=0)

T0, T1 = np.meshgrid(np.linspace(-1, 5, 300), np.linspace(-0.4, 1.6, 300))
Z = J(T0, T1)
th = np.zeros(2)
path = [th.copy()]
for _ in range(400):
    th = th - 0.05 * (2 / 5) * X.T @ (X @ th - y)
    path.append(th.copy())
path = np.array(path)
fig, ax = plt.subplots(figsize=(6.6, 4.6))
cs = ax.contour(T0, T1, Z, levels=[0.5, 0.6, 0.8, 1.2, 2, 3, 5, 8, 12, 18], colors=MUTED, linewidths=0.8)
ax.clabel(cs, fontsize=8)
ax.plot(path[:, 0], path[:, 1], ".-", color=BLUE, ms=3, lw=1, label="gradient descent, α = 0.05")
ax.scatter([b0], [b1], marker="*", s=220, color=ORANGE, zorder=4, label="minimum (2.2, 0.6)")
ax.scatter([0], [0], s=40, color=INK, zorder=4, label="start (0, 0)")
ax.set_xlabel(r"intercept $\theta_0$")
ax.set_ylabel(r"slope $\theta_1$")
ax.set_title("Contours of J(θ) = MSE: a long, narrow bowl")
ax.legend(fontsize=9, loc="lower left")
save(fig, "06_cost_contours_gd_path.png")

# 3. Learning rates
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for a, c in [(0.01, AQUA), (0.05, BLUE), (0.08, ORANGE)]:
    th = np.zeros(2)
    h = []
    for _ in range(300):
        th = th - a * (2 / 5) * X.T @ (X @ th - y)
        h.append(((X @ th - y) ** 2).mean())
    axes[0].plot(range(1, 301), h, color=c, label=f"α = {a}")
axes[0].axhline(0.48, color=MUTED, ls="--", lw=1)
axes[0].text(200, 0.52, "minimum MSE = 0.48", color=MUTED, fontsize=9)
axes[0].set_ylim(0.3, 2.0)
axes[0].set_xlabel("iteration")
axes[0].set_ylabel("MSE")
axes[0].set_title("Small enough α: cost goes down")
axes[0].legend()
th = np.zeros(2)
h = []
for _ in range(40):
    th = th - 0.09 * (2 / 5) * X.T @ (X @ th - y)
    h.append(((X @ th - y) ** 2).mean())
axes[1].semilogy(range(1, 41), h, color=RED, label="α = 0.09")
axes[1].set_xlabel("iteration")
axes[1].set_ylabel("MSE (log scale)")
axes[1].set_title("Too large α (> 0.0845): cost explodes")
axes[1].legend()
save(fig, "06_learning_rates.png")

# 4. Polynomial fits of degree M = 0, 1, 3, 9 to 10 noisy points of sin(2πx)
rng = np.random.default_rng(3)
xp = np.linspace(0, 1, 10)
tp = np.sin(2 * np.pi * xp) + rng.normal(0, 0.3, 10)
xt = rng.uniform(0, 1, 100)
tt = np.sin(2 * np.pi * xt) + rng.normal(0, 0.3, 100)
grid = np.linspace(0, 1, 400)
fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
for ax, M in zip(axes, [0, 1, 3, 9]):
    w = np.linalg.lstsq(np.vander(xp, M + 1, increasing=True), tp, rcond=None)[0]
    ax.plot(grid, np.sin(2 * np.pi * grid), color=AQUA, lw=2, label="true curve")
    ax.plot(grid, np.vander(grid, M + 1, increasing=True) @ w, color=RED, lw=2, label="fitted polynomial")
    ax.scatter(xp, tp, facecolors="none", edgecolors=BLUE, s=45, lw=1.5, label="training points")
    ax.set_ylim(-1.6, 1.6)
    ax.set_title(f"degree M = {M}")
    ax.set_xlabel("x")
axes[0].set_ylabel("t")
axes[0].legend(fontsize=8, loc="lower left")
save(fig, "06_polynomial_degrees.png")

# 5. Train and test RMS error against the degree
tr, te = [], []
for M in range(10):
    w = np.linalg.lstsq(np.vander(xp, M + 1, increasing=True), tp, rcond=None)[0]
    tr.append(np.sqrt(np.mean((np.vander(xp, M + 1, increasing=True) @ w - tp) ** 2)))
    te.append(np.sqrt(np.mean((np.vander(xt, M + 1, increasing=True) @ w - tt) ** 2)))
fig, ax = plt.subplots(figsize=(6, 3.9))
ax.plot(range(10), tr, "o-", color=BLUE, label="training (10 points)")
ax.plot(range(10), te, "o-", color=RED, label="test (100 new points)")
ax.set_xlabel("polynomial degree M")
ax.set_ylabel(r"$E_{RMS}$")
ax.set_title("Training error keeps falling; test error turns back up")
ax.legend()
save(fig, "06_train_test_rms.png")

# 6. Probabilistic view: Gaussian noise around the line
fig, ax = plt.subplots(figsize=(6.6, 4.4))
ax.plot(xx, b0 + b1 * xx, color=BLUE, lw=2, label=r"mean $\theta^\top x = 2.2 + 0.6x$")
sigma = np.sqrt(2.4 / 5)
for xi in x:
    mu = b0 + b1 * xi
    ys = np.linspace(mu - 3 * sigma, mu + 3 * sigma, 100)
    dens = stats.norm.pdf(ys, mu, sigma)
    ax.plot(xi + 0.55 * dens / dens.max(), ys, color=AQUA, lw=1.5)
    ax.plot([xi, xi], [mu - 3 * sigma, mu + 3 * sigma], color=AQUA, lw=0.6, ls=":")
ax.scatter(x, y, s=60, color=INK, zorder=3, label="observed y")
ax.plot([], [], color=AQUA, label=r"density of y given x: N(θᵀx, σ²)")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Each y is the line's value plus Gaussian noise")
ax.legend(fontsize=9, loc="lower right")
save(fig, "06_gaussian_noise_model.png")

# 7. Residual plots: good model vs wrong model
rng = np.random.default_rng(11)
xr = np.linspace(0, 10, 80)
y_lin = 3 + 2 * xr + rng.normal(0, 2, 80)
y_cur = 3 + 0.5 * xr ** 2 + rng.normal(0, 2, 80)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
for ax, yy, title in [(axes[0], y_lin, "straight-line data: random band (good)"),
                      (axes[1], y_cur, "curved data: U-shaped pattern (bad)")]:
    p = np.polyfit(xr, yy, 1)
    ax.scatter(np.polyval(p, xr), yy - np.polyval(p, xr), s=14, color=BLUE)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlabel("fitted value ŷ")
    ax.set_ylabel("residual y − ŷ")
    ax.set_title(title, fontsize=10)
save(fig, "06_residual_plots.png")
print("done")
