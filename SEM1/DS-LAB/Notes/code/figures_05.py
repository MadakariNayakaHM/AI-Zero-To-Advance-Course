"""Figures for Note 05 (Descriptive statistics). Writes ../images/05_*.png.

Run:  python3 figures_05.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "images")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, PURPLE, RED, INK, MUTED, GRID = (
    "#2a78d6", "#eb6834", "#1baf7a", "#7b5cd6", "#d63c3c", "#0b0b0b", "#52514e", "#ecebe8")
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=130)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- 1. four frequency graphs
# Test scores of 60 students, grouped into five classes of width 20
edges = np.array([0, 20, 40, 60, 80, 100])
freq = np.array([6, 12, 22, 15, 5])
mids = (edges[:-1] + edges[1:]) / 2
labels = ["0–20", "20–40", "40–60", "60–80", "80–100"]

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
a = ax[0, 0]
a.bar(edges[:-1], freq, width=20, align="edge", color=BLUE, edgecolor="white")
a.set_title("Histogram (bars touch: continuous scale)")
a.set_xlabel("test score"); a.set_ylabel("frequency (students)"); a.set_xticks(edges)
a = ax[0, 1]
cats = ["Bus", "Bike", "Walk", "Car", "Metro"]
counts = [18, 14, 9, 6, 13]
a.bar(cats, counts, width=0.6, color=ORANGE)
a.set_title("Bar graph (gaps: separate categories)")
a.set_xlabel("how students travel to college"); a.set_ylabel("frequency (students)")
a = ax[1, 0]
px = np.r_[-10, mids, 110]
py = np.r_[0, freq, 0]
a.bar(edges[:-1], freq, width=20, align="edge", color=BLUE, alpha=0.18, edgecolor="white")
a.plot(px, py, "-o", color=BLUE, lw=2)
for xm, fm in zip(mids, freq):
    a.annotate(f"({xm:.0f}, {fm})", (xm, fm), textcoords="offset points", xytext=(0, 7),
               ha="center", fontsize=9, color=MUTED)
a.set_title("Frequency polygon (points at class midpoints)")
a.set_xlabel("test score"); a.set_ylabel("frequency (students)"); a.set_xticks(np.r_[-10, mids, 110])
a.set_ylim(0, 26)
a = ax[1, 1]
a.pie(freq, labels=labels, autopct=lambda p: f"{p:.1f}%", startangle=90, counterclock=False,
      pctdistance=0.72, colors=[BLUE, ORANGE, AQUA, PURPLE, "#9aa0a6"], wedgeprops={"edgecolor": "white"})
a.set_title("Pie chart (share of the 60 students)")
save(fig, "05_frequency_graphs.png")

# ---------------------------------------------------------------- 2. ogives for the temperature data
temps = np.array([22, 23, 21, 27, 20, 25, 20, 24, 23, 27, 37, 25, 34, 32, 26,
                  29, 29, 38, 34, 29, 23, 31, 20, 29, 22])
te = np.array([20, 25, 30, 35, 40])
tf = np.histogram(temps, bins=te)[0]          # [10, 9, 4, 2]
less = np.r_[0, tf.cumsum()]                  # at upper boundaries 20,25,...,40
more = np.r_[tf[::-1].cumsum()[::-1], 0]      # at lower boundaries 20,...,35 then 40
fig, a = plt.subplots(figsize=(8, 5))
a.plot(te, less, "-o", color=BLUE, lw=2, label="less-than ogive  (count below x)")
a.plot(te, more, "-s", color=ORANGE, lw=2, label="more-than ogive (count at or above x)")
med = 25 + (12.5 - 10) / 9 * 5
a.axhline(12.5, color=MUTED, ls=":", lw=1)
a.axvline(med, color=MUTED, ls=":", lw=1)
a.annotate(f"curves cross at n/2 = 12.5\nmedian ≈ {med:.2f} °C", (med, 12.5), xytext=(30.5, 17),
           arrowprops={"arrowstyle": "->", "color": MUTED}, fontsize=10)
for xv, yv in zip(te, less):
    a.annotate(str(yv), (xv, yv), textcoords="offset points", xytext=(-12, 6), color=BLUE, fontsize=9)
for xv, yv in zip(te, more):
    a.annotate(str(yv), (xv, yv), textcoords="offset points", xytext=(6, 6), color=ORANGE, fontsize=9)
a.set_xticks(te); a.set_xlabel("temperature (°C)"); a.set_ylabel("cumulative frequency (days)")
a.set_title("Ogives for 25 summer days in Bengaluru")
a.legend(loc="center right", fontsize=9, frameon=False)
save(fig, "05_ogives.png")

# ---------------------------------------------------------------- 3. curve shapes
rng = np.random.default_rng(0)
N = 20000
shapes = [
    ("Normal (bell)", rng.normal(50, 10, N), BLUE),
    ("Right-skewed (positive)", rng.gamma(2.0, 10.0, N), ORANGE),
    ("Left-skewed (negative)", 100 - rng.gamma(2.0, 10.0, N), ORANGE),
    ("Bimodal (two peaks)", np.r_[rng.normal(40, 7, N // 2), rng.normal(80, 7, N // 2)], AQUA),
    ("Multimodal (3 peaks)", np.r_[rng.normal(30, 5, N // 3), rng.normal(60, 5, N // 3),
                                   rng.normal(90, 5, N // 3)], AQUA),
    ("Uniform (flat)", rng.uniform(0, 100, N), PURPLE),
    ("Exponential (J-shaped)", rng.exponential(15, N), RED),
    ("Log-normal", rng.lognormal(3, 0.5, N), RED),
    ("Power law (Pareto)", rng.pareto(2.5, N) + 1, RED),
]
fig, ax = plt.subplots(3, 3, figsize=(12, 9))
for a, (title, data, col) in zip(ax.ravel(), shapes):
    hi = np.percentile(data, 99.5)
    a.hist(data[data <= hi], bins=50, color=col, alpha=0.8, edgecolor="white", linewidth=0.3)
    a.set_title(title, fontsize=11); a.set_yticks([])
fig.suptitle("Common shapes of frequency curves (20 000 simulated values each)", fontsize=13)
save(fig, "05_curve_shapes.png")

# ---------------------------------------------------------------- 4. mean / median / mode vs skew
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
xs = np.linspace(0, 100, 600)
dists = [("Symmetric", stats.norm(50, 12)),
         ("Right (positive) skew", stats.gamma(3, loc=5, scale=9)),
         ("Left (negative) skew", None)]
for a, (title, d) in zip(ax, dists):
    if d is None:
        g = stats.gamma(3, loc=5, scale=9)
        pdf = g.pdf(100 - xs)
        mean, median, mode = 100 - g.mean(), 100 - g.median(), 100 - (5 + 2 * 9)
    else:
        pdf = d.pdf(xs)
        mean, median = d.mean(), d.median()
        mode = 50 if title == "Symmetric" else 5 + 2 * 9
    a.fill_between(xs, pdf, color=BLUE, alpha=0.15); a.plot(xs, pdf, color=BLUE)
    for v, c, lab, ls in [(mode, AQUA, "mode", "-"), (median, ORANGE, "median", "--"), (mean, RED, "mean", ":")]:
        a.axvline(v, color=c, ls=ls, lw=2, label=f"{lab} = {v:.1f}")
    a.set_title(title); a.set_yticks([]); a.legend(fontsize=8, frameon=False)
save(fig, "05_mean_median_mode_skew.png")

# ---------------------------------------------------------------- 5. same mean, different spread
a_vals = np.array([48, 49, 50, 50, 51, 52])
b_vals = np.array([20, 35, 50, 50, 65, 80])
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.scatter(a_vals, np.full(6, 1) + np.array([0, 0, 0, 0.12, 0, 0]), s=80, color=BLUE)
ax.scatter(b_vals, np.full(6, 0) + np.array([0, 0, 0, 0.12, 0, 0]), s=80, color=ORANGE)
ax.axvline(50, color=MUTED, ls=":")
ax.set_yticks([0, 1])
ax.set_yticklabels([f"Class B  SD = {b_vals.std():.1f}", f"Class A  SD = {a_vals.std():.1f}"])
ax.set_xlabel("marks (both classes have mean 50)"); ax.set_ylim(-0.6, 1.6)
ax.set_title("Same average, very different spread")
save(fig, "05_same_mean_different_spread.png")

# ---------------------------------------------------------------- 6. box plot anatomy
sal = np.array([25, 28, 30, 30, 32, 35, 250])
q1, q2, q3 = np.percentile(sal, [25, 50, 75])
iqr = q3 - q1
fig, ax = plt.subplots(2, 1, figsize=(10, 5.6), gridspec_kw={"height_ratios": [1, 1.4]})
box_kw = dict(orientation="horizontal", widths=0.5, patch_artist=True,
              boxprops={"facecolor": "#d9e8fb", "edgecolor": BLUE},
              medianprops={"color": ORANGE, "lw": 2}, flierprops={"markerfacecolor": RED, "markersize": 8})
ax[0].boxplot(sal, **box_kw)
ax[0].annotate("250 = outlier (beyond the upper fence)", (250, 1.12), ha="right", color=RED, fontsize=9)
ax[0].set_yticks([]); ax[0].set_title("Full view: one huge salary sits far beyond the whisker")
ax[1].boxplot(sal, **box_kw)
ax[1].set_xlim(22, 44)
for v, t, dy in [(q1, f"Q1 = {q1:g}", 1.30), (q2, f"median = {q2:g}", 1.42), (q3, f"Q3 = {q3:g}", 1.30)]:
    ax[1].annotate(t, (v, dy), ha="center", fontsize=9)
    ax[1].axvline(v, color=GRID, lw=1, zorder=0)
ax[1].annotate("", (q1, 0.62), xytext=(q3, 0.62), arrowprops={"arrowstyle": "<->", "color": INK})
ax[1].text((q1 + q3) / 2, 0.52, f"IQR = {q3:g} − {q1:g} = {iqr:g}", ha="center", fontsize=9)
fence = q3 + 1.5 * iqr
ax[1].axvline(fence, color=MUTED, ls=":", lw=1)
ax[1].text(fence - 0.2, 0.75, f"upper fence\nQ3 + 1.5·IQR\n= {fence:g}", ha="right", fontsize=9, color=MUTED)
ax[1].text(25, 0.75, "whisker ends at\nlowest value 25", ha="left", fontsize=9, color=MUTED)
ax[1].set_ylim(0.4, 1.55)
ax[1].set_yticks([]); ax[1].set_xlabel("monthly salary (₹ thousand)")
ax[1].set_title("Zoomed in on 22–44 (the outlier 250 is off to the right)")
save(fig, "05_boxplot_iqr.png")

# ---------------------------------------------------------------- 7. normal curve and 68-95-99.7
z = np.linspace(-4, 4, 800)
pdf = stats.norm.pdf(z)
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.plot(z, pdf, color=INK)
for k, col, al in [(3, PURPLE, 0.15), (2, AQUA, 0.25), (1, BLUE, 0.35)]:
    m = (z >= -k) & (z <= k)
    ax.fill_between(z[m], pdf[m], color=col, alpha=al)
for k, pct, y in [(1, "68.27 %", 0.20), (2, "95.45 %", 0.06), (3, "99.73 %", 0.012)]:
    ax.annotate("", (-k, y), xytext=(k, y), arrowprops={"arrowstyle": "<->", "color": INK})
    ax.text(0, y + 0.008, pct, ha="center", fontsize=10)
ax.set_xticks(range(-3, 4))
ax.set_xticklabels(["μ−3σ", "μ−2σ", "μ−σ", "μ", "μ+σ", "μ+2σ", "μ+3σ"])
ax.set_yticks([]); ax.set_title("The normal curve: share of values within 1, 2 and 3 SDs of the mean")
save(fig, "05_normal_68_95_997.png")

# ---------------------------------------------------------------- 8. histogram + fitted normal curve
rng = np.random.default_rng(42)
data_normal = rng.normal(10, 2, 1000)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].hist(data_normal, bins=30, color=BLUE, alpha=0.7, edgecolor="white")
ax[0].set_title("bins=30, counts (heights sum to 1000)"); ax[0].set_xlabel("value"); ax[0].set_ylabel("frequency")
ax[1].hist(data_normal, bins=30, density=True, color=BLUE, alpha=0.6, edgecolor="white")
xx = np.linspace(10 - 3 * 2, 10 + 3 * 2, 200)
ax[1].plot(xx, stats.norm.pdf(xx, 10, 2), color=RED, lw=2, label="N(μ=10, σ=2) curve")
ax[1].set_title("density=True (bar AREAS sum to 1)"); ax[1].set_xlabel("value"); ax[1].set_ylabel("density")
ax[1].legend(frameon=False)
save(fig, "05_hist_counts_vs_density.png")

# ---------------------------------------------------------------- 9. kurtosis
x = np.linspace(-5, 5, 800)
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(x, stats.norm.pdf(x), color=BLUE, lw=2, label="normal: excess kurtosis 0")
lap = stats.laplace(scale=1 / np.sqrt(2))
ax.plot(x, lap.pdf(x), color=RED, lw=2, label="Laplace: excess kurtosis +3 (heavy tails)")
uni = stats.uniform(loc=-np.sqrt(3), scale=2 * np.sqrt(3))
ax.plot(x, uni.pdf(x), color=AQUA, lw=2, label="uniform: excess kurtosis −1.2 (no tails)")
ax.set_title("Three curves with the same mean (0) and SD (1), different kurtosis")
ax.legend(frameon=False, fontsize=9); ax.set_yticks([])
save(fig, "05_kurtosis.png")

# ---------------------------------------------------------------- 10. scatter plots for several r
rng = np.random.default_rng(1)
fig, ax = plt.subplots(2, 3, figsize=(12, 7.5))
targets = [0.95, 0.6, 0.0, -0.6, -0.95]
for a, rho in zip(ax.ravel()[:5], targets):
    xv = rng.normal(size=150)
    yv = rho * xv + np.sqrt(1 - rho ** 2) * rng.normal(size=150)
    r = np.corrcoef(xv, yv)[0, 1]
    a.scatter(xv, yv, s=12, color=BLUE, alpha=0.7)
    a.set_title(f"r = {r:.2f}"); a.set_xticks([]); a.set_yticks([])
a = ax[1, 2]
xv = np.linspace(-3, 3, 150)
yv = xv ** 2 + rng.normal(0, 0.3, 150)
a.scatter(xv, yv, s=12, color=ORANGE, alpha=0.8)
a.set_title(f"r = {np.corrcoef(xv, yv)[0, 1]:.2f}, yet a perfect U-shape"); a.set_xticks([]); a.set_yticks([])
fig.suptitle("Pearson r measures only straight-line relationships", fontsize=13)
save(fig, "05_correlation_scatter.png")

# ---------------------------------------------------------------- 11. correlation heatmap
rng = np.random.default_rng(5)
n = 60
study = rng.uniform(0, 8, n).round(1)
sleep = rng.normal(7, 1, n).round(1)
phone = (6 - 0.5 * study + rng.normal(0, 1, n)).clip(0).round(1)
marks = (35 + 6 * study + 2 * sleep - 1.5 * phone + rng.normal(0, 6, n)).clip(0, 100).round(0)
df = pd.DataFrame({"study_hrs": study, "sleep_hrs": sleep, "phone_hrs": phone, "marks": marks})
C = df.corr()
fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(4)); ax.set_xticklabels(C.columns, rotation=30)
ax.set_yticks(range(4)); ax.set_yticklabels(C.columns)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{C.iloc[i, j]:.2f}", ha="center", va="center",
                color="white" if abs(C.iloc[i, j]) > 0.6 else INK)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Correlation matrix of 60 students")
for s in ax.spines.values():
    s.set_visible(False)
save(fig, "05_correlation_heatmap.png")

# ---------------------------------------------------------------- 12. confounder
rng = np.random.default_rng(7)
temp = rng.uniform(20, 40, 90)
ice = (20 + 5 * temp + rng.normal(0, 12, 90)).round()
drown = (0.3 * temp + rng.normal(0, 1.5, 90)).clip(0).round()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].scatter(ice, drown, color=ORANGE, s=16)
ax[0].set_xlabel("ice-cream sales"); ax[0].set_ylabel("drowning incidents")
ax[0].set_title(f"r = {np.corrcoef(ice, drown)[0, 1]:.2f}: does ice-cream cause drowning?")
sc = ax[1].scatter(ice, drown, c=temp, cmap="coolwarm", s=16)
fig.colorbar(sc, ax=ax[1], label="temperature (°C)")
ax[1].set_xlabel("ice-cream sales"); ax[1].set_ylabel("drowning incidents")
ax[1].set_title("No: hot days drive both (a confounder)")
save(fig, "05_confounder.png")

print("ice/drown r", round(np.corrcoef(ice, drown)[0, 1], 3))
print(C.round(2))
