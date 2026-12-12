"""Figures for Note 08 (hypothesis testing, normality, Z, t, ANOVA).

Run from anywhere:  python3 figures_08.py
Writes images/08_*.png next to the Notes folder.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent.parent / "images"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})
BLUE, RED, GREEN, GREY, ORANGE = "#3366aa", "#cc3333", "#2e8b57", "#888888", "#e08a00"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# 1. Population, samples and the sampling distribution of the mean (CLT)
rng = np.random.default_rng(11)
population = rng.exponential(scale=10, size=100_000)          # skewed population, mean about 10
fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
axes[0].hist(population, bins=80, color=GREY, density=True)
axes[0].axvline(population.mean(), color=RED, lw=2, label=f"μ = {population.mean():.1f}")
axes[0].set_title("Population (skewed): waiting times")
axes[0].set_xlim(0, 60); axes[0].legend()
for ax, n in zip(axes[1:], [2, 10, 40]):
    means = rng.choice(population, size=(5000, n)).mean(axis=1)
    ax.hist(means, bins=60, color=BLUE, density=True, alpha=0.8)
    g = np.linspace(means.min(), means.max(), 300)
    se = population.std() / np.sqrt(n)
    ax.plot(g, stats.norm.pdf(g, population.mean(), se), color=RED, lw=1.8, label="normal curve")
    ax.set_title(f"5000 sample means, n = {n}\nSD of means = {means.std():.2f} (σ/√n = {se:.2f})")
    ax.legend(fontsize=8)
save(fig, "08_sampling_distribution_clt.png")

# 2. The normal curve and the 68-95-99.7 rule
fig, ax = plt.subplots(figsize=(8, 3.6))
z = np.linspace(-4, 4, 800)
ax.plot(z, stats.norm.pdf(z), color="black")
shades = [(-1, 1, "#1f4e8c"), (1, 2, "#4f7fc0"), (-2, -1, "#4f7fc0"), (2, 3, "#9fbbe0"), (-3, -2, "#9fbbe0")]
for a, b, c in shades:
    m = (z >= a) & (z <= b)
    ax.fill_between(z[m], stats.norm.pdf(z[m]), color=c)
for a, b, y in [(0, 1, 0.18), (-1, 0, 0.18), (1, 2, 0.05), (-2, -1, 0.05)]:
    p = stats.norm.cdf(b) - stats.norm.cdf(a)
    ax.text((a + b) / 2, y, f"{100*p:.1f}%", ha="center", color="white" if abs(a) < 1 or abs(b) < 1 else "black", fontsize=10)
for s in (1, -1):
    ax.annotate(f"{100*(stats.norm.cdf(3)-stats.norm.cdf(2)):.1f}%", xy=(2.5 * s, 0.01), xytext=(3.2 * s, 0.08), ha="center",
                arrowprops=dict(arrowstyle="->"))
ax.set_xticks(range(-3, 4)); ax.set_xticklabels(["μ−3σ", "μ−2σ", "μ−σ", "μ", "μ+σ", "μ+2σ", "μ+3σ"])
ax.set_yticks([]); ax.set_title("Normal curve: 68.3% within ±1σ, 95.4% within ±2σ, 99.7% within ±3σ")
save(fig, "08_normal_curve_rule.png")

# 3. Rejection regions: two-tailed, left-tailed, right-tailed (alpha = 0.05)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
cases = [("Two-tailed  (H₁: μ ≠ μ₀)", [(-4, -1.96), (1.96, 4)], "±1.96"),
         ("Left-tailed  (H₁: μ < μ₀)", [(-4, -1.645)], "−1.645"),
         ("Right-tailed  (H₁: μ > μ₀)", [(1.645, 4)], "+1.645")]
for ax, (title, regions, lab) in zip(axes, cases):
    ax.plot(z, stats.norm.pdf(z), color="black")
    for a, b in regions:
        m = (z >= a) & (z <= b)
        ax.fill_between(z[m], stats.norm.pdf(z[m]), color=RED, alpha=0.6)
    ax.set_title(f"{title}\nreject H₀ beyond {lab} (red area = 0.05)")
    ax.set_yticks([]); ax.set_xlabel("z")
axes[0].axvline(-2.25, color=BLUE, lw=2, ls="--")
axes[0].text(-2.3, 0.3, "z = −2.25\n(bottle example)", color=BLUE, ha="right", fontsize=9)
save(fig, "08_rejection_regions.png")

# 4. Type I error, type II error and power (bottle example: mu0 = 500, true mu = 498, se = 4/6)
se = 4 / 6
x = np.linspace(495, 503, 800)
lo, hi = 500 - 1.96 * se, 500 + 1.96 * se
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(x, stats.norm.pdf(x, 500, se), color="black", label="x̄ if H₀ true (μ = 500)")
ax.plot(x, stats.norm.pdf(x, 498, se), color=BLUE, label="x̄ if truth is μ = 498")
m = (x <= lo) | (x >= hi)
ax.fill_between(x[x <= lo], stats.norm.pdf(x[x <= lo], 500, se), color=RED, alpha=0.6, label="α: type I error (0.05)")
ax.fill_between(x[x >= hi], stats.norm.pdf(x[x >= hi], 500, se), color=RED, alpha=0.6)
mb = (x > lo) & (x < hi)
ax.fill_between(x[mb], stats.norm.pdf(x[mb], 498, se), color=ORANGE, alpha=0.5,
                label=f"β: type II error ({stats.norm.cdf(hi,498,se)-stats.norm.cdf(lo,498,se):.3f})")
ax.axvline(lo, color=GREY, ls=":"); ax.axvline(hi, color=GREY, ls=":")
ax.set_xlabel("sample mean x̄ (ml)"); ax.set_yticks([])
ax.set_title(f"Power = 1 − β = {1-(stats.norm.cdf(hi,498,se)-stats.norm.cdf(lo,498,se)):.3f}  (n = 36, σ = 4, α = 0.05)")
ax.legend(fontsize=8, loc="upper right")
save(fig, "08_type1_type2_power.png")

# 5. Confidence-interval coverage: 50 samples of size 10 from N(500, 4)
rng = np.random.default_rng(3)
fig, ax = plt.subplots(figsize=(9, 4))
miss = 0
for i in range(50):
    s = rng.normal(500, 4, 10)
    ci = stats.ttest_1samp(s, 500).confidence_interval()
    ok = ci.low <= 500 <= ci.high
    miss += not ok
    ax.plot([i, i], [ci.low, ci.high], color=BLUE if ok else RED, lw=2)
    ax.plot(i, s.mean(), "o", color=BLUE if ok else RED, ms=3)
ax.axhline(500, color="black", ls="--", label="true μ = 500")
ax.set_xlabel("sample number"); ax.set_ylabel("95% CI (ml)")
ax.set_title(f"50 random samples, 50 intervals: {50-miss} contain μ, {miss} miss (red)")
ax.legend()
save(fig, "08_ci_coverage.png")

# 6. Histogram + Q-Q plot for five shapes (n = 200)
rng = np.random.default_rng(2026)
shapes = {
    "Normal": rng.normal(60, 8, 200),
    "Right-skewed": rng.gamma(2, 6, 200) + 30,
    "Light tails (uniform)": rng.uniform(40, 80, 200),
    "Heavy tails (t, 3 df)": 60 + 5 * rng.standard_t(3, 200),
    "Bimodal": np.r_[rng.normal(48, 4, 100), rng.normal(72, 4, 100)],
}
fig, axes = plt.subplots(2, 5, figsize=(19, 7))
for j, (name, d) in enumerate(shapes.items()):
    ax = axes[0, j]
    ax.hist(d, bins=20, density=True, color=BLUE, alpha=0.7, edgecolor="white")
    g = np.linspace(d.min(), d.max(), 300)
    ax.plot(g, stats.norm.pdf(g, d.mean(), d.std(ddof=1)), color=RED)
    ax.set_title(f"{name}\nskew {stats.skew(d):.2f}, excess kurt {stats.kurtosis(d):.2f}")
    ax = axes[1, j]
    stats.probplot(d, dist="norm", plot=ax)
    ax.get_lines()[0].set(markersize=3, color=BLUE)
    ax.get_lines()[1].set(color=RED)
    ax.set_title(f"Q-Q plot · Shapiro p = {stats.shapiro(d).pvalue:.2g}")
save(fig, "08_qq_patterns.png")

# 7. KS statistic: ECDF of 5 scores vs the N(65, 10) CDF
y = np.array([52, 61, 64, 70, 88.])
fig, ax = plt.subplots(figsize=(8, 3.8))
g = np.linspace(35, 100, 500)
ax.plot(g, stats.norm.cdf(g, 65, 10), color=RED, label="CDF of N(65, 10)")
xs = np.r_[35, y, 100]
ax.step(xs, np.r_[0, np.arange(1, 6) / 5, 1], where="post", color=BLUE, label="empirical CDF of the 5 scores")
F88 = stats.norm.cdf(88, 65, 10)
ax.annotate("", xy=(88, 0.8), xytext=(88, F88), arrowprops=dict(arrowstyle="<->", color="black"))
ax.text(89, 0.89, f"D = {F88:.3f} − 0.8\n   = {F88-0.8:.3f}", fontsize=9)
ax.set_xlabel("score"); ax.set_ylabel("cumulative proportion"); ax.legend(loc="upper left")
ax.set_title("Kolmogorov–Smirnov: D is the largest vertical gap")
save(fig, "08_ks_ecdf.png")

# 8. t distributions vs the standard normal
fig, ax = plt.subplots(figsize=(8, 3.6))
z = np.linspace(-5, 5, 800)
ax.plot(z, stats.norm.pdf(z), color="black", lw=2, label="standard normal")
for df, c in [(2, RED), (5, ORANGE), (30, BLUE)]:
    ax.plot(z, stats.t.pdf(z, df), color=c, ls="--", label=f"t, {df} df (2.5% cut-off ±{stats.t.ppf(0.975, df):.2f})")
ax.set_title("The t curve has heavier tails; it approaches the normal as df grows")
ax.legend(fontsize=8); ax.set_yticks([])
save(fig, "08_t_vs_normal.png")

# 9. ANOVA: between-group vs within-group variation (fertiliser example)
groups = {"A": [20, 22, 19, 21, 23], "B": [25, 27, 24, 26, 28], "C": [21, 23, 22, 20, 24]}
fig, ax = plt.subplots(figsize=(8, 3.8))
grand = np.mean(sum(groups.values(), []))
for k, (name, v) in enumerate(groups.items()):
    xk = k + np.linspace(-0.15, 0.15, len(v))
    ax.plot(xk, v, "o", color=BLUE)
    ax.hlines(np.mean(v), k - 0.3, k + 0.3, color=RED, lw=2)
    ax.text(k + 0.32, np.mean(v), f"mean {np.mean(v):.0f}", color=RED, va="center")
ax.axhline(grand, color="black", ls="--", label=f"grand mean {grand:.0f}")
ax.set_xticks(range(3)); ax.set_xticklabels(["Fertiliser A", "Fertiliser B", "Fertiliser C"])
ax.set_ylabel("plant height (cm)"); ax.legend(loc="upper left")
ax.set_title("Between: red means vs dashed line (SSB = 70) · Within: dots vs their red mean (SSW = 30)")
save(fig, "08_anova_groups.png")

# 10. Log transform of a right-skewed sample (monthly incomes, thousands)
inc = np.round(np.random.default_rng(8).lognormal(3.4, 0.5, 40), 1)
fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
for (ax1, ax2), d, lab in [((axes[0], axes[1]), inc, "income"), ((axes[2], axes[3]), np.log(inc), "log(income)")]:
    ax1.hist(d, bins=10, color=BLUE, alpha=0.7, edgecolor="white")
    ax1.set_title(f"{lab}: skew {stats.skew(d):.2f}, Shapiro p = {stats.shapiro(d).pvalue:.3f}")
    stats.probplot(d, dist="norm", plot=ax2)
    ax2.get_lines()[0].set(markersize=4, color=BLUE); ax2.get_lines()[1].set(color=RED)
    ax2.set_title(f"Q-Q plot of {lab}")
save(fig, "08_log_transform.png")
