"""Figures for Note 15: Continuous Random Variables, PDF & CDF.

Run from anywhere:  python figures_15.py
Saves PNGs to ../images/15_*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent.parent / "images"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    print("saved", OUT / name)


# 1. PMF (bars carry probability) vs PDF (area carries probability)
def fig_pmf_vs_pdf():
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    k = np.arange(4)
    p = np.array([1, 3, 3, 1]) / 8
    ax[0].stem(k, p, basefmt=" ")
    for ki, pi in zip(k, p):
        ax[0].text(ki, pi + 0.015, f"{int(pi * 8)}/8", ha="center")
    ax[0].set(title="Discrete: PMF (heights are probabilities)\nX = heads in 3 tosses",
              xlabel="x", ylabel="P(X = x)", xticks=k, ylim=(0, 0.5))

    x = np.linspace(0, 1, 400)
    f = 3 * x ** 2
    ax[1].plot(x, f, color="C0")
    a, d = 0.5, 0.01
    xs = np.linspace(a - d, a + d, 20)
    ax[1].fill_between(xs, 3 * xs ** 2, color="C3", alpha=0.8)
    ax[1].annotate("thin strip around a = 0.5\narea ≈ f(0.5)·(2Δx)\n= 0.75 × 0.02 = 0.015",
                   xy=(0.5, 0.75), xytext=(0.03, 2.0), arrowprops=dict(arrowstyle="->"))
    ax[1].set(title="Continuous: density f(x) = 3x² on [0, 1]\nprobability per unit length",
              xlabel="x", ylabel="f(x)", ylim=(0, 3.2))

    ax[2].plot(x, f, color="C0")
    x1, x2 = 0.4, 0.8
    xs = np.linspace(x1, x2, 200)
    ax[2].fill_between(xs, 3 * xs ** 2, color="C1", alpha=0.6)
    ax[2].text(0.42, 2.4, f"P(0.4 ≤ X ≤ 0.8)\n= 0.8³ − 0.4³ = {x2**3 - x1**3:.3f}")
    ax[2].set(title="Probability = area under f\nfrom x₁ = 0.4 to x₂ = 0.8",
              xlabel="x", ylabel="f(x)", ylim=(0, 3.2))
    save(fig, "15_pmf_vs_pdf_area.png")


# 2. Three common continuous RVs: PDF (top) and CDF (bottom)
def fig_three_rvs():
    fig, ax = plt.subplots(2, 3, figsize=(12, 6))
    # Uniform(2, 6)
    x = np.linspace(0, 8, 801)
    U = stats.uniform(2, 4)
    ax[0, 0].plot(x, U.pdf(x))
    ax[0, 0].fill_between(x, U.pdf(x), alpha=0.25)
    ax[0, 0].set(title="Uniform U(2, 6): height 1/(6−2) = 0.25", ylabel="PDF f(x)", ylim=(0, 0.35))
    ax[1, 0].plot(x, U.cdf(x))
    ax[1, 0].set(title="CDF: straight ramp from 0 to 1", ylabel="CDF F(x)", xlabel="x")
    # Exponential, three rates
    x = np.linspace(0, 5, 501)
    for lam in (0.5, 1, 2):
        E = stats.expon(scale=1 / lam)
        ax[0, 1].plot(x, E.pdf(x), label=f"λ = {lam} (mean {1/lam:g})")
        ax[1, 1].plot(x, E.cdf(x), label=f"λ = {lam}")
    ax[0, 1].set(title="Exponential Exp(λ): f(x) = λe^(−λx)", ylim=(0, 2.1))
    ax[0, 1].legend()
    ax[1, 1].set(title="CDF: F(x) = 1 − e^(−λx)", xlabel="x")
    ax[1, 1].legend()
    # Normal, varying mu and sigma
    x = np.linspace(-6, 8, 701)
    for mu, s in ((0, 1), (2, 1), (0, 2)):
        N = stats.norm(mu, s)
        ax[0, 2].plot(x, N.pdf(x), label=f"μ = {mu}, σ = {s}")
        ax[1, 2].plot(x, N.cdf(x), label=f"μ = {mu}, σ = {s}")
    ax[0, 2].set(title="Normal N(μ, σ²): μ moves it, σ widens it")
    ax[0, 2].legend(fontsize=8)
    ax[1, 2].set(title="CDF: S-shaped, no closed form", xlabel="x")
    ax[1, 2].legend(fontsize=8)
    save(fig, "15_uniform_exponential_normal.png")


# 3. Normal curve with the correct 68-95-99.7 areas and tails
def fig_normal_rule():
    N = stats.norm
    x = np.linspace(-4, 4, 801)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(x, N.pdf(x), color="k")
    shades = [(3, "#c6dbef"), (2, "#6baed6"), (1, "#2171b5")]
    for k, c in shades:
        xs = np.linspace(-k, k, 400)
        ax.fill_between(xs, N.pdf(xs), color=c)
    for k in (1, 2, 3):
        ax.axvline(k, color="grey", ls="--", lw=0.8)
        ax.axvline(-k, color="grey", ls="--", lw=0.8)
    xs = np.linspace(3, 4, 100)
    ax.fill_between(xs, N.pdf(xs), color="C3")
    ax.fill_between(-xs, N.pdf(-xs), color="C3")
    y = 0.43
    for k, txt in ((1, "68.27%"), (2, "95.45%"), (3, "99.73%")):
        ax.annotate("", xy=(-k, y), xytext=(k, y), arrowprops=dict(arrowstyle="<->"))
        ax.text(0, y + 0.006, f"within ±{k}σ: {txt}", ha="center")
        y += 0.035
    ax.annotate("each tail beyond 3σ:\n0.135% (not 10%)", xy=(3.3, 0.002), xytext=(2.3, 0.12),
                arrowprops=dict(arrowstyle="->", color="C3"), color="C3")
    ax.annotate("a 10% tail starts\nat μ + 1.28σ", xy=(1.2816, N.pdf(1.2816)), xytext=(1.6, 0.3),
                arrowprops=dict(arrowstyle="->"))
    ax.set_xticks(range(-3, 4))
    ax.set_xticklabels(["μ−3σ", "μ−2σ", "μ−σ", "μ", "μ+σ", "μ+2σ", "μ+3σ"])
    ax.set(ylim=(0, 0.56), ylabel="f(x)", title="The normal curve: how much area lies within 1, 2, 3 standard deviations")
    save(fig, "15_normal_68_95_997.png")


# 4. CDF: discrete staircase and continuous curve, P(a < X <= b) = F(b) - F(a)
def fig_cdf():
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    k = np.arange(4)
    F = np.cumsum([1, 3, 3, 1]) / 8
    edges = [-1, 0, 1, 2, 3, 4]
    vals = [0, *F]
    for i in range(5):
        ax[0].hlines(vals[i], edges[i], edges[i + 1], color="C0", lw=2)
    ax[0].plot(k, F, "o", color="C0")                      # value taken at the jump (right-continuous)
    ax[0].plot(k, [0, *F[:-1]], "o", mfc="white", color="C0")
    for ki, Fi in zip(k, F):
        ax[0].text(ki + 0.05, Fi + 0.03, f"F({ki}) = {int(Fi * 8)}/8")
    ax[0].annotate("jump at 2 = P(X = 2) = 3/8\n= F(2) − F(1)", xy=(2, 0.69), xytext=(2.4, 0.3),
                   arrowprops=dict(arrowstyle="->"))
    ax[0].set(title="Discrete CDF: a staircase (heads in 3 tosses)", xlabel="x", ylabel="F(x) = P(X ≤ x)",
              ylim=(-0.05, 1.15), xlim=(-1, 4))

    N = stats.norm(170, 10)
    x = np.linspace(130, 210, 801)
    ax[1].plot(x, N.cdf(x), color="C2")
    a, b = 160, 180
    ax[1].vlines([a, b], 0, [N.cdf(a), N.cdf(b)], color="grey", ls="--")
    ax[1].hlines([N.cdf(a), N.cdf(b)], 130, [a, b], color="grey", ls="--")
    ax[1].annotate("", xy=(135, N.cdf(b)), xytext=(135, N.cdf(a)), arrowprops=dict(arrowstyle="<->", color="C3"))
    ax[1].text(137, 0.5, f"F(180) − F(160)\n= {N.cdf(b):.4f} − {N.cdf(a):.4f}\n= {N.cdf(b) - N.cdf(a):.4f}", color="C3")
    ax[1].set(title="Continuous CDF: P(a < X ≤ b) = F(b) − F(a)\nheights X ~ N(170, 10²) cm",
              xlabel="x (cm)", ylabel="F(x)")
    save(fig, "15_cdf_discrete_continuous.png")


if __name__ == "__main__":
    fig_pmf_vs_pdf()
    fig_three_rvs()
    fig_normal_rule()
    fig_cdf()
