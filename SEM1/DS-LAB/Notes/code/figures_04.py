"""Figures for Note 04 (Data visualisation). Writes ../images/04_*.png.

Run:  python3 figures_04.py

Matplotlib and Seaborn figures are saved with savefig. Plotly figures are written
to a temporary HTML file and photographed with headless Google Chrome (the
`kaleido` package, which Plotly's own write_image needs, is not required).
If Chrome is not found, the Plotly snapshots are skipped with a message.
"""
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.datasets import load_iris

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "images")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, RED, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#c0392b", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white"})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=130, bbox_inches="tight")
    plt.close(fig)


def load_iris_df():
    raw = load_iris(as_frame=True)
    df = raw.frame.rename(columns={"sepal length (cm)": "sepal_length", "sepal width (cm)": "sepal_width",
                                   "petal length (cm)": "petal_length", "petal width (cm)": "petal_width"})
    df["species"] = pd.Categorical.from_codes(df.pop("target"), raw.target_names)
    return df


iris = load_iris_df()
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SALES = {"Store A": [20, 22, 25, 27, 30, 34, 38, 37, 33, 29, 26, 24],
         "Store B": [15, 16, 18, 21, 22, 23, 25, 26, 25, 24, 23, 22],
         "Store C": [30, 28, 26, 24, 22, 20, 19, 18, 20, 23, 27, 31]}

# 1. Anscombe's quartet ---------------------------------------------------------
x123 = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
quartet = [(x123, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
           (x123, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
           (x123, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
           ([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8], [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89])]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharex=True, sharey=True)
xs = np.array([2, 20])
for k, (ax, (x, y)) in enumerate(zip(axes, quartet)):
    ax.scatter(x, y, color=BLUE, edgecolor="white", s=45, zorder=3)
    ax.plot(xs, 3 + 0.5 * xs, color=ORANGE, lw=1.5)
    ax.set_title(f"Data set {k + 1}", loc="left", color=INK)
    ax.set_xlabel("x")
axes[0].set_ylabel("y")
fig.suptitle("Anscombe's quartet: same mean, variance, correlation (0.816) and line y = 3 + 0.5x in all four",
             x=0.01, ha="left", color=INK)
fig.tight_layout()
save(fig, "04_anscombe.png")

# 2. Anatomy of a Matplotlib figure ----------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(MONTHS, SALES["Store A"], marker="o", color=BLUE, label="Store A")
ax.plot(MONTHS, SALES["Store C"], marker="s", ls="--", color=ORANGE, label="Store C")
ax.set_title("Monthly sales (thousand units)")
ax.set_xlabel("Month")
ax.set_ylabel("Units sold (thousands)")
ax.legend(loc="upper left")
ax.grid(alpha=0.3)
ax.set_ylim(10, 45)
fig.patch.set_edgecolor(MUTED)
fig.patch.set_linewidth(2)
notes = [("Legend  (ax.legend)", (1.3, 41.5), (2.6, 43), "data"),
         ("Line  (ax.plot) = an Artist", (6.2, 38), (8.0, 42), "data"),
         ("Marker  (marker='o')", (7, 37), (8.6, 33), "data"),
         ("Grid line  (ax.grid)", (9.5, 15), (9.3, 12.5), "data"),
         ("Tick label", (0, 10), (-0.6, 6.5), "data")]
for text, xy, xytext, coords in notes:
    ax.annotate(text, xy=xy, xytext=xytext, color=RED, fontsize=9, annotation_clip=False,
                arrowprops={"arrowstyle": "->", "color": RED})
ax.annotate("Title  (ax.set_title)", xy=(0.66, 1.03), xycoords="axes fraction", xytext=(0.8, 1.08),
            color=RED, fontsize=9, arrowprops={"arrowstyle": "->", "color": RED})
ax.annotate("y-axis label  (ax.set_ylabel)", xy=(-0.075, 0.3), xycoords="axes fraction", xytext=(0.05, 0.12),
            color=RED, fontsize=9, arrowprops={"arrowstyle": "->", "color": RED})
ax.annotate("x-axis label  (ax.set_xlabel)", xy=(0.56, -0.115), xycoords="axes fraction", xytext=(0.22, -0.16),
            color=RED, fontsize=9, arrowprops={"arrowstyle": "->", "color": RED})
fig.text(0.99, 0.01, "Figure = the whole canvas (grey border)\nAxes = the plotting area with its x-axis and y-axis",
         ha="right", va="bottom", color=RED, fontsize=9)
save(fig, "04_anatomy.png")

# 3. Line plots -------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(MONTHS[:6], SALES["Store A"][:6], marker="o", color=BLUE)
for m, v in zip(MONTHS[:6], SALES["Store A"][:6]):
    axes[0].annotate(str(v), (m, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
axes[0].set_title("One line: Store A, Jan–Jun", loc="left")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Units sold (thousands)")
styles = [("Store A", BLUE, "-", "o"), ("Store B", AQUA, ":", "^"), ("Store C", ORANGE, "--", "s")]
for name, col, ls, mk in styles:
    axes[1].plot(MONTHS, SALES[name], color=col, ls=ls, marker=mk, label=name)
axes[1].set_title("Three lines on one Axes, with a legend", loc="left")
axes[1].set_xlabel("Month")
axes[1].legend(title="Store")
fig.tight_layout()
save(fig, "04_line.png")

# 4. Scatter + regression -----------------------------------------------------------
hours = np.array([1, 2, 3, 4, 5])
score = np.array([52, 55, 61, 64, 68])
b1, b0 = np.polyfit(hours, score, 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
ax = axes[0]
ax.scatter(hours, score, s=60, color=BLUE, zorder=3, label="students")
xx = np.linspace(0.5, 5.5, 50)
ax.plot(xx, b0 + b1 * xx, color=ORANGE, label=f"least-squares line: ŷ = {b0:.1f} + {b1:.1f}x")
for h, s in zip(hours, score):
    ax.plot([h, h], [s, b0 + b1 * h], color=RED, lw=1, ls=":")
ax.set_title("Worked example: hours studied vs score (r = 0.994)", loc="left")
ax.set_xlabel("Hours studied")
ax.set_ylabel("Score")
ax.legend(loc="upper left", fontsize=9)
ax = axes[1]
sns.scatterplot(data=iris, x="petal_length", y="petal_width", hue="species", style="species", ax=ax)
sns.regplot(data=iris, x="petal_length", y="petal_width", scatter=False, color=INK, ax=ax,
            line_kws={"lw": 1.5})
ax.set_title("Seaborn: scatterplot(hue=) + regplot(scatter=False)", loc="left")
ax.set_xlabel("Petal length (cm)")
ax.set_ylabel("Petal width (cm)")
fig.tight_layout()
save(fig, "04_scatter_regression.png")

# 5. Bar chart variants ---------------------------------------------------------------
modes = ["Bus", "Bike", "Walk", "Car"]
counts = [14, 10, 10, 6]
q1 = [20, 30, 25]
q2 = [24, 27, 31]
stores = ["Store A", "Store B", "Store C"]
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
axes[0].bar(modes, counts, color=BLUE)
axes[0].set_title("Vertical: ax.bar", loc="left")
axes[0].set_ylabel("Students")
order = np.argsort(counts)
axes[1].barh(np.array(modes)[order], np.array(counts)[order], color=BLUE)
axes[1].set_title("Horizontal, sorted: ax.barh", loc="left")
x = np.arange(3)
w = 0.4
axes[2].bar(x - w / 2, q1, width=w, color=BLUE, label="Q1")
axes[2].bar(x + w / 2, q2, width=w, color=ORANGE, label="Q2")
axes[2].set_xticks(x, stores)
axes[2].legend()
axes[2].set_title("Grouped: shift by ± width/2", loc="left")
axes[3].bar(stores, q1, color=BLUE, label="Q1")
axes[3].bar(stores, q2, bottom=q1, color=ORANGE, label="Q2")
axes[3].legend()
axes[3].set_title("Stacked: bottom=", loc="left")
fig.tight_layout()
save(fig, "04_bar_variants.png")

# 6. Pie vs bar -------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
axes[0].pie(counts, labels=modes, autopct="%1.1f%%", startangle=90, counterclock=False,
            colors=[BLUE, AQUA, ORANGE, "#9b59b6"], wedgeprops={"edgecolor": "white"})
axes[0].set_title("Pie: how 40 students travel", loc="left")
axes[0].axis("equal")
bars = axes[1].bar(modes, counts, color=BLUE)
axes[1].bar_label(bars)
axes[1].set_title("Same data as a bar chart (easier to compare)", loc="left")
axes[1].set_ylabel("Students")
fig.tight_layout()
save(fig, "04_pie_vs_bar.png")

# 7. Histogram: effect of bins ----------------------------------------------------------
rng = np.random.default_rng(0)
times = np.round(10 + rng.gamma(shape=3, scale=5, size=500), 1)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=False)
for ax, b in zip(axes, [5, 20, 80]):
    ax.hist(times, bins=b, color=BLUE, edgecolor="white")
    ax.set_title(f"bins = {b}", loc="left")
    ax.set_xlabel("Delivery time (minutes)")
axes[0].set_ylabel("Number of orders")
fig.suptitle("Same 500 delivery times, three bin counts: too few hides the shape, too many adds noise",
             x=0.01, ha="left", color=INK)
fig.tight_layout()
save(fig, "04_histogram_bins.png")

# 8. KDE construction ---------------------------------------------------------------------
pts = np.array([2, 3, 7])
grid = np.linspace(-1, 10, 400)
fig, ax = plt.subplots(figsize=(8, 4))
total = np.zeros_like(grid)
for p in pts:
    bump = stats.norm.pdf(grid, loc=p, scale=1) / len(pts)
    total += bump
    ax.plot(grid, bump, color=MUTED, ls="--", lw=1)
ax.plot(grid, total, color=ORANGE, lw=2.5, label="KDE = sum of the bumps")
ax.plot(pts, np.zeros(3), "|", color=INK, ms=20, mew=2, label="data points 2, 3, 7")
ax.plot([3], [0.21368], "o", color=RED)
ax.annotate("f̂(3) ≈ 0.214", (3, 0.21368), xytext=(4.2, 0.24), color=RED,
            arrowprops={"arrowstyle": "->", "color": RED})
ax.set_title("Kernel density estimate: one bell curve (dashed, bandwidth h = 1) per point, added up", loc="left")
ax.set_xlabel("x")
ax.set_ylabel("density")
ax.legend()
save(fig, "04_kde_construction.png")

# 9. Box plot anatomy -------------------------------------------------------------------
b = np.array([3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 30])
fig, ax = plt.subplots(figsize=(8, 5))
ax.boxplot(b, widths=0.4, patch_artist=True, boxprops={"facecolor": "#cfe2f7"},
           medianprops={"color": RED, "lw": 2})
ax.scatter(np.full(len(b), 0.62), b, color=MUTED, s=18)
labels = [(30, "outlier (above 19)"), (19, "upper fence Q3 + 1.5·IQR = 19 (not drawn)"),
          (14, "upper whisker: largest point ≤ 19 → 14"), (11.5, "Q3 = 11.5"), (9, "median = 9"),
          (6.5, "Q1 = 6.5   (box height = IQR = 5)"), (3, "lower whisker: smallest point ≥ −1 → 3")]
for yv, t in labels:
    ax.annotate(t, (1.2, yv), xytext=(1.35, yv), va="center", fontsize=9, color=INK,
                arrowprops={"arrowstyle": "-", "color": MUTED})
ax.set_xlim(0.5, 2.6)
ax.set_xticks([0.62, 1], ["raw points", "box plot"])
ax.set_title("Box plot of 3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 30", loc="left")
save(fig, "04_boxplot_anatomy.png")

# 10. Box vs violin ----------------------------------------------------------------------
rng = np.random.default_rng(1)
uni = rng.normal(50, 12, 400)
bi = np.concatenate([rng.normal(35, 5, 200), rng.normal(65, 5, 200)])
dd = pd.DataFrame({"value": np.concatenate([uni, bi]),
                   "group": ["One peak"] * 400 + ["Two peaks"] * 400})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
sns.boxplot(data=dd, x="group", y="value", hue="group", ax=axes[0], palette=[BLUE, ORANGE], legend=False)
axes[0].set_title("Box plots look alike…", loc="left")
sns.violinplot(data=dd, x="group", y="value", hue="group", ax=axes[1], palette=[BLUE, ORANGE],
               inner="box", legend=False)
axes[1].set_title("…the violin shows the second group has two peaks", loc="left")
for ax in axes:
    ax.set_xlabel("")
fig.tight_layout()
save(fig, "04_box_vs_violin.png")

# 11. Heatmap of iris correlations --------------------------------------------------------
corr = iris.drop(columns="species").corr()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True,
            linewidths=0.5, ax=axes[0], cbar_kws={"label": "r"})
axes[0].set_title("sns.heatmap(corr, annot=True, fmt='.2f', vmin=-1, vmax=1)", loc="left", fontsize=10)
im = axes[1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
fig.colorbar(im, ax=axes[1], label="r")
names = corr.columns
axes[1].set_xticks(range(4), names, rotation=30, ha="right")
axes[1].set_yticks(range(4), names)
for i in range(4):
    for j in range(4):
        axes[1].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
axes[1].set_title("ax.imshow + fig.colorbar + ax.text", loc="left", fontsize=10)
fig.tight_layout()
save(fig, "04_heatmap.png")

# 12. Heatmap colour-scale trap -------------------------------------------------------------
pos = pd.DataFrame([[1.00, 0.68, 0.60], [0.68, 1.00, 0.49], [0.60, 0.49, 1.00]],
                   index=["price", "rating", "reviews"], columns=["price", "rating", "reviews"])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
sns.heatmap(pos, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[0], square=True)
axes[0].set_title("Default: colours stretched to 0.49…1.00\n0.49 looks 'cold' though it is positive",
                  loc="left", fontsize=10)
sns.heatmap(pos, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1], square=True)
axes[1].set_title("vmin=-1, vmax=1: blue now only means negative\nwhite means 0", loc="left", fontsize=10)
fig.tight_layout()
save(fig, "04_heatmap_scale_trap.png")

# 13. Pair plot ------------------------------------------------------------------------------
g = sns.pairplot(iris, hue="species", height=1.9, corner=False, plot_kws={"s": 18})
g.figure.suptitle("sns.pairplot(iris, hue='species'): every pair of columns at once", y=1.02, x=0.02, ha="left")
g.figure.savefig(os.path.join(OUT, "04_pairplot.png"), dpi=110, bbox_inches="tight")
plt.close(g.figure)

# 14. Subplots grid -------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
axes[0, 0].plot(MONTHS, SALES["Store A"], marker="o", color=BLUE)
axes[0, 0].set_title("axes[0, 0]: line", loc="left")
axes[0, 0].tick_params(axis="x", labelsize=8)
axes[0, 1].hist(times, bins=20, color=BLUE, edgecolor="white")
axes[0, 1].set_title("axes[0, 1]: histogram", loc="left")
axes[1, 0].scatter(iris["petal_length"], iris["petal_width"], s=12, color=BLUE)
axes[1, 0].set_title("axes[1, 0]: scatter", loc="left")
axes[1, 1].bar(modes, counts, color=BLUE)
axes[1, 1].set_title("axes[1, 1]: bar", loc="left")
fig.suptitle("fig, axes = plt.subplots(2, 2): one Figure, four Axes", x=0.01, ha="left")
fig.tight_layout()
save(fig, "04_subplots_grid.png")

# 15. Colormap families -----------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(9, 3.2))
grad = np.linspace(0, 1, 256)[None, :]
for ax, (cm, txt) in zip(axes, [("viridis", "Sequential (viridis): low → high, e.g. counts, temperature"),
                                ("coolwarm", "Diverging (coolwarm): negative ← 0 → positive, e.g. correlation"),
                                ("tab10", "Qualitative (tab10): unordered categories, e.g. species")]):
    if cm == "tab10":
        ax.imshow(np.arange(10)[None, :], aspect="auto", cmap=cm)
    else:
        ax.imshow(grad, aspect="auto", cmap=cm)
    ax.set_axis_off()
    ax.set_title(txt, loc="left", fontsize=10)
fig.tight_layout()
save(fig, "04_colormaps.png")

# 16. Misleading truncated axis -----------------------------------------------------------------
vals = [92, 95]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].bar(["Product X", "Product Y"], vals, color=[BLUE, ORANGE])
axes[0].set_ylim(90, 96)
axes[0].set_title("y starts at 90: Y looks 2.5× better", loc="left")
axes[1].bar(["Product X", "Product Y"], vals, color=[BLUE, ORANGE])
axes[1].set_ylim(0, 100)
axes[1].set_title("y starts at 0: a 3-point difference", loc="left")
for ax in axes:
    ax.set_ylabel("Satisfaction (%)")
fig.tight_layout()
save(fig, "04_misleading_axis.png")


# 17–19. Plotly snapshots via headless Chrome -------------------------------------------------------
def chrome_snapshot(fig, name, width=760, height=440):
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome is None:
        print(f"Chrome not found: skipped {name}")
        return
    fig.update_layout(width=width, height=height)
    with tempfile.TemporaryDirectory() as tmp:
        html = os.path.join(tmp, "fig.html")
        fig.write_html(html, include_plotlyjs=True, config={"displayModeBar": False})
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                        f"--window-size={width},{height}", f"--screenshot={os.path.join(OUT, name)}", html],
                       check=True, capture_output=True, timeout=120)


import plotly.express as px  # noqa: E402

fig = px.scatter(iris, x="petal_length", y="petal_width", color="species", hover_data=["sepal_length"],
                 title="px.scatter(iris, x=..., y=..., color='species')",
                 labels={"petal_length": "Petal length (cm)", "petal_width": "Petal width (cm)"})
chrome_snapshot(fig, "04_plotly_scatter.png")

long = pd.DataFrame([(m, s, v) for s, vs in SALES.items() for m, v in zip(MONTHS, vs)],
                    columns=["month", "store", "units"])
fig = px.line(long, x="month", y="units", color="store", markers=True,
              title="px.line(long, x='month', y='units', color='store', markers=True)")
chrome_snapshot(fig, "04_plotly_line.png")

rows = pd.DataFrame({"day": ["Mon", "Mon", "Mon", "Tue", "Tue"], "shop": ["A", "A", "B", "A", "B"],
                     "sales": [3, 4, 5, 2, 6]})
fig = px.bar(rows, x="day", y="sales", color="shop", barmode="group",
             title="px.bar on raw rows: Mon/A is two rectangles (3 + 4) piled into one bar of 7")
chrome_snapshot(fig, "04_plotly_bar_rows.png")

fig = px.box(iris, x="species", y="sepal_width", color="species", points="all",
             title="px.box(iris, x='species', y='sepal_width', color='species', points='all')")
chrome_snapshot(fig, "04_plotly_box.png")

print("done:", sorted(f for f in os.listdir(OUT) if f.startswith("04_")))
