"""Figures for Note 07 (Overfitting, polynomial regression, regularization). Writes ../images/07_*.png.

Run:  python3 figures_07.py
"""
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Rectangle
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "images")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, RED, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#c0392b", "#0b0b0b", "#52514e", "#ecebe8"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white"})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------- the running example (same as the note and the notebook) ----------------
def f(x):
    return np.sin(x) + 0.3 * x


rng = np.random.default_rng(21)
x = np.radians(np.arange(0, 361, 20))                # 19 angles: 0, 20, ..., 360 degrees
y = f(x) + rng.normal(0, 0.3, x.size)
x_test = np.radians(rng.uniform(0, 360, 500))
y_test = f(x_test) + rng.normal(0, 0.3, 500)
X, XT = x[:, None], x_test[:, None]
grid = np.linspace(0, 2 * np.pi, 600)[:, None]


def poly_model(d, reg):
    return make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False), StandardScaler(), reg)


def mse(a, b):
    return np.mean((a - b) ** 2)


# 1. fits by degree
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
labels = {1: "underfit", 3: "good fit", 9: "starting to overfit", 15: "overfit"}
for ax, d in zip(axes.ravel(), [1, 3, 9, 15]):
    m = poly_model(d, LinearRegression()).fit(X, y)
    ax.plot(grid, f(grid), color=AQUA, lw=2, label="true curve  sin(x) + 0.3x")
    ax.plot(grid, m.predict(grid), color=ORANGE, lw=2, label=f"degree-{d} fit")
    ax.scatter(x, y, color=BLUE, zorder=3, s=28, label="19 training points")
    sse = np.sum((y - m.predict(X)) ** 2)
    ax.set_title(f"degree {d} ({labels[d]})\ntrain SSE = {sse:.2f}   test MSE = {mse(y_test, m.predict(XT)):.3f}", fontsize=11)
    ax.set_ylim(-1.5, 3.5)
    ax.grid(color=GRID)
axes[0, 0].legend(fontsize=8, loc="upper left")
for ax in axes[1]:
    ax.set_xlabel("x (radians)")
for ax in axes[:, 0]:
    ax.set_ylabel("y")
fig.tight_layout()
save(fig, "07_fits_by_degree.png")

# 2. error vs degree (generalization curve against complexity)
degs = np.arange(1, 16)
tr, te, cvm = [], [], []
rkf = RepeatedKFold(n_splits=5, n_repeats=20, random_state=0)
for d in degs:
    m = poly_model(d, LinearRegression()).fit(X, y)
    tr.append(mse(y, m.predict(X)))
    te.append(mse(y_test, m.predict(XT)))
    cvm.append(-cross_val_score(poly_model(d, LinearRegression()), X, y, cv=rkf,
                                scoring="neg_mean_squared_error").mean())
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.semilogy(degs, tr, "o-", color=BLUE, label="training MSE")
ax.semilogy(degs, te, "s-", color=RED, label="test MSE (500 new points)")
ax.semilogy(degs, cvm, "^--", color=ORANGE, label="cross-validation MSE (5-fold x 20)")
ax.axhline(0.09, color=MUTED, ls=":", label="noise floor  σ² = 0.09")
best = degs[int(np.argmin(te))]
ax.axvline(best, color=AQUA, ls="--", lw=1)
ax.text(best + 0.2, 3, f"best test\nerror: degree {best}", color=AQUA, fontsize=9)
ax.text(1.2, 0.0025, "UNDERFIT\n(both errors high)", fontsize=9, color=MUTED)
ax.text(11, 0.0025, "OVERFIT\n(gap grows)", fontsize=9, color=MUTED)
ax.set_xlabel("polynomial degree (model complexity)")
ax.set_ylabel("mean squared error (log scale)")
ax.set_xticks(degs)
ax.legend(fontsize=8, loc="upper left")
ax.grid(color=GRID)
fig.tight_layout()
save(fig, "07_error_vs_degree.png")

# 3. generalization curve against training iterations (gradient descent on degree-15 features)
P = make_pipeline(StandardScaler(), PolynomialFeatures(15, include_bias=False), StandardScaler()).fit(X)
A, AT = P.transform(X), P.transform(XT)
w, b, lr = np.zeros(15), y.mean(), 0.05
eps, trl, val = [], [], []
for ep in range(1, 200_001):
    r = A @ w + b - y
    w -= lr * A.T @ r / len(y)
    b -= lr * r.mean()
    if ep % 50 == 0 or ep < 50:
        eps.append(ep)
        trl.append(np.mean(r ** 2))
        val.append(mse(y_test, AT @ w + b))
i = int(np.argmin(val))
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.semilogx(eps, trl, color=BLUE, lw=2, label="training loss (MSE)")
ax.semilogx(eps, val, color=ORANGE, lw=2, label="validation loss (MSE)")
ax.axvline(eps[i], color=AQUA, ls="--")
ax.text(eps[i] * 1.15, 0.24, f"early-stopping point\n≈ {eps[i]:,} iterations\nvalidation MSE {val[i]:.3f}", color=AQUA, fontsize=9)
ax.set_xlabel("training iterations (log scale)")
ax.set_ylabel("loss")
ax.set_title("Generalization curve: degree-15 model trained by gradient descent")
ax.legend()
ax.grid(color=GRID)
fig.tight_layout()
save(fig, "07_epochs_curve.png")

# 4. bias-variance: many training sets
R = np.random.default_rng(99)
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, d in zip(axes[:3], [1, 3, 15]):
    for t in range(30):
        yy = f(x) + R.normal(0, 0.3, x.size)
        ax.plot(grid, poly_model(d, LinearRegression()).fit(X, yy).predict(grid), color=ORANGE, alpha=0.35, lw=1)
    ax.plot(grid, f(grid), color=INK, lw=2.5, label="true curve")
    ax.set_ylim(-1.5, 3.5)
    ax.set_title(f"degree {d}: 30 fits from 30 training sets", fontsize=10)
    ax.set_xlabel("x (radians)")
    ax.grid(color=GRID)
axes[0].legend(fontsize=8)
R = np.random.default_rng(99)
dd = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
b2, vv = [], []
fg = f(grid.ravel())
for d in dd:
    Pr = np.array([poly_model(d, LinearRegression()).fit(X, f(x) + R.normal(0, 0.3, x.size)).predict(grid) for _ in range(300)])
    b2.append(np.mean((Pr.mean(0) - fg) ** 2))
    vv.append(Pr.var(0).mean())
ax = axes[3]
ax.semilogy(dd, b2, "o-", color=BLUE, label="bias²")
ax.semilogy(dd, vv, "s-", color=RED, label="variance")
ax.semilogy(dd, np.array(b2) + np.array(vv) + 0.09, "^-", color=INK, label="bias² + variance + σ²")
ax.set_xlabel("degree")
ax.set_title("the trade-off (300 training sets)", fontsize=10)
ax.legend(fontsize=8)
ax.grid(color=GRID)
fig.tight_layout()
save(fig, "07_bias_variance.png")

# 5. dartboard picture of bias and variance
fig, axes = plt.subplots(2, 2, figsize=(7, 7))
R = np.random.default_rng(5)
cases = [("low bias, low variance", (0, 0), 0.12), ("low bias, high variance", (0, 0), 0.45),
         ("high bias, low variance", (0.75, 0.55), 0.12), ("high bias, high variance", (0.75, 0.55), 0.45)]
for ax, (title, c, s) in zip(axes.ravel(), cases):
    for rad, col in [(1.5, "#f4f4f2"), (1.0, "#dfe9f6"), (0.5, "#b9d1ef"), (0.15, RED)]:
        ax.add_patch(Circle((0, 0), rad, color=col, ec=MUTED, lw=0.8))
    pts = R.normal(c, s, size=(12, 2))
    ax.scatter(pts[:, 0], pts[:, 1], color=INK, s=18, zorder=3)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10)
fig.suptitle("Bull's-eye = the true value; each dot = one model trained on a different sample", fontsize=10)
fig.tight_layout()
save(fig, "07_dartboard.png")

# 6. ridge fits for three alphas (degree 15)
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, a, lab in zip(axes, [1e-6, 0.1, 100], ["too small: still overfits", "about right", "too large: underfits"]):
    m = poly_model(15, Ridge(alpha=a)).fit(X, y)
    ax.plot(grid, f(grid), color=AQUA, lw=2, label="true curve")
    ax.plot(grid, m.predict(grid), color=ORANGE, lw=2, label="degree-15 Ridge fit")
    ax.scatter(x, y, color=BLUE, s=24, zorder=3)
    ax.set_title(f"alpha = {a:g} ({lab})\ntest MSE = {mse(y_test, m.predict(XT)):.3f}", fontsize=10)
    ax.set_ylim(-1.5, 3.5)
    ax.set_xlabel("x (radians)")
    ax.grid(color=GRID)
axes[0].legend(fontsize=8)
fig.tight_layout()
save(fig, "07_ridge_fits.png")

# 7. error vs alpha (Ridge and Lasso)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for ax, name, alphas in [(axes[0], "Ridge", np.logspace(-6, 3, 37)), (axes[1], "Lasso", np.logspace(-5, 0, 26))]:
    tr, te = [], []
    for a in alphas:
        reg = Ridge(alpha=a) if name == "Ridge" else Lasso(alpha=a, max_iter=200_000)
        m = poly_model(15, reg).fit(X, y)
        tr.append(mse(y, m.predict(X)))
        te.append(mse(y_test, m.predict(XT)))
    ax.loglog(alphas, tr, color=BLUE, lw=2, label="training MSE")
    ax.loglog(alphas, te, color=RED, lw=2, label="test MSE")
    k = int(np.argmin(te))
    ax.axvline(alphas[k], color=AQUA, ls="--", lw=1)
    ax.set_title(f"{name} on degree-15 features (best test MSE at alpha ≈ {alphas[k]:.2g})", fontsize=10)
    ax.set_xlabel("alpha (log scale)   →  stronger penalty")
    ax.set_ylabel("MSE (log scale)")
    ax.text(alphas[1], max(te) * 0.5, "overfit", color=MUTED)
    ax.text(alphas[-6], max(te) * 0.5, "underfit", color=MUTED)
    ax.legend(fontsize=8, loc="lower center")
    ax.grid(color=GRID)
fig.tight_layout()
save(fig, "07_alpha_curve.png")

# 8. coefficient paths (degree 9 for readability)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for ax, name, alphas in [(axes[0], "Ridge (L2)", np.logspace(-5, 3, 60)), (axes[1], "Lasso (L1)", np.logspace(-5, 0, 60))]:
    C = []
    for a in alphas:
        reg = Ridge(alpha=a) if name.startswith("Ridge") else Lasso(alpha=a, max_iter=200_000)
        C.append(poly_model(9, reg).fit(X, y)[-1].coef_)
    C = np.array(C)
    for j in range(C.shape[1]):
        ax.semilogx(alphas, C[:, j], lw=1.6, label=f"w{j + 1}")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("alpha (log scale)")
    ax.set_ylabel("coefficient value")
    ax.set_title(f"{name}: coefficients of a degree-9 model", fontsize=10)
    ax.set_ylim(-12, 12)
    ax.grid(color=GRID)
axes[1].legend(ncol=3, fontsize=7, loc="upper right")
fig.tight_layout()
save(fig, "07_coef_paths.png")

# 9. L1 vs L2 geometry
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
w_ols = np.array([1.6, 0.9])
W1, W2 = np.meshgrid(np.linspace(-2, 3, 400), np.linspace(-2, 3, 400))
H = np.array([[1.0, 0.45], [0.45, 0.6]])
D1, D2 = W1 - w_ols[0], W2 - w_ols[1]
Q = H[0, 0] * D1 ** 2 + 2 * H[0, 1] * D1 * D2 + H[1, 1] * D2 ** 2
for ax, kind in zip(axes, ["L1", "L2"]):
    if kind == "L1":
        t = 1.0
        ax.add_patch(Polygon([[t, 0], [0, t], [-t, 0], [0, -t]], closed=True, fc="#dfe9f6", ec=BLUE, lw=2))
        cands = [(s, 1 - abs(s)) for s in np.linspace(-1, 1, 4001)] + [(s, -(1 - abs(s))) for s in np.linspace(-1, 1, 4001)]
        title = "L1 (Lasso): |w1| + |w2| ≤ t  (diamond)"
    else:
        t = 1.0
        ax.add_patch(Circle((0, 0), t, fc="#dfe9f6", ec=BLUE, lw=2))
        th = np.linspace(0, 2 * np.pi, 8000)
        cands = list(zip(np.cos(th), np.sin(th)))
        title = "L2 (Ridge): w1² + w2² ≤ t²  (circle)"
    cands = np.array(cands)
    qv = H[0, 0] * (cands[:, 0] - w_ols[0]) ** 2 + 2 * H[0, 1] * (cands[:, 0] - w_ols[0]) * (cands[:, 1] - w_ols[1]) + H[1, 1] * (cands[:, 1] - w_ols[1]) ** 2
    best = cands[np.argmin(qv)]
    lev = np.min(qv)
    ax.contour(W1, W2, Q, levels=[lev / 4, lev, lev * 2, lev * 3.5], colors=ORANGE, linewidths=1.2)
    ax.plot(*w_ols, "o", color=ORANGE)
    ax.annotate("least-squares\nsolution (no penalty)", w_ols, (1.9, 2.2), fontsize=9, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.plot(*best, "o", color=RED, ms=8)
    ax.annotate(f"penalised solution\n({best[0]:.2f}, {best[1]:.2f})", best, (-1.9, 2.2), fontsize=9, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-2, 3)
    ax.set_ylim(-2, 3)
    ax.set_aspect("equal")
    ax.set_xlabel("w1")
    ax.set_ylabel("w2")
    ax.set_title(title, fontsize=10)
fig.tight_layout()
save(fig, "07_l1_l2_geometry.png")
print("L1/L2 geometry solutions computed")

# 10. k-fold diagram
fig, ax = plt.subplots(figsize=(9, 3.4))
k = 5
for i in range(k):
    for j in range(k):
        col = ORANGE if i == j else "#dfe9f6"
        ax.add_patch(Rectangle((j, k - 1 - i), 0.95, 0.8, fc=col, ec=MUTED))
        ax.text(j + 0.475, k - 1 - i + 0.4, "validate" if i == j else "train", ha="center", va="center", fontsize=8)
    ax.text(-0.15, k - 1 - i + 0.4, f"round {i + 1}", ha="right", va="center", fontsize=9)
    ax.text(k + 0.1, k - 1 - i + 0.4, f"→ score{i + 1}", ha="left", va="center", fontsize=9)
ax.text(k / 2, -0.5, "CV score = average of score1 … score5", ha="center", fontsize=10)
ax.set_xlim(-1.3, k + 1.2)
ax.set_ylim(-0.8, k)
ax.axis("off")
ax.set_title("5-fold cross-validation: every point is used for validation exactly once", fontsize=10)
fig.tight_layout()
save(fig, "07_kfold.png")
