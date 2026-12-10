# 10 · Diagonalization, Symmetric Matrices & Spectral Decomposition

> **Course:** Applied Mathematics for Data Science & AI · Dr. Arulalan Rajan
>
> **Lectures:** 17 October 2026 and 21 October 2026
>
> **Sources:** handwritten notes pp. 90–103 (typed in [00-Handwritten-Notes-Transcribed.md](00-Handwritten-Notes-Transcribed.md)); no transcript for these classes
>
> **Figures:** [`code/figures_10.py`](code/figures_10.py). Every number in this note was checked with NumPy/SymPy.
>
> **Builds on:** [Note 09](09-Eigenvalues-and-Eigenvectors.md) (eigenvalues & eigenvectors, pp. 82–89) and [Note 08](08-Dot-Product-Projections-Least-Squares.md) (dot product, projection matrices).
>
> **Level:** 🟢 Basic → 🟡 Intermediate → 🔴 Advanced / beyond the board. Sections 5, 6 and the 🔴 remarks go beyond what was written; they answer questions the board raised ("Decorrelation of features. *How?*") or explain things the board used without proof.

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [One-Minute Recap: Eigenvalues & Eigenvectors](#2-one-minute-recap-eigenvalues--eigenvectors-)
3. [Diagonalization: Building P and D](#3-diagonalization-building-p-and-d-)
4. [Powers and the Inverse for Free](#4-powers-and-the-inverse-for-free-)
5. [When Diagonalization Fails](#5-when-diagonalization-fails-)
6. [Diagonalization as Decorrelation](#6-diagonalization-as-decorrelation-)
7. [Warm-up: Two Projection Matrices](#7-warm-up-two-projection-matrices-)
8. [Real Symmetric Matrices](#8-real-symmetric-matrices-)
9. [Proof: Eigenvectors of Distinct Eigenvalues Are Orthogonal](#9-proof-eigenvectors-of-distinct-eigenvalues-are-orthogonal-)
10. [Quadratic Forms and Definiteness](#10-quadratic-forms-and-definiteness-)
11. [The Question: What Did A Do to (2, 3)?](#11-the-question-what-did-a-do-to-2-3-)
12. [Orthogonal Matrices: Inverse Equals Transpose](#12-orthogonal-matrices-inverse-equals-transpose-)
13. [Spectral Decomposition: A as a Sum of Projections](#13-spectral-decomposition-a-as-a-sum-of-projections-)
14. [Algebraic and Geometric Multiplicity](#14-algebraic-and-geometric-multiplicity-)
15. [Real-World Case Studies](#15--real-world-case-studies)
16. [Code Walkthrough](#16--code-walkthrough)
17. [Professor Emphasised](#17--professor-emphasised)
18. [Clarifications to the Board](#18--clarifications-to-the-board)
19. [Common Confusions](#19--common-confusions)
20. [Practice Problems](#20--practice-problems)
21. [Cheat Sheet](#21--cheat-sheet)
22. [Go Deeper: Curated Links](#22--go-deeper-curated-links)

---

## 1. Big Picture

[Note 09](09-Eigenvalues-and-Eigenvectors.md) found the special directions of a matrix: the **eigenvectors**, which the matrix only stretches (by a factor called the **eigenvalue**) and never turns. These two lectures ask: *what can we do with them?*

The answer is: almost everything. If you describe a vector in the eigenvector directions, a complicated matrix becomes a list of simple stretches. That one idea gives fast matrix powers, easy inverses, the shape of "bowl" functions in optimisation, and the decorrelation trick behind PCA (principal component analysis).

```mermaid
flowchart LR
    A["Eigenvectors and eigenvalues<br/>Av = λv  (Note 09)"] --> B["Diagonalization<br/>A = P D P⁻¹"]
    B --> C["Powers and inverse<br/>Aⁿ = P Dⁿ P⁻¹"]
    B --> D["Decorrelating data<br/>(PCA)"]
    A --> E["Symmetric matrices<br/>Aᵀ = A"]
    E --> F["Real eigenvalues,<br/>orthogonal eigenvectors"]
    F --> G["Quadratic forms<br/>xᵀAx: bowl or saddle?"]
    F --> H["Orthogonal P<br/>P⁻¹ = Pᵀ"]
    H --> I["Spectral decomposition<br/>A = λ₁uuᵀ + λ₂vvᵀ"]
    I --> J["What A does:<br/>project, scale, add"]
    B --> K["Multiplicity<br/>GM ≤ AM"]
```

| Idea from these lectures | Where it shows up in AI / data science |
|---|---|
| $`A = PDP^{-1}`$ | fast repeated application of a matrix: Markov chains, PageRank, recurrent models |
| Symmetric matrices | covariance matrices, $`X^\top X`$ in regression, kernel matrices, Hessians |
| Orthogonal eigenvectors | the axes of PCA; "uncorrelated" new features |
| Quadratic forms, definiteness | is a loss function a bowl (one minimum) or a saddle? convexity, second-derivative test |
| Spectral decomposition | low-rank approximation, compression, denoising |

---

## 2. One-Minute Recap: Eigenvalues & Eigenvectors 🟢

*(Full treatment in [Note 09](09-Eigenvalues-and-Eigenvectors.md).)*

**Intuition.** Think of a globe spinning on its axis. Every point moves, except the points on the axis: they stay on the same line. A matrix acting on vectors is similar: most vectors get turned to a new direction, but a few special directions are only stretched or shrunk. Those directions are the **eigenvectors**; the stretch factor is the **eigenvalue**.

**Definition.** For a square matrix $`A`$ (size $`n\times n`$, meaning $`n`$ rows and $`n`$ columns), a non-zero vector $`\vec u`$ is an **eigenvector** with **eigenvalue** $`\lambda`$ (a number, Greek letter "lambda") if

```math
A\vec u = \lambda\vec u .
```

The eigenvalues are the roots of the **characteristic equation** $`\det(A - \lambda I) = 0`$, where $`I`$ is the identity matrix (1s on the diagonal, 0s elsewhere) and $`\det`$ is the determinant.

**The running example of these lectures.**

```math
A = \begin{bmatrix}2&1\\1&2\end{bmatrix},\qquad
\det(A-\lambda I) = (2-\lambda)^2 - 1 = \lambda^2 - 4\lambda + 3 = (\lambda-3)(\lambda-1).
```

So $`\lambda_1 = 3`$ and $`\lambda_2 = 1`$. Check the eigenvectors:

```math
A\begin{pmatrix}1\\1\end{pmatrix} = \begin{pmatrix}3\\3\end{pmatrix} = 3\begin{pmatrix}1\\1\end{pmatrix},
\qquad
A\begin{pmatrix}1\\-1\end{pmatrix} = \begin{pmatrix}1\\-1\end{pmatrix} = 1\begin{pmatrix}1\\-1\end{pmatrix}.
```

![A maps the unit circle to an ellipse whose axes are the eigenvectors](images/10_circle_to_ellipse.png)

*The unit circle (left) after multiplying every point by $`A`$ (right). The direction $`(1,1)`$ is stretched 3 times, the direction $`(1,-1)`$ is unchanged, and the circle becomes an ellipse whose axes are exactly the eigenvectors.*

Two facts from [Note 09](09-Eigenvalues-and-Eigenvectors.md#7-two-free-checks-trace-and-determinant-) that we use below: **sum of eigenvalues = trace** (sum of the diagonal, $`2+2 = 4 = 3+1`$) and **product of eigenvalues = determinant** ($`4 - 1 = 3 = 3\times 1`$).

---

## 3. Diagonalization: Building P and D 🟢

**Board, p.90.**

### 3.1 The idea in plain words

Suppose you have to give instructions in a language you speak badly. A clever approach: translate the task into your own language, do it there (where it is easy), and translate the result back.

Diagonalization does exactly this for a matrix:

1. **Translate** the vector into "eigenvector coordinates" (how much of each eigenvector it contains).
2. **Do the easy job:** in those coordinates the matrix only stretches each coordinate by its eigenvalue. A matrix that only stretches coordinates is a **diagonal matrix** (numbers on the diagonal, zeros everywhere else).
3. **Translate back** to ordinary coordinates.

In symbols, step 1 is $`P^{-1}`$, step 2 is $`D`$, step 3 is $`P`$, and the whole thing is

```math
A = P\,D\,P^{-1}\qquad(\text{read right to left: first } P^{-1}, \text{ then } D, \text{ then } P).
```

### 3.2 The board's derivation, step by step

Let $`A`$ be $`n\times n`$ with eigenvalues $`\lambda_1,\dots,\lambda_n`$ and eigenvectors $`\vec u_1,\dots,\vec u_n`$, so $`A\vec u_i = \lambda_i\vec u_i`$ for each $`i`$.

**Step 1. Stack the eigenvectors as columns** of a matrix $`P`$:

```math
P = \begin{bmatrix}\vec u_1 & \vec u_2 & \cdots & \vec u_n\end{bmatrix}.
```

**Step 2. Multiply by $`A`$.** Multiplying a matrix by $`A`$ on the left multiplies each column by $`A`$:

```math
AP = \begin{bmatrix}A\vec u_1 & A\vec u_2 & \cdots & A\vec u_n\end{bmatrix}
   = \begin{bmatrix}\lambda_1\vec u_1 & \lambda_2\vec u_2 & \cdots & \lambda_n\vec u_n\end{bmatrix}.
```

**Step 3. Pull the numbers out into a diagonal matrix.** Multiplying $`P`$ on the right by a diagonal matrix scales each column of $`P`$ by the matching diagonal entry, so

```math
\begin{bmatrix}\lambda_1\vec u_1 & \cdots & \lambda_n\vec u_n\end{bmatrix}
= \underbrace{\begin{bmatrix}\vec u_1 & \cdots & \vec u_n\end{bmatrix}}_{P}
  \underbrace{\begin{bmatrix}\lambda_1 & & 0\\ & \ddots & \\ 0 & & \lambda_n\end{bmatrix}}_{D}
\quad\Longrightarrow\quad AP = PD .
```

**Step 4. Solve for $`D`$ or for $`A`$** (this needs $`P^{-1}`$, see §5):

```math
P^{-1}AP = P^{-1}PD = D \quad\Rightarrow\quad \boxed{D = P^{-1}AP}
\qquad\qquad
APP^{-1} = PDP^{-1} \quad\Rightarrow\quad \boxed{A = PDP^{-1}}
```

The first box is what the board calls **diagonalization of $`A`$**: a change of coordinates turns $`A`$ into the diagonal matrix $`D`$.

> ⚠️ **Order matters.** Column $`i`$ of $`P`$ must be the eigenvector belonging to the diagonal entry $`D_{ii}`$. Swap two columns of $`P`$ and you must swap the two eigenvalues in $`D`$.

### 3.3 Worked example: $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix}`$

From §2: $`\lambda_1 = 3`$ with $`(1,1)`$ and $`\lambda_2 = 1`$ with $`(1,-1)`$.

```math
P = \begin{bmatrix}1&1\\1&-1\end{bmatrix},\qquad D = \begin{bmatrix}3&0\\0&1\end{bmatrix}.
```

**Check $`AP = PD`$:**

```math
AP = \begin{bmatrix}2&1\\1&2\end{bmatrix}\begin{bmatrix}1&1\\1&-1\end{bmatrix} = \begin{bmatrix}3&1\\3&-1\end{bmatrix},
\qquad
PD = \begin{bmatrix}1\cdot3 & 1\cdot1\\ 1\cdot3 & -1\cdot1\end{bmatrix} = \begin{bmatrix}3&1\\3&-1\end{bmatrix}. \;\checkmark
```

**Find $`P^{-1}`$.** For a $`2\times2`$ matrix $`\begin{bmatrix}a&b\\c&d\end{bmatrix}`$, the inverse is $`\frac{1}{ad-bc}\begin{bmatrix}d&-b\\-c&a\end{bmatrix}`$ ([Note 01](01-Linear-Systems-Determinant-Inverse.md#7-the-inverse-matrix-)). Here $`ad - bc = -1-1 = -2`$:

```math
P^{-1} = \frac{1}{-2}\begin{bmatrix}-1&-1\\-1&1\end{bmatrix} = \begin{bmatrix}\tfrac12&\tfrac12\\[2pt]\tfrac12&-\tfrac12\end{bmatrix}.
```

**Rebuild $`A`$:**

```math
PDP^{-1} = \begin{bmatrix}3&1\\3&-1\end{bmatrix}\begin{bmatrix}\tfrac12&\tfrac12\\[2pt]\tfrac12&-\tfrac12\end{bmatrix}
= \begin{bmatrix}\tfrac32+\tfrac12 & \tfrac32-\tfrac12\\[2pt] \tfrac32-\tfrac12 & \tfrac32+\tfrac12\end{bmatrix}
= \begin{bmatrix}2&1\\1&2\end{bmatrix} = A.\;\checkmark
```

**And the other way, $`P^{-1}AP = D`$:** $`P^{-1}A = \begin{bmatrix}\tfrac32&\tfrac32\\[2pt]\tfrac12&-\tfrac12\end{bmatrix}`$, and multiplying by $`P`$ gives $`\begin{bmatrix}3&0\\0&1\end{bmatrix}`$. ✓

### 3.4 A non-symmetric example 🟡

Diagonalization is not only for symmetric matrices. Take $`B = \begin{bmatrix}4&1\\2&3\end{bmatrix}`$.

* Characteristic equation: $`(4-\lambda)(3-\lambda) - 2 = \lambda^2 - 7\lambda + 10 = (\lambda - 5)(\lambda - 2)`$, so $`\lambda = 5, 2`$.
* $`\lambda = 5`$: $`B - 5I = \begin{bmatrix}-1&1\\2&-2\end{bmatrix}`$ gives $`x_1 = x_2`$, eigenvector $`(1,1)`$.
* $`\lambda = 2`$: $`B - 2I = \begin{bmatrix}2&1\\2&1\end{bmatrix}`$ gives $`x_2 = -2x_1`$, eigenvector $`(1,-2)`$.

```math
P = \begin{bmatrix}1&1\\1&-2\end{bmatrix},\quad D = \begin{bmatrix}5&0\\0&2\end{bmatrix},\quad
P^{-1} = \begin{bmatrix}\tfrac23&\tfrac13\\[2pt]\tfrac13&-\tfrac13\end{bmatrix},\quad PDP^{-1} = B.\;\checkmark
```

Notice $`(1,1)\cdot(1,-2) = -1 \ne 0`$: these eigenvectors are **not** perpendicular. Keep that in mind; for symmetric matrices they always will be (§8).

---

## 4. Powers and the Inverse for Free 🟢

**Board, p.91.**

### 4.1 Powers

Multiplying $`A`$ by itself, the inner $`P^{-1}P`$ pairs cancel:

```math
A^2 = (PDP^{-1})(PDP^{-1}) = PD\underbrace{P^{-1}P}_{I}DP^{-1} = PD^2P^{-1},
\qquad A^3 = PD^3P^{-1},\quad\dots\quad \boxed{A^n = PD^nP^{-1}}
```

**Why this is a big deal.** Powering a diagonal matrix is just powering numbers:

```math
D^n = \begin{bmatrix}\lambda_1^n & 0\\ 0 & \lambda_2^n\end{bmatrix}.
```

Instead of $`n-1`$ full matrix multiplications you do two (one by $`P`$, one by $`P^{-1}`$), whatever $`n`$ is.

**Worked example: $`A^5`$** for $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix}`$. $`D^5 = \text{diag}(3^5, 1^5) = \text{diag}(243, 1)`$:

```math
A^5 = \begin{bmatrix}1&1\\1&-1\end{bmatrix}\begin{bmatrix}243&0\\0&1\end{bmatrix}\begin{bmatrix}\tfrac12&\tfrac12\\[2pt]\tfrac12&-\tfrac12\end{bmatrix}
= \begin{bmatrix}243&1\\243&-1\end{bmatrix}\begin{bmatrix}\tfrac12&\tfrac12\\[2pt]\tfrac12&-\tfrac12\end{bmatrix}
= \begin{bmatrix}122&121\\121&122\end{bmatrix}.
```

(Multiplying $`A`$ by itself five times gives the same matrix; checked in code.) In general, $`A^n = \frac12\begin{bmatrix}3^n+1 & 3^n-1\\ 3^n-1 & 3^n+1\end{bmatrix}`$.

> 💡 **The biggest eigenvalue wins.** For large $`n`$, $`3^n`$ swamps $`1^n`$, so $`A^n`$ looks more and more like $`3^n`$ times the projection onto $`(1,1)`$. This is why repeatedly applying a matrix pushes every vector towards the top eigenvector: the idea behind PageRank and the "power method" (§15.2).

### 4.2 The inverse

Inverting a product reverses the order ("socks and shoes": you put socks on first and take them off last): $`(XYZ)^{-1} = Z^{-1}Y^{-1}X^{-1}`$. So

```math
A^{-1} = (PDP^{-1})^{-1} = (P^{-1})^{-1}D^{-1}P^{-1} = \boxed{PD^{-1}P^{-1}},
\qquad D^{-1} = \begin{bmatrix}1/\lambda_1 & 0\\ 0 & 1/\lambda_2\end{bmatrix}.
```

**Worked example.** $`D^{-1} = \text{diag}(\tfrac13, 1)`$:

```math
A^{-1} = \begin{bmatrix}1&1\\1&-1\end{bmatrix}\begin{bmatrix}\tfrac13&0\\0&1\end{bmatrix}\begin{bmatrix}\tfrac12&\tfrac12\\[2pt]\tfrac12&-\tfrac12\end{bmatrix}
= \begin{bmatrix}\tfrac23&-\tfrac13\\[2pt]-\tfrac13&\tfrac23\end{bmatrix}.
```

Check: $`A A^{-1} = \begin{bmatrix}\tfrac43-\tfrac13 & -\tfrac23+\tfrac23\\[2pt] \tfrac23-\tfrac23 & -\tfrac13+\tfrac43\end{bmatrix} = I`$. ✓

> ⚠️ $`D^{-1}`$ needs $`1/\lambda_i`$ for every eigenvalue, so **$`A`$ is invertible exactly when no eigenvalue is 0.** (A zero eigenvalue means some direction is crushed to $`\vec 0`$, and you cannot undo that.)

**Pattern worth remembering:** $`A^n`$ and $`A^{-1}`$ have the **same eigenvectors** as $`A`$, with eigenvalues $`\lambda^n`$ and $`1/\lambda`$.

---

## 5. When Diagonalization Fails 🟡

Everything above needed $`P^{-1}`$, so **$`P`$ must be invertible**, which means its $`n`$ columns (the eigenvectors) must be **linearly independent** (none is a combination of the others; [Note 04](04-Span-Independence-Basis-Dimension.md#6-linear-independence-)). Two things can go wrong.

**(a) Not enough eigenvectors: the shear** $`S = \begin{bmatrix}1&1\\0&1\end{bmatrix}`$ ([Note 09](09-Eigenvalues-and-Eigenvectors.md#8-three-behaviours-symmetric-shear-rotation-), p.87).

* Characteristic equation: $`(1-\lambda)^2 = 0`$, so $`\lambda = 1`$ twice.
* Eigenvectors: $`S - I = \begin{bmatrix}0&1\\0&0\end{bmatrix}`$, so $`x_2 = 0`$: only the direction $`(1,0)`$.

We need two independent columns for $`P`$ but have only one direction. **The shear cannot be diagonalized.** Such a matrix is called **defective**. (§14 measures this exactly with multiplicities.)

**(b) No real eigenvalues: the 90° rotation** $`R = \begin{bmatrix}0&-1\\1&0\end{bmatrix}`$. Its characteristic equation is $`\lambda^2 + 1 = 0`$, so $`\lambda = \pm i`$ (imaginary). A rotation turns *every* direction, so no real vector keeps its direction. 🔴 Allowing complex numbers, $`R`$ *is* diagonalizable (two distinct eigenvalues $`\pm i`$), but not with real $`P`$ and $`D`$.

**A useful sufficient condition** 🔴: if the $`n`$ eigenvalues are all **different**, the eigenvectors are automatically independent and $`A`$ is diagonalizable. The converse is false: the identity $`I`$ has the eigenvalue 1 repeated, yet it is already diagonal.

---

## 6. Diagonalization as Decorrelation 🔴

**Board, p.91:** *"Diagonalization of A ⇒ Decorrelation of features. How?"* The board left this as a question. Here is the answer.

### 6.1 What "correlated features" means

Imagine a dataset of people with two features: height and weight. Tall people tend to be heavier, so the two features move together; they are **correlated**. Correlated features carry overlapping information, which makes models harder to interpret and some algorithms unstable.

The **covariance matrix** $`S`$ summarises this. If the data are centred (the mean of each feature subtracted) and stored as rows of a matrix $`X`$ with $`N`$ rows,

```math
S = \frac{1}{N}X^\top X,\qquad
S_{jj} = \text{variance of feature } j,\qquad
S_{jk} = \text{covariance of features } j \text{ and } k .
```

A non-zero off-diagonal entry means the two features are correlated. $`S`$ is always **symmetric** ($`S_{jk} = S_{kj}`$). (Statistics courses often divide by $`N-1`$ instead of $`N`$; this changes every entry by the same factor and does not affect anything below.)

### 6.2 The trick

**Goal:** new features with a **diagonal** covariance matrix, i.e. uncorrelated.

Diagonalize the symmetric matrix $`S = QDQ^\top`$, where the columns of $`Q`$ are unit-length, perpendicular eigenvectors (possible because $`S`$ is symmetric, §12). Define new features by rotating each data point into eigenvector coordinates, $`\vec z = Q^\top\vec x`$ (for the whole dataset, $`Z = XQ`$). Then

```math
S_Z = \frac1N Z^\top Z = \frac1N Q^\top X^\top X Q = Q^\top S Q = Q^\top(QDQ^\top)Q = D .
```

**The covariance of the new features is the diagonal matrix $`D`$:** the new features are uncorrelated, and their variances are the eigenvalues. This is exactly **PCA**; the eigenvectors are the "principal components".

### 6.3 Worked example (four points)

Data (already centred): $`(-2,-1),\ (-1,-2),\ (1,2),\ (2,1)`$.

* $`S_{11} = \frac{4+1+1+4}{4} = 2.5`$, $`S_{22} = 2.5`$, $`S_{12} = \frac{2+2+2+2}{4} = 2`$, so $`S = \begin{bmatrix}2.5&2\\2&2.5\end{bmatrix}`$.
* Eigenvalues: $`2.5 \pm 2`$, i.e. $`4.5`$ and $`0.5`$; eigenvectors $`(1,1)/\sqrt2`$ and $`(1,-1)/\sqrt2`$.
* New features: $`z_1 = (x_1 + x_2)/\sqrt2`$, $`z_2 = (x_1 - x_2)/\sqrt2`$. For the four points: $`z_1 = -\tfrac{3}{\sqrt2}, -\tfrac{3}{\sqrt2}, \tfrac{3}{\sqrt2}, \tfrac{3}{\sqrt2}`$ and $`z_2 = -\tfrac{1}{\sqrt2}, \tfrac{1}{\sqrt2}, -\tfrac{1}{\sqrt2}, \tfrac{1}{\sqrt2}`$.
* Variance of $`z_1`$: $`\frac{4\times 9/2}{4} = 4.5`$. Variance of $`z_2`$: $`\frac{4\times 1/2}{4} = 0.5`$. Covariance: $`\frac{1}{4}\left(\tfrac32 - \tfrac32 - \tfrac32 + \tfrac32\right) = 0`$.

So $`S_Z = \begin{bmatrix}4.5&0\\0&0.5\end{bmatrix} = D`$. ✓ Almost all the spread (4.5 out of 5) lies along $`z_1`$: keeping only $`z_1`$ loses little information. That is dimensionality reduction.

![Correlated cloud and the same cloud rotated into its eigenbasis](images/10_decorrelation.png)

*400 random points with covariance close to the example's. Left: the features are correlated (off-diagonal ≈ 2.01). Right: after rotating into the eigenvector coordinates, the off-diagonal entry is 0.00 and the variances are the eigenvalues 4.52 and 0.50.*

---

## 7. Warm-up: Two Projection Matrices 🟢

**Board, p.92.** *Find the matrix that projects every 2-D vector onto (a) $`\vec u = (1,0)`$, (b) $`\vec v = (1,1)`$.*

Use the formula from [Note 08](08-Dot-Product-Projections-Least-Squares.md): the projection onto $`\vec v`$ is $`P = \frac{\vec v\vec v^\top}{\vec v^\top\vec v}`$.

```math
\text{(a)}\ \frac{1}{1}\begin{bmatrix}1\\0\end{bmatrix}\begin{bmatrix}1&0\end{bmatrix} = \begin{bmatrix}1&0\\0&0\end{bmatrix},
\qquad
\text{(b)}\ \frac{1}{2}\begin{bmatrix}1\\1\end{bmatrix}\begin{bmatrix}1&1\end{bmatrix} = \frac12\begin{bmatrix}1&1\\1&1\end{bmatrix}.
```

**Their eigenvalues are 1 and 0**, and this makes sense geometrically:

| Matrix | Eigenvalue 1 (kept as is) | Eigenvalue 0 (crushed to 0) |
|---|---|---|
| $`\begin{bmatrix}1&0\\0&0\end{bmatrix}`$ | $`(1,0)`$: already on the line | $`(0,1)`$: perpendicular, its shadow is a point |
| $`\frac12\begin{bmatrix}1&1\\1&1\end{bmatrix}`$ | $`(1,1)`$ | $`(1,-1)`$ |

Both matrices are **symmetric**, and in both the two eigenvectors are **perpendicular**. That is not a coincidence; it is the subject of the next two sections. These two projection matrices will also come back as the building blocks of §13.

---

## 8. Real Symmetric Matrices 🟢

**Board, pp.92–93.**

### 8.1 Definition

A matrix is **symmetric** if it equals its own transpose: $`A^\top = A`$. (The transpose $`A^\top`$ swaps rows and columns.) Visually, the matrix is a mirror image of itself across the main diagonal: entry $`(i,j)`$ equals entry $`(j,i)`$. "Real" means every entry is a real number. The board writes **RSM** for "real symmetric matrix".

| Matrix | Symmetric? | Eigenvalues |
|---|---|---|
| $`\begin{bmatrix}2&1\\1&2\end{bmatrix}`$ | ✓ | 3, 1 |
| $`\begin{bmatrix}1&0\\0&0\end{bmatrix}`$ (projection onto the $`x_1`$-axis) | ✓ | 1, 0 |
| $`\begin{bmatrix}0&-1\\1&0\end{bmatrix}`$ (90° rotation) | ✗ ($`-1 \ne 1`$) | $`\pm i`$ (not real) |

The board also notes $`A^2 = A\cdot A = A^\top A`$: true here **because** $`A^\top = A`$. (For a non-symmetric matrix, $`A^\top A`$ and $`A^2`$ are different.)

**Why data science is full of symmetric matrices:** covariance matrices, $`X^\top X`$ in regression, distance and similarity (kernel) matrices, and Hessians (matrices of second derivatives) are all symmetric.

### 8.2 Two facts the board boxed

> **Fact 1.** The eigenvalues of a real symmetric matrix are **always real**.
>
> **Fact 2.** Eigenvectors that belong to **distinct** eigenvalues of a real symmetric matrix are **always orthogonal** (perpendicular: their dot product is 0).

**Board examples (p.93):**

| | $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix}`$ | $`A = \begin{bmatrix}1&0\\0&0\end{bmatrix}`$ |
|---|---|---|
| $`\lambda_1`$, eigenvector $`\vec u`$ | 3, $`(1,1)`$ | 1, $`(1,0)`$ |
| $`\lambda_2`$, eigenvector $`\vec v`$ | 1, $`(1,-1)`$ | 0, $`(0,1)`$ |
| $`\vec u\cdot\vec v`$ | $`1 - 1 = 0`$ ✓ | $`0`$ ✓ |

Compare the non-symmetric $`B`$ of §3.4, whose eigenvectors $`(1,1)`$ and $`(1,-2)`$ had dot product $`-1`$.

### 8.3 Why Fact 1 holds (2×2 case) 🔴

The board states Fact 1 without proof. For $`A = \begin{bmatrix}a&b\\b&c\end{bmatrix}`$ the characteristic equation is

```math
\lambda^2 - (a+c)\lambda + (ac - b^2) = 0 .
```

A quadratic $`\lambda^2 + p\lambda + q = 0`$ has real roots exactly when its **discriminant** $`p^2 - 4q`$ (the "$`b^2 - 4ac`$" of school algebra, renamed so it does not clash with the matrix entries) is $`\ge 0`$. Here $`p = -(a+c)`$ and $`q = ac - b^2`$, so the discriminant is

```math
(a+c)^2 - 4(ac - b^2) = a^2 - 2ac + c^2 + 4b^2 = (a-c)^2 + 4b^2 \;\ge\; 0,
```

a sum of squares, which can never be negative. So both eigenvalues are real. (It equals 0 only when $`a = c`$ and $`b = 0`$, i.e. $`A = aI`$, which has the eigenvalue $`a`$ twice.) Compare the rotation: there the off-diagonal entries are $`-1`$ and $`+1`$, not equal, and the discriminant is $`-4`$.

---

## 9. Proof: Eigenvectors of Distinct Eigenvalues Are Orthogonal 🟡

**Board, pp.94–95.** Let $`A`$ be a $`2\times2`$ real symmetric matrix ($`A^\top = A`$) with eigenvalues $`\lambda_1 \ne \lambda_2`$ and eigenvectors $`\vec u`$, $`\vec v`$:

```math
A\vec u = \lambda_1\vec u \quad (1),\qquad A\vec v = \lambda_2\vec v \quad (2).
```

**Tools used** (both on the board): the dot product can be written as a matrix product, $`\vec x\cdot\vec y = x^\top y = y^\top x`$; and the transpose of a product reverses the order, $`(AB)^\top = B^\top A^\top`$.

**Idea:** compute the single number $`v^\top A u`$ in two different ways and compare.

| Step | Statement | Reason |
|:-:|---|---|
| 1 | $`v^\top(A u) = v^\top(\lambda_1 u) = \lambda_1\,(v^\top u)`$ | take the dot product of (1) with $`\vec v`$ |
| 2 | $`v^\top A u = v^\top A^\top u`$ | $`A = A^\top`$ (symmetric) |
| 3 | $`v^\top A^\top u = (Av)^\top u`$ | $`(Av)^\top = v^\top A^\top`$ |
| 4 | $`(Av)^\top u = (\lambda_2 v)^\top u = \lambda_2\,(v^\top u)`$ | use (2) |
| 5 | $`\lambda_2\,(v^\top u) = \lambda_1\,(v^\top u)`$ | steps 1 and 4 compute the same number |
| 6 | $`(\lambda_2 - \lambda_1)\,(v^\top u) = 0`$ | move everything to one side; both factors are scalars |
| 7 | $`v^\top u = 0`$ | $`\lambda_2 - \lambda_1 \ne 0`$, and a product of two numbers is 0 only if one of them is 0 |

So $`\vec u\cdot\vec v = 0`$: **the eigenvectors are orthogonal.** ∎

**Where symmetry was used:** only in step 2. Without $`A^\top = A`$ the argument breaks, which is why $`B`$ in §3.4 has non-perpendicular eigenvectors. Nothing in the proof used the size 2, so it works for any $`n\times n`$ symmetric matrix.

> 🔴 **What if the eigenvalues are equal?** Then step 7 fails (we would be dividing by 0), and two eigenvectors of the same eigenvalue need not be perpendicular. For example every vector is an eigenvector of $`I`$, including $`(1,0)`$ and $`(1,1)`$. But for a symmetric matrix one can always **choose** perpendicular ones (for $`I`$: $`(1,0)`$ and $`(0,1)`$). This is the **spectral theorem**: every real symmetric matrix has a full set of orthonormal eigenvectors (unit length and mutually perpendicular; §12). See the 3×3 example in §14.

---

## 10. Quadratic Forms and Definiteness 🟡

**Board, pp.95–96.**

### 10.1 What a quadratic form is

For a symmetric $`A = \begin{bmatrix}a&b\\b&c\end{bmatrix}`$ and $`\vec x = (x_1, x_2)`$, the **quadratic form** is the number $`x^\top A x`$. Multiply it out in two steps:

```math
A\vec x = \begin{pmatrix}a x_1 + b x_2\\ b x_1 + c x_2\end{pmatrix},\qquad
x^\top(A\vec x) = x_1(a x_1 + b x_2) + x_2(b x_1 + c x_2) = a x_1^2 + 2b\,x_1x_2 + c x_2^2 .
```

Every term has total degree 2 (that is what "quadratic" means): a squared term for each variable plus a cross term. Note the **2** in front of $`b`$: the off-diagonal entry appears twice in the matrix.

**Analogy.** Think of $`x^\top Ax`$ as the height of a landscape above the point $`(x_1, x_2)`$. The origin always has height 0. The question is the *shape* around it: a bowl (every direction goes up), a dome (every direction goes down), a saddle (up in some directions, down in others), or a flat-bottomed valley.

### 10.2 The classification

| Name | Condition on $`x^\top A x`$ | Eigenvalue test (symmetric $`A`$) | Shape |
|---|---|---|---|
| **Positive definite** | $`> 0`$ for every $`\vec x \ne \vec 0`$ | all $`\lambda_i > 0`$ | bowl |
| **Negative definite** | $`< 0`$ for every $`\vec x \ne \vec 0`$ | all $`\lambda_i < 0`$ | dome |
| **Indefinite** | positive for some $`\vec x`$, negative for others | some $`\lambda > 0`$ and some $`\lambda < 0`$ | saddle |
| **Positive semidefinite** | $`\ge 0`$ for every $`\vec x`$ | all $`\lambda_i \ge 0`$ | bowl or flat valley |
| **Negative semidefinite** | $`\le 0`$ for every $`\vec x`$ | all $`\lambda_i \le 0`$ | dome or flat ridge |

The board's table (p.96) lists the sign combinations of $`(\lambda_1, \lambda_2)`$: $`(+,+)`$ positive definite; $`(+,-)`$ or $`(-,+)`$ indefinite; $`(-,-)`$ negative definite; $`(0, >0)`$ or $`(>0, 0)`$ positive semidefinite; $`(0, <0)`$ or $`(<0, 0)`$ negative semidefinite.

### 10.3 Why the eigenvalues decide 🟡

Write $`A = QDQ^\top`$ with orthonormal eigenvectors (§12) and let $`\vec y = Q^\top\vec x`$ be the coordinates of $`\vec x`$ along the eigenvectors. Then

```math
x^\top A x = x^\top Q D Q^\top x = (Q^\top x)^\top D\,(Q^\top x) = y^\top D y = \lambda_1 y_1^2 + \lambda_2 y_2^2 .
```

In eigen-coordinates **the cross term disappears**: the form is a weighted sum of squares, and the weights are the eigenvalues. Squares are never negative, so the signs of the $`\lambda`$s decide everything.

**Check with numbers:** $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix}`$, $`\vec x = (2,3)`$.

* Directly: $`2(4) + 2(1)(2)(3) + 2(9) = 8 + 12 + 18 = 38`$.
* Eigen-coordinates: $`y_1 = \frac{2+3}{\sqrt2} = \frac{5}{\sqrt2}`$, $`y_2 = \frac{2-3}{\sqrt2} = -\frac{1}{\sqrt2}`$, so $`3\cdot\frac{25}{2} + 1\cdot\frac12 = \frac{76}{2} = 38`$. ✓

### 10.4 Four examples

| $`A`$ | $`x^\top Ax`$ | Eigenvalues | Type | Test vectors |
|---|---|---|---|---|
| $`\begin{bmatrix}2&1\\1&2\end{bmatrix}`$ | $`2x_1^2 + 2x_1x_2 + 2x_2^2`$ | 3, 1 | positive definite | always $`>0`$ away from 0 |
| $`\begin{bmatrix}1&2\\2&1\end{bmatrix}`$ | $`x_1^2 + 4x_1x_2 + x_2^2`$ | 3, −1 | indefinite | $`(1,1)\mapsto 6`$, $`(1,-1)\mapsto -2`$ |
| $`\begin{bmatrix}1&1\\1&1\end{bmatrix}`$ | $`x_1^2 + 2x_1x_2 + x_2^2 = (x_1+x_2)^2`$ | 2, 0 | positive semidefinite | $`(1,-1)\mapsto 0`$ |
| $`\begin{bmatrix}-2&-1\\-1&-2\end{bmatrix}`$ | $`-2x_1^2 - 2x_1x_2 - 2x_2^2`$ | −1, −3 | negative definite | always $`<0`$ away from 0 |

![The four quadratic-form shapes as contour maps](images/10_quadratic_forms.png)

*Contour maps of $`x^\top Ax`$ for the four matrices. Red is positive, blue negative. The saddle (second panel) is positive along $`(1,1)`$ and negative along $`(1,-1)`$; the black lines are where it equals 0. The semidefinite valley (third panel) is exactly 0 along the whole line $`x_1 + x_2 = 0`$.*

**Shortcut for 2×2** 🔴: since $`\lambda_1\lambda_2 = \det A`$ and $`\lambda_1 + \lambda_2 = a + c`$, a symmetric $`2\times2`$ matrix is positive definite exactly when $`a > 0`$ and $`ac - b^2 > 0`$.

**Why AI cares:**

* **Optimisation.** Near a critical point, a function looks like its quadratic form built from the **Hessian** (the symmetric matrix of second derivatives). Positive definite Hessian ⇒ a minimum (bowl); indefinite ⇒ a saddle point. Deep-network training spends much of its time near saddle points.
* **Convexity of least squares.** For any matrix $`X`$, $`x^\top(X^\top X)x = (Xx)^\top(Xx) = \lVert Xx\rVert^2 \ge 0`$: $`X^\top X`$ is always positive semidefinite, so the squared-error loss is a bowl with no false minima.
* **Covariance matrices** are always positive semidefinite (a variance can't be negative).

---

## 11. The Question: What Did A Do to (2, 3)? 🟢

**Board, pp.96–97.**

```math
A = \begin{bmatrix}2&1\\1&2\end{bmatrix},\quad \vec x = \begin{pmatrix}2\\3\end{pmatrix},\quad
A\vec x = \begin{pmatrix}2\cdot2 + 1\cdot3\\ 1\cdot2 + 2\cdot3\end{pmatrix} = \begin{pmatrix}7\\8\end{pmatrix}.
```

> **Q (board):** *What did $`A`$ do to $`(2,3)`$ that resulted in $`(7,8)`$?*

The arithmetic tells us *what* came out but not *why*. The board's plan: write $`A = PDP^{-1}`$ with the eigenvectors in $`P`$, and read off the action. The full derivation is §13; here is the answer with numbers, in three steps.

Use unit-length eigenvectors $`\hat u = \frac{1}{\sqrt2}(1,1)`$ (eigenvalue 3) and $`\hat v = \frac{1}{\sqrt2}(1,-1)`$ (eigenvalue 1). (A hat, as in $`\hat u`$, marks a vector of length 1.)

**Step 1. Split $`\vec x`$ into its eigen-directions** (project onto each; [Note 08](08-Dot-Product-Projections-Least-Squares.md#5-projection-of-a-vector-onto-a-vector-)):

```math
\hat u\cdot\vec x = \tfrac{5}{\sqrt2}\ \Rightarrow\ \text{part along } \hat u = \tfrac{5}{\sqrt2}\hat u = (2.5,\ 2.5);
\qquad
\hat v\cdot\vec x = -\tfrac{1}{\sqrt2}\ \Rightarrow\ \text{part along } \hat v = (-0.5,\ 0.5).
```

Check: $`(2.5, 2.5) + (-0.5, 0.5) = (2, 3)`$. ✓

**Step 2. Scale each part by its eigenvalue:** $`3\times(2.5, 2.5) = (7.5, 7.5)`$ and $`1\times(-0.5, 0.5) = (-0.5, 0.5)`$.

**Step 3. Add:** $`(7.5, 7.5) + (-0.5, 0.5) = (7, 8)`$. ✓

> **Answer:** $`A`$ tripled the part of $`\vec x`$ that points along $`(1,1)`$ and left the part along $`(1,-1)`$ unchanged.

![Splitting (2,3) into eigen-directions, scaling, and adding back](images/10_two_three_to_seven_eight.png)

*Left: $`\vec x = (2,3)`$ split into $`(2.5, 2.5)`$ along $`(1,1)`$ and $`(-0.5, 0.5)`$ along $`(1,-1)`$ (dashed lines). Middle: the first piece is tripled to $`(7.5, 7.5)`$, the second kept. Right: adding them gives $`A\vec x = (7,8)`$.*

---

## 12. Orthogonal Matrices: Inverse Equals Transpose 🟡

**Board, pp.98–99.** Let $`A`$ be a $`2\times2`$ real symmetric matrix with distinct eigenvalues $`\lambda_1 \ne \lambda_2`$ and eigenvectors $`\vec u = (u_1,u_2)`$, $`\vec v = (v_1, v_2)`$. By §9 they are orthogonal. Put them in $`P = \begin{bmatrix}u_1&v_1\\u_2&v_2\end{bmatrix}`$ and compute $`P^\top P`$:

```math
P^\top P = \begin{bmatrix}u_1&u_2\\v_1&v_2\end{bmatrix}\begin{bmatrix}u_1&v_1\\u_2&v_2\end{bmatrix}
= \begin{bmatrix}u_1^2+u_2^2 & u_1v_1+u_2v_2\\ u_1v_1+u_2v_2 & v_1^2+v_2^2\end{bmatrix}
= \begin{bmatrix}\lVert\vec u\rVert^2 & \vec u\cdot\vec v\\ \vec u\cdot\vec v & \lVert\vec v\rVert^2\end{bmatrix}
= \begin{bmatrix}\lVert\vec u\rVert^2 & 0\\ 0 & \lVert\vec v\rVert^2\end{bmatrix}.
```

Here $`\lVert\vec u\rVert = \sqrt{u_1^2 + u_2^2}`$ is the length of $`\vec u`$. Entry $`(i,j)`$ of $`P^\top P`$ is the dot product of column $`i`$ with column $`j`$, so perpendicular columns give zeros off the diagonal.

**Scale each eigenvector to length 1** (divide it by its length; it is still an eigenvector). Then the diagonal entries become 1 and

```math
P^\top P = I \quad\Longrightarrow\quad \boxed{P^{-1} = P^\top}.
```

A square matrix whose columns are **unit length and mutually perpendicular** (orthonormal) is called an **orthogonal matrix**. (The name is historical; "orthonormal matrix" would describe it better.) We will write $`Q`$ for such a matrix.

**Example.** For $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix}`$: unscaled $`P = \begin{bmatrix}1&1\\1&-1\end{bmatrix}`$ gives $`P^\top P = \begin{bmatrix}2&0\\0&2\end{bmatrix}`$ (both lengths are $`\sqrt2`$). Scaled:

```math
Q = \frac{1}{\sqrt2}\begin{bmatrix}1&1\\1&-1\end{bmatrix},\qquad Q^\top Q = I,\qquad A = QDQ^\top .
```

**Why this matters:**

* **No inverse to compute.** Inverting a matrix is expensive and can be numerically unstable; transposing is free.
* **Lengths and angles are preserved.** $`\lVert Q\vec x\rVert^2 = x^\top Q^\top Q x = x^\top x = \lVert\vec x\rVert^2`$. An orthogonal matrix is a rotation or a reflection: it moves vectors rigidly. Example: $`Q(3,4) = \left(\tfrac{7}{\sqrt2}, -\tfrac{1}{\sqrt2}\right)`$, length $`\sqrt{\tfrac{49}{2} + \tfrac12} = 5 = \lVert(3,4)\rVert`$. ✓ (This particular $`Q`$ has determinant $`-1`$: it is a reflection across the line at 22.5°.)

So **every real symmetric matrix can be written $`A = QDQ^\top`$**: rotate (or reflect) into the eigen-axes, stretch along each axis, rotate back.

---

## 13. Spectral Decomposition: A as a Sum of Projections 🟡

**Board, pp.100–102.**

### 13.1 The derivation

The board starts from a general $`2\times2`$ symmetric matrix $`A = \begin{bmatrix}a_{11}&a_{12}\\a_{12}&a_{22}\end{bmatrix}`$ with distinct eigenvalues, and unit eigenvectors $`\vec u`$, $`\vec v`$ in $`P = \begin{bmatrix}u_1&v_1\\u_2&v_2\end{bmatrix}`$ (so $`P^{-1} = P^\top`$ by §12). Follow $`A\vec x`$ through the product $`PDP^\top\vec x`$ from right to left:

```math
\begin{aligned}
A\vec x &= \begin{bmatrix}\vec u & \vec v\end{bmatrix}\begin{bmatrix}\lambda_1&0\\0&\lambda_2\end{bmatrix}\begin{bmatrix}u^\top\\ v^\top\end{bmatrix}\vec x
&&\text{(rows of } P^\top \text{ are } u^\top, v^\top)\\[2pt]
&= \begin{bmatrix}\vec u & \vec v\end{bmatrix}\begin{bmatrix}\lambda_1&0\\0&\lambda_2\end{bmatrix}\begin{bmatrix}u^\top x\\ v^\top x\end{bmatrix}
&&\text{(two dot products: the eigen-coordinates)}\\[2pt]
&= \begin{bmatrix}\vec u & \vec v\end{bmatrix}\begin{bmatrix}\lambda_1\,u^\top x\\ \lambda_2\,v^\top x\end{bmatrix}
&&\text{(stretch each coordinate)}\\[2pt]
&= \vec u\,(\lambda_1 u^\top x) + \vec v\,(\lambda_2 v^\top x)
&&\text{(matrix × vector = combination of columns)}\\[2pt]
&= \lambda_1\,(u u^\top)\vec x + \lambda_2\,(v v^\top)\vec x
&&\text{(regroup: } u(u^\top x) = (uu^\top)x)\\[2pt]
&= \left(\lambda_1 u u^\top + \lambda_2 v v^\top\right)\vec x .
\end{aligned}
```

This holds for every $`\vec x`$, so the matrices themselves are equal. Because $`u^\top u = 1`$ we may divide by it without changing anything, which gives the board's final, length-proof form:

```math
\boxed{A = \lambda_1\frac{u u^\top}{u^\top u} + \lambda_2\frac{v v^\top}{v^\top v}}
```

(With the denominators, the formula works for eigenvectors of **any** non-zero length; the denominators rescale automatically.)

### 13.2 Reading the formula

Each fraction $`\frac{uu^\top}{u^\top u}`$ is the **projection matrix onto $`\vec u`$** from [Note 08](08-Dot-Product-Projections-Least-Squares.md) and §7. So:

> **The effect of a real symmetric matrix (with distinct eigenvalues) on a vector is to project the vector onto orthogonal directions and scale each projection.** Equivalently, $`A`$ is a linear combination of projections onto its orthogonal eigenvectors, with the eigenvalues as weights.

This is the **spectral decomposition** (the set of eigenvalues is called the *spectrum*). For an $`n\times n`$ symmetric matrix with orthonormal eigenvectors $`\hat q_1,\dots,\hat q_n`$:

```math
A = \lambda_1\hat q_1\hat q_1^\top + \lambda_2\hat q_2\hat q_2^\top + \cdots + \lambda_n\hat q_n\hat q_n^\top .
```

### 13.3 Worked example

For $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix}`$ with $`\vec u = (1,1)`$, $`\vec v = (1,-1)`$ (both with $`u^\top u = v^\top v = 2`$):

```math
3\cdot\frac12\begin{bmatrix}1&1\\1&1\end{bmatrix} + 1\cdot\frac12\begin{bmatrix}1&-1\\-1&1\end{bmatrix}
= \begin{bmatrix}\tfrac32+\tfrac12 & \tfrac32-\tfrac12\\[2pt] \tfrac32-\tfrac12 & \tfrac32+\tfrac12\end{bmatrix}
= \begin{bmatrix}2&1\\1&2\end{bmatrix}. \;\checkmark
```

The first projection is exactly the answer to §7(b). Applying both pieces to $`(2,3)`$ reproduces §11: $`3\cdot(2.5,2.5) + 1\cdot(-0.5,0.5) = (7,8)`$.

**The board's identity example (p.102).** $`I\vec x = \vec x`$. With all weights equal to 1, the decomposition says the two projections add up to the identity:

```math
\frac12\begin{bmatrix}1&1\\1&1\end{bmatrix} + \frac12\begin{bmatrix}1&-1\\-1&1\end{bmatrix} = \begin{bmatrix}1&0\\0&1\end{bmatrix} = I,
```

i.e. splitting a vector into perpendicular pieces and adding them back changes nothing. (Also $`I = \begin{bmatrix}1&0\\0&0\end{bmatrix} + \begin{bmatrix}0&0\\0&1\end{bmatrix}`$, the axis projections.)

### 13.4 Keeping only the big pieces 🔴

Sort the eigenvalues by size. Dropping the terms with small $`|\lambda|`$ gives the best approximation of $`A`$ with fewer pieces (a *low-rank approximation*). Keeping only $`3\cdot\frac12\begin{bmatrix}1&1\\1&1\end{bmatrix} = \begin{bmatrix}1.5&1.5\\1.5&1.5\end{bmatrix}`$ keeps the dominant behaviour of $`A`$. This idea, extended to non-square matrices as the **singular value decomposition (SVD)**, powers image compression, recommender systems and PCA.

---

## 14. Algebraic and Geometric Multiplicity 🟡

**Board, pp.102–103.** These two numbers measure *how* an eigenvalue repeats.

**Algebraic multiplicity (AM)** of an eigenvalue: the number of times it appears as a root of the characteristic equation. (If the polynomial has a factor $`(\lambda - 1)^2`$, then AM(1) = 2.)

**Geometric multiplicity (GM)** of an eigenvalue: the number of **linearly independent** eigenvectors it has, i.e. the dimension of its eigenspace $`N(A - \lambda I)`$ (the null space, [Note 05](05-Null-Space-and-Nullity.md#3-null-space-definition-)). Computed as

```math
\text{GM}(\lambda) = n - \text{rank}(A - \lambda I),
```

where the **rank** is the number of independent columns ([Note 06](06-Problem-Solving-Column-Space-and-Rank.md)); this is the rank–nullity theorem of [Note 05](05-Null-Space-and-Nullity.md).

**Analogy.** AM is how many seats the eigenvalue *booked* in the characteristic polynomial; GM is how many independent directions *actually showed up*. You can never get more people than seats, but some may not show up:

```math
\boxed{1 \le \text{GM}(\lambda) \le \text{AM}(\lambda)}
```

**Board examples:**

| Matrix | Eigenvalue | AM | Eigenvectors | GM | Diagonalizable? |
|---|:-:|:-:|---|:-:|:-:|
| $`\begin{bmatrix}2&1\\1&2\end{bmatrix}`$ | 3 | 1 | $`(1,1)`$ | 1 | ✓ |
| | 1 | 1 | $`(1,-1)`$ | 1 | |
| $`\begin{bmatrix}1&1\\0&1\end{bmatrix}`$ (shear) | 1 | 2 | only $`(1,0)`$ | 1 | ✗ |

For the shear, $`\text{rank}(S - I) = \text{rank}\begin{bmatrix}0&1\\0&0\end{bmatrix} = 1`$, so GM $`= 2 - 1 = 1 < 2 =`$ AM: one seat is empty. That missing eigenvector is exactly why §5 could not build $`P`$.

**The rule** 🔴: a matrix is diagonalizable **exactly when GM = AM for every eigenvalue** (then there are enough independent eigenvectors to fill $`P`$). Symmetric matrices always pass this test.

**A 3×3 example with a repeated eigenvalue that still works** 🔴. $`A = \begin{bmatrix}2&1&1\\1&2&1\\1&1&2\end{bmatrix}`$ (symmetric).

* Characteristic polynomial: $`(\lambda - 4)(\lambda - 1)^2`$, so $`\lambda = 4`$ (AM 1) and $`\lambda = 1`$ (AM 2).
* $`A - I`$ is the all-ones matrix, rank 1, so GM(1) $`= 3 - 1 = 2 =`$ AM(1). ✓ Diagonalizable.
* Eigenvectors: $`(1,1,1)`$ for $`\lambda = 4`$; for $`\lambda = 1`$, every vector in the plane $`x_1 + x_2 + x_3 = 0`$. Choose two **perpendicular** ones in that plane, e.g. $`(1,-1,0)`$ and $`(1,1,-2)`$ (dot product $`1 - 1 + 0 = 0`$), as the spectral theorem promises (§9 remark).

By contrast $`\begin{bmatrix}2&1&0\\0&2&0\\0&0&3\end{bmatrix}`$ (not symmetric) has AM(2) = 2 but GM(2) = 1: not diagonalizable.

---

## 15. 🏭 Real-World Case Studies

### 15.1 PCA: compressing and decorrelating data

PCA is §6 applied to real data: compute the covariance matrix, diagonalize it ($`S = QDQ^\top`$), and keep the eigenvectors with the largest eigenvalues. Classic uses: "eigenfaces" for face recognition (each face image is a vector of thousands of pixels; a few dozen principal components capture most of the variation), visualising high-dimensional data in 2-D, and removing redundant, correlated features before training a model.

### 15.2 PageRank and Markov chains: powers of a matrix

A **Markov chain** moves between states with fixed probabilities. Example weather model: a sunny day is followed by sun with probability 0.9 and rain with 0.1; a rainy day by sun or rain with 0.5 each. With $`T = \begin{bmatrix}0.9&0.5\\0.1&0.5\end{bmatrix}`$ (column = today, row = tomorrow), the forecast $`n`$ days ahead is $`T^n\vec x_0`$: a matrix power, computed with §4. The eigenvalues are 1 and 0.4; since $`0.4^n \to 0`$, every starting forecast converges to the eigenvector of eigenvalue 1, $`(\tfrac56, \tfrac16)`$: in the long run it is sunny 5 days out of 6 (Problem P20). Google's original PageRank is the same idea on the web's link graph: a page's importance is its entry in the top eigenvector.

### 15.3 Optimisation: bowls and saddles

Training a model means minimising a loss. At a point where the gradient is zero, the Hessian's definiteness (§10) tells you what you found: positive definite means a minimum, indefinite means a saddle. Linear regression's loss has Hessian proportional to $`X^\top X`$, which is positive semidefinite (§10.4), so gradient descent cannot get stuck in a false minimum.

### 15.4 The shape of a Gaussian

A 2-D Gaussian (bell-shaped) distribution with covariance $`\Sigma`$ has elliptical contours. The axes of the ellipses are the eigenvectors of $`\Sigma`$, and the axis lengths are proportional to $`\sqrt{\lambda}`$: the same picture as the circle-to-ellipse figure in §2. The "Mahalanobis distance" used in anomaly detection, $`\sqrt{x^\top\Sigma^{-1}x}`$, is a quadratic form computed via $`\Sigma^{-1} = QD^{-1}Q^\top`$.

---

## 16. 💻 Code Walkthrough

```python
import numpy as np

A = np.array([[2., 1.], [1., 2.]])

# 1. General diagonalization: works for any diagonalizable matrix
lam, P = np.linalg.eig(A)
print(lam)                                   # eigenvalues
print(np.allclose(P @ np.diag(lam) @ np.linalg.inv(P), A))

# 2. Symmetric matrix: use eigh (real eigenvalues, orthonormal eigenvectors, sorted ascending)
lam, Q = np.linalg.eigh(A)
print(lam)
print(np.allclose(Q.T @ Q, np.eye(2)))       # Q is orthogonal: Q^-1 = Q^T
print(np.allclose(Q @ np.diag(lam) @ Q.T, A))

# 3. Powers and inverse through the eigenvalues
print(Q @ np.diag(lam**5) @ Q.T)             # A^5
print(Q @ np.diag(1 / lam) @ Q.T)            # A^-1

# 4. Spectral decomposition: A = sum of lambda_i q_i q_i^T
parts = [lam[i] * np.outer(Q[:, i], Q[:, i]) for i in range(2)]
print(np.allclose(sum(parts), A))

# 5. The (2,3) -> (7,8) question, piece by piece
x = np.array([2., 3.])
print([p @ x for p in parts], sum(p @ x for p in parts))

# 6. Definiteness from eigenvalue signs
for M in ([[2, 1], [1, 2]], [[1, 2], [2, 1]], [[1, 1], [1, 1]]):
    print(M, np.linalg.eigvalsh(M))

# 7. Multiplicities of the shear
S = np.array([[1., 1.], [0., 1.]])
print(np.linalg.eigvals(S), 2 - np.linalg.matrix_rank(S - np.eye(2)))   # AM = 2, GM = 1
```

Output:

```text
[3. 1.]
True
[1. 3.]
True
True
[[122. 121.]
 [121. 122.]]
[[ 0.66666667 -0.33333333]
 [-0.33333333  0.66666667]]
True
[array([-0.5,  0.5]), array([7.5, 7.5])] [7. 8.]
[[2, 1], [1, 2]] [1. 3.]
[[1, 2], [2, 1]] [-1.  3.]
[[1, 1], [1, 1]] [0. 2.]
[1. 1.] 1
```

**Rule of thumb:** for symmetric matrices always use `np.linalg.eigh` (or `scipy.linalg.eigh`), not `eig`. It is faster, guarantees real eigenvalues, and returns orthonormal eigenvectors. Note that `eigh` sorts eigenvalues in **ascending** order, so the PCA "top" component is the **last** column.

---

## 17. 🎓 Professor Emphasised

1. Put the eigenvectors in the columns of $`P`$ and the eigenvalues on the diagonal of $`D`$: $`AP = PD`$, so $`D = P^{-1}AP`$ (**diagonalization**) and $`A = PDP^{-1}`$.
2. $`A^n = PD^nP^{-1}`$ and $`A^{-1} = PD^{-1}P^{-1}`$.
3. "Diagonalization of $`A`$ ⇒ decorrelation of features." (Answered in §6.)
4. Projection matrices onto $`(1,0)`$ and $`(1,1)`$: $`\begin{bmatrix}1&0\\0&0\end{bmatrix}`$ and $`\frac12\begin{bmatrix}1&1\\1&1\end{bmatrix}`$.
5. The eigenvalues of a real symmetric matrix are **ALWAYS REAL**.
6. Eigenvectors for distinct eigenvalues of an RSM are **ALWAYS ORTHOGONAL** (with proof).
7. Quadratic form $`x^\top Ax = ax_1^2 + 2bx_1x_2 + cx_2^2`$; the signs of the eigenvalues classify it (definite / indefinite / semidefinite).
8. "What did $`A`$ do to $`(2,3)`$ that resulted in $`(7,8)`$?"
9. For an RSM, scaled eigenvectors make $`P`$ orthogonal: $`P^\top P = I`$, $`P^{-1} = P^\top`$.
10. $`A = \lambda_1\frac{uu^\top}{u^\top u} + \lambda_2\frac{vv^\top}{v^\top v}`$: **the effect of an RSM on a vector is to project it onto orthogonal directions and scale them.**
11. AM = number of times an eigenvalue repeats; GM = number of eigenvectors for it; **GM ≤ AM**.

---

## 18. 🔎 Clarifications to the Board

| Page | Written | Correct reading |
|:-:|:--|:--|
| 90 | $`A = PDP^{-1}`$ for an $`n\times n`$ matrix with $`n`$ eigenvalues | Needs $`P^{-1}`$, so the $`n`$ eigenvectors must be **linearly independent**. The shear $`\begin{bmatrix}1&1\\0&1\end{bmatrix}`$ (p.87) has only one, so it cannot be diagonalized (§5, §14) |
| 91 | $`A^{-1} = PD^{-1}P^{-1}`$ | Only if **no eigenvalue is 0**, since $`D^{-1}`$ needs $`1/\lambda_i`$. E.g. a projection matrix (eigenvalue 0) has no inverse |
| 91 | "Diagonalization of A ⇒ Decorrelation of features. How?" | Not for an arbitrary $`A`$: it is the **covariance matrix** of the features (which is symmetric) that must be diagonalized. Rotating the data into its eigenvectors makes the new covariance diagonal. Worked out in §6 |
| 96 | Positive definite ⇒ $`x^\top Ax > 0`$ "for all $`x_1, x_2`$" (and $`< 0`$ for negative definite) | For all $`\vec x \ne \vec 0`$: at $`\vec x = \vec 0`$ the form is always 0 |
| 96 | Table of eigenvalue signs | The table omits $`\lambda_1 = \lambda_2 = 0`$ (the zero matrix, which is both positive and negative semidefinite). Also, "$`\lambda_i \ge 0`$" includes the all-positive case, so every positive definite matrix is also positive semidefinite; the board's semidefinite rows show only the cases with a zero eigenvalue |
| 99 | Length of $`\vec v`$ written $`\sqrt{v_1^2 + v_1^2}`$ | $`\sqrt{v_1^2 + v_2^2}`$ |
| 102 | Example $`I\vec x = \vec x`$ under "RSM with distinct eigenvalues" | $`I`$ has a **repeated** eigenvalue (1, twice), so it is not the distinct case. The decomposition still holds: $`I = \hat u\hat u^\top + \hat v\hat v^\top`$ for any orthonormal pair (spectral theorem, §9 remark, §13.3) |
| 103 | GM = "the number of eigenvec. associated with a specific eigenvalue" | The number of **linearly independent** eigenvectors, i.e. $`\dim N(A - \lambda I)`$. (Every non-zero multiple of an eigenvector is also one, so a raw count would be infinite) |
| 103 | $`\text{GM}\left[\begin{pmatrix}1\\0\end{pmatrix}\right] = 1`$ | GM belongs to the **eigenvalue**: $`\text{GM}(\lambda = 1) = 1`$ |

Apart from the p.99 label, all arithmetic on these pages is correct: the eigenvalues 3, 1 and 1, 0; the projections; $`(7,8)`$; and the multiplicities.

---

## 19. ❗ Common Confusions

| Confusion | Clarification |
|---|---|
| Every square matrix can be diagonalized | No: the shear can't (too few eigenvectors), and rotations can't over the real numbers |
| Diagonalizable means invertible | Unrelated. $`\begin{bmatrix}1&0\\0&0\end{bmatrix}`$ is diagonal (so diagonalizable) but not invertible; the shear is invertible but not diagonalizable |
| $`P`$ and $`D`$ are unique | The eigenvectors can be rescaled and the columns reordered (with $`D`$ reordered to match). $`D`$ is unique up to order |
| $`A = P^{-1}DP`$ | The other way round: $`A = PDP^{-1}`$ and $`D = P^{-1}AP`$. Check with $`AP = PD`$ |
| Eigenvectors are always perpendicular | Only for symmetric matrices (and then only automatically for distinct eigenvalues). §3.4's $`B`$ has $`(1,1)`$ and $`(1,-2)`$ |
| Positive definite means all entries positive | No. $`\begin{bmatrix}1&2\\2&1\end{bmatrix}`$ has all entries positive but is indefinite; $`\begin{bmatrix}2&-1\\-1&2\end{bmatrix}`$ has negative entries but is positive definite (eigenvalues 3, 1) |
| $`x^\top Ax`$ is a vector | It is a single number ($`1\times n`$ times $`n\times n`$ times $`n\times1`$) |
| The cross-term coefficient in $`ax_1^2 + 2bx_1x_2 + cx_2^2`$ is $`b`$ | It is $`2b`$. Going back from a form to a matrix, halve the cross coefficient: $`4x_1^2 - 6x_1x_2 + x_2^2 \to \begin{bmatrix}4&-3\\-3&1\end{bmatrix}`$ |
| An orthogonal matrix has orthogonal (but any-length) columns | Its columns must also have length 1. $`\begin{bmatrix}1&1\\1&-1\end{bmatrix}`$ has perpendicular columns but is not orthogonal ($`P^\top P = 2I`$) |
| AM = GM always | Only for diagonalizable matrices. The shear has AM 2, GM 1 |
| GM counts all eigenvectors | It counts **independent** ones (the dimension of the eigenspace) |
| `np.linalg.eigh` returns the biggest eigenvalue first | It sorts **ascending** |

---

## 20. 📝 Practice Problems

Difficulty: 🟢 basic · 🟡 exam-standard · 🔴 challenging / beyond the board. Every answer was checked with SymPy/NumPy.

<details>
<summary><b>P1.</b> 🟢 Diagonalize A = [[3, 1], [0, 2]].</summary>

Triangular, so the eigenvalues are the diagonal entries: 3 and 2.
* $`\lambda = 3`$: $`A - 3I = \begin{bmatrix}0&1\\0&-1\end{bmatrix}`$ gives $`x_2 = 0`$: eigenvector $`(1,0)`$.
* $`\lambda = 2`$: $`A - 2I = \begin{bmatrix}1&1\\0&0\end{bmatrix}`$ gives $`x_1 = -x_2`$: eigenvector $`(1,-1)`$ (or $`(-1,1)`$).

$`P = \begin{bmatrix}1&1\\0&-1\end{bmatrix}`$, $`D = \begin{bmatrix}3&0\\0&2\end{bmatrix}`$, $`P^{-1} = \frac{1}{-1}\begin{bmatrix}-1&-1\\0&1\end{bmatrix} = \begin{bmatrix}1&1\\0&-1\end{bmatrix}`$ (this $`P`$ is its own inverse). Check: $`PDP^{-1} = \begin{bmatrix}3&2\\0&-2\end{bmatrix}\begin{bmatrix}1&1\\0&-1\end{bmatrix} = \begin{bmatrix}3&1\\0&2\end{bmatrix}`$ ✓.

</details>

<details>
<summary><b>P2.</b> 🟢 Compute A¹⁰ for A = [[2, 1], [1, 2]].</summary>

$`A^n = \frac12\begin{bmatrix}3^n+1 & 3^n-1\\ 3^n-1 & 3^n+1\end{bmatrix}`$ (§4.1). With $`3^{10} = 59049`$:
$`A^{10} = \begin{bmatrix}29525 & 29524\\ 29524 & 29525\end{bmatrix}`$.

</details>

<details>
<summary><b>P3.</b> 🟢 Is [[1, 2], [3, 4]] symmetric? Is [[1, 2], [2, 4]]? Classify the symmetric one.</summary>

The first is not (entry (1,2) = 2 but (2,1) = 3). The second is. Its characteristic equation is $`\lambda^2 - 5\lambda + 0 = 0`$ (trace 5, determinant $`4 - 4 = 0`$), so $`\lambda = 5, 0`$: **positive semidefinite**. Indeed $`x^\top Ax = x_1^2 + 4x_1x_2 + 4x_2^2 = (x_1 + 2x_2)^2 \ge 0`$, and it is 0 along $`(2,-1)`$.

</details>

<details>
<summary><b>P4.</b> 🟢 Classify A = [[4, 0], [0, −1]].</summary>

Diagonal, so the eigenvalues are 4 and −1: one positive, one negative, **indefinite**. $`x^\top Ax = 4x_1^2 - x_2^2`$: $`(1,0)\mapsto 4`$, $`(0,1)\mapsto -1`$.

</details>

<details>
<summary><b>P5.</b> 🟢 Write the quadratic form of A = [[3, 2], [2, 6]] and classify it.</summary>

$`3x_1^2 + 2\cdot2\,x_1x_2 + 6x_2^2 = 3x_1^2 + 4x_1x_2 + 6x_2^2`$. Trace 9, determinant $`18 - 4 = 14`$: $`\lambda^2 - 9\lambda + 14 = (\lambda - 7)(\lambda - 2)`$, so $`\lambda = 7, 2`$: **positive definite**. (Shortcut: $`a = 3 > 0`$ and $`ac - b^2 = 14 > 0`$.)

</details>

<details>
<summary><b>P6.</b> 🟡 Find the symmetric matrix of 4x₁² − 6x₁x₂ + x₂² and classify it.</summary>

Halve the cross coefficient: $`A = \begin{bmatrix}4&-3\\-3&1\end{bmatrix}`$. Determinant $`4 - 9 = -5 < 0`$; since the product of the eigenvalues is negative, they have opposite signs: **indefinite**. Exactly, $`\lambda = \frac{5 \pm 3\sqrt5}{2} \approx 5.854, -0.854`$. Witnesses: $`(1,0)\mapsto 4 > 0`$, $`(1,1)\mapsto 4 - 6 + 1 = -1 < 0`$.

</details>

<details>
<summary><b>P7.</b> 🟢 Find the eigenvalues and eigenvectors of A = [[3, 1], [1, 3]] and check they are orthogonal.</summary>

$`(3-\lambda)^2 - 1 = 0 \Rightarrow \lambda = 4, 2`$. $`\lambda = 4`$: $`(1,1)`$; $`\lambda = 2`$: $`(1,-1)`$. Dot product $`1 - 1 = 0`$ ✓ (as §9 guarantees for a symmetric matrix with distinct eigenvalues).

</details>

<details>
<summary><b>P8.</b> 🟡 Write the spectral decomposition of A = [[3, 1], [1, 3]].</summary>

```math
A = 4\cdot\frac12\begin{bmatrix}1&1\\1&1\end{bmatrix} + 2\cdot\frac12\begin{bmatrix}1&-1\\-1&1\end{bmatrix}
= \begin{bmatrix}2&2\\2&2\end{bmatrix} + \begin{bmatrix}1&-1\\-1&1\end{bmatrix} = \begin{bmatrix}3&1\\1&3\end{bmatrix}. \checkmark
```

</details>

<details>
<summary><b>P9.</b> 🟡 Using P8, compute A(1, 0) as "project, scale, add".</summary>

Projection of $`(1,0)`$ onto $`(1,1)`$: $`\frac{1}{2}(1,1) = (0.5, 0.5)`$; scaled by 4: $`(2,2)`$.
Projection onto $`(1,-1)`$: $`\frac{1}{2}(1,-1) = (0.5,-0.5)`$; scaled by 2: $`(1,-1)`$.
Sum: $`(3, 1)`$, which is the first column of $`A`$ ✓.

</details>

<details>
<summary><b>P10.</b> 🟡 Use the eigenvalues to find the inverse of A = [[3, 1], [1, 3]].</summary>

Same projections, weights $`1/\lambda`$:

```math
A^{-1} = \frac14\cdot\frac12\begin{bmatrix}1&1\\1&1\end{bmatrix} + \frac12\cdot\frac12\begin{bmatrix}1&-1\\-1&1\end{bmatrix}
= \begin{bmatrix}\tfrac18+\tfrac14 & \tfrac18-\tfrac14\\[2pt] \tfrac18-\tfrac14 & \tfrac18+\tfrac14\end{bmatrix}
= \begin{bmatrix}\tfrac38 & -\tfrac18\\[2pt] -\tfrac18 & \tfrac38\end{bmatrix}.
```

Check with the 2×2 formula: $`\det A = 8`$, $`A^{-1} = \frac18\begin{bmatrix}3&-1\\-1&3\end{bmatrix}`$ ✓.

</details>

<details>
<summary><b>P11.</b> 🟢 Find AM and GM for A = [[5, 1], [0, 5]]. Is it diagonalizable?</summary>

$`\lambda = 5`$ twice: AM = 2. $`A - 5I = \begin{bmatrix}0&1\\0&0\end{bmatrix}`$ has rank 1, so GM = $`2 - 1 = 1`$ (eigenvector $`(1,0)`$ only). GM < AM: **not diagonalizable** (it is a scaled shear).

</details>

<details>
<summary><b>P12.</b> 🟡 Find AM and GM for A = [[1, 0, 0], [0, 1, 1], [0, 0, 1]].</summary>

Triangular with diagonal 1, 1, 1: $`\lambda = 1`$ with AM = 3. $`A - I = \begin{bmatrix}0&0&0\\0&0&1\\0&0&0\end{bmatrix}`$, rank 1, so GM = $`3 - 1 = 2`$ (eigenvectors $`(1,0,0)`$ and $`(0,1,0)`$). GM < AM: not diagonalizable.

</details>

<details>
<summary><b>P13.</b> 🟡 Why can't R = [[0, −1], [1, 0]] be diagonalized with real numbers? What changes over the complex numbers?</summary>

$`\det(R - \lambda I) = \lambda^2 + 1`$ has no real root: a 90° rotation turns every real direction, so no real eigenvector exists. Over $`\mathbb{C}`$ the eigenvalues $`i`$ and $`-i`$ are distinct, so $`R`$ is diagonalizable there: $`R = PDP^{-1}`$ with $`D = \text{diag}(-i, i)`$ and $`P = \begin{bmatrix}-i&i\\1&1\end{bmatrix}`$ (checked with SymPy).

</details>

<details>
<summary><b>P14.</b> 🟢 Show Q = [[0.6, −0.8], [0.8, 0.6]] is orthogonal and that it preserves the length of (3, 4).</summary>

Columns: $`(0.6, 0.8)`$ and $`(-0.8, 0.6)`$; lengths $`\sqrt{0.36 + 0.64} = 1`$; dot product $`-0.48 + 0.48 = 0`$. So $`Q^\top Q = I`$ and $`Q^{-1} = Q^\top`$.
$`Q(3,4) = (1.8 - 3.2,\ 2.4 + 2.4) = (-1.4, 4.8)`$, length $`\sqrt{1.96 + 23.04} = \sqrt{25} = 5 = \lVert(3,4)\rVert`$ ✓. ($`Q`$ is a rotation by about 53.13°.)

</details>

<details>
<summary><b>P15.</b> 🟡 For which values of a is [[2, a], [a, 2]] positive definite? Positive semidefinite?</summary>

Eigenvalues $`2 + a`$ and $`2 - a`$ (eigenvectors $`(1,1)`$, $`(1,-1)`$). Both $`> 0`$ ⇔ $`-2 < a < 2`$: positive definite. Both $`\ge 0`$ ⇔ $`-2 \le a \le 2`$: positive semidefinite.

</details>

<details>
<summary><b>P16.</b> 🟡 Show that XᵀX is positive semidefinite for every matrix X, and that A² is positive semidefinite for every symmetric A.</summary>

$`x^\top(X^\top X)x = (Xx)^\top(Xx) = \lVert Xx\rVert^2 \ge 0`$ for every $`\vec x`$.
For symmetric $`A`$, $`A^2 = A^\top A`$, so the first result applies. (Alternatively: $`A^2`$ has eigenvalues $`\lambda^2 \ge 0`$.)

</details>

<details>
<summary><b>P17.</b> 🔴 Prove that a 2×2 real symmetric matrix has real eigenvalues.</summary>

See §8.3: for $`\begin{bmatrix}a&b\\b&c\end{bmatrix}`$ the discriminant of $`\lambda^2 - (a+c)\lambda + (ac - b^2)`$ is $`(a-c)^2 + 4b^2 \ge 0`$. It is 0 only when $`a = c`$ and $`b = 0`$.

</details>

<details>
<summary><b>P18.</b> 🔴 Decorrelate the centred data (3, 1), (1, 3), (−3, −1), (−1, −3).</summary>

$`S_{11} = \frac{9+1+9+1}{4} = 5`$, $`S_{22} = 5`$, $`S_{12} = \frac{3+3+3+3}{4} = 3`$: $`S = \begin{bmatrix}5&3\\3&5\end{bmatrix}`$, eigenvalues 8 and 2 with eigenvectors $`(1,1)/\sqrt2`$, $`(1,-1)/\sqrt2`$.
New coordinates $`z_1 = (x_1 + x_2)/\sqrt2`$, $`z_2 = (x_1 - x_2)/\sqrt2`$: $`z_1 = 2\sqrt2, 2\sqrt2, -2\sqrt2, -2\sqrt2`$ and $`z_2 = \sqrt2, -\sqrt2, -\sqrt2, \sqrt2`$. Variances $`8`$ and $`2`$; covariance $`\frac14(4 - 4 + 4 - 4) = 0`$. $`S_Z = \text{diag}(8, 2)`$ ✓. 80% of the spread lies along $`z_1`$.

</details>

<details>
<summary><b>P19.</b> 🔴 Fibonacci numbers with a matrix power.</summary>

With $`F = \begin{bmatrix}1&1\\1&0\end{bmatrix}`$, $`\begin{pmatrix}F_{n+1}\\F_n\end{pmatrix} = F\begin{pmatrix}F_n\\F_{n-1}\end{pmatrix}`$, so $`F^n = \begin{bmatrix}F_{n+1}&F_n\\F_n&F_{n-1}\end{bmatrix}`$; e.g. $`F^{10} = \begin{bmatrix}89&55\\55&34\end{bmatrix}`$.
$`F`$ is symmetric with eigenvalues $`\varphi = \frac{1+\sqrt5}{2} \approx 1.618`$ and $`\psi = \frac{1-\sqrt5}{2} \approx -0.618`$. Diagonalizing gives **Binet's formula** $`F_n = \frac{\varphi^n - \psi^n}{\sqrt5}`$; for $`n = 10`$ it gives exactly 55. Since $`|\psi| < 1`$, $`F_n \approx \varphi^n/\sqrt5`$ for large $`n`$: the biggest eigenvalue wins (§4.1).

</details>

<details>
<summary><b>P20.</b> 🔴 The weather chain of §15.2: T = [[0.9, 0.5], [0.1, 0.5]], starting sunny x₀ = (1, 0). Find xₙ and its limit.</summary>

Eigenvalues: trace 1.4, determinant $`0.45 - 0.05 = 0.4`$, so $`\lambda^2 - 1.4\lambda + 0.4 = (\lambda - 1)(\lambda - 0.4)`$: $`\lambda = 1, 0.4`$, eigenvectors $`(5,1)`$ and $`(1,-1)`$.
Write $`x_0 = (1,0) = (\tfrac56, \tfrac16) + \tfrac16(1,-1)`$. Applying $`T^n`$ multiplies the first part by $`1^n`$ and the second by $`0.4^n`$:

```math
x_n = \left(\tfrac56 + \tfrac{0.4^n}{6},\ \tfrac16 - \tfrac{0.4^n}{6}\right) \longrightarrow \left(\tfrac56, \tfrac16\right).
```

Check: $`x_1 = (0.9, 0.1)`$, $`x_2 = (0.86, 0.14)`$, $`x_5 = (0.83504, 0.16496)`$, matching direct multiplication.

</details>

<details>
<summary><b>P21.</b> 🟡 For A = [[2, 1, 1], [1, 2, 1], [1, 1, 2]], find the eigenvalues, their AM and GM, and an orthogonal set of eigenvectors.</summary>

Characteristic polynomial $`(\lambda - 4)(\lambda - 1)^2`$: $`\lambda = 4`$ (AM 1), $`\lambda = 1`$ (AM 2). $`A - I`$ is the all-ones matrix (rank 1), so GM(1) = 2; GM(4) = 1. Diagonalizable.
Eigenvectors: $`(1,1,1)`$ for 4; for 1, any vector with $`x_1 + x_2 + x_3 = 0`$, e.g. $`(1,-1,0)`$ and $`(1,1,-2)`$, which are perpendicular to each other and to $`(1,1,1)`$. Spectral form: $`A = 4\cdot\frac{J}{3} + 1\cdot\left(I - \frac{J}{3}\right) = I + J`$, where $`J`$ is the all-ones matrix and $`\frac{J}{3}`$ is the projection onto $`(1,1,1)`$.

</details>

---

## 21. 🧾 Cheat Sheet

- **Diagonalization:** eigenvectors in the columns of $`P`$, eigenvalues on the diagonal of $`D`$ (same order). $`AP = PD`$, $`D = P^{-1}AP`$, $`A = PDP^{-1}`$.
- **Possible iff** there are $`n`$ independent eigenvectors ⇔ GM = AM for every eigenvalue. Distinct eigenvalues ⇒ diagonalizable.
- **Powers / inverse:** $`A^n = PD^nP^{-1}`$, $`A^{-1} = PD^{-1}P^{-1}`$ (needs every $`\lambda \ne 0`$). Same eigenvectors, eigenvalues $`\lambda^n`$, $`1/\lambda`$.
- **Real symmetric** ($`A^\top = A`$): real eigenvalues; eigenvectors of distinct eigenvalues orthogonal; always diagonalizable as $`A = QDQ^\top`$ with $`Q^\top Q = I`$.
- **Orthogonal matrix:** orthonormal columns, $`Q^{-1} = Q^\top`$, preserves lengths and angles (rotation or reflection).
- **Spectral decomposition:** $`A = \sum_i \lambda_i\frac{u_iu_i^\top}{u_i^\top u_i}`$: project onto each eigenvector, scale by $`\lambda_i`$, add.
- **Quadratic form:** $`x^\top Ax = ax_1^2 + 2bx_1x_2 + cx_2^2 = \sum\lambda_i y_i^2`$ in eigen-coordinates.
- **Definiteness (symmetric):** all $`\lambda > 0`$ PD (bowl); all $`< 0`$ ND (dome); mixed signs indefinite (saddle); $`\ge 0`$ PSD; $`\le 0`$ NSD. 2×2 PD ⇔ $`a > 0`$ and $`\det > 0`$.
- **Multiplicity:** AM = root count; GM = $`n - \text{rank}(A - \lambda I)`$; $`1 \le`$ GM $`\le`$ AM.
- **Decorrelation / PCA:** covariance $`S = QDQ^\top`$; new features $`Z = XQ`$ have covariance $`D`$.
- **Code:**

```python
import numpy as np
A = np.array([[2., 1.], [1., 2.]])
lam, P = np.linalg.eig(A)                        # any diagonalizable matrix
print(P @ np.diag(lam**5) @ np.linalg.inv(P))    # A^5
lam, Q = np.linalg.eigh(A)                       # symmetric: real, orthonormal, ascending
print(lam, np.allclose(Q @ np.diag(lam) @ Q.T, A))
S = np.array([[1., 1.], [0., 1.]])               # shear
print(2 - np.linalg.matrix_rank(S - 1.0 * np.eye(2)))   # GM of eigenvalue 1
```

```text
[[122. 121.]
 [121. 122.]]
[1. 3.] True
1
```

---

## 22. 📚 Go Deeper: Curated Links

| Topic | Why | Link |
|---|---|---|
| Eigenvectors, visually | Directions that stay on their own span; diagonalization as a change of basis | [3Blue1Brown — Eigenvectors and eigenvalues (Essence of Linear Algebra, ch. 14)](https://www.youtube.com/watch?v=PFDu9oVAE-g) |
| Full course | Strang's lectures on diagonalization, symmetric matrices and positive definiteness | [MIT OpenCourseWare 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) |
| ML-oriented text | Ch. 4 (matrix decompositions: eigendecomposition, diagonalization, SVD); ch. 10 (PCA) | [Mathematics for Machine Learning (free)](https://mml-book.github.io/) |
| Eigendecomposition | Statement, conditions, symmetric case | [Wikipedia — Eigendecomposition of a matrix](https://en.wikipedia.org/wiki/Eigendecomposition_of_a_matrix) |
| Definiteness | All the equivalent tests | [Wikipedia — Definite matrix](https://en.wikipedia.org/wiki/Definite_matrix) |
| Spectral theorem | The general result behind §9 and §13 | [Wikipedia — Spectral theorem](https://en.wikipedia.org/wiki/Spectral_theorem) |
| PCA | The data-science application of §6 | [Wikipedia — Principal component analysis](https://en.wikipedia.org/wiki/Principal_component_analysis) |
| In code | Why `eigh` for symmetric matrices | [NumPy — `numpy.linalg.eigh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html) |
| Applied linear algebra | Applications-first textbook | [Boyd & Vandenberghe — VMLS (free)](https://web.stanford.edu/~boyd/vmls/) |
| Geometry-first course | NPTEL course whose instructors include Prof. Arulalan M R (with Prof. Ashok Rao and Prof. M Krishna Kumar) | [NPTEL — Linear Algebra Through Geometry](https://nptel.ac.in/courses/106108482) |

---
⬅️ [09 · Eigenvalues & Eigenvectors](09-Eigenvalues-and-Eigenvectors.md) · [Index](README.md) · [11 · Orthogonal Complements, the Four Subspaces & the Normal Equations](11-Orthogonal-Complements-Normal-Equations.md) ➡️
