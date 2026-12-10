# 11 · Orthogonal Complements, the Four Subspaces & the Normal Equations

> **Course:** Applied Mathematics for Data Science & AI · Dr. Arulalan Rajan
>
> **Lectures:** 24 October 2026 (four fundamental subspaces, orthogonal complements) and 28 October 2026 (normal equations, least-squares line fitting)
>
> **Sources:** handwritten notes pp. 104–124 of `Complete LA.pdf`, typed in [00 · Transcription](00-Handwritten-Notes-Transcribed.md) (no transcript for these classes)
>
> **Builds on:** [Note 05 §11](05-Null-Space-and-Nullity.md#11-the-four-fundamental-subspaces-) (the four subspaces, first look) and [Note 08](08-Dot-Product-Projections-Least-Squares.md) (dot product, projections, a first look at least squares). This note proves *why* the least-squares recipe of [Note 08](08-Dot-Product-Projections-Least-Squares.md#8-least-squares-y--xβ-) works and what happens when it breaks. [Note 09](09-Eigenvalues-and-Eigenvectors.md) and [Note 10](10-Diagonalization-Symmetric-Matrices-Spectral-Decomposition.md) (eigenvalues, diagonalisation) cover the lectures of 14–21 Oct, between the two least-squares lectures.
>
> **Figures:** [`code/figures_11.py`](code/figures_11.py). Every number in this note was checked with Python (NumPy, SymPy, exact fractions).
>
> **Level:** 🟢 Basic → 🟡 Intermediate → 🔴 Advanced (beyond what was written on the board).

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Refresher: Five Tools We Need](#2-refresher-five-tools-we-need-)
3. [The Four Fundamental Subspaces: the Board's Map](#3-the-four-fundamental-subspaces-the-boards-map-)
4. [The Orthogonal Complement W⊥](#4-the-orthogonal-complement-w-)
5. [Proof: W⊥ Is a Subspace](#5-proof-w-is-a-subspace-)
6. [Examples in ℝ² and ℝ³, and How to Compute W⊥](#6-examples-in-ℝ²-and-ℝ³-and-how-to-compute-w-)
7. [The Dimension Formula dim W⊥ = n − d](#7-the-dimension-formula-dim-w--n--d-)
8. [Null Space ⊥ Row Space, Left Null Space ⊥ Column Space](#8-null-space--row-space-left-null-space--column-space-)
9. [When Ax = b Has No Solution](#9-when-ax--b-has-no-solution-)
10. [The Idea: Replace b by Its Shadow b̂](#10-the-idea-replace-b-by-its-shadow-b̂-)
11. [Deriving the Normal Equations](#11-deriving-the-normal-equations-)
12. [Finishing the p.110 Example](#12-finishing-the-p110-example-)
13. [When Does (AᵀA)⁻¹ Exist? Full Column Rank & the Pseudo-inverse](#13-when-does-aᵀa¹-exist-full-column-rank--the-pseudo-inverse-)
14. [Worked Example: the Line of Best Fit](#14-worked-example-the-line-of-best-fit-)
15. [Is It Really the Best? Comparing Other Lines](#15-is-it-really-the-best-comparing-other-lines-)
16. [Ex 2: When AᵀA Is Not Invertible](#16-ex-2-when-aᵀa-is-not-invertible-)
17. [Real-World Case Studies](#17--real-world-case-studies)
18. [Code Walkthrough](#18--code-walkthrough)
19. [Professor Emphasised](#19--professor-emphasised)
20. [Clarifications to the Board](#20-️-clarifications-to-the-board)
21. [Common Confusions](#21-️-common-confusions)
22. [Practice Problems](#22--practice-problems)
23. [Cheat Sheet](#23--cheat-sheet)
24. [Go Deeper](#24--go-deeper-curated-links)

---

## 1. Big Picture

Real data almost never fits a model exactly. Three points that are not on one line give three equations in two unknowns (intercept and slope) with **no solution**. The two lectures answer one question:

> *If $`A\vec x = \vec b`$ has no solution, what is the best $`\vec x`$ we can find, and why?*

The answer is geometric. The vectors $`A\vec x`$ that we *can* reach form a flat sheet (the **column space**). $`\vec b`$ hovers off the sheet. The closest reachable point is the spot directly "underneath" $`\vec b`$, its **shadow** $`\hat b`$. "Directly underneath" means the leftover error $`\vec b - \hat b`$ is **perpendicular** to the whole sheet. To say "perpendicular to a whole subspace" precisely, the 24 Oct lecture built the **orthogonal complement**. The 28 Oct lecture turned the perpendicularity into an equation you can solve, the **normal equations** $`A^\top A\vec x^* = A^\top\vec b`$, and used it to fit a line.

```mermaid
flowchart LR
    A["Four fundamental subspaces<br/>(p.104)"] --> B["Orthogonal complement W⊥<br/>(pp.105–107)"]
    B --> C["N(A) ⊥ row space<br/>N(Aᵀ) ⊥ column space<br/>(pp.108–109)"]
    C --> D["Ax = b has no solution<br/>b is off the column space<br/>(pp.110–112)"]
    D --> E["Project b onto C(A)<br/>error ⊥ C(A)<br/>(p.113)"]
    E --> F["Normal equations<br/>AᵀA x* = Aᵀb<br/>(p.114)"]
    F --> G["Line of best fit<br/>(pp.116–121)"]
    F --> H["AᵀA singular:<br/>many best answers<br/>(pp.122–124)"]
```

| Idea from these lectures | Where it shows up in AI / data science |
|---|---|
| Orthogonal complement | "remove a direction" from data: removing a bias direction from word embeddings, removing the mean, separating signal from noise |
| Four fundamental subspaces | knowing which inputs a model ignores (null space) and which outputs it can never produce (outside the column space) |
| Least squares, $`A^\top A\vec x^* = A^\top\vec b`$ | **linear regression**, the first model taught in every ML course; calibrating sensors; GPS position fixes |
| Rank-deficient $`A^\top A`$ (Ex 2) | duplicated or perfectly correlated features (the "dummy-variable trap"); why `scikit-learn` and NumPy use the pseudo-inverse instead of $`(A^\top A)^{-1}`$ |

---

## 2. Refresher: Five Tools We Need 🟢

If you have read Notes [03](03-Vector-Spaces-and-Subspaces.md)–[08](08-Dot-Product-Projections-Least-Squares.md) you can skip this section. Each tool is one line, with a link to where it was taught.

1. **Vector and $`\mathbb{R}^n`$.** A vector $`\vec x = (x_1,\dots,x_n)`$ is a list of $`n`$ real numbers; $`\mathbb{R}^n`$ is the set of all such lists. Think of $`\vec x`$ as one row of a data table: $`n`$ measurements of one object.
2. **Dot product and orthogonality** ([Note 08 §3](08-Dot-Product-Projections-Least-Squares.md#3-the-dot-product-)). $`\vec u\cdot\vec v = u_1v_1 + \dots + u_nv_n = \vec u^\top\vec v`$, a single number. Two vectors are **orthogonal** (perpendicular, written $`\vec u\perp\vec v`$) when $`\vec u\cdot\vec v = 0`$. Also $`\vec u\cdot\vec u = \lVert\vec u\rVert^2`$, the squared length.
3. **Subspace** ([Note 03 §8](03-Vector-Spaces-and-Subspaces.md#8-the-subspace-test-proof-and-worked-examples-)). A set $`S`$ of vectors is a subspace if it (i) is non-empty (contains $`\vec 0`$), (ii) is closed under addition ($`\vec u,\vec v\in S \Rightarrow \vec u+\vec v\in S`$) and (iii) is closed under scalar multiplication ($`\vec u\in S \Rightarrow \alpha\vec u\in S`$ for **every** real $`\alpha`$). Geometrically: a line, plane, … **through the origin**.
4. **Dimension** ([Note 04 §8](04-Span-Independence-Basis-Dimension.md#8-dimension-)). The number of independent directions in a subspace: a line has dimension 1, a plane 2, $`\mathbb{R}^n`$ has $`n`$.
5. **Column space, null space, rank** ([Note 06 §6–8](06-Problem-Solving-Column-Space-and-Rank.md#6-ax--b-is-a-linear-combination-of-the-columns-), [Note 05 §3](05-Null-Space-and-Nullity.md#3-null-space-definition-)).
   - $`A\vec x`$ is a **linear combination of the columns** of $`A`$: $`A\vec x = x_1(\text{col }1) + x_2(\text{col }2) + \dots`$.
   - **Column space** $`C(A)`$ (the board writes $`R_A`$, "range of $`A`$"): every vector $`A\vec x`$ can produce.
   - **Null space** $`N(A)`$ (board: $`N_A`$): every $`\vec x`$ with $`A\vec x = \vec 0`$.
   - **Rank** $`r`$: the number of independent columns $`= \dim C(A)`$.
   - **Rank–nullity**: for an $`m\times n`$ matrix, $`\dim C(A) + \dim N(A) = r + (n - r) = n`$.

**Notation used throughout.** $`A`$ is an $`m\times n`$ matrix ($`m`$ rows, $`n`$ columns). Then $`\vec x\in\mathbb{R}^n`$ (one number per column) and $`\vec b = A\vec x\in\mathbb{R}^m`$ (one number per row). $`A^\top`$ ("A transpose") swaps rows and columns, so $`A^\top`$ is $`n\times m`$ and maps $`\mathbb{R}^m\to\mathbb{R}^n`$.

---

## 3. The Four Fundamental Subspaces: the Board's Map 🟢

**Board, p.104 (24 Oct).** The lecture opened with a picture of every matrix as a machine between two worlds.

![The four fundamental subspaces of an m×n matrix of rank r](images/11_four_subspaces_map.png)

**Analogy.** Think of $`A`$ as a recipe machine. The **input world** $`\mathbb{R}^n`$ holds the amounts of $`n`$ ingredients; the **output world** $`\mathbb{R}^m`$ holds $`m`$ measured properties of the dish.

- Some ingredient changes **do nothing** to the dish (add 1 g of salt and remove 1 g of a salt substitute that tastes exactly the same: the dish does not change). Those inputs form the **null space** $`N(A)`$: $`A\vec x = \vec 0`$.
- The rest of the input world is the **row space** $`C(A^\top)`$ (board: $`R_{A^\top}`$, also labelled "Rowsp($`A`$)" and "colsp($`A^\top`$)", the same space): the input directions the machine actually responds to.
- Some dishes **can be made**: they form the **column space** $`C(A)`$.
- Some combinations of measurements are **impossible to produce**; the directions perpendicular to everything producible form the **left null space** $`N(A^\top)`$: all $`\vec y`$ with $`A^\top\vec y = \vec 0`$.

| Subspace (board name) | Lives in | What it holds | Dimension |
|---|---|---|---|
| Row space $`C(A^\top)`$ ($`R_{A^\top}`$) | $`\mathbb{R}^n`$ | all combinations of the rows of $`A`$ | $`r`$ |
| Null space $`N(A)`$ ($`N_A`$) | $`\mathbb{R}^n`$ | all $`\vec x`$ with $`A\vec x = \vec 0`$ | $`n - r`$ |
| Column space $`C(A)`$ ($`R_A`$) | $`\mathbb{R}^m`$ | all $`A\vec x`$ | $`r`$ |
| Left null space $`N(A^\top)`$ ($`N_{A^\top}`$) | $`\mathbb{R}^m`$ | all $`\vec y`$ with $`A^\top\vec y = \vec 0`$ | $`m - r`$ |

The board drew the two boxes on each side **at right angles** (a corner mark). That right angle is the main theorem of this lecture (§8): row space ⊥ null space and column space ⊥ left null space. The arrows say:

- $`A\vec x = \vec b`$: $`A`$ carries an input to an output in the column space.
- $`A\vec x = \vec 0`$ for $`\vec x \in N_A`$: null-space inputs land on the origin of $`\mathbb{R}^m`$.
- $`\vec c = A^\top\vec y`$: $`A^\top`$ carries any $`\vec y\in\mathbb{R}^m`$ back into the row space (a vector written $`A^\top\vec y`$ is a combination of the columns of $`A^\top`$, i.e. of the rows of $`A`$).
- $`A^\top\vec y = \vec 0`$ for $`\vec y\in N_{A^\top}`$: left-null-space vectors land on the origin of $`\mathbb{R}^n`$.

The board also notes "$`m\neq n`$ (may be $`= n`$)": the matrix need not be square.

### Worked example 3.1: the four subspaces of the p.110 matrix 🟢

We will use this matrix again in §9–12, so it pays to know it well.

```math
A = \begin{bmatrix}1&0\\0&1\\2&1\end{bmatrix}\qquad (m = 3,\ n = 2)
```

**Step 1: rank.** The two columns $`(1,0,2)`$ and $`(0,1,1)`$ are not multiples of each other, so they are independent: $`r = 2`$.

**Step 2: column space** (in $`\mathbb{R}^3`$, dimension $`r = 2`$): $`A\vec x = x_1(1,0,2) + x_2(0,1,1) = (x_1,\ x_2,\ 2x_1 + x_2)`$. A plane through the origin: exactly the vectors whose third entry is twice the first plus the second. (The board writes this vector on p.109.)

**Step 3: null space** (in $`\mathbb{R}^2`$, dimension $`n - r = 0`$): $`A\vec x = \vec 0`$ forces $`x_1 = 0`$ and $`x_2 = 0`$, so $`N(A) = \{\vec 0\}`$.

**Step 4: row space** (in $`\mathbb{R}^2`$, dimension $`r = 2`$): the rows $`(1,0), (0,1), (2,1)`$ include the two axis vectors, so they span all of $`\mathbb{R}^2`$.

**Step 5: left null space** (in $`\mathbb{R}^3`$, dimension $`m - r = 1`$). Solve $`A^\top\vec y = \vec 0`$:

```math
A^\top\vec y = \begin{bmatrix}1&0&2\\0&1&1\end{bmatrix}\begin{bmatrix}y_1\\y_2\\y_3\end{bmatrix} = \begin{bmatrix}y_1 + 2y_3\\ y_2 + y_3\end{bmatrix} = \begin{bmatrix}0\\0\end{bmatrix}
\;\Rightarrow\; y_1 = -2y_3,\ y_2 = -y_3
```

With $`y_3 = 1`$: $`N(A^\top) = \text{span}\{(-2,-1,1)\}`$, a line.

**Step 6: check the right angles.** $`(-2,-1,1)\cdot(1,0,2) = -2 + 0 + 2 = 0`$ and $`(-2,-1,1)\cdot(0,1,1) = 0 - 1 + 1 = 0`$ ✓. The line $`N(A^\top)`$ is perpendicular to the plane $`C(A)`$, and $`2 + 1 = 3 = m`$. On the left, $`2 + 0 = 2 = n`$.

---

## 4. The Orthogonal Complement W⊥ 🟢

**Board, p.105.** "$`\mathbb{R}^k`$ is equipped with dot product / inner product." Let $`W`$ be a subspace of $`\mathbb{R}^k`$ with $`\dim W = d`$ (example: a plane through the origin in $`\mathbb{R}^3`$, so $`d = 2`$).

**Intuition first.** Stand in a room. The floor is a subspace $`W`$ (a plane). Which directions are perpendicular to **every** direction on the floor? Only straight up and straight down: the vertical line. That vertical line is the **orthogonal complement** of the floor. If $`W`$ is instead a single line (say a pencil lying on the floor pointing north), the directions perpendicular to it form a whole plane (east–west and up–down together).

**Definition (board, green).** Let $`S`$ be the collection of all vectors in $`\mathbb{R}^k`$ that are orthogonal to **every** vector in $`W`$:

```math
S = W^\perp = \{\vec u\in\mathbb{R}^k \;:\; \vec u\cdot\vec w = 0 \ \text{ for every } \vec w\in W\}.
```

$`W^\perp`$ is read "$`W`$ perp". The board first calls it $`S`$, proves it is a subspace (§5), and only then gives it the name **orthogonal complement subspace of $`W`$** (p.106).

**Why "for every" matters.** A vector that is perpendicular to *one* vector of the floor (north) but not to another (east) does not count. The condition must hold for all of $`W`$ at once.

**A shortcut that saves work** 🟡. You do not have to test infinitely many $`\vec w`$. If $`\vec w_1,\dots,\vec w_d`$ span $`W`$, then

```math
\vec u\in W^\perp \iff \vec u\cdot\vec w_1 = 0,\ \dots,\ \vec u\cdot\vec w_d = 0.
```

*Why:* any $`\vec w\in W`$ is $`c_1\vec w_1 + \dots + c_d\vec w_d`$, so $`\vec u\cdot\vec w = c_1(\vec u\cdot\vec w_1) + \dots + c_d(\vec u\cdot\vec w_d) = 0`$. Checking the spanning vectors is enough.

---

## 5. Proof: W⊥ Is a Subspace 🟢

**Board, pp.105–106.** "Can $`S`$ be a vector subspace?" We run the three checks of the subspace test (§2, tool 3).

**Check 1: non-empty?** The zero vector $`\vec 0`$ satisfies $`\vec 0\cdot\vec w = 0`$ for every $`\vec w`$. So $`\vec 0\in S`$. **YES.**

**Check 2: closed under vector addition?** Let $`\vec u,\vec v\in S`$ and let $`\vec w\in W`$ be arbitrary. Then $`\vec u\cdot\vec w = 0`$ and $`\vec v\cdot\vec w = 0`$, and the dot product distributes over addition:

```math
(\vec u + \vec v)\cdot\vec w = \vec u\cdot\vec w + \vec v\cdot\vec w = 0 + 0 = 0.
```

Since $`\vec w`$ was arbitrary, $`\vec u + \vec v\in S`$. **YES.**

**Check 3: closed under scalar multiplication?** Let $`\vec u\in S`$, $`\alpha`$ any real number, $`\vec w\in W`$:

```math
(\alpha\vec u)\cdot\vec w = \alpha(\vec u\cdot\vec w) = \alpha\cdot 0 = 0.
```

So $`\alpha\vec u\in S`$. **YES.** (The board wrote "for some real value $`\alpha`$"; the property must hold, and the working shows it holds, for **every** $`\alpha`$. See §20.)

**Conclusion (board):** $`S`$ is non-empty and closed under vector addition and scalar multiplication, so $`S = W^\perp`$ is a vector subspace of $`\mathbb{R}^k`$. ∎

**Two facts that fall out immediately** 🟡:

- $`W\cap W^\perp = \{\vec 0\}`$. If $`\vec u`$ is in both, then $`\vec u\cdot\vec u = 0`$, i.e. $`\lVert\vec u\rVert^2 = 0`$, so $`\vec u = \vec 0`$. (A non-zero vector cannot be perpendicular to itself.)
- $`W^\perp`$ is a subspace **even if $`W`$ were not**: nothing in the proof used that $`W`$ is a subspace. (On the board $`W`$ is a subspace anyway.)

---

## 6. Examples in ℝ² and ℝ³, and How to Compute W⊥ 🟢

**Board, pp.106–107.**

| Space | $`W`$ | $`W^\perp`$ | $`\dim W`$ | $`\dim W^\perp`$ |
|---|---|---|:-:|:-:|
| $`\mathbb{R}^2`$ | $`\{x_1(1,0)\}`$: the $`x_1`$-axis | $`\{x_2(0,1)\}`$: the $`x_2`$-axis | 1 | 1 |
| $`\mathbb{R}^2`$ | all of $`\mathbb{R}^2`$ | $`\{(0,0)\}`$: only the zero vector | 2 | 0 |
| $`\mathbb{R}^3`$ | $`\{x_1(1,0,0) + x_2(0,1,0)\}`$: the $`x_1x_2`$-plane | $`\{x_3(0,0,1)\}`$: the $`x_3`$-axis | 2 | 1 |
| $`\mathbb{R}^3`$ | the $`x_2x_3`$-plane | the $`x_1`$-axis | 2 | 1 |
| $`\mathbb{R}^3`$ | the $`x_1x_3`$-plane | the $`x_2`$-axis | 2 | 1 |

Check one row by hand: a vector on the $`x_2`$-axis is $`(0,t,0)`$; a vector in the $`x_1x_3`$-plane is $`(a,0,c)`$; their dot product is $`0\cdot a + t\cdot 0 + 0\cdot c = 0`$ ✓.

**Why $`W = \mathbb{R}^2`$ gives $`W^\perp = \{\vec 0\}`$:** a vector $`\vec u`$ perpendicular to everything in $`\mathbb{R}^2`$ is perpendicular to itself, so $`\vec u = \vec 0`$ (§5).

### How to compute W⊥ for any W 🟡 (beyond the board)

The board's examples are all coordinate axes and planes. For a tilted subspace, use the shortcut of §4 and turn it into a null-space problem:

1. Put the spanning vectors of $`W`$ as the **columns** of a matrix $`B`$.
2. $`\vec u\perp`$ every column $`\iff B^\top\vec u = \vec 0`$.
3. So $`\boxed{W^\perp = N(B^\top)}`$: solve a homogeneous system.

**Worked example 6.1.** $`W = \text{span}\{(1,1,0),\ (0,1,1)\}`$, a tilted plane in $`\mathbb{R}^3`$.

```math
B^\top\vec u = \begin{bmatrix}1&1&0\\0&1&1\end{bmatrix}\begin{bmatrix}u_1\\u_2\\u_3\end{bmatrix} = \begin{bmatrix}u_1 + u_2\\u_2 + u_3\end{bmatrix} = \begin{bmatrix}0\\0\end{bmatrix}
\;\Rightarrow\; u_1 = -u_2,\ u_3 = -u_2.
```

Take $`u_2 = -1`$: $`\vec u = (1,-1,1)`$. So $`W^\perp = \text{span}\{(1,-1,1)\}`$, the line through $`(1,-1,1)`$.
Check: $`(1,-1,1)\cdot(1,1,0) = 1 - 1 + 0 = 0`$ ✓ and $`(1,-1,1)\cdot(0,1,1) = 0 - 1 + 1 = 0`$ ✓.

![A tilted plane W and its orthogonal complement, the line through (1,−1,1)](images/11_plane_and_normal_line.png)

In school geometry, $`(1,-1,1)`$ is the **normal vector** of the plane $`x_1 - x_2 + x_3 = 0`$. The orthogonal complement of a plane in $`\mathbb{R}^3`$ is just the line along its normal.

---

## 7. The Dimension Formula dim W⊥ = n − d 🟡

**Board, p.107 (orange).** If $`V`$ is a vector space of dimension $`n`$ and $`W`$ is a $`d`$-dimensional subspace of $`V`$, then

```math
\dim V = \dim W + \dim W^\perp \quad\Longrightarrow\quad \boxed{\dim W^\perp = n - d}.
```

**Check against every table row in §6:** $`1 + 1 = 2`$, $`2 + 0 = 2`$, $`2 + 1 = 3`$ ✓.

**Why it is true** (the board states it; here is the reason) 🔴. Pick a basis $`\vec w_1,\dots,\vec w_d`$ of $`W`$ and put it into the columns of the $`n\times d`$ matrix $`B`$. By §6, $`W^\perp = N(B^\top)`$. $`B^\top`$ is $`d\times n`$ with rank $`d`$ (its rows are the independent basis vectors). Rank–nullity for $`B^\top`$ (which has $`n`$ columns) gives

```math
\dim N(B^\top) = n - \operatorname{rank}(B^\top) = n - d. \qquad\blacksquare
```

**What the formula really says** 🟡. $`W`$ and $`W^\perp`$ share only $`\vec 0`$ (§5) and their dimensions add up to $`n`$. Together they fill the whole space with no overlap and no gap. Consequences:

- **Unique split.** Every $`\vec v\in\mathbb{R}^n`$ can be written in exactly one way as $`\vec v = \vec w + \vec u`$ with $`\vec w\in W`$ and $`\vec u\in W^\perp`$. ($`\vec w`$ is the projection of $`\vec v`$ onto $`W`$; this is what §10 uses.)
- **Complement of the complement.** $`(W^\perp)^\perp = W`$. The floor's perpendicular is the vertical line; the vertical line's perpendicular is the floor again.

---

## 8. Null Space ⊥ Row Space, Left Null Space ⊥ Column Space 🟡

**Board, p.108.** Now apply the orthogonal complement to the four subspaces of a real $`m\times n`$ matrix $`A`$:

```math
N_A,\ R_{A^\top}\subseteq\mathbb{R}^n \qquad\qquad N_{A^\top},\ R_A\subseteq\mathbb{R}^m.
```

### Theorem 1: every null-space vector is perpendicular to every row-space vector

**Proof, step by step (board's argument).**

1. Take any $`\vec x\in N_A`$, so $`A\vec x = \vec 0`$ (in $`\mathbb{R}^m`$).
2. Take **any** $`\vec y\in\mathbb{R}^m`$. Then $`\vec y\cdot(A\vec x) = \vec y\cdot\vec 0 = 0`$.
3. Rewrite the dot product as a matrix product, using $`\vec u\cdot\vec v = \vec v^\top\vec u`$: $`\vec y\cdot(A\vec x) = (A\vec x)^\top\vec y`$.
4. The transpose of a product reverses the order: $`(A\vec x)^\top = \vec x^\top A^\top`$. So $`\vec x^\top A^\top\vec y = 0`$.
5. Read it back as a dot product: $`\vec x\cdot(A^\top\vec y) = 0`$, for all $`\vec x\in N_A`$ and all $`\vec y\in\mathbb{R}^m`$.
6. As $`\vec y`$ ranges over $`\mathbb{R}^m`$, the vectors $`A^\top\vec y`$ fill exactly the row space $`R_{A^\top}`$ (§3). So every null-space vector is perpendicular to every row-space vector: $`N_A\perp R_{A^\top}`$. ∎

**In plain words:** $`A\vec x = \vec 0`$ says "row 1 · $`\vec x`$ = 0, row 2 · $`\vec x`$ = 0, …". A null-space vector is perpendicular to every row, hence to every combination of rows.

### Theorem 2: they are orthogonal complements

The board concludes $`R_{A^\top} = N_A^\perp`$ and $`N_A = R_{A^\top}^\perp`$. Theorem 1 gives only half of this: every row-space vector lies in $`N_A^\perp`$, i.e. $`R_{A^\top}\subseteq N_A^\perp`$. The other half is a **dimension count** (§7):

```math
\dim N_A^\perp = n - \dim N_A = n - (n - r) = r = \dim R_{A^\top}.
```

A subspace sitting inside another subspace **of the same dimension** must equal it. So $`R_{A^\top} = N_A^\perp`$, and taking complements again (§7), $`N_A = R_{A^\top}^\perp`$. ∎

### Theorem 3: the same on the output side (board, p.109)

"Similarly we can prove $`N_{A^\top}`$ & $`R_A`$ are orthogonal complements." The proof is Theorem 1 with $`A`$ replaced by $`A^\top`$: if $`A^\top\vec y = \vec 0`$, then for every $`\vec x\in\mathbb{R}^n`$,

```math
\vec y\cdot(A\vec x) = \vec y^\top A\vec x = (A^\top\vec y)^\top\vec x = \vec 0^\top\vec x = 0,
```

so $`\vec y`$ is perpendicular to every column-space vector. Dimensions: $`\dim N_{A^\top} = m - r`$ and $`\dim R_A = r`$ add to $`m`$, so

```math
\boxed{R_A = N_{A^\top}^\perp,\qquad N_{A^\top} = R_A^\perp.}
```

**Why we care (the bridge to least squares).** $`\mathbb{R}^m`$ splits into $`R_A`$ and $`N_{A^\top}`$, perpendicular to each other. Any $`\vec b`$ therefore splits uniquely as

```math
\vec b = \underbrace{\hat b}_{\in R_A\ (\text{reachable})} + \underbrace{\vec e}_{\in N_{A^\top}\ (\text{unreachable})}.
```

The reachable part $`\hat b`$ is what least squares will hit; the unreachable part $`\vec e`$ is the error we cannot avoid. The board's p.109 picture shows exactly this: $`\vec b`$ drawn between the two boxes, with dashed lines dropping it onto $`R_A`$ and onto $`N_{A^\top}`$ (and a small 2-D inset splitting $`(2,3)`$ into $`(2,0) + (0,3)`$ along the axes).

---

## 9. When Ax = b Has No Solution 🟢

**Board, p.110.**

```math
A = \begin{bmatrix}1&0\\0&1\\2&1\end{bmatrix},\qquad \vec x = \begin{bmatrix}x_1\\x_2\end{bmatrix},\qquad \vec b = \begin{bmatrix}1\\1\\2\end{bmatrix}.
```

Written out, $`A\vec x = \vec b`$ is three equations in two unknowns:

```math
x_1 = 1,\qquad x_2 = 1,\qquad 2x_1 + x_2 = 2.
```

The first two force $`x_1 = x_2 = 1`$; then the third says $`2 + 1 = 2`$, i.e. $`3 = 2`$. **Inconsistent: no solution exists.**

**The column picture (board, yellow).** The same system says

```math
x_1\begin{bmatrix}1\\0\\2\end{bmatrix} + x_2\begin{bmatrix}0\\1\\1\end{bmatrix} = \begin{bmatrix}1\\1\\2\end{bmatrix}.
```

No $`(x_1, x_2)`$ works because $`(1,1,2)`$ is **not in the column space** of $`A`$. From Worked example 3.1, column-space vectors have the form $`(x_1, x_2, 2x_1 + x_2)`$: the third entry must equal twice the first plus the second. For $`\vec b`$: $`2(1) + 1 = 3 \neq 2`$. ✗

**Another way to see it** 🟡: by §8, $`\vec b\in R_A`$ exactly when $`\vec b`$ is perpendicular to the left null space, spanned by $`(-2,-1,1)`$. Here $`(-2,-1,1)\cdot(1,1,2) = -2 - 1 + 2 = -1 \neq 0`$, so $`\vec b`$ is not reachable. (The non-zero result is the same "off by one" as $`3 \neq 2`$.)

**This is the normal situation in data science.** $`A`$ is tall (more rows/observations $`m`$ than columns/parameters $`n`$), and noise pushes $`\vec b`$ off the column space almost surely.

---

## 10. The Idea: Replace b by Its Shadow b̂ 🟢

**Board, pp.111–112.**

> "If we can find a vector that approximates the $`(1,1,2)`$ vector in the col. sp($`A`$), we can get a solution, as every vector in the col. sp($`A`$) is a linear combination of the columns of $`A`$."
> "We project $`\vec b`$ onto the col. space of $`A`$ and call that $`\hat b`$ ⇒ we can find a solution to $`A\vec x = \hat b`$ such that $`\lVert\vec b - \hat b\rVert^2`$ is minimum."

**Analogy.** You want to stand exactly at $`\vec b`$, but you are only allowed to walk on the floor (the column space). The best you can do is stand at the point of the floor **directly below** $`\vec b`$: your **shadow** under a lamp straight overhead. Any other floor point is farther away, because you would have to add a sideways distance.

**Vocabulary.**

- $`\hat b`$ ("b-hat"): the **orthogonal projection** of $`\vec b`$ onto the column space. "Orthogonal" because we drop straight down (at a right angle), not at a slant.
- $`\vec x^*`$ ("x-star"): the input that produces the shadow, $`A\vec x^* = \hat b`$. This is the **least-squares solution**.
- $`\vec e = \vec b - \hat b`$: the **error** (residual) vector.
- $`\lVert\vec b - \hat b\rVert^2`$: the squared length of the error, $`e_1^2 + e_2^2 + \dots + e_m^2`$: a **sum of squared errors**. Making it "least" is where the name **least squares** comes from.

**Why the perpendicular drop gives the minimum** 🔴 (the board takes it as the definition of $`\hat b`$; here is the reason). Let $`\vec p`$ be any other point of the column space. Then $`\hat b - \vec p`$ also lies in the column space, so it is perpendicular to $`\vec e = \vec b - \hat b`$. By Pythagoras,

```math
\lVert\vec b - \vec p\rVert^2 = \lVert(\vec b - \hat b) + (\hat b - \vec p)\rVert^2 = \lVert\vec b - \hat b\rVert^2 + \lVert\hat b - \vec p\rVert^2 \;\ge\; \lVert\vec b - \hat b\rVert^2,
```

with equality only when $`\vec p = \hat b`$. (The cross term $`2(\vec b - \hat b)\cdot(\hat b - \vec p)`$ vanishes because of the right angle.) §15 checks this numerically.

---

## 11. Deriving the Normal Equations 🟡

**Board, pp.112–114 (28 Oct).** We know what we want ($`\hat b = A\vec x^*`$ with $`\vec b - \hat b`$ perpendicular to the column space). Now we turn that into an equation for $`\vec x^*`$.

![b, its projection b̂ onto the plane C(A), and the perpendicular error e](images/11_project_b_onto_colspace.png)

**Step 1: describe every column-space vector.** Every vector in $`C(A)`$ has the form $`A\vec y`$ for some $`\vec y\in\mathbb{R}^n`$ (board: "colsp($`A`$) $`= A\vec y,\ \vec y\in\mathbb{R}^n`$").

**Step 2: write "error ⊥ column space".**

```math
(\vec b - \hat b)\cdot A\vec y = 0 \qquad\text{for all } \vec y\in\mathbb{R}^n.
```

**Step 3: substitute $`\hat b = A\vec x^*`$.**

```math
(\vec b - A\vec x^*)\cdot A\vec y = 0 \qquad\text{for all } \vec y.
```

**Step 4: dot product as a matrix product** ($`\vec u\cdot\vec v = \vec v^\top\vec u`$), then reverse the transpose ($`(A\vec y)^\top = \vec y^\top A^\top`$):

```math
(A\vec y)^\top(\vec b - A\vec x^*) = 0 \;\Longrightarrow\; \vec y^\top A^\top(\vec b - A\vec x^*) = 0 \;\Longrightarrow\; \vec y^\top\big(A^\top\vec b - A^\top A\vec x^*\big) = 0 \quad\text{for all } \vec y.
```

**Step 5: read it as a dot product again** (board, p.114):

```math
\big(A^\top\vec b - A^\top A\vec x^*\big)\cdot\vec y = 0 \qquad\text{for all } \vec y\in\mathbb{R}^n.
```

So the vector $`\vec z = A^\top\vec b - A^\top A\vec x^*`$ (it lives in $`\mathbb{R}^n`$) is orthogonal to **every** vector of $`\mathbb{R}^n`$.

**Step 6: the only such vector is $`\vec 0`$.** *Why:* choose $`\vec y = \vec z`$ itself. Then $`\vec z\cdot\vec z = \lVert\vec z\rVert^2 = 0`$, so $`\vec z = \vec 0`$. Hence

```math
A^\top\vec b - A^\top A\vec x^* = \vec 0 \quad\Longrightarrow\quad \boxed{(A^\top A)\,\vec x^* = A^\top\vec b}\qquad\text{(the normal equations).}
```

**Step 7: solve, if $`A^\top A`$ is invertible.** Multiply both sides on the left by $`(A^\top A)^{-1}`$:

```math
(A^\top A)^{-1}(A^\top A)\vec x^* = (A^\top A)^{-1}A^\top\vec b \;\Longrightarrow\; I\vec x^* = (A^\top A)^{-1}A^\top\vec b \;\Longrightarrow\; \boxed{\vec x^* = (A^\top A)^{-1}A^\top\vec b}\ \text{(least-squares solution).}
```

**Why "normal"?** In geometry, *normal* means *perpendicular*. The equations say the error is normal to the column space. Equivalently (§8): $`A^\top\vec e = \vec 0`$, i.e. **the error lies in the left null space** $`N(A^\top)`$.

**Sizes, so nothing is mysterious.** $`A`$ is $`m\times n`$, so $`A^\top A`$ is $`n\times n`$ (small and square: one row and column per unknown) and $`A^\top\vec b`$ is $`n\times 1`$. We replaced $`m`$ unsolvable equations by $`n`$ solvable ones.

---

## 12. Finishing the p.110 Example 🟡

The board set up the p.110 system, explained the projection, then moved to the line-fitting example without computing $`\vec x^*`$ for $`\vec b = (1,1,2)`$. Here it is.

**Step 1: the two small products.**

```math
A^\top A = \begin{bmatrix}1&0&2\\0&1&1\end{bmatrix}\begin{bmatrix}1&0\\0&1\\2&1\end{bmatrix} = \begin{bmatrix}1+0+4 & 0+0+2\\ 0+0+2 & 0+1+1\end{bmatrix} = \begin{bmatrix}5&2\\2&2\end{bmatrix},
\qquad
A^\top\vec b = \begin{bmatrix}1+0+4\\0+1+2\end{bmatrix} = \begin{bmatrix}5\\3\end{bmatrix}.
```

**Step 2: invert the 2×2.** $`\det(A^\top A) = 5\cdot 2 - 2\cdot 2 = 6`$. For a 2×2 matrix $`\begin{bmatrix}a&b\\c&d\end{bmatrix}`$ the inverse is $`\frac{1}{ad - bc}\begin{bmatrix}d&-b\\-c&a\end{bmatrix}`$:

```math
(A^\top A)^{-1} = \frac16\begin{bmatrix}2&-2\\-2&5\end{bmatrix}.
```

**Step 3: solve.**

```math
\vec x^* = \frac16\begin{bmatrix}2&-2\\-2&5\end{bmatrix}\begin{bmatrix}5\\3\end{bmatrix} = \frac16\begin{bmatrix}10 - 6\\-10 + 15\end{bmatrix} = \begin{bmatrix}2/3\\5/6\end{bmatrix}.
```

**Step 4: the shadow and the error.**

```math
\hat b = A\vec x^* = \begin{bmatrix}2/3\\5/6\\2(2/3) + 5/6\end{bmatrix} = \begin{bmatrix}2/3\\5/6\\13/6\end{bmatrix},
\qquad
\vec e = \vec b - \hat b = \begin{bmatrix}1/3\\1/6\\-1/6\end{bmatrix}.
```

**Step 5: check everything.**

- $`\hat b`$ is in the column space: third entry $`= 2(2/3) + 5/6 = 13/6`$ ✓.
- Error ⊥ both columns: $`A^\top\vec e = (1/3 + 0 - 2/6,\ 0 + 1/6 - 1/6) = (0, 0)`$ ✓.
- The error lies in the left null space: $`\vec e = -\tfrac16(-2,-1,1)`$ ✓ (a multiple of the vector found in §3).
- Squared error: $`\lVert\vec e\rVert^2 = \tfrac19 + \tfrac1{36} + \tfrac1{36} = \tfrac{6}{36} = \tfrac16`$. No choice of $`(x_1, x_2)`$ does better.

**Compare with the "obvious" guess** $`x_1 = x_2 = 1`$ (from the first two equations): $`A(1,1) = (1,1,3)`$, error $`(0,0,-1)`$, squared error $`1 > \tfrac16`$. Least squares spreads the misfit over all three equations instead of dumping it on one.

---

## 13. When Does (AᵀA)⁻¹ Exist? Full Column Rank & the Pseudo-inverse 🟡

**Board, p.115.** $`(A^\top A)`$ must be invertible (for the formula $`\vec x^* = (A^\top A)^{-1}A^\top\vec b`$; §16 shows what to do when it is not). $`A^\top A`$ is $`n\times n`$, so it is invertible exactly when its rank is $`n`$. The board concludes: **rank of $`A`$ = $`n`$**, i.e. the number of linearly independent columns of $`A`$ is $`n`$: "$`A`$ must be a full rank matrix". Precisely, $`A`$ must have **full column rank** (all $`n`$ columns independent, which needs $`m\ge n`$); see §20.

**Why rank($`A^\top A`$) = rank($`A`$)** 🔴. It is enough to show the two matrices have the same null space (then rank–nullity gives the same rank, since both have $`n`$ columns).

- If $`A\vec x = \vec 0`$ then $`A^\top A\vec x = A^\top\vec 0 = \vec 0`$.
- If $`A^\top A\vec x = \vec 0`$, multiply by $`\vec x^\top`$: $`\vec x^\top A^\top A\vec x = (A\vec x)^\top(A\vec x) = \lVert A\vec x\rVert^2 = 0`$, so $`A\vec x = \vec 0`$.

So $`N(A^\top A) = N(A)`$. If the columns of $`A`$ are independent, $`N(A) = \{\vec 0\}`$, so $`N(A^\top A) = \{\vec 0\}`$ and the square matrix $`A^\top A`$ is invertible. ∎

**The pseudo-inverse (board, blue).** The matrix that turns $`\vec b`$ into $`\vec x^*`$,

```math
A^{+} = (A^\top A)^{-1}A^\top\qquad(n\times m),
```

is called the **pseudo-inverse** of $`A`$. It behaves like an inverse for a non-square matrix: $`A^+A = I_n`$. ([Note 08 §9](08-Dot-Product-Projections-Least-Squares.md#9-the-pseudo-inverse-) has more; §16 below shows what replaces it when the columns are dependent.)

**Regression notation (board, yellow).** Statistics writes the same thing as

```math
\vec y = X\vec\beta,\qquad \vec\beta = \begin{bmatrix}c\\m\end{bmatrix},\qquad \hat\beta = (X^\top X)^{-1}X^\top\vec y.
```

$`X`$ (the **design matrix**) plays the role of $`A`$, the observed outputs $`\vec y`$ play $`\vec b`$, and the parameters $`\vec\beta`$ (intercept $`c`$, slope $`m`$) play $`\vec x`$. Careful: in this notation $`x`$ means the *input data*, not the unknown.

---

## 14. Worked Example: the Line of Best Fit 🟢

**Board, pp.116–119.** *Find the line of best fit for the data $`(x, y) = (1,1),\ (1,2),\ (2,3)`$.*

"Linear regression: we need to find the intercept and slope", the **model parameters**.

![The three data points, the least-squares line and three other lines, and the SSE bowl](images/11_line_fit_and_sse_bowl.png)

**Step 1: why no exact line exists.** Two points share $`x = 1`$ but have different $`y`$ (1 and 2). A line (a function of $`x`$) gives one $`y`$ per $`x`$, so no line passes through both.

**Step 2: write one equation per point.** A straight line is $`y = c + mx`$ ($`c`$ = intercept, $`m`$ = slope).

| point | equation |
|---|---|
| $`(x_1, y_1) = (1, 1)`$ | $`1 = c + m(1)`$ |
| $`(x_2, y_2) = (1, 2)`$ | $`2 = c + m(1)`$ |
| $`(x_3, y_3) = (2, 3)`$ | $`3 = c + m(2)`$ |

**Step 3: matrix form (p.117).** The unknowns are $`c`$ and $`m`$, so the first column of $`A`$ multiplies $`c`$ (all ones) and the second multiplies $`m`$ (the $`x`$ values):

```math
\underbrace{\begin{bmatrix}1&1\\1&1\\1&2\end{bmatrix}}_{A}\underbrace{\begin{bmatrix}c\\m\end{bmatrix}}_{\vec x^*} = \underbrace{\begin{bmatrix}1\\2\\3\end{bmatrix}}_{\vec b}.
```

Inconsistent, so we look for the least-squares solution $`\vec x^* = (A^\top A)^{-1}A^\top\vec b`$.

**Step 4: check $`(A^\top A)^{-1}`$ exists first (p.117).** The columns $`(1,1,1)`$ and $`(1,1,2)`$ are independent, so rank $`A = 2 = n`$; $`A^\top A`$ is $`2\times 2`$ with rank 2: invertible ✓.

**Step 5: compute $`A^\top A`$ and $`A^\top\vec b`$ (p.118).**

```math
A^\top A = \begin{bmatrix}1&1&1\\1&1&2\end{bmatrix}\begin{bmatrix}1&1\\1&1\\1&2\end{bmatrix} = \begin{bmatrix}3&4\\4&6\end{bmatrix},
\qquad
A^\top\vec b = \begin{bmatrix}1&1&1\\1&1&2\end{bmatrix}\begin{bmatrix}1\\2\\3\end{bmatrix} = \begin{bmatrix}6\\9\end{bmatrix}.
```

What the entries mean: $`3`$ = number of points, $`4 = \sum x_i`$, $`6 = \sum x_i^2`$, $`6 = \sum y_i`$, $`9 = \sum x_iy_i = 1 + 2 + 6`$.

**Step 6: invert using the adjugate (p.118).** $`\det(A^\top A) = 3\cdot 6 - 4\cdot 4 = 2`$; the adjugate of $`\begin{bmatrix}a&b\\c&d\end{bmatrix}`$ is $`\begin{bmatrix}d&-b\\-c&a\end{bmatrix}`$:

```math
(A^\top A)^{-1} = \frac{1}{\det(A^\top A)}\operatorname{Adj}(A^\top A) = \frac12\begin{bmatrix}6&-4\\-4&3\end{bmatrix}.
```

**Step 7: solve.**

```math
\begin{bmatrix}c\\m\end{bmatrix} = \frac12\begin{bmatrix}6&-4\\-4&3\end{bmatrix}\begin{bmatrix}6\\9\end{bmatrix} = \frac12\begin{bmatrix}36 - 36\\-24 + 27\end{bmatrix} = \frac12\begin{bmatrix}0\\3\end{bmatrix} = \begin{bmatrix}0\\3/2\end{bmatrix}.
```

**Model parameters $`(c, m) = (0, 3/2)`$; the fitted line is $`\hat y = \tfrac32 x`$ (p.119).**

**Step 8: predictions and errors (p.119).**

| $`x`$ | given $`y`$ | estimated $`\hat y = 1.5x`$ | error $`e = y - \hat y`$ |
|:-:|:-:|:-:|:-:|
| 1 | 1 | 3/2 | −1/2 |
| 1 | 2 | 3/2 | +1/2 |
| 2 | 3 | 3 | 0 |

```math
\lVert\vec e\rVert^2 = \left(-\tfrac12\right)^2 + \left(\tfrac12\right)^2 + 0^2 = \boxed{\tfrac12}.
```

**Step 9: sanity checks (not on the board).**

- **Intuition.** At $`x = 1`$ the line passes through $`1.5`$, the **average** of the two $`y`$ values there; at $`x = 2`$ it passes exactly through $`3`$. Nothing better is possible.
- **Error ⊥ columns.** $`A^\top\vec e = (-\tfrac12 + \tfrac12 + 0,\ -\tfrac12 + \tfrac12 + 0) = (0,0)`$ ✓. The first entry says **the errors sum to zero** (because of the column of ones); the second says they are uncorrelated with $`x`$. Every least-squares line with an intercept has both properties.

---

## 15. Is It Really the Best? Comparing Other Lines 🟢

**Board, pp.120–121.** To convince the class, the professor tried three other lines.

| line $`(c, m)`$ | $`\hat y`$ at $`x = 1, 1, 2`$ | error $`\vec e = \vec y - \hat y`$ | $`\lVert\vec e\rVert^2`$ |
|---|---|---|:-:|
| **(0, 3/2)** (least squares) | 3/2, 3/2, 3 | (−1/2, 1/2, 0) | **1/2** |
| (0, 0): $`\hat y = 0`$ | 0, 0, 0 | (1, 2, 3) | $`1 + 4 + 9 = 14`$ |
| (1, 3): $`\hat y = 1 + 3x`$ | 4, 4, 7 | (−3, −2, −4) | $`9 + 4 + 16 = 29`$ |
| (−0.5, 1): $`\hat y = -0.5 + x`$ | 0.5, 0.5, 1.5 | (1/2, 3/2, 3/2) | $`\tfrac14 + \tfrac94 + \tfrac94 = \tfrac{19}{4}`$ |

Every other line has a larger squared error: $`14,\ 29,\ \tfrac{19}{4} > \tfrac12`$.

**Picture of "best".** The right panel of the figure in §14 plots the squared error for every $`(c, m)`$. It is a bowl with a single lowest point at $`(0, 3/2)`$; the three other lines sit higher up the walls.

**An exact formula for how much worse** 🔴. The Pythagoras argument of §10 becomes, for any parameters $`\vec x`$:

```math
\lVert\vec b - A\vec x\rVert^2 = \underbrace{\lVert\vec b - A\vec x^*\rVert^2}_{=\,1/2} + \underbrace{(\vec x - \vec x^*)^\top A^\top A\,(\vec x - \vec x^*)}_{\ge 0}.
```

Check with $`(c, m) = (1, 3)`$: $`\vec x - \vec x^* = (1, 1.5)`$ and $`(1, 1.5)\begin{bmatrix}3&4\\4&6\end{bmatrix}\begin{bmatrix}1\\1.5\end{bmatrix} = 3 + 12 + 13.5 = 28.5`$; $`28.5 + 0.5 = 29`$ ✓. The same formula gives $`14`$ and $`\tfrac{19}{4}`$ for the other two lines.

---

## 16. Ex 2: When AᵀA Is Not Invertible 🟡

**Board, pp.122–124.** *Fit a line of best fit for $`(x, y) = (1,1),\ (1,0),\ (1,0)`$.*

**Step 1: set up.** All three points have $`x = 1`$:

```math
\underbrace{\begin{bmatrix}1&1\\1&1\\1&1\end{bmatrix}}_{A}\begin{bmatrix}c\\m\end{bmatrix} = \underbrace{\begin{bmatrix}1\\0\\0\end{bmatrix}}_{\vec b}\qquad\text{inconsistent } (c + m \text{ cannot be 1 and 0}).
```

**Step 2: the formula fails.** The two columns of $`A`$ are identical, so rank $`A = 1`$. $`A^\top A = \begin{bmatrix}3&3\\3&3\end{bmatrix}`$ is $`2\times 2`$ with rank 1 (determinant $`9 - 9 = 0`$): **not invertible**. So $`\vec x^* = (A^\top A)^{-1}A^\top\vec b`$ "does not work".

**Step 3: but the normal equations still work (p.123).**

```math
\begin{bmatrix}3&3\\3&3\end{bmatrix}\begin{bmatrix}c\\m\end{bmatrix} = A^\top\vec b = \begin{bmatrix}1&1&1\\1&1&1\end{bmatrix}\begin{bmatrix}1\\0\\0\end{bmatrix} = \begin{bmatrix}1\\1\end{bmatrix}
\;\Rightarrow\; 3c + 3m = 1 \;\Rightarrow\; m = \tfrac13 - c.
```

Two identical equations, two unknowns: **infinitely many solutions**, one for each choice of $`c`$. The board writes the whole family as one formula, $`\hat y = c + \left(\tfrac13 - c\right)x`$, and tabulates a few members:

| $`c`$ | 0 | 1/3 | 2/3 | −2/3 | … |
|---|---|---|---|---|---|
| $`m = \tfrac13 - c`$ | 1/3 | 0 | −1/3 | 1 | … |

**Step 4: they are all equally good (pp.123–124).** For any of them the prediction at $`x = 1`$ is $`c + m = \tfrac13`$, so $`\hat y = (\tfrac13, \tfrac13, \tfrac13)`$ and

```math
\vec e = \begin{bmatrix}1\\0\\0\end{bmatrix} - \begin{bmatrix}1/3\\1/3\\1/3\end{bmatrix} = \begin{bmatrix}2/3\\-1/3\\-1/3\end{bmatrix},\qquad \lVert\vec e\rVert^2 = \tfrac49 + \tfrac19 + \tfrac19 = \tfrac23.
```

The board computes it for $`(c, m) = (0, \tfrac13)`$ and $`(\tfrac13, 0)`$; we checked all four columns of the table: each gives $`\tfrac23`$.

![Ex 2: every line through (1, 1/3) fits equally well; the error surface is a valley](images/11_rank_deficient_valley.png)

**What is going on (intuition).** All the data sit at $`x = 1`$. The data say "at $`x = 1`$, predict the average $`\tfrac13`$", but nothing about how $`y`$ changes with $`x`$. So the slope is **undetermined**: every line through the point $`(1, \tfrac13)`$ is a best fit. The squared-error surface is a **valley** with a flat floor along $`c + m = \tfrac13`$, not a bowl with one bottom.

**Three facts worth remembering** 🔴.

1. **The normal equations always have a solution**, even when $`A^\top A`$ is singular. ($`A^\top\vec b`$ lies in the row space $`C(A^\top)`$, and $`C(A^\top A) = C(A^\top)`$ because the two have the same rank and $`C(A^\top A)\subseteq C(A^\top)`$.)
2. **The shadow $`\hat b`$ is always unique**; only the recipe $`\vec x^*`$ that produces it may not be. Projection onto a subspace has one answer.
3. **The pseudo-inverse picks one answer**: the **shortest** $`\vec x^*`$. Among all $`(c, \tfrac13 - c)`$, the length $`c^2 + (\tfrac13 - c)^2`$ is smallest at $`c = \tfrac16`$, giving $`(c, m) = (\tfrac16, \tfrac16)`$. NumPy's `np.linalg.pinv` and `np.linalg.lstsq` return exactly this (§18).

**In practice:** a singular $`A^\top A`$ means **redundant features** (here the "intercept" column and the "$`x`$" column are the same). Fixes: collect data with varied $`x`$, drop a duplicate column, or add regularisation (**ridge regression**: minimise $`\lVert\vec b - A\vec x\rVert^2 + \lambda\lVert\vec x\rVert^2`$ for a small $`\lambda > 0`$, which replaces $`A^\top A`$ by the always-invertible $`A^\top A + \lambda I`$).

---

## 17. 🏭 Real-World Case Studies

### 17.1 Every linear regression is these two lectures

Predicting house prices from area and age, sales from advertising spend, or exam marks from hours studied: each is $`X\vec\beta \approx \vec y`$ with many more houses (rows) than features (columns). `sklearn.linear_model.LinearRegression` returns the least-squares $`\hat\beta`$: the fitted prices are the projection of the true prices onto the column space of the feature matrix, and the residuals are perpendicular to every feature column (they sum to zero and are uncorrelated with each feature, as in §14 Step 9). Internally it calls a least-squares solver rather than forming $`(X^\top X)^{-1}`$, for the stability reasons in §18.

### 17.2 The dummy-variable trap is Ex 2

Encode a "city" feature with one 0/1 column per city (Delhi, Mumbai, Bengaluru) **and** keep an intercept column of ones. Every row has exactly one 1 among the city columns, so the three city columns add up to the intercept column: the columns of $`X`$ are dependent, $`X^\top X`$ is singular, and $`\hat\beta`$ is not unique, exactly like §16. The standard fix is to drop one city column (`pandas.get_dummies(..., drop_first=True)` or scikit-learn's `OneHotEncoder(drop="first")`). The predictions were never the problem: as §16 showed, $`\hat y`$ is unique either way.

### 17.3 Removing a direction: orthogonal complements in word embeddings

Word embeddings place words as vectors in $`\mathbb{R}^{300}`$. Bolukbasi et al. (2016) found a "gender direction" $`\vec g`$ (roughly the difference between the vectors for *she* and *he*) and removed it from words that should be gender-neutral, such as *programmer* or *nurse*, by replacing each such vector $`\vec v`$ with its projection onto $`\{\vec g\}^\perp`$:

```math
\vec v_{\text{debiased}} = \vec v - \frac{\vec v\cdot\vec g}{\vec g\cdot\vec g}\,\vec g .
```

That is "keep the part in the orthogonal complement" (§4) with $`W = \text{span}\{\vec g\}`$. (Later work showed this hides rather than removes much of the bias, which is a useful caution about what a projection can and cannot do.)

### 17.4 Calibrating a sensor

A temperature sensor outputs a voltage $`v`$; you record $`(v_i, T_i)`$ against a reference thermometer at, say, 20 temperatures and fit $`T = c + mv`$. Twenty equations, two unknowns, noisy data: the calibration constants are the least-squares solution of §14. If all readings were taken at the same temperature, every $`v_i`$ would be (nearly) equal and you would hit §16: the slope cannot be determined. This is why calibration protocols spread measurements across the whole range.

---

## 18. 💻 Code Walkthrough

```python
import numpy as np
from scipy.linalg import null_space
r = lambda v: np.round(v, 4) + 0.0                # round for display (and turn -0.0 into 0.0)

# 1. Orthogonal complement of W = span{(1,1,0), (0,1,1)}: W⊥ = N(Bᵀ)
B = np.array([[1, 0], [1, 1], [0, 1.0]])        # columns span W
Wperp = null_space(B.T)
print(r(Wperp.ravel() / Wperp[0, 0]))  # scaled so the first entry is 1

# 2. The p.110 system: no exact solution, so solve the normal equations
A = np.array([[1, 0], [0, 1], [2, 1.0]])
b = np.array([1, 1, 2.0])
x_star = np.linalg.solve(A.T @ A, A.T @ b)
b_hat = A @ x_star
e = b - b_hat
print(r(x_star), r(b_hat), r(e))
print(r(A.T @ e), r(e @ e))                            # e ⊥ both columns; squared error

# 3. The board's line fit (pp.116–119)
X = np.array([[1, 1], [1, 1], [1, 2.0]])         # column of ones (for c), then x
y = np.array([1, 2, 3.0])
print(r(np.linalg.solve(X.T @ X, X.T @ y)))         # (c, m)
print(r(np.linalg.lstsq(X, y, rcond=None)[0]))      # same answer, more stable method

# 4. Ex 2 (pp.122–124): rank-deficient, (AᵀA)⁻¹ does not exist
X2 = np.ones((3, 2)); y2 = np.array([1, 0, 0.0])
print(np.linalg.matrix_rank(X2), np.linalg.matrix_rank(X2.T @ X2))
beta = np.linalg.pinv(X2) @ y2                   # shortest least-squares solution
print(r(beta), r(X2 @ beta), r(np.sum((y2 - X2 @ beta) ** 2)))
```

Output:

```text
[ 1. -1.  1.]
[0.6667 0.8333] [0.6667 0.8333 2.1667] [ 0.3333  0.1667 -0.1667]
[0. 0.] 0.1667
[0.  1.5]
[0.  1.5]
1 1
[0.1667 0.1667] [0.3333 0.3333 0.3333] 0.6667
```

Line by line: $`W^\perp`$ is the line through $`(1,-1,1)`$ (§6); the p.110 answer is $`\vec x^* = (\tfrac23, \tfrac56)`$ with error $`(\tfrac13, \tfrac16, -\tfrac16)`$, perpendicular to both columns, squared length $`\tfrac16`$ (§12); the line fit is $`(c, m) = (0, 1.5)`$ both ways (§14); Ex 2 has rank 1, and the pseudo-inverse picks $`(c, m) = (\tfrac16, \tfrac16)`$ with fitted values $`\tfrac13`$ and squared error $`\tfrac23`$ (§16).

**Rule of thumb.** Use `np.linalg.lstsq` (or scikit-learn) in real work, not `inv(X.T @ X)`. Forming $`X^\top X`$ squares the condition number (small rounding errors get amplified), and `inv` fails outright when the columns are dependent; `lstsq` handles both ([Note 08 §13](08-Dot-Product-Projections-Least-Squares.md#13--code-walkthrough)).

---

## 19. 🎓 Professor Emphasised

1. **Draw the four-subspace map** (p.104): row space and null space in $`\mathbb{R}^n`$, column space and left null space in $`\mathbb{R}^m`$, each pair **at right angles**.
2. The orthogonal complement $`W^\perp`$ = all vectors orthogonal to **every** vector in $`W`$; prove it is a subspace with the three checks (non-empty, closed under VA, closed under SM).
3. $`\dim W^\perp = n - d`$ (boxed).
4. $`N_A\perp R_{A^\top}`$, so $`R_{A^\top} = N_A^\perp`$ and $`N_A = R_{A^\top}^\perp`$; similarly $`N_{A^\top}`$ and $`R_A`$ are orthogonal complements.
5. $`A\vec x = \vec b`$ has no solution when $`\vec b\notin`$ col sp($`A`$); then **project** $`\vec b`$ onto the column space to get $`\hat b`$ with $`\lVert\vec b - \hat b\rVert^2`$ least.
6. The derivation: $`(\vec b - A\vec x^*)\cdot A\vec y = 0`$ for all $`\vec y`$ ⇒ "the only vector orthogonal to all vectors in $`\mathbb{R}^n`$ is $`\vec 0`$" ⇒ $`A^\top A\vec x^* = A^\top\vec b`$ ⇒ $`\vec x^* = (A^\top A)^{-1}A^\top\vec b`$, the **least-squares solution** (boxed).
7. $`A^\top A`$ must be invertible: **first check the rank** before using the formula; $`(A^\top A)^{-1}A^\top`$ is the **pseudo-inverse**.
8. Line fitting is linear regression; $`(c, m)`$ are the **model parameters**. Always compute the error vector and its squared length, and compare with other lines.
9. When $`A^\top A`$ is singular, solve $`A^\top A\vec x^* = A^\top\vec b`$ directly: there are infinitely many best fits, all with the same error.

---

## 20. ✏️ Clarifications to the Board

Each item was re-checked against the page images and, where numerical, with Python.

| Page | Written | Correct reading |
|:-:|:--|:--|
| 106 | "We need to prove for **some** real value $`\alpha`$, $`(\alpha\vec u)\cdot\vec w = 0`$" | Closure must hold for **every** real $`\alpha`$. The working shown ($`\alpha(\vec u\cdot\vec w) = \alpha\cdot 0 = 0`$) does prove it for every $`\alpha`$ |
| 108 | $`N_A\perp R_{A^\top}\Rightarrow R_{A^\top} = N_A^\perp`$ | Perpendicularity alone gives only $`R_{A^\top}\subseteq N_A^\perp`$. Equality also needs the dimension count $`r + (n - r) = n`$ (p.107); see §8, Theorem 2 |
| 110 | "No Soln exits" | "No solution **exists**" (spelling) |
| 114, 117 | "Least Squared Soln", "least squared soln" | The standard name is **least-squares solution** (it minimises a sum of squares) |
| 115 | "Rank of $`A = n`$ … $`A`$ must be a full rank matrix" | The board's own gloss, "No. of l.i cols of $`A = n`$", is the precise condition: **full column rank**, $`\operatorname{rank}A = n \le m`$. "Full rank" alone is ambiguous: a wide matrix ($`m < n`$) can be "full rank" ($`r = m`$) and still have $`A^\top A`$ singular. It works because $`\operatorname{rank}(A^\top A) = \operatorname{rank}(A)`$ (§13) |
| 123 | $`\vec e = (1,0,0) - (\tfrac13,\tfrac13,\tfrac13) = (\tfrac23, \tfrac13, \tfrac13)`$ | $`(\tfrac23, -\tfrac13, -\tfrac13)`$: the minus signs are missing on the last two entries. $`\lVert\vec e\rVert^2 = \tfrac23`$ is still right (squares hide the sign), and p.124 writes the vector correctly |

Everything else on pp.104–124 checks out exactly, including $`A^\top A = \begin{bmatrix}3&4\\4&6\end{bmatrix}`$, its adjugate inverse, $`(c, m) = (0, \tfrac32)`$, $`\lVert\vec e\rVert^2 = \tfrac12`$, the comparison values $`14,\ 29,\ \tfrac{19}{4}`$, and Ex 2's $`3c + 3m = 1`$ with $`\lVert\vec e\rVert^2 = \tfrac23`$.

---

## 21. ⚠️ Common Confusions

| Confusion | Clarification |
|---|---|
| "$`W^\perp`$ is everything that is not in $`W`$" | No. The set-theory complement ("not in $`W`$") is not even a subspace (it misses $`\vec 0`$). $`W^\perp`$ is the set of vectors **perpendicular** to all of $`W`$. In $`\mathbb{R}^3`$, the complement of a plane is everything off the plane; $`W^\perp`$ is one line |
| A vector perpendicular to one vector of $`W`$ is in $`W^\perp`$ | It must be perpendicular to **every** vector of $`W`$ (enough: every spanning vector) |
| $`W`$ and $`W^\perp`$ can share a non-zero vector | Never: $`\vec u\cdot\vec u = 0`$ forces $`\vec u = \vec 0`$ |
| The null space lives next to the column space | No: $`N(A)\subseteq\mathbb{R}^n`$ (inputs), $`C(A)\subseteq\mathbb{R}^m`$ (outputs). The null space is perpendicular to the **row** space |
| Least squares makes the errors zero | It makes the error vector **perpendicular** to the column space. Errors are zero only if $`\vec b`$ was reachable |
| Least squares minimises the sum of errors | It minimises the sum of **squared** errors. (The plain sum of errors is zero for any least-squares line with an intercept, but many bad lines also have zero sum) |
| $`\vec x^* = A^{-1}\vec b`$ | $`A`$ is not square, so $`A^{-1}`$ does not exist. Use $`(A^\top A)^{-1}A^\top\vec b`$ |
| If $`A^\top A`$ is singular, there is no best fit | There are **infinitely many**, all equally good (§16) |
| "Full rank" is enough for $`(A^\top A)^{-1}`$ | **Full column rank** is needed (§20) |
| The fitted line must pass through some data point | Not required. In §14 it passes through (2, 3) by coincidence and between the two points at $`x = 1`$ |

---

## 22. 📝 Practice Problems

Difficulty: 🟢 basic · 🟡 exam-standard · 🔴 challenging / beyond the board. Every answer was checked with Python (SymPy, exact fractions).

<details>
<summary><b>P1.</b> 🟢 In ℝ², find W⊥ for W = span{(1, 2)}.</summary>

$`\vec u = (u_1,u_2)\perp(1,2)`$ means $`u_1 + 2u_2 = 0`$, so $`u_1 = -2u_2`$. With $`u_2 = 1`$: $`W^\perp = \text{span}\{(-2, 1)\}`$. Dimensions $`1 + 1 = 2`$ ✓.

</details>

<details>
<summary><b>P2.</b> 🟢 In ℝ³, find W⊥ for W = span{(1, 1, 1)}. What shape is it?</summary>

$`u_1 + u_2 + u_3 = 0`$: free $`u_2, u_3`$, $`u_1 = -u_2 - u_3`$. Basis $`(-1,1,0),\ (-1,0,1)`$. A **plane** through the origin (dimension $`3 - 1 = 2`$). Useful fact: these are exactly the vectors whose entries sum to 0, i.e. "centred" data.

</details>

<details>
<summary><b>P3.</b> 🟢 Show that every vector on the x₂-axis is orthogonal to every vector in the x₁x₃-plane of ℝ³ (board, p.107).</summary>

$`(0,t,0)\cdot(a,0,c) = 0\cdot a + t\cdot 0 + 0\cdot c = 0`$ for all $`t, a, c`$. Dimensions $`1 + 2 = 3`$, so they are orthogonal complements.

</details>

<details>
<summary><b>P4.</b> 🟢 What is W⊥ when W = {0} in ℝⁿ? When W = ℝⁿ?</summary>

Every vector is orthogonal to $`\vec 0`$, so $`\{\vec 0\}^\perp = \mathbb{R}^n`$ (dimension $`n - 0`$). Only $`\vec 0`$ is orthogonal to everything, so $`(\mathbb{R}^n)^\perp = \{\vec 0\}`$ (dimension $`n - n = 0`$), as on the board for $`\mathbb{R}^2`$.

</details>

<details>
<summary><b>P5.</b> 🟡 In ℝ⁴, W = span{(1,0,1,0), (0,1,0,1)}. Find dim W⊥ and a basis.</summary>

$`\dim W^\perp = 4 - 2 = 2`$. Conditions: $`u_1 + u_3 = 0`$, $`u_2 + u_4 = 0`$. Free $`u_3, u_4`$: basis $`(-1,0,1,0),\ (0,-1,0,1)`$. Check: each is orthogonal to both spanning vectors ✓.

</details>

<details>
<summary><b>P6.</b> 🟡 Find all vectors in ℝ³ orthogonal to both (1, 2, 3) and (0, 1, 1).</summary>

$`u_1 + 2u_2 + 3u_3 = 0`$ and $`u_2 + u_3 = 0`$. So $`u_2 = -u_3`$ and $`u_1 = -2u_2 - 3u_3 = 2u_3 - 3u_3 = -u_3`$. With $`u_3 = 1`$: $`\text{span}\{(-1,-1,1)\}`$. Check: $`-1 - 2 + 3 = 0`$ ✓, $`0 - 1 + 1 = 0`$ ✓.

</details>

<details>
<summary><b>P7.</b> 🟡 Is S = {u ∈ ℝ³ : u · (1, 1, 1) = 1} a subspace?</summary>

No: $`\vec 0\cdot(1,1,1) = 0 \ne 1`$, so $`\vec 0\notin S`$ (check 1 fails). It is a plane **not** through the origin (an affine set). Orthogonal complements use "$`= 0`$", which is why they always contain $`\vec 0`$.

</details>

<details>
<summary><b>P8.</b> 🟡 Find bases for the four fundamental subspaces of A = [[1, 2], [2, 4]] and verify the right angles.</summary>

Rank 1 (row 2 = 2 × row 1).
- $`C(A) = \text{span}\{(1,2)\}`$; $`C(A^\top) = \text{span}\{(1,2)\}`$.
- $`N(A)`$: $`x_1 + 2x_2 = 0`$ ⇒ $`\text{span}\{(-2,1)\}`$. $`N(A^\top)`$: $`A^\top = A`$ (symmetric), so also $`\text{span}\{(-2,1)\}`$.
- Checks: $`(1,2)\cdot(-2,1) = 0`$ on both sides ✓; dimensions $`1 + 1 = 2`$ on both sides ✓.

</details>

<details>
<summary><b>P9.</b> 🟢 A is 3×5 with rank 2. Give the dimension of each of the four subspaces and the space each lives in.</summary>

$`m = 3`$, $`n = 5`$, $`r = 2`$. Row space: 2 (in $`\mathbb{R}^5`$); null space: $`5 - 2 = 3`$ (in $`\mathbb{R}^5`$); column space: 2 (in $`\mathbb{R}^3`$); left null space: $`3 - 2 = 1`$ (in $`\mathbb{R}^3`$). Totals $`2 + 3 = 5`$ and $`2 + 1 = 3`$ ✓.

</details>

<details>
<summary><b>P10.</b> 🟡 Can a non-zero vector be in both the row space and the null space of A?</summary>

No. Row space ⊥ null space, so such a vector $`\vec v`$ would satisfy $`\vec v\cdot\vec v = 0`$, i.e. $`\vec v = \vec 0`$.

</details>

<details>
<summary><b>P11.</b> 🟢 For A = [[1,0],[0,1],[2,1]], is b = (1, 2, 4) in the column space? Is b = (1, 1, 2)?</summary>

Column-space test (§3): third entry $`= 2\times`$first $`+`$ second. For $`(1,2,4)`$: $`2 + 2 = 4`$ ✓, solution $`\vec x = (1, 2)`$ (check: $`A(1,2) = (1, 2, 4)`$). For $`(1,1,2)`$: $`2 + 1 = 3 \ne 2`$ ✗ (the board's p.110 example).

</details>

<details>
<summary><b>P12.</b> 🟡 Find the least-squares solution of A = [[1,0],[0,1],[1,1]], b = (1, 1, 0). Verify the error is perpendicular to the columns.</summary>

$`A^\top A = \begin{bmatrix}2&1\\1&2\end{bmatrix}`$, $`A^\top\vec b = (1, 1)`$, $`\det = 3`$.
$`\vec x^* = \frac13\begin{bmatrix}2&-1\\-1&2\end{bmatrix}\begin{bmatrix}1\\1\end{bmatrix} = (\tfrac13, \tfrac13)`$.
$`\hat b = (\tfrac13, \tfrac13, \tfrac23)`$, $`\vec e = (\tfrac23, \tfrac23, -\tfrac23)`$.
$`A^\top\vec e = (\tfrac23 - \tfrac23,\ \tfrac23 - \tfrac23) = (0, 0)`$ ✓. $`\lVert\vec e\rVert^2 = \tfrac{12}{9} = \tfrac43`$.

</details>

<details>
<summary><b>P13.</b> 🟢 Fit y = c + mx to (0, 1), (1, 3), (2, 4).</summary>

$`A = \begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix}`$, $`A^\top A = \begin{bmatrix}3&3\\3&5\end{bmatrix}`$ ($`\det = 6`$), $`A^\top\vec y = (8, 11)`$.
$`\begin{bmatrix}c\\m\end{bmatrix} = \frac16\begin{bmatrix}5&-3\\-3&3\end{bmatrix}\begin{bmatrix}8\\11\end{bmatrix} = \frac16\begin{bmatrix}7\\9\end{bmatrix} = \begin{bmatrix}7/6\\3/2\end{bmatrix}`$.
$`\hat y = (\tfrac76, \tfrac83, \tfrac{25}{6})`$, $`\vec e = (-\tfrac16, \tfrac13, -\tfrac16)`$ (sums to 0 ✓), $`\lVert\vec e\rVert^2 = \tfrac{1}{36} + \tfrac{4}{36} + \tfrac{1}{36} = \tfrac16`$.

</details>

<details>
<summary><b>P14.</b> 🟢 Fit a horizontal line y = c (no slope) to the board's data (1,1), (1,2), (2,3). Compare its error with the board's line.</summary>

$`A = (1,1,1)^\top`$, $`A^\top A = 3`$, $`A^\top\vec y = 6`$, so $`c = 2`$: the **mean** of $`y`$. Errors $`(-1, 0, 1)`$, $`\lVert\vec e\rVert^2 = 2 > \tfrac12`$. Fewer parameters, worse fit.

</details>

<details>
<summary><b>P15.</b> 🟡 Fit a line through the origin, y = mx, to the board's data. Why is the answer the same as the board's?</summary>

$`A = (1,1,2)^\top`$, $`A^\top A = 1 + 1 + 4 = 6`$, $`A^\top\vec y = 1 + 2 + 6 = 9`$, so $`m = \tfrac96 = \tfrac32`$, error $`\tfrac12`$. Same answer because the board's best line already had $`c = 0`$: forcing $`c = 0`$ removes nothing the optimum needed.

</details>

<details>
<summary><b>P16.</b> 🟡 Explain why the errors of the board's fit, (−1/2, 1/2, 0), add up to zero.</summary>

The normal equations say $`A^\top\vec e = \vec 0`$. The first row of $`A^\top`$ is the column of ones, so the first equation reads $`1\cdot e_1 + 1\cdot e_2 + 1\cdot e_3 = 0`$. Any model with an intercept column has errors summing to zero.

</details>

<details>
<summary><b>P17.</b> 🟡 Compute the projection matrix P = A(AᵀA)⁻¹Aᵀ for the board's line fit and describe what it does to a vector of y-values.</summary>

```math
P = \begin{bmatrix}1/2&1/2&0\\1/2&1/2&0\\0&0&1\end{bmatrix}.
```

$`P\vec y = (\tfrac{y_1 + y_2}{2}, \tfrac{y_1 + y_2}{2}, y_3)`$: it **averages the two $`y`$ values at $`x = 1`$ and keeps the one at $`x = 2`$**, exactly the fitted values of §14. Check $`P^2 = P`$ and $`P^\top = P`$ ✓ (an orthogonal projection, [Note 08 §6](08-Dot-Product-Projections-Least-Squares.md#6-the-projection-matrix-p--vvᵀ--vᵀv-)).

</details>

<details>
<summary><b>P18.</b> 🟡 Fit y = c + mx to (2, 1), (2, 3). Find all least-squares solutions, the fitted values, and the pseudo-inverse solution.</summary>

$`A = \begin{bmatrix}1&2\\1&2\end{bmatrix}`$ (rank 1), $`A^\top A = \begin{bmatrix}2&4\\4&8\end{bmatrix}`$ (singular), $`A^\top\vec y = (4, 8)`$.
Normal equations: $`2c + 4m = 4`$ (twice), so $`c = 2 - 2m`$: infinitely many.
Fitted values: $`c + 2m = 2`$ at both points, $`\hat y = (2, 2)`$, $`\lVert\vec e\rVert^2 = 1 + 1 = 2`$ for every solution.
Shortest: minimise $`c^2 + m^2`$ on the line $`c + 2m = 2`$: the closest point to the origin is $`\frac{2}{1^2 + 2^2}(1, 2) = (\tfrac25, \tfrac45)`$, which is what `np.linalg.pinv` returns.

</details>

<details>
<summary><b>P19.</b> 🔴 Prove that N(AᵀA) = N(A), and conclude that AᵀA is invertible exactly when A has independent columns.</summary>

If $`A\vec x = \vec 0`$ then $`A^\top A\vec x = \vec 0`$. Conversely, if $`A^\top A\vec x = \vec 0`$ then $`0 = \vec x^\top A^\top A\vec x = \lVert A\vec x\rVert^2`$, so $`A\vec x = \vec 0`$. Equal null spaces and the same number of columns ($`n`$) give equal ranks by rank–nullity. $`A^\top A`$ ($`n\times n`$) is invertible ⇔ its rank is $`n`$ ⇔ rank $`A = n`$ ⇔ the columns of $`A`$ are independent. ∎

</details>

<details>
<summary><b>P20.</b> 🔴 Prove that the normal equations AᵀAx = Aᵀb always have at least one solution.</summary>

$`C(A^\top A)\subseteq C(A^\top)`$, since $`A^\top A\vec x = A^\top(A\vec x)`$. By P19 both have dimension $`\operatorname{rank}A`$, so they are equal. $`A^\top\vec b\in C(A^\top) = C(A^\top A)`$, i.e. $`A^\top\vec b = A^\top A\vec x`$ for some $`\vec x`$. ∎ (This is why Ex 2 had solutions even though $`A^\top A`$ was singular.)

</details>

<details>
<summary><b>P21.</b> 🔴 Show that ‖b − Ax‖² = ‖b − Ax*‖² + ‖A(x − x*)‖² for every x, and use it to get the board's value 19/4 for (c, m) = (−0.5, 1).</summary>

Write $`\vec b - A\vec x = (\vec b - A\vec x^*) + A(\vec x^* - \vec x)`$. The first part is $`\vec e\in N(A^\top)`$; the second is in $`C(A)`$; they are perpendicular (§8), so Pythagoras gives the identity, and $`\lVert A(\vec x - \vec x^*)\rVert^2 = (\vec x - \vec x^*)^\top A^\top A(\vec x - \vec x^*)`$.
For $`(c, m) = (-0.5, 1)`$: $`\vec x - \vec x^* = (-0.5, -0.5)`$, $`A(\vec x - \vec x^*) = (-1, -1, -1.5)`$, squared length $`1 + 1 + 2.25 = 4.25`$. Total $`\tfrac12 + 4.25 = 4.75 = \tfrac{19}{4}`$ ✓.

</details>

<details>
<summary><b>P22.</b> 🟡 For W = span{(1,1,0), (0,1,1)} (§6), verify that (W⊥)⊥ = W.</summary>

$`W^\perp = \text{span}\{(1,-1,1)\}`$. Its complement is the plane $`u_1 - u_2 + u_3 = 0`$, of dimension $`3 - 1 = 2`$. Both $`(1,1,0)`$ and $`(0,1,1)`$ satisfy it ($`1 - 1 + 0 = 0`$, $`0 - 1 + 1 = 0`$), so $`W\subseteq(W^\perp)^\perp`$; equal dimensions (2) give equality ✓.

</details>

---

## 23. 🧾 Cheat Sheet

- **Orthogonal complement:** $`W^\perp = \{\vec u : \vec u\cdot\vec w = 0\ \forall\vec w\in W\}`$; a subspace; $`W\cap W^\perp = \{\vec 0\}`$; $`\dim W^\perp = n - \dim W`$; $`(W^\perp)^\perp = W`$.
- **To compute it:** put a spanning set of $`W`$ in the columns of $`B`$; $`W^\perp = N(B^\top)`$.
- **Four subspaces** ($`A`$ is $`m\times n`$, rank $`r`$): in $`\mathbb{R}^n`$, row space ($`r`$) ⊥ null space ($`n - r`$); in $`\mathbb{R}^m`$, column space ($`r`$) ⊥ left null space ($`m - r`$). Each pair are orthogonal complements.
- **Solvability:** $`A\vec x = \vec b`$ solvable ⇔ $`\vec b\in C(A)`$ ⇔ $`\vec b\perp N(A^\top)`$.
- **Least squares:** minimise $`\lVert\vec b - A\vec x\rVert^2`$ ⇔ error $`\vec b - A\vec x^*\perp C(A)`$ ⇔ **normal equations** $`A^\top A\vec x^* = A^\top\vec b`$.
- **Full column rank** ⇒ $`\vec x^* = (A^\top A)^{-1}A^\top\vec b`$; pseudo-inverse $`A^+ = (A^\top A)^{-1}A^\top`$; projection $`\hat b = A\vec x^*`$, $`P = A(A^\top A)^{-1}A^\top`$.
- **Rank-deficient** ⇒ infinitely many $`\vec x^*`$, one $`\hat b`$, one error; `pinv` gives the shortest $`\vec x^*`$.
- **Line fit** $`y = c + mx`$: $`A = [\mathbf 1\ \ \vec x]`$, $`A^\top A = \begin{bmatrix}n & \sum x\\ \sum x & \sum x^2\end{bmatrix}`$, $`A^\top\vec y = \begin{bmatrix}\sum y\\ \sum xy\end{bmatrix}`$. Errors sum to 0 and are uncorrelated with $`x`$.

```python
import numpy as np
from scipy.linalg import null_space
X = np.array([[1, 1], [1, 1], [1, 2.0]]); y = np.array([1, 2, 3.0])
beta, sse, rank, sv = np.linalg.lstsq(X, y, rcond=None)   # stable least squares
print(np.round(beta, 4) + 0.0, np.round(sse, 4), rank)    # [0.  1.5] [0.5] 2
print(np.round(null_space(X.T).ravel(), 4) + 0.0)          # left null space: e lives here
```

Output:

```text
[0.  1.5] [0.5] 2
[-0.7071  0.7071  0.    ]
```

(The left null space of the board's $`A`$ is the line through $`(-1, 1, 0)`$, normalised to length 1; the error $`(-\tfrac12, \tfrac12, 0)`$ lies on it.)

---

## 24. 📚 Go Deeper: Curated Links

| Topic | Why | Link |
|---|---|---|
| The four subspaces and their right angles | Strang's lectures follow the same path as these two classes (orthogonal subspaces → projections → least squares) | [MIT OCW 18.06 Linear Algebra (Spring 2010), lectures 14–16](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) |
| Projections onto subspaces | Derives $`A(A^\top A)^{-1}A^\top`$ and the normal equations | [MIT 18.06 L15: Projections onto Subspaces](https://www.youtube.com/watch?v=Y_Ac6KiQ1t0) |
| Least squares by projection | A three-point line fit worked the same way as §14 | [MIT 18.06 L16: Projection Matrices and Least Squares](https://www.youtube.com/watch?v=osh80YCg_GM) |
| Orthogonal complement | Definitions, properties, proofs | [Wikipedia: Orthogonal complement](https://en.wikipedia.org/wiki/Orthogonal_complement) |
| The four-subspace theorem | The full statement, with the diagram | [Wikipedia: Fundamental theorem of linear algebra](https://en.wikipedia.org/wiki/Fundamental_theorem_of_linear_algebra) |
| Pseudo-inverse | What `pinv` computes when $`A^\top A`$ is singular | [Wikipedia: Moore–Penrose inverse](https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse) |
| Least squares in practice | Ch. 12–13: least squares and data fitting, with many applications | [Boyd & Vandenberghe, *Introduction to Applied Linear Algebra* (VMLS, free)](https://web.stanford.edu/~boyd/vmls/) |
| ML-oriented text | Ch. 3 (orthogonal projections) and Ch. 9 (linear regression as projection) | [*Mathematics for Machine Learning* (free)](https://mml-book.github.io/) |
| Least squares in code | Why `lstsq` beats `inv(X.T @ X)` | [NumPy: `numpy.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) |
| Case study 17.3 | Debiasing word embeddings by projecting onto an orthogonal complement | [Bolukbasi et al. (2016), arXiv:1607.06520](https://arxiv.org/abs/1607.06520) |
| Instructor's NPTEL course | Co-taught by our instructor (Prof. Arulalan Rajan, with Prof. Ashok Rao and Prof. M. Krishna Kumar) | [NPTEL: Linear Algebra Through Geometry](https://nptel.ac.in/courses/106108482) |

Further reading (book): G. Strang, *Introduction to Linear Algebra*, ch. 4 (Orthogonality: orthogonal subspaces, projections, least squares).

---
⬅️ [10 · Diagonalization, Symmetric Matrices & Spectral Decomposition](10-Diagonalization-Symmetric-Matrices-Spectral-Decomposition.md) · [Index](README.md) · ➡️ [12 · Probability Foundations: Sample Spaces, Events & the Axioms](12-Probability-Foundations-Sample-Spaces-Axioms.md)
