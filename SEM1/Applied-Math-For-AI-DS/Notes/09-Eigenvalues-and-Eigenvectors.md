# 09 · Eigenvalues & Eigenvectors

> **Course:** Applied Mathematics for Data Science & AI · Dr. Arulalan Rajan
>
> **Lecture:** 14 October 2026
>
> **Sources:** handwritten notes pp. 82–89 of `Complete LA.pdf` (typed in [00-Handwritten-Notes-Transcribed.md](00-Handwritten-Notes-Transcribed.md#page-82)); no transcript for this class
>
> **Figures:** [`code/figures_09.py`](code/figures_09.py) (images `images/09_eig_*.png`). Every number in this note was checked with NumPy/SymPy.
>
> **Previous class:** projections and least squares ([Note 08](08-Dot-Product-Projections-Least-Squares.md)). **Next class:** diagonalization and symmetric matrices ([Note 10](10-Diagonalization-Symmetric-Matrices-Spectral-Decomposition.md)).
>
> **Level:** 🟢 Basic → 🟡 Intermediate → 🔴 Advanced. Sections 11 and 12 go beyond the board: a full 3×3 example and the standard facts that make eigenvalues useful.

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Warm-up: Projecting onto (3, 4, 5)](#2-warm-up-projecting-onto-3-4-5-)
3. [The Idea: Vectors That Keep Their Direction](#3-the-idea-vectors-that-keep-their-direction-)
4. [The Definition: Ax = λx](#4-the-definition-ax--λx-)
5. [Finding Eigenvalues: the Characteristic Equation](#5-finding-eigenvalues-the-characteristic-equation-)
6. [Finding Eigenvectors](#6-finding-eigenvectors-)
7. [Two Free Checks: Trace and Determinant](#7-two-free-checks-trace-and-determinant-)
8. [Three Behaviours: Symmetric, Shear, Rotation](#8-three-behaviours-symmetric-shear-rotation-)
9. [Rotations in 3-D Always Have an Axis](#9-rotations-in-3-d-always-have-an-axis-)
10. [The Sudoku Example](#10-the-sudoku-example-)
11. [A Full 3×3 Example](#11-a-full-33-example-)
12. [Facts Worth Knowing](#12-facts-worth-knowing-)
13. [Real-World Case Studies](#13--real-world-case-studies)
14. [Code Walkthrough](#14--code-walkthrough)
15. [Professor Emphasised](#15--professor-emphasised)
16. [Clarifications to the Board](#16-️-clarifications-to-the-board)
17. [Common Confusions](#17-️-common-confusions)
18. [Practice Problems](#18--practice-problems)
19. [Cheat Sheet](#19--cheat-sheet)
20. [Go Deeper](#20--go-deeper-curated-links)

---

## 1. Big Picture

A matrix $`A`$ is a machine: put a vector $`\vec x`$ in, get a new vector $`A\vec x`$ out ([Note 07](07-Linear-Transformations.md)). Usually the output points in a **different direction** from the input. This lecture asks one question:

> **Are there special inputs that come out pointing the same way, only stretched or shrunk?**

Those special inputs are **eigenvectors** ("eigen" is German for "own" or "characteristic": the matrix's *own* directions), and the stretch factor is the **eigenvalue**. Once you know them, a complicated matrix becomes simple: along each eigen-direction it just multiplies by a number.

```mermaid
flowchart LR
    A["Matrix A moves vectors<br/>(Note 07)"] --> B["Some vectors only get scaled<br/>A x = λ x"]
    B --> C["Need x ≠ 0, so A − λI is singular<br/>det(A − λI) = 0"]
    C --> D["Roots λ = eigenvalues"]
    D --> E["Null space of A − λI<br/>= eigenvectors"]
    E --> F["Checks: Σλ = trace, Πλ = det"]
    F --> G["Special cases:<br/>shear, rotation, 3-D axis, Sudoku"]
    G --> H["Next: diagonalization<br/>A = P D P⁻¹ (Note 10)"]
```

Why a data scientist cares:

| Idea from today | Where it shows up |
|---|---|
| Eigenvectors of a covariance matrix | **PCA**: the directions of greatest spread in the data |
| Eigenvector with eigenvalue 1 | **PageRank** and the long-run state of a **Markov chain** |
| Repeated multiplication $`A(A(A\vec x))`$ | power iteration, recurrent networks, population models: everything that applies the same matrix again and again |
| Size of the eigenvalues ($`\lvert\lambda\rvert > 1`$ or $`< 1`$) | whether a repeated process **explodes** or **dies out** (exploding/vanishing gradients) |
| Eigenvalue 0 | the matrix squashes a direction flat: it is singular ([Note 05](05-Null-Space-and-Nullity.md)) |

---

## 2. Warm-up: Projecting onto (3, 4, 5) 🟢

**Board, p.82 (Ex 1).** *Find the matrix $`P`$ that projects every vector onto the direction of $`\vec u = (3,4,5)`$.*

This uses the formula from [Note 08 §6](08-Dot-Product-Projections-Least-Squares.md#6-the-projection-matrix-p--vvᵀ--vᵀv-): $`P = \dfrac{uu^\top}{u^\top u}`$.

**Step 1, the denominator** (a number): $`u^\top u = 3^2 + 4^2 + 5^2 = 9 + 16 + 25 = 50`$.

**Step 2, the numerator** (a 3×3 matrix, every product $`u_iu_j`$):

```math
uu^\top = \begin{pmatrix}3\\4\\5\end{pmatrix}\begin{pmatrix}3&4&5\end{pmatrix} = \begin{pmatrix}9&12&15\\12&16&20\\15&20&25\end{pmatrix}
```

**Step 3, divide:**

```math
P = \frac{1}{50}\begin{pmatrix}9&12&15\\12&16&20\\15&20&25\end{pmatrix}
```

**Sanity checks.** $`P`$ is symmetric. $`P\,(3,4,5) = (3,4,5)`$: a vector already on the line stays put. $`P\,(4,-3,0) = (0,0,0)`$: a vector perpendicular to the line has no shadow.

Read those two checks again with today's eyes: $`(3,4,5)`$ comes out **unchanged** (scaled by 1), and $`(4,-3,0)`$ comes out **scaled by 0**. Both kept their direction (or collapsed to zero along it). They are eigenvectors of $`P`$, with eigenvalues 1 and 0. That is exactly the bridge [Note 08 §11](08-Dot-Product-Projections-Least-Squares.md#11-bridge-eigenvalues-of-a-projection-) ended on, and it is where this lecture begins.

---

## 3. The Idea: Vectors That Keep Their Direction 🟢

**Everyday analogy.** Spin a globe. Every point on the surface moves, except the points on the axis through the poles: they stay on the same line. The axis is the globe's "eigen-direction". Or stretch a rubber sheet sideways: arrows drawn along the stretch stay on their line and just get longer; diagonal arrows get bent.

**Board, p.83, top line:**

```math
M(M(M\vec x)) = \lambda(\lambda(\lambda\vec x))
```

The motivation: if applying $`M`$ to $`\vec x`$ just multiplies it by a number $`\lambda`$, then applying $`M`$ **three times** just multiplies by $`\lambda^3`$. Repeated matrix multiplication, which is normally hard, becomes repeated ordinary multiplication. That is the whole payoff.

**The calculus analogy (board, right side).** Differentiation is also a linear operation on functions:

```math
\frac{d}{dx}e^{ax} = a\,e^{ax}, \qquad\qquad \frac{d}{dx}x^2 = 2x
```

$`e^{ax}`$ comes out of the "$`d/dx`$ machine" as **the same function times a number** $`a`$: it is an *eigenfunction* with eigenvalue $`a`$. $`x^2`$ comes out as $`2x`$, a different shape: it is not.

**The board's experiment.** Take $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix}`$ and feed it five test vectors. The rule for $`A\vec x`$ is: first entry $`2x_1 + x_2`$, second entry $`x_1 + 2x_2`$.

| Input $`\vec x`$ | $`A\vec x`$ | Same direction? |
|---|---|---|
| $`(1, 0)`$ | $`(2, 1)`$ | ✗ tilted up |
| $`(0, 1)`$ | $`(1, 2)`$ | ✗ tilted right |
| $`(1, 2)`$ | $`(4, 5)`$ | ✗ ($`4/1 \ne 5/2`$) |
| $`(1, 1)`$ | $`(3, 3) = 3\,(1,1)`$ | ✓ stretched by **3** |
| $`(1, -1)`$ | $`(1, -1) = 1\,(1,-1)`$ | ✓ unchanged (stretched by **1**) |

![Board picture and unit circle](images/09_eig_board_picture.png)

*Left: the board's figure. Dashed = input, solid = output. Right: feed in every vector of length 1 (the circle); the outputs form an ellipse. Its long axis lies along $`(1,1)`$ (stretched ×3), its short axis along $`(1,-1)`$ (×1). The eigenvectors are the axes of the ellipse.*

---

## 4. The Definition: Ax = λx 🟢

**Board, p.84.** *For a linear transformation $`T`$, represented by $`A`$, mapping $`\mathbb R^n`$ to $`\mathbb R^n`$, there may be some vectors that do not change direction under $`A`$, but they get scaled. Such vectors are called **eigenvectors**, and the scalar is the **eigenvalue**.*

```math
A\vec x = \lambda\vec x, \qquad \vec x \ne \vec 0
```

| Symbol | Meaning |
|---|---|
| $`A`$ | a **square** $`n\times n`$ matrix (input and output live in the same space $`\mathbb R^n`$, so "same direction" makes sense) |
| $`\vec x`$ | an **eigenvector**: a non-zero vector that $`A`$ only scales |
| $`\lambda`$ | the **eigenvalue** (Greek "lambda"): the scale factor that goes with $`\vec x`$ |

Four details beginners miss:

1. **$`\vec x \ne \vec 0`$.** $`A\vec 0 = \lambda\vec 0`$ is true for every $`\lambda`$, so allowing $`\vec 0`$ would make every number an eigenvalue. The zero vector is never an eigenvector.
2. **Any non-zero multiple works too.** If $`A\vec x = 3\vec x`$ then $`A(5\vec x) = 5A\vec x = 3(5\vec x)`$. An eigenvector is really an eigen-**direction** (a line through the origin).
3. **$`\lambda`$ may be negative or zero.** $`\lambda = -2`$: the vector flips and doubles (still on the same line). $`\lambda = 0`$: the vector is squashed to $`\vec 0`$. Eigenvalue 0 is allowed; eigenvector $`\vec 0`$ is not.
4. **"Same direction" means "same line".** Flipped vectors ($`\lambda < 0`$) count.

**Rearranging (board, bottom of p.84).** Move everything to one side:

```math
A\vec x - \lambda\vec x = \vec 0
```

---

## 5. Finding Eigenvalues: the Characteristic Equation 🟢→🟡

**Board, p.85.** You cannot subtract a number from a matrix, so write $`\lambda\vec x`$ as $`\lambda I\vec x`$, where $`I`$ is the identity matrix (1s on the diagonal, 0s elsewhere, so $`I\vec x = \vec x`$):

```math
A\vec x - \lambda I\vec x = \vec 0 \;\Rightarrow\; (A - \lambda I)\,\vec x = \vec 0
```

This is a **homogeneous system** (right-hand side zero, as in [Note 05](05-Null-Space-and-Nullity.md)). It always has the boring solution $`\vec x = \vec 0`$. We want a **non-zero** solution, and that exists only when the matrix $`A - \lambda I`$ is **singular** (not invertible): if it were invertible, multiplying both sides by its inverse would force $`\vec x = \vec 0`$. A square matrix is singular exactly when its determinant is zero ([Note 01](01-Linear-Systems-Determinant-Inverse.md)). Hence:

```math
\boxed{\det(A - \lambda I) = 0} \qquad\text{the characteristic equation of } A
```

$`\det(A - \lambda I)`$, written out, is a polynomial in $`\lambda`$ of degree $`n`$: the **characteristic polynomial**. *Eigenvalues are the roots of the characteristic equation* (board, in green).

**Board's worked example.** $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix}`$.

**Step 1, subtract $`\lambda`$ from the diagonal only:**

```math
A - \lambda I = \begin{bmatrix}2&1\\1&2\end{bmatrix} - \begin{bmatrix}\lambda&0\\0&\lambda\end{bmatrix} = \begin{bmatrix}2-\lambda & 1\\ 1 & 2-\lambda\end{bmatrix}
```

**Step 2, determinant of a 2×2** ($`ad - bc`$):

```math
\det(A - \lambda I) = (2-\lambda)(2-\lambda) - (1)(1) = 4 - 4\lambda + \lambda^2 - 1 = \lambda^2 - 4\lambda + 3
```

**Step 3, solve** $`\lambda^2 - 4\lambda + 3 = 0`$: it factors as $`(\lambda - 3)(\lambda - 1) = 0`$, so

```math
\lambda_1 = 3, \qquad \lambda_2 = 1
```

These match the experiment in §3: $`(1,1)`$ was stretched by 3 and $`(1,-1)`$ by 1.

**A shortcut for any 2×2** 🟡. For $`A = \begin{bmatrix}a&b\\c&d\end{bmatrix}`$,

```math
\det(A - \lambda I) = (a-\lambda)(d-\lambda) - bc = \lambda^2 - (a+d)\lambda + (ad - bc) = \lambda^2 - \text{tr}(A)\,\lambda + \det A
```

where $`\text{tr}(A) = a + d`$ is the **trace** (sum of the diagonal). For the board's matrix: trace 4, determinant 3, so $`\lambda^2 - 4\lambda + 3`$ ✓.

---

## 6. Finding Eigenvectors 🟢

**Board, p.86.** For each eigenvalue, go back to $`(A - \lambda I)\vec x = \vec 0`$ and solve for $`\vec x`$.

**λ = 3:**

```math
(A - 3I)\vec x = \begin{pmatrix}2-3 & 1\\ 1 & 2-3\end{pmatrix}\begin{pmatrix}x_1\\x_2\end{pmatrix} = \begin{pmatrix}-1 & 1\\ 1 & -1\end{pmatrix}\begin{pmatrix}x_1\\x_2\end{pmatrix} = \begin{pmatrix}0\\0\end{pmatrix}
```

Row 1: $`-x_1 + x_2 = 0`$. Row 2: $`x_1 - x_2 = 0`$. They are the **same** equation (they must be: the matrix is singular, so its rows are dependent). So $`x_1 = x_2`$. Set $`x_1 = k`$:

```math
\vec x = \begin{pmatrix}k\\k\end{pmatrix} = k\begin{pmatrix}1\\1\end{pmatrix}, \quad k \ne 0
```

**λ = 1 (the board's homework):**

```math
(A - 1I)\vec x = \begin{pmatrix}1 & 1\\ 1 & 1\end{pmatrix}\begin{pmatrix}x_1\\x_2\end{pmatrix} = \begin{pmatrix}0\\0\end{pmatrix} \;\Rightarrow\; x_1 + x_2 = 0 \;\Rightarrow\; \vec x = k\begin{pmatrix}1\\-1\end{pmatrix},\ k\ne 0
```

**Check:** $`A(1,-1) = (2-1,\ 1-2) = (1,-1)`$ ✓.

**Summary (board, p.87, Ex 1):** $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix}`$ has $`\lambda_1 = 3`$ with eigenvector $`(1,1)`$, and $`\lambda_2 = 1`$ with eigenvector $`(1,-1)`$.

> **Name to know:** the set of all solutions of $`(A - \lambda I)\vec x = \vec 0`$ is the **null space** of $`A - \lambda I`$ ([Note 05](05-Null-Space-and-Nullity.md)). It is called the **eigenspace** of $`\lambda`$: all the eigenvectors for $`\lambda`$, plus $`\vec 0`$.

**The recipe, in one box:**

1. Write $`A - \lambda I`$ (subtract $`\lambda`$ down the diagonal).
2. Set $`\det(A - \lambda I) = 0`$ and solve for $`\lambda`$.
3. For each $`\lambda`$, solve $`(A - \lambda I)\vec x = \vec 0`$ by elimination ([Note 02](02-Gaussian-Elimination-Row-Operations-Rank.md)); the free variables give the eigenvectors.
4. Check: $`A\vec x = \lambda\vec x`$.

---

## 7. Two Free Checks: Trace and Determinant 🟡

**Board, p.86 ("Observe"):**

* **Product of the eigenvalues = det(A).** Here $`3 \times 1 = 3 = 2\cdot2 - 1\cdot1`$ ✓
* **Sum of the eigenvalues = sum of the diagonal = trace(A).** Here $`3 + 1 = 4 = 2 + 2`$ ✓

**Why (2×2).** If the roots are $`\lambda_1, \lambda_2`$, the polynomial is $`(\lambda - \lambda_1)(\lambda - \lambda_2) = \lambda^2 - (\lambda_1 + \lambda_2)\lambda + \lambda_1\lambda_2`$. Compare with §5's $`\lambda^2 - \text{tr}(A)\lambda + \det A`$: matching coefficients gives $`\lambda_1 + \lambda_2 = \text{tr}(A)`$ and $`\lambda_1\lambda_2 = \det A`$. The same holds for $`n\times n`$ matrices (counting repeated and complex eigenvalues).

**How to use them.** They catch arithmetic errors instantly, and they let you find a missing eigenvalue: if a 2×2 matrix has trace 5 and one eigenvalue is 2, the other is 3 (P7).

**A consequence:** $`\det A = 0`$ ⇔ some eigenvalue is 0 ⇔ $`A`$ is singular. A zero eigenvalue means some direction gets squashed to $`\vec 0`$: exactly a non-zero vector in the null space.

---

## 8. Three Behaviours: Symmetric, Shear, Rotation 🟡

**Board, p.87.** Three 2×2 matrices, three different stories.

![Symmetric, shear, rotation](images/09_eig_three_cases.png)

*Each arrow goes from a point $`\vec x`$ on the unit circle to $`A\vec x`$. Green = $`\vec x`$ and $`A\vec x`$ lie on the same line through the origin (an eigen-direction).*

### Ex 1: symmetric, two eigen-directions

$`A = \begin{bmatrix}2&1\\1&2\end{bmatrix}`$: $`\lambda = 3`$ with $`(1,1)`$, $`\lambda = 1`$ with $`(1,-1)`$. Two independent eigenvectors that are even perpendicular ($`(1,1)\cdot(1,-1) = 0`$). This is typical of **symmetric** matrices ($`A^\top = A`$): the topic of [Note 10](10-Diagonalization-Symmetric-Matrices-Spectral-Decomposition.md).

### Ex 2: the shear, one eigen-direction ("deficient")

$`A = \begin{bmatrix}1&1\\0&1\end{bmatrix}`$ pushes every point sideways by its height: $`(x_1, x_2) \mapsto (x_1 + x_2, x_2)`$ ([Note 07](07-Linear-Transformations.md)).

```math
\det(A - \lambda I) = (1-\lambda)(1-\lambda) - 1\cdot 0 = \lambda^2 - 2\lambda + 1 = (\lambda - 1)^2 = 0 \;\Rightarrow\; \lambda = 1, 1
```

The eigenvalue 1 is a **double root**. Eigenvectors: $`(A - I)\vec x = \begin{pmatrix}0&1\\0&0\end{pmatrix}\vec x = \vec 0 \Rightarrow x_2 = 0`$, so only $`k(1,0)`$. One double eigenvalue, but only **one** eigen-direction (the horizontal axis: points on it don't move; every other point slides sideways and changes direction).

The board calls this **deficient** ("because it has one eigenvector only"); the standard textbook word is **defective**. A 2×2 matrix needs two independent eigenvectors to be **diagonalized** (written as $`PDP^{-1}`$ with $`D`$ diagonal: [Note 10](10-Diagonalization-Symmetric-Matrices-Spectral-Decomposition.md)), so the shear cannot be.

### Ex 3: rotation by 90°, no real eigen-direction

$`A = \begin{bmatrix}0&-1\\1&0\end{bmatrix}`$ rotates every vector 90° anticlockwise: $`(1,0)\mapsto(0,1)`$, $`(0,1)\mapsto(-1,0)`$ (board, in green).

```math
\det(A - \lambda I) = (-\lambda)(-\lambda) - (-1)(1) = \lambda^2 + 1 = 0 \;\Rightarrow\; \lambda = \pm i
```

where $`i = \sqrt{-1}`$. No real number solves $`\lambda^2 = -1`$, so there is **no real eigenvector**: every vector is turned, none stays on its line. That's obvious geometrically: a 90° turn moves every line. *Rotation transformations in 2-D do not have real eigenvectors* (board).

🔴 In general a rotation by angle $`\theta`$ has eigenvalues $`\cos\theta \pm i\sin\theta`$ (P11). They are real only for $`\theta = 0°`$ (the identity, $`\lambda = 1`$) and $`\theta = 180°`$ ($`-I`$, $`\lambda = -1`$, every vector flips). Every other rotation has no real eigenvector.

| | Symmetric | Shear | 90° rotation |
|---|---|---|---|
| Characteristic polynomial | $`\lambda^2 - 4\lambda + 3`$ | $`(\lambda - 1)^2`$ | $`\lambda^2 + 1`$ |
| Eigenvalues | 3, 1 (real, distinct) | 1, 1 (repeated) | $`\pm i`$ (complex) |
| Independent real eigenvectors | 2 | 1 | 0 |
| Diagonalizable over the reals? | ✓ | ✗ | ✗ |

---

## 9. Rotations in 3-D Always Have an Axis 🟡

**Board, p.88.** *Can a rotation in 3-D have a real eigenvector?* Yes, always: the **axis of rotation**.

```math
R_{\theta,xy} = \begin{bmatrix}\cos\theta & -\sin\theta & 0\\ \sin\theta & \cos\theta & 0\\ 0 & 0 & 1\end{bmatrix}
```

turns the $`xy`$-plane by $`\theta`$ and leaves the $`z`$-coordinate alone, so $`R_{\theta,xy}(0,0,1) = (0,0,1)`$: eigenvector $`(0,0,1)`$ with eigenvalue 1. Likewise

```math
R_{\theta,yz} = \begin{bmatrix}1 & 0 & 0\\ 0 & \cos\theta & -\sin\theta\\ 0 & \sin\theta & \cos\theta\end{bmatrix}\ \Rightarrow\ (1,0,0),
\qquad
R_{\theta,xz} = \begin{bmatrix}\cos\theta & 0 & -\sin\theta\\ 0 & 1 & 0\\ \sin\theta & 0 & \cos\theta\end{bmatrix}\ \Rightarrow\ (0,1,0)
```

The board's $`R_{\theta,xz}`$ turns $`x`$ towards $`z`$ ($`(1,0,0) \mapsto (\cos\theta, 0, \sin\theta)`$). Textbooks usually write the rotation about the $`y`$-axis with the opposite signs ($`+\sin\theta`$ top-right); that is the board's matrix with $`-\theta`$. Both are rotations, and both have axis $`(0,1,0)`$.

**The board's general argument (green).** For a 3×3 matrix the characteristic equation is a **cubic** (degree 3). A cubic with real coefficients always has at least one real root: its graph goes from $`-\infty`$ to $`+\infty`$ (or the reverse) and must cross zero somewhere. A real root $`\lambda`$ makes $`A - \lambda I`$ a real singular matrix, so it has a real non-zero null-space vector: **at least one real eigenvector**. The same argument works for every odd $`n`$.

For $`R_{\theta,xy}`$ the three eigenvalues are $`1`$ and the 2-D pair $`\cos\theta \pm i\sin\theta`$. Example $`\theta = 30°`$: $`1`$ and $`0.866 \pm 0.5i`$ (P15). The real one is the axis; the complex pair is the spinning plane.

**Everyday version:** the globe from §3. Earth's axis is the eigenvector of its daily rotation.

---

## 10. The Sudoku Example 🟡

**Board, p.89.** Write a solved 9×9 Sudoku as a matrix $`S`$. Every row contains the digits 1 to 9 once, so every row sums to $`1 + 2 + \dots + 9 = 45`$. Multiply by the all-ones vector $`\mathbf 1 = (1,1,\dots,1)`$:

```math
S\,\mathbf 1 = \begin{pmatrix}\text{row 1 sum}\\ \vdots\\ \text{row 9 sum}\end{pmatrix} = \begin{pmatrix}45\\ \vdots\\ 45\end{pmatrix} = 45\,\mathbf 1
```

So $`\mathbf 1`$ is an eigenvector of **every** solved Sudoku, with eigenvalue 45. The board's last line explains the trick: multiplying a row by $`\mathbf 1`$ just adds up the row, $`x_1 + x_2 + x_3 = x_1(1) + x_2(1) + x_3(1)`$.

**The general lesson:** any square matrix whose rows all have the **same sum** $`s`$ has eigenvector $`\mathbf 1`$ with eigenvalue $`s`$. (Sudoku only needs the row rule; the column and box rules aren't used.)

🔴 For a valid Sudoku such as the one whose rows are `123456789`, `456789123`, `789123456`, `234567891`, `567891234`, `891234567`, `345678912`, `678912345`, `912345678`, NumPy confirms $`S\mathbf 1 = 45\cdot\mathbf 1`$, and 45 is also the **largest** eigenvalue in absolute value (the others have size between 4.6 and 8.4). That's no accident: for a matrix with non-negative entries and equal row sums $`s`$, no eigenvalue can be larger than $`s`$ in absolute value (take the eigenvector's largest entry $`\lvert x_i\rvert`$: $`\lvert\lambda\rvert\,\lvert x_i\rvert = \lvert\sum_j a_{ij}x_j\rvert \le s\,\lvert x_i\rvert`$; this is part of Perron–Frobenius theory). The same fact drives PageRank (§13.1).

---

## 11. A Full 3×3 Example 🟡

*(Beyond the board, same recipe.)* Find the eigenvalues and eigenvectors of

```math
A = \begin{bmatrix}2&0&0\\1&2&1\\1&1&2\end{bmatrix}
```

**Step 1, characteristic polynomial.** Expand $`\det(A - \lambda I)`$ along the first row, which has two zeros:

```math
\det\begin{bmatrix}2-\lambda&0&0\\1&2-\lambda&1\\1&1&2-\lambda\end{bmatrix} = (2-\lambda)\big[(2-\lambda)^2 - 1\big] = (2-\lambda)(\lambda - 1)(\lambda - 3)
```

(the bracket is the board's 2×2 polynomial $`\lambda^2 - 4\lambda + 3`$ again).

**Step 2, eigenvalues:** $`\lambda = 1, 2, 3`$. **Checks:** sum $`= 6 = 2 + 2 + 2`$ = trace ✓; product $`= 6 = \det A`$ ✓.

**Step 3, eigenvectors.**

* $`\lambda = 1`$: $`A - I = \begin{bmatrix}1&0&0\\1&1&1\\1&1&1\end{bmatrix}`$. Row 1 gives $`x_1 = 0`$; row 2 then gives $`x_2 + x_3 = 0`$. Eigenvector $`(0,-1,1)`$. Check: $`A(0,-1,1) = (0,\ -2+1,\ -1+2) = (0,-1,1)`$ ✓
* $`\lambda = 2`$: $`A - 2I = \begin{bmatrix}0&0&0\\1&0&1\\1&1&0\end{bmatrix}`$. Rows give $`x_1 + x_3 = 0`$ and $`x_1 + x_2 = 0`$. With $`x_1 = -1`$: $`(-1,1,1)`$. Check: $`A(-1,1,1) = (-2, 2, 2)`$ ✓
* $`\lambda = 3`$: $`A - 3I = \begin{bmatrix}-1&0&0\\1&-1&1\\1&1&-1\end{bmatrix}`$. Row 1: $`x_1 = 0`$; then $`-x_2 + x_3 = 0`$. Eigenvector $`(0,1,1)`$. Check: $`A(0,1,1) = (0,3,3)`$ ✓

---

## 12. Facts Worth Knowing 🔴

These follow in one or two lines from $`A\vec x = \lambda\vec x`$ and are used constantly.

| Fact | Why | Board example ($`\lambda = 3, 1`$) |
|---|---|---|
| Triangular or diagonal matrix: eigenvalues = diagonal entries | $`\det(A - \lambda I)`$ is the product of the diagonal entries $`(a_{ii} - \lambda)`$ | shear: diagonal 1, 1 ✓ |
| $`A^k`$ has eigenvalues $`\lambda^k`$, same eigenvectors | $`A^2\vec x = A(\lambda\vec x) = \lambda^2\vec x`$ (the board's $`M(M(M\vec x))`$) | $`A^2`$: 9, 1 |
| $`A^{-1}`$ has eigenvalues $`1/\lambda`$ | multiply $`A\vec x = \lambda\vec x`$ by $`A^{-1}`$ and divide by $`\lambda`$ | $`A^{-1}`$: 1/3, 1 |
| $`A + cI`$ has eigenvalues $`\lambda + c`$ | $`(A + cI)\vec x = (\lambda + c)\vec x`$ | $`A + 2I`$: 5, 3 |
| Eigenvalue 0 ⇔ $`A`$ singular | $`A\vec x = 0\vec x = \vec 0`$ with $`\vec x \ne \vec 0`$ | — |
| Projection matrix: eigenvalues only 0 and 1 | $`P^2 = P \Rightarrow \lambda^2 = \lambda`$ | p.82's $`P`$: 1, 0, 0 |
| Eigenvectors for **different** eigenvalues are independent | proof in P21 | $`(1,1)`$, $`(1,-1)`$ |

**Repeated multiplication finds the biggest eigenvalue (power iteration).** The board's $`M(M(M\vec x))`$ also works as an algorithm. Start anywhere, say $`(1,0)`$, and keep multiplying by $`A`$:

```math
(1,0) \to (2,1) \to (5,4) \to (14,13) \to (41,40) \to (122,121) \to \cdots
```

The direction swings towards $`(1,1)`$ and each step grows the length by a factor approaching 3. The reason: $`(1,0) = \tfrac12(1,1) + \tfrac12(1,-1)`$, so $`A^k(1,0) = \tfrac12\,3^k(1,1) + \tfrac12\,1^k(1,-1)`$: the $`3^k`$ part swamps the $`1^k`$ part. Power iteration is the method used to compute PageRank on web-scale link graphs (§13.1).

![Power iteration](images/09_eig_power_iteration.png)

*Left: the directions of $`\vec x, A\vec x, A^2\vec x, \dots`$ (each scaled to length 1), starting from $`(1,0)`$; by $`A^3\vec x`$ they sit almost on the eigenvector $`(1,1)`$. Right: the length ratio $`\lVert A^k\vec x\rVert / \lVert A^{k-1}\vec x\rVert`$ climbs from $`\sqrt5 \approx 2.24`$ to the largest eigenvalue, 3.*

---

## 13. 🏭 Real-World Case Studies

### 13.1 PageRank and Markov chains: the eigenvector with eigenvalue 1

Weather model: if today is sunny, tomorrow is sunny with probability 0.9 and rainy with 0.1; if today is rainy, tomorrow is sunny 0.5, rainy 0.5. Put these in the columns of a matrix:

```math
M = \begin{bmatrix}0.9 & 0.5\\ 0.1 & 0.5\end{bmatrix}, \qquad \vec p_{\text{tomorrow}} = M\,\vec p_{\text{today}}
```

The long-run weather is the vector that $`M`$ leaves unchanged: $`M\vec p = 1\cdot\vec p`$, an eigenvector with $`\lambda = 1`$. Solve $`(M - I)\vec p = \vec 0`$: $`-0.1p_1 + 0.5p_2 = 0 \Rightarrow p_1 = 5p_2`$; scaled to sum to 1, $`\vec p = (5/6, 1/6) \approx (0.833, 0.167)`$. In the long run it's sunny 5 days in 6, whatever today's weather. The other eigenvalue is 0.4, so the memory of today's weather fades like $`0.4^k`$.

**PageRank** is the same idea with one state per web page: the importance scores are the $`\lambda = 1`$ eigenvector of the "random surfer" matrix, found by power iteration (§12).

### 13.2 PCA: the eigenvectors of a covariance matrix

Suppose two features each have variance 2 and covariance 1, so their covariance matrix is $`C = \begin{bmatrix}2&1\\1&2\end{bmatrix}`$: the board's matrix. Its eigenvectors are the directions in which the data cloud spreads, and the eigenvalues are the spreads (variances) along them: variance 3 along $`(1,1)`$ and 1 along $`(1,-1)`$. The first direction carries $`3/(3+1) = 75\%`$ of the total variance (total = trace = 4). Keeping only that direction compresses 2 features into 1 while keeping 75% of the variance: that is **Principal Component Analysis**. Covariance matrices are symmetric, which guarantees real eigenvalues and perpendicular eigenvectors ([Note 10](10-Diagonalization-Symmetric-Matrices-Spectral-Decomposition.md)).

### 13.3 Exploding and vanishing: repeated maps

A recurrent neural network, a population model, or an economy updated year by year all compute $`\vec x_{k+1} = A\vec x_k`$, so $`\vec x_k = A^k\vec x_0`$. Along an eigenvector, $`A^k`$ multiplies by $`\lambda^k`$. If the biggest $`\lvert\lambda\rvert > 1`$ the state **explodes** (the board's matrix grows like $`3^k`$); if all $`\lvert\lambda\rvert < 1`$ it **dies out**. This is the root of the exploding/vanishing gradient problem in training RNNs, and of the stability test for control systems.

### 13.4 Computer graphics and robotics

Every 3-D rotation of a camera, robot arm or game character has an axis: the eigenvector with eigenvalue 1 (§9). Rotations are often stored as "axis + angle"; converting a rotation matrix to that form means finding its eigenvector with eigenvalue 1.

---

## 14. 💻 Code Walkthrough

```python
import numpy as np

A = np.array([[2., 1.], [1., 2.]])
vals, vecs = np.linalg.eig(A)            # columns of vecs are unit eigenvectors
print(vals)
print(vecs)
print(np.allclose(A @ vecs, vecs * vals))  # A v = λ v for every column
print(np.prod(vals), np.linalg.det(A))     # product of eigenvalues = det
print(vals.sum(), np.trace(A))             # sum of eigenvalues = trace
print(np.poly(A))                          # characteristic polynomial coefficients

print(np.linalg.eig(np.array([[1., 1.], [0., 1.]]))[1])   # shear: both columns ≈ (1,0)
print(np.linalg.eigvals(np.array([[0., -1.], [1., 0.]]))) # rotation: ±i

x = np.array([1., 0.])                     # power iteration: M(M(Mx))
for _ in range(20):
    x = A @ x
    x = x / np.linalg.norm(x)
print(x, x @ A @ x)                        # → (0.7071, 0.7071), λ ≈ 3
```

Output:

```text
[3. 1.]
[[ 0.70710678 -0.70710678]
 [ 0.70710678  0.70710678]]
True
3.0 2.9999999999999996
4.0 4.0
[ 1. -4.  3.]
[[ 1.00000000e+00 -1.00000000e+00]
 [ 0.00000000e+00  2.22044605e-16]]
[0.+1.j 0.-1.j]
[0.70710678 0.70710678] 3.0
```

How to read it:

* `eig` returns eigenvectors **scaled to length 1**: $`(0.707, 0.707) = (1,1)/\sqrt2`$ and $`(-0.707, 0.707)`$, which is $`-(1,-1)/\sqrt2`$. Any non-zero multiple is equally correct (§4), so don't expect the signs or scaling from your hand calculation.
* `np.poly(A)` gives `[1, -4, 3]`, i.e. $`\lambda^2 - 4\lambda + 3`$.
* `2.9999999999999996` is $`3`$ up to floating-point rounding.
* For the shear, the two returned columns are $`(1, 0)`$ and $`(-1, 2.2\times10^{-16})`$: the same direction twice. NumPy can't find a second independent eigenvector because there isn't one.
* For symmetric matrices use `np.linalg.eigh` instead: faster, and guarantees real eigenvalues in ascending order.

---

## 15. 🎓 Professor Emphasised

1. $`P = \dfrac{uu^\top}{u^\top u}`$ projects onto the line of $`\vec u`$; for $`(3,4,5)`$ the denominator is 50.
2. Motivation: $`M(M(M\vec x)) = \lambda(\lambda(\lambda\vec x))`$: repeated application becomes repeated scaling. Compare $`\frac{d}{dx}e^{ax} = ae^{ax}`$.
3. **Definition:** eigenvectors are the non-zero vectors that $`A`$ does not turn, only scales; the scale factor is the eigenvalue. $`A\vec x = \lambda\vec x`$.
4. $`(A - \lambda I)\vec x = \vec 0`$, and we want a non-trivial solution ⇒ $`\det(A - \lambda I) = 0`$, the **characteristic equation**; $`\det(A - \lambda I)`$ is the **characteristic polynomial**.
5. **Eigenvalues are the roots of the characteristic equation.**
6. **Product of eigenvalues = det A; sum = trace A.**
7. Shear: $`\lambda = 1, 1`$ but one eigenvector: **deficient**.
8. **2-D rotations have no real eigenvectors** ($`\lambda = \pm i`$ for 90°).
9. **3-D rotations always have one**: the characteristic equation is a cubic, which has a real root.
10. Sudoku: the all-ones vector is an eigenvector with eigenvalue 45.

---

## 16. ✏️ Clarifications to the Board

| Page | Written | Correct reading |
|:-:|:--|:--|
| 84 | $`A\vec x = \lambda\vec x`$, then "$`= A\vec x - \lambda\vec x = \vec 0`$" | The leading "=" should be "⇒": it's the next step, not an equality with the previous line |
| 86 | Eigenvector $`= \{k(1,1)\}`$ | Needs $`k \ne 0`$. With $`k = 0`$ included, the set is the **eigenspace** (eigenvectors plus $`\vec 0`$) |
| 87 | Shear: "$`\lambda_1 = 1\ (1,0)`$, $`\lambda_2 = 1\ (1,0)`$" | One eigenvalue counted twice (a double root), with a single eigen-direction. "Deficient" is called **defective** in textbooks |
| 87 | "Rotation transforms in 2D do not have real eigenvectors" | True for every angle except 0° (identity, $`\lambda = 1`$) and 180° ($`-I`$, $`\lambda = -1`$, every vector is an eigenvector) |

Everything else on pp. 82–89 checks out: $`P = \frac{1}{50}(\dots)`$, $`\lambda^2 - 4\lambda + 3`$, roots 3 and 1, eigenvector $`(1,1)`$, trace and determinant checks, the shear and rotation polynomials, the three 3-D rotation matrices and their axes, the cubic argument, and the Sudoku eigenvalue 45.

---

## 17. ⚠️ Common Confusions

| Confusion | Clarification |
|---|---|
| $`\vec 0`$ is an eigenvector | Never. It would make every $`\lambda`$ an eigenvalue |
| An eigenvalue can't be 0 | It can: it means $`A`$ is singular and squashes that direction to $`\vec 0`$ |
| Each eigenvalue has exactly one eigenvector | It has a whole line (or plane, …) of them: any non-zero multiple works |
| NumPy gave a different eigenvector, so mine is wrong | NumPy normalizes to length 1 and may flip the sign. Check $`A\vec x = \lambda\vec x`$ instead |
| $`\det(A - \lambda I)`$ means subtract $`\lambda`$ from every entry | Only from the **diagonal** ($`\lambda I`$ has zeros off the diagonal) |
| Every $`n\times n`$ matrix has $`n`$ independent eigenvectors | No: the shear has one (defective) |
| Every real matrix has real eigenvalues | No: the 90° rotation has $`\pm i`$. Symmetric matrices always have real ones ([Note 10](10-Diagonalization-Symmetric-Matrices-Spectral-Decomposition.md)) |
| Eigenvalues of $`A + B`$ are the sums of eigenvalues | Not in general. Only special cases like $`A + cI`$ work |
| Row operations keep the eigenvalues | No! Elimination keeps the solution set of $`A\vec x = \vec b`$, not the eigenvalues. $`\begin{bmatrix}2&1\\1&2\end{bmatrix}`$ (λ = 3, 1) row-reduces to $`I`$ (λ = 1, 1) |
| Eigenvectors exist for non-square matrices | Only square: $`A\vec x`$ and $`\vec x`$ must live in the same space to compare directions (for rectangular matrices, see the SVD) |
| Repeated eigenvalue ⇒ defective | Not necessarily: $`I`$ has $`\lambda = 1, 1`$ and every vector is an eigenvector |

---

## 18. 📝 Practice Problems

Difficulty: 🟢 basic · 🟡 exam-standard · 🔴 challenging / beyond syllabus. Every answer was checked with NumPy/SymPy.

<details>
<summary><b>P1.</b> 🟢 Is (1, 2) an eigenvector of A = [[2,1],[1,2]]? Is (2, 2)?</summary>

$`A(1,2) = (4,5)`$. Is it a multiple of $`(1,2)`$? $`4/1 = 4`$ but $`5/2 = 2.5`$: no, so **not** an eigenvector. $`A(2,2) = (6,6) = 3(2,2)`$: **yes**, eigenvalue 3 (it's a multiple of $`(1,1)`$).

</details>

<details>
<summary><b>P2.</b> 🟢 (Board homework) Find the eigenvector of A = [[2,1],[1,2]] for λ = 1.</summary>

$`A - I = \begin{bmatrix}1&1\\1&1\end{bmatrix}`$, so $`x_1 + x_2 = 0`$: $`\vec x = k(1,-1)`$, $`k \ne 0`$. Check $`A(1,-1) = (1,-1)`$ ✓.

</details>

<details>
<summary><b>P3.</b> 🟢 Find the eigenvalues and eigenvectors of [[4,1],[2,3]].</summary>

Trace 7, det $`12 - 2 = 10`$: $`\lambda^2 - 7\lambda + 10 = (\lambda - 5)(\lambda - 2)`$.

* $`\lambda = 5`$: $`\begin{bmatrix}-1&1\\2&-2\end{bmatrix}\vec x = \vec 0 \Rightarrow x_1 = x_2`$: $`(1,1)`$. Check $`(4+1, 2+3) = (5,5)`$ ✓
* $`\lambda = 2`$: $`\begin{bmatrix}2&1\\2&1\end{bmatrix}\vec x = \vec 0 \Rightarrow x_2 = -2x_1`$: $`(1,-2)`$. Check $`(4-2, 2-6) = (2,-4) = 2(1,-2)`$ ✓

Note the eigenvectors are **not** perpendicular ($`(1,1)\cdot(1,-2) = -1`$): the matrix isn't symmetric.

</details>

<details>
<summary><b>P4.</b> 🟢 Eigenvalues and eigenvectors of diag(3, −1, 7)?</summary>

A diagonal matrix just scales each axis: $`\lambda = 3, -1, 7`$ with eigenvectors $`e_1 = (1,0,0)`$, $`e_2 = (0,1,0)`$, $`e_3 = (0,0,1)`$.

</details>

<details>
<summary><b>P5.</b> 🟢 Eigenvalues of the triangular matrix [[2,5,1],[0,−1,4],[0,0,3]]? Find an eigenvector for each.</summary>

Triangular ⇒ eigenvalues are the diagonal: $`2, -1, 3`$.

* $`\lambda = 2`$: $`(1,0,0)`$.
* $`\lambda = -1`$: $`(-5, 3, 0)`$. Check: $`(2(-5) + 5\cdot3,\ -3,\ 0) = (5,-3,0) = -1\cdot(-5,3,0)`$ ✓
* $`\lambda = 3`$: $`(6,1,1)`$. Check: $`(12 + 5 + 1,\ -1 + 4,\ 3) = (18,3,3) = 3(6,1,1)`$ ✓

</details>

<details>
<summary><b>P6.</b> 🟢 Use trace and determinant to find the eigenvalues of [[5,2],[2,2]], then the eigenvectors.</summary>

Trace 7, det $`10 - 4 = 6`$. Two numbers with sum 7 and product 6: **6 and 1**.

* $`\lambda = 6`$: $`\begin{bmatrix}-1&2\\2&-4\end{bmatrix} \Rightarrow x_1 = 2x_2`$: $`(2,1)`$. Check $`(12, 6) = 6(2,1)`$ ✓
* $`\lambda = 1`$: $`\begin{bmatrix}4&2\\2&1\end{bmatrix} \Rightarrow x_2 = -2x_1`$: $`(1,-2)`$. Check $`(5-4, 2-4) = (1,-2)`$ ✓

</details>

<details>
<summary><b>P7.</b> 🟡 A 2×2 matrix has trace 5 and one eigenvalue 2. Find the other eigenvalue and the determinant.</summary>

Sum = trace ⇒ other $`= 5 - 2 = 3`$. Product = det ⇒ $`\det = 2\times3 = 6`$.

</details>

<details>
<summary><b>P8.</b> 🟡 Eigenvalues and eigenvectors of [[1,2],[2,1]]. What does the negative eigenvalue mean geometrically?</summary>

Trace 2, det $`1 - 4 = -3`$: $`\lambda^2 - 2\lambda - 3 = (\lambda - 3)(\lambda + 1)`$. $`\lambda = 3`$: $`(1,1)`$; $`\lambda = -1`$: $`(1,-1)`$. Vectors along $`(1,-1)`$ are **flipped** to point the opposite way (same line, length unchanged). A negative determinant (−3) signals that the map reverses orientation.

</details>

<details>
<summary><b>P9.</b> 🟡 Eigenvalues and eigenvectors of [[0,1],[−2,−3]].</summary>

Trace −3, det $`0 - (-2) = 2`$: $`\lambda^2 + 3\lambda + 2 = (\lambda + 1)(\lambda + 2)`$.

* $`\lambda = -1`$: $`\begin{bmatrix}1&1\\-2&-2\end{bmatrix} \Rightarrow (1,-1)`$. Check $`(-1,\ -2+3) = (-1,1)`$ ✓
* $`\lambda = -2`$: $`\begin{bmatrix}2&1\\-2&-1\end{bmatrix} \Rightarrow (1,-2)`$. Check $`(-2,\ -2+6) = (-2,4)`$ ✓

Both eigenvalues are negative, so $`A^k\vec x`$ flips sign at every step along each eigenvector. Along $`(1,-2)`$ the size also doubles each step; along $`(1,-1)`$ it stays the same.

</details>

<details>
<summary><b>P10.</b> 🟡 Show [[3,1],[0,3]] is defective. Contrast with [[3,0],[0,3]].</summary>

Triangular, so $`\lambda = 3, 3`$. $`A - 3I = \begin{bmatrix}0&1\\0&0\end{bmatrix} \Rightarrow x_2 = 0`$: only $`k(1,0)`$. One eigen-direction for a double eigenvalue: **defective** (like the board's shear).

$`3I`$ also has $`\lambda = 3, 3`$, but $`3I - 3I = 0`$, so **every** non-zero vector is an eigenvector. A repeated eigenvalue alone doesn't make a matrix defective.

</details>

<details>
<summary><b>P11.</b> 🟡 Find the eigenvalues of the rotation [[cos θ, −sin θ],[sin θ, cos θ]]. When are they real?</summary>

Trace $`2\cos\theta`$, det $`\cos^2\theta + \sin^2\theta = 1`$: $`\lambda^2 - 2\cos\theta\,\lambda + 1 = 0`$, so

```math
\lambda = \cos\theta \pm \sqrt{\cos^2\theta - 1} = \cos\theta \pm i\sin\theta
```

Real only when $`\sin\theta = 0`$: $`\theta = 0°`$ ($`\lambda = 1, 1`$, identity) or $`180°`$ ($`\lambda = -1, -1`$, $`-I`$). For $`\theta = 90°`$: $`\pm i`$, the board's Ex 3.

</details>

<details>
<summary><b>P12.</b> 🟡 Find the eigenvalues of the projection P from p.82 and an eigenvector for each, without computing det(P − λI).</summary>

Vectors on the line are unchanged: $`P(3,4,5) = (3,4,5)`$, $`\lambda = 1`$. Vectors perpendicular to $`(3,4,5)`$ go to $`\vec 0`$: $`\lambda = 0`$, and there's a whole plane of them, e.g. $`(4,-3,0)`$ and $`(5,0,-3)`$. Eigenvalues $`1, 0, 0`$. Check: sum $`= 1`$ = trace $`= (9 + 16 + 25)/50 = 1`$ ✓; product $`0 = \det P`$ ✓.

</details>

<details>
<summary><b>P13.</b> 🟡 For A = [[2,1],[1,2]], give the eigenvalues of A², A⁻¹ and A + 2I.</summary>

From §12: $`A^2`$: $`9, 1`$. $`A^{-1}`$: $`1/3, 1`$. $`A + 2I`$: $`5, 3`$. Same eigenvectors $`(1,1)`$, $`(1,-1)`$ in all three cases. (Direct check: $`A^2 = \begin{bmatrix}5&4\\4&5\end{bmatrix}`$, trace 10 = 9 + 1, det 9 = 9 × 1 ✓.)

</details>

<details>
<summary><b>P14.</b> 🟡 Eigenvalues and eigenvectors of [[2,0,0],[0,3,4],[0,4,9]].</summary>

The first row/column separates: $`\lambda = 2`$ with $`(1,0,0)`$. The lower block $`\begin{bmatrix}3&4\\4&9\end{bmatrix}`$ has trace 12, det $`27 - 16 = 11`$: $`\lambda^2 - 12\lambda + 11 = (\lambda - 1)(\lambda - 11)`$.

* $`\lambda = 1`$: $`2x_2 + 4x_3 = 0`$: $`(0,-2,1)`$. Check: $`(0,\ -6+4,\ -8+9) = (0,-2,1)`$ ✓
* $`\lambda = 11`$: $`-8x_2 + 4x_3 = 0`$: $`(0,1,2)`$. Check: $`(0,\ 3+8,\ 4+18) = (0,11,22)`$ ✓

Eigenvalues $`2, 1, 11`$: sum 14 = trace ✓, product 22 = det ✓.

</details>

<details>
<summary><b>P15.</b> 🟡 For R_{θ,xy} with θ = 30°, find all three eigenvalues and the real eigenvector.</summary>

The $`z`$-axis is untouched: $`\lambda = 1`$, eigenvector $`(0,0,1)`$. The $`xy`$-block is a 2-D rotation: $`\cos30° \pm i\sin30° = 0.866 \pm 0.5i`$. Check: trace $`= 2(0.866) + 1 = 2.732`$ = sum of eigenvalues ✓.

</details>

<details>
<summary><b>P16.</b> 🟡 The reflection across the line y = x is [[0,1],[1,0]]. Predict its eigenvectors from the geometry, then verify.</summary>

Vectors **on** the mirror line stay put: $`(1,1)`$, $`\lambda = 1`$. Vectors **perpendicular** to the mirror flip: $`(1,-1) \mapsto (-1,1)`$, $`\lambda = -1`$. Algebra: trace 0, det $`-1`$: $`\lambda^2 - 1 = 0`$, $`\lambda = \pm1`$ ✓.

</details>

<details>
<summary><b>P17.</b> 🟡 (Sudoku in miniature) Find one eigenvalue and eigenvector of the Latin square [[1,2,3],[3,1,2],[2,3,1]] without any determinant.</summary>

Each row sums to 6, so $`A(1,1,1) = (6,6,6)`$: $`\lambda = 6`$, eigenvector $`(1,1,1)`$.

🔴 The other two are the complex pair $`-\tfrac32 \pm \tfrac{\sqrt3}{2}i`$. Check: sum $`6 - 3 = 3`$ = trace ✓; product $`6\cdot\big(\tfrac94 + \tfrac34\big) = 6\cdot3 = 18 = \det A`$ ✓.

</details>

<details>
<summary><b>P18.</b> 🔴 Show that [[1,2],[2,4]] has eigenvalue 0. What is the eigenvector, and what does it have to do with the null space?</summary>

Trace 5, det $`4 - 4 = 0`$: $`\lambda(\lambda - 5) = 0`$, so $`\lambda = 0, 5`$. For $`\lambda = 0`$, $`A\vec x = \vec 0`$: $`x_1 + 2x_2 = 0`$, $`\vec x = (2,-1)`$. The eigenvectors for $`\lambda = 0`$ are exactly the non-zero vectors of the **null space**; the matrix is singular (rank 1: row 2 = 2 × row 1). For $`\lambda = 5`$: $`(1,2)`$.

</details>

<details>
<summary><b>P19.</b> 🔴 Compute A^k(1, 0) exactly for A = [[2,1],[1,2]], and check against the power-iteration sequence in §12.</summary>

Write $`(1,0) = \tfrac12(1,1) + \tfrac12(1,-1)`$ (eigenvector coordinates). Then

```math
A^k(1,0) = \tfrac12\,3^k(1,1) + \tfrac12\,1^k(1,-1) = \left(\frac{3^k + 1}{2},\ \frac{3^k - 1}{2}\right)
```

$`k = 1`$: $`(2,1)`$; $`k = 2`$: $`(5,4)`$; $`k = 3`$: $`(14,13)`$; $`k = 4`$: $`(41,40)`$ ✓. The ratio of the entries → 1 (direction → $`(1,1)`$), and each step multiplies the size by → 3.

</details>

<details>
<summary><b>P20.</b> 🔴 For the weather matrix M = [[0.9, 0.5],[0.1, 0.5]] (§13.1), find both eigenvalues and the steady state.</summary>

Trace 1.4, det $`0.45 - 0.05 = 0.4`$: $`\lambda^2 - 1.4\lambda + 0.4 = (\lambda - 1)(\lambda - 0.4)`$. $`\lambda = 1`$: $`p_1 = 5p_2`$, normalized $`(5/6, 1/6)`$. $`\lambda = 0.4`$: eigenvector $`(1,-1)`$ (its entries sum to 0: it's the "deviation from steady state" that decays like $`0.4^k`$). Every column of a probability-transition matrix sums to 1, which is why $`\lambda = 1`$ is always an eigenvalue (apply the Sudoku idea to $`M^\top`$, whose rows sum to 1; $`M`$ and $`M^\top`$ have the same eigenvalues because $`\det(M^\top - \lambda I) = \det\big((M - \lambda I)^\top\big) = \det(M - \lambda I)`$).

</details>

<details>
<summary><b>P21.</b> 🔴 Prove: if Av = λv and Aw = μw with λ ≠ μ, then v and w are linearly independent.</summary>

Suppose $`a\vec v + b\vec w = \vec 0`$. Apply $`A`$: $`a\lambda\vec v + b\mu\vec w = \vec 0`$. Multiply the first equation by $`\lambda`$ and subtract: $`b(\mu - \lambda)\vec w = \vec 0`$. Since $`\mu \ne \lambda`$ and $`\vec w \ne \vec 0`$, $`b = 0`$; then $`a\vec v = \vec 0`$ gives $`a = 0`$. So only the trivial combination is zero: independent. Consequence: an $`n\times n`$ matrix with $`n`$ **distinct** eigenvalues always has $`n`$ independent eigenvectors (never defective).

</details>

---

## 19. 🧾 Cheat Sheet

| Item | Formula / rule |
|---|---|
| Definition | $`A\vec x = \lambda\vec x`$, $`\vec x \ne \vec 0`$, $`A`$ square |
| Characteristic equation | $`\det(A - \lambda I) = 0`$ (subtract $`\lambda`$ on the diagonal only) |
| 2×2 shortcut | $`\lambda^2 - \text{tr}(A)\lambda + \det A = 0`$ |
| Eigenvectors for $`\lambda`$ | non-zero solutions of $`(A - \lambda I)\vec x = \vec 0`$ = null space (eigenspace) |
| Checks | $`\sum\lambda_i = \text{tr}(A)`$, $`\prod\lambda_i = \det A`$ |
| Triangular / diagonal | eigenvalues = diagonal entries |
| Powers, inverse, shift | $`\lambda^k`$, $`1/\lambda`$, $`\lambda + c`$; same eigenvectors |
| Singular | ⇔ eigenvalue 0 |
| Projection | eigenvalues only 0 and 1 |
| Shear $`\begin{bmatrix}1&1\\0&1\end{bmatrix}`$ | $`\lambda = 1, 1`$, one eigenvector: defective |
| 2-D rotation by $`\theta`$ | $`\cos\theta \pm i\sin\theta`$: no real eigenvector unless $`\theta = 0°, 180°`$ |
| 3-D rotation | always $`\lambda = 1`$ along the axis (odd degree ⇒ real root) |
| Equal row sums $`s`$ | eigenvector $`\mathbf 1`$, eigenvalue $`s`$ (Sudoku: 45) |

```python
import numpy as np
vals, vecs = np.linalg.eig(A)     # general square matrix; columns of vecs = eigenvectors
vals, vecs = np.linalg.eigh(S)    # symmetric matrix: real, ascending, orthonormal vectors
np.allclose(A @ vecs, vecs * vals)
np.poly(A)                        # characteristic polynomial coefficients
```

---

## 20. 📚 Go Deeper: Curated Links

* 3Blue1Brown, *Essence of Linear Algebra*, chapter 14, ["Eigenvectors and eigenvalues"](https://www.3blue1brown.com/lessons/eigenvalues): the "vectors that stay on their span" picture, animated.
* Setosa, ["Eigenvectors and Eigenvalues: Explained Visually"](https://setosa.io/ev/eigenvectors-and-eigenvalues/): drag a vector and watch where $`A\vec x`$ goes.
* Gilbert Strang, *Introduction to Linear Algebra*, ch. 6.1 "Introduction to Eigenvalues", and [MIT 18.06 (OCW)](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) [lecture 21, "Eigenvalues and eigenvectors"](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-21-eigenvalues-and-eigenvectors/).
* NumPy reference: [`numpy.linalg.eig`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html) and [`numpy.linalg.eigh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html).
* Boyd & Vandenberghe, [*Introduction to Applied Linear Algebra*](https://web.stanford.edu/~boyd/vmls/) (free online; course reference): linear dynamical systems $`x_{k+1} = Ax_k`$ and Markov chains.

---
⬅️ [08 · Dot Product, Projections & Least Squares](08-Dot-Product-Projections-Least-Squares.md) · [Index](README.md) · [10 · Diagonalization, Symmetric Matrices & Spectral Decomposition](10-Diagonalization-Symmetric-Matrices-Spectral-Decomposition.md) ➡️
