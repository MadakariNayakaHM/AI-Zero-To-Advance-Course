# Handwritten Lecture Notes: Typed Transcription (pp. 1–124)

> Faithful transcription of `Class-PPT/Complete LA.pdf` (16 Sep – 28 Oct 2026, 124 pages) into Markdown + LaTeX, so it can be searched and copied. Pages 1–81 were first transcribed from the earlier `Lecture notes till 10th October.pdf` (16 Sep – 10 Oct; its pages 1–55 are identical to `Lecture notes till 3rd October.pdf`); those pages are the same in `Complete LA.pdf`. Pages 82–124 (14 Oct – 28 Oct: eigenvalues & eigenvectors, diagonalization, real symmetric matrices, orthogonal complements, least squares) were added from `Complete LA.pdf`.
>
> Content is kept as written. `[CHECK: …]` marks a suspected slip in the original; each one is discussed in the topic notes: pp. 1–55 in notes 01–05; pp. 56–81 in notes 06 (5 Oct problem-solving session, column space & rank), 07 (linear transformations) and 08 (dot product, projections & least squares). pp. 82–124 in notes 09 (14 Oct, eigenvalues & eigenvectors, pp. 82–89), 10 (17 & 21 Oct, diagonalization, symmetric matrices, spectral decomposition, pp. 90–103) and 11 (24 & 28 Oct, orthogonal complements & normal equations, pp. 104–124); the `[CHECK: …]` items on these pages also give the corrected value in place.
>
> The study notes are in [README.md](README.md). This file is the raw source.


## Page 1

**Applied Mathematics for DS & AI**

**LECTURE - 1.**
**16.09.2026.**

- **Matrix:** Table of rows & cols. $`m`$ rows, $`n`$ cols.
  - Every row: One observation of $`n`$-variables
  - Every col: $`m`$ observations of a single variable

**Ex. 1.**

- Solve

```math
\begin{aligned}
2x + y &= 3 \\
x + 2y &= 3
\end{aligned}
\quad\Rightarrow\quad
\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}
\begin{bmatrix} x \\ y \end{bmatrix}
=
\begin{bmatrix} 3 \\ 3 \end{bmatrix}
```
(written under the matrices: $`A \quad x \quad = \quad b`$.)

$`x = 1,\ y = 1`$ solves the above.

## Page 2

**Ex 2**

- Solve:

```math
\begin{aligned}
2x + y &= 3 \\
4x + 2y &= 6
\end{aligned}
\;\Bigg]\rightarrow\; y = 3 - 2x
```
(Annotation with arrow: "Both eqns are the same".)

Soln is given by:

| $`x`$ | 1 | 0 | 1.5 | 2 | ... |
|---|---|---|---|---|---|
| $`y`$ | 1 | 3 | 0 | −1 | ... |

a representative structure:

```math
\begin{pmatrix} x \\ y \end{pmatrix} = \begin{pmatrix} x \\ 3 - 2x \end{pmatrix}
```

Q: Why did we get infinitely many soln? in this case?
→ Because the eqns are redundant.

- **Ex: 3** Solve

```math
\begin{aligned}
2x + y &= 3 \\
2x + y &= 4
\end{aligned}
```

Q: How did we land in this situation? $`\Downarrow`$ Measurement inconsistency

<u>No</u> <u>soln</u> $`\Rightarrow`$ No soln can never be a soln.

$`\Rightarrow`$ We look for least <u>squared</u> soln. $`\rightarrow`$ Variance being minimized.

$`\Rightarrow`$ Approximate <u>Soln</u>.

$`\Rightarrow`$ The soln that takes you to a destination closer to the actual one.

## Page 3

**Q: Given a system $`Ax = b`$, how do we find the soln?**

```math
\begin{aligned}
a_{11}x_1 + a_{12}x_2 &= b_1 \quad \rightarrow (1) \\
a_{21}x_1 + a_{22}x_2 &= b_2 \quad \rightarrow (2)
\end{aligned}
\quad\Rightarrow\quad
\begin{bmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} b_1 \\ b_2 \end{bmatrix}
```
(written under: $`A \quad x \quad = \quad b`$)

Eliminate $`x_2`$ from both eqns.

Multiply (1) by $`a_{22}`$ & (2) by $`a_{12}`$ & Subtract

```math
\begin{aligned}
\Rightarrow\ a_{11}a_{22}x_1 + a_{12}a_{22}x_2 &= a_{22}b_1 \\
\ominus\ \ a_{12}a_{21}x_1 \ \ominus\ a_{12}a_{22}x_2 &= \ominus\ a_{12}b_2
\end{aligned}
```
[The $`x_2`$ terms are struck through/cancelled with a line; signs of the second row circled as "−" for subtraction.]

```math
x_1(a_{11}a_{22} - a_{12}a_{21}) = b_1 a_{22} - b_2 a_{12}.
```

```math
\rightarrow\quad x_1 = \frac{b_1 a_{22} - b_2 a_{12}}{a_{11}a_{22} - a_{12}a_{21}} \qquad \text{provided } a_{11}a_{22} - a_{12}a_{21} \neq 0.
```

## Page 4

```math
x_2 = \frac{b_2 a_{11} - b_1 a_{21}}{a_{11}a_{22} - a_{12}a_{21}} \qquad \text{provided the denominator} \neq 0
```

**Determinant of $`A`$** $`= a_{11}a_{22} - a_{12}a_{21}`$

```math
\Rightarrow A = \begin{bmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{bmatrix}
```

[Diagram: input vector $`(x_1, x_2)^\top`$ → box labelled $`A`$ → output vector $`(b_1, b_2)^\top`$.]

## Page 5

```math
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix}
(b_1 a_{22} - b_2 a_{12}) / (a_{11}a_{22} - a_{21}a_{12}) \\
(a_{11} b_2 - a_{21} b_1) / (a_{11}a_{22} - a_{21}a_{12})
\end{bmatrix}
```
(The subscript in "$`b_2 a_{12}`$" in the first row is cramped and looks like "$`a_2`$"; tick marks above the denominator.)

```math
\Rightarrow \underbrace{\frac{1}{(a_{11}a_{22} - a_{21}a_{12})}}_{\det(A)}
\begin{bmatrix} b_1 a_{22} - b_2 a_{12} \\ -a_{21} b_1 + a_{11} b_2 \end{bmatrix}
```
[CHECK: The underbrace labels the whole fraction $`\frac{1}{a_{11}a_{22}-a_{21}a_{12}}`$ as $`\det(A)`$; strictly only the denominator $`a_{11}a_{22}-a_{21}a_{12}`$ is $`\det(A)`$ (the brace is drawn under the denominator, so this is probably what was meant).]

```math
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\underbrace{\frac{1}{\det(A)}
\begin{bmatrix} a_{22} & -a_{12} \\ -a_{21} & a_{11} \end{bmatrix}}_{A^{-1}}
\begin{bmatrix} b_1 \\ b_2 \end{bmatrix}
```

$`A^{-1}`$ — **Inverse of $`A`$.**

(Side note in red, bottom right: $`y = x^3`$, $`(-8) \rightarrow x\,?`$)

## Page 6

[Diagram: $`x = (x_1, x_2)^\top`$ → box $`A`$ → $`b = (b_1, b_2)^\top`$, which then feeds into box $`A^{-1}`$ → $`x = (x_1, x_2)^\top`$.]

```math
A^{-1} = \frac{\text{Adj}(A)}{\det(A)}
```

```math
\Rightarrow x = A^{-1} b.
```

Q:

1. Does $`A^{-1}`$ exist for all matrices?
2. What if $`\det(A) = 0`$?
3. Are there matrices for which $`\underline{\underline{A^{-1}}}`$ is easy to compute?

## Page 7

<u>Ex:</u>

```math
A = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
```

$`\qquad`$

```math
Ax = b \Rightarrow \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}[x_1, x_2]^\top = [x_1, x_2]^\top
```


```math
\Rightarrow A^{-1} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = A. \quad \Rightarrow \text{Easy to compute } A^{-1} \Rightarrow A^{-1} = A.
```

Q: Are there more $`2 \times 2`$ matrices for which we have $`A^{-1} = A`$?


## Page 8

**Lecture - 2**
**19.09.2026.**

```math
* \quad \underbrace{\begin{bmatrix} a & b \\ c & d \end{bmatrix}}_{A}
\begin{bmatrix} x \\ y \end{bmatrix}
=
\begin{bmatrix} y \\ x \end{bmatrix}
\qquad A[(x, y)] = (y, x)
```

```math
\begin{aligned}
ax + by &= y \\
cx + dy &= x.
\end{aligned}
```

```math
\underset{A}{\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}}
\underset{X}{\begin{bmatrix} x \\ y \end{bmatrix}}
=
\underset{Y}{\begin{bmatrix} y \\ x \end{bmatrix}}
```

```math
\begin{bmatrix} e & f \\ g & h \end{bmatrix}
\begin{bmatrix} y \\ x \end{bmatrix}
=
\begin{bmatrix} x \\ y \end{bmatrix}
```

```math
\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}
\begin{bmatrix} y \\ x \end{bmatrix}
=
\begin{bmatrix} x \\ y \end{bmatrix}
```

```math
= \underset{A}{\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}}
\underset{A}{\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}}
\begin{bmatrix} x \\ y \end{bmatrix}
=
\begin{bmatrix} x \\ y \end{bmatrix}
```

## Page 9



```math
\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}
```

is a **reflection matrix** whose inverse is itself.

```math
\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}\begin{bmatrix} x \\ x \end{bmatrix} = \begin{bmatrix} x \\ x \end{bmatrix}
\qquad\qquad
\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix} \text{ reflects about } y = x \text{ line.}
```

```math
\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}\begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}
```

[Diagram: x–y axes with the line $`y = x`$ through the origin, labelled "Mirror". A point $`(x_1, y_1)^\top`$ above the line has an arrow toward the line; its mirror image $`(y_1, x_1)^\top`$ is shown below the line.]

Every matrix that reflects about line passing thro' (continued on next page)

## Page 10

the origin, will be its own inverse.

- **What is the next best option for inverse?**

```math
A = \begin{bmatrix} d_1 & 0 \\ 0 & d_2 \end{bmatrix} \rightarrow \text{Diagonal Matrix with non-zero diagonal elements}
```

```math
\Rightarrow \begin{bmatrix} d_1 & 0 \\ 0 & d_2 \end{bmatrix}\begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} d_1 x \\ d_2 y \end{bmatrix}
```

Inverse of $`A`$:

```math
\begin{bmatrix} 1/d_1 & 0 \\ 0 & 1/d_2 \end{bmatrix}\begin{bmatrix} d_1 x \\ d_2 y \end{bmatrix} = \begin{bmatrix} x \\ y \end{bmatrix}
```

```math
\begin{bmatrix} a & 0 \\ 0 & b \end{bmatrix}\begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} c \\ d \end{bmatrix}
```

```math
\Rightarrow \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} c/a \\ d/b \end{bmatrix} \qquad a \neq 0,\ b \neq 0.
```

## Page 11

**Ex 2:**

```math
\begin{bmatrix} \underline{\underline{0}} & d_1 \\ d_2 & \underline{\underline{0}} \end{bmatrix}\begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} c \\ d \end{bmatrix} \qquad \text{PIVOT}
```

```math
\begin{aligned}
d_1 y &= c & \qquad y &= c/d_1 \\
d_2 x &= d & \qquad x &= d/d_2.
\end{aligned}
```

Det: $`-(d_1 d_2)`$

Adj:

```math
\begin{bmatrix} 0 & -d_1 \\ -d_2 & 0 \end{bmatrix}
```


- **3rd best option** $`A^{-1} = A^T`$. Given

  ```math
  A = \begin{bmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{bmatrix}
  ```


```math
A^T = \begin{bmatrix} a_{11} & a_{21} \\ a_{12} & a_{22} \end{bmatrix}
```

Can we have $`A`$ s.t. $`A^{-1} = A^T`$?

## Page 12

```math
\Rightarrow A^{-1}A = A^T A = I.
```

```math
\begin{bmatrix} a_{11} & a_{21} \\ a_{12} & a_{22} \end{bmatrix}
\begin{bmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{bmatrix}
=
\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
```

```math
\begin{bmatrix} a_{11}^2 + a_{21}^2 & a_{11}a_{12} + a_{21}a_{22} \\ a_{12}a_{11} + a_{22}a_{21} & a_{12}^2 + a_{22}^2 \end{bmatrix}
=
\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}.
```

**[Boxed]**

```math
\Rightarrow \boxed{\begin{aligned} a_{11}^2 + a_{21}^2 = a_{12}^2 + a_{22}^2 &= 1 \\ a_{11}a_{12} + a_{21}a_{22} &= 0 \end{aligned}}
```

## Page 13

$`Ax = b`$ and if inverse is defined & exists, then

```math
x = A^{-1}b.
```

However $`A^{-1}`$ is difficult to compute..

So do we have tech that gets us the value of $`x`$ without computing the inverse?

**Gaussian Elimination** & <u>Row</u> <u>Reduced</u> <u>Echelon</u> form.
$`\Downarrow`$ & Backward Substitⁿ.
Iterative

[CHECK: Gaussian elimination is labelled "Iterative"; it is normally classed as a direct (finite-step) method, not an iterative one. "Iterative" here may just mean it proceeds step by step.]

```math
\left.
\begin{aligned}
x_1 + x_2 + x_3 &= 3 \\
x_1 - x_2 + x_3 &= 1 \\
x_1 + x_2 - x_3 &= 1
\end{aligned}
\right\}
\quad \text{Solve for } x_1, x_2 \text{ \& } x_3.
```

## Page 14

```math
\begin{matrix} \text{Eq 1: } R_1 \\ \text{Eq 2: } R_2 \\ \text{Eq 3: } R_3 \end{matrix}
\begin{bmatrix} 1 & 1 & 1 \\ 1 & -1 & 1 \\ 1 & 1 & -1 \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix}
=
\begin{bmatrix} 3 \\ 1 \\ 1 \end{bmatrix}
```

Eliminate $`x_1`$ from eqn 2.

```math
\underbrace{\left[\begin{array}{ccc|c} 1 & 1 & 1 & 3 \\ 1 & -1 & 1 & 1 \\ 1 & 1 & -1 & 1 \end{array}\right]}_{[A \,|\, b]}
\Rightarrow \text{Augmented Matrix}
```

$`R_2 \leftarrow R_2 - R_1`$

```math
= \left[\begin{array}{ccc|c} 1 & 1 & 1 & 3 \\ 0 & -2 & 0 & -2 \\ 1 & 1 & -1 & 1 \end{array}\right]
```

---


## Page 15

$`R_3 \leftarrow R_3 - R_1`$

```math
\left[\begin{array}{ccc|c}
1 & 1 & 1 & 3 \\
0 & -2 & 0 & -2 \\
0 & 0 & -2 & -2
\end{array}\right]
\;\longrightarrow\; \text{Upper triangular Matrix}
```

[Diagram: a curved arrow points from the augmented matrix to the label "Upper triangular Matrix".]

```math
\Rightarrow\quad
\begin{aligned}
x_1 + x_2 + x_3 &= 3 \\
-2x_2 &= -2 \\
-2x_3 &= -2
\end{aligned}
\qquad\Rightarrow\qquad
\begin{aligned}
x_1 &= 1 \\
x_2 &= 1 \\
x_3 &= 1
\end{aligned}
```

**Upper $`\Delta`$lar:**

```math
\begin{bmatrix}
* & * & * & * \\
0 & * & * & * \\
&   & * & * \\
&   & 0 & *
\end{bmatrix}
```

[Diagram: the region below the diagonal is circled to show it is all zeros.]

**Lower $`\Delta`$:**

```math
\begin{bmatrix}
* & 0 &   &   \\
* & * &   &   \\
* & * & * &   \\
* & * & * & *
\end{bmatrix}
```

[Diagram: the region above the diagonal is circled to show it is all zeros.]

---

## Page 16

```math
\begin{bmatrix}
* & * & * & * & * \\
0 & * &   &   &   \\
0 & 0 & * &   &   \\
0 & 0 & 0 & * &   \\
0 & 0 & 0 & 0 & *
\end{bmatrix}_{5\times 5}
```

[Diagram: a green staircase line runs under the diagonal pivots of the $`5\times5`$ matrix. Arrows mark the first column and the second row. Next to it is an empty bracketed matrix with a single diagonal stroke.]

```math
A = \begin{bmatrix}
1 & 1 & 1 \\
1 & 1 & 1 \\
1 & -1 & 1 \\
1 & 1 & -1 \\
-1 & 1 & -1
\end{bmatrix}_{5\times 3}
```

$`R_2 \leftarrow R_2 - R_1`$

```math
\begin{bmatrix}
1 & 1 & 1 \\
0 & 0 & 0 \\
1 & -1 & 1 \\
1 & 1 & -1 \\
-1 & 1 & -1
\end{bmatrix}
```

[Diagram: an arrow marks row 2, which is all zeros. The 0 in position (2,2) is underlined and a curved arrow links it to the $`-1`$ below it. A bracket on the right connects row 2 with row 5.]

$`R_2 \leftrightarrow R_5`$: Swap $`R_2`$ with $`R_5`$

---

## Page 17

```math
\begin{bmatrix}
1 & 1 & 1 \\
-1 & 1 & -1 \\
1 & -1 & 1 \\
1 & 1 & -1 \\
0 & 0 & 0
\end{bmatrix}
\;\Rightarrow\;
R_2 \leftarrow R_2 + R_1:\;
\begin{bmatrix}
1 & 1 & 1 \\
0 & 2 & 0 \\
1 & -1 & 1 \\
1 & 1 & -1 \\
0 & 0 & 0
\end{bmatrix}
```

[Diagram: green arrows show each row of the left matrix carried over to the right matrix. The zero row at the bottom is circled and underlined.]

$`R_3 = R_3 - R_1`$

```math
\begin{bmatrix}
1 & 1 & 1 \\
0 & \boxed{2} & 0 \\
0 & -2 & 0 \\
1 & 1 & -1 \\
0 & 0 & 0
\end{bmatrix}
\;\longrightarrow\;
R_4 \leftarrow R_4 - R_1:\;
\begin{bmatrix}
1 & 1 & 1 \\
0 & 2 & 0 \\
0 & -2 & 0 \\
0 & 0 & -2 \\
0 & 0 & 0
\end{bmatrix}
```

(The pivot 2 is circled and the $`-2`$ below it is underlined.)

```math
R_3 \leftarrow R_3 + R_2 \;\Rightarrow\;
\begin{bmatrix}
1 & 1 & 1 \\
0 & 2 & 0 \\
0 & 0 & 0 \\
0 & 0 & -2 \\
0 & 0 & 0
\end{bmatrix}
```

(An arrow marks row 3, which is now all zeros.)

---

## Page 18

Swap $`R_3`$ & $`R_4`$:

```math
\begin{bmatrix}
1 & 1 & 1 \\
0 & 2 & 0 \\
0 & 0 & -2 \\
0 & 0 & 0 \\
0 & 0 & 0
\end{bmatrix}
\Bigg\}\; \text{REF.}
```

**Reduced Row Echelon form:**

(i) Every pivot element is a 1.

(ii) Every element below the pivot is 0.

(iii) Every element above the pivot is also 0.

(iv) The rows containing all elements 0 must be at the bottom.

---

## Page 19

**Reference Textbooks.**

1. Farin & Hansford $`\rightarrow`$ Practical Linear Algebra.
2. Gilbert Strang $`\rightarrow`$ Linear Algebra Ed. 5.
3. Intro to Applied Linear Algebra - Stephen Boyd.
4. Advanced Matrix Theory - NPTEL by Prof Vittal Rao
5. Linear Algebra thro Geometry - NPTEL - Ashok Rao & Arulalan Rajan

**Agenda: 22nd Sept:**

- EROW opeans [elementary row operations]
- Homogeneous Sys. of Eqns
- Vectors.

---

## Page 20

**23.09.2026 — Lecture 3.**

\* **Row operations:**

**1: $`R_i \leftrightarrow R_j`$. Row swap.**

Ex:

```math
\begin{aligned}
2x_1 + x_2 &= 3 \\
1x_1 + 2x_2 &= 3
\end{aligned}
\;\Rightarrow\;
\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} 3 \\ 3 \end{bmatrix}
```

Row swap: $`R_1 \leftrightarrow R_2`$.

```math
\left[\begin{array}{cc|c} 2 & 1 & 3 \\ 1 & 2 & 3 \end{array}\right]
=
\left[\begin{array}{cc|c} 1 & 2 & 3 \\ 2 & 1 & 3 \end{array}\right]
```

[CHECK: "=" is written between the original and the row-swapped augmented matrices. They are row-equivalent, not equal.]

```math
\Rightarrow
\begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} 3 \\ 3 \end{bmatrix}
\;\Rightarrow\;
\begin{aligned}
x_1 + 2x_2 &= 3 \\
2x_1 + x_2 &= 3
\end{aligned}
```

The matrix which does row swap is

```math
\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix} \;\Rightarrow\; \text{Reflection Matrix}
```

---

## Page 21

**2. Replacing a row with non-zero multiple of the same row.**

Suppose $`[x_1, x_2]^\top`$ is a matrix, we want to replace $`x_1`$ with $`k x_1`$

```math
\begin{bmatrix} a & b \\ c & d \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} k x_1 \\ x_2 \end{bmatrix}
\;\Rightarrow\;
\begin{aligned}
a x_1 + b x_2 &= k x_1 + 0 x_2 \\
c x_1 + d x_2 &= 0 x_1 + 1 x_2
\end{aligned}
```

```math
\Rightarrow
\begin{bmatrix} a & b \\ c & d \end{bmatrix}
=
\begin{bmatrix} k & 0 \\ 0 & 1 \end{bmatrix}
\qquad k \neq 0.
```

```math
\boxed{\begin{bmatrix} k & 0 \\ 0 & 1 \end{bmatrix}}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} k x_1 \\ x_2 \end{bmatrix}
\;;\qquad
\boxed{\begin{bmatrix} 1 & 0 \\ 0 & k \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} x_1 \\ k x_2 \end{bmatrix}}
\qquad k \neq 0.
```

(Both matrices are circled in green.)

---

## Page 22

Ex:

```math
\begin{aligned}
2x_1 + x_2 &= 3 \\
x_1 + 2x_2 &= 3
\end{aligned}
\qquad
\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} 3 \\ 3 \end{bmatrix}
```

Replace $`R_1`$ with $`4R_1`$

```math
\Rightarrow
\begin{bmatrix} 8 & 4 \\ 1 & 2 \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} 12 \\ 3 \end{bmatrix}
```

Solution does not change.

**3: $`R_i \leftarrow R_i + k R_j`$.** $`\quad k`$: Any real no.

```math
\begin{aligned}
2x_1 + x_2 &= 3 \\
x_1 + 2x_2 &= 3
\end{aligned}
\;\Rightarrow\;
\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} 3 \\ 3 \end{bmatrix}
```

$`R_2 \leftarrow R_2 + k R_1`$.

```math
\Rightarrow
\begin{bmatrix} 2 & 1 \\ 1+2k & 2+k \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} 3 \\ 3+3k \end{bmatrix}
```

What does this operation do?

---

## Page 23

```math
\begin{bmatrix} 1 & 0 \\ k & 1 \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} x_1 \\ x_2 + k x_1 \end{bmatrix}
```

Let $`k = 1`$

```math
\Rightarrow
\begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}
\begin{bmatrix} 0 & 1 & 1 & 0 \\ 0 & 0 & 1 & 1 \end{bmatrix}
\;\Rightarrow\;
\begin{bmatrix} 0 & 1 & 1 & 0 \\ 0 & 1 & 2 & 1 \end{bmatrix}
```

[Diagram: in the $`x_1`$–$`x_2`$ plane, the blue unit square has corners $`(0,0), (1,0), (1,1), (0,1)`$. The green sheared parallelogram has corners $`(0,0), (1,1), (1,2), (0,1)`$. An upward arrow beside $`\binom{0}{1}`$ is labelled "Shearing in $`x_2`$ direction". Points $`\binom{0}{0}, \binom{1}{0}, \binom{2}{0}, \binom{3}{0}`$ are marked on the $`x_1`$ axis.]

Shearing in $`x_1`$ direc$`^n`$

[Red annotation above this heading: "Regular Font to ital[illegible]", probably "to italic".]

```math
\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}
\begin{bmatrix} 0 & 1 & 1 & 0 \\ 0 & 0 & 1 & 1 \end{bmatrix}
=
\begin{bmatrix} 0 & 1 & 2 & 1 \\ 0 & 0 & 1 & 1 \end{bmatrix}
```

(The $`0`$ in position (2,1) of

```math
\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}
```

is underlined in red.)

[Diagram: the blue unit square and the green sheared parallelogram with corners $`(0,0), (1,0), (2,1), (1,1)`$. A rightward arrow is labelled "Shearing along $`x_1`$ direction". Points $`\binom{0}{0}, \binom{0}{1}, \binom{1}{0}, \binom{2}{0}, \binom{3}{0}`$ are marked.]

---

## Page 24

Draw $`2x_1 + x_2 = 3`$.

```math
(1+2k)x_1 + (2+k)x_2 = 3 + 3k.
```

```math
\begin{aligned}
k = -1 &\Rightarrow -x_1 + x_2 = 0. \\
k = -2 &\Rightarrow -3x_1 = -3 \Rightarrow x_1 = 1 \\
k = 1 &\Rightarrow 3x_1 + 3x_2 = 6. \\
k = 2 &\Rightarrow 5x_1 + 4x_2 = 9 \\
k = 0 &\Rightarrow x_1 + 2x_2 = 3.
\end{aligned}
```

(Written at the top right in purple: $`x_1 + x_2 = 2`$.)

[Diagram: the $`x_1`$–$`x_2`$ plane, with both axes marked 0–6. Lines drawn: $`2x_1 + x_2 = 3`$ (green), $`-x_1 + x_2 = 0`$ (blue, labelled), the vertical line $`x_1 = 1`$ (red), $`x_1 + 2x_2 = 3`$ (blue-violet), $`3x_1+3x_2=6`$ (purple) and $`5x_1+4x_2=9`$ (orange). All the lines pass through the common point $`(1,1)`$, which is marked with a green dot.]

**With these row operations, the soln is guaranteed to remain the same.**

---

## Page 25

How do we know if a system of linear equations, $`Ax = b`$ have

a) Unique Soln &nbsp;&nbsp; or &nbsp;&nbsp; b) infinitely many solutions

given that $`Ax = b`$ has solution?

\* To figure out if $`Ax = b`$ has infinitely many solns (given that it has soln) look at $`Ax = 0`$.

Solve $`Ax = 0`$.

```math
\begin{bmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} 0 \\ 0 \end{bmatrix}
```

$`\Rightarrow x_1 = 0,\; x_2 = 0`$ IS <u>ALWAYS A SOLUTION</u>. $`\Rightarrow`$ TRIVIAL SOLN

```math
\left\{ \begin{pmatrix} 0 \\ 0 \end{pmatrix} \right\}.
```

```math
\begin{aligned}
a_{11} x_1 + a_{12} x_2 &= 0 \\
a_{21} x_1 + a_{22} x_2 &= 0
\end{aligned}
```

[Note: in the first equation the subscript "11" is written below the $`a`$. In the second equation the subscript of the first $`x`$ looks like $`x_\ell`$, but $`x_1`$ is clearly meant.]

[Diagram: $`[x_1, x_2]^\top \longrightarrow \boxed{[A]} \longrightarrow (0, 0)^\top`$, i.e. a block diagram where the input vector passes through $`A`$ and gives the zero vector.]

---

## Page 26

[Diagram: the "o/p" axis is drawn vertically and labelled $`y`$, and the "i/p" axis horizontally, labelled $`x`$. A single point is marked at the origin.]

Ex:

```math
\begin{aligned}
2x_1 + x_2 &= 0 \\
4x_1 + 2x_2 &= 0.
\end{aligned}
```

| $`x_1`$ | 0 | 1 | $`-1`$ | 2 | $`-2`$ | $`\cdots`$ |
|---|---|---|---|---|---|---|
| $`x_2`$ | 0 | $`-2`$ | 2 | $`-4`$ | 4 | $`\cdots`$ |

($`\{(\;)\}`$ is written above the table. An arrow extends to the right and a brace spans the solution pairs.)

If $`Ax = 0`$ has a non-trivial soln, $`x_H`$

$`x_H \neq 0`$ is a soln $`\qquad\qquad 0\,x_H = 0`$ is a soln.

$`A x_H = 0`$

Let $`k`$ be a real no

```math
k(A x_H) = k(0) = 0
```

In the above ex $`x_H = (1, -2)^\top`$ (underlined)

---

## Page 27

```math
\Rightarrow A(k x_H) = 0
```

Since $`k`$ is a real no, $`k`$ can take infinitely many values.

```math
\begin{aligned}
A x &= b \\
+\quad A(k x_H) &= 0 \\
\hline
\Rightarrow A(x + k x_H) &= b + 0 = b.
\end{aligned}
```

$`\Rightarrow`$ If $`x_H`$ is a non trivial $`Ax = 0`$, then $`Ax = b`$ WILL HAVE INFINITELY MANY SOL IF $`Ax = b`$ does have a soln.

[CHECK: "$`x_H`$ is a non trivial $`Ax=0`$" is missing a word. It presumably means "$`x_H`$ is a non-trivial solution of $`Ax = 0`$".]

**$`Ax = 0`$ is called the homogeneous system of eqns.**

---

## Page 28

① If $`A^{n\times n}`$ is a matrix with non-zero determinant, then we define the rank of $`A`$ as the number of cols. of $`A`$.

② Rank of the matrix $`A`$ is the number of pivot cols in the RREF of $`A`$.

③ Rank of the matrix $`A`$ is the dimension of the largest possible square matrix for which the determinant $`\neq 0`$.

[CHECK: in ③ the standard statement is "largest square **submatrix** of $`A`$" with non-zero determinant, i.e. a non-zero minor. As written, "square matrix" is ambiguous.]

For ex:

```math
A = \begin{bmatrix} 2 & 1 \\ 2 & 1 \end{bmatrix}_{2\times 2}
\qquad \det(A) = 0 \Rightarrow \text{Rank} \neq 2.
```

```math
\Rightarrow \text{Rank of } A = 1. \qquad [2]_{1\times 1}
```

(The bottom row of $`A`$ is underlined with a wavy line. $`[2]_{1\times1}`$ is the $`1\times1`$ submatrix with non-zero determinant.)

---



## Page 29

```math
A = \begin{bmatrix} 0 & 0 \\ 0 & 0 \end{bmatrix} \qquad \text{Rank} = 0.
```

```math
A = \begin{bmatrix} 0 & 0 \\ 1 & 0 \end{bmatrix} \qquad \det = 0 \Rightarrow \text{Rank} = 1.
```

[CHECK: $`\det = 0`$ alone only shows rank $`< 2`$. Rank $`= 1`$ is correct here because the matrix has a non-zero entry.]

**Evariste Galois** $`\underline{\underline{21}}`$

<u>Galois Theory</u> $`\rightarrow`$ $`GF(p^k)`$. (with a small mark under $`p`$)

[CHECK: Galois died at age 20 (1811–1832). "21" may be a different reference, for example a lecture/slide number.]

---

## Page 30

*(Date, top right: 26.09.2026.)*

**Vectors.**

vector: Direction & Magnitude

2D: $`(x, y)`$ or $`(x, y)^\top`$

Ex: $`(2, 3)^\top`$ is a 2-component vector.

Ordered pair of numbers.

**Vector Space over a Set of real nos**

2 Component Vector $`(x, y)^\top`$, $`\quad x \in \mathbb{R}`$, $`\; y \in \mathbb{R}`$.

[Diagram: $`x`$–$`y`$ axes. A vector from the origin to the point $`(x_1, y_1)^\top`$. Its components are marked as $`x_1`$ on the $`x`$-axis and $`y_1`$ on the $`y`$-axis.]

---

## Page 31

Basket $`\mathcal{V}`$ contains some elements s.t. if $`\vec{u}`$ & $`\vec{v}`$ are elements of $`\mathcal{V}`$, then we define **vector addition** as

*(side note)* Let $`\vec{u} = (u_1, u_2)^\top`$ & $`\vec{v} = (v_1, v_2)^\top`$

```math
\vec{u} + \vec{v} = \begin{pmatrix} u_1 \\ u_2 \end{pmatrix} + \begin{pmatrix} v_1 \\ v_2 \end{pmatrix} = \begin{pmatrix} u_1 + v_1 \\ u_2 + v_2 \end{pmatrix} = \begin{pmatrix} w_1 \\ w_2 \end{pmatrix} = \vec{w}
```

If $`\vec{u} + \vec{v}`$ is also an element of $`\mathcal{V}`$, then we say $`\mathcal{V}`$ is **closed under vector addition**.

2. We define **scalar multiplication** of a vector as

---

## Page 32

for some real number $`\alpha`$,

```math
\alpha \vec{u} = \alpha \begin{pmatrix} u_1 \\ u_2 \end{pmatrix} = \begin{pmatrix} \alpha \cdot u_1 \\ \alpha \cdot u_2 \end{pmatrix} = \vec{z} = \begin{pmatrix} z_1 \\ z_2 \end{pmatrix}
```

```math
5 \begin{pmatrix} 2 \\ 3 \end{pmatrix} = \begin{pmatrix} 5(2) \\ 5(3) \end{pmatrix} = \begin{pmatrix} 10 \\ 15 \end{pmatrix}
```

If for some scalar $`\alpha`$, real & a vector $`\vec{u}`$ an element of $`\mathcal{V}`$, $`\alpha(\vec{u}) \in \mathcal{V}`$ then we say $`\mathcal{V}`$ is **closed under scalar multiplication**.

③ $`(0, 0)^\top \in \mathcal{V}`$. $`\;\hookrightarrow`$ **zero vector**

---

## Page 33

$`\mathcal{V}(+, \cdot)`$ over a set of real numbers is a **vector space** if

a) $`\mathcal{V}`$ is closed under vector addition $`\quad`$ (side example: $`(2, 3)^\top + (4, 5)^\top = (6, 8)^\top`$)

b) closed under scalar multiplication

& c) $`\mathcal{V}`$ contains an element called the **zero vector**.

[Diagram: A number line labelled $`\mathbb{R}`$ with $`0`$ marked, and arrows pointing both ways.]

$`xy`$ plane – 2D. $`\hookrightarrow \mathbb{R} \times \mathbb{R} = \mathbb{R}^2`$, $`\quad (x_1, y_1)^\top`$

[Diagram: The $`xy`$-plane. Both axes are labelled $`\mathbb{R}`$, and the origin is marked $`(0, 0)^\top`$. Vectors drawn from the origin: $`(x_1, y_1)^\top`$ (labelled as $`(2, 3)^\top`$), $`(x_2, y_2)^\top`$ (labelled as $`(4, 1)^\top`$), and their sum along the diagonal, labelled $`(x_1, y_1)^\top`$ [partly illegible]. Together they show the parallelogram rule for addition.]

---

## Page 34

**Ex Vector Spaces:**

\* **Ex 1:** Set of real numbers $`\mathbb{R}`$ is a vector space.

\* **Ex 2:** $`\mathbb{R}^2`$ is a VS

```math
3\begin{pmatrix} 2 \\ 3 \end{pmatrix} = \begin{pmatrix} 6 \\ 9 \end{pmatrix}, \qquad -3\begin{pmatrix} 2 \\ 3 \end{pmatrix} = \begin{pmatrix} -6 \\ -9 \end{pmatrix}
```

```math
\begin{pmatrix} 4 \\ 2 \end{pmatrix} + \begin{pmatrix} 2 \\ 3 \end{pmatrix} = \begin{pmatrix} 6 \\ 5 \end{pmatrix}
```

[Diagram: Axes with the origin $`(0, 0)^\top`$. Vector $`(2, 3)^\top`$ is drawn with dashed guides at $`x = 2`$ and $`y = 3`$. Vector $`(4, 2)^\top`$ is also drawn. Translated copies of each complete a parallelogram, and the diagonal goes to $`(6, 5)^\top`$, with a dashed guide at $`x = 6`$. Edges are tick-marked.]

---

## Page 35

**Ex: 3** $`\quad \underline{S_1} = \left\{ (x_1, x_1)^\top,\; x_1 \in \mathbb{R} \right\}`$.

```math
\vec{u} = \begin{pmatrix} u_1 \\ u_1 \end{pmatrix} \qquad \vec{u} = \begin{pmatrix} v_1 \\ v_1 \end{pmatrix}
```

[CHECK: The second vector is labelled $`\vec{u}`$ but its components are $`v_1`$. It is presumably meant to be $`\vec{v}`$, as used in the next line.]

```math
\vec{u} + \vec{v} = \begin{pmatrix} u_1 \\ u_1 \end{pmatrix} + \begin{pmatrix} v_1 \\ v_1 \end{pmatrix} = \begin{pmatrix} u_1 + v_1 \\ u_1 + v_1 \end{pmatrix} \in S_1.
```

$`S_1`$ is closed under vector addition.

Let $`k`$ be some real number

```math
k\vec{u} = k\begin{pmatrix} u_1 \\ u_1 \end{pmatrix} = \begin{pmatrix} ku_1 \\ ku_1 \end{pmatrix} \in S_1
```

$`\Rightarrow S_1`$ is closed under scalar multiplication.

[Diagram: $`\mathbb{R}^2`$ axes with two lines through the origin. One is the line $`y = x`$ (blue, ticked ✓) with points marked along it. The other is a steeper line (purple). The origin is highlighted.]

---

## Page 36

Is $`(0, 0)^\top \in S_1`$? Yes.

$`\Rightarrow S_1`$ is a vector space.

**Ex 4:** $`\quad S_2 = \left\{ (x_1, 0)^\top,\; x_1 \in \mathbb{R} \right\}`$ is a VS.

**Ex 5:** $`\quad S_3 = \left\{ (0, x_2)^\top,\; x_2 \in \mathbb{R} \right\}`$ is a VS.

**Ex 6:** $`\quad S_4 = \left\{ (x_1, k x_1)^\top,\; x_1 \in \mathbb{R},\; k \in \mathbb{R} \right\}`$ is a VS. $`\quad`$ (e.g. $`(x_1, 2x_1)^\top`$; a small "2" is written under the $`k`$)

[CHECK: As written, with both $`x_1`$ and $`k`$ ranging over $`\mathbb{R}`$, $`S_4`$ is the union of all non-vertical lines through the origin. That union is not closed under addition. The intended meaning is presumably a **fixed** $`k`$ (e.g. $`k = 2`$), which gives a single line $`y = kx`$. The conclusion below also supports this reading.]

$`\Rightarrow`$ **Every line passing through the origin is a vector space.**

---

## Page 37

**Ex 7:** $`\quad S_5 = \left\{ (x_1, 3)^\top,\; x_1 \in \mathbb{R} \right\}`$ is **not** a VS (underlined).

**Ex 8:** $`\quad S_6 = \left\{ (0, 0)^\top \right\}`$ is a vector space.

**Ex 9:** $`\quad \underline{\mathcal{M}^{2\times 2}}`$: Set of all $`2\times 2`$ real matrices. $`\quad`$ (margin note: $`(x, y)`$)

```math
A = \begin{bmatrix} a_1 & a_2 \\ a_3 & a_4 \end{bmatrix} \qquad B = \begin{bmatrix} b_1 & b_2 \\ b_3 & b_4 \end{bmatrix}
```

```math
A + B = \begin{bmatrix} a_1 + b_1 & a_2 + b_2 \\ a_3 + b_3 & a_4 + b_4 \end{bmatrix} \in \mathcal{M}^{2\times 2}
```

$`\mathcal{M}^{2\times 2}`$ is closed under vector addition

---

## Page 38

Let $`k \in \mathbb{R}`$

```math
kA = k\begin{bmatrix} a_1 & a_2 \\ a_3 & a_4 \end{bmatrix} = \begin{bmatrix} ka_1 & ka_2 \\ ka_3 & ka_4 \end{bmatrix} \in \mathcal{M}^{2\times 2}
```

$`\mathcal{M}^{2\times 2}`$ is closed under scalar multiplication

Is

```math
\begin{bmatrix} 0 & 0 \\ 0 & 0 \end{bmatrix} \in \mathcal{M}^{2\times 2}
```

? YES.

$`\therefore \mathcal{M}^{2\times 2}`$ is a vector space.

---

## Page 39

**Vector Space** is a collection of elements closed under addition & scalar multiplication and contains the zero element.

Every element of a VS is called a **vector**.

Ordered $`n`$-tuple has mag & direction.

---

## Page 40

*(Date, top right: 30.09.2026.)*

Recall Ex: 3, …, 8.

**Q:** Does the set $`S_1`$ in Ex 3 contain all the points in $`\mathbb{R}^2`$? $`\quad`$ No.

However $`S_1`$ is a subset of $`\mathbb{R}^2`$, closed under VA, SM & has zero vector $`(0, 0)^\top`$.

$`S_1`$ is called a **vector subspace** of $`\mathbb{R}^2`$.

All the sets from Ex 3 to Ex 8 are all subsets of $`\mathbb{R}^2`$ which are vector spaces by themselves.

$`\Rightarrow`$ All these sets are vector subspaces of $`\mathbb{R}^2`$.

[CHECK: Ex 7 ($`S_5`$) is in the range Ex 3–8, but it was stated to be **not** a VS. So not all of Ex 3–8 are subspaces.]

---

## Page 41

**Defn:** Any subset of a vector space, which by itself is a vector space is called a **vector subspace**.

**Geometry of Subspaces of $`\mathbb{R}^2`$:**

\* $`\left\{ (0, 0)^\top \right\}`$ is a subspace of $`\mathbb{R}^2`$.

\* Any line passing thro' the origin is a vector subspace of $`\mathbb{R}^2`$

\* $`\mathbb{R}^2`$ is a subspace of $`\mathbb{R}^2`$. $`\rightarrow`$ Every plane passing thro' the origin is a subsp of a larger vector space.

---

## Page 42

\* **How do we generate vector spaces?**

For ex let $`\mathcal{V} = \mathbb{R}^2`$

How do we generali [sic, likely "generate"] all the vectors in $`\mathbb{R}^2`$?

Choose 2 vectors $`\vec{u}`$ & $`\vec{v}`$ s.t. $`\vec{u}, \vec{v}`$ are in 2 different directions. $`\quad \vec{u} = (u_1, u_2)^\top`$, $`\; \vec{v} = (v_1, v_2)^\top`$

For $`\alpha, \beta`$ real,

```math
\alpha\vec{u} + \beta\vec{v} \Rightarrow \textbf{Linear combination of } \vec{u} \text{ \& } \vec{v}.
```

```math
\alpha\begin{pmatrix} u_1 \\ u_2 \end{pmatrix} + \beta\begin{pmatrix} v_1 \\ v_2 \end{pmatrix} = \begin{pmatrix} \alpha u_1 + \beta v_1 \\ \alpha u_2 + \beta v_2 \end{pmatrix} = \begin{pmatrix} \cdot \\ \cdot \end{pmatrix}
```

```math
\vec{u} = \begin{pmatrix} 2 \\ 5 \end{pmatrix} \qquad \vec{v} = \begin{pmatrix} 1 \\ 5 \end{pmatrix}
```

*(Top-right annotation:)* $`\alpha\vec{u} + \beta\vec{v}`$, with ticks over $`\vec{u}`$ and $`\vec{v}`$. Arrows point up to them from the words "[illegible — possibly 'palinal' / 'Malinal']" written under $`\alpha\vec{u}`$ and $`\beta\vec{v}`$ respectively.

---



## Page 43

**Claim:** $`\alpha[2, 5]^\top + \beta[1, 5]^\top`$ for different $`\alpha`$ & $`\beta`$ results in entire $`\mathbb{R}^2`$.

```math
\Rightarrow \begin{bmatrix}2\alpha+\beta\\5\alpha+5\beta\end{bmatrix} = \underbrace{\begin{bmatrix}2&1\\5&5\end{bmatrix}}_{A}\underbrace{\begin{bmatrix}\alpha\\\beta\end{bmatrix}}_{\vec{x}} = \begin{bmatrix}w_1\\w_2\end{bmatrix}
```

$`A\vec{x}`$ $`\Rightarrow \text{Det}(A) \neq 0`$

$`\Rightarrow A^{-1}`$ exists.

(Side note, left margin:) $`A\vec{x} = \vec{b}`$, $`\;\vec{x} = A^{-1}\vec{b}`$

For every $`[\alpha, \beta]^\top`$,

```math
\begin{bmatrix}2&1\\5&5\end{bmatrix}[\alpha, \beta]^\top
```

gives different vectors.

$`\vec{u} = [1, 0]^\top`$, $`\vec{v} = [0, 1]^\top`$ $`\Rightarrow x_1[1, 0]^\top + x_2[0, 1]^\top`$ is the set of all possible linear combination for different $`[x_1, x_2]^\top`$.

## Page 44

[Diagram: $`x_1`$–$`x_2`$ axes with ticks 0–5 on each axis. Two arrows from the origin: a green arrow to $`[1, 5]^\top`$ and a purple arrow to $`[2, 5]^\top`$.]

Suppose $`\vec{u} = [1, 5]^\top`$, $`\vec{v} = [2, 5]^\top`$, $`\vec{w} = [3, 5]^\top`$

```math
\alpha\vec{u} + \beta\vec{v} + \gamma\vec{w}
```

\* **Defn:** A set of vectors $`\{\vec{u}, \vec{v}, \vec{w}\}`$ is said to be **linearly indep** if and only if, for scalars $`c_1, c_2, c_3`$ real,

```math
c_1\vec{u} + c_2\vec{v} + c_3\vec{w} = \vec{0} \iff \boxed{c_1 = 0,\ c_2 = 0\ \&\ c_3 = 0}
```

## Page 45

$`\vec{u} = [1, 0]^\top`$ ✓, $`\vec{v} = [0, 1]^\top`$ ✓, $`\vec{w} = [2, 3]^\top`$ ✓

```math
c_1\begin{bmatrix}1\\0\end{bmatrix} + c_2\begin{bmatrix}0\\1\end{bmatrix} + c_3\begin{bmatrix}2\\3\end{bmatrix} = \begin{bmatrix}0\\0\end{bmatrix}
```

Look at that l.c which results in $`[0, 0]^\top`$

- $`c_1 = 0, c_2 = 0, c_3 = 0 \Rightarrow c_1[1, 0]^\top + c_2[0, 1]^\top + c_3[2, 3]^\top = [0, 0]^\top`$
- $`c_1 = 2, c_2 = 3, c_3 = -1 \Rightarrow 2[1, 0]^\top + 3[0, 1]^\top - 1[2, 3]^\top = [0, 0]^\top`$

- $`\Rightarrow [1, 5]^\top, [2, 5]^\top \Rightarrow \mathbb{R}^2`$ (this pair is circled)
- $`\Rightarrow [1, 5]^\top, [3, 5]^\top = \mathbb{R}^2`$
- $`\Rightarrow [1, 0]^\top, [0, 1]^\top \Rightarrow \mathbb{R}^2`$
- $`\Rightarrow [2, 5]^\top, [3, 5]^\top = \mathbb{R}^2`$

## Page 46

**Basis:** It is the set of linearly indep vectors whose all possible linear combinations generate an entire vector space.

**Ex 1:** $`\vec{u} = \left\{[1, 1]^\top\right\}`$ generates the subspace $`\left\{x_1[1, 1]^\top\right\}`$

Basis for the vs $`\left\{[x_1, x_1]^\top\right\}`$. $`\quad \left\{[x_1, x_1]^\top\right\}`$

**Ex 2:** $`V = \left\{[x_1, 2x_1]^\top, x_1 \in \mathbb{R}\right\}`$ $`\quad`$ Basis: $`\left\{[1, 2]^\top\right\}`$.

**Ex 3:** $`V = \left\{[-3x_1, x_1]^\top, x_1 \in \mathbb{R}\right\}`$ $`\quad`$ Basis: $`\left\{[-3, 1]^\top\right\}`$.

## Page 47

**Comments:**

1. A set containing only one nonzero vector is a linearly indep set.
   Q: Is $`\left\{[1, 0]^\top\right\}`$ a l.i set? Yes.

2. A set that has $`n`$ linearly indep vectors is a basis for an $`n`$-dim vector space.
3. Any set that contains the zero vector is a linearly dep set.
4. Every vector space has a basis, in fact infinitely many basis — However all the bases will have the same number of l.i vectors.

[CHECK: Comment 2 implicitly assumes the $`n`$ l.i. vectors lie in that $`n`$-dim space; as written it omits that condition.]

## Page 48

For ex: $`\mathbb{R}^2`$ is vector space

```math
B_1 = \left\{\begin{bmatrix}1\\0\end{bmatrix}, \begin{bmatrix}0\\1\end{bmatrix}\right\} \qquad B_2 = \left\{\begin{bmatrix}2\\1\end{bmatrix}, \begin{bmatrix}1\\2\end{bmatrix}\right\}
```

```math
B_3 = \left\{\begin{bmatrix}1\\4\end{bmatrix}, \begin{bmatrix}-1\\2\end{bmatrix}\right\} \qquad B_4 = \left\{\begin{bmatrix}-2\\-3\end{bmatrix}, \begin{bmatrix}1\\-4\end{bmatrix}\right\}
```

All these bases have exactly 2 l.i vectors. $`\Rightarrow`$ **The number of vectors in any basis is called the DIMENSION of the vector space.**

## Page 49

5. Let $`V = \left\{[0, 0]^\top\right\} \rightarrow`$ vs.
   Basis: ?

*03.10.2026.*

\* Basis for $`V = \left\{[0, 0]^\top\right\}`$ ?

$`V`$ has only one element $`[0, 0]^\top`$. Thus $`V`$ is a linearly dep. set. $`\therefore [0, 0]^\top`$ cannot be a basis for $`V`$. $`\Rightarrow`$ Basis $`= \{\{\ \}\}`$ $`\rightarrow \left\{[0, 0]^\top\right\}`$ is a 0-D subspace.

[CHECK: The basis of the zero subspace is the empty set $`\{\}`$ (i.e. $`\emptyset`$); $`\{\{\}\}`$ as written denotes a set containing the empty set.]

## Page 50

\* **Recall:** Basis for a $`k`$-dim VS is a set of $`k`$ linearly indep vectors.
\# of vectors in any basis is called the Dimension of the vector space.

\* Let

```math
A = \begin{bmatrix}1&1\\1&-1\\2&1\end{bmatrix} \qquad x = \begin{bmatrix}x_1\\x_2\end{bmatrix} \qquad b = \begin{bmatrix}b_1\\b_2\\b_3\end{bmatrix}
```

```math
Ax = b \Rightarrow \begin{bmatrix}1&1\\1&-1\\2&1\end{bmatrix}\begin{bmatrix}x_1\\x_2\end{bmatrix} = \begin{bmatrix}b_1\\b_2\\b_3\end{bmatrix}
```

```math
= \begin{aligned} x_1 + x_2 &= b_1\\ x_1 - x_2 &= b_2\\ 2x_1 + x_2 &= b_3 \end{aligned} \quad\Rightarrow\quad x_1\begin{bmatrix}1\\1\\2\end{bmatrix} + x_2\begin{bmatrix}1\\-1\\1\end{bmatrix} = \begin{bmatrix}b_1\\b_2\\b_3\end{bmatrix}
```

## Page 51

(i) Find the soln to $`Ax = \vec{0}`$.

```math
\begin{bmatrix}1&1\\1&-1\\2&1\end{bmatrix}\begin{bmatrix}x_1\\x_2\end{bmatrix} = \begin{bmatrix}0\\0\\0\end{bmatrix} \Rightarrow \begin{aligned}x_1 &= 0\\ x_2 &= 0\end{aligned}
```

```math
\begin{aligned} x_1 + x_2 &= 0\\ x_1 - x_2 &= 0\\ 2x_1 + x_2 &= 0 \end{aligned} \quad\Rightarrow \text{Soln to } Ax = 0 \Rightarrow x = \left\{\begin{bmatrix}0\\0\end{bmatrix}\right\}
```

$`\Rightarrow`$ Look at set of solns to $`A\vec{x} = \vec{0}`$

```math
A^{m\times n}x^{n\times 1} = 0^{m\times 1}
```

$`\Rightarrow`$ Set of solutions, $`\underline{x^{n\times 1}}`$, to $`Ax = 0`$ forms a vector subspace $`\Rightarrow`$ The set of solns to $`A\vec{x} = \vec{0}`$, i.e., $`x^{n\times 1}`$, is called the **NULL SPACE (A)** / **KERNEL (A)**.

## Page 52

(2)

```math
\underbrace{\begin{bmatrix}1&1\\1&1\\1&1\end{bmatrix}}_{A}\begin{bmatrix}x_1\\x_2\end{bmatrix} = \begin{bmatrix}0\\0\\0\end{bmatrix} \quad A\vec{x} = \vec{0}
```
(with arrows labelling the parts as $`A`$, $`\vec{x}`$, $`= \vec{0}`$)

```math
\begin{aligned} x_1 + x_2 &= 0\\ x_1 + x_2 &= 0\\ x_1 + x_2 &= 0 \end{aligned}
```

$`x_1 = 0,\ 1,\ -1,\ 2,\ \dots`$
$`x_2 = 0,\ -1,\ 1,\ -2,\ \dots`$

$`\Rightarrow \left\{[x_1, -x_1]^\top\right\} \Rightarrow`$

Null sp(A): 1D Subsp. of $`\mathbb{R}^2`$.
Nullity: 1.

```math
A^{m\times n}\,x^{n\times 1} = b^{m\times 1} \qquad A \in \mathbb{R}^{m\times n}
```

```math
x \in \mathbb{R}^n \qquad b \in \mathbb{R}^m
```

Soln to $`Ax = 0 \Rightarrow x \in \mathbb{R}^n`$

For ex $`A^{3\times 2}x^{2\times 1} = b^{3\times 1}`$.
Soln to $`Ax = 0 \Rightarrow x \in \mathbb{R}^2`$, $`[x_1, x_2]^\top`$

## Page 53

```math
A = \begin{bmatrix}0&0&0\\0&0&0\\0&0&0\\0&0&0\\0&0&0\end{bmatrix} \quad x = \begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix} = \begin{bmatrix}0\\0\\0\\0\\0\end{bmatrix}
```

[CHECK: As written, "$`x = \ldots = 0_{5\times1}`$" — the intended statement is $`Ax = 0`$ (the $`A`$ and $`x`$ are written side by side, with $`=`$ before the zero vector).]

$`x \in \mathbb{R}^3`$. $`\Rightarrow`$ Entire $`\mathbb{R}^3`$ is the soln to $`A\vec{x} = \vec{0}`$

Null space: $`\mathbb{R}^3`$ $`\qquad`$ Dim of Null sp(A) = 3.

**The dimension of the null space of A is called the NULLITY of A.**

Ex: $`\mathbb{R}^5`$, NS(A) $`= \mathbb{R}^5`$, Nullity(A) = 5.

```math
\begin{bmatrix}0&0\\0&0\end{bmatrix}\begin{bmatrix}x_1\\x_2\end{bmatrix} = \begin{bmatrix}0\\0\end{bmatrix} \qquad \text{NS(A)}: \mathbb{R}^2,\ \text{Dim}: 2.
```

Nullity tells us the number of redundant features.

## Page 54

$`A^{1000\times 100}`$ $`\quad`$ nullity = 37 $`\Rightarrow`$ Out of 100, 37 variables are redundant.

[CHECK: Nullity 37 means the solution space has dimension 37 (rank 63), i.e. there are 37 independent linear dependencies among the columns; it does not single out 37 specific variables as redundant. Kept as an informal interpretation.]

```math
\underset{2\times2}{\begin{bmatrix}1&1\\1&1\end{bmatrix}}\underset{2\times1}{\begin{bmatrix}x_1\\x_2\end{bmatrix}} = \underset{2\times1}{\begin{bmatrix}0\\0\end{bmatrix}} \qquad \begin{aligned} x_1 + x_2 &= 0\\ \Rightarrow x_2 &= -x_1 \end{aligned}
```

Null Space: $`\left\{k[1, -1]^\top\right\}`$ $`\quad`$ 1D subsp. of $`\mathbb{R}^2`$

$`\mathbb{R}^2`$. $`\quad \left\{[k, -k]^\top\right\}`$, $`\quad \left\{k[1, -1]^\top\right\}`$

[Diagram: $`x_1`$–$`x_2`$ axes with the line $`x_2 = -x_1`$ through the origin (top-left to bottom-right); an arrow along the line points to $`[1, -1]^\top`$, labelled "→ 1D Subs".]

## Page 55

```math
\begin{bmatrix}1&1&2\\1&0&3\end{bmatrix}\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix} = \begin{bmatrix}0\\0\end{bmatrix}
```

$`R_2 \leftarrow R_2 - R_1`$

```math
\begin{bmatrix}1&1&2\\0&-1&1\end{bmatrix}\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix} = \begin{bmatrix}0\\0\end{bmatrix}
```

From 2nd row:
$`\Rightarrow -x_2 + x_3 \Rightarrow x_2 = x_3`$. Let $`x_3 = t`$, $`t`$ real
$`\therefore x_2 = t`$

[CHECK: "$`-x_2 + x_3`$" is missing "$`= 0`$"; the conclusion $`x_2 = x_3`$ is correct.]

From 1st row: $`x_1 + x_2 + 2x_3 = 0`$
$`\Rightarrow x_1 + t + 2t = 0 \Rightarrow x_1 = -3t`$.

```math
\therefore \text{Soln}: \left\{\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix} = \begin{bmatrix}-3t\\t\\t\end{bmatrix} = t\begin{bmatrix}-3\\1\\1\end{bmatrix}\right\}.
```

$`\Rightarrow`$ Null space: 1D sub. of $`\mathbb{R}^3`$ $`= \left\{t[-3, 1, 1]^\top\right\}`$

(Margin note, underlined:) *October 5/2026 — Class from 8pm – 9:30pm*

---



## Page 56

**Problem Solving Class.** **05.10.2026.**

1. Solve for $`x_1, x_2`$ & $`x_3`$.

```math
\begin{aligned}
x_1 + x_2 + x_3 &= 1 \\
x_1 + x_2 - x_3 &= -1 \\
x_1 - x_2 + x_3 &= -1
\end{aligned}
```

Row operations:

```math
\begin{bmatrix}1&1&1\\1&1&-1\\1&-1&1\end{bmatrix}\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix} = \begin{bmatrix}1\\-1\\-1\end{bmatrix}
```

```math
[A \mid b] = \left[\begin{array}{ccc|c}1&1&1&1\\1&1&-1&-1\\1&-1&1&-1\end{array}\right]
```

## Page 57

$`R_2 \leftarrow R_2 - R_1`$

```math
\left[\begin{array}{ccc|c}1&1&1&1\\0&0&-2&-2\\1&-1&1&-1\end{array}\right]
```

$`R_3 \leftarrow R_3 - R_1`$

```math
\left[\begin{array}{ccc|c}1&1&1&1\\0&0&-2&-2\\0&-2&0&-2\end{array}\right]
```

$`R_2 \leftrightarrow R_3`$.

```math
\left[\begin{array}{ccc|c}1&1&1&1\\0&-2&0&-2\\0&0&-2&-2\end{array}\right]
\quad\Rightarrow\quad
\begin{aligned}
x_1 + x_2 + x_3 &= 1 &&\Rightarrow x_1 = -1 \\
-2x_2 &= -2 &&\Rightarrow x_2 = 1 \\
-2x_3 &= -2 &&\Rightarrow x_3 = 1
\end{aligned}
```

## Page 58

Solve the same with RHS $`= \begin{bmatrix}0\\0\\0\end{bmatrix}`$

Ans: $`\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix} = \begin{bmatrix}0\\0\\0\end{bmatrix}`$

**Ex: 2.** (in blue: *Solve for $`x_1, x_2, x_3`$*)

```math
\begin{aligned}
x_1 + x_2 + x_3 &= 1 \\
x_1 + x_2 - x_3 &= -1
\end{aligned}
```

Soln:

```math
\left[\begin{array}{ccc|c}1&1&1&1\\1&1&-1&-1\end{array}\right]
```

$`R_2 \leftarrow R_2 - R_1`$

```math
= \left[\begin{array}{ccc|c}1&1&1&1\\0&0&-2&-2\end{array}\right]
\qquad
\begin{aligned}
x_1 + x_2 + x_3 &= 1. \\
-2x_3 &= -2
\end{aligned}
```

$`\Rightarrow x_3 = 1.`$
$`\Rightarrow x_1 + x_2 = 0 \Rightarrow x_4 = -x_2.`$

[CHECK: "$`x_4 = -x_2`$" should read $`x_1 = -x_2`$; there is no $`x_4`$ in this system.]

(In purple:) *The variable associated with the col. in REF/RREF of A which has no pivot is called as **FREE Variable**.*

## Page 59

(In purple/green:) *In the ex above col. 2 does not have pivot $`\Rightarrow x_2`$ is a free variable i.e., $`x_2`$ can take any real value. So, we parameterize $`x_2`$ as $`x_2 = t,\ t \in \mathbb{R}`$.*

```math
\therefore \text{Soln}: \begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix} = \begin{bmatrix}-t\\t\\1\end{bmatrix} = \left\{ t\begin{pmatrix}-1\\1\\0\end{pmatrix} + \begin{pmatrix}0\\0\\1\end{pmatrix} \right\}
```

(In blue:) In the above ex, take RHS $`= \begin{bmatrix}0\\0\end{bmatrix}`$.

```math
\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix} = \begin{bmatrix}-t\\t\\0\end{bmatrix} = \left\{ t\begin{pmatrix}-1\\1\\0\end{pmatrix} \right\}
```

## Page 60

```math
\begin{bmatrix}1&1&1\\1&1&-1\end{bmatrix}\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix} = \begin{bmatrix}1\\-1\end{bmatrix}
```

Soln: **Complete Soln:**

```math
\left\{ \begin{bmatrix}0\\0\\1\end{bmatrix} + t\begin{bmatrix}-1\\1\\0\end{bmatrix} \right\}
```

(Annotation above, with an arrow:) $`x_p + t\,x_H`$. *Similar to Particular Integral + Compl. fn to diff. eqn*

$`t = -3`$:

```math
\begin{bmatrix}0\\0\\1\end{bmatrix} + (-3)\begin{bmatrix}-1\\1\\0\end{bmatrix} = \begin{bmatrix}0\\0\\1\end{bmatrix} + \begin{bmatrix}3\\-3\\0\end{bmatrix} = \begin{bmatrix}3\\-3\\1\end{bmatrix}
```

```math
\begin{bmatrix}1&1&1\\1&1&-1\end{bmatrix}\begin{bmatrix}3\\-3\\1\end{bmatrix} = \begin{bmatrix}1\\-1\end{bmatrix}
```

## Page 61

Rank of $`A = \begin{bmatrix}1&1&1\\1&1&-1\end{bmatrix} \Rightarrow`$ REF $`\begin{bmatrix}1&1&1\\0&0&-2\end{bmatrix}`$ (the pivots $`1`$ and $`-2`$ are circled)

**Rank** $`=`$ No. of pivots in RREF of $`A = 2`$.
$`=`$ No. of pivot variables in RREF $`=`$ No. of pivot cols in RREF $`= 2`$.

[CHECK: the matrix shown is the REF, not the RREF (the RREF is $`\begin{bmatrix}1&1&0\\0&0&1\end{bmatrix}`$). The pivot count, and hence the rank, is the same in both.]

(In blue/purple:)

```math
\underbrace{\text{No. of pivot variables in RREF}(A)}_{\textbf{Rank}} + \underbrace{\text{No. of free var in RREF}(A)}_{\textbf{Nullity}} = \text{No. of col. in } A.
```

(Boxed:) $`\boxed{\textbf{Rank} + \textbf{Nullity} = \text{No. of col. in } A.}`$

**Rank Nullity Theorem.**

## Page 62

(In yellow:)

```math
* \quad \begin{bmatrix}1&1&1\\1&1&-1\end{bmatrix}\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix} = \begin{bmatrix}b_1\\b_2\end{bmatrix}
```

```math
\Rightarrow \underbrace{x_1\begin{bmatrix}1\\1\end{bmatrix} + x_2\begin{bmatrix}1\\1\end{bmatrix} + x_3\begin{bmatrix}1\\-1\end{bmatrix}}_{\text{Linear Combination.}} = \begin{bmatrix}b_1\\b_2\end{bmatrix}
```

```math
\Rightarrow c_1\begin{pmatrix}1\\1\end{pmatrix} + x_3\begin{pmatrix}1\\-1\end{pmatrix} = \begin{pmatrix}b_1\\b_2\end{pmatrix}
```

[CHECK: $`c_1`$ is not defined; it stands for $`x_1 + x_2`$ (columns 1 and 2 are equal, so their terms merge).]

(In green/red:) *Set of all possible linear combinations of the columns of $`A`$. $`\rightarrow`$ Is this set a vector space?*

## Page 63

Let $`A`$ be a real $`m \times n`$ matrix

Every col. of $`A`$ is an $`m`$-component vector. and there are $`n`$ such cols.

(In green:) *All possible linear combinations of the $`n`$-columns of $`m`$-component vectors.*

$`A^{m\times n}\, x^{n\times 1} = b^{m\times 1}`$

$`x \in \mathbb{R}^n`$ $`\qquad`$ $`b \in \mathbb{R}^m`$

Null sp($`A`$) is a Subsp ($`\mathbb{R}^n`$) $`\qquad`$ (in green:) *Look at $`b \in \mathbb{R}^m`$ which can be expressed as $`Ax`$*

$`\Rightarrow \vec{b} = x_1\vec{A}_1 + x_2\vec{A}_2 + \dots + x_n\vec{A}_n`$

(Arrow labelled $`R_A`$, a subset of $`\mathbb{R}^m`$; boxed:)

```math
\boxed{\begin{aligned}\vec{b} &= x_1\vec{A}_1 + \dots + x_n\vec{A}_n \\ &= A\vec{x}\end{aligned}}
```

## Page 64

```math
\begin{aligned}
\vec{u} \in R_A &= x_1\vec{A}_1 + x_2\vec{A}_2 + \dots + x_n\vec{A}_n \\
+\ \vec{v} \in R_A &= y_1\vec{A}_1 + y_2\vec{A}_2 + \dots + y_n\vec{A}_n \\
\vec{u}+\vec{v} &= (x_1+y_1)\vec{A}_1 + (x_2+y_2)\vec{A}_2 + \dots + (x_n+y_n)\vec{A}_n \\
\vec{u}+\vec{v} &= z_1\vec{A}_1 + z_2\vec{A}_2 + \dots + z_n\vec{A}_n
\end{aligned}
```

$`\Rightarrow (\vec{u}+\vec{v}) \in R_A.`$

$`\Rightarrow R_A`$: **Closed under VA.**

$`*\quad \vec{u} \in R_A = x_1\vec{A}_1 + \dots + x_n\vec{A}_n`$

Let $`k \in \mathbb{R}`$,

```math
\begin{aligned}
k\vec{u} &= k(x_1\vec{A}_1 + \dots + x_n\vec{A}_n) \\
&= (kx_1)\vec{A}_1 + \dots + (kx_n)\vec{A}_n \\
&= \alpha_1\vec{A}_1 + \dots + \alpha_n\vec{A}_n
\end{aligned}
```

$`\Rightarrow k\vec{u}`$ is also a l.c. of cols. of $`A`$.

$`\Rightarrow k\vec{u} \in R_A \Rightarrow R_A`$ **is closed under SM.**

## Page 65

(In red:) $`*\quad \vec{0} \in \mathbb{R}^m`$ is also an element of $`R_A`$.

$`\therefore R_A`$ is a vector Space.

(In green:) $`R_A \Rightarrow`$ Linear Combin$`^n`$ of cols of $`A`$

$`R_A`$: **Column Sp($`A`$)** $`\Rightarrow`$ Set of all $`\vec{b} \in \mathbb{R}^m`$ which can be expressed as $`Ax`$ i.e., l.c. of cols of $`A`$.
$`\Downarrow`$
**Range of $`A`$** is a Subspace of $`\mathbb{R}^m`$ $`\qquad \Rightarrow`$ Set of all destinations we reach by taking l.c. of cols. of $`A`$.

(Boxed, red/green:) **Dimension of the colSp($`A`$) is called the Rank**

(In yellow:) Rank of $`A`$ = No. of linearly indep cols of $`A`$.

(Left margin, separated by a vertical line:)
$`y = f(x)`$
$`x`$: Domain
$`y`$: Range.
$`f(x) = y = x^3`$
$`x`$: Set of all non neg. integers.

## Page 66

(In green:)

```math
\text{For } A = \begin{bmatrix}1&1&1\\1&1&-1\end{bmatrix} \quad \text{col. Sp}(A) = \left\{\alpha_1\begin{pmatrix}1\\1\end{pmatrix} + \alpha_2\begin{pmatrix}1\\-1\end{pmatrix}\right\} = \mathbb{R}^2
```

Rank of $`A`$ = Dim of Col Sp($`A`$) $`=`$ Dim of $`\mathbb{R}^2 = 2.`$

**READING ASSIGNMENT.**

1. LC, LI, VS, Basis.
2. Span
3. Four Fundamental Subsp. of $`A^{m\times n}`$

- *Linear Algebra* 5th Ed — Gilbert Strang
- *Linear Algebra & its Applic$`^n`$* — David C Lay
- *Linear Algebra: Pure & Applied* — Edgar Goodaire.

---

## Page 67

**07.10.2026.**

(In blue:) $`*`$ **Linearly indep set:**

A set of vectors $`v_1, v_2 \dots v_k \in \mathbb{R}^n`$ is said to be l.i if the only way to generate the $`0^{n\times 1}`$ vector as a l.c. of $`v_1 \dots v_k`$ is by making the scalars $`c_1, c_2 \dots c_k = 0`$

```math
\Rightarrow c_1\vec{v}_1 + c_2\vec{v}_2 + \dots + c_k\vec{v}_k = \vec{0} \Rightarrow c_1 = c_2 = \dots = c_k = 0
```

(In yellow:) **Q:** What is the smallest VS that contains $`\{v_1, \dots, v_k\}`$?

Ex: $`v_1 = \begin{pmatrix}1\\0\\0\\0\end{pmatrix},\ v_2 = \begin{pmatrix}0\\1\\0\\0\end{pmatrix},\ v_3 = \begin{pmatrix}0\\1\\1\\1\end{pmatrix}`$ (grouped by a brace underneath)

## Page 68

(In green:) *Smallest VS that contains these $`v_1 \dots v_k`$ vectors is the set of all possible linear combinations of $`v_1, \dots v_k`$ vectors.*

(In purple:)

Ex: $`\vec{u} = \begin{pmatrix}1\\2\end{pmatrix} \Rightarrow S = \{\vec{u}\} = \left\{\begin{pmatrix}1\\2\end{pmatrix}\right\}`$ is a L.I set.

$`V_{\vec{u}} = \left\{c\begin{pmatrix}1\\2\end{pmatrix}\right\},\ c \in \mathbb{R}.`$ (a double-headed arrow under the vector: the whole line)

$`\vec{u} = \begin{pmatrix}1\\0\\0\end{pmatrix} \qquad \vec{u} = \begin{pmatrix}0\\1\\0\end{pmatrix}.`$

[CHECK: the second vector is labelled $`\vec{u}`$ again; it is $`\vec{v}`$, as the next line uses.]

```math
V_{\vec{u}\,\&\,\vec{v}} = \{c_1\vec{u} + c_2\vec{v}\} = \left\{c_1\begin{pmatrix}1\\0\\0\end{pmatrix} + c_2\begin{pmatrix}0\\1\\0\end{pmatrix}\right\}.
```

## Page 69

(In yellow:) *The set of all possible linear combinations of $`v_1, v_2 \dots v_k \in \mathbb{R}^n`$ is called the* **SPAN**

**Span:** Smallest vector space that contains a given set of vectors $`v_1, \dots v_k`$.

**Four fundamental Subspaces associated with a matrix** $`A^{m\times n}`$.

(In blue:) $`*`$ 2 for $`A \Rightarrow`$
- Null Sp($`A`$) $`\subseteq \mathbb{R}^n`$
- Col. Sp($`A`$) $`\subseteq \mathbb{R}^m`$.

(In red:) $`*`$ 2 for $`A^\top \Rightarrow`$
- Null sp($`A^\top`$) $`\subseteq \mathbb{R}^m`$
- Col sp($`A^\top`$) $`\subseteq \mathbb{R}^n`$.
  $`\Downarrow`$
  **Rowspace of $`A`$.**

## Page 70

```math
* \quad \text{Ex:}\quad \overset{A}{\begin{bmatrix}3&2\\1&5\\-1&1\end{bmatrix}} \overset{\vec{x}}{\begin{bmatrix}x_1\\x_2\end{bmatrix}} = \begin{bmatrix}3x_1+2x_2\\x_1+5x_2\\-x_1+x_2\end{bmatrix}
```

(Diagram:) $`\begin{bmatrix}x_1\\x_2\end{bmatrix} \longrightarrow \boxed{\ A\ } \longrightarrow \begin{bmatrix}3x_1+2x_2\\x_1+5x_2\\-x_1+x_2\end{bmatrix}`$

(In blue:) **Linear Transform$`^n`$:** $`T : \mathbb{R}^n \mapsto \mathbb{R}^m`$

$`T`$: Maps a $`\vec{x} \in \mathbb{R}^n`$ to $`\vec{b} \in \mathbb{R}^m`$.

(Diagram:) $`x \in \mathbb{R}^n \longrightarrow \boxed{\ A\ } \longrightarrow b \in \mathbb{R}^m \qquad A\vec{x} = \vec{b}`$

## Page 71

(In blue, top right:) $`A^{2\times 3}\vec{x} = \vec{b},\quad \vec{x} \in \mathbb{R}^3,\quad \vec{b} \in \mathbb{R}^2.`$

(Diagram:) $`\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix} \longrightarrow \boxed{A^{2\times 3}} \longrightarrow \begin{bmatrix}b_1\\b_2\end{bmatrix}`$

```math
A = \begin{bmatrix}1&1&1\\1&0&2\end{bmatrix} \qquad
\begin{bmatrix}1&1&1\\1&0&2\end{bmatrix}\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix} = \begin{bmatrix}x_1+x_2+x_3\\x_1+2x_3\end{bmatrix}
```

```math
x_1\begin{pmatrix}1\\1\end{pmatrix} + x_2\begin{pmatrix}1\\0\end{pmatrix} + x_3\begin{pmatrix}1\\2\end{pmatrix}
```

(In green:) **Linear Transf:**

A transform$`^n`$ $`T : \mathbb{R}^n \mapsto \mathbb{R}^m`$ is called linear if

(i) $`T(\vec{0} \in \mathbb{R}^n) = \vec{0} \in \mathbb{R}^m`$
(ii) (*Superposition*) $`T(\vec{u}+\vec{v}) = T(\vec{u}) + T(\vec{v})`$ for $`\vec{u}, \vec{v} \in \mathbb{R}^n`$.
(iii) (*Homogenicity*) $`T(c\vec{u}) = c\,T(\vec{u})`$ for $`\vec{u} \in \mathbb{R}^n`$ & $`c \in \mathbb{R}`$.

[CHECK: "Homogenicity" is usually called *homogeneity*. Condition (i) follows from (iii) with $`c = 0`$, so it is a consequence rather than an extra requirement.]

## Page 72

```math
\Rightarrow T(\alpha\vec{u} + \beta\vec{v}) = \alpha T(\vec{u}) + \beta T(\vec{v}) \qquad \alpha, \beta \in \mathbb{R},\ \vec{v}, \vec{u} \in \mathbb{R}^n.
```

$`\vec{u} = \begin{bmatrix}1\\2\end{bmatrix} \qquad \vec{u} = \begin{bmatrix}3\\4\end{bmatrix} \qquad \vec{u} + \vec{v} = \begin{bmatrix}4\\6\end{bmatrix}`$

[CHECK: the second vector $`[3, 4]^\top`$ is labelled $`\vec{u}`$; it is $`\vec{v}`$.]

(Margin labels: $`2\vec{u}`$, $`\alpha\vec{u}`$, $`3\vec{v}`$.)

```math
\begin{bmatrix}3&2\\1&5\\-1&1\end{bmatrix}\begin{bmatrix}1\\2\end{bmatrix} = \begin{bmatrix}7\\11\\1\end{bmatrix} \checkmark
\qquad
\begin{bmatrix}3&2\\1&5\\-1&1\end{bmatrix}\begin{bmatrix}3\\4\end{bmatrix} = \begin{bmatrix}17\\23\\1\end{bmatrix} \checkmark
```

$`A\left(\alpha\begin{pmatrix}1\\2\end{pmatrix}\right) = \alpha\begin{pmatrix}7\\11\\1\end{pmatrix}`$

```math
\begin{bmatrix}3&2\\1&5\\-1&1\end{bmatrix}\begin{bmatrix}4\\6\end{bmatrix} = \begin{bmatrix}24\\34\\2\end{bmatrix}
```

$`\Rightarrow A(\vec{u}+\vec{v}) = A\vec{u} + A\vec{v}.`$

(In yellow:) $`A(2\vec{u} + 3\vec{v}) = 2(A\vec{u}) + 3(A\vec{v})`$, with the side working

```math
\begin{bmatrix}14\\22\\2\end{bmatrix} + \begin{bmatrix}51\\69\\3\end{bmatrix} = \begin{bmatrix}65\\91\\5\end{bmatrix}
```

(Check: $`2\vec{u} + 3\vec{v} = [11, 16]^\top`$ and $`A[11, 16]^\top = [65, 91, 5]^\top`$.)

## Page 73

$`*`$ A linear transform $`T`$ maps

a) $`\vec{0} \in \mathbb{R}^n`$ to $`\vec{0} \in \mathbb{R}^m`$
b) any line passing thro' the origin in $`\mathbb{R}^n`$ to a line passing thro' the origin in $`\mathbb{R}^m`$.
c) (in blue) any plane passing thro' the origin in $`\mathbb{R}^n`$ to a plane passing thro' the origin $`\mathbb{R}^m`$.

(Top right, in purple:) $`y = mx`$ ✓ (arrows marking $`y`$ and $`x`$) $`\qquad y = mx + c,\ c \ne 0`$

(Graph: axes $`x_1`$ (0–5) and $`x_2`$ (0–3). Three arrows from the origin to $`(2, 1)`$ (blue), $`(2, 2)`$ (purple) and $`(2, 3)`$ (green); a dashed vertical line at $`x_1 = 2`$ with arrowheads pointing down to the $`x_1`$-axis, i.e. each vector is dropped onto $`(2, 0)`$.)

(In green, right:)
$`(2, y) \to (2, 0)`$
$`(2, y) \to (2, 0)`$
$`(x, y, z) \to (x, y, 0)`$
$`(x, y)`$

[CHECK: (b) and (c) need the transformation to be one-to-one. A non-injective map can collapse a line to the single point $`\vec{0}`$ (e.g. the projection on this page sends the $`x_2`$-axis to $`\vec{0}`$), or a plane to a line.]

---

## Page 74

**10.10.2026.**

**Recall:**

**Linear Transformation.**

$`T : \mathbb{R}^n \to \mathbb{R}^m`$ if $`T(0) = 0;`$
$`\qquad T(\alpha\vec{u} + \beta\vec{v}) = \alpha T(u) + \beta T(v).`$

$`*\quad T : \mathbb{R}^n \to \mathbb{R}^n`$

Ex: $`T : \mathbb{R}^2 \to \mathbb{R}^2`$.

```math
T\left(\begin{bmatrix}x_1\\x_2\end{bmatrix}\right) = \begin{pmatrix}x_1\\0\end{pmatrix}.
\qquad
T\left(\begin{bmatrix}x_1\\x_2\end{bmatrix}\right) = \begin{matrix}1x_1 + 0x_2\\0x_1 + 0x_2\end{matrix}
```

**Q:** Identify the matrix corresp. to this transform$`^n`$ $`T`$.

```math
T : A = \begin{bmatrix}1&0\\0&0\end{bmatrix}
```

## Page 75

```math
T\left(\begin{bmatrix}x_1\\x_2\end{bmatrix}\right) = \begin{pmatrix}0\\x_2\end{pmatrix} = \begin{bmatrix}0&0\\0&1\end{bmatrix}.
```

[CHECK: the "=" between the output vector and the matrix means "the matrix of this $`T`$ is"; the vector itself equals $`\begin{bmatrix}0&0\\0&1\end{bmatrix}\begin{bmatrix}x_1\\x_2\end{bmatrix}`$.]

$`*`$ The matrices $`\begin{pmatrix}1&0\\0&0\end{pmatrix}`$ & $`\begin{pmatrix}0&0\\0&1\end{pmatrix}`$ project every vector in $`\mathbb{R}^2`$ onto $`x_1`$-axis & $`x_2`$-axis respectively.

(In blue:)

```math
P_{x_1} = \begin{pmatrix}1&0\\0&0\end{pmatrix} \qquad P_{x_2} = \begin{pmatrix}0&0\\0&1\end{pmatrix}.
```

$`P_{x_1}^\top = P_{x_1} \rightarrow`$ Symmetric $`\qquad P_{x_2}^\top`$: Symmetric

$`P_{x_1}^2 = P_{x_1} \cdot P_{x_1} = P_{x_1} \qquad P_{x_2}^2 = P_{x_2}`$

(In yellow:) *A matrix $`P`$ is called a projection matrix if and only if*

## Page 76

$`P^\top = P`$ (Symmetric)
$`P^2 = P`$ (Idompotent).

[CHECK: spelling *idempotent*. Also, $`P^2 = P`$ alone defines a projection; adding $`P^\top = P`$ makes it an **orthogonal** projection. Matrices like $`\begin{bmatrix}1&1\\0&0\end{bmatrix}`$ satisfy $`P^2 = P`$ but are not symmetric (oblique projections).]

Ex:

```math
\begin{bmatrix}1&0\\0&0\end{bmatrix}\begin{bmatrix}2\\3\end{bmatrix} = \begin{bmatrix}2\\0\end{bmatrix}
\qquad
\begin{bmatrix}1&0\\0&0\end{bmatrix}\begin{bmatrix}2\\0\end{bmatrix} = \begin{bmatrix}2\\0\end{bmatrix}
```

```math
\Rightarrow \begin{bmatrix}1&0\\0&0\end{bmatrix}\left(\begin{bmatrix}1&0\\0&0\end{bmatrix}\begin{bmatrix}2\\3\end{bmatrix}\right) = \begin{bmatrix}2\\0\end{bmatrix}
```

**Q:** Given a vector $`\vec{u}`$, what is the projection of the vector $`\vec{v}`$ along the direction of $`\vec{u}`$? $`= \dfrac{\vec{v}\cdot\vec{u}}{\vec{u}\cdot\vec{u}}\,\vec{u}.`$

(Note: from page 78 on, the roles swap: $`\vec{u}`$ is projected onto $`\vec{v}`$.)

## Page 77

To answer, we need to understand the idea of dot product of 2 vectors.

$`*`$ If $`\vec{u}, \vec{v}`$ are $`n`$-component vectors, we define the **dot prod** of $`\vec{u}`$ & $`\vec{v}`$ as a scalar obtained by

```math
\begin{aligned}
\vec{u}\cdot\vec{v} &= \sum_{i=1}^{n} u_i v_i = u_1v_1 + u_2v_2 + \dots + u_nv_n \\
&= v_1u_1 + v_2u_2 + \dots + v_nu_n = \sum v_i u_i \\
&= \vec{v}\cdot\vec{u}
\end{aligned}
```

## Page 78

(i) $`\vec{u}\cdot\vec{v} = v^\top u = u^\top v = \vec{v}\cdot\vec{u}`$
(ii) $`(\vec{u}+\vec{v})\cdot\vec{w} = (\vec{u}\cdot\vec{w}) + (\vec{v}\cdot\vec{w}).`$
(iii) $`(\alpha\vec{u})\cdot\vec{w} = \vec{u}\cdot(\alpha\vec{w}) = \alpha(\vec{u}\cdot\vec{w}).`$
(iv) (in purple) $`\vec{u}\cdot\vec{u} = u^\top u = \|\vec{u}\|^2`$ squared Mag. of the vector $`\vec{u}`$
$`\qquad \vec{u}\cdot\vec{u} \ge 0;\ u^\top u = 0`$ if and only if $`\vec{u} = \vec{0}.`$
(iv)(a) $`\vec{u}\cdot\vec{v} = 0 \Rightarrow \vec{u}`$ & $`\vec{v}`$ are **orthogonal** (perpendicular).
(v) (in green) Angle b/w $`\vec{u}`$ & $`\vec{v}`$

$`\cos\theta = ?`$

(Diagram: $`\vec{v}`$ drawn horizontally; $`\vec{u}`$ at angle $`\theta`$ from it; the foot of the perpendicular from the tip of $`\vec{u}`$ marks $`t\vec{v}`$ on $`\vec{v}`$, with a right-angle mark; the dashed perpendicular is labelled $`\vec{u} - t\vec{v}`$.)

(In pink:)

```math
\begin{aligned}
(\vec{u} - t\vec{v})\cdot\vec{v} &= 0 \\
\Rightarrow \vec{u}\cdot\vec{v} - t(\vec{v}\cdot\vec{v}) &= 0.
\end{aligned}
```

[CHECK: the formula for $`\cos\theta`$ is asked but not written in these pages; it is $`\cos\theta = \dfrac{\vec{u}\cdot\vec{v}}{\|\vec{u}\|\,\|\vec{v}\|}`$.]

## Page 79

$`\Rightarrow t = \dfrac{\vec{u}\cdot\vec{v}}{\vec{v}\cdot\vec{v}}`$

(In pink:) *Shadow of $`\vec{u}`$ in the direction of $`\vec{v}`$ is given by $`t\vec{v}`$*

(Boxed:) $`\boxed{t\vec{v} = \dfrac{\vec{u}\cdot\vec{v}}{\vec{v}\cdot\vec{v}}\,\vec{v}}`$ **Projection of $`\vec{u}`$ along $`\vec{v}`$.**

**Q:** What is the matrix that projects any vector in $`\mathbb{R}^n`$ onto the vector $`\vec{v}`$?

```math
\begin{aligned}
t\vec{v} &= \frac{\vec{u}\cdot\vec{v}}{\vec{v}\cdot\vec{v}}\,\vec{v} \\
&= \frac{v^\top u\,\vec{v}}{v^\top v} = v\left(\frac{v^\top u}{v^\top v}\right) = \left(\frac{vv^\top}{v^\top v}\right)\vec{u}
\end{aligned}
```

(The matrix $`\dfrac{vv^\top}{v^\top v}`$ is marked with an arrow and underlined; $`\vec{u}`$ is double-underlined with $`\vec{x}`$ written above it, i.e. it can be any vector $`\vec{x}`$.)

## Page 80

Look at $`v^\top v = \sum_{i=1}^{n} v_i^2 = k`$ **scalar**. (Denominator)

$`vv^\top = n \times n`$ matrix $`\qquad \vec{v} = \begin{pmatrix}v_1\\ \vdots\\ v_n\end{pmatrix}^{n\times 1},\quad v^\top \Rightarrow (v_1 \dots v_n)^{1\times n}`$

$`\left[\dfrac{vv^\top}{v^\top v}\right]^{n\times n}`$ projects any vector in $`\mathbb{R}^n`$ onto the vector $`\vec{v}`$.

```math
\vec{v} = \begin{bmatrix}1\\0\end{bmatrix} \Rightarrow \frac{vv^\top}{v^\top v} = \begin{bmatrix}1&0\\0&0\end{bmatrix}
```

(In purple:) *Check if $`\dfrac{vv^\top}{v^\top v}`$ is Symmetric & idempotent.*

```math
\left(\frac{vv^\top}{v^\top v}\right)^\top = \frac{(v^\top)^\top v^\top}{v^\top v} = \frac{vv^\top}{v^\top v} \Rightarrow \text{Symm.}
```

## Page 81

```math
P^2 = P \Rightarrow \frac{vv^\top}{v^\top v}\cdot\frac{vv^\top}{v^\top v} = \frac{v\,(v^\top v)\,v^\top}{(v^\top v)(v^\top v)} = \frac{vv^\top}{v^\top v} = P.
```

(The middle $`(v^\top v)`$ in the numerator is cancelled against one $`(v^\top v)`$ in the denominator; the result $`\frac{vv^\top}{v^\top v}`$ is circled.)

$`y = X\beta \qquad \beta = \begin{pmatrix}m\\c\end{pmatrix}`$ or $`\begin{pmatrix}c\\m\end{pmatrix}`$

```math
\beta = \underbrace{(X^\top X)^{-1}}_{\text{Pseudoinverse.}} X^\top y
```

(Right side, underlined:) $`v \cdot (v^\top v)^{-1} v^\top`$

[CHECK: the pseudo-inverse is the whole matrix $`(X^\top X)^{-1}X^\top`$ (the Moore–Penrose inverse $`X^+`$ when $`X`$ has independent columns), not just $`(X^\top X)^{-1}`$. The note $`v(v^\top v)^{-1}v^\top`$ is the same projection matrix as $`\frac{vv^\top}{v^\top v}`$, written so that it generalises to $`X(X^\top X)^{-1}X^\top`$.]

**eigenvalues & eigenvectors** (next topic)

---

## Page 82

**14.10.2026.**

**Ex 1:** *Find the matrix $`P`$ that projects every vector in the direction of $`\vec{u} = \begin{pmatrix}3\\4\\5\end{pmatrix}`$.*

**Soln:**

```math
P = \frac{uu^\top}{u^\top u} = \frac{\begin{pmatrix}3\\4\\5\end{pmatrix}\begin{pmatrix}3&4&5\end{pmatrix}}{\begin{pmatrix}3&4&5\end{pmatrix}\begin{pmatrix}3\\4\\5\end{pmatrix}}
= \frac{\begin{pmatrix}9&12&15\\12&16&20\\15&20&25\end{pmatrix}}{50}
```

(In green:)

```math
P \Rightarrow \frac{1}{50}\begin{pmatrix}9&12&15\\12&16&20\\15&20&25\end{pmatrix}
```

## Page 83

```math
M(M(M\vec{x})) = \lambda(\lambda(\lambda\vec{x}))
```

```math
M\vec{x} = \lambda\vec{x} \qquad A^{n\times n}\vec{x} = \lambda\vec{x}
```

(Right side:) $`\dfrac{d}{dx}e^{ax} = ae^{ax}.`$ $`\qquad e^{ax} \to \boxed{\tfrac{d}{dx}} \to ae^{ax} \qquad x^2 \to \boxed{\tfrac{d}{dx}} \to 2x`$

$`A = \begin{bmatrix}2&1\\1&2\end{bmatrix}, \quad \vec{x} = \begin{bmatrix}x_1\\x_2\end{bmatrix}, \quad A\vec{x}: \quad \begin{bmatrix}2&1\\1&2\end{bmatrix}\begin{bmatrix}x_1\\x_2\end{bmatrix}`$

(Colour-coded list of test vectors, right:) $`\vec{x} = \begin{pmatrix}1\\0\end{pmatrix}`$ (red), $`\begin{pmatrix}0\\1\end{pmatrix}`$ (yellow), $`\begin{pmatrix}1\\2\end{pmatrix}`$ (purple), $`\begin{pmatrix}1\\1\end{pmatrix}`$ (green), $`\begin{pmatrix}1\\-1\end{pmatrix}`$ (blue); the first three are marked with arrows.

*[Figure: axes $`x_1`$ (0–6) and $`x_2`$ (0–5). Each test vector is drawn with its image under $`A`$: red $`(1,0) \to (2,1)`$; yellow $`(0,1) \to (1,2)`$ (purple arrow); purple $`(1,2) \to (4,5)`$; green $`(1,1) \to (3,3)`$, labelled "$`3\begin{pmatrix}1\\1\end{pmatrix}`$"; blue $`(1,-1) \to (1,-1)`$, labelled "$`1\begin{pmatrix}1\\-1\end{pmatrix}`$". All arrows ticked. Only $`(1,1)`$ and $`(1,-1)`$ keep their direction.]*

## Page 84

*For a linear Transf $`T`$, represented by $`A`$, mapping from $`\mathbb{R}^n`$ to $`\mathbb{R}^n`$, there may be some vectors who do not undergo direction change upon on the action of $`T`$ ($`A`$), but they get scaled.* Such vectors are called as **eigenvectors** & the scalar associated is called the **eigenvalue**.

(In purple:) **Mathematically** $`A\vec{x} = \lambda\vec{x} \qquad \vec{x}`$: eigenvector associated with the eigenval $`\lambda`$.

We want a non-zero vector $`\vec{x}`$ s.t

```math
\begin{aligned}
A\vec{x} &= \lambda\vec{x} \\
= A\vec{x} - \lambda\vec{x} &= \vec{0}
\end{aligned}
```

## Page 85

```math
\begin{aligned}
&A\vec{x} - \lambda I\vec{x} = \vec{0} \\
\Rightarrow\ &(A - \lambda I)\vec{x} = \vec{0} \\
\Rightarrow\ &\det(A - \lambda I) = 0 \;\rightarrow\; \text{Characteristic eqn. of } A.
\end{aligned}
```

(In blue, right:) *We want soln to homogeneous sys. of eqn $`(A - \lambda I)\vec{x} = \vec{0}`$*

$`\det(A - \lambda I) \Rightarrow`$ **Characteristic polynomial.**

(In purple:)

```math
A = \begin{bmatrix}2&1\\1&2\end{bmatrix} \qquad
A - \lambda I = \begin{bmatrix}2&1\\1&2\end{bmatrix} - \lambda\begin{bmatrix}1&0\\0&1\end{bmatrix}
```

```math
A - \lambda I = \begin{pmatrix}2-\lambda & 1\\ 1 & 2-\lambda\end{pmatrix}
```

```math
\det(A - \lambda I) = (2-\lambda)^2 - 1 = \lambda^2 - 4\lambda + 3 = 0. \qquad \lambda_1 = 3 \quad \lambda_2 = 1
```

(In green:) *Eigenvalues of $`A`$ are the roots of the characteristic equation.*

## Page 86

To find the eigenvector

```math
(A - 3I)\vec{x} = \vec{0} \;\Rightarrow\; \begin{pmatrix}2-3 & 1\\ 1 & 2-3\end{pmatrix}\begin{pmatrix}x_1\\x_2\end{pmatrix} = \begin{pmatrix}0\\0\end{pmatrix}
```

```math
\Rightarrow \begin{pmatrix}-1 & 1\\ 1 & -1\end{pmatrix}\begin{pmatrix}x_1\\x_2\end{pmatrix} = \begin{pmatrix}0\\0\end{pmatrix}
```

```math
\Rightarrow \begin{aligned} -x_1 + x_2 &= 0 \\ x_1 - x_2 &= 0 \end{aligned} \;\Rightarrow\; x_1 = x_2
```

If $`x_1 = k;\ x_2 = k.`$

```math
\text{ev} = \begin{pmatrix}k\\k\end{pmatrix} = \left\{ k\begin{pmatrix}1\\1\end{pmatrix} \right\}
```

(In green:) $`(A - 1I)\vec{x} = 0 \qquad \vec{x} = ? \qquad`$ **HW**

(In blue:) **Observe:** $`*`$ Product of the eigenvalues $`=`$ Det of $`A`$.
(In purple:) $`*`$ Sum of the eigenval $`=`$ Sum of diagonal elements of $`A`$ $`=`$ **TRACE** $`(A)`$.

## Page 87

(In yellow:) **Ex: 1.** $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix} \qquad \lambda_1 = 3,\ \begin{pmatrix}1\\1\end{pmatrix} \qquad \lambda_2 = 1,\ \begin{pmatrix}1\\-1\end{pmatrix}.`$

**Ex: 2** $`A = \begin{bmatrix}1&1\\0&1\end{bmatrix}`$ (**Shear**) $`\qquad \lambda_1 = 1\ \begin{pmatrix}1\\0\end{pmatrix}. \qquad \lambda_2 = 1\ \begin{pmatrix}1\\0\end{pmatrix}.`$

$`\lambda^2 - 2\lambda + 1 = 0 \quad (\lambda - 1)^2 \Rightarrow \lambda = 1, 1.`$

(In blue:) *Deficient because it has one eigenvector only.*

(In pink:) **Ex 3:** $`A = \begin{bmatrix}0&-1\\1&0\end{bmatrix} \qquad \lambda_1 = i \qquad \lambda_2 = -i`$
$`\qquad \lambda^2 + 1 = 0`$

(Purple label pointing at $`A`$:) Rot$`^n`$ by $`90^\circ`$ CCW

(In green:)

```math
\begin{bmatrix}0&-1\\1&0\end{bmatrix}\begin{bmatrix}1\\0\end{bmatrix} = \begin{bmatrix}0\\1\end{bmatrix}
\qquad
\begin{bmatrix}0&-1\\1&0\end{bmatrix}\begin{bmatrix}0\\1\end{bmatrix} = \begin{bmatrix}-1\\0\end{bmatrix}
```

(In purple:) *Rotation transform$`^n`$ in 2D do not have real eigenvect.*

## Page 88

**Can the Rotation transf in 3D have real eigenvector?**

```math
R_{\theta,xy} = \begin{bmatrix}\cos\theta & -\sin\theta & 0\\ \sin\theta & \cos\theta & 0\\ 0 & 0 & 1\end{bmatrix} \Rightarrow \text{ev} = \begin{pmatrix}0\\0\\1\end{pmatrix}
```

```math
R_{\theta,yz} = \begin{bmatrix}1 & 0 & 0\\ 0 & \cos\theta & -\sin\theta\\ 0 & \sin\theta & \cos\theta\end{bmatrix} \qquad \text{ev} = \begin{pmatrix}1\\0\\0\end{pmatrix}
```

```math
R_{\theta,xz} = \begin{bmatrix}\cos\theta & 0 & -\sin\theta\\ 0 & 1 & 0\\ \sin\theta & 0 & \cos\theta\end{bmatrix} \qquad \text{ev} = \begin{pmatrix}0\\1\\0\end{pmatrix}.
```

(In green:) **Degree of Char eqn:** Cubic eqn $`\rightarrow`$ *Guaranteed to have atleast one real root & hence at least one real eigenvector*

## Page 89

(All in green.) **$`9\times 9`$ Sudoku**

*[Figure: a large $`9\times 9`$ matrix (entries $`1 \dots 9`$ along the top row, the other rows drawn as lines) multiplied by a $`9\times 1`$ column of ones; the result is a column of $`45`$s, written as $`= 45`$ times a $`9\times 1`$ column of ones. So the all-ones vector is an eigenvector of a solved Sudoku grid with eigenvalue $`45`$.]*

$`x_1 + x_2 + x_3 = x_1(1) + x_2(1) + x_3(1)`$

---

## Page 90

**17.10.2026.**

Let $`A^{n\times n}`$ matrix with $`\lambda_1, \lambda_2 \dots \lambda_n`$ ($`n`$ eigenval) and

```math
\vec{u}_1 = \begin{pmatrix}u_{11}\\u_{21}\\ \vdots\\ u_{n1}\end{pmatrix} \quad \dots \quad \vec{u}_n = \begin{pmatrix}u_{1n}\\u_{2n}\\ \vdots\\ u_{nn}\end{pmatrix}
```

(In green:) *be the corresponding eigenvectors.* $`\quad Au_1 = \lambda_1 u_1,\ Au_2 = \lambda_2 u_2 \ \dots\ Au_n = \lambda_n u_n`$

Construct

```math
P = \begin{bmatrix}u_1 & u_2 & \dots & u_n\end{bmatrix} \Rightarrow P = \begin{bmatrix}u_{11} & u_{12} & \dots & u_{1n}\\ \vdots & \vdots & & \vdots\\ u_{n1} & u_{n2} & & u_{nn}\end{bmatrix}^{n\times n}
```

```math
\begin{aligned}
AP = A\begin{bmatrix}u_1 & u_2 & \dots & u_n\end{bmatrix} &= \begin{bmatrix}\lambda_1u_1 & \lambda_2u_2 & \dots & \lambda_nu_n\end{bmatrix} \\
&= \begin{bmatrix}u_1 & u_2 & \dots & u_n\end{bmatrix}\begin{bmatrix}\lambda_1 & 0 & 0 \dots & 0\\ 0 & \lambda_2 & & \\ 0 & & \lambda_3 & \\ 0 & 0 & 0 & \lambda_n\end{bmatrix}
\end{aligned}
```

$`AP = PD.`$

```math
\Rightarrow P^{-1}AP = (\underbrace{P^{-1}P}_{I})D \Rightarrow P^{-1}AP = D \Rightarrow \boxed{D = P^{-1}AP}
```

(In red, under the box:) **Diagonaliz$`^n`$ of $`A`$.**

(In orange:)

```math
\begin{aligned}
AP &= PD \\
\Rightarrow A\underbrace{PP^{-1}}_{} &= PDP^{-1} \Rightarrow \boxed{A = PDP^{-1}}
\end{aligned}
```

[CHECK: $`P^{-1}`$ exists only if the $`n`$ eigenvectors are linearly independent. The shear $`\begin{bmatrix}1&1\\0&1\end{bmatrix}`$ (p. 87) has only one independent eigenvector, so it cannot be diagonalized this way.]

## Page 91

```math
\begin{aligned}
A &= PDP^{-1} \\
\Rightarrow A^2 &= A\cdot A = PDP^{-1}PDP^{-1} = PD^2P^{-1} \\
A^3 &= PD^2P^{-1}PDP^{-1} = PD^3P^{-1}
\end{aligned}
```

(Boxed, orange:) $`\Rightarrow \boxed{A^n = PD^nP^{-1}}`$

(In orange:) *$`D`$: Diagonal elements are eigenval. All other elements are 0.*

(In green:)

```math
A^{-1} = (PDP^{-1})^{-1} = (P^{-1})^{-1}D^{-1}(P)^{-1}
```

$`\boxed{A^{-1} = PD^{-1}P^{-1}}`$ **Inverse of a matrix**

[CHECK: $`D^{-1}`$ (and so $`A^{-1}`$) exists only if no eigenvalue is $`0`$.]

(In orange:) **Diagonalization of $`A \Rightarrow`$ Decorrelation of features.** *How?*

## Page 92

**17.10.2026.**

(In yellow:) $`*`$ Find the matrix that projects every vector in 2D onto the vector a) $`\vec{u} = \begin{pmatrix}1\\0\end{pmatrix}`$ b) $`\vec{v} = \begin{pmatrix}1\\1\end{pmatrix}`$.

a) $`\rightarrow \begin{pmatrix}1&0\\0&0\end{pmatrix}`$ (green) $`\qquad`$ b) $`\rightarrow \dfrac{\begin{pmatrix}1&1\\1&1\end{pmatrix}}{2}`$ (red)

(In purple:) $`*`$ **Real Symmetric Matrices.**

A matrix $`A`$ is symmetric if $`A^\top = A`$.

Ex: $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix} \Rightarrow`$ RSM, eigenvalues: 3, 1

$`A^2 = A\cdot A = A^\top A`$

(In orange:) Ex: $`A = \begin{bmatrix}1&0\\0&0\end{bmatrix} \Rightarrow`$ RSM. ; eigenvalues: 1, 0.
*Projection Matrix onto $`\begin{pmatrix}1\\0\end{pmatrix} \Rightarrow x_1`$-axis.*

## Page 93

Ex: $`A = \begin{bmatrix}0&-1\\1&0\end{bmatrix}`$ Not a Symm matrix; eigval: $`\pm i`$.

(In blue:) $`*`$ *The eigenvalues of a real symmetric matrix are* **ALWAYS REAL** (red).

| | |
|---|---|
| $`*\ A = \begin{bmatrix}2&1\\1&2\end{bmatrix} \quad \lambda_1 = 3 \quad \lambda_2 = 1`$ | $`A = \begin{bmatrix}1&0\\0&0\end{bmatrix} \quad \lambda_1 = 1,\ \lambda_2 = 0`$ |
| $`\lambda_1 = 3 \Rightarrow`$ evector $`\vec{u}`$: $`\begin{pmatrix}1\\1\end{pmatrix}`$ | $`\lambda_1 = 1 \quad \vec{u}`$ (evec1) $`= \begin{pmatrix}1\\0\end{pmatrix}`$ |
| $`\lambda_2 = 1 \Rightarrow`$ evector $`\vec{v}`$: $`\begin{pmatrix}1\\-1\end{pmatrix}`$ | $`\lambda_2 = 0 \quad \vec{v}`$ (eigvect2) $`= \begin{bmatrix}0\\1\end{bmatrix}`$ |
| $`\vec{u}\cdot\vec{v} = 0`$ | $`\vec{u}\cdot\vec{v} = 0`$ |

(Boxed, green:) *The eigenvectors corresponding to distinct eigenvalues of a RSM are always* **ORTHOGONAL** *to each other.*

## Page 94

$`*`$ **Proof:** $`A^{2\times 2}`$ RSM with eigenvals $`\lambda_1 \ne \lambda_2`$, and their respective eigenvectors are $`\vec{u}`$ & $`\vec{v}`$. $`\quad A^\top = A.`$

$`A\vec{u} = \lambda_1\vec{u} \qquad A\vec{v} = \lambda_2\vec{v}. \qquad\qquad (AB)^\top = (B^\top A^\top)`$

(In purple:) $`A\vec{u} = \lambda_1\vec{u} \quad \rightarrow (1)`$
*Take dot product with $`\vec{v}`$ on both sides*

$`\vec{v}\cdot(A\vec{u}) = \vec{v}\cdot(\lambda_1\vec{u}) \qquad\qquad \vec{x}\cdot\vec{y} = x^\top y = y^\top x`$

```math
\begin{aligned}
\Rightarrow\ v^\top(A\vec{u}) &= v^\top\lambda_1\vec{u} \\
\Rightarrow\ v^\top A^\top\vec{u} &= \lambda_1 v^\top u. && (\text{Since } A^\top = A). \\
= (Av)^\top\vec{u} &= \lambda_1 v^\top u. && (\because v^\top A^\top = (Av)^\top). \\
(\lambda_2 v)^\top u &= \lambda_1 v^\top u. && (\because A\vec{v} = \lambda_2\vec{v}) \\
= \lambda_2(v^\top u) &= \lambda_1(v^\top u).
\end{aligned}
```

(The last two lines are in red.)

## Page 95

```math
\begin{aligned}
\Rightarrow\ (\lambda_2 - \lambda_1)(v^\top u) &= 0 \qquad (\text{Scalar}) \\
(\lambda_2 \ne \lambda_1) \Rightarrow v^\top u = 0 &= \vec{v}\cdot\vec{u} = 0 \Rightarrow \vec{v}\ \&\ \vec{u} \text{ are orthogonal.}
\end{aligned}
```

$`*`$ Let $`A`$ be a real symmetric matrix of size 2

$`A`$: $`2\times 2`$ RSM. Let $`\vec{x} = \begin{pmatrix}x_1\\x_2\end{pmatrix} \qquad A = \begin{bmatrix}a&b\\b&c\end{bmatrix}`$

**Quadratic form** $`\rightarrow x^\top Ax \Rightarrow`$

```math
(x_1\ \ x_2)\begin{pmatrix}a&b\\b&c\end{pmatrix}\begin{pmatrix}x_1\\x_2\end{pmatrix} = ax_1^2 + 2bx_1x_2 + cx_2^2 \;\rightarrow
```

Suppose $`\lambda_1`$ & $`\lambda_2`$ (eigenval) of $`A`$ are both positive:

Look at $`x^\top Ax`$

## Page 96

| $`\lambda_1`$ | $`\lambda_2`$ | RSM. |
|---|---|---|
| $`+`$ | $`+`$ | (yellow) **Positive definite** $`\Rightarrow x^\top Ax > 0`$ forall $`x_1, x_2`$ |
| $`+`$ | $`-`$ | (blue, brace over these two rows) **Matrix is indefinite.** |
| $`-`$ | $`+`$ | |
| $`-`$ | $`-`$ | (yellow) **Negative definite** $`\Rightarrow x^\top Ax < 0`$ for all $`x_1, x_2`$ |
| $`0`$ | $`>0`$ | (blue, brace over these two rows) $`\lambda_i \ge 0 \Rightarrow`$ **Positive Semidefinite.** |
| $`>0`$ | $`0`$ | |
| $`0`$ | $`<0`$ | (red, brace over these two rows) $`\lambda_i \le 0 \Rightarrow`$ **Negative Semidefinite.** |
| $`<0`$ | $`0`$ | |

[CHECK: "for all $`x_1, x_2`$" should be "for all $`\vec{x} \ne \vec{0}`$": at $`\vec{x} = \vec{0}`$, $`x^\top Ax = 0`$.]

$`*`$ Let $`A`$ be a RSM of $`2\times 2`$ size, let $`(\lambda_1, \vec{u})`$ and $`(\lambda_2, \vec{v})`$ be the (eigenvalue, eigenvector pair) & $`\lambda_1 \ne \lambda_2`$ (Distinct eigen values).

(In purple:) **Q:** Let $`A\vec{x} = \vec{b}, \quad A = 2\times 2`$ RSM, $`\vec{x} = \begin{pmatrix}x_1\\x_2\end{pmatrix} \quad \vec{b} = \begin{pmatrix}b_1\\b_2\end{pmatrix}`$

(In orange:) *How does $`A`$ transform $`\vec{x}`$ to $`\vec{b}`$?* (or)

## Page 97

(In green:) *What is the effect of $`A`$ on $`\vec{x}`$ that results in $`\vec{b}`$?*

Ex: $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix} \qquad \vec{x} = \begin{pmatrix}2\\3\end{pmatrix}`$

```math
A\vec{x} = \begin{pmatrix}2&1\\1&2\end{pmatrix}\begin{pmatrix}2\\3\end{pmatrix} = \begin{pmatrix}7\\8\end{pmatrix}
```

**Q:** What did $`A`$ do to $`\begin{pmatrix}2\\3\end{pmatrix}`$ that resulted in $`\begin{pmatrix}7\\8\end{pmatrix}`$?

(In purple:) *We can express the RSM as* $`A = PDP^{-1}`$ $`\qquad P`$: Matrix with Eigenvectors of $`A`$.

---

## Page 98

**21.10.2026.**

$`*`$ Let $`A^{2\times 2}`$ be a real symmetric matrix with eigenvalues $`\lambda_1`$ and associated eigenvector $`\vec{u} = \begin{pmatrix}u_1\\u_2\end{pmatrix}`$ and $`\lambda_2`$ with $`\vec{v} = \begin{pmatrix}v_1\\v_2\end{pmatrix}`$ be the eigenvector. Let $`\lambda_1 \ne \lambda_2`$

(In green:) $`\Rightarrow`$ *Recall, the eig.vec. corresp. to distinct eigenval. of a RSM are orthogonal to each other.*

(In yellow:) Let $`P = \begin{bmatrix}u_1 & v_1\\ u_2 & v_2\end{bmatrix} \Rightarrow`$ *Col. of $`P`$ are the eigenvectors of $`A`$.*

```math
\Rightarrow P^\top P: \begin{bmatrix}u_1 & u_2\\ v_1 & v_2\end{bmatrix}\begin{bmatrix}u_1 & v_1\\ u_2 & v_2\end{bmatrix} = \begin{bmatrix}u_1^2 + u_2^2 & u_1v_1 + u_2v_2\\ u_1v_1 + u_2v_2 & v_1^2 + v_2^2\end{bmatrix}
```

## Page 99

```math
= \begin{bmatrix}\|\vec{u}\|^2 & \vec{u}\cdot\vec{v}\\ \vec{u}\cdot\vec{v} & \|\vec{v}\|^2\end{bmatrix}
= \begin{bmatrix}\|u\|^2 & 0\\ 0 & \|v\|^2\end{bmatrix}
```

*[Figure, right: axes with $`\vec{u} = \begin{pmatrix}u_1\\u_2\end{pmatrix}`$ drawn in white, its length marked $`\sqrt{u_1^2 + u_2^2}`$ along it and its components $`u_1`$, $`u_2`$ marked on the axes; $`\vec{v} = \begin{pmatrix}v_1\\v_2\end{pmatrix}`$ in purple at a smaller angle, with $`v_1`$ marked along the $`x`$-axis, $`v_2`$ as the vertical drop, and its length labelled $`\sqrt{v_1^2 + v_1^2}`$.]*

[CHECK: the length of $`\vec{v}`$ is $`\sqrt{v_1^2 + v_2^2}`$, not $`\sqrt{v_1^2 + v_1^2}`$.]

(In yellow:) *Scaling by the lengths of $`\vec{u}`$ & $`\vec{v}`$, we get unit vectors*

```math
P^\top P. \Rightarrow \begin{bmatrix}1 & 0\\ 0 & 1\end{bmatrix} = I
```

(In green:) $`\Rightarrow`$ *Since $`P`$ is an orthogonal matrix with columns as the orthogonal eigenvectors of RSM $`A`$, with distinct eigenvalues.* (Refer Lect. 2 or 3.)

We have $`P^{-1} = P^\top \Rightarrow P^\top P = I.`$

## Page 100

Let $`\vec{x} = \begin{pmatrix}x_1\\x_2\end{pmatrix}`$. We want to study the effect of $`A`$ on $`\vec{x}`$, where $`A`$ is RSM with distinct eigenvalues

```math
A = \begin{bmatrix}a_{11} & a_{12}\\ a_{12} & a_{22}\end{bmatrix}
```

(In pink:)

```math
\begin{aligned}
A\vec{x} &= PDP^{-1}\vec{x} \qquad P = \begin{bmatrix}u_1 & v_1\\ u_2 & v_2\end{bmatrix} \quad D = \begin{bmatrix}\lambda_1 & 0\\ 0 & \lambda_2\end{bmatrix} \\
&= PDP^\top\vec{x} \qquad (\text{RSM}, \lambda_1 \ne \lambda_2,\ u \perp v,\ P^{-1} = P^\top). \quad P^{-1}: \text{Inv. of } P. \\
&= \begin{bmatrix}u_1 & v_1\\ u_2 & v_2\end{bmatrix}\begin{bmatrix}\lambda_1 & 0\\ 0 & \lambda_2\end{bmatrix}\begin{bmatrix}u_1 & u_2\\ v_1 & v_2\end{bmatrix}\begin{bmatrix}x_1\\x_2\end{bmatrix} \\
\Rightarrow\ &\begin{bmatrix}\vec{u} & \vec{v}\end{bmatrix}\begin{bmatrix}\lambda_1 & 0\\ 0 & \lambda_2\end{bmatrix}\begin{bmatrix}u^\top\\ v^\top\end{bmatrix}\vec{x}
\end{aligned}
```

## Page 101

```math
\begin{aligned}
\Rightarrow\ &\begin{bmatrix}\vec{u} & \vec{v}\end{bmatrix}\begin{bmatrix}\lambda_1 & 0\\ 0 & \lambda_2\end{bmatrix}\begin{bmatrix}u^\top x\\ v^\top x\end{bmatrix} \\
\Rightarrow\ &\begin{bmatrix}\vec{u} & \vec{v}\end{bmatrix}\begin{bmatrix}\lambda_1 u^\top x\\ \lambda_2 v^\top x\end{bmatrix} \\
\Rightarrow\ &\vec{u}\,\lambda_1 u^\top\vec{x} + \vec{v}\,\lambda_2 v^\top\vec{x} \\
A\vec{x} &= \lambda_1 uu^\top\vec{x} + \lambda_2 vv^\top\vec{x}. \\
&= (\lambda_1 uu^\top + \lambda_2 vv^\top)\,\vec{x} \\
&= \left(\lambda_1 \frac{uu^\top}{1} + \lambda_2 \frac{vv^\top}{1}\right)\vec{x} \\
A\vec{x} &= \left(\lambda_1 \frac{uu^\top}{u^\top u} + \lambda_2 \frac{vv^\top}{v^\top v}\right)\vec{x} \\
A^{2\times 2} &= \lambda_1 \frac{uu^\top}{u^\top u} + \lambda_2 \frac{vv^\top}{v^\top v}.
\end{aligned}
```

(Right side, in purple:) $`u = \begin{pmatrix}u_1\\u_2\end{pmatrix}^{2\times 1}`$

## Page 102

*EFFECT of a RSM with distinct eigenvalues on a vector is to project the vector onto orthogonal directions and scale them.*

(In green:) *The action of the RSM $`A`$ with distinct eigenvalues can be interpreted as l.c. of projections onto orthogonal eigenvectors.*

Eg: $`I\vec{x} = \begin{bmatrix}1&0\\0&1\end{bmatrix}\begin{bmatrix}x_1\\x_2\end{bmatrix} = \begin{bmatrix}x_1\\x_2\end{bmatrix}`$

(Boxed:) **Algebraic Multiplicity (AM) of an eigenvalue:** The no. of times an eigenvalue repeats.

## Page 103

(Boxed:) **Geometric Multiplicity (GM):** The number of eigenvec. associated with a specific eigenvalue.

Ex: $`A = \begin{bmatrix}2&1\\1&2\end{bmatrix}: \qquad \lambda_1 = 3,\ \text{AM}(3) = 1 \qquad \lambda_2 = 1.\ \text{AM}(\lambda_2) = 1.`$

$`\qquad \text{ev}_1 = \begin{pmatrix}1\\1\end{pmatrix},\ \text{GM} = 1 \qquad \text{ev}_2 = \begin{pmatrix}1\\-1\end{pmatrix},\ \text{GM} = 1.`$

(In yellow:) Ex: $`A = \begin{bmatrix}1&1\\0&1\end{bmatrix} \qquad \lambda_1 = 1 = \lambda_2 = 1 \Rightarrow \text{AM}(\lambda_1 = 1) = 2.`$

$`\qquad \text{ev}_1: \begin{bmatrix}1\\0\end{bmatrix} \Rightarrow \text{GM}\left[\begin{pmatrix}1\\0\end{pmatrix}\right] = 1.`$

(Boxed:) $`\boxed{\text{GM} \le \text{AM}.}`$ (In red:) *Geometric Multiplicity is atmost equal to AM.*

[CHECK: "number of eigenvec." means the number of *linearly independent* eigenvectors, i.e. the dimension of the eigenspace $`N(A - \lambda I)`$. Also GM is a property of the eigenvalue, so "$`\text{GM}[(1,0)^\top]`$" means $`\text{GM}(\lambda = 1) = 1`$.]

---

## Page 104

**24.10.2026.**

$`A^{m\times n} \qquad \mathbb{R}^n`$ (red) $`\quad m \ne n`$ (may be $`= n`$). $`\qquad \mathbb{R}^m`$ (cyan)

(Green, written over the yellow:) $`A^{m\times n}x^{n\times 1} = b^{m\times 1}`$ $`\qquad`$ (blue, below:) $`c^{n\times 1} \Leftarrow A^\top y^{m\times 1}.`$

*[Figure: the four fundamental subspaces. Left ($`\mathbb{R}^n`$): a green box "$`R_{A^\top}`$, Rowsp($`A`$), colsp($`A^\top`$)" and, at right angles to it (corner mark), a purple box "$`N_A`$. $`\vec{x}`$: $`A\vec{x} = \vec{0}`$"; a cyan vector $`\vec{x}`$ leaves the corner between them. Right ($`\mathbb{R}^m`$): a pink box "$`R_A`$, colsp($`A`$)" and, at right angles to it, a yellow box "$`N_{A^\top}`$, $`\vec{y}`$: $`A^\top\vec{y} = \vec{0}`$"; a red vector $`\vec{y}`$ leaves the corner between them. White arrows: $`A\vec{x} = \vec{b}`$ from $`\vec{x}`$ into colsp($`A`$); $`A\vec{x} = \vec{0} \in \mathbb{R}^m`$ from $`N_A`$ to the origin of $`\mathbb{R}^m`$. Blue arrows: from $`\vec{y}`$ back into $`R_{A^\top}`$ (labelled $`c \Leftarrow A^\top y`$ at the top); $`A^\top\vec{y} = \vec{0} \in \mathbb{R}^n`$ from $`N_{A^\top}`$ to the origin of $`\mathbb{R}^n`$.]*

## Page 105

$`\mathbb{R}^k`$ is equipped with dot product/innerproduct.

*[Figure: a parallelogram (plane) labelled $`\mathbb{R}^k`$ containing two touching ovals: "$`W`$" with a vector $`\vec{w}`$, and (green) "$`S`$" with vectors $`\vec{u}, \vec{v}`$.]*

(Right:) $`W`$ is a subspace of $`\mathbb{R}^k`$. Dim of $`W = d`$.
Ex: $`\mathbb{R}^k = \mathbb{R}^3`$. $`W`$: plane thro' origin in $`\mathbb{R}^3 \Rightarrow W`$ is a 2D SS. of $`\mathbb{R}^3`$

(In green:) **$`S`$:** *Collection of all vectors in $`\mathbb{R}^k`$ s.t these vectors are orthogonal to every vector in $`W`$.*

Can $`S`$ be a vector subspace?

(In orange:) Is $`S`$ nonempty? $`0^{k\times 1}`$ is orthogonal to every vector in $`W`$. **YES!**

Is $`S`$ closed under vector addition? **YES.**

(In yellow:) Let $`\vec{u}\ \&\ \vec{v} \in S`$. Let $`\vec{w} \in W`$.

```math
\begin{aligned}
\vec{u}\cdot\vec{w} &= 0 \\
\vec{v}\cdot\vec{w} &= 0
\end{aligned}
\;\Rightarrow\; (\vec{u}+\vec{v})\cdot\vec{w} = \vec{u}\cdot\vec{w} + \vec{v}\cdot\vec{w} = 0 \;\Rightarrow\; (\vec{u}+\vec{v}) \in S
```

## Page 106

(In blue:) Is $`S`$ closed under scalar multiplic$`^n`$?

$`\Rightarrow \vec{u}\cdot\vec{w} = 0 \qquad`$ *We need to prove for some real value $`\alpha`$, $`(\alpha\vec{u})\cdot\vec{w} = 0.`$*

```math
= \alpha\vec{u}\cdot\vec{w} = \vec{u}\cdot\alpha\vec{w} = \alpha(\vec{u}\cdot\vec{w}) = \alpha(0) = 0
```

$`\Rightarrow \alpha\vec{u} \in S.`$

$`\Rightarrow S`$ is non empty, Closed under VA, SM.
$`\quad\therefore S`$ is a vector subspace of $`V = \mathbb{R}^k.`$

**The set $`S`$ is called the orthogonal complement subspace of $`W`$, denoted by $`W^\perp`$**

Ex: $`\mathbb{R}^k = \mathbb{R}^2 \qquad W = \left\{x_1\begin{pmatrix}1\\0\end{pmatrix}\right\}`$ & $`W^\perp = \left\{x_2\begin{pmatrix}0\\1\end{pmatrix}\right\}`$

$`\qquad W = \mathbb{R}^2 \qquad W^\perp = \left\{\begin{pmatrix}0\\0\end{pmatrix}\right\}.`$

[CHECK: closure must hold for *every* real $`\alpha`$, not "some" real value; the working shown does prove it for every $`\alpha`$.]

## Page 107

```math
\mathbb{R}^k = \mathbb{R}^3 \qquad W = \Big\{\overbrace{x_1\begin{pmatrix}1\\0\\0\end{pmatrix} + x_2\begin{pmatrix}0\\1\\0\end{pmatrix}}^{2}\Big\} \qquad W^\perp = \Big\{\overbrace{x_3\begin{pmatrix}0\\0\\1\end{pmatrix}}^{1}\Big\}.
```

$`W = x_2x_3`$ plane $`\qquad W^\perp: x_1`$-axis
$`W = x_1x_3`$ plane $`\qquad W^\perp: x_2`$ axis

(Arrows link each pair to:) $`\dim W = 2,\ \dim W^\perp = 1`$ (green); $`\dim W = 2,\ \dim W^\perp = 1`$ (blue).

(In orange:) *If $`V`$ is a VS of dim '$`n`$' and $`W`$ is a $`d`$-dim. subspace of $`V`$, then*

```math
\begin{aligned}
\dim(V) &= \dim(W) + \dim(W^\perp) \\
n &= d + \dim(W^\perp)
\end{aligned}
```

```math
\Rightarrow \boxed{\dim(W^\perp) = n - d}
```

## Page 108

Consider the 4 f.s.s of $`A^{m\times n}`$, real.

$`N_A,\ R_{A^\top} \subseteq \mathbb{R}^n \qquad\qquad N_{A^\top},\ R_A \subseteq \mathbb{R}^m.`$

(In blue:) For $`\vec{x} \in N_A,\ A\vec{x} = \vec{0}`$

For $`\vec{x} \in N_A`$ and any $`\vec{y} \in \mathbb{R}^m`$

```math
\begin{aligned}
&\vec{y}\cdot(A\vec{x}) = 0 && \vec{u}\cdot\vec{v} = v^\top u. \\
\Rightarrow\ &(Ax)^\top y = 0 && (\because \vec{u}\cdot\vec{v} = \vec{v}^\top\vec{u}) \\
\Rightarrow\ &x^\top A^\top y = 0 && \text{for all } \vec{x} \in N_A\ \&\ \vec{y} \in \mathbb{R}^m. \\
=\ &\vec{x}\cdot(A^\top y) = 0 && \text{for all } \vec{x} \in N_A\ \&\ \vec{y} \in \mathbb{R}^m.
\end{aligned}
```

(In green:)

```math
\Rightarrow N_A \perp R_{A^\top} \;\Rightarrow\; R_{A^\top} = N_A^\perp, \qquad N_A = R_{A^\top}^\perp
```

[CHECK: $`N_A \perp R_{A^\top}`$ only gives $`R_{A^\top} \subseteq N_A^\perp`$; equality also needs the dimension count $`\dim R_{A^\top} + \dim N_A = r + (n - r) = n`$ (p. 107).]

## Page 109

$`Ax = b \qquad x \in \mathbb{R}^n, \quad b \in \mathbb{R}^m.`$

*[Figure: the four-subspace diagram of p. 104 redrawn ($`\mathbb{R}^n`$ left, $`\mathbb{R}^m`$ right, $`A^{m\times n}x^{n\times 1} = b^{m\times 1}`$ and $`c^{n\times 1} \Leftarrow A^\top y^{m\times 1}`$ at the top), now with "$`A\vec{x} = \vec{b}`$" circled and the colsp($`A`$) box hatched. In $`\mathbb{R}^m`$ an orange vector $`\vec{b}`$ is drawn from the corner, with dashed lines dropping it onto colsp($`A`$) (arrow to $`R_A`$) and onto $`N_{A^\top}`$; a red $`\vec{y}`$ is also drawn. Purple notes: a column-space vector $`\begin{pmatrix}x_1\\x_2\\2x_1 + x_2\end{pmatrix}`$ (the column space of $`A=\begin{bmatrix}1&0\\0&1\\2&1\end{bmatrix}`$ from p. 110), and the example $`\mathbb{R}^3: \begin{pmatrix}1\\1\\2\end{pmatrix}`$. Orange inset: $`\begin{pmatrix}2\\3\end{pmatrix}`$ split into its components $`\begin{pmatrix}0\\3\end{pmatrix}`$ and $`\begin{pmatrix}2\\0\end{pmatrix}`$ along the axes.]*

*Similarly we can prove $`N_{A^\top}`$ & $`R_A`$ are orthog complements.*

## Page 110

(In blue:)

```math
A = \begin{bmatrix}1&0\\0&1\\2&1\end{bmatrix} \qquad \vec{x} = \begin{bmatrix}x_1\\x_2\end{bmatrix} \qquad \vec{b} = \begin{bmatrix}1\\1\\2\end{bmatrix}
```

Solve for $`x_1`$ & $`x_2`$.

```math
\left.\begin{aligned} x_1 &= 1 \\ x_2 &= 1 \\ 2x_1 + x_2 &= 2 \end{aligned}\right\} \text{ Inconsistent} \rightarrow \text{No Soln exits.}
```

(In yellow:)

```math
x_1\begin{bmatrix}1\\0\\2\end{bmatrix} + x_2\begin{bmatrix}0\\1\\1\end{bmatrix} = \begin{bmatrix}1\\1\\2\end{bmatrix}
```

(In purple:) *No $`(x_1, x_2)`$ satisfies the above. as $`\begin{pmatrix}1\\1\\2\end{pmatrix}`$ is not in the col. Sp($`A`$).*

## Page 111

However if we can find a vector that approximates the $`\begin{pmatrix}1\\1\\2\end{pmatrix}`$ vector in the col. Sp($`A`$), we can get a soln, as every vector in the col Sp($`A`$) is a l.c. of the cols of $`A`$.

(In orange:) *We project $`\vec{b}`$ onto the col. space of $`A`$ and we call that as $`\hat{b} \Rightarrow`$ We can find a soln to $`A\vec{x} = \hat{b}`$ s.t $`\|\vec{b} - \hat{b}\|^2`$ is minimum.*

---

## Page 112

**28.10.2026.**

(In yellow:) $`*\ \hat{b}`$: Projection of $`\vec{b}`$ onto the col. Sp($`A`$).

$`\qquad A\vec{x} = \vec{b} \qquad A^{m\times n}x^{n\times 1} = b^{m\times 1}.`$

If $`\vec{b}`$ is not in the colsp($`A`$), then $`A\vec{x} = \vec{b}`$ has no soln $`\Rightarrow`$ There exists no $`\vec{x} \in \mathbb{R}^n`$ which gets transformed to the $`\vec{b} \in \mathbb{R}^m`$

$`\qquad A\vec{x} = \vec{b}`$

(In blue:) *Since $`\vec{b} \notin`$ col sp($`A`$), we project $`\vec{b}`$ onto the colsp($`A`$) s.t $`\|\vec{b} - \hat{b}\|^2`$ is least. $`\hat{b}`$ orthogonal projection of $`\vec{b}`$ onto colsp($`A`$)*

## Page 113

Once we project $`\vec{b}`$ onto the col sp($`A`$),

$`\hat{b} = Ax^*`$

*[Figure: a parallelogram (plane) labelled "colsp($`A`$) $`= A\vec{y},\ \vec{y} \in \mathbb{R}^n`$" (green), with "$`A\vec{y}`$" written inside it. A blue vector $`\vec{b}`$ rises out of the plane (small red note by its tip: "It hovers", reading uncertain); a red vector $`\hat{b} = Ax^*`$ lies in the plane under it; the yellow dashed segment $`\vec{b} - \hat{b}`$ joins their tips, with a right-angle mark at the plane.]*

```math
\begin{aligned}
&(\vec{b} - \hat{b})\cdot A\vec{y} = 0 \\
=\ &(\vec{b} - A\vec{x}^*)\cdot A\vec{y} = 0 && \text{for all } \vec{y} \in \mathbb{R}^n \\
=\ &(Ay)^\top(\vec{b} - A\vec{x}^*) = 0 \\
=\ &y^\top A^\top(\vec{b} - A\vec{x}^*) = 0 \\
\Rightarrow\ &y^\top(A^\top\vec{b} - A^\top A\vec{x}^*) = 0. && \text{for all } \vec{y} \in \mathbb{R}^n
\end{aligned}
```

## Page 114

```math
\Rightarrow (A^\top\vec{b} - A^\top A\vec{x}^*)\cdot\vec{y} = 0 \qquad \text{for all } \vec{y} \in \mathbb{R}^n.
```

(In pink:) $`\Rightarrow (A^\top\vec{b} - A^\top A\vec{x}^*)`$ *is a vector orthogonal to all $`\vec{y} \in \mathbb{R}^n`$*

$`\Rightarrow`$ The only vector orthogonal to all the vectors in $`\mathbb{R}^n`$ is the $`\vec{0} \in \mathbb{R}^n`$.

(In green:)

```math
\begin{aligned}
\Rightarrow\ A^\top\vec{b} - A^\top A\vec{x}^* &= \vec{0} \\
\Rightarrow\ (A^\top A)\vec{x}^* &= A^\top b. \\
\Rightarrow\ (A^\top A)^{-1}(A^\top A)\vec{x}^* &= (A^\top A)^{-1}A^\top\vec{b}. \\
\Rightarrow\ I\vec{x}^* &= (A^\top A)^{-1}A^\top b
\end{aligned}
```

```math
\Rightarrow \boxed{\vec{x}^* = (A^\top A)^{-1}A^\top\vec{b}} \rightarrow \textbf{Least Squared Soln.}
```

## Page 115

(In green:) $`(A^\top A)`$ must be invertible.
$`\quad (A^\top A) \rightarrow`$ Size of $`A^\top A = n\times n`$ matrix.
$`\quad`$ For $`(A^\top A)`$ to be invertible, the rank of $`A^\top A = n.`$

$`\therefore`$ Rank of $`A = n \qquad A^{m\times n}`$ has rank $`= n`$
$`\qquad\qquad`$ ie., No. of l.i cols of $`A = n`$
$`\qquad\qquad`$ (In blue:) $`\Rightarrow A`$ must be a full rank matrix

(In blue:) $`(A^\top A)^{-1}A^\top`$ : **Pseudoinverse.**

(In yellow, right:) $`y = X\beta \qquad \beta = \begin{bmatrix}c\\m\end{bmatrix} \qquad \hat{\beta} = (X^\top X)^{-1}X^\top y.`$

[CHECK: precisely, $`A`$ must have full **column** rank ($`\operatorname{rank} A = n \le m`$); this works because $`\operatorname{rank}(A^\top A) = \operatorname{rank}(A)`$.]

## Page 116

$`(x, y) = (1, 1), (1, 2), (2, 3).`$ (In red:) *Find the line of best fit for the given data*

*[Figure: axes $`x`$ (0–4) and $`y`$ (0–3) with the three points plotted: $`(1,1)`$ (green), $`(1,2)`$ (purple), $`(2,3)`$ (red).]*

(Right:) *Linear regression & we need to find the intercept & slope.* $`\Downarrow`$ (red) **Model parameter**

We know that a Str. line eqn is given by $`y = c + mx`$

| | $`y`$ | $`x`$ | |
|---|---|---|---|
| $`y_1`$ | 1 | 1 | $`x_1`$ |
| $`y_2`$ | 2 | 1 | $`x_2`$ |
| $`y_3`$ | 3 | 2 | $`x_3`$ |

```math
\begin{aligned}
y_1 &= c + mx_1 &\Rightarrow\ 1 &= c + m(1) \\
y_2 &= c + mx_2 & 2 &= c + m(1) \\
y_3 &= c + mx_3 & 3 &= c + m(2)
\end{aligned}
```

## Page 117

```math
\underset{A}{\begin{bmatrix}1&1\\1&1\\1&2\end{bmatrix}}\ \underset{x^*}{\begin{bmatrix}c\\m\end{bmatrix}} = \underset{b}{\begin{bmatrix}1\\2\\3\end{bmatrix}}
```

The above sys. is inconsistent & hence has no soln. $`\therefore`$ We look for least squared soln. $`x^*`$.

$`\qquad x^* = (A^\top A)^{-1}A^\top b.`$

(In green:) *First check if $`(A^\top A)^{-1}`$ exists.* Rank of $`A = 2`$
$`\quad`$ Size of $`(A^\top A) = 2\times 2 \qquad`$ Rank of $`A^\top A = 2.`$
$`\quad\Rightarrow A^\top A`$ is invertible.

## Page 118

```math
A^\top A = \begin{bmatrix}1&1&1\\1&1&2\end{bmatrix}\begin{bmatrix}1&1\\1&1\\1&2\end{bmatrix} = \begin{bmatrix}3&4\\4&6\end{bmatrix}
```

```math
(A^\top A)^{-1} = \frac{1}{\det(A^\top A)}\operatorname{Adj}(A^\top A) = \frac{1}{2}\begin{bmatrix}6&-4\\-4&3\end{bmatrix}
```

(In yellow:)

```math
A^\top b: \begin{bmatrix}1&1&1\\1&1&2\end{bmatrix}\begin{bmatrix}1\\2\\3\end{bmatrix} = \begin{bmatrix}6\\9\end{bmatrix}
```

```math
\begin{bmatrix}c\\m\end{bmatrix} = (A^\top A)^{-1}A^\top b \Rightarrow \frac{1}{2}\begin{bmatrix}6&-4\\-4&3\end{bmatrix}\begin{bmatrix}6\\9\end{bmatrix} \Rightarrow \frac{1}{2}\begin{bmatrix}0\\3\end{bmatrix} = \begin{bmatrix}0\\3/2\end{bmatrix}
```

## Page 119

```math
\begin{aligned}
\Rightarrow \hat{y} &= c + mx \\
&= 0 + (3/2)\,x. \\
\hat{y} &= (3/2)\,x.
\end{aligned}
```

(In orange:) *Model parameters are $`(c, m) = (0, 3/2).`$*

(In green:) Given $`y = 1, 2, 3.`$ $`\quad`$ Estimated $`\hat{y}: 3/2\ \ 3/2\ \ 3.`$ $`\quad x = 1, 1, 2.`$

```math
e = y - \hat{y} = \begin{bmatrix}1\\2\\3\end{bmatrix} - \begin{bmatrix}3/2\\3/2\\3\end{bmatrix}
```

```math
e = \begin{bmatrix}-1/2\\1/2\\0\end{bmatrix} \Rightarrow \text{Find the squared length of the vector}
```

```math
\|e\|^2 = (1/2)^2 + (1/2)^2 + 0^2 \Rightarrow \boxed{1/2.}
```

(The $`1/2`$ is circled in purple, with an arrow pointing at it.)

## Page 120

(In yellow:) **obtained** $`(c, m) = (0, 3/2).`$ $`\qquad \hat{y} = c + mx.`$

$`(c_1, m_1) = (0, 0) \;=\; \hat{y} = 0 + 0(x) \qquad 0 + 0(1),\ 0 + 0(1),\ 0 + 0(2) \;\Rightarrow\; \begin{pmatrix}0\\0\\0\end{pmatrix}.`$

(In purple:)

```math
e = \vec{y} - \vec{\hat{y}} = \begin{pmatrix}1\\2\\3\end{pmatrix} - \begin{pmatrix}0\\0\\0\end{pmatrix}
```

```math
\|e\|^2 = 1^2 + 2^2 + 3^2 = 14.
```

(In yellow:)

```math
(c_2, m_2) = (1, 3). \Rightarrow \hat{y} = 1 + 3x.
```

$`\qquad \hat{y} = 1 + 3(1) = 4`$ at $`x = 1`$
$`\qquad\quad\ = 4`$ at $`x = 1`$
$`\qquad 1 + 3(2) = 7.`$ at $`x = 2.`$

## Page 121

(In yellow:)

```math
\vec{e} = y - \hat{y} \Rightarrow \begin{pmatrix}1\\2\\3\end{pmatrix} - \begin{pmatrix}4\\4\\7\end{pmatrix} = \begin{pmatrix}-3\\-2\\-4\end{pmatrix}
```

```math
\|\vec{e}\|^2 = 9 + 4 + 16 = 29
```

(In purple:)

```math
(c_3, m_3) = (-0.5, 1) \Rightarrow -0.5 + 1(x) = \hat{y}
```

$`\qquad (-0.5) + 1(1) = 0.5`$
$`\qquad (-0.5) + 1(1) = 0.5`$
$`\qquad (-0.5) + 1(2) = 1.5.`$

```math
\vec{e} = \begin{pmatrix}1\\2\\3\end{pmatrix} - \begin{pmatrix}0.5\\0.5\\1.5\end{pmatrix} = \begin{pmatrix}0.5\\1.5\\1.5\end{pmatrix} = \begin{pmatrix}1/2\\3/2\\3/2\end{pmatrix}
```

```math
\|\vec{e}\|^2 = \frac{1}{4} + \frac{9}{4} + \frac{9}{4} = \frac{19}{4} > 1/2.
```

## Page 122

(In purple:) **Ex2:**

```math
\underset{A}{\begin{bmatrix}1&1\\1&1\\1&1\end{bmatrix}}\ \underset{x\ (c,m)}{\begin{bmatrix}x_1\\x_2\end{bmatrix}} = \underset{y\ \ b}{\begin{bmatrix}1\\0\\0\end{bmatrix}}
```

(Under $`x`$, in yellow:) $`\begin{bmatrix}c\\m\end{bmatrix}`$

(Right:) $`\Rightarrow (x, y) = (1, 1), (1, 0), (1, 0)`$ **Inconsistent.**

Rank of $`A`$: 1. $`\qquad`$ Rank of $`(A^\top A) = 1`$
$`\qquad\qquad\qquad\qquad`$ Size of $`(A^\top A) = 2\times 2.`$
$`\qquad\qquad\qquad\qquad (A^\top A)`$ is not invertible.

(In red:) *Fit line of best fit for $`(x, y) = (1, 1), (1, 0), (1, 0)`$*

(In pink:) $`\Rightarrow x^* = (A^\top A)^{-1}A^\top b`$ *does not work as $`(A^\top A)`$ is not invertible*

(In yellow:)

```math
A^\top A = \begin{bmatrix}1&1&1\\1&1&1\end{bmatrix}\begin{bmatrix}1&1\\1&1\\1&1\end{bmatrix} = \begin{bmatrix}3&3\\3&3\end{bmatrix}
```

## Page 123

(In yellow:)

```math
(A^\top A)\,x^* = A^\top b.
```

```math
= \begin{bmatrix}3&3\\3&3\end{bmatrix}\begin{bmatrix}x_1\\x_2\end{bmatrix} = \begin{bmatrix}1&1&1\\1&1&1\end{bmatrix}\begin{bmatrix}1\\0\\0\end{bmatrix} = \begin{bmatrix}1\\1\end{bmatrix}.
```

```math
\Rightarrow \begin{aligned} 3x_1 + 3x_2 &= 1 \\ 3x_1 + 3x_2 &= 1 \end{aligned}
\;\Rightarrow\; 3x_1 + 3x_2 = 1 \;\Rightarrow\; x_2 = \frac{1}{3} - x_1.
```

```math
\Rightarrow m = \frac{1}{3} - c \;\Rightarrow\;
\begin{array}{l|llll}
c = & 0\,\checkmark & 1/3 & 2/3 & -2/3\ \dots \\
m = & 1/3 & 0 & -1/3 & 1\ \dots
\end{array}
```

$`\hat{y} = c + \left(\dfrac{1}{3} - c\right)x. \qquad c = 0,\ m = 1/3: \quad \hat{y} = 0 + \dfrac{1}{3}x.`$ (followed by an empty red bracket)

(In red/green:)

```math
\vec{e} = \vec{y} - \hat{y} = \begin{pmatrix}1\\0\\0\end{pmatrix} - \begin{pmatrix}1/3\\1/3\\1/3\end{pmatrix} = \begin{pmatrix}2/3\\1/3\\1/3\end{pmatrix} \Rightarrow \|e\|^2 = \frac{4}{9} + \frac{1}{9} + \frac{1}{9} = \frac{2}{3}.
```

[CHECK: $`\begin{pmatrix}1\\0\\0\end{pmatrix} - \begin{pmatrix}1/3\\1/3\\1/3\end{pmatrix} = \begin{pmatrix}2/3\\-1/3\\-1/3\end{pmatrix}`$; the minus signs are missing on the last two entries (as written correctly on p. 124). $`\|e\|^2 = 2/3`$ is still right.]

## Page 124

(All in green.)

$`\hat{y} = 1/3 + 0(x).`$

$`\hat{y}: 1/3,\ 1/3,\ 1/3 \qquad \begin{pmatrix}1\\1\\1\end{pmatrix}`$

$`c = 1/3 \quad m = 0.`$

```math
\vec{e} = \begin{pmatrix}1\\0\\0\end{pmatrix} - \begin{pmatrix}1/3\\1/3\\1/3\end{pmatrix} = \begin{pmatrix}2/3\\-1/3\\-1/3\end{pmatrix}
```

```math
\|e\|^2 = \frac{4}{9} + \frac{1}{9} + \frac{1}{9} = 2/3
```

---
