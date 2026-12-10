# Applied Mathematics for Data Science & AI

> Dr. Arulalan Rajan · IIIT Dharwad · Semester 1

## Notes

| # | Topic | Lectures | Code |
|:-:|:--|:--|:--|
| 01 | [Linear Systems, Determinant & Inverse](01-Linear-Systems-Determinant-Inverse.md) | 16 & 19 Sep | [deep dive](code/01_linear_systems_deep_dive.ipynb) |
| 02 | [Gaussian Elimination, Row Operations & Rank](02-Gaussian-Elimination-Row-Operations-Rank.md) | 19 & 23 Sep | [deep dive](code/02_elimination_deep_dive.ipynb) |
| 03 | [Vector Spaces & Subspaces](03-Vector-Spaces-and-Subspaces.md) | 26 & 30 Sep | [deep dive](code/03_vector_spaces_deep_dive.ipynb) |
| 04 | [Span, Linear Independence, Basis & Dimension](04-Span-Independence-Basis-Dimension.md) | 30 Sep & 3 Oct | [deep dive](code/04_basis_deep_dive.ipynb) |
| 05 | [Null Space & Nullity](05-Null-Space-and-Nullity.md) | 3 Oct | [deep dive](code/05_null_space_deep_dive.ipynb) |
| 06 | [Problem-Solving Session: Complete Solution, Column Space & Rank](06-Problem-Solving-Column-Space-and-Rank.md) | 5 & 7 Oct | [deep dive](code/06_column_space_deep_dive.ipynb) |
| 07 | [Linear Transformations](07-Linear-Transformations.md) | 7 & 10 Oct | [deep dive](code/07_linear_transformations_deep_dive.ipynb) |
| 08 | [Dot Product, Projections & Least Squares](08-Dot-Product-Projections-Least-Squares.md) | 10 Oct | [deep dive](code/08_projections_deep_dive.ipynb) |
| 09 | [Eigenvalues & Eigenvectors](09-Eigenvalues-and-Eigenvectors.md) | 14 Oct | [figures](code/figures_09.py) |
| 10 | [Diagonalization, Symmetric Matrices & Spectral Decomposition](10-Diagonalization-Symmetric-Matrices-Spectral-Decomposition.md) | 17 & 21 Oct | [figures](code/figures_10.py) |
| 11 | [Orthogonal Complements & the Normal Equations](11-Orthogonal-Complements-Normal-Equations.md) | 24 & 28 Oct | [figures](code/figures_11.py) |
| 12 | [Probability Foundations: Sample Spaces, Events & Axioms](12-Probability-Foundations-Sample-Spaces-Axioms.md) | 31 Oct | [figures](code/figures_12.py) |
| 13 | [Conditional Probability, Independence & Bayes' Theorem](13-Conditional-Probability-Independence-Bayes.md) | 11 & 16 Nov | [figures](code/figures_13.py) |
| 14 | [Random Variables, the PMF & Discrete Distributions](14-Random-Variables-PMF-Discrete-Distributions.md) | 21 Nov | [figures](code/figures_14.py) |
| 15 | [Continuous Random Variables: PDF, CDF, Uniform, Exponential, Normal](15-Continuous-Random-Variables-PDF-CDF.md) | 21 & 30 Nov | [figures](code/figures_15.py) |

Each note has full proofs, worked examples, a bank of practice problems with full solutions, and real-world case studies. Notes 09–15 are written for a reader starting from scratch: every idea opens with a plain-language explanation and an analogy before the maths. Their figures come from `code/figures_NN.py`.

- **Class examples notebook:** [linear algebra, part 1](code/linear_algebra_part1.ipynb) verifies every example from the lectures and includes a "find the redundant features in a dataset" demo.
- **Sources:** the handwritten lecture notes, typed and searchable: [linear algebra](00-Handwritten-Notes-Transcribed.md) (pp. 1–124, 16 Sep – 28 Oct) and [probability & random variables](00b-Probability-Handwritten-Notes-Transcribed.md) (pp. 1–41, 31 Oct – 30 Nov).

**2nd test: 19 Dec 2026** (announced on the board, Probability p. 38).

**Reading assignment (7 Oct):** linear combinations, independence, vector spaces, basis · span · the four fundamental subspaces of an $`m\times n`$ matrix (Notes 04–06).

**Coming up:** rest of probability & statistics · calculus & optimisation

## Clarifications to the handwritten notes

| Page | Written | Correct reading |
|:-:|:--|:--|
| 13 | Gaussian elimination is "iterative" | It is a direct, finite-step method |
| 28 | Rank = largest square *matrix* with non-zero determinant | Largest square **sub-matrix** |
| 33 | Vector space defined by three conditions | Those three conditions are the *subspace test*; the full definition has ten axioms |
| 36 | Line `y = kx` with `k` free | `k` must be **fixed**, otherwise the set is not closed under addition |
| 40 | All of Ex 3–8 are subspaces | Ex 7 (`y = 3`) is not |
| 49 | Basis of `{0}` written as `{{ }}` | The basis is the empty set `{ }` |
| 58 | $`x_4 = -x_2`$ | $`x_1 = -x_2`$ |
| 61 | Pivots counted "in RREF", but the REF is shown | Same count; the RREF is $`\begin{bmatrix}1&1&0\\0&0&1\end{bmatrix}`$ |
| 71 | $`T(\mathbf 0)=\mathbf 0`$ listed as a separate condition | It follows from homogeneity with $`c = 0`$ |
| 73 | Lines → lines, planes → planes | Only for one-to-one maps; a projection can collapse a line to $`\mathbf 0`$ |
| 76 | A projection must be symmetric and idempotent | $`P^2 = P`$ defines a projection; symmetric as well makes it an **orthogonal** projection |
| 81 | $`(X^\top X)^{-1}`$ labelled the pseudo-inverse | The pseudo-inverse is $`(X^\top X)^{-1}X^\top`$ (full column rank) |
| 84 | "$`= A\vec x - \lambda\vec x = \vec 0`$" | The step is "⇒", not "=" |
| 86 | Eigenvectors $`\{k(1,1)\}`$ | Needs $`k \neq 0`$; with $`k = 0`$ it is the eigenspace |
| 87 | Shear is "deficient" | Standard term: **defective** (one double eigenvalue, one eigen-direction) |
| 87 | 2-D rotations have no real eigenvectors | True except at 0° and 180° |
| 90 | $`A = PDP^{-1}`$ | Needs $`n`$ linearly independent eigenvectors (the shear fails) |
| 91 | $`A^{-1} = PD^{-1}P^{-1}`$ | Only if no eigenvalue is 0 |
| 91 | Diagonalization ⇒ decorrelation | Applies to the covariance matrix, not to any $`A`$ |
| 96 | Definite "for all $`x_1, x_2`$" | For all $`\vec x \neq \vec 0`$; the sign table also omits $`\lambda_1=\lambda_2=0`$ |
| 99 | $`\lVert v\rVert = \sqrt{v_1^2+v_1^2}`$ | $`\sqrt{v_1^2+v_2^2}`$ |
| 102 | $`I\vec x = \vec x`$ under "distinct eigenvalues" | $`I`$'s eigenvalue 1 is repeated (the decomposition still holds) |
| 103 | GM counts eigenvectors, "GM[(1,0)]" | GM counts *linearly independent* eigenvectors, and belongs to the eigenvalue: GM(λ=1) = 1 |
| 106 | Closure "for some real α" | For **every** α (the working does prove that) |
| 108 | $`N_A \perp R_{A^\top}`$ ⇒ complements | Also needs the dimension count $`r + (n-r) = n`$ |
| 115 | "Full rank" | Full **column** rank (rank $`A = n \le m`$) |
| 123 | $`\vec e = (2/3, 1/3, 1/3)`$ | $`(2/3, -1/3, -1/3)`$; $`\lVert e\rVert^2 = 2/3`$ is still right |

Each one is explained in the relevant note.

### Probability notes

| Page | Written | Correct reading |
|:-:|:--|:--|
| 2 | $`\{\}, \{H\}, \{T\}, \{H,T\}`$ after $`\Omega`$ | These are the 4 *events* (subsets), not a second sample space |
| 5 | $`\mathcal B`$ called a "Borel set" | $`\mathcal B`$ is a σ-algebra (a collection of events); a Borel set is one member of it |
| 5 | #A / #Ω | Only for finitely many, equally likely outcomes |
| 6 | Axiom 3 for two events | The full axiom covers countably many disjoint events |
| 8 | "all zero prob. events are not impossible" | *Not all* zero-probability events are impossible (∅ is) |
| 9 | Mutually exclusive ≠ disjoint | Standard texts use the two words as synonyms |
| 13 | Independence derived from $`P(A\mid B) = P(A)`$ | The definition is $`P(A\cap B) = P(A)P(B)`$ (also works when $`P(B) = 0`$) |
| 17–20 | $`R_0`$ used but never defined; sums from $`i = 1`$ to $`n`$ | The partition is $`R_0,\dots,R_7`$, so sums run from $`i = 0`$ to $`7`$ |
| 24 | "WH" in Ω | WW; the PMF assumes all 9 outcomes are equally likely |
| 32 | Poisson λ = "average arrival rate" | λ = average number of arrivals *in the interval* (rate × length) |
| 33 | $`\int^x f_X(x)\,dx`$ | Use a dummy variable: $`\int^x f_X(t)\,dt`$ |
| 37 | Exponential λ: "Average ral." | λ is the **rate**; the mean is $`1/\lambda`$ |
| 37 | Normal: μ "scale", σ² "shape" | μ is the **location**, σ the **scale**; the normal has no shape parameter |
| 38 | Tails beyond μ ± 3σ: 10% each | **0.135%** each (99.73% lies within 3σ) |
| 40 | Area sketch axis labelled $`F_X(x)`$ | It is the PDF $`f_X(x)`$ |
| 41 | Any continuous $`f \ge 0`$ with $`\int f = 1`$ | Missing $`dx`$; a PDF need not be continuous (the uniform PDF jumps) |

## References

Strang, *Introduction to Linear Algebra* · Boyd & Vandenberghe, *Introduction to Applied Linear Algebra* · Farin & Hansford, *Practical Linear Algebra* · NPTEL [*Linear Algebra Through Geometry*](https://nptel.ac.in/courses/106108482)
