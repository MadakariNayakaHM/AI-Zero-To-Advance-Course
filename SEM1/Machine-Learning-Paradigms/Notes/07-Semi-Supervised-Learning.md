# 07 · Semi-Supervised Learning (Assumptions, Label Propagation, Pseudo-Labeling, Co-Training)

> **Course:** Machine Learning Paradigms (DS602) · Dr. Sunil Saumya · IIIT Dharwad
>
> **Deck:** `06_MLP_Semi_Supervised_Learning (1).pdf` (dated 29 Oct 2026, 27 slides). **Slide numbers in this note are PDF page numbers** (the deck has one slide per page, so they are the same as the "n / 27" counter on each slide).
>
> **Status:** Based on the slides (no class transcript yet). Sections 2–19 follow the deck in order (slide 1 is the title page, slide 3 a section title, slide 27 "Thank You!"; the slide-2 reading list is in §28). Sections 20–21 cover a method the deck lists but does not explain (cluster-then-label) and a small demo that compares the methods; they are marked 🔴 where they go beyond the syllabus. The slides' label-propagation results (slides 19–20) are wrong; §15, §16 and §22 give the corrected numbers.
>
> **Written for beginners.** Each idea starts with an everyday picture, then the definition (every symbol explained), then a small example worked by hand, then where it is used in practice.
>
> **Figures and numbers:** generated and checked by [`code/figures_07.py`](code/figures_07.py) (scikit-learn 1.9.0). Run it to reproduce every number in this note.
>
> **Difficulty tags:** 🟢 core / on the slides · 🟡 needs practice / exam-standard · 🔴 beyond the slides

---

## 📌 Table of Contents

1. [Big Picture](#1-big-picture)
2. [Revisiting the Supervised Workflow](#2-revisiting-the-supervised-workflow-)
3. [Why Labeled Data Is Hard to Get](#3-why-labeled-data-is-hard-to-get-)
4. [What Goes Wrong with Very Few Labels](#4-what-goes-wrong-with-very-few-labels-)
5. [What Is Semi-Supervised Learning?](#5-what-is-semi-supervised-learning-)
6. [The Fundamental Condition: p(x) Must Say Something About p(y|x)](#6-the-fundamental-condition-px-must-say-something-about-pyx-)
7. [Assumption 1: Smoothness (and Transitive Propagation)](#7-assumption-1-smoothness-and-transitive-propagation-)
8. [Assumptions 2 & 3: Clusters and Low-Density Separation](#8-assumptions-2--3-clusters-and-low-density-separation-)
9. [Assumption 4: The Manifold Assumption](#9-assumption-4-the-manifold-assumption-)
10. [The Map of Methods: Transductive vs Inductive](#10-the-map-of-methods-transductive-vs-inductive-)
11. [Transductive Learning](#11-transductive-learning-)
12. [Graph-Based Label Propagation: Motivation](#12-graph-based-label-propagation-motivation-)
13. [Step 1: Build the Similarity Graph](#13-step-1-build-the-similarity-graph-)
14. [Step 2: Row-Normalise the Graph](#14-step-2-row-normalise-the-graph-)
15. [Step 3: The Propagation Update](#15-step-3-the-propagation-update-)
16. [Step 4: Final Label Assignment](#16-step-4-final-label-assignment-)
17. [When to Stop Propagating](#17-when-to-stop-propagating-)
18. [Inductive SSL and Pseudo-Labeling](#18-inductive-ssl-and-pseudo-labeling-)
19. [Co-Training](#19-co-training-)
20. [Cluster-Then-Label](#20-cluster-then-label-)
21. [Demo: Six Labels, 300 Points](#21-demo-six-labels-300-points-)
22. [Slide Corrections](#22-slide-corrections)
23. [Real-World Case Studies](#23-real-world-case-studies-)
24. [Common Confusions](#24--common-confusions)
25. [Exam / Interview Questions](#25--exam--interview-questions)
26. [Practice Problems](#26--practice-problems)
27. [Cheat Sheet](#27--cheat-sheet)
28. [Go Deeper: Curated Links](#28--go-deeper-curated-links)

---

## 1. Big Picture

So far the course has met two extremes:

* **Supervised learning** (Notes 03–04): every training example comes with the right answer (a *label*). Great results, but somebody had to write all those answers.
* **Unsupervised learning** (Notes 05–06, clustering): no answers at all. The model can only find structure, such as groups.

**Semi-supervised learning (SSL)** sits in between: a **few** labeled examples and a **lot** of unlabeled ones. That is the situation in most real projects. Collecting photos, emails or medical scans is cheap; getting an expert to label each one is slow and expensive.

> 🧑‍🏫 **Everyday picture.** A teacher marks 5 of your 100 practice problems and leaves the rest unmarked. You can still learn a lot from the other 95: you notice which problems look alike, and you assume that problems that look alike have similar answers. SSL formalises that habit.

```mermaid
flowchart LR
    L["A few labeled examples"] --> A{"Assumption:<br/>similar inputs share labels"}
    U["Many unlabeled examples"] --> A
    A --> T["Transductive:<br/>label THESE points<br/>graph label propagation"]
    A --> I["Inductive:<br/>learn a model f of x<br/>for future points"]
    I --> P["Self-training /<br/>pseudo-labeling"]
    I --> C["Co-training"]
    I --> K["Cluster-then-label"]
```

> 💡 **The single most important idea of this lecture:** unlabeled data help **only because of an assumption**: points that are close to each other, or in the same cluster, or on the same smooth surface, tend to share a label. If the assumption is false for your data, unlabeled data can make the model **worse**.

---

## 2. Revisiting the Supervised Workflow 🟢

**Slide 4** shows the usual pipeline: a box of shapes (**labeled data**) and a box of their names (**labels**: "Hexagon", "Square", "Triangle") both go into **model training**; the trained model then receives new **test data** (a square and a triangle) and its **prediction** is "Square" or "Triangle".

Two words worth fixing now:

| Word | Meaning | Example |
|---|---|---|
| **feature vector** $`x`$ | the numbers that describe one example | pixel values of a photo; word counts of an email |
| **label** $`y`$ | the answer we want the model to predict | "cat", "spam", "malignant" |
| **labeled example** | a pair $`(x, y)`$ | (photo, "cat") |
| **unlabeled example** | just $`x`$, answer unknown | a photo nobody has tagged |

Supervised learning needs **every** training example to be a pair $`(x, y)`$. The rest of the lecture asks: what if most of them are just $`x`$?

---

## 3. Why Labeled Data Is Hard to Get 🟢

**Slide 5** lists three limitations of labeled datasets, illustrated with four labeling jobs (image classification, object detection, image segmentation, DNA sequence labeling):

| Limitation | What it means | Example |
|---|---|---|
| **Time-intensive** | Labeling is manual, and often needs a domain expert. | A radiologist may take minutes per scan; a dataset needs thousands. |
| **Expensive annotation** | Cost grows with the number of items and with how specialised the label is. | Drawing a box around every car (detection) costs more than one tag per photo; colouring every pixel (segmentation) costs far more again. |
| **Restricted discovery** | A model learns only the categories someone thought to label. | If nobody labeled "new fraud pattern", a supervised model cannot discover it. |

> 🧠 **Rule of thumb.** The more detailed the label (tag → box → pixel mask → per-base DNA annotation), the more each label costs, and the more valuable it becomes to squeeze extra learning from unlabeled data.

---

## 4. What Goes Wrong with Very Few Labels 🟢

**Slide 6** shows the "two moons" picture: two curved bands of points. Only a handful are labeled (coloured); the rest are grey.

* **Left (supervised only):** a model trained on just the few coloured points draws a **straight horizontal line** through the middle. It cuts both moons in half.
* **Right (ideal):** the boundary should snake **between** the two moons, following the gap.

The slide's bullets describe what goes wrong:

1. **Very few labeled points available.**
2. **Poor generalisation**: the model does badly on new data.
3. **Incorrect decision boundary**: it does not follow the true shape of the classes.
4. **Ignores structure in the unlabeled data**: the grey points clearly show two bands, but a supervised model never looks at them.
5. **Overfits the labeled samples**: with so few points, many boundaries fit them perfectly, and the model may pick a bad one.

> 🧑‍🏫 **Analogy.** You see two lit houses at night and must guess the street layout. With only two dots you would draw a straight road. If the street lamps (unlabeled points) were also on, you would see the road curve.

§21 reproduces this picture with real code and measures the damage.

---

## 5. What Is Semi-Supervised Learning? 🟢

**Definition (slide 7).** Semi-supervised learning **combines a small amount of labeled data with a large amount of unlabeled data during training**. It uses the **structure or distribution** of the unlabeled data, under certain assumptions (smoothness, clustering, manifold), to improve performance.

In symbols:

```math
\mathcal{D}_L = \{(x_1, y_1), \dots, (x_l, y_l)\}, \qquad \mathcal{D}_U = \{x_{l+1}, \dots, x_{l+u}\}, \qquad u \gg l
```

* $`\mathcal{D}_L`$: the labeled set, $`l`$ pairs.
* $`\mathcal{D}_U`$: the unlabeled set, $`u`$ inputs with no answers.
* $`u \gg l`$: "u is much bigger than l", for example 50 labels and 50,000 unlabeled photos.

The slide's cartoon: "A bit of labeled data" + "Lots of unlabeled data" → **Model**, with "Some type of label-propagation!" drawn as a loop arrow on the model: the model uses what it learned to put (provisional) labels on the unlabeled data, and learns again.

**Where it sits among the paradigms:**

| Paradigm | Labeled data | Unlabeled data | Goal |
|---|---|---|---|
| Supervised (Notes 03–04) | all | none | predict $`y`$ from $`x`$ |
| Unsupervised (Notes 05–06) | none | all | find structure (clusters) |
| **Semi-supervised (this note)** | **few** | **many** | predict $`y`$, helped by structure |
| Active learning (Note 08) | few, **chosen by the model** | many | ask a human for the most useful labels |
| Self-supervised (Note 09) | none (labels made from the data itself) | all | learn good features |

---

## 6. The Fundamental Condition: p(x) Must Say Something About p(y|x) 🟡

Two pieces of notation first:

* $`p(x)`$: **how the inputs are spread out**. Where do points pile up, where is it empty? You can estimate this from unlabeled data alone.
* $`p(y \mid x)`$: **the probability of each label given an input**, "if I see this $`x`$, how likely is each class?". This is what a classifier must learn.

**The fundamental condition (slide 8):** the shape of $`p(x)`$ must contain **useful information about** $`p(y \mid x)`$. Otherwise looking at unlabeled points (which only tell you about $`p(x)`$) cannot help you predict labels.

> 🐱🐶 **The slide's example.** To train a cat-vs-dog classifier, the unlabeled pictures must also be cats and dogs. Pictures of horses and motorcycles tell you nothing about where the cat/dog boundary lies. **Unlabeled data must be task-relevant.**

The slide writes this as $`p(x) \to p(y \mid x)`$: the arrow is shorthand for "knowing $`p(x)`$ tells you something about $`p(y \mid x)`$", not a mathematical operation. From this condition come the **four assumptions** that most SSL methods rely on:

| Assumption | One-line version | Picture |
|---|---|---|
| **Smoothness** | Nearby points probably have the same label. | neighbours agree |
| **Cluster** | Data form groups, and each group has one label. | blobs = classes |
| **Low-density separation** | The boundary should pass through empty regions, not through crowds. | cut in the gap |
| **Manifold** | High-dimensional data really live on a lower-dimensional curved surface, and labels change smoothly along it. | points on a curve |

![The three geometric assumptions](images/07_assumptions.png)

*Left: smoothness lets a label travel from neighbour to neighbour. Middle: the boundary goes through the empty gap between clusters. Right: points that lie on a curve; "nearby" should be measured along the curve, not straight across.*

---

## 7. Assumption 1: Smoothness (and Transitive Propagation) 🟢

**Intuition.** If two inputs are very similar, their labels are probably the same. Two photos that differ by a few pixels show the same animal.

**Formal statement.** If $`x_i`$ and $`x_j`$ are close (small distance $`\lVert x_i - x_j \rVert`$) in a high-density region, then $`y_i = y_j`$ is likely.

**The slide's key point (slide 9): the label travels in steps.**

* $`x_1`$ is labeled.
* $`x_2`$ is unlabeled and **close to** $`x_1`$ → it probably shares $`x_1`$'s label.
* $`x_3`$ is unlabeled, close to $`x_2`$ but **not** close to $`x_1`$ → it probably shares $`x_2`$'s label, hence $`x_1`$'s.

So the label reaches $`x_3`$ **transitively** (through a chain), even though $`x_3`$ is far from any labeled point.

> 🧑‍🏫 **Analogy: whispers along a queue.** The person at the front knows the answer; each person tells their neighbour. The last person is far from the front but still gets the message.

**Worked example.** Points on a number line: 0, 1, 2, 3, 10, 11. Point 0 is labeled "A", point 11 is labeled "B". Connect two points if they are at most 1.5 apart.

* Edges: 0–1, 1–2, 2–3, 10–11. There is **no** edge between 3 and 10 (distance 7).
* Chain from 0: 0 → 1 → 2 → 3, so 1, 2, 3 all get **A**, even though 3 is 3 units from 0.
* Chain from 11: 11 → 10, so 10 gets **B**.

A plain nearest-labeled-neighbour rule would agree here, but on curved shapes (two moons, §21) only the chain-following version gets it right.

⚠️ **Danger:** one wrong link (a noisy point bridging two classes) lets the wrong label flow along the chain. This is why graph construction (§13) matters.

---

## 8. Assumptions 2 & 3: Clusters and Low-Density Separation 🟢

**Slide 10** ("Cluster Assumption with low Density Separation") combines them. Its one-line definition, "decision boundaries should lie in low-density regions between clusters", is really the low-density-separation form of the cluster assumption; the two say the same thing from two sides.

* **Cluster assumption:** points in the same cluster (dense group) are likely to share a label.
* **Low-density separation:** a good boundary avoids cutting through crowds of points; it passes through **sparse** regions between clusters.

The slide's picture: a few blue points (Cluster A, Class 1) lower left, a few red points (Cluster B, Class 2) upper right, and the decision boundary as a vertical dashed line in the **empty gap** between them.

The slide's three implications: points in the same cluster likely share a label; a good classifier avoids cutting through high-density clusters; this lets us use unlabeled data that naturally form class-consistent clusters.

**Why this helps.** With two labeled points, one in each cluster, there are infinitely many lines separating them. The unlabeled points rule most out: any line that cuts through a crowd is suspicious. The best line is the one in the gap.

> 🧑‍🏫 **Analogy.** Drawing a border between two towns: you put it in the fields between them, not through the middle of a housing block.

**Where this idea is used (🔴):** Transductive SVMs (TSVM / S3VM, "semi-supervised support vector machines") explicitly push the margin (the empty band around the boundary) away from unlabeled points; entropy-minimisation methods in deep learning push predictions on unlabeled points to be confident, which moves the boundary away from them.

**When it fails:** if the two classes overlap heavily (no gap), there is no low-density region to find, and SSL gives little or no gain.

---

## 9. Assumption 4: The Manifold Assumption 🟡

**Intuition.** A 100×100 grey image has 10,000 numbers, so it is a point in a 10,000-dimensional space. But real face photos do not fill that space randomly; they vary along a few "knobs" (head angle, lighting, expression). So real data lie on a much lower-dimensional, **curved** surface inside the big space. That surface is called a **manifold**.

> 🧑‍🏫 **Analogy.** A road winding through mountains is a 1-D path in a 3-D world. Two cars might be close "as the crow flies" (across a valley) but far apart **by road**. For labels, the road distance is the one that matters.

**Slide 11's implications:**

1. Data sit in a high-dimensional space, but the **label structure is governed by the lower-dimensional geometry**.
2. SSL methods can learn decision functions that are **smooth along the manifold**: the label changes slowly as you move along the surface.
3. This **regularises** learning (limits how wiggly the model can be), which reduces overfitting.

The slide's picture is a U-shaped curve with points on it, titled "Data lie on a curved manifold", with the caption "high-dimensional space" for the surrounding space. The right panel of the figure in §6 shows a spiral: two points can be close straight across but far apart along the spiral, and the colours follow the spiral, not straight-line distance.

**Where it shows up:** graph methods (§12–17) approximate the manifold by connecting each point only to its nearest neighbours, so the graph follows the curve. The same idea underlies dimensionality-reduction methods (Isomap, t-SNE, UMAP).

---

## 10. The Map of Methods: Transductive vs Inductive 🟢

**Slide 12** sorts the methods into two families.

| | **Transductive** | **Inductive (wrapper)** |
|---|---|---|
| Goal | label **the unlabeled points you already have** | learn a **function** $`f(x)`$ that works on **new** points too |
| Output | a label for each point in $`\mathcal{D}_U`$ | a trained model |
| New point arrives? | must rerun (or extend) the whole procedure | just call $`f(x_\text{new})`$ |
| Slide examples | graph-based label propagation; active learning* | self-training / pseudo-labeling; co-training; cluster-then-label |

\* The slide places **active learning** under transductive methods. Active learning is really a separate paradigm: the model **asks a human** (an "oracle") to label the most useful points (Note 08). It shares the goal of saving labels, but it adds new *true* labels rather than inferring them. See §24.

> 🧑‍🏫 **Analogy.** *Transductive*: you are given this year's exam paper in advance and you only need answers for those questions. *Inductive*: you learn the subject so you can answer any future paper.

"Wrapper" means the method wraps around **any** ordinary supervised model (logistic regression, SVM, neural network) and only changes what data it is trained on.

---

## 11. Transductive Learning 🟢

**Definition (slide 13).** Transductive learning predicts labels **only for the specific unlabeled points available during training**, without building a general model for future inputs.

**The slide's picture:** a small graph of 8 nodes joined by edges: **one** blue node (labeled) in the upper group of four, **one** purple node (labeled) in the lower group of four, and 6 grey (unlabeled) nodes. After the arrow, the whole upper group is blue and the whole lower group is purple: each grey node takes the colour of the labeled node it is connected to. This is **label propagation**: labels spread from labeled nodes to their unlabeled neighbours based on similarity.

**Term introduced by** Vladimir Vapnik, whose principle was: *when solving a problem of interest, do not solve a more general problem as an intermediate step.* If you only need labels for 1,000 known points, do not insist on learning a rule for every possible input.

---

## 12. Graph-Based Label Propagation: Motivation 🟢

**Idea (slide 14).** Treat each data point as a **node** (a dot) in a **graph**. Join similar points with **edges** (lines), and give each edge a **weight** saying how similar they are. Then let labels flow from labeled nodes to unlabeled ones along the edges, more strongly along heavy edges.

**Why (slide 14):**

1. Many datasets are naturally graphs (citations, friendships, hyperlinks) or have a similarity structure you can turn into one.
2. Labeling is expensive, so use a few labeled nodes to infer the rest.
3. It enforces **smoothness** (§7): connected (similar) nodes end up with similar labels.

**Applications (slide 14):**

| Application | Nodes | Edges |
|---|---|---|
| Text classification | documents / papers | citations ("paper A cites paper B") |
| Image classification | images | k-nearest-neighbour similarity |
| Social network user profiling | users | friendships / follows / interactions |

> 🧑‍🏫 **Analogy: dye in water pipes.** Pour red dye in one tap and blue in another. Dye flows through the pipes, more through wide pipes (heavy edges). After a while, each junction is mostly red or mostly blue depending on which tap it is better connected to.

The algorithm has four steps (slides 15–20): build the graph → normalise → repeat the update → read off labels.

---

## 13. Step 1: Build the Similarity Graph 🟢

**Slide 15.** The dataset becomes a graph $`G = (V, E)`$:

* $`V`$ (**vertices**): one node per sample.
* $`E`$ (**edges**): connections, each with a weight = similarity.
* All weights are stored in a **similarity matrix** $`W`$, where $`W_{ij}`$ = similarity between node $`i`$ and node $`j`$ (0 = not connected). $`W`$ is **symmetric** ($`W_{ij} = W_{ji}`$): A is as similar to B as B is to A.

**The slide's 5-node example:**

|   | A | B | C | D | E |
|---|---|---|---|---|---|
| **A** | 1 | 0.9 | 0.4 | 0 | 0 |
| **B** | 0.9 | 1 | 0.5 | 0 | 0 |
| **C** | 0.4 | 0.5 | 1 | 0.7 | 0.3 |
| **D** | 0 | 0 | 0.7 | 1 | 0.8 |
| **E** | 0 | 0 | 0.3 | 0.8 | 1 |

```mermaid
graph LR
    A((A)) ---|0.9| B((B))
    A ---|0.4| C((C))
    B ---|0.5| C
    C ---|0.7| D((D))
    C ---|0.3| E((E))
    D ---|0.8| E
```

Reading it: A and B are very similar (0.9); D and E are similar (0.8); C is the **bridge** between the A–B pair and the D–E pair. The diagonal is 1: each node is perfectly similar to itself (a "self-loop").

### 13.1 Where do the weights come from? 🔴

The slide gives $`W`$ directly. In practice you compute it from the feature vectors. Two common recipes:

1. **Gaussian (RBF) weight:**

```math
W_{ij} = \exp\!\left(-\frac{\lVert x_i - x_j \rVert^2}{2\sigma^2}\right)
```

* $`\lVert x_i - x_j \rVert`$ is the ordinary (Euclidean) distance between the two points.
* $`\sigma`$ ("sigma") is a width you choose: how far "similar" reaches.
* Distance 0 → weight 1. Large distance → weight near 0.

   With $`\sigma = 1`$: distance 1 → $`e^{-0.5} = 0.607`$; distance 2 → $`e^{-2} = 0.135`$; distance 3 → $`e^{-4.5} = 0.011`$. Similarity drops fast.

2. **k-nearest-neighbour (kNN) graph:** connect each point to its $`k`$ closest points (weight 1, or an RBF weight), and set all other weights to 0. Then symmetrise ($`W_{ij} = W_{ji}`$ = 1 if either is in the other's list). kNN graphs follow manifolds (§9) well because they only use **short** links.

> ⚠️ The graph is the model. A too-wide $`\sigma`$ or too-large $`k`$ connects everything to everything (labels leak across classes); a too-small one breaks the graph into islands that no label ever reaches.

---

## 14. Step 2: Row-Normalise the Graph 🟢

**Why normalise?** We want each node's new score to be a **weighted average** of its neighbours' scores. In a weighted average, the weights must add up to 1. So we divide each row of $`W`$ by its sum.

**Degree matrix $`D`$ (slides 16–17).** The **degree** of a node is the sum of its row of $`W`$: "how much total similarity does this node have?". $`D`$ is a **diagonal** matrix (zeros everywhere except the diagonal) holding these sums:

| Node | Row of W | Degree $`d_i`$ |
|---|---|---|
| A | 1 + 0.9 + 0.4 + 0 + 0 | **2.3** |
| B | 0.9 + 1 + 0.5 + 0 + 0 | **2.4** |
| C | 0.4 + 0.5 + 1 + 0.7 + 0.3 | **2.9** |
| D | 0 + 0 + 0.7 + 1 + 0.8 | **2.5** |
| E | 0 + 0 + 0.3 + 0.8 + 1 | **2.1** |

```math
D = \operatorname{diag}(2.3,\; 2.4,\; 2.9,\; 2.5,\; 2.1)
```

**Row-normalised matrix** $`S = D^{-1}W`$. $`D^{-1}`$ (the inverse of a diagonal matrix) just has $`1/d_i`$ on the diagonal, so multiplying by it **divides row $`i`$ of $`W`$ by $`d_i`$**.

Row A, step by step (slide 16):

```math
S_A = \frac{1}{2.3}\,[1,\ 0.9,\ 0.4,\ 0,\ 0] = [0.435,\ 0.391,\ 0.174,\ 0,\ 0]
```

Check: 0.435 + 0.391 + 0.174 = 1.000 ✓.

The full matrix (slide 17, to 3 decimals):

|   | A | B | C | D | E | row sum |
|---|---|---|---|---|---|---|
| **A** | 0.435 | 0.391 | 0.174 | 0 | 0 | 1 |
| **B** | 0.375 | 0.417 | 0.208 | 0 | 0 | 1 |
| **C** | 0.138 | 0.172 | 0.345 | 0.241 | 0.103 | 1 |
| **D** | 0 | 0 | 0.280 | 0.400 | 0.320 | 1 |
| **E** | 0 | 0 | 0.143 | 0.381 | 0.476 | 1 |

(Slide 17 rounds to 2 decimals: 0.43, 0.39, 0.17, ...; all 25 entries match.)

**Interpretation.** $`S_{ij}`$ is "how much node $`i`$ listens to node $`j`$". A matrix whose rows are non-negative and sum to 1 is called **(row-)stochastic**. You can also read $`S_{ij}`$ as the probability that a random walker at $`i`$ steps to $`j`$ next.

> 📝 Note that $`S`$ is **not** symmetric any more: $`S_{AC} = 0.174`$ but $`S_{CA} = 0.138`$. C has more neighbours, so it pays less attention to each one.

---

## 15. Step 3: The Propagation Update 🟡

### 15.1 The rule (slide 18)

```math
F^{(t+1)} = \alpha\, S\, F^{(t)} + (1 - \alpha)\, Y
```

Every symbol:

| Symbol | Meaning | In the example |
|---|---|---|
| $`F^{(t)}`$ | **label score matrix** at step $`t`$: one row per node, one column per class. Bigger number = more belief in that class. | 5 × 2 |
| $`Y = F^{(0)}`$ | **initial labels**: a one-hot row (a single 1 in the right class column) for labeled nodes, all zeros for unlabeled nodes | see below |
| $`S`$ | row-normalised similarity (§14) | 5 × 5 |
| $`S F^{(t)}`$ | each node's new score = **weighted average of its neighbours' current scores** | |
| $`\alpha \in (0, 1)`$ | **damping factor**: how much to trust the neighbours (vs. the original labels) | 0.9 |
| $`(1 - \alpha) Y`$ | keeps pulling labeled nodes back toward their true label | 0.1 × Y |

In words: **new belief = 90% "what my neighbours believe" + 10% "what I was told at the start".**

The slide's starting labels:

| Node | Class 0 | Class 1 | |
|---|---|---|---|
| A | 0 | 1 | labeled **class 1** |
| B | 1 | 0 | labeled **class 0** |
| C | 0 | 0 | unlabeled |
| D | 0 | 0 | unlabeled |
| E | 0 | 0 | unlabeled |

### 15.2 The first iteration, by hand ✅ (corrected)

Compute $`S F^{(0)}`$ row by row. Because only A and B have non-zero rows in $`F^{(0)}`$, each node's score is:

* class 0 score = $`S_{iB} \times 1`$ (B is the only class-0 node)
* class 1 score = $`S_{iA} \times 1`$ (A is the only class-1 node)

| Node | $`S_{iB}`$ (→ class 0) | $`S_{iA}`$ (→ class 1) | × 0.9 | + 0.1·Y | $`F^{(1)}`$ (class 0, class 1) |
|---|---|---|---|---|---|
| A | 0.391 | 0.435 | 0.352, 0.391 | + (0, 0.1) | **(0.352, 0.491)** |
| B | 0.417 | 0.375 | 0.375, 0.338 | + (0.1, 0) | **(0.475, 0.338)** |
| C | 0.172 | 0.138 | 0.155, 0.124 | + (0, 0) | **(0.155, 0.124)** |
| D | 0 | 0 | 0, 0 | + (0, 0) | **(0, 0)** |
| E | 0 | 0 | 0, 0 | + (0, 0) | **(0, 0)** |

What this says:

* **C leans to class 0** (0.155 > 0.124), because C is more similar to B (0.5) than to A (0.4).
* **D and E have no score yet.** They are not directly connected to any labeled node. After one step the labels have only travelled one edge.
* A and B are **not** exactly clamped in this formula: their scores mix their neighbours' beliefs with their own label, but each still favours its own class.

> ⚠️ **The slide's table (slide 19) is different and cannot come from this rule:** it shows C = (0.35, 0.65) leaning to class 1, D = (0.60, 0.40) and E = (0.68, 0.32). After one step D and E must be exactly zero, since none of their neighbours has a label yet. See §22.

### 15.3 Watching it converge

Second iteration: labels now reach D and E through C.

| Node | $`F^{(2)}`$ (class 0, class 1) |
|---|---|
| A | (0.329, 0.431) |
| B | (0.426, 0.316) |
| C | (0.166, 0.152) |
| D | (0.039, 0.031) |
| E | (0.020, 0.016) |

Repeating until nothing changes by more than $`10^{-4}`$ takes **20 iterations**. The final scores, and the same scores divided by their row sum (so they read like probabilities):

| Node | Final $`F`$ | As shares | Label |
|---|---|---|---|
| A | (0.243, 0.341) | (0.416, 0.584) | **1** (its own label) |
| B | (0.343, 0.233) | (0.596, 0.404) | **0** (its own label) |
| C | (0.172, 0.162) | (0.515, 0.485) | **0** |
| D | (0.117, 0.110) | (0.515, 0.485) | **0** |
| E | (0.109, 0.102) | (0.515, 0.485) | **0** |

![Label propagation on the slide graph](images/07_label_propagation_iterations.png)

*Share of class-1 score for the three unlabeled nodes at each iteration. C gets a score at step 1, D and E at step 2. All three settle just below 0.5, on B's side.*

**Why do C, D and E end up with the same share?** D and E can only hear about A and B **through C**. Whatever mix C has, D and E inherit it. The bridge node decides for everyone behind it. That is transitive smoothness (§7) in action.

**Why class 0?** C's link to B (0.5) is stronger than its link to A (0.4). The margin is small (0.515 vs 0.485), which is honest: C really is almost equally close to both.

### 15.4 The closed form 🔴

If the update converges to a fixed $`F^*`$, then $`F^* = \alpha S F^* + (1 - \alpha) Y`$. Rearranging:

```math
(I - \alpha S)\, F^* = (1 - \alpha)\, Y \quad\Longrightarrow\quad F^* = (1 - \alpha)\,(I - \alpha S)^{-1}\, Y
```

($`I`$ is the identity matrix: 1 on the diagonal, 0 elsewhere.) Solving this directly gives the exact fixed point: A = (0.243, 0.340), B = (0.343, 0.232), C = (0.172, 0.162), D = (0.117, 0.110), E = (0.109, 0.102). That is the §15.3 table to within 0.001: the iteration stopped when each step changed the scores by less than $`10^{-4}`$, slightly before reaching the exact limit. The shares of C, D and E are 0.515 / 0.485 in both. Iterating is preferred for big graphs because inverting a huge matrix is expensive. The iteration always converges for $`0 < \alpha < 1`$, because each step shrinks the differences by a factor of at most $`\alpha`$ (P17).

This is the method of Zhou et al. (NeurIPS 2003), "Learning with Local and Global Consistency"; scikit-learn calls it `LabelSpreading` (it uses the symmetric normalisation $`D^{-1/2} W D^{-1/2}`$ instead of $`D^{-1}W`$).

### 15.5 Hard clamping (the other version) 🔴

The original "label propagation" (Zhu & Ghahramani, 2002; scikit-learn `LabelPropagation`) instead **resets** labeled rows to their true labels after every step:

1. $`F \leftarrow S F`$
2. Reset rows A and B to their one-hot labels.

On the slide graph this converges to C = D = E = (0.556, 0.444): still class 0, same conclusion.

---

## 16. Step 4: Final Label Assignment 🟢

**Rule (slide 20):**

```math
\hat{y}_i = \arg\max_j F_{ij}
```

"For node $`i`$, pick the class column $`j`$ with the largest score." The hat on $`\hat{y}`$ means "predicted".

With the correct converged scores (§15.3):

| Node | Class 0 | Class 1 | Predicted |
|---|---|---|---|
| A | 0.243 | 0.341 | Class 1 |
| B | 0.343 | 0.233 | Class 0 |
| C | 0.172 | 0.162 | **Class 0** |
| D | 0.117 | 0.110 | **Class 0** |
| E | 0.109 | 0.102 | **Class 0** |

The slide's final table instead predicts **C = Class 1**, which follows from its incorrect $`F^{(1)}`$ (§22). D and E as class 0 agree with the correct answer, but for the wrong reason.

> 💡 The **scores** are useful too, not only the argmax: C, D, E at 0.515 vs 0.485 are low-confidence predictions. In practice you would flag them for a human (that is active learning, Note 08).

---

## 17. When to Stop Propagating 🟢

**Slide 21** gives three stopping rules.

**1. Convergence threshold (recommended).** Stop when the scores barely change:

```math
\lVert F^{(t+1)} - F^{(t)} \rVert < \epsilon, \qquad \text{e.g. } \epsilon = 10^{-4}
```

$`\lVert \cdot \rVert`$ is a size measure of the change matrix (e.g. the largest absolute entry, or the square root of the sum of squares). $`\epsilon`$ ("epsilon") is a small tolerance. On the slide graph, with the largest-entry measure, this takes 20 iterations (23 with the square-root-of-sum-of-squares measure).

**2. Fixed number of iterations.** Stop after e.g. 20 or 100 steps. Useful for huge graphs, or when a rough answer is enough.

**3. Validation-based early stopping (optional).** Hold back a few labeled nodes, and stop when accuracy on them stops improving. Rare in pure transductive SSL, since labels are too precious to hold back.

> 🧑‍🏫 **Analogy.** Stirring dye into water: you stop when the colour stops changing (rule 1), or after a fixed number of stirs (rule 2), or when it matches a colour sample (rule 3).

**Demo (slide 21):** the slide's "Demo Link" opens the instructor's Colab notebook: [Label propagation demo (Google Colab)](https://colab.research.google.com/drive/1fnHbYjyUJIz_nYPa8AfOTr_N30SIwgzv?usp=sharing). §21 is an extra, self-contained demo.

---

## 18. Inductive SSL and Pseudo-Labeling 🟢

### 18.1 Inductive SSL (slide 22)

**Goal:** learn a function $`f(x)`$ that works on **unseen** data.

* Unlike transductive methods, the model **generalises**.
* Unlabeled data are used to **regularise** (constrain) or **augment** (enlarge) training.
* Future predictions are just $`f(x_\text{new})`$.

The slide names **pseudo-labeling** as the example technique: assign labels to high-confidence unlabeled data and use them as extra training data (§18.2). Its diagram: a labeled point $`x_1`$ and unlabeled points $`u_1, u_2`$ all feed into $`f(x)`$, which then predicts for a new point $`x_\text{new}`$.

### 18.2 Pseudo-labeling / self-training (slides 23–25)

**Idea:** let the model label the unlabeled data itself, keep only the guesses it is **very confident** about, treat them as if they were true labels (**pseudo-labels**), and retrain.

> 🧑‍🏫 **Analogy.** A student solves the practice problems they are sure of, adds those to their notes as worked examples, studies again, and then tries the harder ones.

**What "confidence" means.** For a classifier that outputs probabilities, confidence = the largest class probability. If the model says (cat 0.97, dog 0.03), confidence is 0.97. A typical threshold is 0.9 or higher.

**The loop (slide 23's five steps: train on labeled data → predict on unlabeled data → select high-confidence predictions → add them to the training set as pseudo-labeled → retrain, iteratively):**

```mermaid
flowchart TD
    A["Train model on labeled data"] --> B["Predict labels for the remaining unlabeled data"]
    B --> C{"Confidence at least threshold?"}
    C -- yes --> D["Add to training set<br/>as pseudo-labeled"]
    C -- no --> E["Leave unlabeled for now"]
    D --> F["Retrain on labeled + pseudo-labeled"]
    E --> G
    F --> G{"Nothing new added, all labeled,<br/>or max rounds reached?"}
    G -- no --> B
    G -- yes --> H["Final model"]
```

Slide 24 (shapes): a large purple set of unlabeled shapes and a small green labeled set go into a machine-learning model; it produces a **pseudo-labeled dataset**; an ML model trained on pseudo-labeled + labeled data then predicts "either a square or a triangle". The bottom half of the same slide shows the trained model applied to new "data to be predicted": it splits them into **two groups**, and "a human could label group 1 as squares and group 2 as triangles" (the cluster-then-label idea of §20).

Slide 25 (iteration diagram): train a supervised model on labeled data → predict on the unlabeled data → take predictions that satisfy a **probability threshold** or a **k_best** criterion (the $`k`$ most confident ones) into the pseudo-labeled set → combine labeled + pseudo-labeled data and train the next model → predict on the *remaining* unlabeled data → add to the pseudo-labeled set → repeat until **all data are labeled, no more points satisfy the criterion, or the maximum number of iterations is reached** → evaluate the final model on test data.

### 18.3 Worked example 🟡

1-D data. Labeled: $`x = 1`$ (class 0), $`x = 9`$ (class 1). Unlabeled: 2, 4, 5, 6, 8.5.
Model: **nearest centroid** (a *centroid* is the average of a class's points; the class whose centroid is closer wins). With $`d_0, d_1`$ the distances to the two centroids, define the score of class 0 as $`d_1 / (d_0 + d_1)`$ and of class 1 as $`d_0 / (d_0 + d_1)`$ (closer → bigger share; the two add to 1). Confidence = the larger of the two. Threshold 0.85.

**Round 1.** Centroids: class 0 at 1, class 1 at 9.

| x | $`d_0`$ | $`d_1`$ | prediction | confidence | add? |
|---|---|---|---|---|---|
| 2 | 1 | 7 | 0 | 7/8 = 0.875 | ✅ |
| 4 | 3 | 5 | 0 | 5/8 = 0.625 | ❌ |
| 5 | 4 | 4 | tie | 0.5 | ❌ |
| 6 | 5 | 3 | 1 | 5/8 = 0.625 | ❌ |
| 8.5 | 7.5 | 0.5 | 1 | 7.5/8 = 0.938 | ✅ |

Add 2 → class 0 and 8.5 → class 1.

**Round 2.** Centroids: class 0 = (1 + 2)/2 = 1.5; class 1 = (9 + 8.5)/2 = 8.75.

| x | $`d_0`$ | $`d_1`$ | prediction | confidence | add? |
|---|---|---|---|---|---|
| 4 | 2.5 | 4.75 | 0 | 0.655 | ❌ |
| 5 | 3.5 | 3.75 | 0 | 0.517 | ❌ |
| 6 | 4.5 | 2.75 | 1 | 0.621 | ❌ |

Nothing passes → **stop.** Points 4, 5, 6 stay unlabeled; the final model is trained on four points. Point 5 has flipped from a tie to a weak class 0 because the centroids moved.

### 18.4 The big risk: confirmation bias 🟡

If the model is confidently **wrong**, the wrong pseudo-label goes into training, the model becomes more sure of its mistake, and labels nearby points wrongly too. Errors **reinforce themselves**.

Example: 50 true labels; 600 points pass the threshold with 95% pseudo-label accuracy → 30 wrong labels. The training set is now 650 labels, of which 30/650 = **4.6%** are wrong, and the model will fit them.

**Defences:** high threshold; add only the top-k most confident per class per round (keeps classes balanced); recompute pseudo-labels every round instead of freezing them; weight pseudo-labeled examples less than true ones.

**Where it is used:** "Noisy Student" (Xie et al., 2020) trained an image classifier on ImageNet's labeled images plus 300 million unlabeled images with pseudo-labels; FixMatch (Sohn et al., 2020) combines pseudo-labels with data augmentation and reached 94.93% accuracy on CIFAR-10 (a 10-class image dataset) with only 250 labels.

---

## 19. Co-Training 🟡

**Slide 26** (image from AltexSoft). **Idea:** two models, each looking at a **different view** (a different set of features) of the same data, **teach each other**.

> 🧑‍🏫 **Analogy.** Two detectives investigate the same cases. One only reads the witness statements, the other only looks at the CCTV. Each time one is very sure about a case, they pass their conclusion to the other as a solved example.

**The diagram, step by step:**

1. Start from an **initial labeled dataset**. Split its features into **View 1** and **View 2**.
2. Train **Classifier 1** on View 1 labeled data, **Classifier 2** on View 2 labeled data.
3. Each classifier predicts on the unlabeled data (in its own view).
4. **Confident predictions of Classifier 1 become pseudo-labels for Classifier 2's training set**, and vice versa ("confident predictions of one model update another").
5. Retrain both; repeat.

**The classic example** (Blum & Mitchell, 1998): classifying university web pages as "course page" or not.
* View 1: the words **on the page**.
* View 2: the words in **hyperlinks pointing to the page** ("my course CS101").

**Why two views help:** a classifier's mistakes on view 1 look random from view 2's angle, so it is less likely to reinforce its own errors than plain self-training.

**Conditions for it to work:**
1. Each view alone is **sufficient** to predict the label reasonably well.
2. The views are (roughly) **conditionally independent** given the label: they give different, not duplicate, evidence.

**Worked count.** Start with 20 labeled examples. Each round, each of the 2 classifiers adds its 5 most confident examples **per class** (2 classes) to the shared pool. After 3 rounds: 20 + 3 × 2 × 5 × 2 = **80** labeled examples (20 true + 60 pseudo).

---

## 20. Cluster-Then-Label 🔴

Listed on slide 12 but not explained. **Idea:** cluster all the data (labeled + unlabeled) while ignoring labels (Notes 05–06: k-means, DBSCAN), then give every point in a cluster the **majority label** of the labeled points inside that cluster.

> 🧑‍🏫 **Analogy.** At a party, people form groups. You know only one person's job in each group; you guess the whole group works in the same field.

**Worked example.** Points 1, 2, 3, 10, 11, 12. Labeled: 1 → "A", 11 → "B".
1. k-means with k = 2 → clusters {1, 2, 3} (centre 2) and {10, 11, 12} (centre 11).
2. Cluster 1 contains the labeled point 1 → all get **A**. Cluster 2 contains 11 → all get **B**.
3. Optionally, train a supervised classifier on all six now-labeled points → an inductive model.

**Edge cases:** a cluster with **no** labeled point (leave unlabeled, or use the nearest labeled cluster); a cluster with **mixed** labels (majority vote, or split the cluster). It relies directly on the **cluster assumption** (§8).

---

## 21. Demo: Six Labels, 300 Points 🔴

The slide-6 situation, done for real in [`code/figures_07.py`](code/figures_07.py): 300 "two moons" points, only **3 labeled per class** (6 in total), 294 unlabeled.

![Supervised vs self-training vs label spreading](images/07_two_moons_ssl.png)

| Method | What it uses | Accuracy on the 294 unlabeled points |
|---|---|---|
| Supervised only: 3-nearest-neighbour on the 6 labels | labels only | **0.840** |
| Self-training (same 3-NN model, threshold 0.9) | labels + pseudo-labels | **0.874** |
| Label spreading (RBF graph, γ = 20, α = 0.9) | labels + graph of all points | **0.997** |

**What to notice:**

* **Supervised only** draws a rough diagonal boundary: the slide's "incorrect decision boundary".
* **Self-training** helps a little. Over 4 rounds it added 54, 195, 39 and 3 pseudo-labels; a 5th round found nothing new, and 3 points never reached the threshold. The 54 round-1 pseudo-labels were all correct, but rounds 2–4 added 12, 21 and 2 **wrong** ones, and once added they were never revisited, so the errors were locked in (§18.4). (A 3-NN model's probabilities can only be 0, 1/3, 2/3 or 1, so threshold 0.9 means "all 3 neighbours agree".)
* **Label spreading** follows the moons almost perfectly, because the graph links each point only to near neighbours, so labels travel **along** each moon (smoothness + manifold assumptions).

> ⚠️ Do not read this as "graph methods always win". Two moons is the textbook case where the assumptions hold perfectly. On data with overlapping classes, or with features where distance is not meaningful, the ranking can flip.

---

## 22. Slide Corrections

Every claim below was re-derived from the slide images and checked in [`code/figures_07.py`](code/figures_07.py). Slide numbers are PDF page numbers (= the "n / 27" counter on the slides).

1. **Slide 19: the first-iteration table cannot come from the slide's own rule.** With $`F^{(1)} = 0.9\,S F^{(0)} + 0.1\,F^{(0)}`$ (slide 18) and the slide's own $`S`$ (slide 17) and $`F^{(0)}`$ (slide 18), the correct $`F^{(1)}`$ is A = (0.352, 0.491), B = (0.475, 0.338), **C = (0.155, 0.124), D = (0, 0), E = (0, 0)**. The slide shows A = (0.03, 0.97), B = (0.97, 0.03), C = (0.35, 0.65), D = (0.60, 0.40), E = (0.68, 0.32). D and E cannot have any score after one step, because none of their neighbours is labeled (§15.2).
2. **Slide 19: "A and B are clamped (unchanged)" is wrong twice.** Under the slide's update rule A and B are not clamped: A goes from (0, 1) to (0.352, 0.491). The slide's own table also contradicts "unchanged", since it shows A = (0.03, 0.97) instead of (0, 1). True clamping is the different algorithm of §15.5.
3. **Slides 19–20: C's predicted label is wrong.** C leans to **class 0** (B's label) at every iteration and at convergence (shares 0.515 vs 0.485), because C is more similar to B (0.5) than to A (0.4). The slides say C leans to / is predicted as Class 1. Hard-clamped propagation also gives class 0 (0.556 vs 0.444).
4. **Slide 20 assigns final labels from $`F^{(1)}`$**, i.e. after a single iteration, although slide 21 says to iterate until the scores stop changing. After one correct iteration D and E have no score at all, so no label could be assigned to them yet; with the converged scores (§16) C, D and E are all class 0.
5. **Slide 25: the footnote URL is garbled.** It was typeset as maths, so the underscore became a subscript and the hyphens became minus signs (the slide shows "@gayatri", then a small subscript "s", then "harma/a − gentle − introduction − ..."). It is meant to point to the Medium post "A gentle introduction to semi-supervised learning" by user `gayatri_sharma`.
6. **Typos:** slide 4 "Lables" → **Labels**; slide 10 title "Seperation" → **Separation**; slide 24 "Preedictions" → **Predictions**.

**A classification remark (not a factual error).** Slide 12 lists *Active Learning* under transductive SSL methods. Most textbooks treat active learning as its own paradigm, because it asks a human for **true** labels instead of inferring them (Note 08; see §10 and §24). Keep the slide's grouping in mind for the exam, but know the distinction.

---

## 23. Real-World Case Studies 🟢

### 23.1 Web-page classification with co-training
Blum & Mitchell (1998) classified university web pages using two views: page text and incoming link text. Starting from only **12 labeled pages** plus 776 unlabeled ones, co-training halved the error of the page-text and combined classifiers compared with simple (naive Bayes) classifiers trained on the 12 labeled pages alone (the link-text classifier gained less). It made co-training a standard method.

### 23.2 Speech recognition
Transcribing audio by hand takes many times the audio's length. Modern speech systems train an initial model on transcribed audio, then pseudo-label huge amounts of untranscribed audio and retrain (iterative pseudo-labeling / self-training). This is how speech models scale to thousands of hours when only a fraction is hand-transcribed.

### 23.3 Image classification at web scale
"Noisy Student" (Google, 2020): a teacher network labels 300 million unlabeled images; a larger student is trained on labeled + pseudo-labeled images with noise (dropout, augmentation); the student becomes the next teacher. It improved ImageNet accuracy over training on the labeled set alone.

### 23.4 Medical imaging
Hospitals hold millions of scans but few with expert annotations (especially pixel-level tumour masks). SSL methods (pseudo-labels, consistency training) let models use the unannotated scans. Because a confidently wrong pseudo-label can be dangerous, these systems usually keep a radiologist in the loop, which combines SSL with active learning (Note 08).

### 23.5 Social networks and fraud
Platforms know the status of a small set of accounts (confirmed bots, verified fraudsters). Graph label propagation over the "who interacts with whom" graph spreads suspicion scores to connected accounts, flagging candidates for review. This is slide 14's "social network user profiling".

---

## 24. ❗ Common Confusions

| Confusion | Clarification |
|---|---|
| "Semi-supervised" = "self-supervised" | **Semi**-supervised: a few **human** labels + unlabeled data. **Self**-supervised (Note 09): **no** human labels; the task is invented from the data (e.g., predict a hidden word). |
| SSL = active learning | SSL **infers** labels automatically. Active learning **asks a human** for true labels on chosen points. They combine well but are different. |
| Transductive = inductive with a graph | Transductive outputs labels for the **given** points only. A new point needs a rerun. Inductive outputs a **model**. |
| Unlabeled data always help | Only if the assumptions hold and the unlabeled data are task-relevant (cat/dog vs horses, §6). Otherwise they can hurt. |
| Confidence = correctness | A model can be 99% confident and wrong. That is exactly how confirmation bias spreads (§18.4). |
| $`W`$ and $`S`$ are both symmetric | $`W`$ is symmetric; $`S = D^{-1}W`$ is generally **not** (§14). |
| α close to 1 means "trust the labels more" | The opposite: α weights the **neighbours**. α = 0 → $`F = Y`$ (no spreading); α → 1 → labels spread far and the original labels matter less. |
| Label propagation needs labeled nodes to be neighbours of all others | No: labels travel through chains (transitivity, §7). But a node in a **disconnected** part of the graph never gets any label. |
| Pseudo-labeling and co-training are the same | Pseudo-labeling: **one** model teaches itself. Co-training: **two** models on **different feature views** teach each other. |

---

## 25. 🎯 Exam / Interview Questions

1. **Define semi-supervised learning and give two reasons it is needed.** Few labeled + many unlabeled data during training. Labels are time-consuming and expensive (expert annotation); unlabeled data are plentiful.
2. **State the fundamental condition of SSL.** $`p(x)`$ must carry information about $`p(y \mid x)`$, i.e. unlabeled data must be task-relevant.
3. **Name and explain the four SSL assumptions.** Smoothness, cluster, low-density separation, manifold (§6–9).
4. **Explain transitive label propagation with $`x_1, x_2, x_3`$.** §7.
5. **Transductive vs inductive: define, give one method each, and state when you would choose each.** §10. Transductive when all the points you care about are known now (label this dataset); inductive when new inputs will keep arriving.
6. **Given $`W`$, compute $`D`$ and $`S = D^{-1}W`$.** §14.
7. **Write the label propagation update and explain each term.** §15.1.
8. **Why can an unlabeled node with no labeled neighbour have zero score after one iteration?** $`S F^{(0)}`$ only averages over direct neighbours; information travels one edge per iteration.
9. **What is the effect of α?** §24 and P10.
10. **Give three stopping criteria for label propagation.** §17.
11. **Describe pseudo-labeling and its main failure mode.** §18; confirmation bias.
12. **What is co-training and what two conditions does it need?** §19.
13. **How does cluster-then-label work?** §20.
14. **When can unlabeled data hurt?** Assumptions violated: overlapping classes, irrelevant unlabeled data, a bad similarity measure, or confidently wrong pseudo-labels.
15. **Derive the closed-form solution of label propagation.** §15.4.

---

## 26. 📝 Practice Problems

18 problems: 🟢 basic · 🟡 exam-standard · 🔴 derivation / beyond syllabus. Every number was checked in Python.

<details>
<summary><b>P1 🟢.</b> W = [[1, 0.8, 0.2], [0.8, 1, 0.6], [0.2, 0.6, 1]] for nodes 1, 2, 3. Compute the degrees and S = D⁻¹W.</summary>

Degrees: 1 + 0.8 + 0.2 = **2.0**; 0.8 + 1 + 0.6 = **2.4**; 0.2 + 0.6 + 1 = **1.8**.
S rows:
row 1 = [1, 0.8, 0.2]/2 = **[0.5, 0.4, 0.1]**;
row 2 = [0.8, 1, 0.6]/2.4 = **[0.333, 0.417, 0.25]**;
row 3 = [0.2, 0.6, 1]/1.8 = **[0.111, 0.333, 0.556]**. Each row sums to 1.

</details>

<details>
<summary><b>P2 🟡.</b> Same graph. Node 1 is class 0, node 3 is class 1, node 2 is unlabeled; α = 0.8. Compute F⁽¹⁾. Which class does node 2 lean to?</summary>

Y = [[1, 0], [0, 0], [0, 1]]. For each node, S·Y = (S_i1, S_i3).
Node 1: 0.8·(0.5, 0.1) + 0.2·(1, 0) = **(0.6, 0.08)**.
Node 2: 0.8·(0.333, 0.25) + 0 = **(0.267, 0.2)** → **class 0** (stronger link 0.8 to node 1 vs 0.6 to node 3).
Node 3: 0.8·(0.111, 0.556) + 0.2·(0, 1) = **(0.089, 0.644)**.
(At convergence node 2 is (0.262, 0.223) → shares (0.54, 0.46), still class 0.)

</details>

<details>
<summary><b>P3 🟢.</b> Using the slide graph, compute row D of S.</summary>

Row D of W = [0, 0, 0.7, 1, 0.8], degree 2.5. S_D = [0, 0, **0.28, 0.40, 0.32**]. Sum = 1.

</details>

<details>
<summary><b>P4 🟢.</b> Using the Gaussian weight with σ = 1, compute the weight for distances 1, 2 and 3.</summary>

w = exp(−d²/2): d = 1 → e^(−0.5) = **0.607**; d = 2 → e^(−2) = **0.135**; d = 3 → e^(−4.5) = **0.011**.

</details>

<details>
<summary><b>P5 🟢.</b> Points on a line: 0, 1, 2, 3, 10, 11. Edge if distance ≤ 1.5. Point 0 is "A", point 11 is "B". Which labels do the others get by transitive propagation? What if point 6 were added?</summary>

Edges 0–1, 1–2, 2–3, 10–11. **1, 2, 3 → A; 10 → B.** Adding 6: it is 3 from point 3 and 4 from point 10, so it has **no edges**. It sits in its own component and receives **no label** (a gap in the graph blocks propagation).

</details>

<details>
<summary><b>P6 🟢.</b> A model outputs these class probabilities for 5 unlabeled points: (0.95, 0.05), (0.60, 0.40), (0.10, 0.90), (0.02, 0.98), (0.88, 0.12). With threshold 0.9, which become pseudo-labeled and with which class?</summary>

Confidence = max probability: 0.95 ✅ class 0; 0.60 ❌; 0.90 ✅ class 1 (≥ 0.9); 0.98 ✅ class 1; 0.88 ❌. **Three pseudo-labels**: points 1 (class 0), 3 (class 1), 4 (class 1). (Note that with a strict ">" rule point 3 would be excluded.)

</details>

<details>
<summary><b>P7 🟢.</b> A neural network gives logits z = (2.0, 0.5, −1.0) for one unlabeled image. Compute the softmax probabilities. Does it pass a 0.9 threshold? Repeat for z = (1.0, 0.8, 0.6).</summary>

Logits are a network's raw class scores; **softmax** turns them into probabilities that add to 1: p_k = e^(z_k) / Σ_j e^(z_j). First: **(0.786, 0.175, 0.039)** → confidence 0.786 < 0.9, **not added**. Second: **(0.402, 0.329, 0.269)** → very unsure, not added.

</details>

<details>
<summary><b>P8 🟡.</b> Redo the §18.3 example with threshold 0.6 instead of 0.85. What happens in round 1, and what risk does this show?</summary>

Round 1 confidences: 2 → 0.875, 4 → 0.625, 5 → 0.5, 6 → 0.625, 8.5 → 0.938. With 0.6, **2, 4 → class 0 and 6, 8.5 → class 1** are added; only the tie (5) waits. A low threshold accepts weak guesses quickly. Here they happen to be plausible, but on harder data this is how wrong pseudo-labels get locked in (confirmation bias).

</details>

<details>
<summary><b>P9 🟡.</b> 50 labeled examples. Self-training adds 600 pseudo-labels with 95 % accuracy. What fraction of the training labels is wrong? What if pseudo-label accuracy were 80 %?</summary>

95 %: 600 × 0.05 = 30 wrong; 30 / 650 = **4.6 %**. 80 %: 600 × 0.2 = 120 wrong; 120 / 650 = **18.5 %**. The true labels become a small minority (50 of 650 = 7.7 %), so pseudo-label quality decides the model's quality.

</details>

<details>
<summary><b>P10 🟡.</b> In F⁽ᵗ⁺¹⁾ = αSF⁽ᵗ⁾ + (1 − α)Y, what happens when α = 0? When α is close to 1?</summary>

**α = 0:** F = Y at every step; nothing spreads, unlabeled nodes stay at zero. **α → 1:** the update is almost pure neighbour averaging; labels spread far, the original labels are only weakly enforced, and convergence is slow (differences shrink by a factor α per step). Zhou et al. used α = 0.99 in their experiments; the slides use 0.9; scikit-learn's `LabelSpreading` default is 0.2 (same meaning of α).

</details>

<details>
<summary><b>P11 🟢.</b> F⁽ᵗ⁾ and F⁽ᵗ⁺¹⁾ differ by at most 0.00008 in any entry. With ε = 10⁻⁴ and the max-entry norm, do you stop?</summary>

0.00008 = 8 × 10⁻⁵ < 10⁻⁴ → **yes, stop.**

</details>

<details>
<summary><b>P12 🟢.</b> Classify each as transductive or inductive: (a) label the 20,000 untagged photos in one album and never use the system again; (b) a spam filter that must handle tomorrow's email; (c) graph label propagation on a citation network; (d) self-training a logistic regression.</summary>

(a) **Transductive** (only these points matter). (b) **Inductive** (future inputs). (c) **Transductive.** (d) **Inductive** (produces a model f(x)).

</details>

<details>
<summary><b>P13 🟢.</b> Which assumption does each statement rely on? (a) "Two near-identical photos show the same animal." (b) "Handwritten digits vary only by slant, thickness and size, though they have 784 pixels." (c) "Put the boundary where there are few points." (d) "Each customer segment buys one product type."</summary>

(a) **Smoothness.** (b) **Manifold.** (c) **Low-density separation.** (d) **Cluster.**

</details>

<details>
<summary><b>P14 🟡.</b> Co-training with 20 labeled examples, 2 classifiers, 2 classes; each classifier adds its top 5 per class per round. How many labeled examples after 3 rounds, and what fraction are pseudo-labels?</summary>

Per round: 2 classifiers × 5 × 2 classes = 20. After 3 rounds: 20 + 60 = **80**; pseudo-labels = 60/80 = **75 %**.

</details>

<details>
<summary><b>P15 🟢.</b> Cluster-then-label: k-means gives clusters {1, 2, 3, 4} and {20, 21, 22}. Labeled: 1 → A, 3 → B, 4 → A, 21 → B. Assign labels.</summary>

Cluster 1 holds labels A, B, A → majority **A**, so the unlabeled point **2 → A**. Keep the true labels of 1, 3 and 4 as they are (3 stays B). Cluster 2 holds only B → **20, 22 → B**. The mixed labels in cluster 1 are a warning that the cluster assumption only partly holds there.

</details>

<details>
<summary><b>P16 🔴.</b> Hard-clamped propagation on a chain: L₀ —(w = 2)— U —(w = 1)— L₁, where L₀ is class 0, L₁ is class 1, U unlabeled, and every node has a self-loop of weight 1. Find U's class-1 score at convergence.</summary>

U's row of W: self 1, L₀ 2, L₁ 1 → degree 4. At convergence f = (1·f + 2·0 + 1·1)/4 → 4f = f + 1 → **f = 1/3**. U → class 0 (score 2/3), the side with the stronger link. Without the self-loop: f = 1/(2 + 1) = 1/3, the same.

</details>

<details>
<summary><b>P17 🔴.</b> Show that the fixed point of F = αSF + (1 − α)Y is F* = (1 − α)(I − αS)⁻¹Y, and explain why I − αS is invertible for 0 &lt; α &lt; 1.</summary>

Rearrange: F − αSF = (1 − α)Y → (I − αS)F = (1 − α)Y → multiply by the inverse. S is row-stochastic, so every eigenvalue λ of S has |λ| ≤ 1; then every eigenvalue of αS has magnitude ≤ α < 1, so 1 − αλ ≠ 0 and I − αS is invertible. The same bound shows the iteration converges (the Neumann series Σ (αS)ᵏ converges).

</details>

<details>
<summary><b>P18 🟡.</b> On the slide graph, explain without computing why D and E must end up with exactly the same class-share as C.</summary>

D and E connect only to each other and to C, and they have no label of their own, so their fixed-point equations have no $`Y`$ term: $`F_D = \alpha(S_{DC}F_C + S_{DD}F_D + S_{DE}F_E)`$ and the same for $`F_E`$. Solving these two equations gives $`F_D`$ and $`F_E`$ each as a positive number times $`F_C`$, the same number for both class columns. So at convergence D and E have exactly C's class ratio (0.515 : 0.485 here). During the iterations they are only approximately equal, because C's ratio was still changing. A bridge node decides the label for everything behind it.

</details>

---

## 27. 🧾 Cheat Sheet

| Concept | One line |
|---|---|
| SSL | few labeled + many unlabeled during training |
| Fundamental condition | p(x) informative about p(y \| x); unlabeled data task-relevant |
| Smoothness | close points → same label; labels pass along chains |
| Cluster / low density | one label per cluster; boundary in empty gaps |
| Manifold | data on low-dim curved surface; measure closeness along it |
| Transductive | labels for the given points only (graph propagation) |
| Inductive | learns f(x) for new points (pseudo-labeling, co-training, cluster-then-label) |
| Degree | $`d_i = \sum_j W_{ij}`$ |
| Normalise | $`S = D^{-1}W`$, rows sum to 1 |
| Update | $`F^{(t+1)} = \alpha S F^{(t)} + (1-\alpha) Y`$ |
| Closed form | $`F^* = (1-\alpha)(I - \alpha S)^{-1} Y`$ |
| Predict | $`\hat y_i = \arg\max_j F_{ij}`$ |
| Stop | $`\lVert F^{(t+1)} - F^{(t)}\rVert < \epsilon`$, max iterations, or validation |
| Pseudo-labeling | train → predict → keep confident → retrain; watch confirmation bias |
| Co-training | two views, two models, swap confident labels |

```python
import numpy as np
from sklearn.semi_supervised import LabelSpreading, LabelPropagation, SelfTrainingClassifier
from sklearn.linear_model import LogisticRegression

# unlabeled points are marked with -1
y_semi = np.full(len(y), -1); y_semi[labeled_idx] = y[labeled_idx]

# transductive: graph-based (labels for the training points in .transduction_)
ls = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2).fit(X, y_semi)   # soft clamping
lp = LabelPropagation(kernel="rbf", gamma=20).fit(X, y_semi)                 # hard clamping
ls.transduction_, ls.label_distributions_      # labels and soft scores F

# inductive: self-training wrapper around any classifier with predict_proba
st = SelfTrainingClassifier(LogisticRegression(), threshold=0.9, max_iter=10).fit(X, y_semi)
st.predict(X_new); st.labeled_iter_             # round in which each point was labeled (-1 = never)

# label propagation by hand
S = W / W.sum(1, keepdims=True)
F = Y.copy()
for _ in range(1000):
    F_new = alpha * S @ F + (1 - alpha) * Y
    if np.abs(F_new - F).max() < 1e-4: break
    F = F_new
pred = F_new.argmax(1)
```

| Situation | Do |
|---|---|
| few labels, data form clear clusters / curves | graph methods (LabelSpreading) |
| need predictions on future data | self-training around a good base model |
| features split naturally into two views | co-training |
| pseudo-labels look noisy | raise threshold, add top-k per class, re-estimate each round |
| classes overlap, no gap | expect little gain; consider active learning (Note 08) |
| unlabeled data from a different domain | filter it or don't use it (fundamental condition fails) |

---

## 28. 📚 Go Deeper: Curated Links

* [scikit-learn User Guide: Semi-supervised learning](https://scikit-learn.org/stable/modules/semi_supervised.html): `SelfTrainingClassifier`, `LabelPropagation`, `LabelSpreading`, with examples.
* Zhu & Goldberg, *Introduction to Semi-Supervised Learning* (Morgan & Claypool, 2009): short, beginner-friendly book covering all of this lecture.
* Chapelle, Schölkopf & Zien (eds.), *Semi-Supervised Learning* (MIT Press, 2006): chapter 1 states the smoothness, cluster and manifold assumptions as used on slide 8.
* van Engelen & Hoos, ["A survey on semi-supervised learning"](https://doi.org/10.1007/s10994-019-05855-6), *Machine Learning* 109 (2020): the inductive / transductive taxonomy of slide 12.
* Zhou, Bousquet, Lal, Weston & Schölkopf, "Learning with Local and Global Consistency", NeurIPS 2003: the update rule of slide 18.
* Zhu & Ghahramani, "Learning from Labeled and Unlabeled Data with Label Propagation", CMU tech report CMU-CALD-02-107 (2002): the hard-clamped version (§15.5).
* Blum & Mitchell, "Combining Labeled and Unlabeled Data with Co-Training", COLT 1998: §19 and case study 23.1.
* Lee, "Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks", ICML 2013 Workshop.
* Sohn et al., ["FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence"](https://arxiv.org/abs/2001.07685) (2020) and Xie et al., ["Self-training with Noisy Student improves ImageNet classification"](https://arxiv.org/abs/1911.04252) (2020): modern pseudo-labeling.
* Slide image sources: [Mad Devs: Understanding Semi-Supervised Learning](https://maddevs.io/blog/semi-supervised-learning-explained/) (slide 4), [IBM: What Is Semi-Supervised Learning?](https://www.ibm.com/think/topics/semi-supervised-learning) (slide 6), [AltexSoft: Semi-Supervised Learning, Explained with Examples](https://www.altexsoft.com/blog/semi-supervised-learning/) (slide 26). Slide 25's figure comes from a Medium post by Gayatri Sharma, "A gentle introduction to semi-supervised learning" (its URL is garbled on the slide, see §22).
* Instructor's demo (slide 21): [Label propagation demo (Google Colab)](https://colab.research.google.com/drive/1fnHbYjyUJIz_nYPa8AfOTr_N30SIwgzv?usp=sharing).
* Course reading list (slide 2): Duda & Hart, *Pattern Classification* (Wiley, 2001); Bishop, *Neural Networks for Pattern Recognition* (1995); Yegnanarayana, *Artificial Neural Networks* (PHI, 1999); Bishop, *Pattern Recognition and Machine Learning* (PRML, Springer, 2006); Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (O'Reilly, 2019); [scikit-learn](https://scikit-learn.org/stable/).
