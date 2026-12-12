# Machine Learning Paradigms

> DS602 · Dr. Sunil Saumya · IIIT Dharwad · Semester 1

## Notes

| # | Topic | Lecture | Code |
|:-:|:--|:--|:--|
| 01 | [Introduction to ML Paradigms](01-Introduction-to-ML-Paradigms.md) | 1 Oct | [paradigms hands-on](code/01_paradigms_hands_on.ipynb) |
| 02 | [The ML Pipeline, Hands-On](02-ML-Pipeline-Hands-On.md) | 3 Oct | [class demo](code/02_ml_pipeline_hands_on.ipynb) · [deep dive](code/02_pipeline_deep_dive.ipynb) |
| 03 | [Regression & Gradient Descent](03-Supervised-Learning-Regression.md) | Week 2 | [basics](code/03_linear_regression.ipynb) · [deep dive](code/03_regression_deep_dive.ipynb) |
| 04 | [Classification: Logistic Regression & Metrics](04-Supervised-Learning-Classification.md) | 15 Oct | [deep dive](code/04_classification_deep_dive.ipynb) |
| 05 | [Unsupervised Learning: Clustering, k-Means](05-Unsupervised-Learning-Clustering.md) | 22 Oct | [figures](code/figures_05.py) |
| 06 | [DBSCAN (Density-Based Clustering)](06-Unsupervised-Learning-DBSCAN.md) | 29 Oct | [figures](code/figures_06.py) |
| 07 | [Semi-Supervised Learning](07-Semi-Supervised-Learning.md) | 29 Oct | [figures](code/figures_07.py) |
| 08 | [Active Learning](08-Active-Learning.md) | 9 Nov | [figures](code/figures_08.py) |
| 09 | [Neural Networks, Backprop & Self-Supervised Learning](09-Neural-Networks-and-Self-Supervised-Learning.md) | 9 Nov | [figures](code/figures_09.py) |
| 10 | [Contrastive Learning: SimCLR & NT-Xent](10-Contrastive-Learning.md) | 28 Nov | [figures](code/figures_10.py) |
| 11 | [Transfer Learning: Fine-Tuning, ELMo, ULMFiT](11-Transfer-Learning.md) | 3 Dec | [figures](code/figures_11.py) |
| 12 | [The Transformer Architecture](12-Transformers-Explained.md) | 5 Dec | [figures](code/figures_12.py) |

Each note has worked examples, a bank of practice problems with full solutions, and real-world case studies. Notes 05–12 are written for a reader starting from scratch: every idea opens with a plain-language explanation and an analogy before the maths. Their figures come from `code/figures_NN.py`.

**Coming up:** Reinforcement learning · Generative learning · Few-shot learning · Continual learning · Multimodal learning · Meta-learning

## Assessment

| Component | Weight |
|:--|--:|
| Attendance | 10% |
| Class notes (within 1 day) | 10% |
| Project | 15% |
| Assignments | 20% |
| Quiz (week 4) | 10% |
| Mid-sem (weeks 1–7) | 15% |
| End-sem (weeks 1–14) | 20% |

## Corrections to the course material

- **Intro deck:** slide 4's `>60` / `<60` rule sends a total of exactly 60 to the third division; slides 6 and 13 use opposite 0/1 codes for positive/negative, and slide 6's ID 5 ("cheated from Amazon", 1 star) is labelled positive; the course plan's week ranges on p. 4 and p. 5 disagree. [Details](01-Introduction-to-ML-Paradigms.md#appendix-errors-in-the-class-slides)
- **Class demo (3 Oct):** the confusion matrix was read as TP/TN/FP/FN, but scikit-learn's layout is [[TN, FP], [FN, TP]] (so TN = 1, FP = 2, FN = 2, TP = 0); `word_tokenize` is not a whitespace split; the noun count uses every `NN*` tag, not just NNP; a seed is the generator's starting value, not "how many shuffles"; the iris Colab scales before splitting (leakage). [Details](02-ML-Pipeline-Hands-On.md#appendix-errors-in-the-class-slides)
- **Regression deck, OLS worked example:** the slide gives `Ŷ = 4.41X − 18.00`. The correct least-squares line is **`Ŷ = 2.74X − 7.59`** (Σ dx·dy = 29.6, Σ dx² = 10.8), verified three ways in the notebook. [Details](03-Supervised-Learning-Regression.md#6-worked-example-ols-by-hand-)
- **Regression deck, other slides:** by slide 14's own MSEs the "better fit" line (3.5X − 5, MSE 84.95) is the worst of the three; slide 21 says a learning rate of 0.1 oscillates, but in its own plot 0.1 converges fastest; slide 7's "Votes" column is slide 8's word counts; the multivariate updates on slide 35 use `w₀ + w₁x⁽ⁱ⁾` instead of `wᵀx⁽ⁱ⁾`, and slide 34's "N steps" should be N + 1 parameters. [Details](03-Supervised-Learning-Regression.md#appendix-errors-in-the-class-slides)

- **Classification deck:** slide 14 says P(y=1) = 0.9 at word count 17; with the slide's own weights it is **0.871**. Slides 12–13 call the sigmoid the "logit"; the logit is its inverse. The slide 14–16 plots label the word-count axis "Votes". Slide 19 is titled "3D data" but uses 2 features with squared terms. Precision 30/31 rounds to 0.968, not 0.967, and F1 is 60/131 = **0.458**, not 0.457 (slides 39–40). [Details](04-Supervised-Learning-Classification.md#appendix-errors-in-the-class-slides)

- **Unsupervised deck (k-means):** 14 distance cells on slides 13 and 15 are wrong; on slide 16 A8 must move to cluster 1, so "Convergence Achieved" is false and slide 17's answer is wrong. Correct clusters: {A1,A4,A8}, {A3,A5,A6}, {A2,A7}, WCSS 14.33 (slide: 37). The silhouettes on slides 24–25 (0.51/0.71/0.57) are impossible; the true values are 0.388/0.571/0.472. [Details](05-Unsupervised-Learning-Clustering.md)
- **DBSCAN deck:** neighbourhood is not transitive (slide 12); slide 10's density-connected definition wrongly requires every chain point to be core; core means ≥ MinPts (slides 8–9); slide 9's text says MinPts = 5 but its figure says 4; slide 14's "other points" is off by one compared with scikit-learn; the slide 4 elbow-plot axes are wrong. [Details](06-Unsupervised-Learning-DBSCAN.md)
- **Semi-supervised deck:** the slide-19 table doesn't follow from the slide's own rule (C = (0.155, 0.124), D = E = (0, 0)); A and B are not "clamped"; C is class 0, not class 1; slide 20 labels points after only one iteration. [Details](07-Semi-Supervised-Learning.md)
- **Active-learning deck:** the entropy of (0.95, 0.03, 0.02) is 0.335 bits, not 0.29 (slide 19); slide 9 is missing a minus sign ("1 − max probability"). [Details](08-Active-Learning.md)
- **Self-supervised deck (backprop):** slides 31–39 mix two networks; the hidden-layer gradients should be −0.0486 / −0.0243 / −0.0553 / −0.0276. The hidden values on slide 40 should be 0.5498 / 0.6225. The slide-41 update should give v = (0.4204, 0.5230), w = (0.1037, 0.2018, 0.3044, 0.4022), loss 0.4526. SimCLR is contrastive, not rotation/patch prediction (slide 43). [Details](09-Neural-Networks-and-Self-Supervised-Learning.md)
- **Contrastive deck:** slide 10 calls the projection head one fully connected layer, but it is two layers with a ReLU between them (as slide 14 and the paper say); slide 4's printed URL and its actual hyperlink point to different pages. [Details](10-Contrastive-Learning.md)
- **Transfer-learning deck:** ELMo "bank" should be [0.512, 0.133, 0.666, 0.048] (slide 60); slide 56 adds vectors of different sizes and calls a weighted sum "concatenated"; the slide 25–26 "Apple" vectors can't be averages; slide 19 names the wrong column; slide 4's "64 TPUs" is BERT-Large's setup; slide 66 overstates the tasks ULMFiT was tested on. [Details](11-Transfer-Learning.md)
- **Transformer deck:** slide 5's "am" embedding should be [0.5, −0.3, 1.0], cos 2 = −0.42 (not +0.42), and "going" + PE = [1.71, −1.42, −1.60]; "Z = Z₁ + Z₂" means stacking (slides 9 and 11); slides 20 and 22 draw cross-attention in decoder-only models; slide 24's last input should be x₃; GPT-3's 570 GB is only the filtered Common Crawl part (slide 25). [Details](12-Transformers-Explained.md)

## Textbooks

Duda & Hart, *Pattern Classification* · Bishop, *Pattern Recognition and Machine Learning* · Yegnanarayana, *Artificial Neural Networks* · Géron, *Hands-On Machine Learning*
