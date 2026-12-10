# Module 11 Skip Test — Classical ML (Track F)

**Purpose**: decide whether you can skip this track's notebooks. Take it **before** NB01: closed-book, ~30 min. Assumes Module 2 (MLE/MAP, bias-variance).

**Skipping does not skip the project**: the fault-detection project is still required for Track F.

---

## Part 1 — Concepts

**Q1** *(NB01)* Logistic regression: which noise model makes cross-entropy the MLE loss, and what is L2 regularization in the same language?

<details><summary>Must contain</summary>Bernoulli (categorical for softmax) likelihood of the labels → −log likelihood = cross-entropy. L2 = MAP with a zero-mean Gaussian prior on the weights (L1 = Laplace prior → sparse weights).</details>

**Q2** *(NB02)* Bagging and boosting both combine many trees. Which error component (bias or variance) does each mainly attack, and why?

<details><summary>Must contain</summary>Bagging/random forests: average many deep, decorrelated, high-variance trees → reduces variance. Boosting: fits each new weak learner to the current errors → reduces bias (can overfit if pushed).</details>

**Q3** *(NB03)* Why must every preprocessing step (scaling, feature selection) be fit inside each cross-validation fold? Why is the test set touched only once?

<details><summary>Must contain</summary>Otherwise statistics from the validation fold leak into training → optimistic scores (leakage). The test set estimates performance on unseen data; every time you look at it and change something, it becomes part of model selection and stops being unseen.</details>

**Q4** *(NB04)* What is the margin an SVM maximizes, why does it help generalization, and what does the kernel trick buy?

<details><summary>Must contain</summary>Distance from the decision boundary to the nearest training points (support vectors); a wide margin = a simpler, more stable boundary less sensitive to noise. Kernel trick: work implicitly in a high-dimensional feature space using only inner products → nonlinear boundaries at the cost of a linear method.</details>

**Q5** *(NB03)* Faults are 5% of your data. Why is accuracy a misleading metric, and what do you report instead?

<details><summary>Must contain</summary>"Always normal" already scores 95%. Report precision, recall, F1 (per class / macro), the confusion matrix, and PR curves; choose the threshold by the relative cost of a missed fault vs a false alarm.</details>

**Q6** *(all)* When is a classical model a better choice than a deep network for sensor data?

<details><summary>Must contain</summary>Small/medium tabular datasets, good hand-crafted features from domain knowledge, need for interpretability, limited compute/latency budgets, or little labelled data — trees/linear models are strong, fast and explainable there.</details>

---

## Part 2 — Prove it in code (from memory, ≤ 20 min)

Implement `prf(y_true, y_pred)` (precision, recall, F1 for the positive class, by hand) and `leak_free_cv_f1(X, y)` (5-fold stratified CV, `random_state=0`, of standardization + logistic regression, where the scaler is fit inside each fold). Return the mean F1.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import precision_recall_fscore_support
rng = np.random.default_rng(0)
yt = rng.random(500) < 0.1; yp = yt ^ (rng.random(500) < 0.05)
p, r, f = prf(yt, yp)
P, Rr, F, _ = precision_recall_fscore_support(yt, yp, average="binary")
assert np.allclose([p, r, f], [P, Rr, F])

X, y = make_classification(n_samples=600, n_features=10, weights=[0.9], random_state=0)
X[:, 0] *= 1000                                   # one feature on a wildly different scale
f1 = leak_free_cv_f1(X, y)
assert 0.5 < f1 <= 1.0, f1
print("Module 11 skip test: code PASS")
```

---

## Decision

| Result | What to do |
|---|---|
| Q1–Q6 **and** Part 2 pass | Skip the notebooks; go to the project. |
| Otherwise | Do the notebooks named next to the questions you missed. |
