# Module 11 Self-Test — Classical ML (Track F)

Take **after NB01–04, before the fault-detection project**. Closed-book. Passing bar: 5/6.

---

**Q1.** Why is logistic regression trained with cross-entropy rather than squared error? Two reasons — one statistical, one about optimization.

<details><summary>Solution</summary>

Statistical: cross-entropy = negative log-likelihood of the Bernoulli model — it's MLE (Module 2 NB04). Optimization: with a sigmoid output, squared error is non-convex and its gradient carries a `σ'` factor that vanishes when the model is confidently *wrong*; cross-entropy's gradient is `(p − y)x` — clean, convex, never saturating on errors.
</details>

**Q2.** L1 vs L2 regularization: what does each do to the weight vector, and which would you use to identify which of 200 sensor channels actually matter?

<details><summary>Solution</summary>

L2 shrinks all weights smoothly toward zero (Gaussian prior — Module 2 Q7); L1 drives many weights **exactly** to zero (Laplace prior; the diamond-shaped constraint has corners on the axes) — built-in feature selection. For the 200 channels: L1 — the surviving nonzero weights are your relevant sensors.
</details>

**Q3.** How does a decision tree choose a split? And why does a random forest of 100 deep trees beat a single deep tree — which error component does averaging attack (Module 2 vocabulary)?

<details><summary>Solution</summary>

Greedy: at each node pick the feature/threshold maximizing impurity decrease (Gini or entropy) of the resulting children. A single deep tree is low-bias, **high-variance**. Bagging + random feature subsets decorrelate the trees; averaging ~independent estimators divides variance while leaving bias intact — variance reduction, exactly the Module 2 NB05 decomposition. (Boosting is the complement: it attacks bias.)
</details>

**Q4.** Describe 5-fold cross-validation. Then spot the bug: a student standardizes the whole dataset (fit scaler on all rows), then runs CV, and reports 0.95 accuracy. What's wrong and how bad is it here?

<details><summary>Solution</summary>

Split into 5 folds; train on 4, validate on 1, rotate; average. Bug: **data leakage** — the scaler saw the validation folds' statistics, so information from "unseen" data influenced training. Fix: fit the scaler inside each fold (sklearn `Pipeline` does this automatically). With just mean/std the optimism is usually mild, but the same pattern with feature selection or time-series data is catastrophic — and criterion F-3 of the final assessment asks you to audit exactly this.
</details>

**Q5.** What does the kernel trick let an SVM do, and what is the "margin" it maximizes? Why does maximizing it help generalization?

<details><summary>Solution</summary>

The dual formulation only needs inner products `⟨xᵢ, xⱼ⟩`; replacing them with `k(xᵢ, xⱼ)` (RBF, polynomial) implicitly maps to a high-dimensional space and finds a linear separator there — nonlinear boundaries without ever computing the mapping. Margin: distance from the separating hyperplane to the nearest points (support vectors). A fat margin means small perturbations of the data don't flip labels — a direct robustness/generalization argument (and pure Module 1 geometry: `distance = |wᵀx + b|/‖w‖`).
</details>

**Q6.** Fault detector confusion matrix: TP = 40, FP = 10, FN = 20, TN = 930. Compute precision, recall, F1, and accuracy. Why is accuracy the wrong headline metric here, and which error type is usually costlier in fault detection?

<details><summary>Solution</summary>

Precision = 40/50 = **0.80**; recall = 40/60 = **0.667**; F1 = 2·(0.8·0.667)/(0.8+0.667) ≈ **0.727**; accuracy = 970/1000 = 0.97. Faults are rare (6%), so "always say healthy" already scores 0.94 — accuracy hides everything that matters. Usually FN (missed fault) costs more than FP (false alarm) → tune the threshold for recall, report precision-recall curves. F1 ≥ 0.85 is bar F-1 of the final assessment.
</details>
