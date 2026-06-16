# Statistics for AI — Intro

## Why Statistics for AI?

Every ML model makes assumptions about probability distributions. Every loss function is a likelihood. Every gradient is a partial derivative. Every evaluation metric hides a statistical claim. You can copy-paste model code without this — but you can't debug it, improve it, or trust it.

This module covers the **minimum viable statistics** to reason clearly about AI systems.

---

## Fast-Track: Should You Do This Module?

Answer these three questions without looking anything up. If you can, **skim the notebooks and move to Module 3**.

**Q1.** A sensor measures position with Gaussian noise $\mathcal{N}(0, \sigma^2)$. You have two independent measurements $z_1$ and $z_2$. Write the formula for the fused estimate and its variance. Why is the fused variance always smaller than either individual variance?

**Q2.** Your model predicts class probabilities with softmax. The loss is cross-entropy: $L = -\sum_i y_i \log \hat{y}_i$. Show that minimizing cross-entropy is the same as maximizing the likelihood of the data under a categorical distribution. What prior would turn this into MAP estimation?

**Q3.** The covariance matrix $\Sigma$ of a 2D Gaussian is $\begin{bmatrix}4 & 2 \\ 2 & 1\end{bmatrix}$. Without computing eigenvalues: is this valid? What does the off-diagonal entry mean physically? How would you draw the 1-sigma ellipse?

If any of these feel unclear, start at NB01. If you got all three, jump straight to **NB05 (error analysis)** — the first four notebooks will be review.

---

## Background Videos — Mapped to Notebooks

Watch each video **before** opening the corresponding notebook. The visual intuition makes the math feel inevitable rather than arbitrary.

| Video | Channel | Notebook(s) |
|-------|---------|-------------|
| [Bayes theorem](https://www.youtube.com/watch?v=HZGCoVF3YvM) | 3Blue1Brown | NB01, NB07, NB08 |
| [Central limit theorem](https://www.youtube.com/watch?v=zeJD6dqJ5lo) | 3Blue1Brown | NB01, NB02, NB05 |
| [Covariance, Clearly Explained](https://www.youtube.com/watch?v=qtaqvPAeEJY) | Khan Academy | NB01, NB06 |
| [The Normal Distribution](https://www.youtube.com/watch?v=hgtMWR3TFnY) | Khan Academy | NB02, NB04, NB05 |
| [Eigenvectors and eigenvalues](https://www.youtube.com/watch?v=PFDu9oVAE-g) | 3Blue1Brown (EoLA ch12) | NB02, NB06, NB08 |
| [Derivatives](https://www.youtube.com/watch?v=9vKqVkMQHKk) | 3Blue1Brown (EoC ch2) | NB03 |
| [Chain rule](https://www.youtube.com/watch?v=YG15m2VwSjA) | 3Blue1Brown (EoC ch4) | NB03 |
| [Gradient descent](https://www.youtube.com/watch?v=IHZwWFHWa-w) | 3Blue1Brown | NB03, NB06, NB07 |
| [Maximum Likelihood Estimation](https://www.youtube.com/watch?v=XepXtl9YKwc) | StatQuest | NB04, NB07, NB08 |
| [Logistic regression](https://www.youtube.com/watch?v=yIYKR4sgzI8) | StatQuest | NB04, NB07 |
| [Bias and Variance](https://www.youtube.com/watch?v=EuBBz3bI-aA) | StatQuest | NB05 |
| [Linear regression](https://www.youtube.com/watch?v=nk2CQITm_eo) | StatQuest | NB06 |
| [PCA](https://www.youtube.com/watch?v=_UVHneBUBW0) | StatQuest | NB06 |
| [Regularization](https://www.youtube.com/watch?v=Q81RR3yKn30) | StatQuest | NB07 |

---

## Core Vocabulary

| Term | Plain English | AI connection |
|---|---|---|
| Random variable | A quantity whose value is uncertain | Model output, noise, data |
| Probability distribution | How likely each value is | Assumptions about data shape |
| Expectation E[X] | Weighted average over all outcomes | Loss function average over dataset |
| Variance Var[X] | Average squared deviation from mean | Spread of predictions, uncertainty |
| Conditional probability P(A\|B) | Probability of A given B is true | Posterior in Bayes, softmax |
| Likelihood L(θ; x) | How probable is the data given parameters | Training objective |
| Partial derivative ∂f/∂x | Rate of change in one direction, all others fixed | Gradient computation in backprop |
| Gradient ∇f | Vector of all partial derivatives | Direction of steepest ascent |
| Bias | Systematic error (wrong on average) | Underfitting |
| Variance | Error from sensitivity to training data | Overfitting |
| Confidence interval | Range that contains the true value X% of the time | Uncertainty in model estimates |
| Residual | Actual minus predicted | Least squares, loss functions |

---

## Getting Started: Sanity Check

Run this cell to verify your environment:

```python
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

# Sample from a normal distribution
x = np.random.normal(loc=5.0, scale=2.0, size=1000)

print(f'Sample mean: {x.mean():.3f} (true: 5.0)')
print(f'Sample std:  {x.std():.3f}  (true: 2.0)')

# Plot
plt.hist(x, bins=40, density=True, alpha=0.6)
xs = np.linspace(-2, 12, 300)
plt.plot(xs, stats.norm.pdf(xs, 5, 2), 'r-', lw=2, label='True PDF')
plt.legend(); plt.title('Normal distribution — you are ready to continue')
plt.show()
```

If this runs without errors, move to `zero-to-hero/`.

---

## What This Module Does NOT Cover

- Hypothesis testing (t-tests, ANOVA) — not needed for basic ML
- Bayesian inference in depth — covered in a future module
- Time series statistics — separate topic
- Nonparametric methods — beyond scope here

Everything omitted is either not needed for the AI foundations we're building, or is better learned after these fundamentals are solid.
